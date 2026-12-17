"""V15 Tier B Part 5 (`v15-b5`): Rescued Repo Gems + 2024-2026 SOTA Decision Models.

Strictly **additive-only** decision primitives designed to operate exclusively inside
MARS-TITAN's **5 canonical model families (`F1`, `F2`, `F3`, `F4`, `F5`)** and their
internal variations (ZERO 6th family, ZERO destructive replacement of V14/V15 code):

1. ``DistributionalSpectralKellyHead``:
   Coherent exponential Spectral Risk Measures (SRM) + Wasserstein-DRO uncertainty-shrunk
   Fractional Kelly over V15's 19 canonical monotonic log-return quantiles + discrete
   ``p_ruin`` + ``p_abstain`` + ``MarketPhysicsJEPA`` 4-D tail-shape conditioning.
2. ``CausalAdaHedgeFixedShareAggregator`` & ``AdaHedgeFusionBridge``:
   Delayed-maturity-queue ``AdaHedge`` (de Rooij et al. JMLR 2014) + ICML 2025
   ``Fixed-Share`` dynamic regret (Zhang et al. 2025) anchored to rescued Family-HRP
   priors (strictly over ``F1``-``F5`` and internal variations) + rescued turnover-netting
   matrix ``Omega_dw`` + rescued per-specialist CUSUM decay telemetry + hard FM-8 isolation.
3. ``SmoothProximalFactorNeutralDFLLayer`` & ``SmoothPreTradeStressScreener``:
   Strictly additive wrapper augmenting ``DifferentiableDFLPortfolioLayer`` with rescued
   overflow-proof FP64 ridge factor neutralization (unpenalized intercept), C^inf Charbonnier
   L1 + 3/2 proximal no-trade inertia around ``w_prev`` (curing Wang & Hasuike 2026 SPO
   turnover churn), C^inf Envelope-Theorem smooth ``S=5`` pre-trade counterfactual stress
   CVaR damping, exact locked-free joint box + dollar-neutral + gross-L1 KKT projection,
   rescued ``CCCA`` 4-channel attribution (``r_alpha + r_beta + r_impact + r_shadow == r_net``),
   and deterministic Perturbed Fenchel-Young Loss (``PFYL``) + anti-inflation score anchor.
4. ``DifferentiableMultiHorizonOWScheduler``:
   Closed-form FP64 Cholesky multi-horizon Garleanu-Pedersen / Obizhaeva-Wang optimal
   execution scheduler ``w_{1..H}`` with transient resilience ``rho``, temporary impact,
   optional symmetric PSD cross-asset impact & low-rank Woodbury factor covariance,
   ``CapacityAwareLiquidityRouter`` caps, and CN ``T+1`` / halt / limit-lock boxes
   (differential-verified ``<= 1e-10`` against Tier A ``solve_fredholm_joint_kkt``).
5. ``ConformalDecisionEValueGovernor``:
   Strictly downstream of ``RegimeShiftKillSwitch`` (``effective_cap = min(ks_cap, cdt_cap)``),
   unifying Conformal Decision Theory (Lekeufack et al. ICRA 2024), uncapped log-space
   anytime-valid net-alpha promotion & permanently-latched degradation E-processes
   (Ramdas & Wang 2024; WWZ26), and Tier A ``euler_cvar_attribution`` sleeve risk budgeting.
6. ``PDCFRPlusPSROMetaSolver`` & ``DifferentiableEntropicNashLayer``:
   Strictly additive meta-solver plugin for ``SelfPlayLeagueManager`` computing exact FP64
   Predictive Discounted CFR+ (``PDCFR+``, Xu et al. AAAI 2026) Nash mixtures with verifiable
   ``NashConv <= 1e-6`` certificates, plus an implicit-KKT differentiable entropic Nash layer
   passing native FP64 ``torch.autograd.gradcheck``.

Every component enforces:
- Bit-identical pass-through when ``enabled=False`` (``0.000e+00`` diff, isolated RNG).
- Single-Zero residual output initialization (``W_out = 0``, non-zero orthogonal upstream).
- Deferred immature-payload validation (never inspecting payloads with ``matured_ts_ns > t``).
- Canonical signed ``int64`` UTC clock bounds ``[1926-01-01Z, 2^62)``, hard ``MODE_A_PRE2024``
  seal (``< 2024-01-01T00:00:00Z`` -> ``SealViolationError``), and foreign-enum rejection.
- Hard FM-8 ``(market_id, instrument_type)`` partition isolation & transactional updates.
- Pure IEEE FP32/FP64 arithmetic (zero AMP/BF16, zero ``.item()`` host syncs inside PyTorch
  numerical forward/backward loops).
"""

from __future__ import annotations

import decimal
import enum
import hashlib
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.contracts.fredholm_kkt import (
    build_box_constraints_v15,
    build_difference_operator,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
    assert_finite_fp64,
)
from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_QUADRATURE_WEIGHTS,
    CANONICAL_QUANTILE_LEVELS,
    NUM_CANONICAL_QUANTILES,
    Q25_INDEX,
    Q75_INDEX,
    HorizonSlot,
    UnifiedHorizonOutput,
)
from mars_titan.v15.rl_worlds.exact_math_py import PRICE_TICK_SCALE, QTY_MICRO_SCALE
from mars_titan.v15.rl_worlds.exchange_laws import (
    CNAshareExchangeLaw,
    CNTPlusOneLotLedger,
)
from mars_titan.v15.stats.certification_v15 import euler_cvar_attribution
from mars_titan.v15.tier_b.regime_killswitch_ttt import LEGAL_FM8_PARTITION_IDS

__all__ = [
    "CANONICAL_FAMILIES",
    "MAX_VALID_TS_NS",
    "AdaHedgeConfig",
    "AdaHedgeFusionBridge",
    "AdaHedgeFusionOutput",
    "AdaHedgePartitionSnapshot",
    "CapacityBridgeBounds",
    "CausalAdaHedgeFixedShareAggregator",
    "ConformalDecisionEValueGovernor",
    "ConformalEValueConfig",
    "DifferentiableEntropicNashLayer",
    "DifferentiableMultiHorizonOWScheduler",
    "DistributionalSpectralKellyHead",
    "EntropicNashOutput",
    "ExecutableTradeValidationResult",
    "GovernorDecision",
    "LeaguePayoffSnapshot",
    "MultiHorizonOWConfig",
    "MultiHorizonOWOutput",
    "NashMetaSolution",
    "PDCFRPlusConfig",
    "PDCFRPlusPSROMetaSolver",
    "PreTradeStressOutput",
    "ProximalDFLConfig",
    "ProximalDFLOutput",
    "SmoothPreTradeStressScreener",
    "SmoothProximalFactorNeutralDFLLayer",
    "SpectralKellyConfig",
    "SpectralKellyOutput",
    "V15SotaDecisionStack",
    "V15SotaDecisionStackConfig",
    "build_ow_kernel_matrix",
    "coerce_data_mode",
    "coerce_instrument_type",
    "coerce_market_id",
    "compute_family_hrp_prior",
    "decompose_ccca_four_channels",
    "differentiable_factor_neutralize_fp64",
    "envelope_smooth_cvar_cinf",
    "extract_capacity_bridge_bounds",
    "extract_capacity_weight_caps",
    "fm8_partition_code",
    "infer_canonical_family",
    "project_box_neutral_gross_exact",
    "project_to_simplex_with_floor",
    "simplex_kkt_residual",
    "smooth_prox_l1_impact32",
    "stable_partition_seed",
    "validate_executable_trade_quantities",
    "validate_timestamp_array_ns",
    "validate_timestamp_ns",
    "verify_nash_conv_certificate",
]

# ---------------------------------------------------------------------------
# Canonical Constants & Strict 5-Family Invariant
# ---------------------------------------------------------------------------

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
_CANONICAL_FAMILY_SET: frozenset[str] = frozenset(CANONICAL_FAMILIES)
MAX_VALID_TS_NS: int = (1 << 62) - 1  # Strict upper bound < 2^62 in signed int64 UTC ns

# Quantile indices into CANONICAL_QUANTILE_LEVELS (len = 19)
_IDX_Q025: int = 1  # tau = 0.025
_IDX_Q10: int = 3  # tau = 0.10
_IDX_Q25: int = Q25_INDEX  # tau = 0.25 (6)
_IDX_Q50: int = 9  # tau = 0.50
_IDX_Q75: int = Q75_INDEX  # tau = 0.75 (12)
_IDX_Q90: int = 15  # tau = 0.90
_IDX_Q975: int = 17  # tau = 0.975

_VALID_MARKET_VALUES: frozenset[int] = frozenset(int(m) for m in MarketId)
_VALID_INSTRUMENT_VALUES: frozenset[int] = frozenset(int(i) for i in InstrumentType)
_VALID_DATA_MODE_VALUES: frozenset[int] = frozenset(int(d) for d in DataMode)


# ---------------------------------------------------------------------------
# Hardened Coercion, Clock Validation, FM-8 Partitioning & Isolated RNG Helpers
# ---------------------------------------------------------------------------


def coerce_data_mode(value: Any) -> DataMode:
    """Strictly coerce ``DataMode``; rejects foreign ``Enum`` subclasses BEFORE int checks."""
    if isinstance(value, bool):
        raise TypeError("data_mode cannot be bool")
    if isinstance(value, DataMode):
        return value
    if isinstance(value, enum.Enum):
        raise TypeError(f"Foreign Enum {type(value).__name__}.{value.name} rejected for DataMode")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv not in _VALID_DATA_MODE_VALUES:
            raise ValueError(f"Invalid DataMode integer code: {iv}")
        return DataMode(iv)
    if isinstance(value, str):
        norm = value.strip().upper()
        if norm in ("MODE_A_PRE2024", "MODE_A", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B_LIVE_T0", "MODE_B", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported DataMode string: {value!r}")
    raise TypeError(f"Unsupported DataMode type: {type(value).__name__}")


def coerce_market_id(value: Any) -> MarketId:
    """Strictly coerce ``MarketId``; rejects foreign ``Enum`` subclasses BEFORE int checks."""
    if isinstance(value, bool):
        raise TypeError("market_id cannot be bool")
    if isinstance(value, MarketId):
        return value
    if isinstance(value, enum.Enum):
        raise TypeError(f"Foreign Enum {type(value).__name__}.{value.name} rejected for MarketId")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv not in _VALID_MARKET_VALUES:
            raise ValueError(f"Invalid MarketId integer code: {iv}")
        return MarketId(iv)
    if isinstance(value, str):
        norm = value.strip().upper()
        mapping = {
            "US": MarketId.US_EQ,
            "US_EQ": MarketId.US_EQ,
            "CN": MarketId.CN_A,
            "CN_A": MarketId.CN_A,
            "CRYPTO": MarketId.CRYPTO_24X7,
            "CRYPTO_24X7": MarketId.CRYPTO_24X7,
        }
        if norm in mapping:
            return mapping[norm]
        raise ValueError(f"Unsupported MarketId string: {value!r}")
    raise TypeError(f"Unsupported MarketId type: {type(value).__name__}")


def coerce_instrument_type(value: Any) -> InstrumentType:
    """Strictly coerce ``InstrumentType``; rejects foreign ``Enum`` subclasses BEFORE int checks."""
    if isinstance(value, bool):
        raise TypeError("instrument_type cannot be bool")
    if isinstance(value, InstrumentType):
        return value
    if isinstance(value, enum.Enum):
        raise TypeError(
            f"Foreign Enum {type(value).__name__}.{value.name} rejected for InstrumentType"
        )
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv not in _VALID_INSTRUMENT_VALUES:
            raise ValueError(f"Invalid InstrumentType integer code: {iv}")
        return InstrumentType(iv)
    if isinstance(value, str):
        norm = value.strip().upper()
        try:
            return InstrumentType[norm]
        except KeyError as exc:
            raise ValueError(f"Unsupported InstrumentType string: {value!r}") from exc
    raise TypeError(f"Unsupported InstrumentType type: {type(value).__name__}")


def fm8_partition_code(market_id: Any, instrument_type: Any) -> int:
    """Compute canonical legal FM-8 isolation code ``market_id * 16 + instrument_type``.

    Closes ``CARBON-XSEAM-P0-4`` by enforcing membership in the closed 9-code canonical
    ``LEGAL_FM8_PARTITION_IDS`` allowlist (rejecting all 12 illegal Chimera pairs).
    """
    m = coerce_market_id(market_id)
    inst = coerce_instrument_type(instrument_type)
    code = int(m) * 16 + int(inst)
    if code not in LEGAL_FM8_PARTITION_IDS:
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_ID: ({m.name}, {inst.name}) -> {code} is not in "
            f"canonical 9-code LEGAL_FM8_PARTITION_IDS={sorted(LEGAL_FM8_PARTITION_IDS)}"
        )
    return code


def stable_partition_seed(
    base_seed: int,
    market_id: Any,
    instrument_type: Any,
    *,
    salt: str = "",
) -> int:
    """Derive a deterministic 63-bit RNG seed purely from stable ``(market_id, instrument_type)``.

    Never depends on sorted partition list index, guaranteeing ``0.000e+00`` drift when
    other markets/partitions are added or removed.
    """
    if isinstance(base_seed, bool) or not isinstance(base_seed, (int, np.integer)):
        raise TypeError(f"base_seed must be int, got {type(base_seed).__name__}")
    m = coerce_market_id(market_id)
    inst = coerce_instrument_type(instrument_type)
    payload = f"V15B5|SEED|{int(base_seed)}|{int(m)}|{int(inst)}|{salt}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & ((1 << 63) - 1)


def validate_timestamp_ns(
    ts_ns: Any,
    name: str = "ts_ns",
    *,
    data_mode: DataMode = DataMode.MODE_B_LIVE_T0,
) -> int:
    """Validate scalar signed int64 UTC timestamp in ``[1926-01-01Z, 2^62)`` + Mode A seal.

    Rejects ``bool``, ``float``, foreign ``Enum``, ``INT64_MIN``, and unsigned ``uint64``
    overflow values BEFORE narrowing to signed int64 (preventing ``2^64-1 -> -1`` wrap!).
    """
    mode = coerce_data_mode(data_mode)
    if isinstance(ts_ns, (bool, enum.Enum)):
        raise TypeError(f"{name} cannot be {type(ts_ns).__name__}")
    if isinstance(ts_ns, torch.Tensor):
        if ts_ns.ndim != 0:
            raise ValueError(f"{name} scalar tensor must be 0-D, got shape {tuple(ts_ns.shape)}")
        if ts_ns.dtype == torch.bool or ts_ns.is_floating_point() or ts_ns.is_complex():
            raise TypeError(f"{name} tensor must be integer, got {ts_ns.dtype}")
        raw_int = int(ts_ns.detach().cpu().item())
    elif isinstance(ts_ns, (int, np.integer)):
        raw_int = int(ts_ns)
    else:
        raise TypeError(f"{name} must be exact integer UTC ns, got {type(ts_ns).__name__}")

    if raw_int == INT64_MIN or raw_int < INT64_MIN or raw_int > INT64_MAX:
        raise ValueError(f"{name}={raw_int} violates signed int64 range / sentinel guard")
    if raw_int < EARLIEST_VALID_TS_NS or raw_int > MAX_VALID_TS_NS:
        raise ValueError(
            f"{name}={raw_int} outside canonical signed UTC range "
            f"[{EARLIEST_VALID_TS_NS}, {MAX_VALID_TS_NS}]"
        )
    if mode == DataMode.MODE_A_PRE2024 and raw_int >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 SEAL VIOLATION: {name}={raw_int} >= {SEAL_CUTOFF_TS_NS}"
        )
    return raw_int


def validate_timestamp_array_ns(
    values: Any,
    name: str = "ts_ns",
    *,
    data_mode: DataMode = DataMode.MODE_B_LIVE_T0,
    require_non_decreasing: bool = False,
) -> np.ndarray:
    """Validate an integer UTC timestamp array against ``[1926-01-01Z, 2^62)`` & Mode A seal.

    Guards unsigned ``uint64`` overflow BEFORE ``astype(np.int64)`` and checks monotonicity
    directly via ``ts[1:] >= ts[:-1]`` (never signed ``np.diff`` which can overflow).
    """
    mode = coerce_data_mode(data_mode)
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
            raise TypeError(f"{name} tensor must be integer, got {values.dtype}")
        raw_arr = values.detach().cpu().numpy()
    elif isinstance(values, np.ndarray):
        raw_arr = values
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        validated = [
            validate_timestamp_ns(v, f"{name}[{idx}]", data_mode=mode)
            for idx, v in enumerate(values)
        ]
        out = np.asarray(validated, dtype=np.int64)
        if require_non_decreasing and out.size >= 2 and not bool(np.all(out[1:] >= out[:-1])):
            raise ValueError(f"{name} must be non-decreasing")
        return out
    else:
        raise TypeError(
            f"{name} must be array/tensor/sequence of ints, got {type(values).__name__}"
        )

    if raw_arr.dtype == np.bool_ or np.issubdtype(raw_arr.dtype, np.floating):
        raise TypeError(f"{name} must have integer dtype, got {raw_arr.dtype}")
    if raw_arr.dtype == np.object_:
        if require_non_decreasing and raw_arr.ndim != 1:
            raise ValueError(f"{name} monotonicity check requires 1-D array, got {raw_arr.shape}")
        flat = [
            validate_timestamp_ns(v, f"{name}[{idx}]", data_mode=mode)
            for idx, v in enumerate(raw_arr.reshape(-1))
        ]
        out = np.asarray(flat, dtype=np.int64).reshape(raw_arr.shape)
        if require_non_decreasing and out.size >= 2:
            if not bool(np.all(out[1:] >= out[:-1])):
                raise ValueError(f"{name} must be non-decreasing")
        return out
    if raw_arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name} must have integer dtype, got {raw_arr.dtype}")

    if raw_arr.size == 0:
        if require_non_decreasing and raw_arr.ndim != 1:
            raise ValueError(f"{name} monotonicity check requires 1-D array, got {raw_arr.shape}")
        return np.empty(raw_arr.shape, dtype=np.int64)

    # CRITICAL: Check unsigned overflow BEFORE casting to signed int64!
    if np.issubdtype(raw_arr.dtype, np.unsignedinteger):
        max_u = int(np.max(raw_arr))
        if max_u > MAX_VALID_TS_NS:
            raise ValueError(
                f"{name} unsigned value {max_u} exceeds MAX_VALID_TS_NS ({MAX_VALID_TS_NS}); "
                "refusing uint64->int64 wrap"
            )
    ts = raw_arr.astype(np.int64, copy=True)
    if bool(np.any(ts == INT64_MIN)):
        raise ValueError(f"{name} contains forbidden INT64_MIN sentinel")
    if bool(np.any(ts < EARLIEST_VALID_TS_NS)) or bool(np.any(ts > MAX_VALID_TS_NS)):
        raise ValueError(
            f"{name} contains timestamps outside [{EARLIEST_VALID_TS_NS}, {MAX_VALID_TS_NS}]"
        )
    if mode == DataMode.MODE_A_PRE2024 and bool(np.any(ts >= SEAL_CUTOFF_TS_NS)):
        bad_max = int(np.max(ts))
        raise SealViolationError(
            f"MODE_A_PRE2024 SEAL VIOLATION: {name} max={bad_max} >= {SEAL_CUTOFF_TS_NS}"
        )
    if require_non_decreasing:
        if ts.ndim != 1:
            raise ValueError(f"{name} monotonicity check requires 1-D array, got {ts.shape}")
        if ts.size >= 2 and not bool(np.all(ts[1:] >= ts[:-1])):
            raise ValueError(f"{name} must be non-decreasing")
    return ts


def infer_canonical_family(
    member_name: str,
    *,
    family_map: Mapping[str, str] | None = None,
) -> str:
    """Map an internal model/variation name strictly to canonical families ``F1``-``F5``.

    Fails closed (``ValueError``) on any 6th family (e.g. ``F6``) or unmapped external silo!
    """
    raw = str(member_name).strip()
    if not raw:
        raise ValueError("member_name must be non-empty")
    if family_map is not None and raw in family_map:
        fam = str(family_map[raw]).strip().upper()
        if fam not in _CANONICAL_FAMILY_SET:
            raise ValueError(
                f"Invalid canonical family {fam!r} for member {raw!r}; "
                f"ONLY {CANONICAL_FAMILIES} are permitted (NO 6th family)"
            )
        return fam
    upper = raw.upper()
    if upper in _CANONICAL_FAMILY_SET:
        return upper
    tokens = [tok for tok in upper.replace("-", "_").replace(".", "_").split("_") if tok]
    if tokens and tokens[0] in _CANONICAL_FAMILY_SET:
        return tokens[0]
    raise ValueError(
        f"Member {raw!r} does not map to a canonical family in {CANONICAL_FAMILIES}; "
        "prefix with F1..F5 (e.g. 'F1_var_a') or pass explicit family_map strictly into F1..F5"
    )


def _assert_ieee_fp32_or_fp64(tensor: Tensor, name: str) -> None:
    """Enforce pure IEEE FP32/FP64 (rejecting FP16/BF16 AMP tensors fail-closed)."""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"{name} must be pure IEEE float32 or float64 (no FP16/BF16 AMP), got {tensor.dtype}"
        )


def _make_isolated_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    dtype: torch.dtype = torch.float32,
) -> nn.Linear:
    """Construct ``nn.Linear`` on explicit CPU inside ``fork_rng`` (0-byte CPU/CUDA RNG drift)."""
    target_dev = torch.empty((), dtype=dtype).device
    with torch.random.fork_rng(devices=[]):
        lin = nn.Linear(int(in_features), int(out_features), bias=bias, dtype=dtype, device="cpu")
    if target_dev.type != "cpu":
        lin = lin.to(device=target_dev)
    return lin


def _init_orthogonal_isolated(weight: Tensor, *, seed: int, gain: float = 1.0) -> None:
    """Deterministic orthogonal init with ZERO global PyTorch CPU/CUDA or NumPy RNG mutation."""
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
        flat = torch.randn(
            (max(rows, cols), min(rows, cols)),
            generator=gen,
            dtype=torch.float64,
            device="cpu",
        )
        q, r = torch.linalg.qr(flat, mode="reduced")
        diag = torch.diag(r)
        signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        q = q * signs.unsqueeze(0)
        if rows < cols:
            q = q.T
        q = q[:rows, :cols] * float(gain)
        weight.copy_(q.to(device=weight.device, dtype=weight.dtype))


def _cinf_softplus_tau(x: Tensor, tau: float | Tensor) -> Tensor:
    """Zero-kink C^inf overflow-safe softplus ``tau * log(1 + exp(x / tau))``.

    Uses PyTorch's native ``F.softplus(..., threshold=40.0)`` (never ``torch.abs``) with
    ONLY an upper pre-division asymptotic branch at ``x > +40 * tau`` (``exp(-40) < 5e-18 <
    FP64 eps``) to prevent ``+1e308 / tau`` overflow, while preserving smooth negative
    exponential tails everywhere without any hard zero splice.
    """
    tau_v: float | Tensor = tau if isinstance(tau, Tensor) else float(tau)
    if isinstance(tau, Tensor):
        _assert_ieee_fp32_or_fp64(tau, "tau")
    pos_thr = 40.0 * tau_v
    gt_pos = x > pos_thr
    safe_x = torch.where(gt_pos, torch.zeros_like(x), x)
    sp_low = tau_v * F.softplus(safe_x / tau_v, beta=1.0, threshold=40.0)
    return torch.where(gt_pos, x, sp_low)


# ---------------------------------------------------------------------------
# Rescued Mathematical Building Blocks (FP64-Hardened & C^inf)
# ---------------------------------------------------------------------------


def project_to_simplex_with_floor(v: np.ndarray, floor_vec: np.ndarray) -> np.ndarray:
    """Rescued exact overflow-safe Euclidean projection onto ``{w : sum(w) = 1, w >= floor_vec}``.

    Adapted from ``pareto_conformal_alignment_v12.py:5200`` with fail-closed infeasible-floor
    rejection, compensated ``math.fsum`` remainder, and overflow-free active-prefix filtering.
    """
    fl = np.asarray(floor_vec, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if v_arr.size == 0 or v_arr.size != fl.size:
        raise ValueError(f"Incompatible shapes for simplex projection: {v_arr.shape} vs {fl.shape}")
    if not (bool(np.all(np.isfinite(v_arr))) and bool(np.all(np.isfinite(fl)))):
        raise ValueError("Simplex projection inputs must be finite")
    if bool(np.any(fl < 0.0)):
        raise ValueError("floor_vec must be non-negative")

    fl_sum = math.fsum(float(x) for x in fl)
    rem = math.fsum([1.0, *(-float(x) for x in fl)])
    if rem < 0.0:
        raise ValueError(
            f"Infeasible floor_vec: sum(floor_vec)={fl_sum:.17g} > 1.0 "
            f"(compensated remainder={rem:.3e} < 0)"
        )
    if rem == 0.0:
        return fl.copy()

    # Overflow-safe centering: subtract max(v) first, then fl, then re-center u so max(u) == 0.0
    v_max = float(np.max(v_arr))
    v_s = v_arr - v_max
    u = v_s - fl
    u_max = float(np.max(u))
    u = u - u_max
    u_sorted = np.sort(u)[::-1]
    # Exact mathematical bound: since u_sorted[0] == 0.0, any k with u_sorted[k] <= -rem has
    # sum_{i<k} (u_i - u_k) >= -u_k >= rem, so k CANNOT be in the active support!
    # Filtering to u_sorted > -rem bounds every prefix element in (-rem, 0] (zero overflow!).
    u_cand = u_sorted[u_sorted > -rem]
    if u_cand.size == 0:
        u_cand = u_sorted[:1]
    cssv = np.cumsum(u_cand) - rem
    ind = np.arange(1, u_cand.size + 1, dtype=np.float64)
    cond = (u_cand - cssv / ind) > 0.0
    rho = int(np.flatnonzero(cond)[-1]) if bool(np.any(cond)) else 0
    theta = float(cssv[rho]) / float(rho + 1)
    z = np.maximum(u - theta, 0.0)
    z_sum = math.fsum(float(x) for x in z)
    if z_sum > 0.0 and math.isfinite(z_sum):
        z = z * (rem / z_sum)
    else:
        z = np.full(u.size, rem / float(u.size), dtype=np.float64)
    out = fl + z
    # Final re-normalization guard for exact FP64 sum == 1.0 while strictly respecting floor
    slack = np.maximum(out - fl, 0.0)
    slack_sum = math.fsum(float(x) for x in slack)
    if slack_sum > 0.0 and math.isfinite(slack_sum):
        out = fl + slack * (rem / slack_sum)
    return out


def simplex_kkt_residual(grad_w: np.ndarray, w_vec: np.ndarray, floor_vec: np.ndarray) -> float:
    """Rescued exact KKT stationarity + Frank-Wolfe gap on ``{w >= floor_vec, sum(w) = 1}``."""
    g = np.asarray(grad_w, dtype=np.float64).reshape(-1)
    w = np.asarray(w_vec, dtype=np.float64).reshape(-1)
    fl = np.maximum(np.asarray(floor_vec, dtype=np.float64).reshape(-1), 0.0)
    if w.size == 0:
        return 0.0
    slack = np.maximum(w - fl, 0.0)
    rem_fsum = max(math.fsum([1.0, *(-float(x) for x in fl)]), 0.0)
    slack_sum = math.fsum(float(x) for x in slack)
    rem_eff = max(rem_fsum, slack_sum)
    if rem_eff <= 0.0:
        return 0.0
    g_min = float(np.min(g))
    fw_terms = [
        float(si) * float(gi - g_min) for si, gi in zip(slack, g, strict=True) if float(si) > 0.0
    ]
    fw_gap = float(math.fsum(fw_terms)) if fw_terms else 0.0
    tol_slack = min(1e-12, 1e-3 * rem_eff)
    interior = slack > tol_slack
    if not bool(np.any(interior)):
        interior = slack > 0.0
    if not bool(np.any(interior)):
        return max(fw_gap, 0.0)
    mu_kkt = float(np.mean(g[interior]))
    kkt_int = float(np.max(np.abs(g[interior] - mu_kkt)))
    kkt_bnd = (
        float(np.max(np.maximum(mu_kkt - g[~interior], 0.0))) if bool(np.any(~interior)) else 0.0
    )
    return max(kkt_int, kkt_bnd, max(fw_gap, 0.0))


def compute_family_hrp_prior(
    member_names: Sequence[str],
    vols: np.ndarray | Sequence[float] | None = None,
    *,
    family_map: Mapping[str, str] | None = None,
    vol_floor: float = 1e-6,
) -> np.ndarray:
    """Rescued Family-Hierarchical Risk-Parity prior strictly over canonical ``F1``-``F5``.

    Allocates risk-parity weight across present canonical families ``F1``-``F5`` first, then
    within each family's internal model variations so adding extra variations inside one
    family never crowds out the other canonical families.
    """
    m = len(member_names)
    if m == 0:
        raise ValueError("member_names must be non-empty")
    if vol_floor <= 0.0 or not math.isfinite(vol_floor):
        raise ValueError(f"vol_floor must be finite > 0, got {vol_floor}")

    if vols is None:
        v_arr = np.ones(m, dtype=np.float64)
    else:
        v_arr = np.asarray(vols, dtype=np.float64).reshape(-1)
        if v_arr.size != m:
            raise ValueError(f"vols length {v_arr.size} != member_names length {m}")
        if not bool(np.all(np.isfinite(v_arr))) or bool(np.any(v_arr < 0.0)):
            raise ValueError("vols must be finite and non-negative")

    v_safe = np.maximum(v_arr, float(vol_floor))
    fam_groups: dict[str, list[int]] = {}
    for idx, nm in enumerate(member_names):
        fam = infer_canonical_family(nm, family_map=family_map)
        fam_groups.setdefault(fam, []).append(idx)

    fam_names = [f for f in CANONICAL_FAMILIES if f in fam_groups]
    # P2-B5-2: Scale inverse risks by the smallest positive risk at EACH normalization stage
    # so extreme risk ratios like (1e-6, 1e308) stay bounded in (0, 1] with ZERO overflow!
    fam_risks = np.empty(len(fam_names), dtype=np.float64)
    for fi, fam in enumerate(fam_names):
        idxs = fam_groups[fam]
        sub_v = v_safe[idxs]
        sub_max = float(np.max(sub_v))
        fam_risks[fi] = sub_max * (math.fsum(float(x / sub_max) for x in sub_v) / float(len(idxs)))
    fam_min = float(np.min(fam_risks))
    fam_inv = fam_min / fam_risks
    fam_sum = math.fsum(float(x) for x in fam_inv)
    fam_w = fam_inv / fam_sum if fam_sum > 0.0 else np.full(len(fam_names), 1.0 / len(fam_names))

    w_hrp = np.zeros(m, dtype=np.float64)
    for fi, fam in enumerate(fam_names):
        idxs = fam_groups[fam]
        sub_v = v_safe[idxs]
        sub_min = float(np.min(sub_v))
        sub_inv = sub_min / sub_v
        sub_sum = math.fsum(float(x) for x in sub_inv)
        w_hrp[idxs] = fam_w[fi] * (sub_inv / sub_sum if sub_sum > 0.0 else 1.0 / len(idxs))
    tot = math.fsum(float(x) for x in w_hrp)
    return w_hrp / tot if tot > 0.0 else np.full(m, 1.0 / float(m), dtype=np.float64)


def _torch_two_sum_fp64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Exact Knuth TwoSum error-free transformation in FP64 (zero host syncs)."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _torch_two_prod_fp64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Overflow-proof 106-bit Dekker/Veltkamp TwoProd in FP64 via frexp/ldexp (zero host syncs)."""
    ma, ea = torch.frexp(a)
    mb, eb = torch.frexp(b)
    # Veltkamp split constant 2^27 + 1 on normalized mantissas in (-1, 1): ZERO overflow!
    split = 134217729.0
    ca = split * ma
    a_hi = ca - (ca - ma)
    a_lo = ma - a_hi
    cb = split * mb
    b_hi = cb - (cb - mb)
    b_lo = mb - b_hi
    p_m = ma * mb
    err_m = ((a_hi * b_hi - p_m) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    e_sum = ea + eb
    return torch.ldexp(p_m, e_sum), torch.ldexp(err_m, e_sum)


def _torch_dd_sum_last_dim_fp64(hi_in: Tensor, lo_in: Tensor) -> tuple[Tensor, Tensor]:
    """Exact 106-bit compensated reduction over the last dimension (zero host syncs)."""
    acc_hi = torch.zeros(hi_in.shape[:-1], device=hi_in.device, dtype=torch.float64)
    acc_lo = torch.zeros_like(acc_hi)
    m_len = int(hi_in.shape[-1])
    for idx in range(m_len):
        s_hi, e1 = _torch_two_sum_fp64(acc_hi, hi_in[..., idx])
        s_lo = acc_lo + lo_in[..., idx] + e1
        acc_hi, acc_lo = _torch_two_sum_fp64(s_hi, s_lo)
    return acc_hi, acc_lo


class _ImplicitCVaRWeightsFn(torch.autograd.Function):
    """Implicit-differentiated CVaR envelope weights w* for exact 2nd-order Hessian (P3-P1-3)."""

    @staticmethod
    def forward(
        ctx: Any,
        ell: Tensor,
        u_star: Tensor,
        w_star: Tensor,
        tau_f: float,
        mp_target: float,
    ) -> Tensor:
        del ell  # Dependency tracked by autograd graph
        ctx.save_for_backward(u_star)
        ctx.tau_f = float(tau_f)
        ctx.mp_target = float(mp_target)
        return w_star

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        grad_w = grad_outputs[0].to(dtype=torch.float64)
        (u_star,) = ctx.saved_tensors
        # Exact IFT Hessian: dw_i / dL_j = (1 / (m*p*tau)) * (a_i * delta_ij - a_i*a_j / sum(a))
        # where a_i = sigmoid(u_i) * sigmoid(-u_i). Computed in log space for extreme tails!
        log_a = F.logsigmoid(u_star) + F.logsigmoid(-u_star)
        finite_a = torch.isfinite(log_a)
        neg_big = torch.full_like(log_a, -1e30)
        log_a_clean = torch.where(finite_a, log_a, neg_big)
        log_a_max = log_a_clean.amax(dim=-1, keepdim=True)
        # P3-P1-3: Gate row activity on log_coeff_max (AFTER subtracting log(m*p*tau)) so extreme
        # tails like p=1e-310 (log_a=-713.8, log_coeff=-0.7) keep exact O(1) Hessian, AND mask
        # grad_w strictly to active atoms so inactive NaNs NEVER poison active coords via 0 * NaN!
        log_denom = math.log(ctx.mp_target) + math.log(ctx.tau_f)
        log_coeff = log_a_clean - log_denom
        log_coeff_max = log_coeff.amax(dim=-1, keepdim=True)
        has_active = log_coeff_max > -745.0
        shift = torch.where(has_active, log_a_max, torch.zeros_like(log_a_max))
        active_atom = has_active & finite_a & ((log_a_clean - shift) > -700.0)
        a_norm = torch.where(active_atom, torch.exp(log_a_clean - shift), torch.zeros_like(log_a))
        a_sum = a_norm.sum(dim=-1, keepdim=True).clamp(min=1e-300)
        grad_w_act = torch.where(active_atom, grad_w, torch.zeros_like(grad_w))
        mean_g = (a_norm * grad_w_act).sum(dim=-1, keepdim=True) / a_sum
        coeff = torch.where(
            active_atom & (log_coeff > -745.0),
            torch.exp(torch.clamp(log_coeff, max=709.0)),
            torch.zeros_like(log_coeff),
        )
        grad_ell = torch.where(active_atom, coeff * (grad_w_act - mean_g), torch.zeros_like(grad_w))
        return grad_ell, None, None, None, None


class _EnvelopeSmoothCVaRFn(torch.autograd.Function):
    """Exact compensated C^inf smooth CVaR with 1st- and 2nd-order implicit differentiation."""

    @staticmethod
    def forward(
        ctx: Any,
        ell: Tensor,
        p_f: float,
        tau_f: float,
        n_bisect: int,
    ) -> Tensor:
        m_len = int(ell.shape[-1])
        _mp_exact = Fraction(m_len) * Fraction(p_f)
        mp_target = float(_mp_exact)
        mp_target_lo = float(_mp_exact - Fraction(mp_target))
        k_lo = max(0, int(math.ceil((1.0 - p_f) * m_len - 1e-12)) - 1)
        k_hi = min(m_len - 1, int(math.floor((1.0 - p_f) * m_len + 1e-12)))
        logit_p = math.log(p_f) - math.log1p(-p_f)
        logit_abs = abs(logit_p)
        pad_mult = logit_abs + math.log(max(m_len, 2)) + 45.0

        # Exact binary-entropy constant H_2(p)/p without cancellation anywhere on (0, 1)
        if p_f >= 0.5:
            h_bin_over_p = -math.log(p_f) - ((1.0 - p_f) / p_f) * math.log1p(-p_f)
        else:
            neg_log1m_over_p = 1.0 if p_f < 1e-17 else (-math.log1p(-p_f) / p_f)
            h_bin_over_p = (math.log1p(-p_f) - math.log(p_f)) + neg_log1m_over_p

        def _exceed_diff_mp(u_t: Tensor) -> Tensor:
            is_pos = u_t >= 0.0
            zeros_u = torch.zeros_like(u_t)
            n_pos = is_pos.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
            neg_tail = torch.where(is_pos, zeros_u, torch.sigmoid(u_t)).sum(dim=-1, keepdim=True)
            pos_tail = torch.where(is_pos, torch.sigmoid(-u_t), zeros_u).sum(dim=-1, keepdim=True)
            return ((n_pos - mp_target) - mp_target_lo) + (neg_tail - pos_tail)

        with torch.no_grad():
            ell_min = ell.amin(dim=-1, keepdim=True)
            ell_max = ell.amax(dim=-1, keepdim=True)
            is_const = ell_max == ell_min

            # Dimensionless power-of-2 scaling so BOTH ell_s AND tau_s * pad_mult stay <= 1e295
            # (fixes CE-B5-11 & P1-B5-11: [0], p=0.5, tau=1e308 -> exact 1.3862943611e308!).
            max_abs = ell.abs().amax(dim=-1, keepdim=True)
            lim_mag = 1e290 / max(pad_mult, 4.0)
            ref_mag = torch.maximum(max_abs, torch.full_like(max_abs, tau_f))
            needs_scale = ref_mag > lim_mag
            _, exp_ref = torch.frexp(torch.where(needs_scale, ref_mag, torch.ones_like(ref_mag)))
            _, exp_lim = math.frexp(lim_mag)
            shift_exp = torch.clamp(exp_ref - exp_lim + 2, min=0)
            scale = torch.where(
                needs_scale,
                torch.ldexp(torch.ones_like(max_abs), shift_exp),
                torch.ones_like(max_abs),
            )
            ell_s = ell / scale
            tau_s = tau_f / scale  # [..., 1]

            pad = tau_s * pad_mult  # [..., 1], strictly finite!
            ell_sorted_raw = torch.sort(ell_s, dim=-1).values
            atom_l = ell_sorted_raw[..., k_lo : k_lo + 1]
            atom_r = ell_sorted_raw[..., k_hi : k_hi + 1]

            half_gap = 0.5 * atom_r - 0.5 * atom_l
            wide_gap = half_gap > pad

            diff_edge_l = _exceed_diff_mp(((ell_s - atom_l) - pad) / tau_s)
            diff_edge_r = _exceed_diff_mp(((ell_s - atom_r) + pad) / tau_s)

            near_left = wide_gap & (diff_edge_l < 0.0)
            near_right = wide_gap & (diff_edge_r > 0.0)
            on_plateau = wide_gap & (~near_left) & (~near_right)

            anchor = torch.where(near_left, atom_l, atom_r)
            ell_c = ell_s - anchor

            lo_nonwide = (atom_l - anchor) - pad
            hi_nonwide = (atom_r - anchor) + pad
            lo = torch.where(
                on_plateau,
                -pad,
                torch.where(near_left | near_right, -pad, lo_nonwide),
            )
            hi = torch.where(
                on_plateau,
                -pad,
                torch.where(near_left | near_right, pad, hi_nonwide),
            )
            for _ in range(int(n_bisect)):
                mid = 0.5 * lo + 0.5 * hi
                diff_mp = _exceed_diff_mp((ell_c - mid) / tau_s)
                eq_p = diff_mp == 0.0
                gt_p = diff_mp > 0.0
                lo = torch.where(eq_p | gt_p, mid, lo)
                hi = torch.where(eq_p | (~gt_p), mid, hi)
            zeta_c = 0.5 * lo + 0.5 * hi

            u_star_gen = (ell_c - zeta_c) / tau_s
            u_const = torch.full_like(u_star_gen, logit_p)
            u_star = torch.where(is_const, u_const, u_star_gen)

            log_mp = math.log(mp_target)
            w_gen = torch.where(
                u_star_gen < -700.0,
                torch.exp(F.logsigmoid(u_star_gen) - log_mp),
                torch.sigmoid(u_star_gen) / mp_target,
            )
            w_const = torch.full_like(w_gen, 1.0 / float(m_len))
            w_star = torch.where(is_const, w_const, w_gen)

            # P1-B5-11: Exact 106-bit opposing-atom weighted sum (eliminates binary64 cancellation
            # on (-1e20, +1e20), p=1-2^-53, tau=1 -> exact 11102.230246251567!).
            is_pos_u = u_star_gen >= 0.0
            zeros_u = torch.zeros_like(u_star_gen)
            pos_ell = torch.where(is_pos_u, ell_s, zeros_u)
            acc_hi, acc_lo = _torch_dd_sum_last_dim_fp64(pos_ell, torch.zeros_like(pos_ell))

            tail_c = torch.where(
                is_pos_u,
                -torch.sigmoid(-u_star_gen),
                torch.where(
                    u_star_gen < -700.0,
                    torch.exp(F.logsigmoid(u_star_gen)),
                    torch.sigmoid(u_star_gen),
                ),
            )
            tp_hi, tp_lo = _torch_two_prod_fp64(tail_c, ell_s)
            t_sum_hi, t_sum_lo = _torch_dd_sum_last_dim_fp64(tp_hi, tp_lo)
            s_hi, e1 = _torch_two_sum_fp64(acc_hi, t_sum_hi)
            acc_hi, acc_lo = _torch_two_sum_fp64(s_hi, acc_lo + t_sum_lo + e1)

            rem_q = -_exceed_diff_mp(u_star_gen).squeeze(-1)
            zeta_abs = anchor.squeeze(-1) + zeta_c.squeeze(-1)
            rq_hi, rq_lo = _torch_two_prod_fp64(
                rem_q, torch.where(rem_q == 0.0, torch.zeros_like(zeta_abs), zeta_abs)
            )
            s_hi2, e2 = _torch_two_sum_fp64(acc_hi, rq_hi)
            acc_hi, acc_lo = _torch_two_sum_fp64(s_hi2, acc_lo + rq_lo + e2)

            # Exact 106-bit division (acc_hi, acc_lo) / (mp_target, mp_target_lo)
            q_div = acc_hi / mp_target
            qm_hi, qm_lo = _torch_two_prod_fp64(q_div, torch.full_like(q_div, mp_target))
            q_corr = ((acc_hi - qm_hi) + (acc_lo - qm_lo) - q_div * mp_target_lo) / mp_target
            weighted_ell = q_div + q_corr

            # CE-B5-10: Log-space entropy term avoiding tau_s / mp_target overflow
            log_tau_over_mp = torch.log(tau_s) - log_mp
            u_abs = u_star_gen.abs()
            u_huge = (~torch.isfinite(u_abs)) | (u_abs > 1e6)
            tail_u = u_abs > 40.0
            u_mid = torch.where(tail_u | u_huge, torch.zeros_like(u_abs), u_abs)
            h_mid = F.softplus(-u_mid) + u_mid * torch.sigmoid(-u_mid)
            u_tail_safe = torch.where(u_huge, torch.full_like(u_abs, 100.0), u_abs)
            log_ent_i = torch.where(
                tail_u,
                log_tau_over_mp - u_tail_safe + torch.log1p(u_tail_safe),
                log_tau_over_mp + torch.log(h_mid.clamp(min=1e-300)),
            )
            ent_term = torch.where(u_huge, torch.zeros_like(u_abs), torch.exp(log_ent_i)).sum(
                dim=-1
            )

            cvar_gen = (weighted_ell + ent_term) * scale.squeeze(-1)
            cvar_const = ell_min.squeeze(-1) + tau_f * h_bin_over_p
            cvar = torch.where(is_const.squeeze(-1), cvar_const, cvar_gen)

        ctx.save_for_backward(ell, u_star, w_star)
        ctx.tau_f = float(tau_f)
        ctx.mp_target = float(mp_target)
        return cvar

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0].to(dtype=torch.float64)
        ell, u_star, w_star = ctx.saved_tensors
        w_live = _ImplicitCVaRWeightsFn.apply(ell, u_star, w_star, ctx.tau_f, ctx.mp_target)
        grad_ell = grad_out.unsqueeze(-1) * w_live
        return grad_ell, None, None, None


def envelope_smooth_cvar_cinf(
    losses: Tensor,
    *,
    p_tail: float = 0.05,
    tau: float = 1e-3,
    n_bisect: int = 64,
) -> Tensor:
    """Zero-kink C^inf Envelope-Theorem smooth Rockafellar-Uryasev CVaR over last dim.

    Hardened against ``P1-B4-8``, ``P1-B5-11``, ``CE-B5-10``, ``CE-B5-11``, and ``P3-P1-3``:
    - Dimensionless power-of-2 scaling handles ``tau = 1e308`` and ``tau = 2^-1074`` cleanly.
    - 106-bit Dekker TwoProd / Knuth TwoSum eliminates opposing-atom cancellation.
    - Exact implicit 1st- and 2nd-order differentiation passes both ``gradcheck`` and
      ``gradgradcheck`` (including exact tie-point Hessians!).
    - Zero ``.item()`` host syncs inside the bisection loop.
    """
    _assert_ieee_fp32_or_fp64(losses, "losses")
    if losses.ndim < 1 or int(losses.shape[-1]) < 1:
        raise ValueError(f"losses must have non-empty last dimension, got {tuple(losses.shape)}")
    if not (0.0 < float(p_tail) < 1.0):
        raise ValueError(f"p_tail must lie in (0, 1), got {p_tail}")
    if not math.isfinite(float(tau)) or float(tau) <= 0.0:
        raise ValueError(f"tau must be finite > 0, got {tau}")
    if not torch.isfinite(losses).all():
        raise ValueError("losses contains non-finite values")

    orig_dtype = losses.dtype
    ell = losses.to(dtype=torch.float64)
    cvar = _EnvelopeSmoothCVaRFn.apply(ell, float(p_tail), float(tau), int(n_bisect))
    return cvar.to(dtype=orig_dtype)


def _dd_qr_mgs_fp64(b_mat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """106-bit compensated MGS QR (``B = (Q_h + Q_l) R``) achieving 106-bit orthogonality."""
    n_rows, m_cols = b_mat.shape
    device = b_mat.device
    max_rk = min(n_rows, m_cols)
    q_h = torch.zeros((n_rows, max_rk), device=device, dtype=torch.float64)
    q_l = torch.zeros((n_rows, max_rk), device=device, dtype=torch.float64)
    r_mat = torch.zeros((max_rk, m_cols), device=device, dtype=torch.float64)
    col_norms = torch.linalg.vector_norm(b_mat, dim=0)
    max_col_n = float(col_norms.amax()) if m_cols > 0 else 0.0
    # Drop strictly zero residual columns (< 2^-90 relative to top column in 106-bit arithmetic)
    rank_tol = 1e-27 * max_col_n
    keep_rows: list[int] = []

    for j in range(m_cols):
        vh = b_mat[:, j].clone()
        vl = torch.zeros_like(vh)
        for _ in range(2):
            for ri, qi in enumerate(keep_rows):
                ph, pl = _torch_two_prod_fp64(q_h[:, qi], vh)
                pl = pl + q_h[:, qi] * vl + q_l[:, qi] * vh
                dh, dl = _torch_dd_sum_last_dim_fp64(ph, pl)
                r_mat[ri, j] = r_mat[ri, j] + (dh + dl)
                qh_d, ql_d = _torch_two_prod_fp64(q_h[:, qi], dh)
                ql_d = ql_d + q_h[:, qi] * dl + q_l[:, qi] * dh
                sh, se = _torch_two_sum_fp64(vh, -qh_d)
                vh, vl = _torch_two_sum_fp64(sh, se + (vl - ql_d))
        nh, nl = _torch_two_prod_fp64(vh, vh)
        nl = nl + 2.0 * vh * vl
        s2h, s2l = _torch_dd_sum_last_dim_fp64(nh, nl)
        s2_h = float(s2h)
        s2_l = float(s2l)
        nrm = math.sqrt(max(s2_h + s2_l, 0.0))
        if nrm > rank_tol and len(keep_rows) < max_rk:
            ri_new = len(keep_rows)
            r_mat[ri_new, j] = nrm
            # 106-bit Newton-Raphson refinement of 1 / sqrt(s2_h + s2_l) so Q_h + Q_l has
            # full 106-bit unit norm even for non-power-of-2 vectors!
            inv0 = 1.0 / nrm
            i2h_t, i2l_t = _torch_two_prod_fp64(
                torch.tensor(inv0, device=device, dtype=torch.float64),
                torch.tensor(inv0, device=device, dtype=torch.float64),
            )
            p2h_t, p2l_t = _torch_two_prod_fp64(s2h, i2h_t)
            p2l_t = p2l_t + s2h * i2l_t + s2l * i2h_t
            rem = (1.0 - float(p2h_t)) - float(p2l_t)
            inv_h_t, inv_l_t = _torch_two_sum_fp64(
                torch.tensor(inv0, device=device, dtype=torch.float64),
                torch.tensor(0.5 * inv0 * rem, device=device, dtype=torch.float64),
            )
            qh_v, ql_v = _torch_two_prod_fp64(vh, inv_h_t.expand_as(vh))
            ql_v = ql_v + vh * inv_l_t + vl * inv_h_t
            q_h[:, ri_new], q_l[:, ri_new] = _torch_two_sum_fp64(qh_v, ql_v)
            keep_rows.append(ri_new)

    rk = len(keep_rows)
    if rk == 0:
        return (
            torch.zeros((n_rows, 0), device=device, dtype=torch.float64),
            torch.zeros((n_rows, 0), device=device, dtype=torch.float64),
            torch.zeros((0, m_cols), device=device, dtype=torch.float64),
        )
    return q_h[:, :rk], q_l[:, :rk], r_mat[:rk, :]


_DEC_ZERO = Decimal(0)
_DEC_ONE = Decimal(1)
_DEC_HALF = Decimal("0.5")
_DEC_NEG_HALF = Decimal("-0.5")
_DEC_TWO = Decimal(2)
_DEC_LOG10_2 = math.log10(2.0)


def _solve_linear_exact_fraction(
    A_mat: list[list[Fraction]],
    b_vec: list[Fraction],
) -> list[Fraction]:
    """Exact rational Gaussian elimination with partial pivoting (tiny Nash supports)."""
    n = len(b_vec)
    mat = [row[:] + [b_vec[i]] for i, row in enumerate(A_mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if mat[piv][col] == 0:
            raise RuntimeError("Singular exact rational system")
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
        pv = mat[col][col]
        row_c = mat[col]
        for r in range(col + 1, n):
            fac = mat[r][col]
            if fac != 0:
                ratio = fac / pv
                row_r = mat[r]
                for c in range(col + 1, n + 1):
                    row_r[c] -= ratio * row_c[c]
                row_r[col] = Fraction(0)
    x = [Fraction(0)] * n
    for r in range(n - 1, -1, -1):
        s = mat[r][n]
        row_r = mat[r]
        for c in range(r + 1, n):
            s -= row_r[c] * x[c]
        x[r] = s / row_r[r]
    return x


def _make_dec_ctx(prec: int) -> decimal.Context:
    """Create C-accelerated ``_decimal`` (``libmpdec``) context with safe exponent bounds."""
    return decimal.Context(prec=int(prec), Emax=10**9, Emin=-(10**9))


def _dec_to_fp64(x: Decimal) -> float:
    """Overflow/underflow-safe conversion from arbitrary-exponent ``Decimal`` to IEEE FP64."""
    if not x:
        return 0.0
    if x.is_nan():
        return float("nan")
    if x.is_infinite():
        return float("-inf") if x.is_signed() else float("inf")
    adj = x.adjusted()
    if adj > 309:
        return float("-inf") if x.is_signed() else float("inf")
    if adj < -326:
        return 0.0
    return float(x)


def _dec_to_scaled_fp64(x: Decimal) -> tuple[float, int]:
    """Convert arbitrary-exponent ``Decimal`` to exact IEEE ``(mantissa, exp2)``."""
    if not x:
        return 0.0, 0
    if not x.is_finite():
        return float(x), 0
    adj = x.adjusted()
    if -300 <= adj <= 300:
        return math.frexp(float(x))
    with decimal.localcontext(_make_dec_ctx(64)):
        e2_est = int(math.floor(float(adj) / _DEC_LOG10_2))
        scaled = x * (_DEC_TWO ** (-e2_est))
        m, e_rem = math.frexp(float(scaled))
        return m, e2_est + e_rem


def _log10_abs_fp64(v: float) -> float:
    """Overflow/underflow-safe ``log10(|v|)`` via ``math.frexp`` (exact for subnormals)."""
    if v == 0.0:
        return float("-inf")
    m, e = math.frexp(abs(v))
    return math.log10(m) + float(e) * _DEC_LOG10_2


_DEC_REL_TOL = Decimal("1e-16")
_DEC_NEUT_TOL = Decimal("1e-24")


def _col_anchor_span_log10(col_1d: Tensor) -> float:
    """Overflow/underflow-safe ``log10(max_i |col[i] - col[0]|)`` via ``frexp``/``ldexp``."""
    if col_1d.numel() <= 1:
        return float("-inf")
    c_max = float(col_1d.abs().amax())
    if c_max == 0.0:
        return float("-inf")
    _, e_c = math.frexp(c_max)
    c_pre = torch.ldexp(col_1d, torch.tensor(-e_c, device=col_1d.device, dtype=torch.int64))
    diff_max = float((c_pre - c_pre[0]).abs().amax())
    if diff_max == 0.0:
        return float("-inf")
    return _log10_abs_fp64(diff_max) + float(e_c) * _DEC_LOG10_2


def _dec_estimate_bucket_prec(pen_exps: list[float], extra: float = 0.0) -> int:
    """Estimate initial decimal precision covering multi-bucket & close-spaced chains."""
    pos = sorted((e for e in pen_exps if e > 0.0 and math.isfinite(e)), reverse=True)
    ext = extra if (extra > 0.0 and math.isfinite(extra)) else 0.0
    if not pos:
        return max(80, min(4096, int(math.ceil(ext)) + 64))
    total = pos[0]
    if len(pos) >= 2:
        base2 = pos[0] + pos[1]
        if len(pos) <= 12:
            # Small close-spaced UT chains (e.g. [1e28, 1e25, ...]) get full attempt-0 precision
            total = base2
            last = pos[1]
            for e in pos[2:]:
                if (last - e) >= 1.5:
                    total += e
                    last = e
        else:
            # Keep large dense/sparse multi-scale matrices fast on attempt 0; zero-result
            # cancellation escalation automatically doubles prec up to 4096 if genuinely needed!
            wide_tot = base2
            last = pos[1]
            for e in pos[2:]:
                if (last - e) > 8.0:
                    wide_tot += e
                    last = e
            total = min(wide_tot, max(base2, 512.0))
    return max(80, min(4096, int(math.ceil(total + ext)) + 64))


def _symmetrize_preserve_diag_fp64(mat: Tensor) -> Tensor:
    """Overflow-free symmetrizer preserving diagonals & symmetric odd subnormals (P1-B5-17B)."""
    n_dim = int(mat.shape[-1])
    if n_dim <= 1:
        return mat
    mat_t = mat.transpose(-1, -2)
    diag_mask = torch.eye(n_dim, device=mat.device, dtype=torch.bool)
    avg = 0.5 * mat + 0.5 * mat_t
    same_off = (mat == mat_t) & torch.isfinite(mat) & (~diag_mask)
    if mat.requires_grad:
        # STE preserves exact odd-subnormal symmetric off-diagonals forward while keeping
        # bit-symmetric 0.5*(G + G^T) autograd gradients for asymmetric upstream cotangents.
        exact_off = avg + (mat - avg).detach()
        return torch.where(diag_mask, mat, torch.where(same_off, exact_off, avg))
    return torch.where(diag_mask | same_off, mat, avg)


def _is_sterbenz_offset_float(vals: Sequence[float]) -> bool:
    """True iff all entries are non-zero, same-sign, and ``min|v| >= 0.5 * max|v|``."""
    if len(vals) < 2:
        return False
    v0 = vals[0]
    if v0 == 0.0:
        return False
    is_pos = v0 > 0.0
    mn = abs(v0)
    mx = mn
    for v in vals[1:]:
        if v == 0.0 or (v > 0.0) != is_pos:
            return False
        av = abs(v)
        if av < mn:
            mn = av
        elif av > mx:
            mx = av
    return mn >= 0.5 * mx


def _dec_cancel_digits(
    val: Decimal,
    top_e: int,
    prec: int,
    zero_floor: int | None,
    *,
    div_adj: int = 0,
) -> int:
    """Cancellation digits lost forming ``val``; ``0`` once value & noise are ``< 10^zero_floor``.

    Prevents sub-floor rounding noise (e.g. ``1e-640`` on benign exact structural zeros such as
    dual-class shares ``B[2i] == B[2i+1]``) from reporting ``cd = prec`` and spinning LU to
    ``prec = 4096`` (``P1-B5-16C``), while preserving escalation for every entry or rounding
    uncertainty ``>= 10^zero_floor`` (``P1-B5-15B``).
    """
    if val:
        va = val.adjusted()
        if (
            zero_floor is not None
            and (va - div_adj) < zero_floor
            and (top_e - div_adj - prec) < zero_floor
        ):
            return 0
        cd = top_e - va
        return cd if cd > 0 else 0
    if zero_floor is None or (top_e - div_adj - prec) >= zero_floor:
        return prec
    return 0


def _dec_sum_cancel_aware(
    terms: list[Decimal],
    prec: int,
    *,
    zero_floor: int = -345,
    exact_terms: bool = False,
) -> tuple[Decimal, int]:
    """Sum non-zero ``Decimal`` terms without multi-scale swallowing or orthogonal zero spin.

    When terms span ``> prec - 32`` decades or cancel sharply, re-accumulates in descending
    ``|term|`` order at precision covering the exact exponent span (capped at ``4096``).
    Exact structural zeros (no ``Inexact`` on exact inputs, or value & uncertainty strictly
    below ``10^zero_floor``) report ``cancel = 0`` (closes ``P1-B5-16C`` & ``P1-B5-16D``).
    """
    n_t = len(terms)
    if n_t == 0:
        return _DEC_ZERO, 0
    if n_t == 1:
        return terms[0], 0
    top_e = terms[0].adjusted()
    min_e = top_e
    acc = terms[0]
    for idx in range(1, n_t):
        t = terms[idx]
        te = t.adjusted()
        if te > top_e:
            top_e = te
        elif te < min_e:
            min_e = te
        acc += t
    span = top_e - min_e
    if span > (prec - 32) or (not acc) or (top_e - acc.adjusted()) > (prec - 32):
        sum_prec = min(4096, max(prec, span + 64))
        ordered = sorted(terms, key=abs, reverse=True)
        sub_ctx = _make_dec_ctx(sum_prec)
        with decimal.localcontext(sub_ctx):
            sub_ctx.clear_flags()
            acc_hi = _DEC_ZERO
            for t in ordered:
                acc_hi += t
            was_inexact = bool(sub_ctx.flags[decimal.Inexact])
        acc = +acc_hi
        if acc:
            if acc.adjusted() < zero_floor and (top_e - prec) < zero_floor:
                return acc, 0
            cd = top_e - acc.adjusted()
            return acc, cd if ((not exact_terms) or was_inexact or cd > (prec - 32)) else 0
        if (was_inexact or not exact_terms) and (top_e - prec) >= zero_floor:
            return _DEC_ZERO, prec
        return _DEC_ZERO, 0
    return acc, _dec_cancel_digits(acc, top_e, prec, zero_floor)


def _dec_demean_vec(
    raw_f: list[float],
    create_dec: Any,
    m_dec: Decimal,
    prec: int,
    *,
    zero_floor: int = -345,
) -> tuple[list[Decimal], list[int], int, bool]:
    """Demean FP64 vector in ``Decimal`` without swallowing tiny entries (``P1-B5-16D``).

    Returns ``(dm_vec, nz_indices, cancel_digits, is_exact_zero_mean)``. Only anchor-subtracts
    ``raw_f[0]`` in the Sterbenz same-sign constant-offset regime (``min|v| >= 0.5*max|v|``).
    """
    m_cnt = len(raw_f)
    out = [_DEC_ZERO] * m_cnt
    nz_pos = [idx for idx, vf in enumerate(raw_f) if vf != 0.0]
    if not nz_pos:
        return out, [], 0, True
    if len(nz_pos) == m_cnt and _is_sterbenz_offset_float(raw_f):
        anc = create_dec(raw_f[0])
        col_sh = [create_dec(vf) - anc for vf in raw_f]
        nz_sh = [v for v in col_sh if v]
        if not nz_sh:
            return out, [], 0, True
        c_sum, cd = _dec_sum_cancel_aware(nz_sh, prec, zero_floor=zero_floor, exact_terms=True)
        c_mean = c_sum / m_dec if c_sum else _DEC_ZERO
        out_nz: list[int] = []
        for idx, cv in enumerate(col_sh):
            dv = cv - c_mean
            if dv:
                out[idx] = dv
                out_nz.append(idx)
        return out, out_nz, cd, not bool(c_sum)

    terms = [create_dec(raw_f[idx]) for idx in nz_pos]
    c_sum, cd = _dec_sum_cancel_aware(terms, prec, zero_floor=zero_floor, exact_terms=True)
    if not c_sum:
        for idx, dv in zip(nz_pos, terms, strict=True):
            out[idx] = dv
        return out, nz_pos, cd, True
    c_mean = c_sum / m_dec
    neg_m = -c_mean
    col_map = dict(zip(nz_pos, terms, strict=True))
    out_nz = []
    for idx in range(m_cnt):
        dv = (col_map[idx] - c_mean) if idx in col_map else neg_m
        if dv:
            out[idx] = dv
            out_nz.append(idx)
    return out, out_nz, cd, False


def _dec_lu_factor(
    A_mat: list[list[Decimal]],
    *,
    zero_floor: int | None = None,
) -> tuple[list[list[Decimal]], list[int], int]:
    """C-accelerated ``_decimal`` LU with partial pivoting & pivot cancellation telemetry.

    Must run inside an active ``decimal.localcontext``. Records ``cd = prec`` on diagonal
    exact-zero cancellation ONLY when ``zero_floor is None`` or ``top_e - prec >= zero_floor``
    (closes ``P1-B5-15B`` without spinning benign structural zeros under ``P1-B5-16C``).
    """
    n = len(A_mat)
    prec = decimal.getcontext().prec
    lu = [row[:] for row in A_mat]
    piv = list(range(n))
    max_diag_cancel = 0
    for col in range(n):
        p = col
        best = abs(lu[col][col])
        for r in range(col + 1, n):
            v = abs(lu[r][col])
            if v > best:
                best = v
                p = r
        if not best:
            raise RuntimeError("Singular decimal LU system")
        if p != col:
            lu[col], lu[p] = lu[p], lu[col]
            piv[col], piv[p] = piv[p], piv[col]
        pv = lu[col][col]
        row_c = lu[col]
        nz_cols = [c for c in range(col + 1, n) if row_c[c]]
        for r in range(col + 1, n):
            row_r = lu[r]
            fac = row_r[col]
            if fac:
                mult = fac / pv
                row_r[col] = mult
                for c in nz_cols:
                    old_v = row_r[c]
                    sub_v = mult * row_c[c]
                    new_v = old_v - sub_v
                    if c == r and old_v and sub_v:
                        top_e = old_v.adjusted()
                        se = sub_v.adjusted()
                        if se > top_e:
                            top_e = se
                        cd = _dec_cancel_digits(new_v, top_e, prec, zero_floor)
                        if cd > max_diag_cancel:
                            max_diag_cancel = cd
                    row_r[c] = new_v
    return lu, piv, max_diag_cancel


def _dec_lu_solve(
    lu: list[list[Decimal]],
    piv: list[int],
    b_vec: list[Decimal],
    *,
    zero_floor: int | None = None,
) -> tuple[list[Decimal], int]:
    """Solve ``A x = b`` from ``_decimal`` LU factors, returning ``(x, max_cancel_digits)``.

    Exact-zero cancellations in forward/back substitution trigger ``cd = prec`` only while
    ``(top_e - div_adj - prec) >= zero_floor`` (closes ``P1-B5-16C`` spin DoS!).
    """
    n = len(piv)
    prec = decimal.getcontext().prec
    min_u_adj = min((lu[i][i].adjusted() for i in range(n) if lu[i][i]), default=0)
    y = [b_vec[piv[i]] for i in range(n)]
    max_cancel = 0
    for r in range(1, n):
        row_r = lu[r]
        s = y[r]
        top_e = s.adjusted() if s else -(10**9)
        t_cnt = 1 if s else 0
        for c in range(r):
            rc = row_r[c]
            yc = y[c]
            if rc and yc:
                t = rc * yc
                te = t.adjusted()
                if te > top_e:
                    top_e = te
                s -= t
                t_cnt += 1
        if t_cnt >= 2:
            cd = _dec_cancel_digits(s, top_e, prec, zero_floor, div_adj=min_u_adj)
            if cd > max_cancel:
                max_cancel = cd
        y[r] = s
    x = [_DEC_ZERO] * n
    for r in range(n - 1, -1, -1):
        row_r = lu[r]
        s = y[r]
        top_e = s.adjusted() if s else -(10**9)
        t_cnt = 1 if s else 0
        for c in range(r + 1, n):
            rc = row_r[c]
            xc = x[c]
            if rc and xc:
                t = rc * xc
                te = t.adjusted()
                if te > top_e:
                    top_e = te
                s -= t
                t_cnt += 1
        diag_r = row_r[r]
        if t_cnt >= 2:
            cd = _dec_cancel_digits(s, top_e, prec, zero_floor, div_adj=diag_r.adjusted())
            if cd > max_cancel:
                max_cancel = cd
        x[r] = s / diag_r
    return x, max_cancel


def _dec_snap_exact_zeros(
    cur_vals: list[Decimal],
    prev_vals: list[Decimal] | None,
    delta_prec: int,
    *,
    underflow_floor: int = -335,
) -> tuple[list[Decimal], bool]:
    """Compare precision tiers without false-snapping entries above ``underflow_floor``.

    - NEVER snaps a dropping entry to ``0`` unless its post-escalation exponent is strictly
      below ``underflow_floor`` (default ``-335`` < IEEE min subnormal ``-324``; shifted lower
      for intermediates multiplied by ``|B|``/``|F|``/``|lam|``) (``P1-B5-15B``).
    - Compares non-zero entries in exact ``Decimal`` relative tolerance (``1e-16``) so tiny
      intermediates (e.g. ``1e-450``) that underflow FP64 are still compared accurately.
    """
    if prev_vals is None or delta_prec <= 12:
        return cur_vals, False
    out = cur_vals[:]
    all_converged = True
    drop_thresh = delta_prec - 10
    with decimal.localcontext(_make_dec_ctx(48)):
        for i, (cv, pv) in enumerate(zip(cur_vals, prev_vals, strict=True)):
            if not cv and not pv:
                continue
            if not cv:
                if pv.adjusted() >= underflow_floor:
                    all_converged = False
                continue
            if not pv:
                if cv.adjusted() >= underflow_floor:
                    all_converged = False
                continue
            ca = cv.adjusted()
            pa = pv.adjusted()
            if ca < underflow_floor and pa < underflow_floor:
                if (pa - ca) >= drop_thresh:
                    out[i] = _DEC_ZERO
                continue
            if (pa - ca) >= drop_thresh:
                # Still above underflow_floor: keep un-snapped and keep escalating!
                all_converged = False
                continue
            if cv == pv:
                continue
            if abs(ca - pa) > 1:
                all_converged = False
                continue
            ac = abs(cv)
            ap = abs(pv)
            top_v = ac if ac >= ap else ap
            if abs(cv - pv) > top_v * _DEC_REL_TOL:
                all_converged = False
    return out, all_converged


def _dec_ridge_build_and_factor(
    B_dec: list[list[Decimal]],
    row_nz: list[list[int]],
    lam_dec: Decimal,
    n_rows: int,
    k_fac: int,
    *,
    exact_b: bool = False,
    gram_zero_floor: int = -690,
) -> tuple[bool, list[list[Decimal]], list[int], int]:
    """Build symmetric Gram ``lam*I + B B^T`` (or ``B^T B``) & LU-factor in ``Decimal``.

    Tracks off-diagonal Gram exponent spans and re-accumulates cancelling/multi-scale dot
    products via ``_dec_sum_cancel_aware`` so reordered terms like ``[1e60, 1e-200, -1e60]``
    never lose ``1e-200`` while exact orthogonal columns incur zero spin (``P1-B5-16C/D``).
    """
    prec = decimal.getcontext().prec
    use_row_form = n_rows <= k_fac
    gram_cancel = 0
    if use_row_form:
        G = [[_DEC_ZERO] * n_rows for _ in range(n_rows)]
        for i in range(n_rows):
            G[i][i] = lam_dec
            bi = B_dec[i]
            nz_i = row_nz[i]
            if not nz_i:
                continue
            diag_dot = _DEC_ZERO
            for c in nz_i:
                v = bi[c]
                diag_dot += v * v
            G[i][i] += diag_dot
            for j in range(i + 1, n_rows):
                bj = B_dec[j]
                if not row_nz[j]:
                    continue
                dot = _DEC_ZERO
                top_e = -(10**9)
                min_e = 10**9
                cnt = 0
                for c in nz_i:
                    bjc = bj[c]
                    if bjc:
                        prod = bi[c] * bjc
                        pe = prod.adjusted()
                        if pe > top_e:
                            top_e = pe
                        if pe < min_e:
                            min_e = pe
                        dot += prod
                        cnt += 1
                if cnt >= 2 and (
                    (top_e - min_e) > (prec - 32)
                    or (not dot)
                    or (top_e - dot.adjusted()) > (prec - 32)
                ):
                    terms = [bi[c] * bj[c] for c in nz_i if bj[c]]
                    dot, cd = _dec_sum_cancel_aware(
                        terms, prec, zero_floor=gram_zero_floor, exact_terms=exact_b
                    )
                    if cd > gram_cancel:
                        gram_cancel = cd
                if dot:
                    G[i][j] = dot
                    G[j][i] = dot
    else:
        G = [[_DEC_ZERO] * k_fac for _ in range(k_fac)]
        for c in range(k_fac):
            G[c][c] = lam_dec
        g_top: dict[tuple[int, int], int] = {}
        g_min: dict[tuple[int, int], int] = {}
        g_cnt: dict[tuple[int, int], int] = {}
        for i in range(n_rows):
            nz_i = row_nz[i]
            if not nz_i:
                continue
            bi = B_dec[i]
            lnz = len(nz_i)
            for a_idx in range(lnz):
                c1 = nz_i[a_idx]
                v1 = bi[c1]
                row_g1 = G[c1]
                row_g1[c1] += v1 * v1
                for b_idx in range(a_idx + 1, lnz):
                    c2 = nz_i[b_idx]
                    prod = v1 * bi[c2]
                    pe = prod.adjusted()
                    key = (c1, c2)
                    prev_cnt = g_cnt.get(key, 0)
                    if prev_cnt == 0:
                        g_top[key] = pe
                        g_min[key] = pe
                        g_cnt[key] = 1
                    else:
                        if pe > g_top[key]:
                            g_top[key] = pe
                        if pe < g_min[key]:
                            g_min[key] = pe
                        g_cnt[key] = prev_cnt + 1
                    row_g1[c2] += prod
                    G[c2][c1] += prod
        for (c1, c2), cnt in g_cnt.items():
            if cnt < 2:
                continue
            gv = G[c1][c2]
            top_e = g_top[(c1, c2)]
            min_e = g_min[(c1, c2)]
            if (top_e - min_e) > (prec - 32) or (not gv) or (top_e - gv.adjusted()) > (prec - 32):
                terms = [
                    B_dec[i][c1] * B_dec[i][c2]
                    for i in range(n_rows)
                    if B_dec[i][c1] and B_dec[i][c2]
                ]
                gv_acc, cd = _dec_sum_cancel_aware(
                    terms, prec, zero_floor=gram_zero_floor, exact_terms=exact_b
                )
                G[c1][c2] = gv_acc
                G[c2][c1] = gv_acc
                if cd > gram_cancel:
                    gram_cancel = cd
    # For SPD ridge Gram (lam*I + B B^T or B^T B), true Schur diagonal >= lam > 0!
    piv_floor = (lam_dec.adjusted() - 32) if lam_dec else -345
    lu_g, piv_g, diag_cancel = _dec_lu_factor(G, zero_floor=piv_floor)
    return use_row_form, lu_g, piv_g, max(diag_cancel, gram_cancel)


def _dec_ridge_solve_rhs(
    use_row_form: bool,
    B_dec: list[list[Decimal]],
    row_nz: list[list[int]],
    lam_dec: Decimal,
    lu_g: list[list[Decimal]],
    piv_g: list[int],
    z_dec: list[Decimal],
    n_rows: int,
    k_fac: int,
    *,
    r_floor: int = -345,
    th_floor: int = -345,
    exact_bz: bool = False,
) -> tuple[list[Decimal], list[Decimal], int]:
    """Solve cached ``Decimal`` ridge system returning ``(r_dec, theta_dec, max_cancel)``."""
    max_cancel = 0
    prec = decimal.getcontext().prec
    lam_adj = lam_dec.adjusted() if lam_dec else 0
    tn_floor = th_floor + lam_adj
    if use_row_form:
        r_dec, sc = _dec_lu_solve(lu_g, piv_g, [lam_dec * zi for zi in z_dec], zero_floor=r_floor)
        if sc > max_cancel:
            max_cancel = sc
        theta_num = [_DEC_ZERO] * k_fac
        theta_top = [-(10**9)] * k_fac
        theta_min = [10**9] * k_fac
        theta_cnt = [0] * k_fac
        for i in range(n_rows):
            ri = r_dec[i]
            if not ri:
                continue
            bi = B_dec[i]
            for c in row_nz[i]:
                t = bi[c] * ri
                te = t.adjusted()
                if te > theta_top[c]:
                    theta_top[c] = te
                if te < theta_min[c]:
                    theta_min[c] = te
                theta_num[c] += t
                theta_cnt[c] += 1
        theta_dec = [_DEC_ZERO] * k_fac
        for c in range(k_fac):
            tn = theta_num[c]
            if theta_cnt[c] >= 2:
                if (
                    (theta_top[c] - theta_min[c]) > (prec - 32)
                    or (not tn)
                    or (theta_top[c] - tn.adjusted()) > (prec - 32)
                ):
                    terms = [
                        B_dec[i][c] * r_dec[i] for i in range(n_rows) if r_dec[i] and B_dec[i][c]
                    ]
                    tn, cd = _dec_sum_cancel_aware(
                        terms, prec, zero_floor=tn_floor, exact_terms=False
                    )
                    if cd > max_cancel:
                        max_cancel = cd
                else:
                    cd = theta_top[c] - tn.adjusted()
                    if cd > max_cancel:
                        max_cancel = cd
            if tn:
                theta_dec[c] = tn / lam_dec
    else:
        rhs_dec = [_DEC_ZERO] * k_fac
        rhs_top = [-(10**9)] * k_fac
        rhs_min = [10**9] * k_fac
        rhs_cnt = [0] * k_fac
        for i in range(n_rows):
            zi = z_dec[i]
            if not zi:
                continue
            bi = B_dec[i]
            for c in row_nz[i]:
                t = bi[c] * zi
                te = t.adjusted()
                if te > rhs_top[c]:
                    rhs_top[c] = te
                if te < rhs_min[c]:
                    rhs_min[c] = te
                rhs_dec[c] += t
                rhs_cnt[c] += 1
        for c in range(k_fac):
            if rhs_cnt[c] < 2:
                continue
            rv_c = rhs_dec[c]
            if (
                (rhs_top[c] - rhs_min[c]) > (prec - 32)
                or (not rv_c)
                or (rhs_top[c] - rv_c.adjusted()) > (prec - 32)
            ):
                terms = [B_dec[i][c] * z_dec[i] for i in range(n_rows) if z_dec[i] and B_dec[i][c]]
                rv_c, cd = _dec_sum_cancel_aware(
                    terms, prec, zero_floor=tn_floor, exact_terms=exact_bz
                )
                rhs_dec[c] = rv_c
                if cd > max_cancel:
                    max_cancel = cd
        theta_dec, sc = _dec_lu_solve(lu_g, piv_g, rhs_dec, zero_floor=th_floor)
        if sc > max_cancel:
            max_cancel = sc
        r_dec = [_DEC_ZERO] * n_rows
        for i in range(n_rows):
            zi = z_dec[i]
            acc = _DEC_ZERO
            top_e = zi.adjusted() if zi else -(10**9)
            min_e = top_e if zi else 10**9
            bi = B_dec[i]
            t_cnt = 1 if zi else 0
            for c in row_nz[i]:
                tc = theta_dec[c]
                if tc:
                    t = bi[c] * tc
                    te = t.adjusted()
                    if te > top_e:
                        top_e = te
                    if te < min_e:
                        min_e = te
                    acc += t
                    t_cnt += 1
            rv = zi - acc
            if t_cnt >= 2:
                if (
                    (top_e - min_e) > (prec - 32)
                    or (not rv)
                    or (top_e - rv.adjusted()) > (prec - 32)
                ):
                    terms_r: list[Decimal] = [zi] if zi else []
                    for c in row_nz[i]:
                        if theta_dec[c]:
                            terms_r.append(-(bi[c] * theta_dec[c]))
                    rv, cd = _dec_sum_cancel_aware(
                        terms_r, prec, zero_floor=r_floor, exact_terms=False
                    )
                    if cd > max_cancel:
                        max_cancel = cd
                else:
                    cd = top_e - rv.adjusted()
                    if cd > max_cancel:
                        max_cancel = cd
            r_dec[i] = rv
    return r_dec, theta_dec, max_cancel


def _solve_ridge_dec_scaled_single(
    b_u: Tensor,
    b_exps: list[int],
    z_u: Tensor,
    z_exp: int,
    ridge_lambda: float,
    *,
    cache_dict: dict[str, Any] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """0.5-ULP C-accelerated ``_decimal`` ridge solve for arbitrarily scaled ``(B, z)``.

    Replaces unbounded-bit-growth Python ``Fraction`` LU (``P1-B5-14D``, ``P1-B5-14C1``) with
    ``libmpdec`` dynamic precision + automatic cancellation escalation and lazy LU caching.
    """
    n_rows, k_fac = b_u.shape
    device = z_u.device
    log10_lam = _log10_abs_fp64(float(ridge_lambda))
    b_list: list[list[float]] | None = None
    z_list = z_u.detach().cpu().tolist()

    def _init_prec() -> int:
        col_max = b_u.detach().abs().amax(dim=0).cpu().tolist()
        pens: list[float] = []
        for c in range(k_fac):
            cm = float(col_max[c])
            if cm > 0.0:
                lg_c = _log10_abs_fp64(cm) + float(b_exps[c]) * _DEC_LOG10_2
                pens.append(2.0 * lg_c - log10_lam)
        return _dec_estimate_bucket_prec(pens)

    def _factor_at(prec: int) -> dict[str, Any]:
        nonlocal b_list
        if b_list is None:
            b_list = b_u.detach().cpu().tolist()
        ctx = _make_dec_ctx(prec)
        with decimal.localcontext(ctx):
            D = ctx.create_decimal_from_float
            pow2: dict[int, Decimal] = {}
            col_scales: list[Decimal] = []
            for c in range(k_fac):
                ec = int(b_exps[c])
                if ec not in pow2:
                    pow2[ec] = _DEC_ONE if ec == 0 else (_DEC_TWO**ec)
                col_scales.append(pow2[ec])
            B_dec: list[list[Decimal]] = []
            row_nz: list[list[int]] = []
            for i in range(n_rows):
                ri_raw = b_list[i]
                row_d = [_DEC_ZERO] * k_fac
                nz_i: list[int] = []
                for c in range(k_fac):
                    vf = float(ri_raw[c])
                    if vf != 0.0:
                        row_d[c] = D(vf) * col_scales[c]
                        nz_i.append(c)
                B_dec.append(row_d)
                row_nz.append(nz_i)
            lam_dec = D(float(ridge_lambda))
            use_rf, lu_g, piv_g, diag_c = _dec_ridge_build_and_factor(
                B_dec, row_nz, lam_dec, n_rows, k_fac
            )
        return {
            "prec": prec,
            "use_row_form": use_rf,
            "B_dec": B_dec,
            "row_nz": row_nz,
            "lam_dec": lam_dec,
            "lu_g": lu_g,
            "piv_g": piv_g,
            "diag_cancel": diag_c,
        }

    cached = cache_dict.get("_dec_lu_cache") if cache_dict is not None else None
    cur_prec = int(cached["prec"]) if cached is not None else _init_prec()
    cur_cache: dict[str, Any] | None = cached
    prev_r: list[Decimal] | None = None
    prev_th: list[Decimal] | None = None
    prev_prec = 0
    r_dec: list[Decimal] = []
    theta_dec: list[Decimal] = []
    max_b_log10 = max((int(math.ceil(float(e) * _DEC_LOG10_2)) for e in b_exps), default=0)
    th_floor = min(-335, -345 - max(0, max_b_log10) - max(0, int(math.ceil(-log10_lam))))

    for _attempt in range(7):
        if cur_cache is None:
            try:
                cur_cache = _factor_at(cur_prec)
            except RuntimeError:
                if cur_prec >= 4096:
                    raise
                cur_prec = min(4096, cur_prec * 2)
                continue
        prec = int(cur_cache["prec"])
        ctx = _make_dec_ctx(prec)
        with decimal.localcontext(ctx):
            D = ctx.create_decimal_from_float
            z_sc = _DEC_ONE if z_exp == 0 else (_DEC_TWO ** int(z_exp))
            z_dec = [D(float(v)) * z_sc if float(v) != 0.0 else _DEC_ZERO for v in z_list]
            r_dec, theta_dec, sc = _dec_ridge_solve_rhs(
                cur_cache["use_row_form"],
                cur_cache["B_dec"],
                cur_cache["row_nz"],
                cur_cache["lam_dec"],
                cur_cache["lu_g"],
                cur_cache["piv_g"],
                z_dec,
                n_rows,
                k_fac,
                r_floor=-345,
                th_floor=th_floor,
                exact_bz=True,
            )
        max_c = max(int(cur_cache["diag_cancel"]), sc)
        if prev_r is not None and prev_th is not None:
            dp = prec - prev_prec
            r_dec, conv_r = _dec_snap_exact_zeros(r_dec, prev_r, dp, underflow_floor=-335)
            theta_dec, conv_t = _dec_snap_exact_zeros(
                theta_dec, prev_th, dp, underflow_floor=th_floor
            )
            if conv_r and conv_t and max_c < prec:
                break
        if (prec - max_c) >= 30 or prec >= 4096:
            break
        prev_r, prev_th, prev_prec = r_dec, theta_dec, prec
        cur_prec = min(4096, max(prec * 2, max_c + 64))
        cur_cache = None

    if cache_dict is not None and cur_cache is not None:
        cache_dict["_dec_lu_cache"] = cur_cache

    r_out = torch.tensor([_dec_to_fp64(v) for v in r_dec], device=device, dtype=torch.float64)
    th_u_l: list[float] = []
    th_e_l: list[int] = []
    for tv in theta_dec:
        mt, et = _dec_to_scaled_fp64(tv)
        th_u_l.append(mt)
        th_e_l.append(et)
    th_u = torch.tensor(th_u_l, device=device, dtype=torch.float64)
    th_e = torch.tensor(th_e_l, device=device, dtype=torch.int64)
    return r_out, th_u, th_e


def _exact_dfn_factor_and_solve_dec(
    s_clean_bi: Tensor,
    b_clean_bi: Tensor,
    m_bool_bi: Tensor,
    ridge_lambda: float,
    *,
    min_prec: int = 80,
    extra_floor_shift: int = 0,
) -> tuple[Tensor, dict[str, Any]]:
    """0.5-ULP C-accelerated ``_decimal`` demeaned ridge neutralization for DFN.

    Performs BOTH demeaning (``P s``, ``P B``) and ridge LU solve in ``_decimal``
    (``libmpdec``) with adaptive cancellation escalation — eliminating 53-bit offset
    cancellation, ``1/3`` demeaning drift, oblique multi-bucket errors at ANY dimension,
    multi-scale demeaning/Gram swallowing (``P1-B5-16D``), and exact-zero precision spin
    (``P1-B5-16C``).
    """
    n_assets, k_fac = b_clean_bi.shape
    device = s_clean_bi.device
    m_list = m_bool_bi.detach().cpu().tolist()
    act = [i for i, fl in enumerate(m_list) if fl]
    m_cnt = len(act)
    s_cpu = s_clean_bi.detach().cpu().tolist()
    b_cpu = b_clean_bi.detach().cpu().tolist()
    log10_lam = _log10_abs_fp64(float(ridge_lambda))

    # Estimate dynamic precision from overflow-proof dyadic anchored column spans (P1-B5-15C)!
    b_act_t = b_clean_bi.detach()[m_bool_bi]  # [m_cnt, K]
    pens: list[float] = []
    max_b_lg = 0.0
    for c in range(k_fac):
        lg_cs = _col_anchor_span_log10(b_act_t[:, c])
        if math.isfinite(lg_cs):
            if lg_cs > max_b_lg:
                max_b_lg = lg_cs
            pens.append(2.0 * lg_cs - log10_lam)
    prec0 = max(int(min_prec), _dec_estimate_bucket_prec(pens))
    pen_sum_req = min(
        4096, int(math.ceil(sum(e for e in pens if e > 0.0 and math.isfinite(e)))) + 48
    )
    # P1-B5-16C: Tighten r_floor / th_floor to actual ||s|| & ||B|| (no blind -310 spin!)
    max_b_i = max(0, int(math.ceil(max_b_lg))) if math.isfinite(max_b_lg) else 0
    lam_neg_i = max(0, int(math.ceil(-log10_lam))) if math.isfinite(log10_lam) else 0
    ext_sh = max(0, int(extra_floor_shift))
    r_floor = max(-1800, -345 - ext_sh)
    th_floor = max(-1800, -345 - max_b_i - min(400, lam_neg_i) - ext_sh)
    s_max_f = max((abs(float(s_cpu[i])) for i in act), default=0.0)
    s_lg_i = max(0, int(math.ceil(_log10_abs_fp64(s_max_f)))) if s_max_f > 0.0 else 0
    gram_floor = max(-1800, -345 - max_b_i - s_lg_i - ext_sh)

    def _run_at(prec: int) -> tuple[dict[str, Any], list[Decimal], list[Decimal], int]:
        ctx = _make_dec_ctx(prec)
        with decimal.localcontext(ctx):
            D = ctx.create_decimal_from_float
            m_dec = Decimal(m_cnt)
            s_raw_f = [float(s_cpu[i]) for i in act]
            s_dm, _s_nz, s_dm_c, s_exact_zm = _dec_demean_vec(
                s_raw_f, D, m_dec, prec, zero_floor=r_floor
            )

            B_dm: list[list[Decimal]] = [[_DEC_ZERO] * k_fac for _ in range(m_cnt)]
            row_nz: list[list[int]] = [[] for _ in range(m_cnt)]
            demean_cancel = s_dm_c
            all_b_exact = True
            for c in range(k_fac):
                raw_f = [float(b_cpu[i][c]) for i in act]
                col_dm, col_nz, col_c, col_ezm = _dec_demean_vec(
                    raw_f, D, m_dec, prec, zero_floor=th_floor
                )
                if col_c > demean_cancel:
                    demean_cancel = col_c
                if not col_ezm:
                    all_b_exact = False
                for idx_i in col_nz:
                    B_dm[idx_i][c] = col_dm[idx_i]
                    row_nz[idx_i].append(c)

            lam_dec = D(float(ridge_lambda))
            use_rf, lu_g, piv_g, diag_c = _dec_ridge_build_and_factor(
                B_dm,
                row_nz,
                lam_dec,
                m_cnt,
                k_fac,
                exact_b=all_b_exact,
                gram_zero_floor=gram_floor,
            )
            r_dec, theta_y_dec, sc = _dec_ridge_solve_rhs(
                use_rf,
                B_dm,
                row_nz,
                lam_dec,
                lu_g,
                piv_g,
                s_dm,
                m_cnt,
                k_fac,
                r_floor=r_floor,
                th_floor=th_floor,
                exact_bz=(all_b_exact and s_exact_zm),
            )
        st = {
            "prec": prec,
            "act": act,
            "use_row_form": use_rf,
            "B_dec": B_dm,
            "row_nz": row_nz,
            "lam_dec": lam_dec,
            "lu_g": lu_g,
            "piv_g": piv_g,
            "diag_cancel": max(diag_c, demean_cancel),
            "all_b_exact": all_b_exact,
            "r_dec": r_dec,
            "theta_y_dec": theta_y_dec,
            "n_assets": n_assets,
            "k_fac": k_fac,
            "s_clean_bi": s_clean_bi,
            "b_clean_bi": b_clean_bi,
            "m_bool_bi": m_bool_bi,
            "ridge_lambda": float(ridge_lambda),
            "pen_sum_req": pen_sum_req,
            "max_b_i": max_b_i,
            "lam_neg_i": lam_neg_i,
            "extra_floor_shift": ext_sh,
            "th_floor": th_floor,
            "r_floor": r_floor,
        }
        return st, r_dec, theta_y_dec, max(diag_c, demean_cancel, sc)

    prec = prec0
    prev_r: list[Decimal] | None = None
    prev_th: list[Decimal] | None = None
    prev_prec = 0
    cache: dict[str, Any] = {}
    r_dec: list[Decimal] = []
    for _attempt in range(7):
        try:
            cache, r_dec, th_dec, max_c = _run_at(prec)
        except RuntimeError:
            if prec >= 4096:
                raise
            prec = min(4096, prec * 2)
            continue
        if prev_r is not None and prev_th is not None:
            dp = prec - prev_prec
            r_dec, conv_r = _dec_snap_exact_zeros(r_dec, prev_r, dp, underflow_floor=r_floor)
            th_dec, conv_t = _dec_snap_exact_zeros(th_dec, prev_th, dp, underflow_floor=th_floor)
            cache["r_dec"] = r_dec
            cache["theta_y_dec"] = th_dec
            if conv_r and conv_t and max_c < prec and (k_fac > 16 or prec >= pen_sum_req):
                break
        if (prec - max_c) >= 30 or prec >= 4096:
            break
        prev_r, prev_th, prev_prec = r_dec, th_dec, prec
        prec = min(4096, max(prec * 2, max_c + 64))

    out_bi = torch.zeros((n_assets,), device=device, dtype=torch.float64)
    for idx_i, orig_i in enumerate(act):
        out_bi[orig_i] = _dec_to_fp64(r_dec[idx_i])
    return out_bi, cache


def _exact_dfn_backward_dec(
    g_clean_bi: Tensor,
    cache: dict[str, Any],
) -> tuple[Tensor, Tensor]:
    """0.5-ULP C-accelerated ``_decimal`` backward VJP reusing saved LU (+ escalation guard)."""
    device = g_clean_bi.device
    act: list[int] = cache["act"]
    n_assets: int = cache["n_assets"]
    k_fac: int = cache["k_fac"]
    if not bool(torch.isfinite(g_clean_bi).all()):
        gs = torch.zeros((n_assets,), device=device, dtype=torch.float64)
        gb = torch.zeros((n_assets, k_fac), device=device, dtype=torch.float64)
        for orig_i in act:
            gs[orig_i] = float("nan")
            gb[orig_i, :] = float("nan")
        return gs, gb

    m_cnt = len(act)
    g_cpu = g_clean_bi.detach().cpu().tolist()
    cur_c = cache
    prev_q: list[Decimal] | None = None
    prev_tg: list[Decimal] | None = None
    prev_prec = 0
    q_dec: list[Decimal] = []
    theta_g_dec: list[Decimal] = []

    g_raw_f = [float(g_cpu[i]) for i in act]
    g_max_f = max((abs(v) for v in g_raw_f), default=0.0)
    g_lg_i = max(0, int(math.ceil(_log10_abs_fp64(g_max_f)))) if g_max_f > 0.0 else 0
    for _attempt in range(7):
        prec = int(cur_c["prec"])
        max_b_i = int(cur_c.get("max_b_i", 0))
        lam_neg_i = int(cur_c.get("lam_neg_i", 0))
        r_dec: list[Decimal] = cur_c["r_dec"]
        theta_y_dec: list[Decimal] = cur_c["theta_y_dec"]
        max_r_adj = max((v.adjusted() for v in r_dec if v), default=0)
        max_ty_adj = max((v.adjusted() for v in theta_y_dec if v), default=0)
        q_fl = max(-1800, -345 - max(0, max_ty_adj))
        tg_fl = max(-1800, -345 - max(0, max_r_adj) - max_b_i - min(400, lam_neg_i))
        ctx = _make_dec_ctx(prec)
        with decimal.localcontext(ctx):
            D = ctx.create_decimal_from_float
            g_dm, _g_nz, g_dm_c, g_exact_zm = _dec_demean_vec(
                g_raw_f, D, Decimal(m_cnt), prec, zero_floor=q_fl
            )
            q_dec, theta_g_dec, sc = _dec_ridge_solve_rhs(
                cur_c["use_row_form"],
                cur_c["B_dec"],
                cur_c["row_nz"],
                cur_c["lam_dec"],
                cur_c["lu_g"],
                cur_c["piv_g"],
                g_dm,
                m_cnt,
                k_fac,
                r_floor=q_fl,
                th_floor=tg_fl,
                exact_bz=(bool(cur_c.get("all_b_exact", False)) and g_exact_zm),
            )
            # Track cancellation (incl. zero-result!) in q_i * theta_y[c] + r_i * theta_g[c]
            gb_cancel = 0
            gb_top_zero = -(10**9)
            for idx_i in range(m_cnt):
                qi = q_dec[idx_i]
                ri = r_dec[idx_i]
                if not qi and not ri:
                    continue
                for c in range(k_fac):
                    t1 = qi * theta_y_dec[c] if (qi and theta_y_dec[c]) else _DEC_ZERO
                    t2 = ri * theta_g_dec[c] if (ri and theta_g_dec[c]) else _DEC_ZERO
                    if t1 and t2:
                        sm = t1 + t2
                        te = max(t1.adjusted(), t2.adjusted())
                        cd = _dec_cancel_digits(sm, te, prec, -335)
                        if cd > gb_cancel:
                            gb_cancel = cd
                        if (not sm) and (te - prec) >= -335 and te > gb_top_zero:
                            gb_top_zero = te
        max_q_adj = max((v.adjusted() for v in q_dec if v), default=0)
        max_tg_adj = max((v.adjusted() for v in theta_g_dec if v), default=0)
        need_fwd_shift = max(0, max_q_adj, max_tg_adj, g_lg_i)
        cur_ext_sh = int(cur_c.get("extra_floor_shift", 0))
        fwd_floor_short = (need_fwd_shift > cur_ext_sh + 12) and (
            any((not v) for v in r_dec) or any((not v) for v in theta_y_dec)
        )
        max_c = max(int(cur_c["diag_cancel"]), g_dm_c, sc, gb_cancel)
        p_req = int(cur_c.get("pen_sum_req", 80))
        if prev_q is not None and prev_tg is not None and not fwd_floor_short:
            dp = prec - prev_prec
            q_dec, conv_q = _dec_snap_exact_zeros(q_dec, prev_q, dp, underflow_floor=q_fl)
            theta_g_dec, conv_t = _dec_snap_exact_zeros(
                theta_g_dec, prev_tg, dp, underflow_floor=tg_fl
            )
            if (
                conv_q
                and conv_t
                and (prec - gb_cancel) >= 24
                and max_c < prec
                and (k_fac > 16 or prec >= p_req)
                and (gb_top_zero - prec) < -335
            ):
                break
        if ((not fwd_floor_short) and (prec - max_c) >= 30) or prec >= 4096:
            break
        prev_q, prev_tg, prev_prec = q_dec, theta_g_dec, prec
        next_prec = min(4096, max(prec * 2, max_c + 64) if (prec - max_c) < 30 else prec)
        _, cur_c = _exact_dfn_factor_and_solve_dec(
            cur_c["s_clean_bi"],
            cur_c["b_clean_bi"],
            cur_c["m_bool_bi"],
            cur_c["ridge_lambda"],
            min_prec=next_prec,
            extra_floor_shift=min(1200, need_fwd_shift),
        )

    prec = int(cur_c["prec"])
    r_dec = cur_c["r_dec"]
    theta_y_dec = cur_c["theta_y_dec"]
    grad_s_bi = torch.zeros((n_assets,), device=device, dtype=torch.float64)
    grad_b_bi = torch.zeros((n_assets, k_fac), device=device, dtype=torch.float64)
    with decimal.localcontext(_make_dec_ctx(prec)):
        for idx_i, orig_i in enumerate(act):
            qi = q_dec[idx_i]
            ri = r_dec[idx_i]
            grad_s_bi[orig_i] = _dec_to_fp64(qi)
            for c in range(k_fac):
                t1 = qi * theta_y_dec[c] if (qi and theta_y_dec[c]) else _DEC_ZERO
                t2 = ri * theta_g_dec[c] if (ri and theta_g_dec[c]) else _DEC_ZERO
                if t1 or t2:
                    grad_b_bi[orig_i, c] = _dec_to_fp64(-(t1 + t2))
    return grad_s_bi, grad_b_bi


class _LdexpFP64Fn(torch.autograd.Function):
    """FP64-safe ``torch.ldexp`` bypassing PyTorch 2.14 FP32 exponent overflow in backward."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, exp_i64: Tensor) -> Tensor:
        ctx.save_for_backward(exp_i64)
        ctx.x_shape = x.shape
        return torch.ldexp(x, exp_i64)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None]:
        (exp_i64,) = ctx.saved_tensors
        g = _LdexpFP64Fn.apply(grad_out, exp_i64)
        if g.shape != ctx.x_shape:
            reduce_dims = tuple(
                d
                for d, (gs, xs) in enumerate(zip(g.shape, ctx.x_shape, strict=True))
                if xs == 1 and gs != 1
            )
            if reduce_dims:
                g = g.sum(dim=reduce_dims, keepdim=True)
        return g, None


def _anchored_demean_scaled_fp64(
    x: Tensor,  # [B, N] or [B, N, K]
    m_bool: Tensor,  # [B, N]
    denom: Tensor,  # [B, 1]
    has_active: Tensor,  # [B, 1]
    *,
    renorm_unit: bool = True,
) -> tuple[Tensor, Tensor]:
    """Overflow-proof shift-invariant anchored demeaning on active mask (``P1-B5-14C1``).

    Dyadic-scales via ``frexp``/``ldexp`` (mantissa-exact, zero overflow even at ``1e308``),
    subtracts the first active entry (Sterbenz-exact under constant offsets ``1e16+[0,2,0]``),
    demeans the shifted residual, and returns ``(x_dm_scaled, exp_i64)`` where
    ``x_dm == ldexp(x_dm_scaled, exp_i64)``.
    """
    is_3d = x.ndim == 3
    dim = -2 if is_3d else -1
    mask_x = m_bool.unsqueeze(-1) if is_3d else m_bool
    denom_x = denom.unsqueeze(-1) if is_3d else denom
    has_x = has_active.unsqueeze(-1) if is_3d else has_active

    x_act = torch.where(mask_x, x, torch.zeros_like(x))
    x_raw_max = x_act.detach().abs().amax(dim=dim, keepdim=True)
    raw_fin = torch.isfinite(x_raw_max)
    raw_nz = (x_raw_max > 0.0) & raw_fin
    x_raw_sc = torch.where(raw_nz, x_raw_max, torch.ones_like(x_raw_max))
    _, x_raw_exp_i32 = torch.frexp(x_raw_sc)
    x_raw_exp = torch.where(
        raw_nz, x_raw_exp_i32.to(torch.int64), torch.zeros_like(x_raw_exp_i32, dtype=torch.int64)
    )
    need_grad = x_act.requires_grad
    x_pre = _LdexpFP64Fn.apply(x_act, -x_raw_exp) if need_grad else torch.ldexp(x_act, -x_raw_exp)

    first_idx = m_bool.to(torch.int64).argmax(dim=-1, keepdim=True)
    first_idx_x = first_idx.unsqueeze(-1).expand(-1, 1, int(x.shape[-1])) if is_3d else first_idx
    anchor = torch.where(has_x, torch.gather(x_pre, dim, first_idx_x), torch.zeros_like(x_raw_max))
    anchor = anchor.detach()
    x_shift = torch.where(mask_x, x_pre - anchor, torch.zeros_like(x_pre))
    x_dm_pre = torch.where(
        mask_x,
        x_shift - (x_shift.sum(dim=dim, keepdim=True) / denom_x),
        torch.zeros_like(x_shift),
    )
    if not renorm_unit:
        return x_dm_pre, x_raw_exp
    dm_max = x_dm_pre.detach().abs().amax(dim=dim, keepdim=True)
    dm_nz = (dm_max > 0.0) & torch.isfinite(dm_max)
    dm_sc = torch.where(dm_nz, dm_max, torch.ones_like(dm_max))
    _, dm_exp_i32 = torch.frexp(dm_sc)
    dm_exp = torch.where(
        dm_nz, dm_exp_i32.to(torch.int64), torch.zeros_like(dm_exp_i32, dtype=torch.int64)
    )
    x_dm_unit = (
        _LdexpFP64Fn.apply(x_dm_pre, -dm_exp) if need_grad else torch.ldexp(x_dm_pre, -dm_exp)
    )
    # CX-B5-2 + P2-B5-17C: On finite constant rows (~dm_nz), compute unscaled exact 0.0 via
    # (x_act - first_raw.detach()) with exp=0 so direct caller `torch.ldexp(*res)` never hits
    # PyTorch 2.14 `<LdexpBackward0>` FP32 exponent overflow for |e| >= 128 (±1e308, 5e-324)!
    is_const_fin = (~dm_nz) & raw_fin
    const_mask = mask_x & is_const_fin
    if need_grad and bool(is_const_fin.any()):
        first_raw = torch.where(
            has_x & is_const_fin,
            torch.gather(x_act, dim, first_idx_x),
            torch.zeros_like(x_raw_max),
        ).detach()
        x_act_c = torch.where(const_mask, x_act, torch.zeros_like(x_act))
        x_sh_c = torch.where(const_mask, x_act_c - first_raw, torch.zeros_like(x_act))
        x_dm_const = torch.where(
            const_mask,
            x_sh_c - (x_sh_c.sum(dim=dim, keepdim=True) / denom_x),
            torch.zeros_like(x_act),
        )
        x_dm_unit = torch.where(is_const_fin, x_dm_const, x_dm_unit)
    x_exp_tot = torch.where(dm_nz, x_raw_exp + dm_exp, torch.zeros_like(x_raw_exp))
    return x_dm_unit, x_exp_tot


def _mul2_exp_overflow_safe_fp64(a: Tensor, b: Tensor, exp_shift: Tensor) -> Tensor:
    """Overflow-free exact ``a * b * 2^exp_shift`` via IEEE ``frexp``/``ldexp`` (P1-B5-8)."""
    ma, ea = torch.frexp(a)
    mb, eb = torch.frexp(b)
    m_prod = ma * mb
    e_sum = ea.to(torch.int64) + eb.to(torch.int64) + exp_shift
    out = torch.ldexp(m_prod, torch.clamp(e_sum, min=-1100, max=1100))
    any_nf = (~torch.isfinite(a)) | (~torch.isfinite(b))
    any_zero = (a == 0.0) | (b == 0.0)
    out = torch.where(any_zero & (~any_nf), torch.zeros_like(out), out)
    return torch.where(any_nf, a * b, out)


def _dd_project_vec_fp64(q_h: Tensor, q_l: Tensor, vec: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """106-bit compensated projection returning ``(vec_perp, c_tot, abs_scale)``."""
    rk_dd = int(q_h.shape[1])
    vh_z = vec.clone()
    vl_z = torch.zeros_like(vh_z)
    c_tot = torch.zeros(rk_dd, device=vec.device, dtype=torch.float64)
    for _ in range(2):
        for qi in range(rk_dd):
            ph, pl = _torch_two_prod_fp64(q_h[:, qi], vh_z)
            pl = pl + q_h[:, qi] * vl_z + q_l[:, qi] * vh_z
            dh, dl = _torch_dd_sum_last_dim_fp64(ph, pl)
            c_tot[qi] = c_tot[qi] + (dh + dl)
            qh_d, ql_d = _torch_two_prod_fp64(q_h[:, qi], dh)
            ql_d = ql_d + q_h[:, qi] * dl + q_l[:, qi] * dh
            sh, se = _torch_two_sum_fp64(vh_z, -qh_d)
            vh_z, vl_z = _torch_two_sum_fp64(sh, se + (vl_z - ql_d))
    abs_scale = vec.abs() + (q_h.abs() @ c_tot.abs())
    return vh_z + vl_z, c_tot, abs_scale


def _apply_bucket_m_half_scaled_vec(
    fp: dict[str, Any],
    x_vec: Tensor,
    x_exp: int,
) -> tuple[Tensor, int, bool]:
    """Apply bucket deflation ``M_p^{1/2} (x_vec * 2^x_exp)`` in 106-bit + log-scale arithmetic.

    Returns ``(res_u, res_exp, snapped_parallel)`` where ``snapped_parallel=True`` iff the
    orthogonal residual snapped to exact zero in 106-bit arithmetic (``span(x) <= span(U_p)``).
    """
    up = fp["u"]
    if up is None:
        return x_vec, x_exp, False
    x_norm = float(torch.linalg.vector_norm(x_vec))
    if x_norm == 0.0:
        return torch.zeros_like(x_vec), 0, True
    if not math.isfinite(x_norm):
        raise ValueError("NON_FINITE_VECTOR_IN_SCHUR_DEFLATION")
    _, ex = math.frexp(x_norm)
    dev = x_vec.device
    x_u = torch.ldexp(x_vec, torch.tensor(-ex, device=dev, dtype=torch.int64))
    cur_exp = x_exp + ex

    q_dd_h = fp.get("q_dd_h")
    q_dd_l = fp.get("q_dd_l")
    u_r_dd = fp.get("u_r_dd")
    if q_dd_h is not None and q_dd_l is not None and u_r_dd is not None and q_dd_h.shape[1] > 0:
        x_perp, c_tot, x_abs_sc = _dd_project_vec_fp64(q_dd_h, q_dd_l, x_u)
        uz = u_r_dd.T @ c_tot
        x_perp = torch.where(x_perp.abs() <= (1e-26 * x_abs_sc), torch.zeros_like(x_perp), x_perp)
    else:
        uz = up.T @ x_u
        x_perp = x_u - up @ uz
        uz2 = up.T @ x_perp
        x_perp = x_perp - up @ uz2
        uz = uz + uz2

    log_c = fp["log_c"]
    if float(torch.linalg.vector_norm(x_perp)) == 0.0:
        nz_u = uz.abs() > 0.0
        if not bool(nz_u.any()):
            return torch.zeros_like(x_u), 0, True
        ln2 = math.log(2.0)
        log2_terms = (log_c[nz_u] / ln2) + torch.log2(uz[nz_u].abs())
        e_c = int(math.floor(float(log2_terms.amax())))
        c_shifted = torch.exp(torch.clamp(log_c - float(e_c) * ln2, min=-745.0, max=709.0))
        res_u = up @ (c_shifted * uz)
        return res_u, cur_exp + e_c, True

    c_vec = fp["c"]
    res_u = x_perp + up @ (c_vec * uz)
    return res_u, cur_exp, False


def _col_pivoted_dd_qr_scaled_fp64(
    b_mat: Tensor,  # [N, K]
    *,
    col_scale_exps: list[int] | None = None,
    extra_col_exps: list[int] | None = None,
) -> tuple[Tensor, Tensor, list[int]]:
    """True-scale column-pivoted 106-bit MGS QR: ``b_mat * 2^extra == Q_B @ (R_hat * 2^e_B)``.

    Pivots strictly by descending true remaining scale (``log2(||rem_k||) + e_eff[k]``) so
    small dense columns NEVER beat huge sparse columns and smear dominant scales across rows
    of ``R_B`` (``P1-B5-14C2``), supporting arbitrary dyadic ``extra_col_exps`` (``P1-B5-15C``).
    """
    n_rows, k_cols = b_mat.shape
    dev = b_mat.device
    if n_rows == 0 or k_cols == 0:
        return (
            torch.zeros((n_rows, 0), device=dev, dtype=torch.float64),
            torch.zeros((0, k_cols), device=dev, dtype=torch.float64),
            [0] * k_cols,
        )
    if not bool(torch.isfinite(b_mat).all()):
        raise ValueError("NON_FINITE_FACTOR_MATRIX_IN_PRE_QR")

    b_hat = torch.zeros_like(b_mat)
    e_b: list[int] = [0] * k_cols
    e_eff: list[int] = [0] * k_cols
    rem_h = torch.zeros_like(b_mat)
    rem_l = torch.zeros_like(b_mat)
    abs_scale = torch.zeros_like(b_mat)
    active = [False] * k_cols
    for k in range(k_cols):
        sc_k = float(b_mat[:, k].abs().amax())
        if sc_k > 0.0:
            _, ek = math.frexp(sc_k)
            bk_u = torch.ldexp(b_mat[:, k], torch.tensor(-ek, device=dev, dtype=torch.int64))
            b_hat[:, k] = bk_u
            rem_h[:, k] = bk_u
            abs_scale[:, k] = bk_u.abs()
            ek_tot = ek + (int(extra_col_exps[k]) if extra_col_exps is not None else 0)
            e_b[k] = ek_tot
            e_eff[k] = ek_tot + (int(col_scale_exps[k]) if col_scale_exps is not None else 0)
            active[k] = True

    max_rk = min(n_rows, k_cols)
    q_h = torch.zeros((n_rows, max_rk), device=dev, dtype=torch.float64)
    q_l = torch.zeros((n_rows, max_rk), device=dev, dtype=torch.float64)
    r_hat = torch.zeros((max_rk, k_cols), device=dev, dtype=torch.float64)
    rk = 0

    for _ in range(max_rk):
        # Pivot strictly by descending true remaining scale (log2(||rem_k||) + e_eff[k])!
        best_col = -1
        best_norm = 0.0
        best_log2 = float("-inf")
        for k in range(k_cols):
            if not active[k]:
                continue
            nk = float(torch.linalg.vector_norm(rem_h[:, k] + rem_l[:, k]))
            if nk <= 1e-26:
                active[k] = False
                continue
            lg2_k = math.log2(nk) + float(e_eff[k])
            if lg2_k > best_log2:
                best_log2 = lg2_k
                best_norm = nk
                best_col = k
        if best_col < 0 or best_norm <= 1e-26:
            break

        vh = rem_h[:, best_col].clone()
        vl = rem_l[:, best_col].clone()
        # Re-orthogonalize pivot against existing 106-bit Q for full 106-bit accuracy
        for _ in range(2):
            for qi in range(rk):
                ph, pl = _torch_two_prod_fp64(q_h[:, qi], vh)
                pl = pl + q_h[:, qi] * vl + q_l[:, qi] * vh
                dh, dl = _torch_dd_sum_last_dim_fp64(ph, pl)
                qh_d, ql_d = _torch_two_prod_fp64(q_h[:, qi], dh)
                ql_d = ql_d + q_h[:, qi] * dl + q_l[:, qi] * dh
                sh, se = _torch_two_sum_fp64(vh, -qh_d)
                vh, vl = _torch_two_sum_fp64(sh, se + (vl - ql_d))

        nh, nl = _torch_two_prod_fp64(vh, vh)
        nl = nl + 2.0 * vh * vl
        s2h, s2l = _torch_dd_sum_last_dim_fp64(nh, nl)
        nrm = math.sqrt(max(float(s2h) + float(s2l), 0.0))
        if nrm <= 1e-26:
            active[best_col] = False
            continue

        # 106-bit Newton-Raphson unit normalization
        inv0 = 1.0 / nrm
        inv0_t = torch.tensor(inv0, device=dev, dtype=torch.float64)
        i2h_t, i2l_t = _torch_two_prod_fp64(inv0_t, inv0_t)
        p2h_t, p2l_t = _torch_two_prod_fp64(s2h, i2h_t)
        p2l_t = p2l_t + s2h * i2l_t + s2l * i2h_t
        rem_nr = (1.0 - float(p2h_t)) - float(p2l_t)
        inv_h_t, inv_l_t = _torch_two_sum_fp64(
            inv0_t, torch.tensor(0.5 * inv0 * rem_nr, device=dev, dtype=torch.float64)
        )
        qh_v, ql_v = _torch_two_prod_fp64(vh, inv_h_t.expand_as(vh))
        ql_v = ql_v + vh * inv_l_t + vl * inv_h_t
        q_h[:, rk], q_l[:, rk] = _torch_two_sum_fp64(qh_v, ql_v)

        # Project ALL active columns (including best_col) against new q[:, rk] in 106-bit
        for k in range(k_cols):
            if not active[k]:
                continue
            vh_k = rem_h[:, k]
            vl_k = rem_l[:, k]
            c_acc = torch.zeros((), device=dev, dtype=torch.float64)
            for _ in range(2):
                ph, pl = _torch_two_prod_fp64(q_h[:, rk], vh_k)
                pl = pl + q_h[:, rk] * vl_k + q_l[:, rk] * vh_k
                dh, dl = _torch_dd_sum_last_dim_fp64(ph, pl)
                c_acc = c_acc + (dh + dl)
                qh_d, ql_d = _torch_two_prod_fp64(q_h[:, rk], dh)
                ql_d = ql_d + q_h[:, rk] * dl + q_l[:, rk] * dh
                sh, se = _torch_two_sum_fp64(vh_k, -qh_d)
                vh_k, vl_k = _torch_two_sum_fp64(sh, se + (vl_k - ql_d))
            r_hat[rk, k] = c_acc
            abs_scale[:, k] = abs_scale[:, k] + q_h[:, rk].abs() * c_acc.abs()
            res_k = vh_k + vl_k
            # Componentwise 106-bit cancellation snap (preserves multi-scale genuine entries!)
            zero_mask = res_k.abs() <= (1e-26 * abs_scale[:, k])
            if bool(zero_mask.all()) or k == best_col:
                rem_h[:, k].zero_()
                rem_l[:, k].zero_()
                active[k] = False
            else:
                rem_h[:, k] = torch.where(zero_mask, torch.zeros_like(vh_k), vh_k)
                rem_l[:, k] = torch.where(zero_mask, torch.zeros_like(vl_k), vl_k)
        rk += 1

    return q_h[:, :rk], r_hat[:rk, :], e_b


def _factor_neutralize_schur_factorize_single(
    b_dm: Tensor,
    ridge_lambda: float,
    *,
    col_exponents: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Exact scale-bucketed Schur-complement SVD factorization of (I + (1/lam) B B^T)^{-1}.

    Preserves the EXACT original per-direction ridge penalty with ZERO artificial clamping
    (``P1-B5-8``, ``P1-B5-14A``, ``P1-B5-14C``):
    - Supports arbitrary per-column base-2 exponents ``col_exponents`` so ``V`` never overflows
      FP64 even when ``||V|| > 1e308``.
    - Uses dynamic re-bucketing + 106-bit compensated MGS QR deflation so collinear multi-bucket
      columns NEVER inject 53-bit orthogonal phantom factors.
    """
    k_fac = int(b_dm.shape[-1])
    if k_fac == 0:
        return []
    if not bool(torch.isfinite(b_dm).all()):
        raise ValueError("NON_FINITE_FACTOR_MATRIX_IN_SCHUR_SVD")
    dev = b_dm.device
    exps_in = [0] * k_fac if col_exponents is None else [int(e) for e in col_exponents]
    if len(exps_in) != k_fac:
        raise ValueError(f"col_exponents length {len(exps_in)} != K={k_fac}")

    # Track active remaining columns with original + deflated (unit_vec, exp) pairs
    orig_b_u = torch.zeros_like(b_dm)
    orig_b_exps: list[int] = [0] * k_fac
    rem_cols: list[dict[str, Any]] = []
    for j in range(k_fac):
        col_j = b_dm[:, j]
        sc_j = float(col_j.abs().amax())
        if sc_j > 0.0:
            _, ej = math.frexp(sc_j)
            u_j = torch.ldexp(col_j, torch.tensor(-ej, device=dev, dtype=torch.int64))
            e_tot_j = exps_in[j] + ej
            orig_b_u[:, j] = u_j
            orig_b_exps[j] = e_tot_j
            rem_cols.append(
                {
                    "idx": j,
                    "orig_u": u_j,
                    "orig_exp": e_tot_j,
                    "cur_u": u_j.clone(),
                    "cur_exp": e_tot_j,
                    "contained_in": set(),
                }
            )
    if not rem_cols:
        return []

    ln2 = math.log(2.0)
    half_log_lam = 0.5 * math.log(float(ridge_lambda))
    bucket_gap_log2 = math.log2(1e4)
    factors: list[dict[str, Any]] = []
    # Materialize unscaled b_dm_full only when all column exponents fit safely in FP64
    max_abs_orig_exp = max(abs(c["orig_exp"]) for c in rem_cols)
    b_dm_full_safe: Tensor | None = None
    if max_abs_orig_exp <= 300:
        if col_exponents is None:
            b_dm_full_safe = b_dm
        else:
            exp_t = torch.tensor(exps_in, device=dev, dtype=torch.int64).unsqueeze(0)
            b_dm_full_safe = torch.ldexp(b_dm, exp_t)

    bi = 0
    while rem_cols:
        # Filter strictly non-zero remaining columns and sort by true log2 scale
        active_rem: list[tuple[float, dict[str, Any]]] = []
        for entry in rem_cols:
            sc_c = float(entry["cur_u"].abs().amax())
            if sc_c > 0.0:
                if not math.isfinite(sc_c):
                    raise ValueError("NON_FINITE_FACTOR_MATRIX_IN_SCHUR_SVD")
                active_rem.append((math.log2(sc_c) + float(entry["cur_exp"]), entry))
        if not active_rem:
            break
        active_rem.sort(key=lambda pair: pair[0], reverse=True)
        top_log2 = active_rem[0][0]
        cur_entries: list[dict[str, Any]] = []
        next_rem: list[dict[str, Any]] = []
        for lg2, entry in active_rem:
            if (top_log2 - lg2) <= bucket_gap_log2:
                cur_entries.append(entry)
            else:
                next_rem.append(entry)

        idxs = [e["idx"] for e in cur_entries]
        e_anchor = max(int(e["cur_exp"]) for e in cur_entries)
        cols_aligned = [
            torch.ldexp(
                e["cur_u"],
                torch.tensor(int(e["cur_exp"]) - e_anchor, device=dev, dtype=torch.int64),
            )
            for e in cur_entries
        ]
        b_cur = torch.stack(cols_aligned, dim=-1)
        b_scale = float(b_cur.abs().amax())
        if b_scale == 0.0:
            rem_cols = next_rem
            continue
        if not math.isfinite(b_scale):
            raise ValueError("NON_FINITE_FACTOR_MATRIX_IN_SCHUR_SVD")

        _, e_b = math.frexp(b_scale)
        b_scaled = torch.ldexp(b_cur, torch.tensor(-e_b, device=dev, dtype=torch.int64))
        e_total = e_b + e_anchor
        log_b_scale = float(e_total) * ln2

        u_k, s_k, vh_k = torch.linalg.svd(b_scaled, full_matrices=False)
        s0_val = float(s_k[0]) if s_k.numel() > 0 else 0.0
        log_alpha_top = math.log(max(s0_val, 1e-300)) + log_b_scale - half_log_lam
        strong_damp = log_alpha_top > math.log(1e4)
        # P1-B5-14D: Exclude trivial exact/numerical zero singular values (e.g. demeaned B
        # with K >= N ALWAYS has rank <= N-1 so s_k[-1] == 0!) from near_collinear!
        sv_zero_tol = float(max(b_scaled.shape)) * 16.0 * float(np.finfo(np.float64).eps) * s0_val
        nz_sv = s_k[s_k > sv_zero_tol]
        near_collinear = (
            b_scaled.shape[1] >= 2 and int(nz_sv.numel()) >= 2 and float(nz_sv[-1]) < 1e-4 * s0_val
        )

        q_dd_h: Tensor | None = None
        q_dd_l: Tensor | None = None
        u_r_dd: Tensor | None = None
        # P1-B5-8 + P1-B5-14C: Upgrade to 106-bit compensated MGS QR + SVD(R) whenever a bucket
        # has near-collinear columns OR strong damping (min(c_k) < 1e-4, incl. 1-col buckets!).
        if near_collinear or (
            strong_damp and min(int(b_scaled.shape[0]), int(b_scaled.shape[1])) <= 128
        ):
            q_dd_h, q_dd_l, r_dd = _dd_qr_mgs_fp64(b_scaled)
            if q_dd_h.shape[1] > 0:
                u_r_dd, s_k, vh_k = torch.linalg.svd(r_dd, full_matrices=False)
                u_k = q_dd_h @ u_r_dd
                nz_s = s_k > (1e-27 * s_k[:1])
            else:
                nz_s = torch.zeros_like(s_k, dtype=torch.bool)
        else:
            s0 = s_k[:1]
            bv_norms = torch.linalg.vector_norm(b_scaled @ vh_k.T, dim=0)
            tol_s = float(max(b_scaled.shape)) * float(np.finfo(np.float64).eps) * s0
            nz_s = (s_k > tol_s) & (bv_norms > 0.0)

        s_safe = torch.where(nz_s, s_k, torch.ones_like(s_k))
        log_alpha = torch.log(s_safe) + log_b_scale - half_log_lam
        # Exact keep = 1 / (1 + alpha^2), log_keep = logsigmoid(-2*log_alpha), log_c = 0.5*log_keep
        log_keep_k = torch.where(nz_s, F.logsigmoid(-2.0 * log_alpha), torch.zeros_like(s_k))
        keep_k = torch.where(nz_s, torch.sigmoid(-2.0 * log_alpha), torch.ones_like(s_k))
        shrink_k = torch.where(nz_s, torch.sigmoid(2.0 * log_alpha), torch.zeros_like(s_k))
        log_c_k = 0.5 * log_keep_k
        c_k = torch.where(nz_s, torch.exp(torch.clamp(log_c_k, min=-745.0)), torch.ones_like(s_k))
        one_minus_c = shrink_k / (1.0 + c_k)
        log_phi_k = torch.where(
            nz_s,
            log_alpha + F.logsigmoid(-2.0 * log_alpha) - half_log_lam,
            torch.full_like(s_k, float("-inf")),
        )
        # Symmetric sweep weight psi_k = alpha_k / (sqrt(lam) * sqrt(1 + alpha_k^2)) (P1-B5-14C1)
        log_psi_k = torch.where(
            nz_s,
            log_alpha + 0.5 * F.logsigmoid(-2.0 * log_alpha) - half_log_lam,
            torch.full_like(s_k, float("-inf")),
        )
        phi_k = torch.where(
            nz_s & (log_phi_k > -745.0),
            torch.exp(torch.clamp(log_phi_k, max=709.0)),
            torch.zeros_like(s_k),
        )

        # Subspace relationships vs earlier buckets for exact 0-leakage multi-scale sweep
        contained_in: frozenset[int] = (
            frozenset.intersection(*(frozenset(e["contained_in"]) for e in cur_entries))
            if cur_entries
            else frozenset()
        )
        orth_to: set[int] = set()
        for prev_i, fp_prev in enumerate(factors):
            up_prev = fp_prev["u"]
            if up_prev is None:
                continue
            q_prev_h = fp_prev.get("q_dd_h")
            q_prev_l = fp_prev.get("q_dd_l")
            is_orth = True
            for ci in range(int(u_k.shape[1])):
                col_u = u_k[:, ci]
                if q_prev_h is not None and q_prev_l is not None and q_prev_h.shape[1] > 0:
                    _, c_pr, _ = _dd_project_vec_fp64(q_prev_h, q_prev_l, col_u)
                    # P1-B5-14C1: Dot-product cancellation-scale test (never misclassify
                    # exact small coupling like 1e-50 with dot_scale=1e-50 as orthogonal!)
                    dot_scales = q_prev_h.abs().T @ col_u.abs()
                    if bool(((c_pr != 0.0) & (c_pr.abs() > (1e-26 * dot_scales))).any()):
                        is_orth = False
                        break
                else:
                    dots_p = up_prev.T @ col_u
                    dot_scales = up_prev.abs().T @ col_u.abs()
                    if bool(((dots_p != 0.0) & (dots_p.abs() > (1e-14 * dot_scales))).any()):
                        is_orth = False
                        break
            if is_orth:
                orth_to.add(prev_i)

        orig_u_mat = torch.stack([e["orig_u"] for e in cur_entries], dim=-1)
        orig_exps = [int(e["orig_exp"]) for e in cur_entries]
        f_entry: dict[str, Any] = {
            "idxs": idxs,
            "orig_u": orig_u_mat,
            "orig_exps": orig_exps,
            "orig_b_u": orig_b_u if bi == 0 else None,
            "orig_b_exps": orig_b_exps if bi == 0 else None,
            "b_scale": b_scale,
            "u": u_k,
            "vh": vh_k,
            "nz_s": nz_s,
            "keep": keep_k,
            "log_keep": log_keep_k,
            "c": c_k,
            "log_c": log_c_k,
            "one_minus_c": one_minus_c,
            "phi": phi_k,
            "log_phi": log_phi_k,
            "log_psi": log_psi_k,
            "contained_in": contained_in,
            "orth_to": frozenset(orth_to),
            "q_dd_h": q_dd_h,
            "q_dd_l": q_dd_l,
            "u_r_dd": u_r_dd,
            "near_collinear": bool(near_collinear),
            "b_dm_full": b_dm_full_safe if bi == 0 else None,
            "ridge_lambda": float(ridge_lambda),
        }
        factors.append(f_entry)

        # Deflate EVERY remaining column by M_{bi}^{1/2} in 106-bit + log-scale arithmetic!
        for entry in next_rem:
            new_u, new_exp, snapped_par = _apply_bucket_m_half_scaled_vec(
                f_entry, entry["cur_u"], int(entry["cur_exp"])
            )
            entry["cur_u"] = new_u
            entry["cur_exp"] = new_exp
            if snapped_par:
                entry["contained_in"].add(bi)
        rem_cols = next_rem
        bi += 1
    return factors


def _factor_neutralize_schur_solve_scaled_single(
    z_dm: Tensor,
    factors: list[dict[str, Any]],
    k_fac: int,
    *,
    z_exp: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Solve ``(r, th_u, th_e)`` where ``r = M (z*2^z_exp)`` and ``theta = ldexp(th_u, th_e)``."""
    dev = z_dm.device
    th_u = torch.zeros(k_fac, device=dev, dtype=torch.float64)
    th_e = torch.zeros(k_fac, device=dev, dtype=torch.int64)
    if not factors:
        if z_exp == 0:
            return z_dm.clone(), th_u, th_e
        return (
            torch.ldexp(z_dm, torch.tensor(z_exp, device=dev, dtype=torch.int64)),
            th_u,
            th_e,
        )

    if not bool(torch.isfinite(z_dm).all()):
        return (
            torch.full_like(z_dm, float("nan")),
            torch.full((k_fac,), float("nan"), device=dev, dtype=torch.float64),
            th_e,
        )

    z_scale = float(z_dm.abs().amax())
    if z_scale == 0.0:
        return torch.zeros_like(z_dm), th_u, th_e
    _, ez = math.frexp(z_scale)
    z_u = torch.ldexp(z_dm, torch.tensor(-ez, device=dev, dtype=torch.int64))
    z_exp_tot = int(z_exp) + ez
    ln2 = math.log(2.0)

    def _emit_theta_bucket(
        fk: dict[str, Any],
        uz_u: Tensor,
        uz_exps: list[int],
    ) -> tuple[Tensor, int]:
        """Compute scaled ``(theta_k_unit, e_th_k)`` for bucket ``fk`` without underflow."""
        nz_s = fk["nz_s"]
        log_phi = fk["log_phi"]
        rk = int(uz_u.shape[0])
        active_log2: list[float] = []
        for j in range(rk):
            if bool(nz_s[j]) and float(uz_u[j]) != 0.0:
                active_log2.append(
                    float(log_phi[j]) / ln2 + float(uz_exps[j]) + math.log2(abs(float(uz_u[j])))
                )
        if not active_log2:
            return torch.zeros(len(fk["idxs"]), device=dev, dtype=torch.float64), 0
        e_th = int(math.floor(max(active_log2)))
        uz_exp_t = torch.tensor(uz_exps, device=dev, dtype=torch.float64)
        log_coeff = torch.where(
            nz_s,
            log_phi + (uz_exp_t - float(e_th)) * ln2,
            torch.full_like(log_phi, float("-inf")),
        )
        coeff = torch.where(
            nz_s & (log_coeff > -745.0),
            torch.exp(torch.clamp(log_coeff, max=709.0)) * uz_u,
            torch.zeros_like(uz_u),
        )
        return fk["vh"].T @ coeff, e_th

    n_b = len(factors)
    if n_b == 1:
        f0 = factors[0]
        if f0["u"] is None:
            r_id = (
                z_dm.clone()
                if z_exp == 0
                else torch.ldexp(z_dm, torch.tensor(z_exp, device=dev, dtype=torch.int64))
            )
            return r_id, th_u, th_e
        u0 = f0["u"]
        q_dd_h = f0.get("q_dd_h")
        q_dd_l = f0.get("q_dd_l")
        u_r_dd = f0.get("u_r_dd")
        keep0 = f0["keep"]
        log_keep0 = f0["log_keep"]
        nz_s0 = f0["nz_s"]
        if q_dd_h is not None and q_dd_l is not None and u_r_dd is not None and q_dd_h.shape[1] > 0:
            z_perp, c_tot, z_abs_sc = _dd_project_vec_fp64(q_dd_h, q_dd_l, z_u)
            uz = u_r_dd.T @ c_tot
            z_norm = float(torch.linalg.vector_norm(z_u))
            zp_norm = float(torch.linalg.vector_norm(z_perp))
            min_keep = float(keep0.amin()) if keep0.numel() > 0 else 1.0
            orig_b_u0 = f0.get("orig_b_u")
            orig_b_e0 = f0.get("orig_b_exps")
            if (
                orig_b_u0 is not None
                and orig_b_e0 is not None
                and z_norm > 0.0
                and min_keep < 1e-12
                and zp_norm <= 1e-12 * z_norm
                and min(int(orig_b_u0.shape[0]), k_fac) <= 256
            ):
                return _solve_ridge_dec_scaled_single(
                    orig_b_u0,
                    orig_b_e0,
                    z_u,
                    z_exp_tot,
                    float(f0["ridge_lambda"]),
                    cache_dict=f0,
                )
            z_perp = torch.where(
                z_perp.abs() <= (1e-26 * z_abs_sc), torch.zeros_like(z_perp), z_perp
            )
        else:
            uz = u0.T @ z_u
            z_perp = z_u - u0 @ uz
            min_keep = float(keep0.amin()) if keep0.numel() > 0 else 1.0
            if min_keep < 1e-8:
                uz2 = u0.T @ z_perp
                z_perp = z_perp - u0 @ uz2
                uz = uz + uz2
                z_norm = float(torch.linalg.vector_norm(z_u))
                zp_norm = float(torch.linalg.vector_norm(z_perp))
                orig_b_u0 = f0.get("orig_b_u")
                orig_b_e0 = f0.get("orig_b_exps")
                if (
                    orig_b_u0 is not None
                    and orig_b_e0 is not None
                    and z_norm > 0.0
                    and min_keep < 1e-12
                    and zp_norm <= 1e-12 * z_norm
                    and min(int(orig_b_u0.shape[0]), k_fac) <= 256
                ):
                    return _solve_ridge_dec_scaled_single(
                        orig_b_u0,
                        orig_b_e0,
                        z_u,
                        z_exp_tot,
                        float(f0["ridge_lambda"]),
                        cache_dict=f0,
                    )

        log_keep_z = log_keep0 + float(z_exp_tot) * ln2
        keep_z = torch.where(
            nz_s0 & (log_keep_z > -745.0),
            torch.exp(torch.clamp(log_keep_z, max=709.0)),
            torch.where(
                ~nz_s0,
                torch.full_like(
                    keep0, math.ldexp(1.0, min(z_exp_tot, 1020)) if z_exp_tot > -1075 else 0.0
                ),
                torch.zeros_like(keep0),
            ),
        )
        z_perp_out = (
            torch.ldexp(
                z_perp,
                torch.tensor(max(-1100, min(1020, z_exp_tot)), device=dev, dtype=torch.int64),
            )
            if float(z_perp.abs().amax()) > 0.0
            else torch.zeros_like(z_perp)
        )
        r_out = z_perp_out + u0 @ (keep_z * uz)
        th_b_u, e_th_b = _emit_theta_bucket(f0, uz, [z_exp_tot] * int(uz.shape[0]))
        idx_t = torch.tensor(f0["idxs"], device=dev, dtype=torch.long)
        th_u.index_copy_(0, idx_t, th_b_u)
        th_e.index_fill_(0, idx_t, int(e_th_b))
        return r_out, th_u, th_e

    # P1-B5-14C1 + P1-B5-14D: Unified C-accelerated _decimal multi-bucket ridge solve
    # (no 48-dim cliff, sub-ms on sparse blocks up to d=2048, ~12-45ms dense up to d=256)!
    orig_b_u_mb = factors[0].get("orig_b_u")
    orig_b_exps_mb = factors[0].get("orig_b_exps")
    if orig_b_u_mb is not None and orig_b_exps_mb is not None:
        nr_mb = int(orig_b_u_mb.shape[0])
        d_mb = min(nr_mb, k_fac)
        use_dec_mb = (d_mb <= 256 and nr_mb * k_fac <= 65536) or (
            d_mb <= 2048 and int((orig_b_u_mb != 0.0).sum().item()) <= 8 * max(nr_mb, k_fac)
        )
        if use_dec_mb:
            return _solve_ridge_dec_scaled_single(
                orig_b_u_mb,
                orig_b_exps_mb,
                z_u,
                z_exp_tot,
                float(factors[0]["ridge_lambda"]),
                cache_dict=factors[0],
            )

    # Multi-bucket cancellation-free symmetric factored Schur sweep (large-scale > 48 fallback):
    # r = M_0^{1/2} ... M_{b-1}^{1/2} M_{b-1}^{1/2} ... M_0^{1/2} z (ZERO rhs - B_k @ theta_k!)
    # Carrying multi-scale state terms [(vec_u, exp_i, orth_buckets)] prevents O(1) orthogonal
    # survivors from ever swallowing O(c_k) damped parallel components!
    def _emit_theta_bucket_logw(
        fk: dict[str, Any],
        log_w: Tensor,
        uz_u: Tensor,
        uz_exps: list[int],
    ) -> tuple[Tensor, int]:
        nz_s = fk["nz_s"]
        rk = int(uz_u.shape[0])
        active_log2: list[float] = []
        for j in range(rk):
            if bool(nz_s[j]) and float(uz_u[j]) != 0.0:
                active_log2.append(
                    float(log_w[j]) / ln2 + float(uz_exps[j]) + math.log2(abs(float(uz_u[j])))
                )
        if not active_log2:
            return torch.zeros(len(fk["idxs"]), device=dev, dtype=torch.float64), 0
        e_th = int(math.floor(max(active_log2)))
        uz_exp_t = torch.tensor(uz_exps, device=dev, dtype=torch.float64)
        log_coeff = torch.where(
            nz_s,
            log_w + (uz_exp_t - float(e_th)) * ln2,
            torch.full_like(log_w, float("-inf")),
        )
        coeff = torch.where(
            nz_s & (log_coeff > -745.0),
            torch.exp(torch.clamp(log_coeff, max=709.0)) * uz_u,
            torch.zeros_like(uz_u),
        )
        return fk["vh"].T @ coeff, e_th

    def _compress_state(
        terms: list[tuple[Tensor, int, frozenset[int]]],
    ) -> list[tuple[Tensor, int, frozenset[int]]]:
        """Merge terms sharing identical orth_set within 8 exponent bits; never mix scales."""
        if len(terms) <= 1:
            return terms
        by_orth: dict[frozenset[int], list[tuple[Tensor, int]]] = {}
        for vu, ei, oset in terms:
            sc = float(vu.abs().amax())
            if sc == 0.0:
                continue
            _, ev = math.frexp(sc)
            by_orth.setdefault(oset, []).append(
                (torch.ldexp(vu, torch.tensor(-ev, device=dev, dtype=torch.int64)), ei + ev)
            )
        out: list[tuple[Tensor, int, frozenset[int]]] = []
        for oset, lst in by_orth.items():
            lst.sort(key=lambda pair: pair[1], reverse=True)
            cur_v, cur_e = lst[0]
            for vn, en in lst[1:]:
                if (cur_e - en) <= 8:
                    cur_v = cur_v + torch.ldexp(
                        vn, torch.tensor(en - cur_e, device=dev, dtype=torch.int64)
                    )
                else:
                    sc_c = float(cur_v.abs().amax())
                    if sc_c > 0.0:
                        _, ec = math.frexp(sc_c)
                        out.append(
                            (
                                torch.ldexp(
                                    cur_v, torch.tensor(-ec, device=dev, dtype=torch.int64)
                                ),
                                cur_e + ec,
                                oset,
                            )
                        )
                    cur_v, cur_e = vn, en
            sc_c = float(cur_v.abs().amax())
            if sc_c > 0.0:
                _, ec = math.frexp(sc_c)
                out.append(
                    (
                        torch.ldexp(cur_v, torch.tensor(-ec, device=dev, dtype=torch.int64)),
                        cur_e + ec,
                        oset,
                    )
                )
        return out

    def _project_vec_on_bucket(fk: dict[str, Any], vec_u: Tensor) -> tuple[Tensor, Tensor]:
        q_dd_h = fk.get("q_dd_h")
        q_dd_l = fk.get("q_dd_l")
        u_r_dd = fk.get("u_r_dd")
        uk = fk["u"]
        if q_dd_h is not None and q_dd_l is not None and u_r_dd is not None and q_dd_h.shape[1] > 0:
            v_perp, c_tot, v_abs_sc = _dd_project_vec_fp64(q_dd_h, q_dd_l, vec_u)
            uz = u_r_dd.T @ c_tot
            v_perp = torch.where(
                v_perp.abs() <= (1e-26 * v_abs_sc), torch.zeros_like(v_perp), v_perp
            )
            return v_perp, uz
        uz = uk.T @ vec_u
        v_perp = vec_u - uk @ uz
        uz2 = uk.T @ v_perp
        v_perp = v_perp - uk @ uz2
        uz = uz + uz2
        return v_perp, uz

    def _apply_m_half_state(
        fk: dict[str, Any],
        b_idx: int,
        state: list[tuple[Tensor, int, frozenset[int]]],
    ) -> list[tuple[Tensor, int, frozenset[int]]]:
        uk = fk["u"]
        if uk is None or float(fk["one_minus_c"].abs().amax()) == 0.0:
            return state
        contained_in: frozenset[int] = fk["contained_in"]
        orth_to: frozenset[int] = fk["orth_to"]
        log_c = fk["log_c"]
        next_terms: list[tuple[Tensor, int, frozenset[int]]] = []
        for vu, ei, oset in state:
            if (b_idx in oset) or bool(oset & contained_in):
                next_terms.append((vu, ei, oset))
                continue
            v_perp, uz = _project_vec_on_bucket(fk, vu)
            # Only earlier buckets strictly orthogonal to U_{b_idx} survive an oblique split!
            kept_orth = oset & orth_to
            if float(v_perp.abs().amax()) > 0.0:
                sc_p = float(v_perp.abs().amax())
                _, ep = math.frexp(sc_p)
                next_terms.append(
                    (
                        torch.ldexp(v_perp, torch.tensor(-ep, device=dev, dtype=torch.int64)),
                        ei + ep,
                        kept_orth | {b_idx},
                    )
                )
            nz_u = uz.abs() > 0.0
            if bool(nz_u.any()):
                log2_terms = (log_c[nz_u] / ln2) + torch.log2(uz[nz_u].abs())
                e_c = int(math.floor(float(log2_terms.amax())))
                c_shifted = torch.exp(torch.clamp(log_c - float(e_c) * ln2, min=-745.0, max=709.0))
                v_par = uk @ (c_shifted * uz)
                sc_par = float(v_par.abs().amax())
                if sc_par > 0.0:
                    _, epar = math.frexp(sc_par)
                    next_terms.append(
                        (
                            torch.ldexp(v_par, torch.tensor(-epar, device=dev, dtype=torch.int64)),
                            ei + e_c + epar,
                            kept_orth,
                        )
                    )
        return _compress_state(next_terms)

    def _project_state_onto_u(
        fk: dict[str, Any],
        b_idx: int,
        state: list[tuple[Tensor, int, frozenset[int]]],
    ) -> tuple[Tensor, list[int]]:
        uk = fk["u"]
        rk = int(uk.shape[1])
        contained_in: frozenset[int] = fk["contained_in"]
        per_dir_terms: list[list[tuple[float, int]]] = [[] for _ in range(rk)]
        for vu, ei, oset in state:
            if (b_idx in oset) or bool(oset & contained_in):
                continue
            _, uz = _project_vec_on_bucket(fk, vu)
            for j in range(rk):
                val_j = float(uz[j])
                if val_j != 0.0:
                    per_dir_terms[j].append((val_j, ei))
        uz_u = torch.zeros(rk, device=dev, dtype=torch.float64)
        uz_exps: list[int] = [0] * rk
        for j in range(rk):
            lst_j = per_dir_terms[j]
            if not lst_j:
                continue
            e_max = max(e_t + math.frexp(abs(v_t))[1] for v_t, e_t in lst_j)
            acc = 0.0
            for v_t, e_t in lst_j:
                sh = e_t - e_max
                if sh > -1100:
                    acc += math.ldexp(v_t, sh)
            if acc != 0.0:
                ma, ea = math.frexp(abs(acc))
                uz_u[j] = ma if acc > 0.0 else -ma
                uz_exps[j] = e_max + ea
        return uz_u, uz_exps

    state: list[tuple[Tensor, int, frozenset[int]]] = [(z_u, z_exp_tot, frozenset())]
    # Forward sweep: y^{(b)} = M_{b-1}^{1/2} ... M_0^{1/2} z
    for bi in range(n_b):
        state = _apply_m_half_state(factors[bi], bi, state)
    # Backward sweep: emit exact theta_k = (1/lam) B_k^T r = V_k diag(psi_k) U_k^T v^{(k+1)},
    # then propagate v^{(k)} = M_k^{1/2} v^{(k+1)}
    for bi in range(n_b - 1, -1, -1):
        fk = factors[bi]
        if fk["u"] is None:
            continue
        uz_u_bi, uz_exps_bi = _project_state_onto_u(fk, bi, state)
        th_b_u, e_th_b = _emit_theta_bucket_logw(fk, fk["log_psi"], uz_u_bi, uz_exps_bi)
        idx_t = torch.tensor(fk["idxs"], device=dev, dtype=torch.long)
        th_u.index_copy_(0, idx_t, th_b_u)
        th_e.index_fill_(0, idx_t, int(e_th_b))
        state = _apply_m_half_state(fk, bi, state)

    # Reconstruct r = v^{(0)} cleanly from scale-separated terms (ascending exponent order)
    r_out = torch.zeros_like(z_dm)
    for vu, ei, _ in sorted(state, key=lambda item: item[1]):
        if ei > -1100:
            r_out = r_out + torch.ldexp(
                vu, torch.tensor(min(1020, ei), device=dev, dtype=torch.int64)
            )
    return r_out, th_u, th_e


class _SelfAdjointNeutralizeFn(torch.autograd.Function):
    """Exact self-adjoint ridge factor neutralization with analytic VJP w.r.t. scores & B."""

    @staticmethod
    def forward(
        ctx: Any,
        s_clean: Tensor,
        b_clean: Tensor,
        m_bool: Tensor,
        denom: Tensor,
        has_active: Tensor,
        ridge_lambda: float,
    ) -> Tensor:
        bsz, n_assets, k_fac = b_clean.shape

        with torch.no_grad():
            # P1-B5-14C1 + P1-B5-15C: Overflow- & subnormal-proof anchored demeaning (NEVER call
            # torch.ldexp(b_dm_pre, b_dm_exp) into subnormal/overflow FP64; keep scaled pairs!)
            v_dm, s_exp = _anchored_demean_scaled_fp64(
                s_clean, m_bool, denom, has_active, renorm_unit=True
            )
            b_dm_pre, b_dm_exp = _anchored_demean_scaled_fp64(
                b_clean, m_bool, denom, has_active, renorm_unit=True
            )
            sqrt_lam_log10 = 0.5 * _log10_abs_fp64(float(ridge_lambda))

            r_list: list[Tensor] = []
            ty_u_list: list[Tensor] = []
            ty_e_list: list[Tensor] = []
            factors_batch: list[list[dict[str, Any]]] = []
            exact_cache_batch: list[dict[str, Any] | None] = []
            out_list: list[Tensor] = []
            for bi in range(bsz):
                m_cnt_bi = int(m_bool[bi].sum().item())
                d_bi = min(m_cnt_bi, k_fac)
                b_exps_bi = [int(v) for v in b_dm_exp[bi, 0].tolist()]
                in_dec_env = (
                    bool(has_active[bi, 0].item())
                    and m_cnt_bi >= 2
                    and (
                        (d_bi <= 256 and m_cnt_bi * k_fac <= 65536)
                        or (
                            d_bi <= 2048
                            and int((b_dm_pre[bi] != 0.0).sum().item()) <= 8 * max(m_cnt_bi, k_fac)
                        )
                    )
                )
                # Fast O(N*K) scale pre-check directly in (b_dm_pre, b_exps_bi) log10 space!
                fast_dec = False
                if in_dec_env:
                    c_sc_l = b_dm_pre[bi].abs().amax(dim=0).cpu().tolist()
                    nz_lgs = [
                        _log10_abs_fp64(float(c_sc_l[c])) + float(b_exps_bi[c]) * _DEC_LOG10_2
                        for c in range(k_fac)
                        if float(c_sc_l[c]) > 0.0
                    ]
                    if nz_lgs:
                        lg_max = max(nz_lgs)
                        lg_min = min(nz_lgs)
                        if (lg_max - sqrt_lam_log10) > 4.0 or (lg_max - lg_min) > 4.0:
                            fast_dec = True
                    # P2-B5-16E: Also catch extreme intra-column spans (max|B|/min_nz|B| > 2^27)
                    # even when ||B|| ~= sqrt(ridge_lambda) so tiny entries are never swallowed!
                    if not fast_dec and k_fac > 0:
                        b_abs_bi = b_clean[bi][m_bool[bi]].abs()
                        b_c_max = b_abs_bi.amax(dim=0)
                        b_c_nz = b_abs_bi > 0.0
                        b_c_min = torch.where(
                            b_c_nz, b_abs_bi, torch.full_like(b_abs_bi, float("inf"))
                        ).amin(dim=0)
                        valid_c = (b_c_max > 0.0) & torch.isfinite(b_c_min)
                        if bool(valid_c.any().item()):
                            _, emx = torch.frexp(
                                torch.where(valid_c, b_c_max, torch.ones_like(b_c_max))
                            )
                            _, emn = torch.frexp(
                                torch.where(valid_c, b_c_min, torch.ones_like(b_c_min))
                            )
                            if bool((((emx - emn) > 27) & valid_c).any().item()):
                                fast_dec = True
                if fast_dec:
                    fb: list[dict[str, Any]] = []
                    need_exact_bi = True
                else:
                    fb = _factor_neutralize_schur_factorize_single(
                        b_dm_pre[bi], ridge_lambda, col_exponents=b_exps_bi
                    )
                    need_exact_bi = in_dec_env and (
                        len(fb) >= 2
                        or (
                            len(fb) == 1
                            and (
                                (fb[0]["keep"].numel() > 0 and float(fb[0]["keep"].amin()) < 1e-8)
                                or bool(fb[0].get("near_collinear", False))
                            )
                        )
                    )
                if need_exact_bi:
                    out_bi, ex_cache = _exact_dfn_factor_and_solve_dec(
                        s_clean[bi], b_clean[bi], m_bool[bi], ridge_lambda
                    )
                    out_list.append(out_bi)
                    r_list.append(torch.zeros_like(v_dm[bi]))
                    ty_u_list.append(
                        torch.zeros((k_fac,), device=s_clean.device, dtype=torch.float64)
                    )
                    ty_e_list.append(
                        torch.zeros((k_fac,), device=s_clean.device, dtype=torch.int64)
                    )
                    factors_batch.append(fb)
                    exact_cache_batch.append(ex_cache)
                else:
                    r_b, ty_u_b, ty_e_b = _factor_neutralize_schur_solve_scaled_single(
                        v_dm[bi], fb, k_fac
                    )
                    r_b = torch.where(m_bool[bi], r_b, torch.zeros_like(r_b))
                    r_b = torch.where(
                        m_bool[bi], r_b - (r_b.sum() / denom[bi, 0]), torch.zeros_like(r_b)
                    )
                    r_list.append(r_b)
                    ty_u_list.append(ty_u_b)
                    ty_e_list.append(ty_e_b)
                    out_list.append(
                        torch.ldexp(r_b, s_exp[bi, 0])
                        if bool(has_active[bi, 0].item())
                        else torch.zeros_like(r_b)
                    )
                    factors_batch.append(fb)
                    exact_cache_batch.append(None)

            r_dm = torch.stack(r_list, dim=0)  # [B, N]
            ty_u_t = torch.stack(ty_u_list, dim=0)  # [B, K] (normal mantissa!)
            ty_e_t = torch.stack(ty_e_list, dim=0)  # [B, K] (exact int64 exp, subnormal-safe!)
            out = torch.stack(out_list, dim=0)

        ctx.save_for_backward(m_bool, denom, has_active, s_exp, r_dm, ty_u_t, ty_e_t)
        ctx.factors_batch = factors_batch
        ctx.exact_cache_batch = exact_cache_batch
        ctx.k_fac = k_fac
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0].to(dtype=torch.float64)
        m_bool, denom, has_active, s_exp, r_dm, ty_u_t, ty_e_t = ctx.saved_tensors
        factors_batch = ctx.factors_batch
        exact_cache_batch: list[dict[str, Any] | None] = ctx.exact_cache_batch
        k_fac = ctx.k_fac
        bsz = int(grad_out.shape[0])

        g_clean = torch.where(m_bool & has_active, grad_out, torch.zeros_like(grad_out))
        if all(c is not None for c in exact_cache_batch):
            gs_list: list[Tensor] = []
            gb_list: list[Tensor] = []
            for bi in range(bsz):
                ex_c = exact_cache_batch[bi]
                if ex_c is None:
                    raise RuntimeError(f"exact_cache_batch[{bi}] unexpectedly None")
                gs_bi, gb_bi = _exact_dfn_backward_dec(g_clean[bi], ex_c)
                gs_list.append(gs_bi)
                gb_list.append(gb_bi)
            return torch.stack(gs_list, dim=0), torch.stack(gb_list, dim=0), None, None, None, None

        g_dm, g_exp = _anchored_demean_scaled_fp64(
            g_clean, m_bool, denom, has_active, renorm_unit=True
        )

        q_list: list[Tensor] = []
        tg_u_list: list[Tensor] = []
        tg_e_list: list[Tensor] = []
        exact_gs: dict[int, Tensor] = {}
        exact_gb: dict[int, Tensor] = {}
        for bi in range(bsz):
            ex_c = exact_cache_batch[bi]
            if ex_c is not None:
                gs_bi, gb_bi = _exact_dfn_backward_dec(g_clean[bi], ex_c)
                exact_gs[bi] = gs_bi
                exact_gb[bi] = gb_bi
                q_list.append(torch.zeros_like(g_dm[bi]))
                tg_u_list.append(torch.zeros((k_fac,), device=grad_out.device, dtype=torch.float64))
                tg_e_list.append(torch.zeros((k_fac,), device=grad_out.device, dtype=torch.int64))
            elif not bool(torch.isfinite(g_clean[bi]).all()):
                q_list.append(
                    torch.where(
                        m_bool[bi],
                        torch.full_like(g_dm[bi], float("nan")),
                        torch.zeros_like(g_dm[bi]),
                    )
                )
                tg_u_list.append(
                    torch.full((k_fac,), float("nan"), device=grad_out.device, dtype=torch.float64)
                )
                tg_e_list.append(torch.zeros((k_fac,), device=grad_out.device, dtype=torch.int64))
            else:
                q_b, tg_u_b, tg_e_b = _factor_neutralize_schur_solve_scaled_single(
                    g_dm[bi], factors_batch[bi], k_fac
                )
                q_b = torch.where(m_bool[bi], q_b, torch.zeros_like(q_b))
                q_b = torch.where(
                    m_bool[bi], q_b - (q_b.sum() / denom[bi, 0]), torch.zeros_like(q_b)
                )
                q_list.append(q_b)
                tg_u_list.append(tg_u_b)
                tg_e_list.append(tg_e_b)

        q_dm = torch.stack(q_list, dim=0)  # [B, N] (scaled by 2^-g_exp)
        tg_u_t = torch.stack(tg_u_list, dim=0)  # [B, K]
        tg_e_t = torch.stack(tg_e_list, dim=0)  # [B, K]

        grad_s = torch.where(has_active & m_bool, torch.ldexp(q_dm, g_exp), torch.zeros_like(q_dm))

        # Exact subnormal- & overflow-free dL/dB = -(outer(q, theta_y) + outer(r, theta_g))!
        sg_exp = (s_exp + g_exp).unsqueeze(-1)
        term1 = _mul2_exp_overflow_safe_fp64(
            q_dm.unsqueeze(-1), ty_u_t.unsqueeze(-2), sg_exp + ty_e_t.unsqueeze(-2)
        )
        term2 = _mul2_exp_overflow_safe_fp64(
            r_dm.unsqueeze(-1), tg_u_t.unsqueeze(-2), sg_exp + tg_e_t.unsqueeze(-2)
        )
        grad_b_raw = -(term1 + term2)
        grad_b_masked = torch.where(
            (m_bool & has_active).unsqueeze(-1), grad_b_raw, torch.zeros_like(grad_b_raw)
        )
        grad_b = torch.where(
            (m_bool & has_active).unsqueeze(-1),
            grad_b_masked - (grad_b_masked.sum(dim=-2, keepdim=True) / denom.unsqueeze(-1)),
            torch.zeros_like(grad_b_masked),
        )
        for bi, gs_bi in exact_gs.items():
            grad_s[bi] = gs_bi
            grad_b[bi] = exact_gb[bi]
        return grad_s, grad_b, None, None, None, None


class _AnchoredDemeanFn(torch.autograd.Function):
    """Self-adjoint overflow-proof anchored demeaning for ``exposures=None`` (``P1-B5-14C1``).

    Handles ``s = [1e308, -1e308, 0.0]`` (zero ``ldexp(grad, +1024) = inf - inf = nan``!),
    constant offsets in BOTH ``s`` and upstream ``grad_out`` (``1e16 + [0, 2, 0]``),
    non-finite cotangent ``NaN`` propagation, and arbitrary-order ``create_graph=True``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        s_clean: Tensor,
        m_bool: Tensor,
        denom: Tensor,
        has_active: Tensor,
    ) -> Tensor:
        with torch.no_grad():
            v_dm_pre, s_raw_exp = _anchored_demean_scaled_fp64(
                s_clean, m_bool, denom, has_active, renorm_unit=False
            )
            out = torch.where(
                has_active & m_bool, torch.ldexp(v_dm_pre, s_raw_exp), torch.zeros_like(v_dm_pre)
            )
            nf_rows = ~torch.isfinite(
                torch.where(m_bool & has_active, s_clean, torch.zeros_like(s_clean))
            ).all(dim=-1, keepdim=True)
            out = torch.where(
                nf_rows & m_bool & has_active, torch.full_like(out, float("nan")), out
            )
        ctx.save_for_backward(m_bool, denom, has_active)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0].to(dtype=torch.float64)
        m_bool, denom, has_active = ctx.saved_tensors
        g_clean = torch.where(m_bool & has_active, grad_out, torch.zeros_like(grad_out))
        grad_s = _AnchoredDemeanFn.apply(g_clean, m_bool, denom, has_active)
        return grad_s, None, None, None


def differentiable_factor_neutralize_fp64(
    scores: Tensor,
    exposures: Tensor | None,
    *,
    ridge_lambda: float = 1.0,
    mask: Tensor | None = None,
) -> Tensor:
    """Rescued overflow-proof FP64 differentiable ridge factor neutralization.

    Upgrades ``dfl_net_sharpe_loss_v12_7.py::_SelfAdjointNeutralizeFn`` to batched IEEE FP64
    ``[..., N]`` with unpenalized intercept ``1``, exact scale-bucketed Schur-SVD ridge
    neutralization (ZERO artificial ridge clamping — exact on near-collinear ``A(u ± dv)``,
    multi-scale ``1e200``/``2^-1074``/``1.0``, and tiny-column VJPs!), and exact analytic
    gradients w.r.t. BOTH ``scores`` AND ``exposures``.
    """
    _assert_ieee_fp32_or_fp64(scores, "scores")
    if not math.isfinite(float(ridge_lambda)) or float(ridge_lambda) <= 0.0:
        raise ValueError(f"ridge_lambda must be finite > 0, got {ridge_lambda}")
    if scores.ndim < 1 or int(scores.shape[-1]) < 1:
        raise ValueError(f"scores must have non-empty asset dim, got {tuple(scores.shape)}")

    orig_dtype = scores.dtype
    orig_shape = scores.shape
    n_assets = int(orig_shape[-1])
    s64 = scores.to(dtype=torch.float64).reshape(-1, n_assets)
    bsz = int(s64.shape[0])
    device = s64.device

    if mask is not None:
        m_bool = mask.to(device=device, dtype=torch.bool).reshape(bsz, n_assets)
        active_s = torch.where(m_bool, s64, torch.zeros_like(s64))
        if not torch.isfinite(active_s).all():
            raise ValueError("scores contains non-finite values on active assets")
        s_clean = active_s
        m_f = m_bool.to(dtype=torch.float64)
    else:
        if not torch.isfinite(s64).all():
            raise ValueError("scores contains non-finite values")
        s_clean = s64
        m_bool = torch.ones((bsz, n_assets), device=device, dtype=torch.bool)
        m_f = torch.ones((bsz, n_assets), device=device, dtype=torch.float64)

    cnt = m_f.sum(dim=-1, keepdim=True)  # [B, 1]
    has_active = cnt > 0.0
    denom = cnt.clamp(min=1.0)

    if exposures is None or int(exposures.shape[-1]) == 0:
        out = _AnchoredDemeanFn.apply(s_clean, m_bool, denom, has_active)
        return out.reshape(orig_shape).to(dtype=orig_dtype)

    _assert_ieee_fp32_or_fp64(exposures, "exposures")
    if tuple(exposures.shape[:-1]) != tuple(orig_shape):
        raise ValueError(
            f"exposures prefix shape {tuple(exposures.shape[:-1])} != scores {tuple(orig_shape)}"
        )
    k_fac = int(exposures.shape[-1])
    b64 = exposures.to(device=device, dtype=torch.float64).reshape(bsz, n_assets, k_fac)
    b_clean = torch.where(m_bool.unsqueeze(-1), b64, torch.zeros_like(b64))
    if not torch.isfinite(b_clean).all():
        raise ValueError("exposures contains non-finite values on active assets")

    out = _SelfAdjointNeutralizeFn.apply(
        s_clean, b_clean, m_bool, denom, has_active, float(ridge_lambda)
    )
    return out.reshape(orig_shape).to(dtype=orig_dtype)


def smooth_prox_l1_impact32(
    z: Tensor,
    w_prev: Tensor,
    *,
    c_l1: Tensor | float = 0.0,
    eta_impact32: Tensor | float = 0.0,
    eps_abs: float = 1e-4,
    tau_soft: float = 1e-3,
    eps_root: float = 1e-4,
) -> Tensor:
    """C^inf Charbonnier-smoothed L1 + 3/2-impact proximal no-trade zone around ``w_prev``.

    Upgrades ``metacognitive_agent.py::_prox_l1_impact32`` & ``fredholm_kkt.py::prox_32_box``
    to a globally C^inf operator (zero kink at ``d == 0`` and ``|d| == c_l1``) using the
    cancellation-free conjugate root ``u = 2*r / (sqrt(b^2 + 4*r + eps2^2) + sqrt(b^2 + eps2^2))``.
    Guaranteed contractive toward ``w_prev`` (``|w_tilde - w_prev| <= |z - w_prev|``),
    overflow-free up to ``eta_impact32 = DBL_MAX`` (``P3-P1-7``), and passes native FP64
    ``torch.autograd.gradcheck`` even at exact ``d == 0`` and deadband edge.
    """
    _assert_ieee_fp32_or_fp64(z, "z")
    _assert_ieee_fp32_or_fp64(w_prev, "w_prev")
    if z.shape != w_prev.shape:
        raise ValueError(f"z shape {tuple(z.shape)} != w_prev shape {tuple(w_prev.shape)}")
    if eps_abs <= 0.0 or tau_soft <= 0.0 or eps_root <= 0.0:
        raise ValueError("Smoothing eps_abs, tau_soft, eps_root must be > 0")

    orig_dtype = z.dtype
    z64 = z.to(dtype=torch.float64)
    wp64 = w_prev.to(device=z64.device, dtype=torch.float64)
    if isinstance(c_l1, Tensor):
        _assert_ieee_fp32_or_fp64(c_l1, "c_l1")
    if isinstance(eta_impact32, Tensor):
        _assert_ieee_fp32_or_fp64(eta_impact32, "eta_impact32")
    c64 = (
        c_l1.to(device=z64.device, dtype=torch.float64)
        if isinstance(c_l1, Tensor)
        else torch.as_tensor(float(c_l1), device=z64.device, dtype=torch.float64)
    )
    eta64 = (
        eta_impact32.to(device=z64.device, dtype=torch.float64)
        if isinstance(eta_impact32, Tensor)
        else torch.as_tensor(float(eta_impact32), device=z64.device, dtype=torch.float64)
    )

    d = z64 - wp64
    e1_t = torch.full_like(d, float(eps_abs))
    e2_t = torch.full_like(d, float(eps_root))
    a = torch.hypot(d, e1_t)
    # Strictly >= 0 and == 0 iff d == 0, C^inf everywhere (no clamp, zero overflow up to ±1e300!)
    r = _cinf_softplus_tau(a - c64, float(tau_soft)) - _cinf_softplus_tau(
        e1_t - c64, float(tau_soft)
    )
    # P3-P1-7: Prescale eta64 BEFORE multiplying by 1.5 so eta = 1.3e308 NEVER overflows 1.5*eta!
    eta_abs_d = eta64.detach().abs()
    r_sqrt_d = 2.0 * torch.sqrt(torch.clamp(r.detach(), min=1.0))
    m_scale = torch.maximum(torch.maximum(eta_abs_d, e2_t), r_sqrt_d)
    b_hat = 1.5 * (eta64 / m_scale)
    e2_hat = e2_t / m_scale
    s_hat = torch.hypot(b_hat, e2_hat)
    q_r = r / m_scale
    q_r2 = q_r / m_scale
    denom_hat = torch.sqrt(s_hat * s_hat + 4.0 * q_r2) + s_hat
    u_sq = r * ((4.0 * q_r2) / (denom_hat * denom_hat))
    delta = (d / a) * u_sq
    return (wp64 + delta).to(dtype=orig_dtype)


def _solve_box_eq_exact_1d_pass(
    z_d: Tensor,
    lo_d: Tensor,
    hi_d: Tensor,
    free_mask: Tensor,
    s_tgt_d: Tensor,
    has_free: Tensor,
) -> tuple[Tensor, Tensor]:
    """Single exact O(N log N) sorted-breakpoint pass solving sum_{F} clip(z - mu, lo, hi) = s."""
    bsz, n_assets = z_d.shape
    device = z_d.device
    zeros = torch.zeros_like(z_d)
    pos_inf = torch.full_like(z_d, float("inf"))
    neg_inf = torch.full_like(z_d, float("-inf"))

    a_raw = z_d - hi_d
    b_raw = z_d - lo_d
    a_min = torch.where(free_mask, a_raw, pos_inf).amin(dim=-1, keepdim=True)
    b_max = torch.where(free_mask, b_raw, neg_inf).amax(dim=-1, keepdim=True)
    a_min = torch.where(has_free, a_min, torch.zeros_like(a_min))
    b_max = torch.where(has_free, b_max, torch.zeros_like(b_max))
    a_bp = torch.where(free_mask, a_raw, a_min)
    b_bp = torch.where(free_mask, b_raw, b_max)

    bp_sorted = torch.sort(torch.cat((a_bp, b_bp), dim=-1), dim=-1).values
    m_bp = 2 * n_assets
    lo_idx = torch.zeros((bsz, 1), device=device, dtype=torch.long)
    hi_idx = torch.full((bsz, 1), m_bp - 1, device=device, dtype=torch.long)
    n_steps = max(1, (m_bp - 1).bit_length() + 1)

    for _ in range(n_steps):
        mid_idx = (lo_idx + hi_idx) // 2
        mu_mid = bp_sorted.gather(1, mid_idx)
        s_mid = torch.where(free_mask, torch.clamp(z_d - mu_mid, min=lo_d, max=hi_d), zeros).sum(
            dim=-1, keepdim=True
        )
        go_right = s_mid >= s_tgt_d
        lo_idx = torch.where(go_right, mid_idx, lo_idx)
        hi_idx = torch.where(go_right, hi_idx, mid_idx)

    mu_lo = bp_sorted.gather(1, lo_idx)
    mu_hi = bp_sorted.gather(1, hi_idx)
    mu_mid = 0.5 * mu_lo + 0.5 * mu_hi

    strict_gap = mu_hi > mu_lo
    active = free_mask & strict_gap & (a_raw < mu_hi) & (b_raw > mu_lo)
    n_act = active.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
    has_act = n_act > 0.5

    r_mid = z_d - mu_mid
    fixed_hi = free_mask & (~active) & (a_raw >= mu_hi)
    w_fixed = torch.where(
        free_mask & (~active),
        torch.where(fixed_hi, hi_d, lo_d),
        zeros,
    )
    sum_r_act = torch.where(active, r_mid, zeros).sum(dim=-1, keepdim=True)
    sum_fixed = w_fixed.sum(dim=-1, keepdim=True)
    delta = (sum_r_act + sum_fixed - s_tgt_d) / torch.clamp(n_act, min=1.0)
    mu_lin = mu_mid + delta

    s_at_mid = torch.where(free_mask, torch.clamp(z_d - mu_mid, min=lo_d, max=hi_d), zeros).sum(
        dim=-1, keepdim=True
    )
    mu_no_act = torch.where(
        s_at_mid > s_tgt_d,
        mu_hi,
        torch.where(s_at_mid < s_tgt_d, mu_lo, mu_mid),
    )
    mu_out = torch.where(
        has_free, torch.where(has_act, mu_lin, mu_no_act), torch.zeros_like(mu_mid)
    )

    w_active_comp = torch.clamp(r_mid - delta, min=lo_d, max=hi_d)
    w_fallback = torch.clamp(z_d - mu_no_act, min=lo_d, max=hi_d)
    w_out = torch.where(
        free_mask,
        torch.where(has_act, torch.where(active, w_active_comp, w_fixed), w_fallback),
        zeros,
    )
    return w_out, mu_out


def _solve_box_eq_exact_1d(
    z_d: Tensor,
    lo_d: Tensor,
    hi_d: Tensor,
    free_mask: Tensor,
    s_tgt_d: Tensor,
    has_free: Tensor,
) -> tuple[Tensor, Tensor]:
    """2-pass compensated exact O(N log N) box-equality projection across [-1e308, 1e308]."""
    w1, mu1 = _solve_box_eq_exact_1d_pass(z_d, lo_d, hi_d, free_mask, s_tgt_d, has_free)
    z_res_raw = z_d - mu1
    z_res = torch.where(
        torch.isfinite(z_res_raw),
        z_res_raw,
        torch.where(z_d >= mu1, torch.full_like(z_d, 1e300), torch.full_like(z_d, -1e300)),
    )
    w2, mu2 = _solve_box_eq_exact_1d_pass(z_res, lo_d, hi_d, free_mask, s_tgt_d, has_free)
    zeros = torch.zeros_like(z_d)
    err1 = (torch.where(free_mask, w1, zeros).sum(dim=-1, keepdim=True) - s_tgt_d).abs()
    err2 = (torch.where(free_mask, w2, zeros).sum(dim=-1, keepdim=True) - s_tgt_d).abs()
    use_p2 = err2 < err1
    w_best = torch.where(use_p2, w2, w1)
    mu_best = torch.where(use_p2, mu1 + mu2, mu1)
    return w_best, mu_best


class _ProjectBoxNeutralGrossFn(torch.autograd.Function):
    """Exact active-set KKT cotangent backward for box + neutral + gross-L1 projection.

    Eliminates surrogate primal overflow (``z=(1e308, 1e308)`` -> finite ``(0, 0)`` & finite
    gradients) and propagates exact implicit KKT derivatives through ALL binding constraints:
    free interior ``z``, locked holdings, one-sided binding ``lo``/``hi`` box caps, ``target_sum``,
    and ``gross_cap``!
    """

    @staticmethod
    def forward(
        ctx: Any,
        z64: Tensor,
        lo64: Tensor,
        hi64: Tensor,
        tgt64: Tensor,
        gcap64: Tensor,
        free_mask: Tensor,
        has_free: Tensor,
        s_free_tgt_eff: Tensor,
        g_free_cap_eff: Tensor,
        market_neutral: bool,
    ) -> Tensor:
        z_d = z64.detach()
        lo_d = lo64.detach()
        hi_d = hi64.detach()
        s_tgt_d = s_free_tgt_eff.detach()
        g_cap_d = g_free_cap_eff.detach()
        zeros = torch.zeros_like(z_d)

        lo_pos_d = torch.clamp(lo_d, min=0.0)
        hi_pos_d = torch.clamp(hi_d, min=0.0)
        lo_neg_d = torch.clamp(lo_d, max=0.0)
        hi_neg_d = torch.clamp(hi_d, max=0.0)

        # Step 1: Exact lam == 0 primal solution + exact forward active set (P1-B5-10)
        if market_neutral:
            w_free_lam0, _ = _solve_box_eq_exact_1d(z_d, lo_d, hi_d, free_mask, s_tgt_d, has_free)
            w_lam0 = torch.where(free_mask, w_free_lam0, lo_d)
            act_lam0 = free_mask & (w_lam0 > lo_d) & (w_lam0 < hi_d)
            pin_lo_lam0 = (~free_mask) | (free_mask & (~act_lam0) & (w_lam0 <= lo_d))
            pin_hi_lam0 = free_mask & (~act_lam0) & (~pin_lo_lam0)
        else:
            w_lam0 = torch.where(free_mask, torch.clamp(z_d, min=lo_d, max=hi_d), lo_d)
            act_lam0 = free_mask & (z_d > lo_d) & (z_d < hi_d)
            pin_lo_lam0 = (~free_mask) | (free_mask & (z_d <= lo_d))
            pin_hi_lam0 = free_mask & (z_d >= hi_d)

        g_lam0 = torch.where(free_mask, w_lam0.abs(), zeros).sum(dim=-1, keepdim=True)
        # P1-B5-10 & NEW-P2-2: Activate violated gross constraints strictly at their own scale
        # (ZERO 1e-13 absolute slack so gross_cap=0, z=2^-44 projects to 0 with VJP 0!) AND
        # ZERO `if bool(need_lam.any()):` host syncs inside the forward kernel!
        gross_tol = torch.where(g_cap_d > 0.0, 1e-15 * g_cap_d, torch.zeros_like(g_cap_d))
        need_lam = has_free & (g_lam0 > (g_cap_d + gross_tol))

        # Step 2: Unconditional device-side exact lam > 0 primal solution (ZERO host sync!)
        if market_neutral:
            p_lo_sum = torch.where(free_mask, lo_pos_d, zeros).sum(dim=-1, keepdim=True)
            p_hi_sum = torch.where(free_mask, hi_pos_d, zeros).sum(dim=-1, keepdim=True)
            n_lo_sum = torch.where(free_mask, lo_neg_d, zeros).sum(dim=-1, keepdim=True)
            n_hi_sum = torch.where(free_mask, hi_neg_d, zeros).sum(dim=-1, keepdim=True)
            p_tgt_d = torch.clamp(0.5 * (g_cap_d + s_tgt_d), min=p_lo_sum, max=p_hi_sum)
            neg_tgt_d = torch.clamp(0.5 * (s_tgt_d - g_cap_d), min=n_lo_sum, max=n_hi_sum)
            w_pos, _ = _solve_box_eq_exact_1d(z_d, lo_pos_d, hi_pos_d, free_mask, p_tgt_d, has_free)
            w_neg, _ = _solve_box_eq_exact_1d(
                z_d, lo_neg_d, hi_neg_d, free_mask, neg_tgt_d, has_free
            )
            w_gross = torch.where(free_mask, w_pos + w_neg, lo_d)
            act_pos_g = free_mask & (w_pos > lo_pos_d) & (w_pos < hi_pos_d)
            act_neg_g = free_mask & (w_neg > lo_neg_d) & (w_neg < hi_neg_d)
        else:
            z_nonneg = z_d >= 0.0
            const_pos_branch = z_nonneg & (hi_d <= 0.0)
            const_neg_branch = (~z_nonneg) & (lo_d >= 0.0)
            a_abs = torch.where(
                z_nonneg,
                torch.where(const_pos_branch, zeros, z_d),
                torch.where(const_neg_branch, zeros, -z_d),
            )
            lo_abs = torch.where(
                z_nonneg,
                torch.where(const_pos_branch, -hi_d, lo_pos_d),
                torch.where(const_neg_branch, lo_d, -hi_neg_d),
            )
            hi_abs = torch.where(
                z_nonneg,
                torch.where(const_pos_branch, -hi_d, hi_d),
                torch.where(const_neg_branch, lo_d, -lo_d),
            )
            lo_abs_sum = torch.where(free_mask, lo_abs, zeros).sum(dim=-1, keepdim=True)
            hi_abs_sum = torch.where(free_mask, hi_abs, zeros).sum(dim=-1, keepdim=True)
            g_tgt_safe = torch.clamp(g_cap_d, min=lo_abs_sum, max=hi_abs_sum)
            mag_free, _ = _solve_box_eq_exact_1d(
                a_abs, lo_abs, hi_abs, free_mask, g_tgt_safe, has_free
            )
            w_free_g = torch.where(
                z_nonneg,
                torch.where(const_pos_branch, hi_d, mag_free),
                torch.where(const_neg_branch, lo_d, -mag_free),
            )
            w_gross = torch.where(free_mask, w_free_g, lo_d)
            mag_int = free_mask & (mag_free > lo_abs) & (mag_free < hi_abs)
            act_pos_g = mag_int & z_nonneg & (~const_pos_branch)
            act_neg_g = mag_int & (~z_nonneg) & (~const_neg_branch)

        w_star = torch.where(need_lam, w_gross, w_lam0)
        act_pos = torch.where(need_lam, act_pos_g, torch.zeros_like(free_mask))
        act_neg = torch.where(need_lam, act_neg_g, torch.zeros_like(free_mask))

        # For lam > 0: pinned nonzero coords belong to pos or neg leg; zero-thresholded stay 0
        not_act_g = (~act_pos) & (~act_neg)
        pin_lo_pos = not_act_g & (
            ((~free_mask) & (lo_d > 0.0)) | (free_mask & (lo_d > 0.0) & (w_star <= lo_d))
        )
        pin_lo_neg = not_act_g & (
            ((~free_mask) & (lo_d < 0.0)) | (free_mask & (lo_d < 0.0) & (w_star <= lo_d))
        )
        pin_hi_pos = not_act_g & free_mask & (hi_d > 0.0) & (w_star >= hi_d)
        pin_hi_neg = not_act_g & free_mask & (hi_d < 0.0) & (w_star >= hi_d)

        ctx.save_for_backward(
            need_lam,
            act_lam0,
            pin_lo_lam0,
            pin_hi_lam0,
            act_pos,
            act_neg,
            pin_lo_pos,
            pin_lo_neg,
            pin_hi_pos,
            pin_hi_neg,
        )
        ctx.market_neutral = bool(market_neutral)
        return w_star

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        g = grad_outputs[0].to(dtype=torch.float64)
        (
            need_lam,
            act_lam0,
            pin_lo_lam0,
            pin_hi_lam0,
            act_pos,
            act_neg,
            pin_lo_pos,
            pin_lo_neg,
            pin_hi_pos,
            pin_hi_neg,
        ) = ctx.saved_tensors
        zeros = torch.zeros_like(g)
        zeros_b = torch.zeros((g.shape[0], 1), device=g.device, dtype=torch.float64)
        ones_b = torch.ones((g.shape[0], 1), device=g.device, dtype=torch.float64)

        def _scaled_weighted_mean(val_in: Tensor, mask_b: Tensor, cnt_m: Tensor) -> Tensor:
            """Overflow-free scaled mean of val_in over mask_b (P1-B5-10: handles ±1e308!)."""
            v_m = torch.where(mask_b, val_in, zeros)
            v_scale = v_m.abs().amax(dim=-1, keepdim=True)
            v_s = torch.where(
                v_scale > 0.0, v_m / torch.where(v_scale > 0.0, v_scale, ones_b), zeros
            )
            return torch.where(
                cnt_m > 0.5,
                (v_s.sum(dim=-1, keepdim=True) / torch.clamp(cnt_m, min=1.0)) * v_scale,
                zeros_b,
            )

        act0_f = act_lam0.to(dtype=torch.float64)
        cnt0 = act0_f.sum(dim=-1, keepdim=True)
        actp_f = act_pos.to(dtype=torch.float64)
        actn_f = act_neg.to(dtype=torch.float64)
        cntp = actp_f.sum(dim=-1, keepdim=True)
        cntn = actn_f.sum(dim=-1, keepdim=True)

        # Case 1: lam == 0 cotangent pullback
        if ctx.market_neutral:
            g_bar0 = _scaled_weighted_mean(g, act_lam0, cnt0)
            gz_0 = torch.where(act_lam0, g - g_bar0, zeros)
            glo_0 = torch.where(pin_lo_lam0, g - g_bar0, zeros)
            ghi_0 = torch.where(pin_hi_lam0, g - g_bar0, zeros)
            gtgt_0 = g_bar0
            ggcap_0 = zeros_b
        else:
            gz_0 = torch.where(act_lam0, g, zeros)
            glo_0 = torch.where(pin_lo_lam0, g, zeros)
            ghi_0 = torch.where(pin_hi_lam0, g, zeros)
            gtgt_0 = zeros_b
            ggcap_0 = zeros_b

        # Case 2: lam > 0 cotangent pullback
        if ctx.market_neutral:
            g_bar_p = _scaled_weighted_mean(g, act_pos, cntp)
            g_bar_n = _scaled_weighted_mean(g, act_neg, cntn)
            gz_1 = torch.where(act_pos, g - g_bar_p, torch.where(act_neg, g - g_bar_n, zeros))
            glo_1 = torch.where(
                pin_lo_pos, g - g_bar_p, torch.where(pin_lo_neg, g - g_bar_n, zeros)
            )
            ghi_1 = torch.where(
                pin_hi_pos, g - g_bar_p, torch.where(pin_hi_neg, g - g_bar_n, zeros)
            )
            gtgt_1 = 0.5 * g_bar_p + 0.5 * g_bar_n
            ggcap_1 = 0.5 * g_bar_p - 0.5 * g_bar_n
        else:
            cnt_any = cntp + cntn
            sgn_any = actp_f - actn_f
            g_bar_s = _scaled_weighted_mean(g * sgn_any, act_pos | act_neg, cnt_any)
            gz_1 = torch.where(act_pos | act_neg, g - sgn_any * g_bar_s, zeros)
            glo_1 = torch.where(
                pin_lo_pos, g - g_bar_s, torch.where(pin_lo_neg, g + g_bar_s, zeros)
            )
            ghi_1 = torch.where(
                pin_hi_pos, g - g_bar_s, torch.where(pin_hi_neg, g + g_bar_s, zeros)
            )
            gtgt_1 = zeros_b
            ggcap_1 = g_bar_s

        gz = torch.where(need_lam, gz_1, gz_0)
        glo = torch.where(need_lam, glo_1, glo_0)
        ghi = torch.where(need_lam, ghi_1, ghi_0)
        gtgt = torch.where(need_lam, gtgt_1, gtgt_0)
        ggcap = torch.where(need_lam, ggcap_1, ggcap_0)
        return gz, glo, ghi, gtgt, ggcap, None, None, None, None, None


def _project_box_neutral_gross_nosync(
    z64: Tensor,
    lo64: Tensor,
    hi64: Tensor,
    *,
    market_neutral: bool,
    tgt64: Tensor,
    gcap64: Tensor,
    t_mask: Tensor | None = None,
) -> Tensor:
    """Zero-host-sync exact joint box + neutral + gross-L1 projection for inner numerical loops.

    Caller validates finiteness/feasibility ONCE outside the loop (NEW-P2-2). Uses exact
    equality ``hi64 > lo64`` for locks (P1-B5-10) and executes strictly on-device tensor ops.
    """
    hi_eff = torch.maximum(hi64, lo64)
    gcap_eff = torch.clamp(gcap64, min=0.0)
    if t_mask is not None:
        free_mask = t_mask & (hi_eff > lo64)
    else:
        free_mask = hi_eff > lo64
    zeros = torch.zeros_like(z64)
    has_free = free_mask.any(dim=-1, keepdim=True)
    locked_w = torch.where(free_mask, zeros, lo64)
    locked_sum = locked_w.sum(dim=-1, keepdim=True)
    locked_gross = locked_w.abs().sum(dim=-1, keepdim=True)

    s_free_tgt = tgt64 - locked_sum
    g_free_cap = gcap_eff - locked_gross

    lo_pos_all = torch.clamp(lo64, min=0.0)
    hi_neg_all = torch.clamp(hi_eff, max=0.0)
    free_lo_sum = torch.where(free_mask, lo64, zeros).sum(dim=-1, keepdim=True)
    free_hi_sum = torch.where(free_mask, hi_eff, zeros).sum(dim=-1, keepdim=True)
    free_lo_pos_sum = torch.where(free_mask, lo_pos_all, zeros).sum(dim=-1, keepdim=True)
    free_hi_neg_sum = torch.where(free_mask, hi_neg_all, zeros).sum(dim=-1, keepdim=True)
    min_abs_free = free_lo_pos_sum - free_hi_neg_sum

    g_free_cap_eff = torch.maximum(g_free_cap, min_abs_free)
    if market_neutral:
        s_lo_eff = torch.maximum(free_lo_sum, 2.0 * free_lo_pos_sum - g_free_cap_eff)
        s_hi_eff = torch.minimum(free_hi_sum, g_free_cap_eff + 2.0 * free_hi_neg_sum)
        s_free_tgt_eff = torch.clamp(s_free_tgt, min=s_lo_eff, max=s_hi_eff)
    else:
        s_free_tgt_eff = torch.clamp(s_free_tgt, min=free_lo_sum, max=free_hi_sum)

    return _ProjectBoxNeutralGrossFn.apply(
        z64,
        lo64,
        hi_eff,
        tgt64,
        gcap_eff,
        free_mask,
        has_free,
        s_free_tgt_eff,
        g_free_cap_eff,
        bool(market_neutral),
    )


_K4_DISPATCH_TLS = threading.local()


def project_box_neutral_gross_exact(
    z: Tensor,
    lo: Tensor,
    hi: Tensor,
    *,
    market_neutral: bool = True,
    target_sum: Tensor | float = 0.0,
    gross_cap: Tensor | float = 1.0,
    tradable_mask: Tensor | None = None,
    strict_feasibility: bool = True,
    n_inner_iters: int = 44,
    n_outer_iters: int = 56,
    use_fused_k4: bool | None = None,
) -> Tensor:
    """Exact differentiable joint Euclidean projection onto box + neutral + gross-L1 KKT cone.

    Pre-hardened against ALL Astra Max Pass-1..3 & formal-prover projection failure modes:
    - ``P0-B4-3``: Excludes locked/untradable coordinates BEFORE solving ``mu``/``lam``.
    - ``CE-B5-1``: Exact 2-pass compensated ``O(N log N)`` sorted-breakpoint piecewise-linear
      solver across ALL finite FP64 ``[-1e308, 1e308]``.
    - ``P1-B5-10``: Exact equality ``hi > lo`` lock test (zero absolute width cutoff!) and
      scale-relative gross activation (zero ``1e-13`` slack on ``gross_cap=0``!), plus custom
      cotangent KKT backward without overflowing primal surrogates.
    - ``NEW-P2-2``: Core projection executes strictly on-device with zero host syncs.
    """
    del n_inner_iters, n_outer_iters  # Kept for signature compatibility; O(N log N) solver is exact
    _assert_ieee_fp32_or_fp64(z, "z")
    _assert_ieee_fp32_or_fp64(lo, "lo")
    _assert_ieee_fp32_or_fp64(hi, "hi")
    if use_fused_k4 is not None and type(use_fused_k4) is not bool:
        raise TypeError(
            f"use_fused_k4 must be strict bool or None, got {type(use_fused_k4).__name__}"
        )
    _in_k4 = bool(getattr(_K4_DISPATCH_TLS, "active", False))
    _n_last = int(z.shape[-1]) if z.ndim >= 1 else 0
    _k4_shape_ok = 1 <= _n_last <= 4096
    _k4_dtype_ok = (
        z.dtype == torch.float32 and lo.dtype == torch.float32 and hi.dtype == torch.float32
    )
    _dispatch_k4 = (
        (use_fused_k4 if use_fused_k4 is not None else (z.is_cuda and _k4_shape_ok))
        and _k4_dtype_ok
        and _k4_shape_ok
        and not _in_k4
    )
    if _dispatch_k4:
        from mars_titan.v15.kernels.triton_v15_decision_kernels import (
            fused_box_neutral_kkt_proj_fp32,
        )

        is_capturing = z.is_cuda and torch.cuda.is_current_stream_capturing()
        _K4_DISPATCH_TLS.active = True
        try:
            return fused_box_neutral_kkt_proj_fp32(
                z,
                lo,
                hi,
                market_neutral=market_neutral,
                target_sum=target_sum,
                gross_cap=gross_cap,
                tradable_mask=tradable_mask,
                strict_feasibility=strict_feasibility,
                check_finite=not is_capturing,
            )
        finally:
            _K4_DISPATCH_TLS.active = False
    if not (z.shape == lo.shape == hi.shape):
        raise ValueError(
            f"z, lo, hi must share identical shape, got {z.shape}, {lo.shape}, {hi.shape}"
        )

    orig_dtype = z.dtype
    orig_shape = z.shape
    n_assets = int(orig_shape[-1])
    z64 = z.to(dtype=torch.float64).reshape(-1, n_assets)
    lo64 = lo.to(device=z64.device, dtype=torch.float64).reshape(-1, n_assets)
    hi64 = hi.to(device=z64.device, dtype=torch.float64).reshape(-1, n_assets)
    bsz = int(z64.shape[0])
    device = z64.device

    if not (
        torch.isfinite(z64).all() and torch.isfinite(lo64).all() and torch.isfinite(hi64).all()
    ):
        raise ValueError("z, lo, hi must be finite")
    if (lo64 > hi64 + (0.0 if strict_feasibility else 1e-12)).any():
        raise ValueError("Infeasible box bounds: lo > hi")
    hi64 = torch.maximum(hi64, lo64)

    if isinstance(target_sum, Tensor):
        _assert_ieee_fp32_or_fp64(target_sum, "target_sum")
        tgt64 = target_sum.to(device=device, dtype=torch.float64).reshape(bsz, 1)
    else:
        tgt64 = torch.full((bsz, 1), float(target_sum), device=device, dtype=torch.float64)
    if isinstance(gross_cap, Tensor):
        _assert_ieee_fp32_or_fp64(gross_cap, "gross_cap")
        gcap64 = gross_cap.to(device=device, dtype=torch.float64).reshape(bsz, 1)
    else:
        gcap64 = torch.full((bsz, 1), float(gross_cap), device=device, dtype=torch.float64)
    if not (torch.isfinite(tgt64).all() and torch.isfinite(gcap64).all()):
        raise ValueError("target_sum and gross_cap must be finite")
    if (gcap64 < -1e-12).any():
        raise ValueError("gross_cap must be >= 0")
    gcap64 = torch.clamp(gcap64, min=0.0)

    if tradable_mask is not None:
        t_mask = tradable_mask.to(device=device, dtype=torch.bool).reshape(bsz, n_assets)
        free_mask = t_mask & (hi64 > lo64)
    else:
        t_mask = None
        free_mask = hi64 > lo64

    zeros = torch.zeros_like(z64)
    has_free = free_mask.any(dim=-1, keepdim=True)

    # Locked coordinates have w_j = lo64_j (exact holding carried forward!)
    locked_w = torch.where(free_mask, zeros, lo64)
    locked_sum = locked_w.sum(dim=-1, keepdim=True)
    locked_gross = locked_w.abs().sum(dim=-1, keepdim=True)

    s_free_tgt = tgt64 - locked_sum
    g_free_cap = gcap64 - locked_gross

    # Exact necessary & sufficient joint feasibility over free + locked holdings
    feas_tol = 1e-12
    lo_pos_all = torch.clamp(lo64, min=0.0)
    hi_neg_all = torch.clamp(hi64, max=0.0)

    free_lo_sum = torch.where(free_mask, lo64, zeros).sum(dim=-1, keepdim=True)
    free_hi_sum = torch.where(free_mask, hi64, zeros).sum(dim=-1, keepdim=True)
    free_lo_pos_sum = torch.where(free_mask, lo_pos_all, zeros).sum(dim=-1, keepdim=True)
    free_hi_neg_sum = torch.where(free_mask, hi_neg_all, zeros).sum(dim=-1, keepdim=True)
    min_abs_free = free_lo_pos_sum - free_hi_neg_sum

    infeas_gross = g_free_cap < (min_abs_free - feas_tol)
    if market_neutral:
        min_g_for_s = torch.maximum(
            2.0 * free_lo_pos_sum - s_free_tgt,
            s_free_tgt - 2.0 * free_hi_neg_sum,
        )
        infeas_neut = (
            (s_free_tgt < (free_lo_sum - feas_tol))
            | (s_free_tgt > (free_hi_sum + feas_tol))
            | (g_free_cap < (min_g_for_s - feas_tol))
            | ((~has_free) & (s_free_tgt.abs() > feas_tol))
        )
    else:
        infeas_neut = torch.zeros_like(infeas_gross)

    if strict_feasibility and (infeas_gross | infeas_neut).any():
        raise ValueError(
            "JOINT_CONSTRAINTS_INFEASIBLE: no feasible portfolio satisfies box + locked + "
            f"{'neutral + ' if market_neutral else ''}gross_cap constraints"
        )

    w_exact = _project_box_neutral_gross_nosync(
        z64,
        lo64,
        hi64,
        market_neutral=market_neutral,
        tgt64=tgt64,
        gcap64=gcap64,
        t_mask=t_mask,
    )
    return w_exact.reshape(orig_shape).to(dtype=orig_dtype)


def decompose_ccca_four_channels(
    weights: Tensor,
    realized_returns: Tensor,
    *,
    baseline_weights: Tensor | None = None,
    impact_cost: Tensor | None = None,
    shadow_cash_cost: Tensor | None = None,
) -> dict[str, Tensor]:
    """Rescued exact 4-channel CCCA orthogonal credit attribution (``<= 1e-14`` sum identity).

    Enforces exact FP64 identity:
        ``r_alpha + r_beta + r_impact + r_shadow == net_return``
    where ``r_beta = <w_base, r_t>`` uses strictly pre-trade ``t``-measurable passive
    benchmark weights ``baseline_weights`` (zero dependence on ``weights``).
    """
    _assert_ieee_fp32_or_fp64(weights, "weights")
    _assert_ieee_fp32_or_fp64(realized_returns, "realized_returns")
    if weights.shape != realized_returns.shape:
        raise ValueError(
            f"weights shape {tuple(weights.shape)} != "
            f"realized_returns {tuple(realized_returns.shape)}"
        )
    w64 = weights.to(dtype=torch.float64)
    r64 = realized_returns.to(device=w64.device, dtype=torch.float64)
    if not (torch.isfinite(w64).all() and torch.isfinite(r64).all()):
        raise ValueError("weights and realized_returns must be finite")

    gross_return = (w64 * r64).sum(dim=-1)
    if baseline_weights is not None:
        _assert_ieee_fp32_or_fp64(baseline_weights, "baseline_weights")
        if baseline_weights.shape != weights.shape:
            raise ValueError(
                f"baseline_weights shape {tuple(baseline_weights.shape)} != {tuple(weights.shape)}"
            )
        wb64 = baseline_weights.detach().to(device=w64.device, dtype=torch.float64)
        if not torch.isfinite(wb64).all():
            raise ValueError("baseline_weights must be finite")
        r_beta = (wb64 * r64).sum(dim=-1)
    else:
        r_beta = torch.zeros_like(gross_return)

    r_alpha = gross_return - r_beta
    # P2-B5-5: Genuine Knuth TwoDiff error-free transformation (exact for BOTH |r_beta|>>|gross|
    # e.g. gross=1, beta=2^54 -> lo=+1 AND |gross|>>|r_beta| e.g. gross=2^54, beta=1 -> lo=-1!)
    v_td = r_alpha - gross_return
    r_alpha_comp = (gross_return - (r_alpha - v_td)) - (r_beta + v_td)

    if impact_cost is not None:
        _assert_ieee_fp32_or_fp64(impact_cost, "impact_cost")
        c_imp = impact_cost.to(device=w64.device, dtype=torch.float64)
        if c_imp.shape != gross_return.shape:
            raise ValueError(
                f"impact_cost shape {tuple(c_imp.shape)} != {tuple(gross_return.shape)}"
            )
        if not torch.isfinite(c_imp).all():
            raise ValueError("impact_cost must be finite")
    else:
        c_imp = torch.zeros_like(gross_return)

    if shadow_cash_cost is not None:
        _assert_ieee_fp32_or_fp64(shadow_cash_cost, "shadow_cash_cost")
        c_sh = shadow_cash_cost.to(device=w64.device, dtype=torch.float64)
        if c_sh.shape != gross_return.shape:
            raise ValueError(
                f"shadow_cash_cost shape {tuple(c_sh.shape)} != {tuple(gross_return.shape)}"
            )
        if not torch.isfinite(c_sh).all():
            raise ValueError("shadow_cash_cost must be finite")
    else:
        c_sh = torch.zeros_like(gross_return)

    r_impact = -c_imp
    r_shadow = -c_sh
    net_return = gross_return - c_imp - c_sh
    recon_comp = ((r_alpha + r_beta) + r_alpha_comp) + r_impact + r_shadow
    decomp_residual = (recon_comp - net_return).abs()
    return {
        "gross_return": gross_return,
        "r_alpha": r_alpha,
        "r_alpha_comp": r_alpha_comp,
        "r_beta": r_beta,
        "r_impact": r_impact,
        "r_shadow": r_shadow,
        "net_return": net_return,
        "net_alpha_return": (r_alpha + r_alpha_comp) + r_impact + r_shadow,
        "decomp_residual": decomp_residual,
    }


# ---------------------------------------------------------------------------
# PRIMITIVE 1: DistributionalSpectralKellyHead (19Q SRM + DRO Fractional Kelly)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectralKellyConfig:
    """Configuration for ``DistributionalSpectralKellyHead``."""

    hidden_dim: int = 32
    init_gamma_spectral: float = 3.0
    gamma_min: float = 1e-4
    r_dro: float = 0.25
    kappa_frac: float = 0.50
    lambda_srm: float = 1.0
    lambda_ruin: float = 1.0
    c_va: float = 1.0
    eps_sigma: float = 1e-3
    eps_epi: float = 1e-4
    eps_kelly: float = 1e-4
    eps_shape: float = 1e-4
    eps_ruin: float = 1e-4
    tau_sign: float = 1e-2
    tau_kelly: float = 1e-3
    tau_srm: float = 1e-3
    max_abs_log_quantile: float = 300.0
    seed: int = 150501
    enabled: bool = True

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError(
                "SpectralKellyConfig.enabled must be strict bool, "
                f"got {type(self.enabled).__name__}"
            )
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        for nm in (
            "init_gamma_spectral",
            "gamma_min",
            "kappa_frac",
            "eps_sigma",
            "eps_epi",
            "eps_kelly",
            "eps_shape",
            "eps_ruin",
            "tau_sign",
            "tau_kelly",
            "tau_srm",
            "max_abs_log_quantile",
        ):
            val = assert_finite_fp64(getattr(self, nm), nm)
            if val <= 0.0:
                raise ValueError(f"{nm} must be finite > 0, got {val}")
        for nm in ("r_dro", "lambda_srm", "lambda_ruin", "c_va"):
            val = assert_finite_fp64(getattr(self, nm), nm)
            if val < 0.0:
                raise ValueError(f"{nm} must be finite >= 0, got {val}")
        # Pure IEEE FP32 parameter range guard (#1934 / P1-B5-1934): theta_gamma is stored
        # in torch.float32, so gamma parameters must remain strictly finite in IEEE FP32.
        for nm in ("init_gamma_spectral", "gamma_min"):
            val = float(getattr(self, nm))
            if val > 1e38:
                raise ValueError(f"{nm} must be <= 1e38 for finite FP32 theta_gamma, got {val}")


@dataclass(frozen=True)
class SpectralKellyOutput:
    """Structured output of ``DistributionalSpectralKellyHead``."""

    score_out: Tensor
    delta_score: Tensor
    f_kelly: Tensor
    expected_return: Tensor
    spectral_risk: Tensor
    dist_variance: Tensor
    epistemic_std: Tensor
    spectral_density: Tensor
    tail_features: Tensor


def _cpu_tail_free_unary(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Apply elementwise `fn` with 0-ULP CPU AVX-512 tail invariance (`0` CUDA cost)."""
    if x.device.type != "cpu":
        return fn(x)
    n = int(x.numel())
    if n == 0:
        return fn(x)
    flat = x.reshape(-1)
    rem = n & 31
    if rem != 0:
        flat = F.pad(flat, (0, 32 - rem))
    return fn(flat)[:n].reshape_as(x)


def _cpu_row_exact_linear_weights(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Row-independent CPU linear projection (`0-ULP` across row order/M; `0` CUDA cost)."""
    if x.device.type != "cpu" or x.numel() == 0:
        return F.linear(x, weight, bias)
    if int(x.numel()) * int(weight.shape[0]) <= 2_097_152:
        y = (x.unsqueeze(-2) * weight).sum(dim=-1)
        return y + bias if bias is not None else y
    return F.linear(x, weight, bias)


class DistributionalSpectralKellyHead(nn.Module):
    """Coherent 19Q Spectral-Risk & Wasserstein-DRO Fractional Kelly additive decision head.

    Operates strictly pointwise across assets (zero cross-market FM-8 bleed, exact permutation
    equivariance) inside any of the 5 canonical families ``F1``-``F5``. Uses Single-Zero
    ``W_out = 0`` residual initialization and ``enabled=False => 0.000e+00`` bit-identical
    pass-through.
    """

    def __init__(self, config: SpectralKellyConfig | None = None) -> None:
        super().__init__()
        self.config = config or SpectralKellyConfig()
        self.enabled = bool(self.config.enabled)

        taus = torch.tensor(CANONICAL_QUANTILE_LEVELS, dtype=torch.float64)
        omegas = torch.tensor(CANONICAL_QUADRATURE_WEIGHTS, dtype=torch.float64)
        self.register_buffer("quantile_levels", taus)
        self.register_buffer("quadrature_weights", omegas)

        # Learnable spectral risk aversion parameter: gamma = softplus(theta_gamma) + gamma_min
        g0 = max(float(self.config.init_gamma_spectral) - float(self.config.gamma_min), 1e-4)
        theta0 = math.log(math.expm1(g0)) if g0 < 30.0 else g0
        self.theta_gamma = nn.Parameter(torch.tensor(theta0, dtype=torch.float32))

        # 5 internal distributional features + 4 MarketPhysicsJEPA tail-shape features = 9-D
        self.in_proj = _make_isolated_linear(
            9, int(self.config.hidden_dim), bias=True, dtype=torch.float32
        )
        self.out_proj = _make_isolated_linear(
            int(self.config.hidden_dim), 1, bias=False, dtype=torch.float32
        )

        _init_orthogonal_isolated(self.in_proj.weight, seed=int(self.config.seed))
        with torch.no_grad():
            self.in_proj.bias.zero_()
            # Single-Zero residual bridge: ONLY W_out = 0 (never Double-Zero FM-5!)
            self.out_proj.weight.zero_()

    def spectral_density_fp64(self) -> tuple[Tensor, Tensor]:
        """Return strictly non-increasing coherent spectral density ``(phi_taus [19], phi_0)``.

        Normalized by shifting exponents by ``taus[0]`` so large spectral risk aversion
        ``gamma`` (e.g. ``1e4``) NEVER underflows the normalization denominator to zero.
        """
        cfg = self.config
        gamma = _cinf_softplus_tau(self.theta_gamma.to(dtype=torch.float64), 1.0) + float(
            cfg.gamma_min
        )
        taus = self.quantile_levels.to(device=gamma.device, dtype=torch.float64)
        omegas = self.quadrature_weights.to(device=gamma.device, dtype=torch.float64)
        # Shift by taus[0] so raw[0] == 1.0 and z_norm >= omegas[0] > 0 for ALL gamma > 0!
        tau0 = taus[0]
        raw = torch.exp(-gamma * (taus - tau0))
        z_norm = (omegas * raw).sum()
        phi_taus = raw / z_norm
        # Continuous normalized exponential density value at u=0: gamma / (1 - exp(-gamma)).
        # P0-4: double-torch.where eliminates 0.0 * NaN backward leak at subnormal gamma=1e-310!
        use_exact = gamma > 1e-8
        safe_gamma = torch.where(use_exact, gamma, torch.ones_like(gamma))
        safe_denom = -torch.expm1(-safe_gamma)
        phi_zero = torch.where(use_exact, safe_gamma / safe_denom, 1.0 + 0.5 * gamma)
        return phi_taus, phi_zero

    def forward(
        self,
        quantiles_log: Tensor,
        base_score: Tensor,
        *,
        p_ruin: Tensor | None = None,
        ruin_recovery_factor: Tensor | None = None,
        p_abstain: Tensor | None = None,
        jepa_tail_shape: Tensor | None = None,
        va_width: Tensor | None = None,
        expm1_log_clamp: float | None = None,
    ) -> SpectralKellyOutput:
        """Compute coherent 19Q SRM, DRO Fractional Kelly score, and Single-Zero residual."""
        assert_strict_ieee_fp32_runtime_policy(device=base_score.device)
        _assert_ieee_fp32_or_fp64(quantiles_log, "quantiles_log")
        _assert_ieee_fp32_or_fp64(base_score, "base_score")

        if quantiles_log.ndim < 2 or int(quantiles_log.shape[-1]) != NUM_CANONICAL_QUANTILES:
            raise ValueError(
                f"quantiles_log must have last dim {NUM_CANONICAL_QUANTILES}, "
                f"got {tuple(quantiles_log.shape)}"
            )
        prefix_shape = tuple(quantiles_log.shape[:-1])
        if tuple(base_score.shape) != prefix_shape:
            raise ValueError(
                f"base_score shape {tuple(base_score.shape)} != quantiles prefix {prefix_shape}"
            )

        out_dtype = base_score.dtype
        device = base_score.device
        q64 = quantiles_log.to(device=device, dtype=torch.float64)
        b64 = base_score.to(device=device, dtype=torch.float64)

        if not (torch.isfinite(q64).all() and torch.isfinite(b64).all()):
            raise ValueError("quantiles_log and base_score must be finite")
        if (q64[..., 1:] <= q64[..., :-1]).any():
            raise ValueError(
                "quantiles_log must be strictly monotonically increasing along last dim"
            )
        if (q64.abs() > float(self.config.max_abs_log_quantile)).any():
            raise ValueError(
                f"quantiles_log exceeds max_abs_log_quantile={self.config.max_abs_log_quantile}"
            )

        def _prep_unit_prob(val: Tensor | None, nm: str) -> Tensor:
            if val is None:
                return torch.zeros(prefix_shape, device=device, dtype=torch.float64)
            _assert_ieee_fp32_or_fp64(val, nm)
            if tuple(val.shape) != prefix_shape:
                raise ValueError(f"{nm} shape {tuple(val.shape)} != {prefix_shape}")
            v64 = val.to(device=device, dtype=torch.float64)
            if not torch.isfinite(v64).all():
                raise ValueError(f"{nm} contains non-finite values")
            if ((v64 < 0.0) | (v64 > 1.0)).any():
                raise ValueError(f"{nm} must lie in [0, 1]")
            return v64

        pr64 = _prep_unit_prob(p_ruin, "p_ruin")
        rec64 = _prep_unit_prob(ruin_recovery_factor, "ruin_recovery_factor")
        pab64 = _prep_unit_prob(p_abstain, "p_abstain")

        if jepa_tail_shape is not None:
            _assert_ieee_fp32_or_fp64(jepa_tail_shape, "jepa_tail_shape")
            if tuple(jepa_tail_shape.shape) != (*prefix_shape, 4):
                raise ValueError(
                    f"jepa_tail_shape must have shape {(*prefix_shape, 4)}, "
                    f"got {tuple(jepa_tail_shape.shape)}"
                )
            jepa64 = jepa_tail_shape.to(device=device, dtype=torch.float64)
            if not torch.isfinite(jepa64).all():
                raise ValueError("jepa_tail_shape contains non-finite values")
        else:
            jepa64 = torch.zeros((*prefix_shape, 4), device=device, dtype=torch.float64)

        if va_width is not None:
            _assert_ieee_fp32_or_fp64(va_width, "va_width")
            if tuple(va_width.shape) != prefix_shape:
                raise ValueError(f"va_width shape {tuple(va_width.shape)} != {prefix_shape}")
            va64 = va_width.to(device=device, dtype=torch.float64)
            if not torch.isfinite(va64).all() or (va64 < 0.0).any():
                raise ValueError("va_width must be finite and >= 0")
        else:
            va64 = torch.zeros(prefix_shape, device=device, dtype=torch.float64)

        phi_taus, phi_zero = self.spectral_density_fp64()
        omegas = self.quadrature_weights.to(device=device, dtype=torch.float64)

        if not self.enabled:
            zeros = torch.zeros_like(base_score)
            return SpectralKellyOutput(
                score_out=base_score,
                delta_score=zeros,
                f_kelly=zeros,
                expected_return=zeros,
                spectral_risk=zeros,
                dist_variance=zeros,
                epistemic_std=zeros,
                spectral_density=phi_taus.to(dtype=out_dtype),
                tail_features=torch.zeros((*prefix_shape, 9), device=device, dtype=out_dtype),
            )

        cfg = self.config
        gamma = _cinf_softplus_tau(self.theta_gamma.to(dtype=torch.float64), 1.0) + float(
            cfg.gamma_min
        )
        # P1-B5-4: Apply Tier A expm1_log_clamp identically to UnifiedHorizonHead!
        if expm1_log_clamp is not None:
            c_lim = assert_finite_fp64(expm1_log_clamp, "expm1_log_clamp")
            if c_lim <= 0.0:
                raise ValueError(f"expm1_log_clamp must be > 0, got {c_lim}")
            q_surv = torch.clamp(q64, min=-c_lim, max=c_lim)
        else:
            q_surv = q64
        # Exact Tier A 20-atom simple-return mixture (unified_horizon_head.py:676-682):
        # Atom 0 (ruin): x_0 = recovery - 1 with mass p_ruin
        # Atoms 1..19 (survival): x_j = expm1(q_surv_j) with mass (1 - p_ruin) * omega_j
        simple_r = torch.expm1(q_surv)  # [..., 19]
        x_ruin = (rec64 - 1.0).unsqueeze(-1)  # [..., 1]
        atoms = torch.cat((x_ruin, simple_r), dim=-1)  # [..., 20]
        m_ruin = pr64.unsqueeze(-1)  # [..., 1]
        m_surv = (1.0 - pr64).unsqueeze(-1) * omegas  # [..., 19]
        masses = torch.cat((m_ruin, m_surv), dim=-1)  # [..., 20], exact sum == 1.0

        # P3-P1-6: Mask zero-mass atoms BEFORE deviations and scale BEFORE squaring so unsupported
        # survival atoms near +400 (with p_ruin=1 -> mass_surv=0) NEVER yield 0 * inf = NaN!
        pos_mass = masses > 0.0
        zeros_20 = torch.zeros_like(atoms)
        mu_hat = torch.where(pos_mass, masses * atoms, zeros_20).sum(dim=-1)
        centered_20 = torch.where(pos_mass, atoms - mu_hat.unsqueeze(-1), zeros_20)
        c_scale = centered_20.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        c_unit = centered_20 / c_scale
        var_unit = torch.where(pos_mass, masses * (c_unit * c_unit), zeros_20).sum(dim=-1)
        c_scale_s = c_scale.squeeze(-1)
        eps_sig_t = torch.full_like(mu_hat, float(cfg.eps_sigma))
        # P3-P1-6: Smooth C^inf sqrt(var + eps^2) without sqrt(0) backward singularity AND
        # overflow-free up to 1e308 (never backprops through an overflowing torch.where branch!)
        m_sig = torch.maximum(c_scale_s, eps_sig_t).detach()
        r_c = c_scale_s / m_sig
        r_e = eps_sig_t / m_sig
        sigma_ale = m_sig * torch.sqrt((r_c * r_c) * var_unit + (r_e * r_e))
        safe_sig = torch.where(c_scale_s <= 1e150, sigma_ale, torch.ones_like(sigma_ale))
        dist_var = torch.where(
            c_scale_s <= 1e150,
            safe_sig * safe_sig,
            torch.full_like(sigma_ale, float("inf")),
        )

        # P1-B5-5: Build lower CDF endpoints from an EXCLUSIVE prefix sum (zero cum_hi-mass
        # cancellation at gamma=2^60, p_ruin=2^-60!) and verify exact unit integrated mass!
        atoms_sorted, sort_idx = torch.sort(atoms, dim=-1)
        masses_sorted = torch.gather(masses, dim=-1, index=sort_idx)
        cum_hi = torch.cumsum(masses_sorted, dim=-1)
        cum_lo = torch.cat((torch.zeros_like(masses_sorted[..., :1]), cum_hi[..., :-1]), dim=-1)
        use_exact_srm = gamma > 1e-8
        safe_gamma_srm = torch.where(use_exact_srm, gamma, torch.ones_like(gamma))
        safe_denom_srm = -torch.expm1(-safe_gamma_srm)
        w_spec_raw = torch.where(
            use_exact_srm,
            torch.exp(-safe_gamma_srm * cum_lo)
            * (-torch.expm1(-safe_gamma_srm * masses_sorted))
            / safe_denom_srm,
            masses_sorted,
        )
        w_spec_sum = w_spec_raw.sum(dim=-1, keepdim=True)
        w_spec = torch.where(w_spec_sum > 0.0, w_spec_raw / w_spec_sum, masses_sorted)
        srm = torch.where(w_spec > 0.0, (-atoms_sorted) * w_spec, zeros_20).sum(dim=-1)

        q025 = q64[..., _IDX_Q025]
        q10 = q64[..., _IDX_Q10]
        q25 = q64[..., _IDX_Q25]
        q50 = q64[..., _IDX_Q50]
        q75 = q64[..., _IDX_Q75]
        q90 = q64[..., _IDX_Q90]
        q975 = q64[..., _IDX_Q975]

        # Overflow-free epistemic std (zero va^2 overflow at 1e200 & zero 0*inf when c_va == 0!)
        iqr = q75 - q25
        eps_epi_t = torch.full_like(iqr, float(cfg.eps_epi))
        if float(cfg.c_va) > 0.0:
            va_term = math.sqrt(float(cfg.c_va)) * va64
            sigma_epi = torch.hypot(torch.hypot(iqr, va_term), eps_epi_t)
        else:
            sigma_epi = torch.hypot(iqr, eps_epi_t)

        # Wasserstein-DRO uncertainty-shrunk Fractional Kelly restricted to strict positive-wealth
        # Kelly domain (1 + f * x_k > 0 on EVERY admitted atom with positive probability mass!).
        mu_mag = torch.hypot(mu_hat, torch.full_like(mu_hat, float(cfg.eps_kelly)))
        m_shrunk = torch.tanh(mu_hat / float(cfg.tau_sign)) * _cinf_softplus_tau(
            mu_mag - float(cfg.r_dro) * sigma_epi, float(cfg.tau_kelly)
        )
        srm_pos = _cinf_softplus_tau(srm, float(cfg.tau_srm))
        denom = (
            dist_var + float(cfg.lambda_srm) * (srm_pos * srm_pos) + float(cfg.lambda_ruin) * pr64
        )
        f_raw = float(cfg.kappa_frac) * (m_shrunk / denom)

        # Admitted atom support bounds (strictly over atoms with mass > 0!)
        pos_mass = masses > 0.0
        pos_inf_a = torch.full_like(atoms, float("inf"))
        neg_inf_a = torch.full_like(atoms, float("-inf"))
        x_min_supp = torch.where(pos_mass, atoms, pos_inf_a).amin(dim=-1)
        x_max_supp = torch.where(pos_mass, atoms, neg_inf_a).amax(dim=-1)
        # Positive-wealth domain: f < 1/max(-x_min, eps) for long, f > -1/max(x_max, eps) for short
        downside_loss = torch.clamp(-x_min_supp, min=1e-6)
        upside_gain = torch.clamp(x_max_supp, min=1e-6)
        f_cap_pos = (1.0 - 1e-6) / downside_loss
        f_cap_neg = (1.0 - 1e-6) / upside_gain
        # C^2 smooth asymmetric tanh saturation (slope==1 & curvature==0 at f_raw==0!)
        f_bound = torch.where(
            f_raw >= 0.0,
            f_cap_pos * torch.tanh(f_raw / f_cap_pos),
            f_cap_neg * torch.tanh(f_raw / f_cap_neg),
        )
        f_kelly = f_bound * (1.0 - pab64)

        # Smooth Bowley skew, Moors kurtosis, ruin log-odds (zero clamp kinks & overflow-safe!)
        eps_sh_t = torch.full_like(iqr, float(cfg.eps_shape))
        span_90_10 = torch.hypot(q90 - q10, eps_sh_t)
        iqr_smooth = torch.hypot(iqr, eps_sh_t)
        skew = (q90 + q10 - 2.0 * q50) / span_90_10
        kurt = ((q975 - q75) + (q25 - q025)) / iqr_smooth
        ruin_logit = torch.log((pr64 + float(cfg.eps_ruin)) / (1.0 - pr64 + float(cfg.eps_ruin)))

        # Smoothly compress unbounded ratios before MLP projection while staying C^inf
        core_feats = torch.stack(
            (
                torch.tanh(f_kelly),
                torch.tanh(srm),
                torch.tanh(skew),
                torch.tanh(kurt * 0.25),
                torch.tanh(ruin_logit * 0.25),
            ),
            dim=-1,
        )
        feats = torch.cat((core_feats, torch.tanh(jepa64 * 0.25)), dim=-1)  # [..., 9]

        in_w = self.in_proj.weight.to(device=device, dtype=torch.float64)
        in_b = self.in_proj.bias.to(device=device, dtype=torch.float64)
        out_w = self.out_proj.weight.to(device=device, dtype=torch.float64)
        h = _cpu_tail_free_unary(torch.tanh, _cpu_row_exact_linear_weights(feats, in_w, in_b))
        # Gate the ENTIRE additive decision residual on abstention (p_abstain=1 => delta == 0.0!)
        delta = (1.0 - pab64) * _cpu_row_exact_linear_weights(h, out_w).squeeze(-1)
        score_out = b64 + delta

        return SpectralKellyOutput(
            score_out=attach_strict_ieee_fp32_backward_guard(score_out.to(dtype=out_dtype)),
            delta_score=attach_strict_ieee_fp32_backward_guard(delta.to(dtype=out_dtype)),
            f_kelly=attach_strict_ieee_fp32_backward_guard(f_kelly.to(dtype=out_dtype)),
            expected_return=attach_strict_ieee_fp32_backward_guard(mu_hat.to(dtype=out_dtype)),
            spectral_risk=attach_strict_ieee_fp32_backward_guard(srm.to(dtype=out_dtype)),
            dist_variance=attach_strict_ieee_fp32_backward_guard(dist_var.to(dtype=out_dtype)),
            epistemic_std=attach_strict_ieee_fp32_backward_guard(sigma_epi.to(dtype=out_dtype)),
            spectral_density=attach_strict_ieee_fp32_backward_guard(phi_taus.to(dtype=out_dtype)),
            tail_features=attach_strict_ieee_fp32_backward_guard(feats.to(dtype=out_dtype)),
        )

    def forward_from_horizon_output(
        self,
        horizon_output: UnifiedHorizonOutput,
        base_score: Tensor,
        *,
        horizon_idx: int | HorizonId | HorizonSlot | None = None,
        jepa_tail_shape: Tensor | None = None,
        va_width: Tensor | None = None,
    ) -> SpectralKellyOutput:
        """Convenience bridge directly consuming Tier A ``UnifiedHorizonOutput``.

        Closes ``P0-SEAM-2A`` & ``CARBON-XSEAM-P0-1``:
        - ``horizon_idx is None`` resolves executable ``"H_O2O"`` from
          ``horizon_output.horizon_names`` (slot ``7`` on 12H, slot ``5`` on 10H).
        - ``isinstance(horizon_idx, (HorizonId, HorizonSlot))`` resolves by canonical horizon
          NAME via ``horizon_output.horizon_names`` (NEVER raw ``int(HorizonId.H_O2O) == 5``
          which collides with ``"H_4H"`` on 12-horizon outputs!), failing closed with
          ``ValueError`` if absent or ambiguous; foreign ``Enum`` subclasses raise ``TypeError``.
        - Plain non-bool integer overrides remain supported with strict bounds validation.
        """
        if horizon_output.quantiles_log.ndim < 2:
            raise ValueError(
                "horizon_output.quantiles_log must have at least 2 dimensions [..., H, Q]"
            )
        n_h = int(horizon_output.quantiles_log.shape[-2])
        if n_h < 1:
            raise ValueError(f"horizon_output must contain at least 1 horizon, got {n_h}")

        if horizon_idx is None or isinstance(horizon_idx, (HorizonId, HorizonSlot)):
            target_name = "H_O2O" if horizon_idx is None else horizon_idx.name
            tag = "MISSING_H_O2O_HORIZON" if target_name == "H_O2O" else "MISSING_HORIZON"
            h_names = getattr(horizon_output, "horizon_names", None)
            if h_names is None or len(h_names) != n_h:
                raise ValueError(
                    f"{tag}: horizon_output.horizon_names must match "
                    f"n_horizons={n_h} and include {target_name!r}"
                )
            matches = [i for i, nm in enumerate(h_names) if str(nm).strip() == target_name]
            if not matches and horizon_idx is not None:
                _alias = {
                    "H_7D": "H_1W",
                    "H_1W": "H_7D",
                    "H_1M": "H_1MTH",
                    "H_1MTH": "H_1M",
                    "H_3M": "H_3MTH",
                    "H_3MTH": "H_3M",
                }.get(target_name)
                if _alias is not None:
                    matches = [i for i, nm in enumerate(h_names) if str(nm).strip() == _alias]
            if len(matches) != 1:
                raise ValueError(
                    f"{tag}: expected unique {target_name!r} slot in horizon_names "
                    f"{tuple(h_names)}, found {matches}"
                )
            idx = matches[0]
        elif isinstance(horizon_idx, enum.Enum):
            raise TypeError(
                f"Foreign Enum {type(horizon_idx).__name__}.{horizon_idx.name} rejected "
                "for horizon_idx"
            )
        else:
            if isinstance(horizon_idx, bool) or not isinstance(horizon_idx, (int, np.integer)):
                raise TypeError(
                    f"horizon_idx must be an integer, HorizonId, or None "
                    f"(not {type(horizon_idx).__name__})"
                )
            idx = int(horizon_idx)
            if idx < 0 or idx >= n_h:
                raise ValueError(
                    f"horizon_idx={idx} out of bounds for horizon_output with {n_h} horizons"
                )

        q_log = horizon_output.quantiles_log[..., idx, :]
        clamp_val = getattr(horizon_output, "expm1_log_clamp", None)
        return self.forward(
            q_log,
            base_score,
            p_ruin=horizon_output.p_ruin[..., idx],
            ruin_recovery_factor=horizon_output.ruin_recovery_factor[..., idx],
            p_abstain=horizon_output.p_abstain[..., idx],
            jepa_tail_shape=jepa_tail_shape,
            va_width=va_width,
            expm1_log_clamp=float(clamp_val) if clamp_val is not None else None,
        )


# ---------------------------------------------------------------------------
# PRIMITIVE 2: CausalAdaHedgeFixedShareAggregator + AdaHedgeFusionBridge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaHedgeConfig:
    """Configuration for ``CausalAdaHedgeFixedShareAggregator`` (strictly ``F1``-``F5``)."""

    member_names: tuple[str, ...] = CANONICAL_FAMILIES
    member_families: Mapping[str, str] | None = None
    prior_vols: tuple[float, ...] | None = None
    alpha_share: float = 0.02
    floor_ratio: float = 0.0
    turnover_netting_lambda: float = 0.0
    delta_min: float = 1e-12
    cusum_decay: float = 0.90
    cusum_drift: float = 0.005
    cusum_threshold: float = 0.15
    data_mode: DataMode = DataMode.MODE_B_LIVE_T0
    enabled: bool = True

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError(
                f"AdaHedgeConfig.enabled must be strict bool, got {type(self.enabled).__name__}"
            )
        mode = coerce_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        names = tuple(str(n).strip() for n in self.member_names)
        if len(names) < 1:
            raise ValueError("member_names must be non-empty")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate member_names are forbidden: {names}")
        # Strictly validate EVERY member maps into canonical F1..F5 (NO 6th family!)
        for nm in names:
            infer_canonical_family(nm, family_map=self.member_families)
        object.__setattr__(self, "member_names", names)

        a_s = assert_finite_fp64(self.alpha_share, "alpha_share")
        if not (0.0 <= a_s <= 1.0):
            raise ValueError(f"alpha_share must lie in [0, 1], got {a_s}")
        fl_r = assert_finite_fp64(self.floor_ratio, "floor_ratio")
        if not (0.0 <= fl_r <= 1.0):
            raise ValueError(f"floor_ratio must lie in [0, 1], got {fl_r}")
        to_l = assert_finite_fp64(self.turnover_netting_lambda, "turnover_netting_lambda")
        if to_l < 0.0:
            raise ValueError(f"turnover_netting_lambda must be >= 0, got {to_l}")
        d_min = assert_finite_fp64(self.delta_min, "delta_min")
        if d_min <= 0.0:
            raise ValueError(f"delta_min must be > 0, got {d_min}")
        c_dec = assert_finite_fp64(self.cusum_decay, "cusum_decay")
        if not (0.0 <= c_dec < 1.0):
            raise ValueError(f"cusum_decay must lie in [0, 1), got {c_dec}")
        c_dr = assert_finite_fp64(self.cusum_drift, "cusum_drift")
        c_th = assert_finite_fp64(self.cusum_threshold, "cusum_threshold")
        if c_dr < 0.0 or c_th <= 0.0:
            raise ValueError("cusum_drift must be >= 0 and cusum_threshold > 0")
        if self.prior_vols is not None:
            if len(self.prior_vols) != len(names):
                raise ValueError("prior_vols length must match member_names")
            for v in self.prior_vols:
                vf = assert_finite_fp64(v, "prior_vols")
                if vf < 0.0:
                    raise ValueError("prior_vols entries must be >= 0")


@dataclass
class _PendingAdaHedgeFeedback:
    """Deferred feedback record: payload values are NEVER inspected until maturity drain."""

    emit_ts_ns: int
    matured_ts_ns: int
    seq_id: int
    losses: Any  # Opaque until matured_ts_ns <= decision_ts_ns (P0-B2-2!)
    turnover_omega: Any  # Opaque until maturity
    specialist_ics: Any  # Opaque until maturity
    issued_weights: np.ndarray | None  # Explicit caller-bound emission weights
    issued_eta: float | None  # Explicit caller-bound emission learning rate
    submit_weights: np.ndarray  # Causal weights in force at submit time (for overlapping delays!)
    submit_eta: float  # Causal eta in force at submit time


@dataclass
class _AdaHedgePartitionState:
    weights: np.ndarray
    cum_loss: np.ndarray  # Re-centered relative cumulative loss (scaled by cum_loss_scale; min==0)
    cum_loss_scale: float  # Positive scale factor preventing 2e308 overflow on (-1e308, +1e308)
    delta_sum: float
    eta: float
    n_updates: int
    realized_regret: float  # Exact shift-invariant running regret H_T - min_k L_{T, k}
    last_decision_ts_ns: int | None
    last_matured_ts_ns: int | None
    last_state_change_ts_ns: int | None  # P1-B5-6: clock of latest state-mutating drain
    issuance_ledger: dict[int, tuple[np.ndarray, float]]  # P1-B5-6: emit_ts -> (weights, eta)
    ewma_ic: np.ndarray
    peak_ic: np.ndarray
    cusum_stat: np.ndarray
    decay_alerts: np.ndarray
    ic_updates: int
    next_seq_id: int
    pending: list[_PendingAdaHedgeFeedback]


def _adahedge_mixability_gap_fp64(
    w_use: np.ndarray,
    shifted_s: np.ndarray,
    eta_use: float,
    *,
    scale_factor: float = 1.0,
) -> tuple[float, float]:
    """Cancellation-free & overflow-free AdaHedge mixability gap ``(h_shift, delta_s)``.

    Hardened against ``P1-B5-7`` & ``P3-P1-8``:
    - Evaluates mean, shift, and log-sum-exp strictly on positive support ``w_use > 0`` with
      ``log(w)`` included (fixing ``w=(0,.5,.5), l=(0,1000,1002), eta=1 -> log(cosh(1))``!).
    - Uses centered ``psi(x) = expm1(x) - x`` (exact 5-term Taylor for ``|x| <= 1e-4``)
      preserving tiny spreads down to ``1e-36`` and extreme spreads via ``scale_factor``.
    """
    pos_mask = w_use > 0.0
    if not bool(np.any(pos_mask)):
        return 0.0, 0.0
    w_pos = w_use[pos_mask]
    s_pos = shifted_s[pos_mask]
    h_s = math.fsum(float(pi) * float(si) for pi, si in zip(w_pos, s_pos, strict=True))
    if int(w_pos.size) == 1:
        return h_s * scale_factor, 0.0
    if not math.isfinite(eta_use) or eta_use <= 0.0:
        m_s = float(np.min(s_pos))
        return h_s * scale_factor, max(h_s - m_s, 0.0) * scale_factor

    eta_eff = eta_use * scale_factor
    d_vec = s_pos - h_s  # Exact centered deviations strictly on positive support
    x_vec = -eta_eff * d_vec
    if not bool(np.all(np.isfinite(x_vec))):
        m_s = float(np.min(s_pos))
        return h_s * scale_factor, max(h_s - m_s, 0.0) * scale_factor

    x_max = float(np.max(x_vec))
    if x_max > 500.0:
        # P3-P1-8: Overflow-safe log-sum-exp strictly on positive support WITH log(w_pos) included!
        log_terms = np.log(w_pos) + x_vec
        lt_max = float(np.max(log_terms))
        s_exp = math.fsum(math.exp(float(v) - lt_max) for v in log_terms)
        delta_unscaled = max((lt_max + math.log(s_exp)) / eta_eff, 0.0)
        return h_s * scale_factor, delta_unscaled * scale_factor

    # Centered psi(x) = exp(x) - 1 - x >= 0 everywhere; Taylor for |x| <= 1e-4 preserves 1e-36!
    psi_terms: list[float] = []
    for wi, xi in zip(w_pos, x_vec, strict=True):
        w_f = float(wi)
        x_f = float(xi)
        if abs(x_f) <= 1e-4:
            x2 = x_f * x_f
            psi_i = x2 * (0.5 + x_f * (1.0 / 6.0 + x_f * (1.0 / 24.0 + x_f / 120.0)))
        else:
            psi_i = math.expm1(x_f) - x_f
        psi_terms.append(w_f * psi_i)
    psi_sum = max(math.fsum(psi_terms), 0.0)
    delta_unscaled = math.log1p(psi_sum) / eta_eff
    return h_s * scale_factor, max(delta_unscaled, 0.0) * scale_factor


@dataclass(frozen=True)
class AdaHedgePartitionSnapshot:
    """Read-only diagnostic snapshot for a single FM-8 partition."""

    partition_code: int
    member_names: tuple[str, ...]
    weights: np.ndarray
    cum_loss: np.ndarray
    delta_sum: float
    eta: float
    n_updates: int
    n_pending_immature: int
    realized_regret: float
    ewma_ic: np.ndarray
    cusum_stat: np.ndarray
    decay_alerts: np.ndarray


class CausalAdaHedgeFixedShareAggregator:
    """Strictly causal delayed-maturity AdaHedge + Fixed-Share aggregator over ``F1``-``F5``.

    Pre-hardened invariants:
    - Strictly canonical 5 families ``F1``-``F5`` (and internal variations inside ``F1``-``F5``).
    - Hard FM-8 isolation per ``(market_id, instrument_type)`` partition (``0.000e+00`` bleed).
    - Deferred immature-payload validation (``P0-B2-2``): payloads with ``matured_ts_ns > t``
      are NEVER read or validated until ``drain_matured(t)`` reaches ``matured_ts_ns <= t``.
    - Transactional atomicity (``P1-B2-9``): any invalid matured payload rolls back 100% of
      state transitions & pending-queue pops cleanly.
    - Exact de Rooij et al. (JMLR 2014) AdaHedge parity when ``alpha_share=0, floor_ratio=0``.
    """

    def __init__(self, config: AdaHedgeConfig | None = None) -> None:
        self.config = config or AdaHedgeConfig()
        self.enabled = bool(self.config.enabled)
        self._prior = compute_family_hrp_prior(
            self.config.member_names,
            vols=self.config.prior_vols,
            family_map=self.config.member_families,
        )
        self._floor_vec = float(self.config.floor_ratio) * self._prior
        if float(self.config.floor_ratio) > 0.0:
            self._initial_weights = project_to_simplex_with_floor(self._prior, self._floor_vec)
        else:
            self._initial_weights = self._prior.copy()
        self._partitions: dict[int, _AdaHedgePartitionState] = {}

    @property
    def prior_weights(self) -> np.ndarray:
        return self._prior.copy()

    def _get_or_init_partition(self, pcode: int) -> _AdaHedgePartitionState:
        st = self._partitions.get(pcode)
        if st is None:
            k = len(self.config.member_names)
            st = _AdaHedgePartitionState(
                weights=self._initial_weights.copy(),
                cum_loss=np.zeros(k, dtype=np.float64),
                cum_loss_scale=1.0,
                delta_sum=0.0,
                eta=float("inf"),
                n_updates=0,
                realized_regret=0.0,
                last_decision_ts_ns=None,
                last_matured_ts_ns=None,
                last_state_change_ts_ns=None,
                issuance_ledger={},
                ewma_ic=np.zeros(k, dtype=np.float64),
                peak_ic=np.zeros(k, dtype=np.float64),
                cusum_stat=np.zeros(k, dtype=np.float64),
                decay_alerts=np.zeros(k, dtype=bool),
                ic_updates=0,
                next_seq_id=0,
                pending=[],
            )
            self._partitions[pcode] = st
        return st

    def submit_feedback(
        self,
        market_id: Any,
        instrument_type: Any,
        *,
        emit_ts_ns: int,
        matured_ts_ns: int,
        losses: Any,
        turnover_omega: Any = None,
        specialist_ics: Any = None,
        issued_weights: np.ndarray | None = None,
        issued_eta: float | None = None,
    ) -> int:
        """Enqueue delayed feedback strictly keyed by maturity clock.

        CRITICAL (``P0-B2-2`` & ``P1-B5-6``): Validates ONLY clocks, Mode A seal, partition code,
        and emission-time weights here. NEVER reads or inspects ``losses``, ``turnover_omega``,
        or ``specialist_ics`` before ``matured_ts_ns <= decision_ts_ns`` in ``drain_matured``!
        """
        pcode = fm8_partition_code(market_id, instrument_type)
        emit_i = validate_timestamp_ns(emit_ts_ns, "emit_ts_ns", data_mode=self.config.data_mode)
        mat_i = validate_timestamp_ns(
            matured_ts_ns, "matured_ts_ns", data_mode=self.config.data_mode
        )
        if mat_i < emit_i:
            raise ValueError(
                f"CAUSALITY_VIOLATION: matured_ts_ns ({mat_i}) < emit_ts_ns ({emit_i})"
            )
        k = len(self.config.member_names)
        iw_arr: np.ndarray | None = None
        if issued_weights is not None:
            iw_arr = np.asarray(issued_weights, dtype=np.float64).reshape(-1).copy()
            if (
                iw_arr.size != k
                or not bool(np.all(np.isfinite(iw_arr)))
                or bool(np.any(iw_arr < -1e-12))
                or abs(math.fsum(float(v) for v in iw_arr) - 1.0) > 1e-6
            ):
                raise ValueError("issued_weights must be finite length-K probability simplex")
        ie_val: float | None = None
        if issued_eta is not None:
            if isinstance(issued_eta, bool):
                raise TypeError("issued_eta must be float")
            ie_val = float(issued_eta)
            if math.isnan(ie_val) or ie_val <= 0.0:
                raise ValueError("issued_eta must be > 0 (or +inf)")
        if not self.enabled:
            return 0
        st = self._get_or_init_partition(pcode)
        # P1-B5-6: Check issuance_ledger & backdated state-change barrier INDEPENDENTLY for
        # BOTH issued_weights is None AND issued_eta is None (blocks partial-argument bypass!).
        if iw_arr is None or ie_val is None:
            rec = st.issuance_ledger.get(emit_i)
            if rec is not None:
                sub_w = rec[0].copy() if iw_arr is None else iw_arr.copy()
                sub_eta = float(rec[1]) if ie_val is None else float(ie_val)
            elif st.last_state_change_ts_ns is not None and emit_i < st.last_state_change_ts_ns:
                raise ValueError(
                    f"BACKDATED_SUBMISSION_WITHOUT_ISSUANCE_RECORD: emit_ts_ns ({emit_i}) "
                    f"precedes prior state-mutating drain ({st.last_state_change_ts_ns}) "
                    "with missing issued_weights/issued_eta and no recorded issuance snapshot"
                )
            else:
                sub_w = st.weights.copy() if iw_arr is None else iw_arr.copy()
                sub_eta = float(st.eta) if ie_val is None else float(ie_val)
        else:
            sub_w, sub_eta = iw_arr.copy(), float(ie_val)
        seq = st.next_seq_id
        st.next_seq_id += 1
        st.pending.append(
            _PendingAdaHedgeFeedback(
                emit_ts_ns=emit_i,
                matured_ts_ns=mat_i,
                seq_id=seq,
                losses=losses,
                turnover_omega=turnover_omega,
                specialist_ics=specialist_ics,
                issued_weights=iw_arr,
                issued_eta=ie_val,
                submit_weights=sub_w,
                submit_eta=sub_eta,
            )
        )
        return len(st.pending)

    def _apply_single_matured(
        self,
        st: _AdaHedgePartitionState,
        item: _PendingAdaHedgeFeedback,
    ) -> None:
        k = len(self.config.member_names)
        raw_losses = np.asarray(item.losses, dtype=np.float64).reshape(-1)
        if raw_losses.size != k:
            raise ValueError(f"Matured losses length {raw_losses.size} != K={k}")
        if not bool(np.all(np.isfinite(raw_losses))):
            raise ValueError("Matured losses contains non-finite values")

        # P1-B5-6: ALWAYS account loss, mixability gap, and turnover using the emission-bound
        # weight and eta record (never drain-time weights, even on emit == maturity ties!).
        w_use = item.issued_weights if item.issued_weights is not None else item.submit_weights
        eta_use = item.issued_eta if item.issued_eta is not None else item.submit_eta

        eff_loss = raw_losses.copy()
        if item.turnover_omega is not None and float(self.config.turnover_netting_lambda) > 0.0:
            omega = np.asarray(item.turnover_omega, dtype=np.float64)
            if omega.shape != (k, k):
                raise ValueError(f"turnover_omega shape {omega.shape} != ({k}, {k})")
            if not bool(np.all(np.isfinite(omega))):
                raise ValueError("turnover_omega contains non-finite values")
            omega_t = omega.T
            omega_sym = np.where(omega == omega_t, omega, 0.5 * omega + 0.5 * omega_t)
            eff_loss = eff_loss + float(self.config.turnover_netting_lambda) * (omega_sym @ w_use)
            if not bool(np.all(np.isfinite(eff_loss))):
                raise ValueError("Effective turnover-netted losses overflowed to non-finite")

        # Optional per-specialist CUSUM alpha-decay telemetry (rescued from metacognitive_agent)
        if item.specialist_ics is not None:
            ics = np.asarray(item.specialist_ics, dtype=np.float64).reshape(-1)
            if ics.size != k or not bool(np.all(np.isfinite(ics))):
                raise ValueError("specialist_ics must be finite length-K vector")
            st.ic_updates += 1
            if st.ic_updates == 1:
                st.ewma_ic = ics.copy()
                st.peak_ic = np.maximum(ics, 0.0)
            else:
                dec = float(self.config.cusum_decay)
                st.ewma_ic = dec * st.ewma_ic + (1.0 - dec) * ics
                st.peak_ic = np.maximum(st.peak_ic * 0.995, st.ewma_ic)
            drop = (st.peak_ic - ics) - float(self.config.cusum_drift)
            st.cusum_stat = np.maximum(0.0, st.cusum_stat + drop)
            st.decay_alerts = st.cusum_stat >= float(self.config.cusum_threshold)

        # P1-B5-7: Scale-safe + cancellation-free shift-invariant AdaHedge gap (1e-17..1e308)
        max_abs_l = float(np.max(np.abs(eff_loss)))
        l_scale = 2.0 if max_abs_l > 8e307 else 1.0
        eff_scaled = eff_loss / l_scale
        l_min_s = float(np.min(eff_scaled))
        shifted_s = eff_scaled - l_min_s

        h_shift, delta_s = _adahedge_mixability_gap_fp64(
            w_use, shifted_s, eta_use, scale_factor=l_scale
        )
        if not (math.isfinite(h_shift) and math.isfinite(delta_s)):
            raise ValueError("AdaHedge mixability gap overflowed to non-finite")

        st.delta_sum = st.delta_sum + delta_s
        if not math.isfinite(st.delta_sum):
            raise ValueError("AdaHedge delta_sum overflowed to non-finite")

        # Scale-safe cumulative relative loss update (never overflows 2e308!)
        new_scale = max(st.cum_loss_scale, l_scale)
        c_tmp = (st.cum_loss * (st.cum_loss_scale / new_scale)) + (
            shifted_s * (l_scale / new_scale)
        )
        if not bool(np.all(np.isfinite(c_tmp))):
            new_scale = new_scale * 2.0
            c_tmp = (st.cum_loss * (st.cum_loss_scale / new_scale)) + (
                shifted_s * (l_scale / new_scale)
            )
        c_drop_s = float(np.min(c_tmp))
        drop_scale = new_scale  # P1-B5-7: Preserve scale at which c_drop_s was computed!
        c_next = c_tmp - c_drop_s
        # Re-normalize scale if c_next grew large while keeping min == 0.0
        c_max_next = float(np.max(c_next))
        if c_max_next > 1e300:
            c_next = c_next * 0.5
            new_scale = new_scale * 2.0
        elif new_scale > 1.0 and c_max_next * new_scale <= 1e300:
            c_next = c_next * new_scale
            new_scale = 1.0

        st.cum_loss = c_next
        st.cum_loss_scale = new_scale
        h_s_un = math.fsum(float(pi) * float(si) for pi, si in zip(w_use, shifted_s, strict=True))
        regret_step = (h_s_un * (l_scale / drop_scale) - c_drop_s) * drop_scale
        if not math.isfinite(regret_step):
            regret_step = h_shift - c_drop_s * drop_scale
        st.realized_regret = st.realized_regret + regret_step
        st.n_updates += 1
        st.last_matured_ts_ns = (
            item.matured_ts_ns
            if st.last_matured_ts_ns is None
            else max(st.last_matured_ts_ns, item.matured_ts_ns)
        )

        log_k = math.log(float(k)) if k > 1 else 0.0
        if k == 1:
            st.eta = float("inf")
            st.weights = np.ones(1, dtype=np.float64)
            return

        if st.delta_sum > 0.0:
            st.eta = log_k / st.delta_sum
        else:
            st.eta = float("inf")

        alpha_share = float(self.config.alpha_share)
        if alpha_share == 0.0:
            # Exact de Rooij et al. (2014) AdaHedge weight map from scaled re-centered cum_loss
            c_shift = st.cum_loss
            if not math.isfinite(st.eta):
                raw_w = np.where(c_shift <= 0.0, self._prior, 0.0)
            else:
                eta_scaled = st.eta * st.cum_loss_scale
                if not math.isfinite(eta_scaled):
                    raw_w = np.where(c_shift <= 0.0, self._prior, 0.0)
                else:
                    raw_w = np.where(
                        c_shift <= 0.0,
                        self._prior,
                        self._prior * np.exp(-eta_scaled * c_shift),
                    )
            s_w = math.fsum(float(x) for x in raw_w)
            if s_w <= 0.0 or not math.isfinite(s_w):
                is_min = c_shift <= 0.0
                raw_w = np.where(is_min, 1.0, 0.0)
                s_w = math.fsum(float(x) for x in raw_w)
            p_next = raw_w / s_w
        else:
            # ICML 2025 Fixed-Share dynamic-regret update anchored to Family-HRP prior
            eta_eff = (log_k / max(st.delta_sum, float(self.config.delta_min))) * l_scale
            if not math.isfinite(eta_eff):
                exps_step = np.where(shifted_s <= 0.0, st.weights, 0.0)
            else:
                exps_step = np.where(
                    shifted_s <= 0.0, st.weights, st.weights * np.exp(-eta_eff * shifted_s)
                )
            s_step = math.fsum(float(x) for x in exps_step)
            if s_step > 0.0 and math.isfinite(s_step):
                p_tilde = exps_step / s_step
            else:
                is_min = shifted_s <= 0.0
                raw_min = np.where(is_min, 1.0, 0.0)
                p_tilde = raw_min / math.fsum(float(x) for x in raw_min)
            p_next = (1.0 - alpha_share) * p_tilde + alpha_share * self._prior

        if float(self.config.floor_ratio) > 0.0:
            p_next = project_to_simplex_with_floor(p_next, self._floor_vec)
        else:
            s_p = math.fsum(float(x) for x in p_next)
            p_next = p_next / s_p if s_p > 0.0 else self._prior.copy()

        # Pre-commit validation (P1-B5-7): never commit non-finite weights or statistics!
        if (
            not bool(np.all(np.isfinite(p_next)))
            or abs(math.fsum(float(x) for x in p_next) - 1.0) > 1e-6
            or not math.isfinite(st.realized_regret)
        ):
            raise ValueError("AdaHedge candidate state validation failed (non-finite state)")
        st.weights = p_next

    def drain_matured(
        self,
        market_id: Any,
        instrument_type: Any,
        decision_ts_ns: int,
    ) -> int:
        """Atomically drain ONLY queued items with ``matured_ts_ns <= decision_ts_ns``."""
        pcode = fm8_partition_code(market_id, instrument_type)
        dec_i = validate_timestamp_ns(
            decision_ts_ns, "decision_ts_ns", data_mode=self.config.data_mode
        )
        if not self.enabled:
            return 0
        st = self._get_or_init_partition(pcode)
        if st.last_decision_ts_ns is not None and dec_i < st.last_decision_ts_ns:
            raise ValueError(
                f"MONOTONIC_CLOCK_VIOLATION: decision_ts_ns ({dec_i}) < "
                f"last_decision_ts_ns ({st.last_decision_ts_ns}) on partition {pcode}"
            )

        matured = [item for item in st.pending if item.matured_ts_ns <= dec_i]
        still_pending = [item for item in st.pending if item.matured_ts_ns > dec_i]
        if not matured:
            st.last_decision_ts_ns = dec_i
            return 0

        matured.sort(key=lambda x: (x.matured_ts_ns, x.emit_ts_ns, x.seq_id))

        # Transactional copy: commit ONLY if every matured item validates & applies cleanly!
        cand = _AdaHedgePartitionState(
            weights=st.weights.copy(),
            cum_loss=st.cum_loss.copy(),
            cum_loss_scale=st.cum_loss_scale,
            delta_sum=st.delta_sum,
            eta=st.eta,
            n_updates=st.n_updates,
            realized_regret=st.realized_regret,
            last_decision_ts_ns=dec_i,
            last_matured_ts_ns=st.last_matured_ts_ns,
            last_state_change_ts_ns=dec_i,
            issuance_ledger=dict(st.issuance_ledger),
            ewma_ic=st.ewma_ic.copy(),
            peak_ic=st.peak_ic.copy(),
            cusum_stat=st.cusum_stat.copy(),
            decay_alerts=st.decay_alerts.copy(),
            ic_updates=st.ic_updates,
            next_seq_id=st.next_seq_id,
            pending=still_pending,
        )
        for item in matured:
            self._apply_single_matured(cand, item)

        self._partitions[pcode] = cand
        return len(matured)

    def get_weights(
        self,
        market_id: Any,
        instrument_type: Any,
        *,
        decision_ts_ns: int,
    ) -> np.ndarray:
        """Drain matured feedback up to ``decision_ts_ns`` and return causal simplex weights."""
        pcode = fm8_partition_code(market_id, instrument_type)
        dec_i = validate_timestamp_ns(
            decision_ts_ns, "decision_ts_ns", data_mode=self.config.data_mode
        )
        if not self.enabled:
            return self._initial_weights.copy()
        self.drain_matured(market_id, instrument_type, dec_i)
        st = self._get_or_init_partition(pcode)
        # P1-B5-6: Record exact causal issuance snapshot at dec_i so delayed feedback binds to it!
        if dec_i not in st.issuance_ledger:
            st.issuance_ledger[dec_i] = (st.weights.copy(), float(st.eta))
        return st.weights.copy()

    def aggregate(
        self,
        market_id: Any,
        instrument_type: Any,
        *,
        decision_ts_ns: int,
        member_predictions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Causally drain matured feedback and return ``(fused_prediction, weights_used)``."""
        preds = np.asarray(member_predictions, dtype=np.float64)
        k = len(self.config.member_names)
        if preds.ndim < 1 or int(preds.shape[-1]) != k:
            raise ValueError(f"member_predictions last dim must be K={k}, got {preds.shape}")
        if not bool(np.all(np.isfinite(preds))):
            raise ValueError("member_predictions contains non-finite values")
        w = self.get_weights(market_id, instrument_type, decision_ts_ns=decision_ts_ns)
        fused = np.tensordot(preds, w, axes=([-1], [0]))
        return np.asarray(fused, dtype=np.float64), w

    def snapshot(self, market_id: Any, instrument_type: Any) -> AdaHedgePartitionSnapshot:
        """Return immutable telemetry snapshot for a single FM-8 partition."""
        pcode = fm8_partition_code(market_id, instrument_type)
        st = self._get_or_init_partition(pcode)
        regret = st.realized_regret if st.n_updates > 0 else 0.0
        max_c = float(np.max(np.abs(st.cum_loss))) if st.cum_loss.size > 0 else 0.0
        if st.cum_loss_scale == 1.0:
            cum_out = st.cum_loss.copy()
        elif max_c <= 1.797e308 / st.cum_loss_scale:
            cum_out = st.cum_loss * st.cum_loss_scale
        else:
            cum_out = st.cum_loss.copy()
        return AdaHedgePartitionSnapshot(
            partition_code=pcode,
            member_names=self.config.member_names,
            weights=st.weights.copy(),
            cum_loss=cum_out,
            delta_sum=float(st.delta_sum),
            eta=float(st.eta),
            n_updates=int(st.n_updates),
            n_pending_immature=len(st.pending),
            realized_regret=float(regret),
            ewma_ic=st.ewma_ic.copy(),
            cusum_stat=st.cusum_stat.copy(),
            decay_alerts=st.decay_alerts.copy(),
        )


@dataclass(frozen=True)
class AdaHedgeFusionOutput:
    """Structured output of ``AdaHedgeFusionBridge``."""

    fused_score: Tensor
    base_fused: Tensor
    delta_score: Tensor
    disagreement_std: Tensor


class AdaHedgeFusionBridge(nn.Module):
    """Differentiable PyTorch fusion bridge over ``F1``-``F5`` members with epistemic damping.

    Strictly pointwise across assets (`0.000e+00` permutation equivariance & FM-8 isolation),
    Single-Zero ``W_out = 0`` residual initialization, and ``enabled=False => 0.000e+00``
    pass-through equal to ``sum_k w_k * z_k``.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        eps_dis: float = 1e-4,
        seed: int = 150502,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or eps_dis <= 0.0 or not math.isfinite(eps_dis):
            raise ValueError("hidden_dim >= 1 and finite eps_dis > 0 required")
        self.hidden_dim = int(hidden_dim)
        self.eps_dis = float(eps_dis)
        self.enabled = bool(enabled)

        self.in_proj = _make_isolated_linear(3, self.hidden_dim, bias=True, dtype=torch.float32)
        self.out_proj = _make_isolated_linear(self.hidden_dim, 1, bias=False, dtype=torch.float32)
        _init_orthogonal_isolated(self.in_proj.weight, seed=int(seed))
        with torch.no_grad():
            self.in_proj.bias.zero_()
            self.out_proj.weight.zero_()

    def forward(self, member_scores: Tensor, weights: Tensor) -> AdaHedgeFusionOutput:
        """Fuse ``member_scores [..., K]`` with simplex ``weights [..., K]`` or ``[K]``."""
        assert_strict_ieee_fp32_runtime_policy(device=member_scores.device)
        _assert_ieee_fp32_or_fp64(member_scores, "member_scores")
        _assert_ieee_fp32_or_fp64(weights, "weights")
        if member_scores.ndim < 2:
            raise ValueError(
                f"member_scores must be at least 2-D [..., K], got {tuple(member_scores.shape)}"
            )
        k = int(member_scores.shape[-1])
        if int(weights.shape[-1]) != k:
            raise ValueError(f"weights last dim {weights.shape[-1]} != K={k}")

        device = member_scores.device
        s64 = member_scores.to(dtype=torch.float64)
        w64 = weights.to(device=device, dtype=torch.float64)
        if not (torch.isfinite(s64).all() and torch.isfinite(w64).all()):
            raise ValueError("member_scores and weights must be finite")
        if (w64 < -1e-12).any() or ((w64.sum(dim=-1) - 1.0).abs() > 1e-6).any():
            raise ValueError("weights must lie on the probability simplex (w >= 0, sum == 1)")

        # Broadcast weights cleanly to member_scores shape
        while w64.ndim < s64.ndim:
            w64 = w64.unsqueeze(-2)

        # P1-B5-2: Compute native baseline AND weighted dispersion strictly on positive support
        # with safe prescaling before squaring so (1e200, 0) with weights (0, 1) NEVER yields NaN!
        prom_dtype = torch.promote_types(member_scores.dtype, weights.dtype)
        s_nat = member_scores.to(device=device, dtype=prom_dtype)
        w_nat = weights.to(device=device, dtype=prom_dtype)
        while w_nat.ndim < s_nat.ndim:
            w_nat = w_nat.unsqueeze(-2)
        base_nat = torch.where(w_nat > 0.0, s_nat * w_nat, torch.zeros_like(s_nat)).sum(dim=-1)

        pos_w = w64 > 0.0
        zeros_s = torch.zeros_like(s64)
        base_fused = torch.where(pos_w, s64 * w64, zeros_s).sum(dim=-1)
        diff = torch.where(pos_w, s64 - base_fused.unsqueeze(-1), zeros_s)
        d_scale = diff.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        d_unit = diff / d_scale
        var_unit = torch.where(pos_w, w64 * (d_unit * d_unit), zeros_s).sum(dim=-1)
        # P1-B5-2: Smooth C^inf sqrt(var + eps^2) without sqrt(0) backward singularity on
        # unanimous/zero/single-support inputs AND overflow-free up to 1e308!
        d_scale_s = d_scale.squeeze(-1)
        eps_dis_t = torch.full_like(base_fused, float(self.eps_dis))
        m_dis = torch.maximum(d_scale_s, eps_dis_t).detach()
        rd_s = d_scale_s / m_dis
        rd_e = eps_dis_t / m_dis
        dis_std = m_dis * torch.sqrt((rd_s * rd_s) * var_unit + (rd_e * rd_e))

        if not self.enabled:
            return AdaHedgeFusionOutput(
                fused_score=base_nat,
                base_fused=base_nat,
                delta_score=torch.zeros_like(base_nat),
                disagreement_std=dis_std.to(dtype=prom_dtype),
            )

        snr = base_fused / dis_std
        feats = torch.stack((torch.tanh(base_fused), torch.tanh(dis_std), torch.tanh(snr)), dim=-1)
        in_w = self.in_proj.weight.to(device=device, dtype=torch.float64)
        in_b = self.in_proj.bias.to(device=device, dtype=torch.float64)
        out_w = self.out_proj.weight.to(device=device, dtype=torch.float64)
        h = torch.tanh(F.linear(feats, in_w, in_b))
        delta = F.linear(h, out_w).squeeze(-1)
        delta_nat = delta.to(dtype=prom_dtype)
        fused_nat = base_nat + delta_nat
        return AdaHedgeFusionOutput(
            fused_score=attach_strict_ieee_fp32_backward_guard(fused_nat),
            base_fused=attach_strict_ieee_fp32_backward_guard(base_nat),
            delta_score=attach_strict_ieee_fp32_backward_guard(delta_nat),
            disagreement_std=attach_strict_ieee_fp32_backward_guard(dis_std.to(dtype=prom_dtype)),
        )


# ---------------------------------------------------------------------------
# PRIMITIVE 3: SmoothProximalFactorNeutralDFLLayer + SmoothPreTradeStressScreener
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreTradeStressOutput:
    """Output of C^inf ``S=5`` causal pre-trade counterfactual stress screener."""

    scenario_pnls: Tensor  # [B, 5]
    worst_case_pnl: Tensor  # [B]
    expected_stress_cvar: Tensor  # [B]
    stress_pass_score: Tensor  # [B]


class SmoothPreTradeStressScreener(nn.Module):
    """Rescued ``T6`` ``S=5`` pre-trade causal shock simulator upgraded to C^inf FP64.

    Replaces discontinuous ``torch.sort`` / ``abs`` / ``F.relu`` / ``clamp`` in
    ``wave6_rl_innovations_sota.py:1600-1715`` with smooth Charbonnier abs, ``_cinf_softplus_tau``,
    ``tanh`` participation saturation, and ``envelope_smooth_cvar_cinf`` (passing FP64
    ``gradcheck`` even at exact ``w == 0``, ``w == w_prev``, and exact scenario ties!).
    """

    def __init__(
        self,
        *,
        aum_usd: float = 10_000_000.0,
        impact_eta: float = 0.15,
        stress_budget: float = 0.035,
        cvar_p_tail: float = 0.40,
        cvar_tau: float = 1e-3,
        smooth_eps: float = 1e-4,
        softmin_beta: float = 25.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        # NEW-P2-1: Validate ALL parameters finite & strictly in-domain at construction!
        aum_f = assert_finite_fp64(aum_usd, "aum_usd")
        eta_f = assert_finite_fp64(impact_eta, "impact_eta")
        bud_f = assert_finite_fp64(stress_budget, "stress_budget")
        pt_f = assert_finite_fp64(cvar_p_tail, "cvar_p_tail")
        ct_f = assert_finite_fp64(cvar_tau, "cvar_tau")
        se_f = assert_finite_fp64(smooth_eps, "smooth_eps")
        sb_f = assert_finite_fp64(softmin_beta, "softmin_beta")
        if aum_f <= 0.0 or eta_f < 0.0 or bud_f <= 0.0:
            raise ValueError("Invalid SmoothPreTradeStressScreener parameters")
        if not (0.0 < pt_f < 1.0) or ct_f <= 0.0 or se_f <= 0.0:
            raise ValueError("Invalid smooth CVaR parameters")
        if sb_f <= 0.0:
            raise ValueError(f"softmin_beta must be finite and strictly > 0, got {sb_f}")
        self.aum_usd = aum_f
        self.impact_eta = eta_f
        self.stress_budget = bud_f
        self.cvar_p_tail = pt_f
        self.cvar_tau = ct_f
        self.smooth_eps = se_f
        self.softmin_beta = sb_f
        if type(enabled) is not bool:
            raise TypeError(
                f"SmoothPreTradeStressScreener.enabled must be strict bool, "
                f"got {type(enabled).__name__}"
            )
        self.enabled = enabled

    def forward(
        self,
        w_cand: Tensor,
        w_prev: Tensor,
        alpha_scores: Tensor,
        vol: Tensor,
        adv_usd: Tensor,
        asset_mask: Tensor | None = None,
    ) -> PreTradeStressOutput:
        """Evaluate ``S=5`` strictly causal pre-trade shocks with C^inf Envelope CVaR."""
        assert_strict_ieee_fp32_runtime_policy(device=w_cand.device)
        _assert_ieee_fp32_or_fp64(w_cand, "w_cand")
        _assert_ieee_fp32_or_fp64(w_prev, "w_prev")
        _assert_ieee_fp32_or_fp64(alpha_scores, "alpha_scores")
        _assert_ieee_fp32_or_fp64(vol, "vol")
        _assert_ieee_fp32_or_fp64(adv_usd, "adv_usd")

        orig_dtype = w_cand.dtype
        device = w_cand.device
        wc_raw = w_cand.to(dtype=torch.float64)
        wp_raw = w_prev.to(device=device, dtype=torch.float64)
        alpha_raw = alpha_scores.to(device=device, dtype=torch.float64)
        v_raw = vol.to(device=device, dtype=torch.float64)
        adv_raw = adv_usd.to(device=device, dtype=torch.float64)

        if asset_mask is not None:
            m_bool = asset_mask.to(device=device, dtype=torch.bool)
            m = m_bool.to(dtype=torch.float64)
        else:
            m_bool = torch.ones_like(wc_raw, dtype=torch.bool)
            m = torch.ones_like(wc_raw)

        # P1-B5-9: Sanitize inactive padding BEFORE validation & nonlinear arithmetic!
        zeros_w = torch.zeros_like(wc_raw)
        ones_w = torch.ones_like(wc_raw)
        wc = torch.where(m_bool, wc_raw, zeros_w)
        wp = torch.where(m_bool, wp_raw, zeros_w)
        alpha = torch.where(m_bool, alpha_raw, zeros_w)
        v = torch.where(m_bool, v_raw, zeros_w)
        adv = torch.where(m_bool, adv_raw, ones_w)

        if not (
            torch.isfinite(wc).all()
            and torch.isfinite(wp).all()
            and torch.isfinite(alpha).all()
            and torch.isfinite(v).all()
            and torch.isfinite(adv).all()
        ):
            raise ValueError("SmoothPreTradeStressScreener active inputs must be finite")
        if (v < 0.0).any() or (adv <= 0.0).any():
            raise ValueError("vol must be >= 0 and adv_usd must be > 0")

        if not self.enabled:
            b_shape = wc.shape[:-1]
            return PreTradeStressOutput(
                scenario_pnls=torch.zeros((*b_shape, 5), device=device, dtype=orig_dtype),
                worst_case_pnl=torch.zeros(b_shape, device=device, dtype=orig_dtype),
                expected_stress_cvar=torch.zeros(b_shape, device=device, dtype=orig_dtype),
                stress_pass_score=torch.ones(b_shape, device=device, dtype=orig_dtype),
            )

        eps = float(self.smooth_eps)
        eps_sq = eps * eps

        def _sabs(x: Tensor) -> Tensor:
            return torch.hypot(x, torch.full_like(x, eps)) - eps

        wc_m = wc * m
        w_abs = m * _sabs(wc_m)
        dw = m * _sabs((wc - wp) * m)
        part = m * torch.tanh(dw * (self.aum_usd / adv))

        # S0: 3x volatility tail shock + 2x Almgren-Chriss impact
        s0_pnl = (
            m * (-2.0 * v * w_abs - 2.0 * self.impact_eta * v * torch.sqrt(part + eps_sq) * dw)
        ).sum(dim=-1)

        # S1: Cross-sectional factor reversal
        s1_pnl = (m * (-1.5 * v * torch.tanh(alpha) * wc_m)).sum(dim=-1)

        # S2: 80% liquidity freeze (ADV drops to 20%)
        part_freeze = m * torch.tanh(w_abs * (self.aum_usd / (0.20 * adv)))
        s2_pnl = (
            m * (-self.impact_eta * (2.0 * v) * torch.sqrt(part_freeze + eps_sq) * w_abs)
        ).sum(dim=-1)

        # S3: Top-position HHI concentration crash
        gross_w = w_abs.sum(dim=-1, keepdim=True) + eps
        conc_share = w_abs / gross_w
        s3_pnl = (m * (-6.0 * v * w_abs * conc_share)).sum(dim=-1)

        # S4: Crowded short & net-beta squeeze (mask AFTER softplus -> 0.000e+00 masked leak!)
        short_w = m * _cinf_softplus_tau(-wc_m, tau=eps)
        net_beta = _sabs(wc_m.sum(dim=-1))
        s4_pnl = (m * (-2.5 * v * short_w - 0.5 * v * w_abs)).sum(dim=-1) - 0.03 * net_beta

        scenario_pnls = torch.stack((s0_pnl, s1_pnl, s2_pnl, s3_pnl, s4_pnl), dim=-1)
        s_min = scenario_pnls.amin(dim=-1, keepdim=True)
        worst_case_pnl = (
            s_min.squeeze(-1)
            - torch.logsumexp(-self.softmin_beta * (scenario_pnls - s_min), dim=-1)
            / self.softmin_beta
        )
        stress_cvar = envelope_smooth_cvar_cinf(
            -scenario_pnls, p_tail=self.cvar_p_tail, tau=self.cvar_tau
        )
        stress_pass = torch.sigmoid(
            torch.clamp(self.stress_budget - stress_cvar, min=-1e6, max=1e6) * 40.0
        )
        return PreTradeStressOutput(
            scenario_pnls=attach_strict_ieee_fp32_backward_guard(
                scenario_pnls.to(dtype=orig_dtype)
            ),
            worst_case_pnl=attach_strict_ieee_fp32_backward_guard(
                worst_case_pnl.to(dtype=orig_dtype)
            ),
            expected_stress_cvar=attach_strict_ieee_fp32_backward_guard(
                stress_cvar.to(dtype=orig_dtype)
            ),
            stress_pass_score=attach_strict_ieee_fp32_backward_guard(
                stress_pass.to(dtype=orig_dtype)
            ),
        )


def _resolve_asset_partition_groups(
    n_assets: int,
    *,
    market_id: Any = MarketId.US_EQ,
    instrument_type: Any = InstrumentType.SINGLE_STOCK_US,
    asset_partition_ids: Tensor | Sequence[int] | np.ndarray | None = None,
    asset_markets: Sequence[Any] | None = None,
    asset_instruments: Sequence[Any] | None = None,
) -> list[tuple[int, MarketId, InstrumentType, list[int]]]:
    """Validate and partition an asset axis strictly by FM-8 ``(market_id, instrument_type)``.

    Closes ``P0-B5-5``: prevents cross-market and cross-instrument neutrality/factor/OW bleed by
    resolving every asset slot to a verified ``(pcode, MarketId, InstrumentType)`` group!
    """
    if asset_partition_ids is not None and (
        asset_markets is not None or asset_instruments is not None
    ):
        raise ValueError(
            "Pass either asset_partition_ids OR asset_markets/asset_instruments, not both"
        )
    if asset_partition_ids is not None:
        if isinstance(asset_partition_ids, Tensor):
            if (
                asset_partition_ids.dtype == torch.bool
                or asset_partition_ids.is_floating_point()
                or asset_partition_ids.is_complex()
            ):
                raise TypeError("asset_partition_ids tensor must have integer dtype")
            codes_raw = asset_partition_ids.detach().cpu().reshape(-1).tolist()
        elif isinstance(asset_partition_ids, np.ndarray):
            if asset_partition_ids.dtype == np.bool_ or not np.issubdtype(
                asset_partition_ids.dtype, np.integer
            ):
                raise TypeError("asset_partition_ids array must have integer dtype")
            codes_raw = asset_partition_ids.reshape(-1).tolist()
        else:
            codes_raw = list(asset_partition_ids)
        if len(codes_raw) != n_assets:
            raise ValueError(f"asset_partition_ids length {len(codes_raw)} != N={n_assets}")
        groups: dict[int, tuple[MarketId, InstrumentType, list[int]]] = {}
        for idx, raw_c in enumerate(codes_raw):
            if isinstance(raw_c, bool) or not isinstance(raw_c, (int, np.integer)):
                raise TypeError(f"asset_partition_ids[{idx}] must be int, got {type(raw_c)}")
            c_i = int(raw_c)
            if c_i < 0:
                raise ValueError(f"Negative FM-8 partition code: {c_i}")
            m_i = coerce_market_id(c_i // 16)
            inst_i = coerce_instrument_type(c_i % 16)
            pcode = fm8_partition_code(m_i, inst_i)
            if pcode not in groups:
                groups[pcode] = (m_i, inst_i, [])
            groups[pcode][2].append(idx)
        return [(pc, vals[0], vals[1], vals[2]) for pc, vals in sorted(groups.items())]

    if asset_markets is not None or asset_instruments is not None:
        m_list = (
            [coerce_market_id(m) for m in asset_markets]
            if asset_markets is not None
            else [coerce_market_id(market_id)] * n_assets
        )
        i_list = (
            [coerce_instrument_type(inst) for inst in asset_instruments]
            if asset_instruments is not None
            else [coerce_instrument_type(instrument_type)] * n_assets
        )
        if len(m_list) != n_assets or len(i_list) != n_assets:
            raise ValueError(
                f"asset_markets ({len(m_list)}) / asset_instruments ({len(i_list)}) != N={n_assets}"
            )
        groups = {}
        for idx, (m_i, inst_i) in enumerate(zip(m_list, i_list, strict=True)):
            pcode = fm8_partition_code(m_i, inst_i)
            if pcode not in groups:
                groups[pcode] = (m_i, inst_i, [])
            groups[pcode][2].append(idx)
        return [(pc, vals[0], vals[1], vals[2]) for pc, vals in sorted(groups.items())]

    m_def = coerce_market_id(market_id)
    i_def = coerce_instrument_type(instrument_type)
    pcode = fm8_partition_code(m_def, i_def)
    return [(pcode, m_def, i_def, list(range(n_assets)))]


# CARBON-XSEAM-P0-4: Match canonical closed 9-partition FM-8 universe (never 3*7=21!).
_CANONICAL_FM8_PARTITION_SLOTS: int = len(LEGAL_FM8_PARTITION_IDS)


def _resolve_partition_gross_budgets(
    part_groups: Sequence[tuple[int, MarketId, InstrumentType, list[int]]],
    total_gross_cap: float,
    partition_gross_budgets: Mapping[int, float] | None = None,
    *,
    explicit_partitioning: bool = False,
) -> list[float]:
    """Allocate fixed FM-8-independent partition gross budgets summing <= total_gross_cap.

    Closes ``NEW-P0-2`` while preserving ``P0-B5-5``:
    - Explicit ``partition_gross_budgets`` validates ALL configured entries and enforces exact
      rational ``sum(Fraction(v)) <= Fraction(total_gross_cap)`` (ZERO tolerance above cap!).
    - Default budgets under explicit partitioning divide by the fixed static FM-8 partition
      universe count ``_CANONICAL_FM8_PARTITION_SLOTS`` (NEVER ``len(part_groups)``!), so
      adding or removing an unrelated peer partition leaves every partition's budget and
      emitted weights strictly unchanged (``0.000e+00`` drift!) while guaranteeing exact
      full-row gross ``<= total_gross_cap``.
    """
    g_tot = assert_finite_fp64(total_gross_cap, "gross_cap")
    if g_tot <= 0.0:
        raise ValueError(f"gross_cap must be > 0, got {g_tot}")
    k = len(part_groups)
    if partition_gross_budgets is not None:
        all_frac = Fraction(0)
        for k_raw, v_raw in partition_gross_budgets.items():
            if isinstance(k_raw, bool) or not isinstance(k_raw, (int, np.integer)):
                raise TypeError(
                    f"partition_gross_budgets keys must be int partition codes, got {k_raw!r}"
                )
            bp_all = assert_finite_fp64(v_raw, f"budget[{int(k_raw)}]")
            if bp_all < 0.0:
                raise ValueError(f"Partition gross budget must be >= 0, got {bp_all}")
            all_frac += Fraction(bp_all)
        if all_frac > Fraction(g_tot):
            raise ValueError(
                f"PARTITION_GROSS_BUDGETS_EXCEED_CAP: exact sum(partition budgets)="
                f"{float(all_frac):.17g} > gross_cap={g_tot:.17g}"
            )
        budgets: list[float] = []
        for pcode, _m, _inst, _idxs in part_groups:
            if pcode not in partition_gross_budgets:
                raise ValueError(
                    f"MISSING_PARTITION_GROSS_BUDGET: partition {pcode} absent from "
                    "partition_gross_budgets"
                )
            budgets.append(float(partition_gross_budgets[pcode]))
        return budgets
    if not explicit_partitioning and k == 1:
        return [g_tot]
    # Fixed static FM-8 universe budget independent of len(part_groups), rounded DOWN to guarantee
    # exact rational sum <= g_tot across any subset of canonical FM-8 partitions!
    slots = _CANONICAL_FM8_PARTITION_SLOTS
    each = g_tot / float(slots)
    while Fraction(each) * slots > Fraction(g_tot):
        each = math.nextafter(each, 0.0)
    return [each] * k


@dataclass(frozen=True)
class ProximalDFLConfig:
    """Configuration for ``SmoothProximalFactorNeutralDFLLayer``."""

    market_neutral: bool = True
    max_weight: float = 0.20
    gross_cap: float = 1.0
    ridge_lambda: float = 1.0
    prox_l1_inertia: float = 0.015
    prox_impact32_inertia: float = 0.05
    prox_eps_abs: float = 1e-4
    prox_tau_soft: float = 1e-3
    prox_eps_root: float = 1e-4
    stress_hidden_dim: int = 16
    stress_max_log_damp: float = 1.0
    stress_aum_usd: float = 10_000_000.0
    stress_impact_eta: float = 0.15
    stress_budget: float = 0.035
    stress_cvar_tau: float = 1e-3
    sharpe_weight: float = 1.0
    cvar_weight: float = 0.5
    turnover_weight: float = 0.1
    pfyl_weight: float = 0.0
    pfyl_num_samples: int = 4
    pfyl_sigma: float = 0.05
    pfyl_rho: float = 1.0
    score_l2_anchor: float = 1e-3
    cvar_p_tail: float = 0.05
    cvar_tau: float = 1e-3
    turnover_smoothing_eps: float = 1e-4
    sharpe_eps: float = 1e-4
    risk_aversion: float = 1.0
    vol_floor: float = 1e-3
    ow_lambda: float = 0.002
    ow_decay: float = 0.5
    ow_self_impact_lambda: float = 0.0
    strip_passive_beta: bool = False
    partition_gross_budgets: Mapping[int, float] | None = None
    seed: int = 150503
    enabled: bool = True

    def __post_init__(self) -> None:
        for _bname in ("market_neutral", "strip_passive_beta", "enabled"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"ProximalDFLConfig.{_bname} must be strict bool, got {type(_bval).__name__}"
                )
        # NEW-P2-1: Enforce finite & domain bounds on EVERY public config float (reject NaN/Inf!)
        mw = assert_finite_fp64(self.max_weight, "max_weight")
        gc = assert_finite_fp64(self.gross_cap, "gross_cap")
        rl = assert_finite_fp64(self.ridge_lambda, "ridge_lambda")
        if mw <= 0.0 or gc <= 0.0 or rl <= 0.0:
            raise ValueError("max_weight, gross_cap, ridge_lambda must be > 0")
        p_l1 = assert_finite_fp64(self.prox_l1_inertia, "prox_l1_inertia")
        p_32 = assert_finite_fp64(self.prox_impact32_inertia, "prox_impact32_inertia")
        if p_l1 < 0.0 or p_32 < 0.0:
            raise ValueError("prox inertia parameters must be >= 0")
        if (
            assert_finite_fp64(self.prox_eps_abs, "prox_eps_abs") <= 0.0
            or assert_finite_fp64(self.prox_tau_soft, "prox_tau_soft") <= 0.0
            or assert_finite_fp64(self.prox_eps_root, "prox_eps_root") <= 0.0
        ):
            raise ValueError("prox smoothing parameters must be finite > 0")
        if (
            assert_finite_fp64(self.stress_max_log_damp, "stress_max_log_damp") < 0.0
            or assert_finite_fp64(self.stress_aum_usd, "stress_aum_usd") <= 0.0
            or assert_finite_fp64(self.stress_impact_eta, "stress_impact_eta") < 0.0
            or assert_finite_fp64(self.stress_budget, "stress_budget") <= 0.0
            or assert_finite_fp64(self.stress_cvar_tau, "stress_cvar_tau") <= 0.0
        ):
            raise ValueError("Invalid stress screener config parameters")
        if (
            assert_finite_fp64(self.sharpe_weight, "sharpe_weight") < 0.0
            or assert_finite_fp64(self.cvar_weight, "cvar_weight") < 0.0
            or assert_finite_fp64(self.turnover_weight, "turnover_weight") < 0.0
        ):
            raise ValueError("Loss weights (sharpe/cvar/turnover) must be finite >= 0")
        pf_w = assert_finite_fp64(self.pfyl_weight, "pfyl_weight")
        pf_s = assert_finite_fp64(self.pfyl_sigma, "pfyl_sigma")
        pf_r = assert_finite_fp64(self.pfyl_rho, "pfyl_rho")
        sl2 = assert_finite_fp64(self.score_l2_anchor, "score_l2_anchor")
        if pf_w < 0.0 or self.pfyl_num_samples < 1 or pf_s <= 0.0:
            raise ValueError("Invalid PFYL parameters")
        if pf_r <= 0.0 or sl2 < 0.0:
            raise ValueError("pfyl_rho > 0 and score_l2_anchor >= 0 required")
        cp = assert_finite_fp64(self.cvar_p_tail, "cvar_p_tail")
        ct = assert_finite_fp64(self.cvar_tau, "cvar_tau")
        if not (0.0 < cp < 1.0) or ct <= 0.0:
            raise ValueError("Invalid CVaR parameters")
        if (
            assert_finite_fp64(self.turnover_smoothing_eps, "turnover_smoothing_eps") <= 0.0
            or assert_finite_fp64(self.sharpe_eps, "sharpe_eps") <= 0.0
        ):
            raise ValueError("turnover_smoothing_eps and sharpe_eps must be finite > 0")
        if (
            assert_finite_fp64(self.risk_aversion, "risk_aversion") <= 0.0
            or assert_finite_fp64(self.vol_floor, "vol_floor") <= 0.0
        ):
            raise ValueError("risk_aversion and vol_floor must be > 0")
        ow_l = assert_finite_fp64(self.ow_lambda, "ow_lambda")
        ow_d = assert_finite_fp64(self.ow_decay, "ow_decay")
        if ow_l < 0.0 or not (0.0 <= ow_d <= 1.0):
            raise ValueError("ow_lambda >= 0 and ow_decay in [0, 1] required")
        if assert_finite_fp64(self.ow_self_impact_lambda, "ow_self_impact_lambda") < 0.0:
            raise ValueError("ow_self_impact_lambda must be finite >= 0")
        if self.partition_gross_budgets is not None:
            tot_b = Fraction(0)
            for k_b, v_b in self.partition_gross_budgets.items():
                if isinstance(k_b, bool) or not isinstance(k_b, (int, np.integer)):
                    raise TypeError("partition_gross_budgets keys must be int partition codes")
                bv = assert_finite_fp64(v_b, f"partition_gross_budgets[{int(k_b)}]")
                if bv < 0.0:
                    raise ValueError("partition_gross_budgets entries must be >= 0")
                tot_b += Fraction(bv)
            if tot_b > Fraction(gc):
                raise ValueError("PARTITION_GROSS_BUDGETS_EXCEED_CAP")


@dataclass(frozen=True)
class ProximalDFLOutput:
    """Structured output of ``SmoothProximalFactorNeutralDFLLayer``."""

    weights: Tensor  # [B, T, N]
    trades: Tensor  # [B, T, N]
    neutralized_scores: Tensor  # [B, T, N]
    net_returns: Tensor  # [B, T]
    net_alpha_returns: Tensor  # [B, T]
    r_alpha: Tensor  # [B, T]
    r_beta: Tensor  # [B, T]
    r_impact: Tensor  # [B, T]
    r_shadow: Tensor  # [B, T]
    ccca_max_residual: Tensor  # 0-D scalar tensor (zero host sync!)
    net_sharpe: Tensor  # [B]
    smooth_cvar: Tensor  # [B]
    stress_cvar: Tensor  # [B, T]
    mean_turnover: Tensor  # [B]
    pfyl_loss: Tensor  # 0-D scalar tensor
    total_loss: Tensor  # 0-D scalar tensor
    max_neutrality_residual: Tensor  # 0-D scalar tensor
    max_box_residual: Tensor  # 0-D scalar tensor
    max_gross_residual: Tensor  # 0-D scalar tensor
    r_alpha_comp: Tensor | None = None  # P2-B5-5: exposed Knuth TwoDiff low part
    ow_lagged_cost: Tensor | None = None  # P2-B5-7: separately observable lagged OW term


class SmoothProximalFactorNeutralDFLLayer(nn.Module):
    """Strictly additive DFL wrapper curing SPO turnover churn, beta leak & shock blindness.

    Wraps an optional ``base_dfl`` (``DifferentiableDFLPortfolioLayer``): when ``enabled=False``,
    delegates bit-identically (``0.000e+00`` diff) to ``base_dfl`` (or exact baseline hold if
    ``base_dfl is None``). When ``enabled=True``, executes:
      1. Rescued overflow-proof FP64 ridge factor neutralization (unpenalized intercept).
      2. C^inf Charbonnier L1 + 3/2 proximal no-trade inertia around ``w_prev``.
      3. C^inf ``S=5`` pre-trade stress screener with Single-Zero ``W_out = 0`` damping.
      4. Exact locked-free joint box + dollar-neutral + gross-L1 KKT projection.
      5. Rescued ``CCCA`` 4-channel attribution + Envelope CVaR + optional deterministic ``PFYL``.
    """

    def __init__(
        self,
        config: ProximalDFLConfig | None = None,
        *,
        base_dfl: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ProximalDFLConfig()
        self.enabled = bool(self.config.enabled)
        self.base_dfl = base_dfl

        self.stress_screener = SmoothPreTradeStressScreener(
            aum_usd=self.config.stress_aum_usd,
            impact_eta=self.config.stress_impact_eta,
            stress_budget=self.config.stress_budget,
            cvar_tau=self.config.stress_cvar_tau,
        )
        self.log_score_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.stress_in_proj = _make_isolated_linear(
            3, int(self.config.stress_hidden_dim), bias=True, dtype=torch.float32
        )
        self.stress_out_proj = _make_isolated_linear(
            int(self.config.stress_hidden_dim), 1, bias=False, dtype=torch.float32
        )
        # Single-Zero W_out = 0 residual gate anchoring enabled step-0 to parent base_dfl (P1-B5-1)
        self.base_blend_in = _make_isolated_linear(
            3, int(self.config.stress_hidden_dim), bias=True, dtype=torch.float32
        )
        self.base_blend_out = _make_isolated_linear(
            int(self.config.stress_hidden_dim), 1, bias=False, dtype=torch.float32
        )
        _init_orthogonal_isolated(self.stress_in_proj.weight, seed=int(self.config.seed))
        _init_orthogonal_isolated(self.base_blend_in.weight, seed=int(self.config.seed) + 17)
        with torch.no_grad():
            self.stress_in_proj.bias.zero_()
            self.stress_out_proj.weight.zero_()
            self.base_blend_in.bias.zero_()
            self.base_blend_out.weight.zero_()

    def _project_trajectory_single_partition(
        self,
        sc64: Tensor,
        *,
        exp64: Tensor | None,
        vol_eff: Tensor,
        adv64: Tensor,
        w_prev_init: Tensor,
        tradable: Tensor,
        active_mask: Tensor,
        partition_gross_cap: float,
        lo_override: Tensor | None = None,
        hi_override: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Execute single-FM-8-partition trajectory projection (strictly isolated!)."""
        device = sc64.device
        b, t_len, _n_assets = sc64.shape
        cfg = self.config
        scale = torch.exp(
            6.0 * torch.tanh(self.log_score_scale.to(device=device, dtype=torch.float64) / 6.0)
        )
        in_w = self.stress_in_proj.weight.to(device=device, dtype=torch.float64)
        in_b = self.stress_in_proj.bias.to(device=device, dtype=torch.float64)
        out_w = self.stress_out_proj.weight.to(device=device, dtype=torch.float64)

        w_prev = w_prev_init
        w_list: list[Tensor] = []
        neut_sc_list: list[Tensor] = []
        stress_cvar_list: list[Tensor] = []
        neut_res = torch.zeros((), device=device, dtype=torch.float64)
        box_res = torch.zeros((), device=device, dtype=torch.float64)
        gross_res = torch.zeros((), device=device, dtype=torch.float64)

        for step in range(t_len):
            a_mask = active_mask[:, step, :]
            t_mask = tradable[:, step, :] & a_mask
            s_t = torch.where(t_mask, sc64[:, step, :], torch.zeros_like(sc64[:, step, :]))
            b_t = exp64[:, step, :, :] if exp64 is not None else None
            if b_t is not None:
                s_neut = differentiable_factor_neutralize_fp64(
                    s_t, b_t, ridge_lambda=cfg.ridge_lambda, mask=t_mask
                )
            else:
                s_neut = s_t
            neut_sc_list.append(s_neut)

            raw_z = s_neut * (scale / (float(cfg.risk_aversion) * vol_eff[:, step, :]))
            # NEW-P0-1: Reject unexplained disappearance of held inventory on an inactive slot!
            if bool(((~a_mask) & (w_prev.abs() > 0.0)).any()):
                raise ValueError(
                    "HELD_INVENTORY_ON_INACTIVE_SLOT: cannot zero carried nonzero holding "
                    "on an inactive asset slot"
                )
            w_prev_eff = torch.where(a_mask, w_prev, torch.zeros_like(w_prev))

            if float(cfg.prox_l1_inertia) > 0.0 or float(cfg.prox_impact32_inertia) > 0.0:
                z_inert = smooth_prox_l1_impact32(
                    raw_z,
                    w_prev_eff,
                    c_l1=float(cfg.prox_l1_inertia),
                    eta_impact32=float(cfg.prox_impact32_inertia),
                    eps_abs=cfg.prox_eps_abs,
                    tau_soft=cfg.prox_tau_soft,
                    eps_root=cfg.prox_eps_root,
                )
            else:
                z_inert = raw_z

            # P1-B5-9: pass active_mask (NOT tradable_mask) so genuine locked holdings stay
            # visible in stress screening while absent padding contributes exact 0.0!
            z_stress_in = torch.where(t_mask, z_inert, w_prev_eff)
            stress_out = self.stress_screener(
                z_stress_in,
                w_prev_eff,
                s_neut,
                vol_eff[:, step, :],
                adv64[:, step, :],
                asset_mask=a_mask.to(dtype=torch.float64),
            )
            stress_cvar_list.append(stress_out.expected_stress_cvar)
            stress_excess = _cinf_softplus_tau(
                stress_out.expected_stress_cvar - float(cfg.stress_budget),
                tau=float(cfg.stress_cvar_tau),
            )

            def _safe_tanh_scaled(x: Tensor, mult: float) -> Tensor:
                sat = x.abs() > 1e6
                x_mid = torch.where(sat, torch.zeros_like(x), x)
                return torch.where(sat, torch.sign(x), torch.tanh(x_mid * mult))

            s_feats = torch.stack(
                (
                    _safe_tanh_scaled(stress_out.expected_stress_cvar, 10.0),
                    _safe_tanh_scaled(stress_out.worst_case_pnl, 10.0),
                    _safe_tanh_scaled(stress_excess, 20.0),
                ),
                dim=-1,
            )  # [B, 3]
            h_s = torch.tanh(F.linear(s_feats, in_w, in_b))
            damp_raw = F.linear(h_s, out_w)  # [B, 1] -> exact 0.0 at step 0!
            damp_scale = torch.exp(
                float(cfg.stress_max_log_damp) * torch.tanh(damp_raw)
            )  # exact 1.0 at step 0!
            z_damped = z_inert * damp_scale

            base_lo = (
                lo_override[:, step, :]
                if lo_override is not None
                else torch.full_like(z_damped, -cfg.max_weight if cfg.market_neutral else 0.0)
            )
            base_hi = (
                hi_override[:, step, :]
                if hi_override is not None
                else torch.full_like(z_damped, cfg.max_weight)
            )
            lo_box = torch.where(t_mask, base_lo, w_prev_eff)
            hi_box = torch.where(t_mask, base_hi, w_prev_eff)
            w_t = project_box_neutral_gross_exact(
                z_damped,
                lo_box,
                hi_box,
                market_neutral=cfg.market_neutral,
                target_sum=0.0,
                gross_cap=partition_gross_cap,
                tradable_mask=t_mask,
                strict_feasibility=True,
            )

            with torch.no_grad():
                if cfg.market_neutral:
                    neut_res = torch.maximum(neut_res, w_t.sum(dim=-1).abs().amax())
                b_viol = torch.clamp(w_t - hi_box, min=0.0) + torch.clamp(lo_box - w_t, min=0.0)
                box_res = torch.maximum(box_res, b_viol.amax())
                g_viol = torch.clamp(w_t.abs().sum(dim=-1) - float(partition_gross_cap), min=0.0)
                gross_res = torch.maximum(gross_res, g_viol.amax())

            w_list.append(w_t)
            w_prev = w_t

        return (
            torch.stack(w_list, dim=1),
            torch.stack(neut_sc_list, dim=1),
            torch.stack(stress_cvar_list, dim=1),
            neut_res,
            box_res,
            gross_res,
        )

    def project_trajectory(
        self,
        scores: Tensor,
        *,
        factor_exposures: Tensor | None = None,
        asset_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        prev_weights: Tensor | None = None,
        tradable_mask: Tensor | None = None,
        active_asset_mask: Tensor | None = None,
        market_id: Any = MarketId.US_EQ,
        instrument_type: Any = InstrumentType.SINGLE_STOCK_US,
        asset_partition_ids: Tensor | Sequence[int] | np.ndarray | None = None,
        asset_markets: Sequence[Any] | None = None,
        asset_instruments: Sequence[Any] | None = None,
        partition_gross_budgets: Mapping[int, float] | None = None,
        asset_lower_bounds: Tensor | None = None,
        asset_upper_bounds: Tensor | None = None,
        w_locked_buy_today: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute exact KKT-feasible multi-step weight trajectory ``[B, T, N]``."""
        _assert_ieee_fp32_or_fp64(scores, "scores")
        if scores.ndim == 2:
            sc_3d = scores.unsqueeze(0)
            squeeze_b = True
        elif scores.ndim == 3:
            sc_3d = scores
            squeeze_b = False
        else:
            raise ValueError(f"scores must be [B, T, N] or [T, N], got {tuple(scores.shape)}")

        # NEW-P0-1: Preserve precision of held prev_weights when scores is narrower (FP32+FP64)!
        out_dtype = (
            torch.promote_types(sc_3d.dtype, prev_weights.dtype)
            if prev_weights is not None
            else sc_3d.dtype
        )
        device = sc_3d.device
        b, t_len, n_assets = sc_3d.shape

        # P1-B5-9: Parse tradable_mask & active_asset_mask BEFORE finiteness validation!
        if tradable_mask is not None:
            tm3 = (
                tradable_mask.unsqueeze(0)
                if (squeeze_b and tradable_mask.ndim == 2)
                else tradable_mask
            )
            if tuple(tm3.shape) != (b, t_len, n_assets):
                raise ValueError(
                    f"tradable_mask shape {tuple(tm3.shape)} != {(b, t_len, n_assets)}"
                )
            tradable = tm3.to(device=device, dtype=torch.bool)
        else:
            tradable = torch.ones((b, t_len, n_assets), device=device, dtype=torch.bool)

        if active_asset_mask is not None:
            am3 = (
                active_asset_mask.unsqueeze(0)
                if (squeeze_b and active_asset_mask.ndim == 2)
                else active_asset_mask
            )
            if tuple(am3.shape) != (b, t_len, n_assets):
                raise ValueError(
                    f"active_asset_mask shape {tuple(am3.shape)} != {(b, t_len, n_assets)}"
                )
            active_mask = am3.to(device=device, dtype=torch.bool)
        else:
            active_mask = torch.ones((b, t_len, n_assets), device=device, dtype=torch.bool)

        eff_tradable = tradable & active_mask
        sc64_raw = sc_3d.to(dtype=torch.float64)
        sc64 = torch.where(eff_tradable, sc64_raw, torch.zeros_like(sc64_raw))
        if not torch.isfinite(sc64).all():
            raise ValueError("scores contains non-finite values on tradable active assets")

        def _prep_3d(x: Tensor | None, nm: str, default_val: float, mask_m: Tensor) -> Tensor:
            if x is None:
                return torch.full(
                    (b, t_len, n_assets), default_val, device=device, dtype=torch.float64
                )
            _assert_ieee_fp32_or_fp64(x, nm)
            x3 = x.unsqueeze(0) if (squeeze_b and x.ndim == 2) else x
            if tuple(x3.shape) != (b, t_len, n_assets):
                raise ValueError(f"{nm} shape {tuple(x3.shape)} != {(b, t_len, n_assets)}")
            x64_raw = x3.to(device=device, dtype=torch.float64)
            x64 = torch.where(mask_m, x64_raw, torch.full_like(x64_raw, default_val))
            if not torch.isfinite(x64).all():
                raise ValueError(f"{nm} contains non-finite values on active assets")
            return x64

        vol64 = _prep_3d(asset_vol, "asset_vol", 1.0, active_mask)
        if (vol64 < 0.0).any():
            raise ValueError("asset_vol must be >= 0")
        vol_eff = torch.hypot(vol64, torch.full_like(vol64, float(self.config.vol_floor)))

        adv64 = _prep_3d(adv_usd, "adv_usd", 1e7, active_mask)
        if (adv64 <= 0.0).any():
            raise ValueError("adv_usd must be > 0")

        if factor_exposures is not None:
            _assert_ieee_fp32_or_fp64(factor_exposures, "factor_exposures")
            fe4 = (
                factor_exposures.unsqueeze(0)
                if (squeeze_b and factor_exposures.ndim == 3)
                else factor_exposures
            )
            if tuple(fe4.shape[:3]) != (b, t_len, n_assets):
                raise ValueError(
                    f"factor_exposures prefix {tuple(fe4.shape[:3])} != {(b, t_len, n_assets)}"
                )
            exp64: Tensor | None = fe4.to(device=device, dtype=torch.float64)
        else:
            exp64 = None

        if prev_weights is not None:
            _assert_ieee_fp32_or_fp64(prev_weights, "prev_weights")
            pw2 = (
                prev_weights.unsqueeze(0)
                if (squeeze_b and prev_weights.ndim == 1)
                else prev_weights
            )
            if tuple(pw2.shape) != (b, n_assets):
                raise ValueError(f"prev_weights shape {tuple(pw2.shape)} != {(b, n_assets)}")
            w_prev_raw = pw2.to(device=device, dtype=torch.float64)
            act0 = active_mask[:, 0, :]
            # P1-B5-9 & NEW-P0-1: Sanitize padded NaN prev_weights on inactive slots, reject
            # non-finite prev_weights on active slots, and reject nonzero held inventory on
            # inactive slots!
            if not torch.isfinite(
                torch.where(act0, w_prev_raw, torch.zeros_like(w_prev_raw))
            ).all():
                raise ValueError("prev_weights contains non-finite values on active assets")
            inact_finite = (~act0) & torch.isfinite(w_prev_raw)
            if bool((inact_finite & (w_prev_raw.abs() > 0.0)).any()):
                raise ValueError(
                    "HELD_INVENTORY_ON_INACTIVE_SLOT: nonzero initial holding on inactive slot"
                )
            w_prev_init = torch.where(act0, w_prev_raw, torch.zeros_like(w_prev_raw))
        else:
            w_prev_init = torch.zeros((b, n_assets), device=device, dtype=torch.float64)

        # P0-B5-5 & NEW-P0-2: Resolve FM-8 partitions & fixed partition gross budgets BEFORE
        # disabled/enabled branching so BOTH paths execute the exact same partition-aware parent!
        explicit_part = (
            (asset_partition_ids is not None)
            or (asset_markets is not None)
            or (asset_instruments is not None)
        )
        eff_budgets_map = (
            partition_gross_budgets
            if partition_gross_budgets is not None
            else self.config.partition_gross_budgets
        )
        part_groups = _resolve_asset_partition_groups(
            n_assets,
            market_id=market_id,
            instrument_type=instrument_type,
            asset_partition_ids=asset_partition_ids,
            asset_markets=asset_markets,
            asset_instruments=asset_instruments,
        )
        part_budgets = _resolve_partition_gross_budgets(
            part_groups,
            self.config.gross_cap,
            eff_budgets_map,
            explicit_partitioning=explicit_part,
        )

        # P3-P1-4: Optional per-asset signed bounds & CN_A T+1 first-step settlement floor!
        default_lo_val = -float(self.config.max_weight) if self.config.market_neutral else 0.0
        default_hi_val = float(self.config.max_weight)
        lo_all_3d: Tensor | None = None
        hi_all_3d: Tensor | None = None
        has_signed_bounds = (
            (asset_lower_bounds is not None)
            or (asset_upper_bounds is not None)
            or (w_locked_buy_today is not None)
        )
        if has_signed_bounds:
            lo_all_3d = torch.full(
                (b, t_len, n_assets), default_lo_val, device=device, dtype=torch.float64
            )
            hi_all_3d = torch.full(
                (b, t_len, n_assets), default_hi_val, device=device, dtype=torch.float64
            )

            def _broadcast_bound_3d(x: Tensor, nm: str) -> Tensor:
                _assert_ieee_fp32_or_fp64(x, nm)
                t64 = x.to(device=device, dtype=torch.float64)
                if t64.ndim == 1 and tuple(t64.shape) == (n_assets,):
                    t64 = t64.view(1, 1, n_assets).expand(b, t_len, n_assets)
                elif t64.ndim == 2 and tuple(t64.shape) == (b, n_assets):
                    t64 = t64.unsqueeze(1).expand(b, t_len, n_assets)
                elif t64.ndim == 2 and squeeze_b and tuple(t64.shape) == (t_len, n_assets):
                    t64 = t64.unsqueeze(0)
                elif t64.ndim == 3 and tuple(t64.shape) == (b, t_len, n_assets):
                    pass
                else:
                    raise ValueError(f"Incompatible {nm} shape {tuple(t64.shape)}")
                if not torch.isfinite(torch.where(active_mask, t64, torch.zeros_like(t64))).all():
                    raise ValueError(f"{nm} contains non-finite values on active assets")
                return t64

            if asset_lower_bounds is not None:
                lo_all_3d = torch.maximum(
                    lo_all_3d, _broadcast_bound_3d(asset_lower_bounds, "asset_lower_bounds")
                )
            if asset_upper_bounds is not None:
                hi_all_3d = torch.minimum(
                    hi_all_3d, _broadcast_bound_3d(asset_upper_bounds, "asset_upper_bounds")
                )
            if w_locked_buy_today is not None:
                _assert_ieee_fp32_or_fp64(w_locked_buy_today, "w_locked_buy_today")
                lbt_d = w_locked_buy_today.to(device=device, dtype=torch.float64)
                if lbt_d.ndim == 1:
                    lbt_d = lbt_d.unsqueeze(0).expand(b, n_assets)
                if (
                    tuple(lbt_d.shape) != (b, n_assets)
                    or not torch.isfinite(lbt_d).all()
                    or (lbt_d < 0.0).any()
                ):
                    raise ValueError(
                        "w_locked_buy_today must be finite >= 0 with shape [B, N] or [N]"
                    )
                # Enforce T+1 lock strictly on CN_A assets (never restricting US/Crypto peers!)
                cn_cols = [
                    orig_j
                    for _pc, m_i, _inst_i, idxs in part_groups
                    if m_i == MarketId.CN_A
                    for orig_j in idxs
                ]
                if cn_cols:
                    cn_idx = torch.tensor(cn_cols, device=device, dtype=torch.long)
                    sellable_cn = torch.clamp(
                        w_prev_init.index_select(1, cn_idx) - lbt_d.index_select(1, cn_idx), min=0.0
                    )
                    cn_floor_0 = w_prev_init.index_select(1, cn_idx) - sellable_cn
                    lo_all_3d[:, 0, cn_idx] = torch.maximum(lo_all_3d[:, 0, cn_idx], cn_floor_0)
            if bool((eff_tradable & (lo_all_3d > hi_all_3d)).any()):
                raise ValueError(
                    "HARD_EXECUTION_CONFLICT: asset_lower_bounds / CN T+1 lock "
                    "exceeds asset_upper_bounds"
                )

        # P1-B5-9 & NEW-P0-1: Sanitize absent/inactive slots AND promote to out_dtype BEFORE parent!
        sc_parent_3d = torch.where(
            eff_tradable,
            sc_3d.to(device=device, dtype=out_dtype),
            torch.zeros((b, t_len, n_assets), device=device, dtype=out_dtype),
        )
        av_in = (
            asset_vol.unsqueeze(0)
            if (squeeze_b and asset_vol is not None and asset_vol.ndim == 2)
            else asset_vol
        )
        av_parent_3d = (
            torch.where(
                active_mask,
                av_in.to(device=device, dtype=out_dtype),
                torch.ones((b, t_len, n_assets), device=device, dtype=out_dtype),
            )
            if av_in is not None
            else None
        )
        pw_in = (
            prev_weights.unsqueeze(0)
            if (squeeze_b and prev_weights is not None and prev_weights.ndim == 1)
            else prev_weights
        )
        pw_parent_2d = (
            torch.where(
                active_mask[:, 0, :],
                pw_in.to(device=device, dtype=out_dtype),
                torch.zeros((b, n_assets), device=device, dtype=out_dtype),
            )
            if pw_in is not None
            else None
        )
        tm_parent_3d = eff_tradable
        use_budgeted_parent_proj = (
            explicit_part or (eff_budgets_map is not None) or has_signed_bounds
        )

        def _call_base_dfl_partition(idxs: list[int], budget_p: float) -> Tensor:
            if self.base_dfl is None:
                raise RuntimeError("base_dfl unexpectedly None")
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            bw_p, _b_nr, _b_br, _b_gr = self.base_dfl.project_weights(
                sc_parent_3d.index_select(2, idx_t),
                asset_vol=av_parent_3d.index_select(2, idx_t) if av_parent_3d is not None else None,
                prev_weights=(
                    pw_parent_2d.index_select(1, idx_t) if pw_parent_2d is not None else None
                ),
                tradable_mask=tm_parent_3d.index_select(2, idx_t),
            )
            bw64_p = bw_p.to(device=device, dtype=torch.float64)
            # NEW-P0-1: Always check held inventory on inactive slots across ALL t=0..T-1!
            wp_chk = w_prev_init.index_select(1, idx_t)
            a_p_chk = active_mask.index_select(2, idx_t)
            for step_chk in range(t_len):
                if bool(((~a_p_chk[:, step_chk, :]) & (wp_chk.abs() > 0.0)).any()):
                    raise ValueError(
                        "HELD_INVENTORY_ON_INACTIVE_SLOT: cannot zero carried nonzero holding "
                        "on an inactive asset slot"
                    )
                wp_chk = bw64_p[:, step_chk, :]
            # P0-B5-5 & P1-B5-1: Apply identical local parent budget/box/lock normalization for
            # EVERY partition count (1 OR K>1) whenever explicit budgets or partitioning apply!
            if use_budgeted_parent_proj:
                wp_base_prev = w_prev_init.index_select(1, idx_t)
                a_p = active_mask.index_select(2, idx_t)
                t_p = eff_tradable.index_select(2, idx_t)
                reproj_steps: list[Tensor] = []
                for step_i in range(t_len):
                    a_si = a_p[:, step_i, :]
                    if bool(((~a_si) & (wp_base_prev.abs() > 0.0)).any()):
                        raise ValueError(
                            "HELD_INVENTORY_ON_INACTIVE_SLOT: cannot zero carried nonzero holding "
                            "on an inactive asset slot"
                        )
                    w_cand_b = bw64_p[:, step_i, :]
                    w_prev_b = torch.where(a_si, wp_base_prev, torch.zeros_like(wp_base_prev))
                    tm_s = t_p[:, step_i, :]
                    lo_base_s = (
                        lo_all_3d.index_select(2, idx_t)[:, step_i, :]
                        if lo_all_3d is not None
                        else torch.full_like(
                            w_cand_b,
                            -self.config.max_weight if self.config.market_neutral else 0.0,
                        )
                    )
                    hi_base_s = (
                        hi_all_3d.index_select(2, idx_t)[:, step_i, :]
                        if hi_all_3d is not None
                        else torch.full_like(w_cand_b, self.config.max_weight)
                    )
                    lo_s = torch.where(tm_s, lo_base_s, w_prev_b)
                    hi_s = torch.where(tm_s, hi_base_s, w_prev_b)
                    over_bud = (
                        (w_cand_b.abs().sum(dim=-1, keepdim=True) > (budget_p + 1e-14))
                        | ((w_cand_b > hi_s + 1e-14).any(dim=-1, keepdim=True))
                        | ((w_cand_b < lo_s - 1e-14).any(dim=-1, keepdim=True))
                        | (
                            (w_cand_b.sum(dim=-1, keepdim=True).abs() > 1e-14)
                            if self.config.market_neutral
                            else torch.zeros((b, 1), device=device, dtype=torch.bool)
                        )
                    )
                    w_rp = project_box_neutral_gross_exact(
                        w_cand_b,
                        lo_s,
                        hi_s,
                        market_neutral=self.config.market_neutral,
                        target_sum=0.0,
                        gross_cap=budget_p,
                        tradable_mask=tm_s,
                        strict_feasibility=True,
                    )
                    w_step_b = torch.where(over_bud, w_rp, w_cand_b)
                    reproj_steps.append(w_step_b)
                    wp_base_prev = w_step_b
                bw64_p = torch.stack(reproj_steps, dim=1)
            return bw64_p

        def _compute_assembled_residuals(w_full_pub: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            """Certify exact residuals on the ACTUAL PUBLISHED dtype trajectory & full row!"""
            with torch.no_grad():
                w_eval = w_full_pub.to(dtype=torch.float64)
                n_r = torch.zeros((), device=device, dtype=torch.float64)
                b_r = torch.zeros((), device=device, dtype=torch.float64)
                if self.config.market_neutral:
                    for _pc, _m, _inst, idxs in part_groups:
                        idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                        n_r = torch.maximum(
                            n_r, w_eval.index_select(2, idx_t).sum(dim=-1).abs().amax()
                        )
                w_prev_em = w_prev_init.to(dtype=out_dtype).to(dtype=torch.float64)
                for step_i in range(t_len):
                    a_s = active_mask[:, step_i, :]
                    t_s = eff_tradable[:, step_i, :]
                    w_pe = torch.where(a_s, w_prev_em, torch.zeros_like(w_prev_em))
                    lo_base_r = (
                        lo_all_3d[:, step_i, :]
                        if lo_all_3d is not None
                        else torch.full_like(
                            w_pe,
                            -self.config.max_weight if self.config.market_neutral else 0.0,
                        )
                    )
                    hi_base_r = (
                        hi_all_3d[:, step_i, :]
                        if hi_all_3d is not None
                        else torch.full_like(w_pe, self.config.max_weight)
                    )
                    lo_s = torch.where(t_s, lo_base_r, w_pe)
                    hi_s = torch.where(t_s, hi_base_r, w_pe)
                    w_cur = w_eval[:, step_i, :]
                    bv = torch.clamp(w_cur - hi_s, min=0.0) + torch.clamp(lo_s - w_cur, min=0.0)
                    b_r = torch.maximum(b_r, bv.amax())
                    w_prev_em = w_cur
                g_r = torch.clamp(
                    w_eval.abs().sum(dim=-1) - float(self.config.gross_cap), min=0.0
                ).amax()
            return n_r, b_r, g_r

        # P1-B5-1 & P1-B5-2: Full off-switch using identical partition-aware parent path!
        if not self.enabled:
            z_bt = torch.zeros((b, t_len), device=device, dtype=out_dtype)
            if self.base_dfl is not None and hasattr(self.base_dfl, "project_weights"):
                base_slots: list[Tensor | None] = [None] * n_assets
                for (_pc, _m, _inst, idxs), bud_p in zip(part_groups, part_budgets, strict=True):
                    bw64_p = _call_base_dfl_partition(idxs, bud_p)
                    for loc_j, orig_j in enumerate(idxs):
                        base_slots[orig_j] = bw64_p[:, :, loc_j]
                bw_full_pub = torch.stack([t for t in base_slots if t is not None], dim=-1).to(
                    dtype=out_dtype
                )
                nr_f, br_f, gr_f = _compute_assembled_residuals(bw_full_pub)
                sc_ret = sc_parent_3d.squeeze(0) if squeeze_b else sc_parent_3d
                bw_out = bw_full_pub.squeeze(0) if squeeze_b else bw_full_pub
                if squeeze_b:
                    z_bt = z_bt.squeeze(0)
                return (
                    bw_out,
                    sc_ret.to(dtype=out_dtype),
                    z_bt,
                    nr_f,
                    br_f,
                    gr_f,
                )
            # NEW-P0-1: Standalone disabled holds w_prev_init across ALL t=0..T-1; reject any
            # inactive slot carrying nonzero held inventory at ANY step t >= 0!
            if bool(((~active_mask) & (w_prev_init.unsqueeze(1).abs() > 0.0)).any()):
                raise ValueError(
                    "HELD_INVENTORY_ON_INACTIVE_SLOT: nonzero held inventory on inactive asset slot"
                )
            w_hold = w_prev_init.unsqueeze(1).expand(b, t_len, n_assets).clone().to(dtype=out_dtype)
            nr_h, br_h, gr_h = _compute_assembled_residuals(w_hold)
            sc_ret = sc_parent_3d.squeeze(0) if squeeze_b else sc_parent_3d
            if squeeze_b:
                w_hold = w_hold.squeeze(0)
                z_bt = z_bt.squeeze(0)
            return w_hold, sc_ret.to(dtype=out_dtype), z_bt, nr_h, br_h, gr_h

        # Execute each FM-8 partition independently with its fixed gross budget (P0-B5-5 & NEW-P0-2)
        w_parts: list[tuple[list[int], Tensor]] = []
        ns_parts: list[tuple[list[int], Tensor]] = []
        scv_parts: list[Tensor] = []
        s_cvar_acc = torch.zeros((b, t_len), device=device, dtype=torch.float64)
        for (_pcode, _m_i, _inst_i, idxs), bud_p in zip(part_groups, part_budgets, strict=True):
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            w_p, ns_p, scv_p, _nr_p, _br_p, _gr_p = self._project_trajectory_single_partition(
                sc64.index_select(2, idx_t),
                exp64=exp64.index_select(2, idx_t) if exp64 is not None else None,
                vol_eff=vol_eff.index_select(2, idx_t),
                adv64=adv64.index_select(2, idx_t),
                w_prev_init=w_prev_init.index_select(1, idx_t),
                tradable=tradable.index_select(2, idx_t),
                active_mask=active_mask.index_select(2, idx_t),
                partition_gross_cap=bud_p,
                lo_override=(lo_all_3d.index_select(2, idx_t) if lo_all_3d is not None else None),
                hi_override=(hi_all_3d.index_select(2, idx_t) if hi_all_3d is not None else None),
            )
            w_parts.append((idxs, w_p))
            ns_parts.append((idxs, ns_p))
            scv_parts.append(scv_p)
            s_cvar_acc = torch.maximum(s_cvar_acc, scv_p)

        slot_w: list[Tensor | None] = [None] * n_assets
        slot_ns: list[Tensor | None] = [None] * n_assets
        for (idxs, w_p), (_, ns_p) in zip(w_parts, ns_parts, strict=True):
            for loc_j, orig_j in enumerate(idxs):
                slot_w[orig_j] = w_p[:, :, loc_j]
                slot_ns[orig_j] = ns_p[:, :, loc_j]
        w_traj = torch.stack([t for t in slot_w if t is not None], dim=-1)
        neut_sc = torch.stack([t for t in slot_ns if t is not None], dim=-1)
        s_cvar = scv_parts[0] if len(scv_parts) == 1 else s_cvar_acc

        # P1-B5-1, P0-B5-5 & NEW-P0-1: Per-partition Single-Zero parent blend using ONLY each
        # partition's own stress CVaR + step-by-step post-blend feasibility certification!
        if self.base_dfl is not None and hasattr(self.base_dfl, "project_weights"):
            blended_slots: list[Tensor | None] = [None] * n_assets
            cfg = self.config
            for (_pcode, _m_i, _inst_i, idxs), bud_p, scv_own in zip(
                part_groups, part_budgets, scv_parts, strict=True
            ):
                idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                bw64_p = _call_base_dfl_partition(idxs, bud_p)
                wp_cur = w_traj.index_select(2, idx_t)
                a_p = active_mask.index_select(2, idx_t)
                t_p = eff_tradable.index_select(2, idx_t)
                diff_p = wp_cur - bw64_p
                smooth_diff = torch.hypot(diff_p, torch.full_like(diff_p, 1e-6)) - 1e-6
                # P1-B5-9: Normalize smooth_diff strictly by active count (zero padding bleed!)
                smooth_diff_active = torch.where(a_p, smooth_diff, torch.zeros_like(smooth_diff))
                active_cnt_p = a_p.to(dtype=torch.float64).sum(dim=-1).clamp(min=1.0)
                smooth_diff_mean = smooth_diff_active.sum(dim=-1) / active_cnt_p
                # P0-B5-5: Feed ONLY scv_own (never cross-partition max stress)!
                b_feats = torch.stack(
                    (
                        torch.tanh(smooth_diff_mean),
                        torch.tanh(scv_own * 10.0),
                        torch.ones((b, t_len), device=device, dtype=torch.float64),
                    ),
                    dim=-1,
                )
                h_b = torch.tanh(
                    F.linear(
                        b_feats,
                        self.base_blend_in.weight.to(device=device, dtype=torch.float64),
                        self.base_blend_in.bias.to(device=device, dtype=torch.float64),
                    )
                )
                g_blend = torch.tanh(
                    F.linear(h_b, self.base_blend_out.weight.to(device=device, dtype=torch.float64))
                )  # [B, T, 1] -> exact 0.0 at step 0!

                # NEW-P0-1: Enforce hard box/locked/neutral/gross feasibility AFTER blending
                # step-by-step against the ACTUAL preceding emitted holdings w_emit_prev!
                w_emit_prev = w_prev_init.index_select(1, idx_t)
                emitted_steps: list[Tensor] = []
                for step_i in range(t_len):
                    w_cand_s = bw64_p[:, step_i, :] + g_blend[:, step_i, :] * diff_p[:, step_i, :]
                    a_s = a_p[:, step_i, :]
                    t_s = t_p[:, step_i, :]
                    if bool(((~a_s) & (w_emit_prev.abs() > 0.0)).any()):
                        raise ValueError(
                            "HELD_INVENTORY_ON_INACTIVE_SLOT: cannot zero carried nonzero holding "
                            "on an inactive asset slot"
                        )
                    w_pe = torch.where(a_s, w_emit_prev, torch.zeros_like(w_emit_prev))
                    lo_base_b = (
                        lo_all_3d.index_select(2, idx_t)[:, step_i, :]
                        if lo_all_3d is not None
                        else torch.full_like(
                            w_cand_s, -cfg.max_weight if cfg.market_neutral else 0.0
                        )
                    )
                    hi_base_b = (
                        hi_all_3d.index_select(2, idx_t)[:, step_i, :]
                        if hi_all_3d is not None
                        else torch.full_like(w_cand_s, cfg.max_weight)
                    )
                    lo_s = torch.where(t_s, lo_base_b, w_pe)
                    hi_s = torch.where(t_s, hi_base_b, w_pe)
                    with torch.no_grad():
                        g_val_s = g_blend[:, step_i, :]
                        bv_s = (
                            torch.clamp(w_cand_s - hi_s, min=0.0)
                            + torch.clamp(lo_s - w_cand_s, min=0.0)
                        ).amax(dim=-1, keepdim=True)
                        gv_s = torch.clamp(
                            w_cand_s.abs().sum(dim=-1, keepdim=True) - float(bud_p), min=0.0
                        )
                        nv_s = (
                            w_cand_s.sum(dim=-1, keepdim=True).abs()
                            if cfg.market_neutral
                            else torch.zeros_like(gv_s)
                        )
                        need_rp = (
                            (g_val_s < 0.0)
                            | (g_val_s > 1.0)
                            | (bv_s > 1e-12)
                            | (gv_s > 1e-12)
                            | (nv_s > 1e-12)
                        )
                    w_rp = project_box_neutral_gross_exact(
                        w_cand_s,
                        lo_s,
                        hi_s,
                        market_neutral=cfg.market_neutral,
                        target_sum=0.0,
                        gross_cap=bud_p,
                        tradable_mask=t_s,
                        strict_feasibility=True,
                    )
                    w_step_emit = torch.where(need_rp, w_rp, w_cand_s)
                    emitted_steps.append(w_step_emit)
                    w_emit_prev = w_step_emit
                w_blended_p = torch.stack(emitted_steps, dim=1)
                for loc_j, orig_j in enumerate(idxs):
                    blended_slots[orig_j] = w_blended_p[:, :, loc_j]
            w_traj = torch.stack([t for t in blended_slots if t is not None], dim=-1)

        # NEW-P0-1: Cast to published out_dtype FIRST and certify residuals on the published tensor!
        w_traj_pub = w_traj.to(dtype=out_dtype)
        neut_res, box_res, gross_res = _compute_assembled_residuals(w_traj_pub)

        if squeeze_b:
            w_traj_pub = w_traj_pub.squeeze(0)
            neut_sc = neut_sc.squeeze(0)
            s_cvar = s_cvar.squeeze(0)
        return (
            w_traj_pub,
            neut_sc.to(dtype=out_dtype),
            s_cvar.to(dtype=out_dtype),
            neut_res,
            box_res,
            gross_res,
        )

    def _compute_pfyl_loss(
        self,
        scores_3d: Tensor,
        realized_3d: Tensor,
        tradable_3d: Tensor,
        w_shifted_3d: Tensor,
        *,
        active_3d: Tensor | None = None,
        market_id: MarketId = MarketId.US_EQ,
        instrument_type: InstrumentType = InstrumentType.SINGLE_STOCK_US,
        asset_partition_ids: Tensor | Sequence[int] | np.ndarray | None = None,
        asset_markets: Sequence[Any] | None = None,
        asset_instruments: Sequence[Any] | None = None,
        partition_gross_budgets: Mapping[int, float] | None = None,
    ) -> Tensor:
        """Exact deterministic Perturbed Fenchel-Young Loss (Berthet et al. NeurIPS 2020).

        Pre-hardened against:
        - ``P1-B5-3``: explicit ``device="cpu"`` CPU generator inside ``fork_rng`` (0 CUDA drift).
        - ``P1-B5-9``: combines ``tradable_3d & active_3d`` & zeroes padding before BOTH solves!
        - ``P1-B5-12``: uses per-step pre-trade holdings ``w_shifted_3d`` (not initial ``prev_w``!).
        - ``P0-B5-5`` & ``NEW-P0-2``: fixed unit partition weights (never divided by dynamic peer
          group count!) and fixed per-partition gross budgets!
        """
        cfg = self.config
        b, t_len, n_assets = scores_3d.shape
        device = scores_3d.device
        rho = float(cfg.pfyl_rho)
        sigma = float(cfg.pfyl_sigma)
        m_samples = int(cfg.pfyl_num_samples)

        explicit_part_pfyl = (
            (asset_partition_ids is not None)
            or (asset_markets is not None)
            or (asset_instruments is not None)
        )
        eff_budgets_pfyl = (
            partition_gross_budgets
            if partition_gross_budgets is not None
            else cfg.partition_gross_budgets
        )
        part_groups = _resolve_asset_partition_groups(
            n_assets,
            market_id=market_id,
            instrument_type=instrument_type,
            asset_partition_ids=asset_partition_ids,
            asset_markets=asset_markets,
            asset_instruments=asset_instruments,
        )
        part_budgets = _resolve_partition_gross_budgets(
            part_groups,
            cfg.gross_cap,
            eff_budgets_pfyl,
            explicit_partitioning=explicit_part_pfyl,
        )

        # Support both 3D per-step w_shifted_3d [B, T, N] and legacy 2D [B, N]
        if w_shifted_3d.ndim == 2:
            wp_3d = w_shifted_3d.detach().unsqueeze(1).expand(b, t_len, n_assets)
        else:
            wp_3d = w_shifted_3d.detach()

        act_3d = (
            torch.ones((b, t_len, n_assets), device=device, dtype=torch.bool)
            if active_3d is None
            else active_3d.to(device=device, dtype=torch.bool)
        )
        eff_tm_3d = tradable_3d.to(device=device, dtype=torch.bool) & act_3d

        fy_total = torch.zeros((b * t_len,), device=device, dtype=torch.float64)
        for (_pcode, m_i, inst_i, idxs), bud_p in zip(part_groups, part_budgets, strict=True):
            n_p = len(idxs)
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            seed = stable_partition_seed(cfg.seed, m_i, inst_i, salt="PFYL_PERTURBATIONS")
            with torch.random.fork_rng(devices=[]):
                gen = torch.Generator(device="cpu").manual_seed(seed)
                eps_cpu = torch.randn(
                    (m_samples, b, t_len, n_p),
                    generator=gen,
                    dtype=torch.float64,
                    device="cpu",
                )
            eps = eps_cpu.to(device=device, dtype=torch.float64)

            act_flat = act_3d.index_select(2, idx_t).reshape(b * t_len, n_p)
            tm_flat = eff_tm_3d.index_select(2, idx_t).reshape(b * t_len, n_p)
            zeros_f = torch.zeros((b * t_len, n_p), device=device, dtype=torch.float64)
            s_flat = torch.where(
                tm_flat, scores_3d.index_select(2, idx_t).reshape(b * t_len, n_p), zeros_f
            )
            r_flat = torch.where(
                act_flat,
                realized_3d.detach().index_select(2, idx_t).reshape(b * t_len, n_p),
                zeros_f,
            )
            wp_flat = torch.where(
                act_flat, wp_3d.index_select(2, idx_t).reshape(b * t_len, n_p), zeros_f
            )

            lo_box = torch.where(
                tm_flat,
                torch.full_like(s_flat, -cfg.max_weight if cfg.market_neutral else 0.0),
                wp_flat,
            )
            hi_box = torch.where(
                tm_flat,
                torch.full_like(s_flat, cfg.max_weight),
                wp_flat,
            )

            with torch.no_grad():
                w_star = project_box_neutral_gross_exact(
                    r_flat / rho,
                    lo_box,
                    hi_box,
                    market_neutral=cfg.market_neutral,
                    target_sum=0.0,
                    gross_cap=bud_p,
                    tradable_mask=tm_flat,
                    strict_feasibility=False,
                )

            f_sigma_acc = torch.zeros((b * t_len,), device=device, dtype=torch.float64)
            for m_idx in range(m_samples):
                eps_m = torch.where(tm_flat, eps[m_idx].reshape(b * t_len, n_p), zeros_f)
                s_pert = s_flat + sigma * eps_m
                w_m = project_box_neutral_gross_exact(
                    s_pert / rho,
                    lo_box,
                    hi_box,
                    market_neutral=cfg.market_neutral,
                    target_sum=0.0,
                    gross_cap=bud_p,
                    tradable_mask=tm_flat,
                    strict_feasibility=False,
                )
                f_sigma_acc = (
                    f_sigma_acc + (s_pert * w_m).sum(dim=-1) - 0.5 * rho * (w_m * w_m).sum(dim=-1)
                )

            f_sigma = f_sigma_acc / float(m_samples)
            fy_p = (
                f_sigma - (s_flat * w_star).sum(dim=-1) + 0.5 * rho * (w_star * w_star).sum(dim=-1)
            )
            fy_total = fy_total + fy_p
        # P0-B5-5: Fixed unit partition weight (NEVER divide by dynamic len(part_groups)!)
        return fy_total.mean()

    def forward(
        self,
        scores: Tensor,
        realized_returns: Tensor,
        *,
        factor_exposures: Tensor | None = None,
        baseline_weights: Tensor | None = None,
        linear_cost_rate: Tensor | float = 5e-4,
        impact_kappa: Tensor | float = 5e-3,
        shadow_cash_cost: Tensor | None = None,
        asset_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        prev_weights: Tensor | None = None,
        tradable_mask: Tensor | None = None,
        active_asset_mask: Tensor | None = None,
        market_id: Any = MarketId.US_EQ,
        instrument_type: Any = InstrumentType.SINGLE_STOCK_US,
        asset_partition_ids: Tensor | Sequence[int] | np.ndarray | None = None,
        asset_markets: Sequence[Any] | None = None,
        asset_instruments: Sequence[Any] | None = None,
        partition_gross_budgets: Mapping[int, float] | None = None,
        asset_lower_bounds: Tensor | None = None,
        asset_upper_bounds: Tensor | None = None,
        w_locked_buy_today: Tensor | None = None,
    ) -> ProximalDFLOutput:
        """Execute additive factor-neutral proximal DFL forward + loss."""
        m_id = coerce_market_id(market_id)
        inst_id = coerce_instrument_type(instrument_type)
        assert_strict_ieee_fp32_runtime_policy(device=scores.device)
        _assert_ieee_fp32_or_fp64(scores, "scores")
        _assert_ieee_fp32_or_fp64(realized_returns, "realized_returns")

        if scores.ndim == 2:
            sc_3d = scores.unsqueeze(0)
            ret_3d = (
                realized_returns.unsqueeze(0) if realized_returns.ndim == 2 else realized_returns
            )
            fe_4d = (
                factor_exposures.unsqueeze(0)
                if (factor_exposures is not None and factor_exposures.ndim == 3)
                else factor_exposures
            )
            bw_3d = (
                baseline_weights.unsqueeze(0)
                if (baseline_weights is not None and baseline_weights.ndim == 2)
                else baseline_weights
            )
            av_3d = (
                asset_vol.unsqueeze(0)
                if (asset_vol is not None and asset_vol.ndim == 2)
                else asset_vol
            )
            adv_3d = (
                adv_usd.unsqueeze(0) if (adv_usd is not None and adv_usd.ndim == 2) else adv_usd
            )
            tm_3d = (
                tradable_mask.unsqueeze(0)
                if (tradable_mask is not None and tradable_mask.ndim == 2)
                else tradable_mask
            )
            am_3d = (
                active_asset_mask.unsqueeze(0)
                if (active_asset_mask is not None and active_asset_mask.ndim == 2)
                else active_asset_mask
            )
            pw_2d = (
                prev_weights.unsqueeze(0)
                if (prev_weights is not None and prev_weights.ndim == 1)
                else prev_weights
            )
        elif scores.ndim == 3:
            sc_3d = scores
            ret_3d = realized_returns
            fe_4d = factor_exposures
            bw_3d = baseline_weights
            av_3d = asset_vol
            adv_3d = adv_usd
            tm_3d = tradable_mask
            am_3d = active_asset_mask
            pw_2d = prev_weights
        else:
            raise ValueError(f"scores must be 2D or 3D, got {tuple(scores.shape)}")

        if ret_3d.shape != sc_3d.shape:
            raise ValueError(
                f"realized_returns shape {tuple(ret_3d.shape)} != {tuple(sc_3d.shape)}"
            )

        b, t_len, n_assets = sc_3d.shape
        device = sc_3d.device
        out_dtype = (
            torch.promote_types(sc_3d.dtype, pw_2d.dtype) if pw_2d is not None else sc_3d.dtype
        )

        # P1-B5-9: Parse active_asset_mask & tradable_mask BEFORE return/score/baseline validation!
        if am_3d is not None:
            if tuple(am_3d.shape) != (b, t_len, n_assets):
                raise ValueError(
                    f"active_asset_mask shape {tuple(am_3d.shape)} != {(b, t_len, n_assets)}"
                )
            act_bool = am_3d.to(device=device, dtype=torch.bool)
        else:
            act_bool = torch.ones((b, t_len, n_assets), device=device, dtype=torch.bool)
        if tm_3d is not None:
            if tuple(tm_3d.shape) != (b, t_len, n_assets):
                raise ValueError(
                    f"tradable_mask shape {tuple(tm_3d.shape)} != {(b, t_len, n_assets)}"
                )
            tm_bool = tm_3d.to(device=device, dtype=torch.bool)
        else:
            tm_bool = torch.ones((b, t_len, n_assets), device=device, dtype=torch.bool)
        eff_tm_bool = tm_bool & act_bool

        ret_clean_3d = torch.where(
            act_bool, ret_3d.to(device=device), torch.zeros_like(ret_3d, device=device)
        )
        if not torch.isfinite(ret_clean_3d).all():
            raise ValueError("realized_returns contains non-finite values on active assets")

        # P1-B5-9: Sanitize padded inactive baseline_weights BEFORE attribution validation!
        bw_clean_3d: Tensor | None = None
        if bw_3d is not None:
            _assert_ieee_fp32_or_fp64(bw_3d, "baseline_weights")
            if bw_3d.shape != sc_3d.shape:
                raise ValueError(
                    f"baseline_weights shape {tuple(bw_3d.shape)} != {tuple(sc_3d.shape)}"
                )
            bw_clean_3d = torch.where(
                act_bool, bw_3d.to(device=device), torch.zeros_like(bw_3d, device=device)
            )
            if not torch.isfinite(bw_clean_3d).all():
                raise ValueError("baseline_weights contains non-finite values on active assets")

        # P3-P1-9 & P4-P2-1: Strictly validate IEEE FP32/FP64 dtype, finite, nonnegative cost rates!
        if isinstance(linear_cost_rate, Tensor):
            _assert_ieee_fp32_or_fp64(linear_cost_rate, "linear_cost_rate")
        if isinstance(impact_kappa, Tensor):
            _assert_ieee_fp32_or_fp64(impact_kappa, "impact_kappa")
        c_lin = (
            linear_cost_rate.to(device=device, dtype=torch.float64)
            if isinstance(linear_cost_rate, Tensor)
            else torch.as_tensor(float(linear_cost_rate), device=device, dtype=torch.float64)
        )
        kap = (
            impact_kappa.to(device=device, dtype=torch.float64)
            if isinstance(impact_kappa, Tensor)
            else torch.as_tensor(float(impact_kappa), device=device, dtype=torch.float64)
        )
        if not (torch.isfinite(c_lin).all() and torch.isfinite(kap).all()):
            raise ValueError("NONNEGATIVE_TRADING_COST_REQUIRED: cost rates must be finite")
        if bool((c_lin < 0.0).any()) or bool((kap < 0.0).any()):
            raise ValueError(
                "NONNEGATIVE_TRADING_COST_REQUIRED: linear_cost_rate and impact_kappa must be >= 0"
            )

        explicit_part_fwd = (
            (asset_partition_ids is not None)
            or (asset_markets is not None)
            or (asset_instruments is not None)
        )
        eff_budgets_fwd = (
            partition_gross_budgets
            if partition_gross_budgets is not None
            else self.config.partition_gross_budgets
        )

        # NEW-P0-1: Validate held inventory on inactive slots BEFORE ANY enabled=False fast path!
        if pw_2d is not None:
            pw_chk64 = pw_2d.to(device=device, dtype=torch.float64)
            act0_f = act_bool[:, 0, :]
            if not torch.isfinite(torch.where(act0_f, pw_chk64, torch.zeros_like(pw_chk64))).all():
                raise ValueError("prev_weights contains non-finite values on active assets")
            inact_fin_f = (~act0_f) & torch.isfinite(pw_chk64)
            if bool((inact_fin_f & (pw_chk64.abs() > 0.0)).any()):
                raise ValueError(
                    "HELD_INVENTORY_ON_INACTIVE_SLOT: nonzero initial holding on inactive slot"
                )

        # P1-B5-1: Standalone disabled pass-through (base_dfl is None) holds prev_weights with
        # literal 0.0 trades & 0.0 loss (preserving exact pass-through zero-drift contract);
        # direct single-partition unbudgeted base_dfl delegates verbatim (0.000e+00); multi-
        # partition / explicit-budget wrapped base_dfl falls through to unified real economics!
        if (not self.enabled) and (self.base_dfl is None):
            w_hold, neut_sc_h, stress_h, nr_h, br_h, gr_h = self.project_trajectory(
                sc_3d,
                factor_exposures=fe_4d,
                asset_vol=av_3d,
                adv_usd=adv_3d,
                prev_weights=pw_2d,
                tradable_mask=tm_3d,
                active_asset_mask=am_3d,
                market_id=m_id,
                instrument_type=inst_id,
                asset_partition_ids=asset_partition_ids,
                asset_markets=asset_markets,
                asset_instruments=asset_instruments,
                partition_gross_budgets=partition_gross_budgets,
                asset_lower_bounds=asset_lower_bounds,
                asset_upper_bounds=asset_upper_bounds,
                w_locked_buy_today=w_locked_buy_today,
            )
            w_h_pub = w_hold.to(dtype=out_dtype)
            z_bt = torch.zeros((b, t_len), device=device, dtype=out_dtype)
            z_s = torch.zeros((), device=device, dtype=out_dtype)
            z_0 = torch.zeros((), device=device, dtype=torch.float64)
            r_g = (
                (w_h_pub.to(dtype=torch.float64) * ret_clean_3d.to(dtype=torch.float64))
                .sum(dim=-1)
                .to(dtype=out_dtype)
            )
            return ProximalDFLOutput(
                weights=w_h_pub,
                trades=torch.zeros_like(w_h_pub),
                neutralized_scores=neut_sc_h.to(dtype=out_dtype),
                net_returns=r_g,
                net_alpha_returns=r_g,
                r_alpha=r_g,
                r_beta=z_bt,
                r_impact=z_bt,
                r_shadow=z_bt,
                ccca_max_residual=z_0,
                net_sharpe=z_s,
                smooth_cvar=z_s,
                stress_cvar=stress_h.to(dtype=out_dtype),
                mean_turnover=z_s,
                pfyl_loss=z_s,
                total_loss=z_s,
                max_neutrality_residual=nr_h,
                max_box_residual=br_h,
                max_gross_residual=gr_h,
                r_alpha_comp=z_bt,
                ow_lagged_cost=z_bt,
            )

        if (
            (not self.enabled)
            and (self.base_dfl is not None)
            and (not explicit_part_fwd)
            and (eff_budgets_fwd is None)
            and (asset_lower_bounds is None)
            and (asset_upper_bounds is None)
            and (w_locked_buy_today is None)
        ):
            # NEW-P0-1: Promote ALL tensors passed into base_dfl to out_dtype (never truncate
            # FP64 prev_weights through FP32 scores!) and verify t>=1 inactive held slots!
            sc_clean_3d = torch.where(
                eff_tm_bool,
                sc_3d.to(device=device, dtype=out_dtype),
                torch.zeros((b, t_len, n_assets), device=device, dtype=out_dtype),
            )
            ret_base_3d = ret_clean_3d.to(device=device, dtype=out_dtype)
            av_clean_3d = (
                torch.where(
                    act_bool,
                    av_3d.to(device=device, dtype=out_dtype),
                    torch.ones((b, t_len, n_assets), device=device, dtype=out_dtype),
                )
                if av_3d is not None
                else None
            )
            pw_clean_2d = (
                torch.where(
                    act_bool[:, 0, :],
                    pw_2d.to(device=device, dtype=out_dtype),
                    torch.zeros((b, n_assets), device=device, dtype=out_dtype),
                )
                if pw_2d is not None
                else None
            )
            base_out = self.base_dfl(
                sc_clean_3d,
                ret_base_3d,
                linear_cost_rate=linear_cost_rate,
                impact_kappa=impact_kappa,
                asset_vol=av_clean_3d,
                prev_weights=pw_clean_2d,
                tradable_mask=eff_tm_bool,
            )
            if t_len > 1 and bool(
                ((~act_bool[:, 1:, :]) & (base_out.weights[:, :-1, :].abs() > 0.0)).any()
            ):
                raise ValueError(
                    "HELD_INVENTORY_ON_INACTIVE_SLOT: carried nonzero holding on inactive slot"
                )
            z_bt = torch.zeros((b, t_len), device=device, dtype=out_dtype)
            z_0 = torch.zeros((), device=device, dtype=torch.float64)
            return ProximalDFLOutput(
                weights=base_out.weights,
                trades=base_out.trades,
                neutralized_scores=sc_clean_3d,
                net_returns=base_out.net_returns,
                net_alpha_returns=base_out.net_returns,
                r_alpha=base_out.net_returns,
                r_beta=z_bt,
                r_impact=z_bt,
                r_shadow=z_bt,
                ccca_max_residual=z_0,
                net_sharpe=base_out.net_sharpe,
                smooth_cvar=base_out.smooth_cvar,
                stress_cvar=z_bt,
                mean_turnover=base_out.mean_turnover,
                pfyl_loss=torch.zeros((), device=device, dtype=out_dtype),
                total_loss=base_out.total_loss,
                max_neutrality_residual=torch.tensor(
                    float(base_out.max_neutrality_residual),
                    device=device,
                    dtype=torch.float64,
                ),
                max_box_residual=torch.tensor(
                    float(base_out.max_box_residual), device=device, dtype=torch.float64
                ),
                max_gross_residual=torch.tensor(
                    float(base_out.max_gross_residual), device=device, dtype=torch.float64
                ),
                r_alpha_comp=z_bt,
                ow_lagged_cost=z_bt,
            )

        # Unified trajectory & real economics path (P1-B5-1: even disabled multi-partition /
        # budgeted parent retains real trades, trading costs, net returns, CCCA, and loss!)
        w, neut_sc, stress_cvar, neut_res, box_res, gross_res = self.project_trajectory(
            sc_3d,
            factor_exposures=fe_4d,
            asset_vol=av_3d,
            adv_usd=adv_3d,
            prev_weights=pw_2d,
            tradable_mask=tm_3d,
            active_asset_mask=am_3d,
            market_id=m_id,
            instrument_type=inst_id,
            asset_partition_ids=asset_partition_ids,
            asset_markets=asset_markets,
            asset_instruments=asset_instruments,
            partition_gross_budgets=partition_gross_budgets,
            asset_lower_bounds=asset_lower_bounds,
            asset_upper_bounds=asset_upper_bounds,
            w_locked_buy_today=w_locked_buy_today,
        )

        # NEW-P0-1: Compute trades from the ACTUAL published out_dtype holdings!
        w_pub = w.to(dtype=out_dtype)
        w64 = w_pub.to(dtype=torch.float64)
        r64 = ret_clean_3d.to(dtype=torch.float64)
        w0 = (
            torch.zeros((b, 1, n_assets), device=device, dtype=torch.float64)
            if pw_2d is None
            else torch.where(
                act_bool[:, 0, :],
                pw_2d.to(device=device, dtype=out_dtype).to(dtype=torch.float64),
                torch.zeros((b, n_assets), device=device, dtype=torch.float64),
            ).unsqueeze(1)
        )
        w_shifted = torch.cat([w0, w64[:, :-1, :]], dim=1)
        trades64 = w64 - w_shifted

        cfg = self.config
        eps = float(cfg.turnover_smoothing_eps)
        eps_t = torch.full_like(trades64, eps)
        hyp_u = torch.hypot(trades64, eps_t)
        smooth_abs_u = hyp_u - eps
        smooth_pow32_u = torch.pow(hyp_u, 1.5) - (eps**1.5)
        cost_t = (c_lin * smooth_abs_u + kap * smooth_pow32_u).sum(dim=-1)

        # P2-B5-7 [promoted P1]: Strictly PSD Obizhaeva-Wang no-dynamic-arbitrage impact charge
        # (mandatory midpoint 0.5*ow_lambda*||u||^2 matching B4 multiagent_selfplay_env.py:4114,
        # forbidding profitable flat-market round trips!) + separately exposed lagged term!
        ow_lagged_t = torch.zeros((b, t_len), device=device, dtype=torch.float64)
        if float(cfg.ow_lambda) > 0.0 or float(cfg.ow_self_impact_lambda) > 0.0:
            ow_state = torch.zeros((b, n_assets), device=device, dtype=torch.float64)
            ow_costs: list[Tensor] = []
            ow_lags: list[Tensor] = []
            eff_self_lam = 0.5 * float(cfg.ow_lambda) + float(cfg.ow_self_impact_lambda)
            for t_idx in range(t_len):
                u_step = trades64[:, t_idx, :]
                ow_pre = float(cfg.ow_decay) * ow_state
                lag_cost = (u_step * ow_pre).sum(dim=-1)
                ow_lags.append(lag_cost)
                inst_cost = eff_self_lam * (u_step * u_step).sum(dim=-1)
                ow_costs.append(lag_cost + inst_cost)
                ow_state = ow_pre + float(cfg.ow_lambda) * u_step
            ow_lagged_t = torch.stack(ow_lags, dim=1)
            cost_t = cost_t + torch.stack(ow_costs, dim=1)

        ccca = decompose_ccca_four_channels(
            w64,
            r64,
            baseline_weights=bw_clean_3d,
            impact_cost=cost_t,
            shadow_cash_cost=shadow_cash_cost,
        )
        net_ret = ccca["net_return"]
        obj_ret = ccca["net_alpha_return"] if cfg.strip_passive_beta else net_ret

        mean_r = obj_ret.mean(dim=-1)
        centered = obj_ret - mean_r.unsqueeze(-1)
        var_r = (centered * centered).mean(dim=-1)
        std_r = torch.sqrt(var_r + float(cfg.sharpe_eps) ** 2)
        net_sharpe = mean_r / std_r

        smooth_cvar = envelope_smooth_cvar_cinf(-obj_ret, p_tail=cfg.cvar_p_tail, tau=cfg.cvar_tau)
        mean_turn = smooth_abs_u.sum(dim=-1).mean(dim=-1)

        per_batch_loss = (
            -float(cfg.sharpe_weight) * net_sharpe
            + float(cfg.cvar_weight) * smooth_cvar
            + float(cfg.turnover_weight) * mean_turn
        )
        total_loss64 = per_batch_loss.mean()

        if self.enabled and float(cfg.pfyl_weight) > 0.0:
            # P1-B5-9 & P1-B5-12: Pass combined active/tradable mask & per-step w_shifted!
            pfyl_val = self._compute_pfyl_loss(
                neut_sc.to(dtype=torch.float64),
                r64,
                eff_tm_bool,
                w_shifted,
                active_3d=act_bool,
                market_id=m_id,
                instrument_type=inst_id,
                asset_partition_ids=asset_partition_ids,
                asset_markets=asset_markets,
                asset_instruments=asset_instruments,
                partition_gross_budgets=partition_gross_budgets,
            )
            total_loss64 = total_loss64 + float(cfg.pfyl_weight) * pfyl_val
        else:
            pfyl_val = torch.zeros((), device=device, dtype=torch.float64)

        if self.enabled and float(cfg.score_l2_anchor) > 0.0:
            # P2-B5-6: Accumulate normalized sum of squares FIRST and apply exact frexp/ldexp
            # exponent AFTER reduction so BOTH 2^-1074*[1,1,1,1] (-> 2^-1074) AND
            # 2^-1074*[±2^600] (-> 2^126) are bit-exact with zero host syncs!
            neut64 = neut_sc.to(dtype=torch.float64)
            s_max_a = neut64.detach().abs().amax()
            has_nz_a = s_max_a > 0.0
            s_max_safe = torch.where(has_nz_a, s_max_a, torch.ones_like(s_max_a))
            mean_sq_norm = (neut64 / s_max_safe).pow(2).sum() / float(neut64.numel())
            m_s, e_s = torch.frexp(s_max_safe)
            m_a, e_a = math.frexp(float(cfg.score_l2_anchor))
            scale_coeff = torch.ldexp(m_a * m_s * m_s, e_a + 2 * e_s)
            anc_pen = torch.where(
                has_nz_a, mean_sq_norm * scale_coeff, torch.zeros_like(mean_sq_norm)
            )
            total_loss64 = total_loss64 + anc_pen

        # P2-B5-5: Absorb public out_dtype cast error directly into r_alpha_comp so BOTH FP32
        # (gross=1, beta=2^25 -> r_alpha=-33554432, r_alpha_comp=+1 -> residual 0.0!) AND FP64
        # reconstruct net_return identically!
        r_alpha_pub = ccca["r_alpha"].to(dtype=out_dtype)
        r_beta_pub = ccca["r_beta"].to(dtype=out_dtype)
        r_impact_pub = ccca["r_impact"].to(dtype=out_dtype)
        r_shadow_pub = ccca["r_shadow"].to(dtype=out_dtype)
        net_ret_pub = net_ret.to(dtype=out_dtype)
        cast_err64 = (
            (ccca["r_alpha"] - r_alpha_pub.to(torch.float64))
            + (ccca["r_beta"] - r_beta_pub.to(torch.float64))
            + (ccca["r_impact"] - r_impact_pub.to(torch.float64))
            + (ccca["r_shadow"] - r_shadow_pub.to(torch.float64))
            + (net_ret_pub.to(torch.float64) - net_ret)
        )
        r_alpha_comp_pub = (ccca["r_alpha_comp"] + cast_err64).to(dtype=out_dtype)
        with torch.no_grad():
            ab_hi, ab_lo = _torch_two_sum_fp64(
                r_alpha_pub.to(torch.float64), r_beta_pub.to(torch.float64)
            )
            recon_pub = (
                (ab_hi + (ab_lo + r_alpha_comp_pub.to(torch.float64)))
                + r_impact_pub.to(torch.float64)
                + r_shadow_pub.to(torch.float64)
            )
            pub_ccca_res = (recon_pub - net_ret_pub.to(torch.float64)).abs().amax()

        return ProximalDFLOutput(
            weights=attach_strict_ieee_fp32_backward_guard(w_pub),
            trades=attach_strict_ieee_fp32_backward_guard(trades64.to(dtype=out_dtype)),
            neutralized_scores=attach_strict_ieee_fp32_backward_guard(neut_sc.to(dtype=out_dtype)),
            net_returns=attach_strict_ieee_fp32_backward_guard(net_ret_pub),
            net_alpha_returns=attach_strict_ieee_fp32_backward_guard(
                ccca["net_alpha_return"].to(dtype=out_dtype)
            ),
            r_alpha=attach_strict_ieee_fp32_backward_guard(r_alpha_pub),
            r_beta=attach_strict_ieee_fp32_backward_guard(r_beta_pub),
            r_impact=attach_strict_ieee_fp32_backward_guard(r_impact_pub),
            r_shadow=attach_strict_ieee_fp32_backward_guard(r_shadow_pub),
            ccca_max_residual=pub_ccca_res,
            net_sharpe=attach_strict_ieee_fp32_backward_guard(net_sharpe.to(dtype=out_dtype)),
            smooth_cvar=attach_strict_ieee_fp32_backward_guard(smooth_cvar.to(dtype=out_dtype)),
            stress_cvar=attach_strict_ieee_fp32_backward_guard(stress_cvar.to(dtype=out_dtype)),
            mean_turnover=attach_strict_ieee_fp32_backward_guard(mean_turn.to(dtype=out_dtype)),
            pfyl_loss=attach_strict_ieee_fp32_backward_guard(pfyl_val.to(dtype=out_dtype)),
            total_loss=attach_strict_ieee_fp32_backward_guard(total_loss64.to(dtype=out_dtype)),
            max_neutrality_residual=neut_res,
            max_box_residual=box_res,
            max_gross_residual=gross_res,
            r_alpha_comp=attach_strict_ieee_fp32_backward_guard(r_alpha_comp_pub),
            ow_lagged_cost=attach_strict_ieee_fp32_backward_guard(ow_lagged_t.to(dtype=out_dtype)),
        )


# ---------------------------------------------------------------------------
# PRIMITIVE 4: DifferentiableMultiHorizonOWScheduler (Closed-Form FP64 Cholesky)
# ---------------------------------------------------------------------------


def build_ow_kernel_matrix(
    horizon_len: int,
    rho: Tensor,
    *,
    ow_lambda: Tensor | float = 1.0,
) -> Tensor:
    """Build exact symmetric PSD Kac-Murdock-Szego OW kernel ``G[h, k] = ow_lambda * rho^|h-k|``."""
    h_len = int(horizon_len)
    if h_len < 1:
        raise ValueError(f"horizon_len must be >= 1, got {h_len}")
    _assert_ieee_fp32_or_fp64(rho, "rho")
    rho64 = rho.to(dtype=torch.float64)
    if not torch.isfinite(rho64).all() or ((rho64 <= 0.0) | (rho64 >= 1.0)).any():
        raise ValueError("resilience rho must be finite strictly inside (0, 1)")
    if isinstance(ow_lambda, Tensor):
        _assert_ieee_fp32_or_fp64(ow_lambda, "ow_lambda")
    lam64 = (
        ow_lambda.to(device=rho64.device, dtype=torch.float64)
        if isinstance(ow_lambda, Tensor)
        else torch.as_tensor(float(ow_lambda), device=rho64.device, dtype=torch.float64)
    )
    if not torch.isfinite(lam64).all() or (lam64 < 0.0).any():
        raise ValueError("ow_lambda must be finite >= 0")

    idx = torch.arange(h_len, device=rho64.device, dtype=torch.float64)
    dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()  # [H, H]
    # Broadcast [..., 1, 1] ** [H, H]
    kernel = lam64.unsqueeze(-1).unsqueeze(-1) * torch.pow(rho64.unsqueeze(-1).unsqueeze(-1), dist)
    return kernel


def _immutable_np_array(arr: np.ndarray, dtype: Any) -> np.ndarray:
    """Return a truly immutable bytes-backed NumPy array (``setflags(write=True)`` raises!)."""
    raw = np.ascontiguousarray(arr, dtype=dtype)
    return np.frombuffer(raw.tobytes(), dtype=dtype).reshape(raw.shape)


_ELIGIBLE_CAPACITY_STATUSES: frozenset[str] = frozenset({"ROUTED"})


@dataclass(frozen=True)
class CapacityBridgeBounds:
    """Router-authorized directional capacity bounds & informational physical ceilings."""

    authorized_max_weights: np.ndarray  # [N] >= 0; 0.0 for blocked/ineligible/indeterminate
    lower_weights: np.ndarray  # [N] <= 0; side=+1 -> 0.0, side=-1 -> -cap, blocked -> 0.0
    upper_weights: np.ndarray  # [N] >= 0; side=+1 -> +cap, side=-1 -> 0.0, blocked -> 0.0
    sides: np.ndarray  # [N] int8 in {-1, 0, +1}
    physical_q_max_weights: np.ndarray  # [N] physical q_max / aum (informational ONLY!)


class _InformationalCapacityMagnitudes(np.ndarray):
    """Read-only informational magnitude-only view of router caps (NEVER executable in OW!)."""


def extract_capacity_bridge_bounds(
    routing_result: Any,
    asset_uids: Sequence[int],
    *,
    fallback_cap: float = 0.0,
) -> CapacityBridgeBounds:
    """Extract router-authorized directional weight limits from ``CapacityAwareLiquidityRouter``.

    Strictly enforces router eligibility (``P0-B5-7``):
    - Requires canonical integer UIDs (rejecting ``float`` like ``701.9``, ``bool``, ``str``).
    - Only assessments with ``not size_indeterminate`` and ``status == "ROUTED"`` (with finite
      positive ``routed_weight`` and signed ``side in (-1, +1)``) receive a nonzero authorized
      limit ``min(routed_weight, q_max / aum)`` on their authorized side (honoring exact zero
      physical capacity ``q_max == 0 -> 0.0``!).
    - ``BLOCKED_MICRO_ILLIQUID``, ``NO_NET_EDGE``, ``BUDGET_CONSTRAINED``,
      ``SIZE_INDETERMINATE``, missing UIDs, and unknown statuses ALWAYS map to ``0.0``
      executable authority (nonzero ``fallback_cap`` and duplicate requested UIDs are rejected
      fail-closed!). All returned NumPy arrays are bytes-backed immutable (``setflags(write=True)``
      raises ``ValueError``).
    """
    aum = assert_finite_fp64(routing_result.target_aum_base, "target_aum_base")
    if aum <= 0.0:
        raise ValueError(f"target_aum_base must be > 0, got {aum}")
    fb = assert_finite_fp64(fallback_cap, "fallback_cap")
    if fb < 0.0:
        raise ValueError(f"fallback_cap must be >= 0, got {fb}")
    if fb > 0.0:
        raise ValueError(
            "NONZERO_FALLBACK_CAP_FORBIDDEN: missing UIDs must receive zero executable authority "
            f"(got fallback_cap={fb})"
        )

    uid_list: list[int] = []
    seen_req: set[int] = set()
    for raw_uid in asset_uids:
        if isinstance(raw_uid, bool) or not isinstance(raw_uid, (int, np.integer)):
            raise TypeError(
                f"CANONICAL_INT_UID_REQUIRED: asset_uids entries must be int, "
                f"got {type(raw_uid).__name__} ({raw_uid!r})"
            )
        u_i = int(raw_uid)
        if u_i in seen_req:
            raise ValueError(
                f"DUPLICATE_REQUESTED_ASSET_UIDS: asset_uid {u_i} appears multiple times "
                "(would duplicate router capital allocation)"
            )
        seen_req.add(u_i)
        uid_list.append(u_i)

    by_uid: dict[int, tuple[float, float, float, int, float]] = {}
    for assess in routing_result.assessments:
        raw_a_uid = assess.asset_uid
        if isinstance(raw_a_uid, bool) or not isinstance(raw_a_uid, (int, np.integer)):
            raise TypeError(
                f"CANONICAL_INT_UID_REQUIRED: assessment asset_uid must be int, got {raw_a_uid!r}"
            )
        uid = int(raw_a_uid)
        if uid in by_uid:
            raise ValueError(f"Duplicate asset_uid {uid} in routing_result.assessments")
        size_indet = bool(getattr(assess, "size_indeterminate", True))
        status_raw = getattr(assess, "status", "")
        status = str(status_raw).strip().upper()
        q_max = float(getattr(assess, "q_max", 0.0))
        phys_cap = (
            max(0.0, q_max / aum)
            if ((not size_indet) and math.isfinite(q_max) and q_max >= 0.0)
            else 0.0
        )

        if (not size_indet) and status in _ELIGIBLE_CAPACITY_STATUSES:
            rw = float(getattr(assess, "routed_weight", 0.0))
            sd = int(getattr(assess, "side", 0))
            if math.isfinite(rw) and rw > 0.0 and sd in (-1, 1):
                # P0-B5-7: Always honor exact zero physical capacity (min(rw, 0.0) == 0.0)!
                auth_cap = min(rw, phys_cap)
                lo = 0.0 if sd > 0 else -auth_cap
                hi = auth_cap if sd > 0 else 0.0
                if auth_cap <= 0.0:
                    sd = 0
            else:
                auth_cap, lo, hi, sd = 0.0, 0.0, 0.0, 0
        else:
            auth_cap, lo, hi, sd = 0.0, 0.0, 0.0, 0

        by_uid[uid] = (auth_cap, lo, hi, sd, phys_cap)

    n = len(uid_list)
    auth_arr = np.empty(n, dtype=np.float64)
    lo_arr = np.empty(n, dtype=np.float64)
    hi_arr = np.empty(n, dtype=np.float64)
    side_arr = np.empty(n, dtype=np.int8)
    phys_arr = np.empty(n, dtype=np.float64)
    for i, uid in enumerate(uid_list):
        rec = by_uid.get(uid)
        if rec is None:
            auth_arr[i] = 0.0
            lo_arr[i] = 0.0
            hi_arr[i] = 0.0
            side_arr[i] = 0
            phys_arr[i] = 0.0
        else:
            auth_arr[i], lo_arr[i], hi_arr[i], side_arr[i], phys_arr[i] = rec

    return CapacityBridgeBounds(
        authorized_max_weights=_immutable_np_array(auth_arr, np.float64),
        lower_weights=_immutable_np_array(lo_arr, np.float64),
        upper_weights=_immutable_np_array(hi_arr, np.float64),
        sides=_immutable_np_array(side_arr, np.int8),
        physical_q_max_weights=_immutable_np_array(phys_arr, np.float64),
    )


def extract_capacity_weight_caps(
    routing_result: Any,
    asset_uids: Sequence[int],
    *,
    fallback_cap: float = 0.0,
) -> np.ndarray:
    """Extract informational magnitude-only router caps (pass bridge bounds to OW!).

    Fails closed (returns ``0.0``) for ``BLOCKED_MICRO_ILLIQUID``, ``NO_NET_EDGE``,
    ``BUDGET_CONSTRAINED``, ``SIZE_INDETERMINATE``, missing UIDs, or unknown statuses, and
    rejects duplicate requested UIDs and nonzero ``fallback_cap`` (``P0-B5-7``).
    """
    bounds = extract_capacity_bridge_bounds(routing_result, asset_uids, fallback_cap=fallback_cap)
    return _immutable_np_array(bounds.authorized_max_weights, np.float64).view(
        _InformationalCapacityMagnitudes
    )


@dataclass(frozen=True)
class ExecutableTradeValidationResult:
    """Ledger-boundary board-lot, T+1, and exchange-law certification for continuous trades."""

    all_valid: bool
    desired_qty_micro: np.ndarray  # [N] int64 immutable
    executable_qty_micro: np.ndarray  # [N] int64 immutable (signed filled micro-shares)
    executable_delta_weights: np.ndarray  # [N] float64 immutable
    rejected_indices: tuple[int, ...]
    reasons: tuple[str, ...]


def validate_executable_trade_quantities(
    delta_weights: np.ndarray | Sequence[float] | Tensor,
    *,
    nav: float,
    prices: np.ndarray | Sequence[float] | Tensor,
    asset_markets: Sequence[Any],
    session_date: date | None = None,
    cn_ledgers: Sequence[CNTPlusOneLotLedger | None] | None = None,
    cn_boards: Sequence[Literal["main", "chinext", "star", "st", "ipo_unlimited"]] | None = None,
    cn_prev_close_prices: Sequence[float] | np.ndarray | None = None,
    halted_mask: Sequence[bool] | np.ndarray | None = None,
    strict: bool = True,
) -> ExecutableTradeValidationResult:
    """Validate continuous target trades at the Tier A exchange-law & board-lot ledger boundary.

    Closes ``P3-P1-4``: continuous weight schedules from DFL/OW MUST pass ledger-level
    settlement and lot-size validation before execution (e.g. a ``0.0125`` buy at NAV ``10,000``
    and price ``10`` equals ``12.5`` shares, which violates CN A-share's 100-share buy lot and
    delegates directly to Tier A ``CNAshareExchangeLaw.validate_order``!).
    """
    nav_f = assert_finite_fp64(nav, "nav")
    if nav_f <= 0.0:
        raise ValueError(f"nav must be finite > 0, got {nav_f}")
    if isinstance(delta_weights, Tensor):
        _assert_ieee_fp32_or_fp64(delta_weights, "delta_weights")
    if isinstance(prices, Tensor):
        _assert_ieee_fp32_or_fp64(prices, "prices")
    if isinstance(cn_prev_close_prices, Tensor):
        _assert_ieee_fp32_or_fp64(cn_prev_close_prices, "cn_prev_close_prices")
    dw_np = (
        delta_weights.detach().cpu().to(dtype=torch.float64).numpy()
        if isinstance(delta_weights, Tensor)
        else np.asarray(delta_weights, dtype=np.float64)
    ).reshape(-1)
    px_np = (
        prices.detach().cpu().to(dtype=torch.float64).numpy()
        if isinstance(prices, Tensor)
        else np.asarray(prices, dtype=np.float64)
    ).reshape(-1)
    n = dw_np.size
    if px_np.size != n or len(asset_markets) != n or n < 1:
        raise ValueError(
            f"Length mismatch: delta_weights={n}, prices={px_np.size}, "
            f"asset_markets={len(asset_markets)}"
        )
    if not (bool(np.all(np.isfinite(dw_np))) and bool(np.all(np.isfinite(px_np)))):
        raise ValueError("delta_weights and prices must be finite")
    if bool(np.any(px_np <= 0.0)):
        raise ValueError("prices must be strictly positive")

    mkts = [coerce_market_id(m) for m in asset_markets]
    eff_date = session_date or date(2023, 6, 1)
    halt_arr = (
        np.zeros(n, dtype=bool)
        if halted_mask is None
        else np.asarray(halted_mask, dtype=bool).reshape(-1)
    )
    if halt_arr.size != n:
        raise ValueError(f"halted_mask length {halt_arr.size} != {n}")

    des_micro = np.zeros(n, dtype=np.int64)
    exe_micro = np.zeros(n, dtype=np.int64)
    exe_dw = np.zeros(n, dtype=np.float64)
    rejected: list[int] = []
    reasons: list[str] = []

    nav_fr = Fraction(nav_f)
    for i in range(n):
        dw_i = float(dw_np[i])
        px_i = float(px_np[i])
        shares_fr = Fraction(dw_i) * nav_fr / Fraction(px_i)
        q_micro = int(round(shares_fr * QTY_MICRO_SCALE))
        des_micro[i] = q_micro
        m_i = mkts[i]

        if q_micro == 0:
            exe_micro[i] = 0
            exe_dw[i] = 0.0
            reasons.append("NO_ORDER")
            continue

        if bool(halt_arr[i]):
            exe_micro[i] = 0
            exe_dw[i] = 0.0
            rejected.append(i)
            reasons.append("HALTED")
            continue

        if m_i == MarketId.CN_A:
            led = (
                cn_ledgers[i]
                if (cn_ledgers is not None and cn_ledgers[i] is not None)
                else CNTPlusOneLotLedger()
            )
            brd: Literal["main", "chinext", "star", "st", "ipo_unlimited"] = (
                cn_boards[i] if cn_boards is not None else "main"
            )
            prev_c = float(cn_prev_close_prices[i]) if cn_prev_close_prices is not None else px_i
            if not math.isfinite(prev_c) or prev_c <= 0.0:
                raise ValueError(f"cn_prev_close_prices[{i}] must be finite > 0")
            prev_i64 = max(1, int(round(prev_c * PRICE_TICK_SCALE)))
            open_i64 = max(1, int(round(px_i * PRICE_TICK_SCALE)))
            val = CNAshareExchangeLaw.validate_order(
                ledger=led,
                desired_delta_micro=q_micro,
                prev_close_px_i64=prev_i64,
                causal_open_px_i64=open_i64,
                board=brd,
                session_date=eff_date,
                halted=False,
            )
            signed_filled = int(val.executable_delta_micro)
            exe_micro[i] = signed_filled
            exe_dw[i] = float(Fraction(signed_filled, QTY_MICRO_SCALE) * Fraction(px_i) / nav_fr)
            exact_ok = bool(val.allowed and val.blocked_qty_micro == 0 and signed_filled == q_micro)
            if not exact_ok:
                rejected.append(i)
            reasons.append(val.reason if exact_ok else f"CN_LOT_OR_T1_CLIP:{val.reason}")
        elif m_i == MarketId.US_EQ:
            # US equities enforce 1-share integer lot (QTY_MICRO_SCALE = 10^6 micro/share)
            sign_i = 1 if q_micro > 0 else -1
            abs_q = abs(q_micro)
            rounded_q = (abs_q // QTY_MICRO_SCALE) * QTY_MICRO_SCALE
            signed_filled = sign_i * rounded_q
            exe_micro[i] = signed_filled
            exe_dw[i] = float(Fraction(signed_filled, QTY_MICRO_SCALE) * Fraction(px_i) / nav_fr)
            if rounded_q != abs_q or rounded_q == 0:
                rejected.append(i)
                reasons.append("US_FRACTIONAL_OR_MIN_LOT_REJECT")
            else:
                reasons.append("OK")
        else:
            # CRYPTO_24X7 allows continuous micro-lot execution
            exe_micro[i] = q_micro
            exe_dw[i] = dw_i
            reasons.append("OK")

    res = ExecutableTradeValidationResult(
        all_valid=(len(rejected) == 0),
        desired_qty_micro=_immutable_np_array(des_micro, np.int64),
        executable_qty_micro=_immutable_np_array(exe_micro, np.int64),
        executable_delta_weights=_immutable_np_array(exe_dw, np.float64),
        rejected_indices=tuple(rejected),
        reasons=tuple(reasons),
    )
    if strict and not res.all_valid:
        raise ValueError(
            f"EXCHANGE_LAW_LOT_VIOLATION: trades at indices {res.rejected_indices} failed "
            f"ledger/lot certification ({[res.reasons[idx] for idx in res.rejected_indices]})"
        )
    return res


def _dec_is_strictly_pd_2d(mat_2d: Tensor) -> bool:
    """Exact Sylvester leading-principal-minor PD test in ``_decimal`` for razor-edge matrices."""
    n = int(mat_2d.shape[0])
    rows_f = mat_2d.detach().cpu().tolist()
    prec = 128
    for _ in range(5):
        ctx_d = _make_dec_ctx(prec)
        with decimal.localcontext(ctx_d):
            ctx_d.clear_flags()
            D = ctx_d.create_decimal_from_float
            a = [
                [
                    D(float(rows_f[i][j]))
                    if (i == j or rows_f[i][j] == rows_f[j][i])
                    else (D(float(rows_f[i][j])) + D(float(rows_f[j][i]))) * _DEC_HALF
                    for j in range(n)
                ]
                for i in range(n)
            ]
            orig_e: list[int] = []
            for i in range(n):
                d_ii = a[i][i]
                if d_ii <= _DEC_ZERO:
                    return False
                orig_e.append(d_ii.adjusted())
            ambiguous = False
            for k in range(n):
                pv = a[k][k]
                if pv <= _DEC_ZERO:
                    return False
                pv_loss = max(0, orig_e[k] - pv.adjusted())
                row_k = a[k]
                nz_cols = [j for j in range(k + 1, n) if row_k[j]]
                for i_pos, i in enumerate(nz_cols):
                    # P1-B5-17A: Upper triangle holds updated Schur complement (NOT stale a[i][k]!).
                    aik = row_k[i]
                    mult = aik / pv
                    row_i = a[i]
                    for j in nz_cols[i_pos:]:
                        old_v = row_i[j]
                        sub_v = mult * row_k[j]
                        nv = old_v - sub_v
                        if j == i and old_v and sub_v:
                            if nv <= _DEC_ZERO and (not ctx_d.flags[decimal.Inexact]):
                                return False
                            top_e = max(orig_e[i], old_v.adjusted(), sub_v.adjusted() + pv_loss)
                            if (not nv) or (top_e - nv.adjusted()) >= (prec - 24):
                                ambiguous = True
                                break
                            if nv < _DEC_ZERO:
                                return False
                        row_i[j] = nv
                    if ambiguous:
                        break
                if ambiguous:
                    break
            if not ambiguous:
                return True
        if prec >= 2048:
            return False
        prec = min(2048, prec * 2)
    return False


def _certify_razor_pd_slice_fp64(raw_2d: Tensor, scaled_2d: Tensor, ev_slice: Tensor) -> bool:
    """Certify a razor-edge (``cond >= 1e12``) symmetric slice is strictly PD for any ``n``."""
    n_m = int(raw_2d.shape[0])
    if n_m <= 64:
        return _dec_is_strictly_pd_2d(raw_2d)
    # 1. Exact _decimal check on all tight pairwise 2x2 minors (|r_ij| >= 1 - 1e-12) in O(nnz).
    d_sc = torch.diagonal(scaled_2d)
    if bool((d_sc <= 0.0).any()):
        return False
    inv_sd = torch.rsqrt(d_sc)
    corr = scaled_2d.abs() * inv_sd.unsqueeze(-1) * inv_sd.unsqueeze(-2)
    tight_pairs = torch.triu(corr >= (1.0 - 1e-12), diagonal=1).nonzero(as_tuple=False).cpu()
    if int(tight_pairs.shape[0]) > 0:
        raw_cpu = raw_2d.detach().cpu().tolist()
        ctx_2 = _make_dec_ctx(1600)
        with decimal.localcontext(ctx_2):
            D2 = ctx_2.create_decimal_from_float
            for i_p, j_p in tight_pairs.tolist():
                m_ii = D2(float(raw_cpu[i_p][i_p]))
                m_jj = D2(float(raw_cpu[j_p][j_p]))
                v_ij = float(raw_cpu[i_p][j_p])
                v_ji = float(raw_cpu[j_p][i_p])
                m_ij = D2(v_ij) if v_ij == v_ji else (D2(v_ij) + D2(v_ji)) * _DEC_HALF
                if m_ii * m_jj <= m_ij * m_ij:
                    return False
    # 2. Exact _decimal check on every off-diagonal connected component of size <= 64, and
    #    fail-closed rejection of uncertified dense >64x64 blocks with cond >= 1e14.
    nz_off = (raw_2d != 0.0) | (raw_2d.transpose(-1, -2) != 0.0)
    nz_off.fill_diagonal_(False)
    active_rows = nz_off.any(dim=-1).nonzero(as_tuple=False).reshape(-1).cpu().tolist()
    if active_rows:
        adj_cpu = nz_off.cpu()
        seen: set[int] = set()
        has_large_comp = False
        for start in active_rows:
            if start in seen:
                continue
            comp: list[int] = []
            stack_bfs = [start]
            seen.add(start)
            while stack_bfs:
                u = stack_bfs.pop()
                comp.append(u)
                for nb in adj_cpu[u].nonzero(as_tuple=False).reshape(-1).tolist():
                    if nb not in seen:
                        seen.add(nb)
                        stack_bfs.append(nb)
            if len(comp) <= 64:
                comp.sort()
                idx_t = torch.tensor(comp, device=raw_2d.device, dtype=torch.int64)
                if not _dec_is_strictly_pd_2d(raw_2d.index_select(0, idx_t).index_select(1, idx_t)):
                    return False
            else:
                has_large_comp = True
        if has_large_comp and float(ev_slice.amin()) <= 1e-14 * float(ev_slice.amax()):
            return False
    return True


def _assert_sym_psd_fp64(
    mat: Tensor,
    name: str,
    *,
    strict_pd: bool = False,
    sym_tol: float = 1e-8,
    psd_tol: float = 1e-12,
) -> Tensor:
    """Validate finiteness, symmetry, and PD/PSD cone membership BEFORE Q assembly (P1-B5-13).

    Normalizes every nonzero matrix by its OWN max-abs norm (no floor of 1.0!) so tiny
    negative matrices like ``[-5e-13]`` are rejected cleanly, handles exact zero matrices
    explicitly, symmetrizes overflow-free (``0.5 * M + 0.5 * M^T``, fixing ``P3-P1-2`` on
    ``[1e308]``!), and verifies finiteness of both eigenvalues and returned matrix.
    """
    if not torch.isfinite(mat).all():
        raise ValueError(f"{name} must be finite")
    with torch.no_grad():
        m_raw_d = mat.detach()
        m_norm = m_raw_d.abs().amax(dim=(-2, -1))
        nz = m_norm > 0.0
        if strict_pd and bool((~nz).any()):
            raise ValueError(f"{name} must be strictly positive definite (zero matrix detected)")
        safe_norm = torch.where(nz, m_norm, torch.ones_like(m_norm))
        # CX-B5-1: Exact power-of-2 dyadic shift preserves every mantissa bit verbatim (zero
        # non-dyadic /5.0625 rounding perturbation on exact rank-1 outer([1.0, 2.25])!).
        _, exp_n = torch.frexp(safe_norm)
        shift_n = -exp_n.to(torch.int64).unsqueeze(-1).unsqueeze(-1)
        mat_n = torch.where(
            nz.unsqueeze(-1).unsqueeze(-1),
            torch.ldexp(m_raw_d, shift_n),
            torch.zeros_like(m_raw_d),
        )
        m_n_max = torch.where(nz, mat_n.abs().amax(dim=(-2, -1)), torch.ones_like(m_norm))
        asym = (mat_n - mat_n.transpose(-1, -2)).abs().amax(dim=(-2, -1))
        if bool((asym > sym_tol * m_n_max).any()):
            raise ValueError(
                f"{name} must be symmetric (max normalized asymmetry exceeds {sym_tol:g})"
            )
        mat_n_sym = _symmetrize_preserve_diag_fp64(mat_n)
        eigvals = torch.linalg.eigvalsh(mat_n_sym)
        if not torch.isfinite(eigvals).all():
            raise ValueError(f"{name} produced non-finite eigenvalues")
        diag_d = torch.diagonal(m_raw_d, dim1=-2, dim2=-1)
        if strict_pd:
            chol_n, info_n = torch.linalg.cholesky_ex(mat_n_sym)
            bad_pd = (
                ((eigvals <= 0.0) & nz.unsqueeze(-1)).any(dim=-1)
                | ((info_n != 0) & nz)
                | ((~torch.isfinite(chol_n).all(dim=(-2, -1))) & nz)
            )
            if bool(bad_pd.any()):
                # Sylvester's Law of Inertia (P1-B5-16A + CX-B5-1): M is SPD iff D_2 M D_2 is SPD.
                # Require BOTH eigvalsh(m_bad) > 0 AND cholesky_ex(m_bad).info == 0 so dsyevd
                # +O(eps) noise can NEVER accept singular rank-1 v v^T matrices!
                pd_err = (
                    f"{name} must be strictly positive definite (non-positive eigenvalue detected)"
                )
                if bool(((diag_d <= 0.0) & bad_pd.unsqueeze(-1)).any()):
                    raise ValueError(pd_err)
                safe_diag = torch.where(bad_pd.unsqueeze(-1), diag_d, torch.ones_like(diag_d))
                _, exp_d = torch.frexp(safe_diag)
                half_e = -(exp_d.to(torch.int64) // 2)
                # Two-step D_2 M D_2 BEFORE symmetrizing keeps |half_e| <= 537 and preserves 5e-324!
                m_scaled = torch.ldexp(
                    torch.ldexp(m_raw_d, half_e.unsqueeze(-1)), half_e.unsqueeze(-2)
                )
                m_bad = torch.where(
                    bad_pd.unsqueeze(-1).unsqueeze(-1),
                    _symmetrize_preserve_diag_fp64(m_scaled),
                    torch.eye(int(mat.shape[-1]), device=mat.device, dtype=torch.float64),
                )
                if not torch.isfinite(m_bad).all():
                    raise ValueError(pd_err)
                ev_cong = torch.linalg.eigvalsh(m_bad)
                chol_cong, info_cong = torch.linalg.cholesky_ex(m_bad)
                if (
                    (not torch.isfinite(ev_cong).all())
                    or bool((ev_cong <= 0.0).any())
                    or bool((info_cong != 0).any())
                    or (not torch.isfinite(chol_cong).all())
                ):
                    raise ValueError(pd_err)
                # Razor-edge congruent spectra (cond(D_2 M D_2) >= 1e12, e.g. outer([1e150, 1e-150])
                # with exact det=-7.11e-17 rounded to +eps by 53-bit Cholesky): certify for any n!
                n_m = int(mat.shape[-1])
                razor = bad_pd & (ev_cong.amin(dim=-1) <= (1e-12 * ev_cong.amax(dim=-1)))
                if bool(razor.any()):
                    flat_raw = m_raw_d.reshape(-1, n_m, n_m)
                    flat_sc = m_bad.reshape(-1, n_m, n_m)
                    flat_ev = ev_cong.reshape(-1, n_m)
                    for si, is_rz in enumerate(razor.reshape(-1).tolist()):
                        if is_rz and not _certify_razor_pd_slice_fp64(
                            flat_raw[si], flat_sc[si], flat_ev[si]
                        ):
                            raise ValueError(pd_err)
            # Also certify razor-edge primary slices (cond(M) >= 1e12 where 53-bit Cholesky passed)
            n_m_p = int(mat.shape[-1])
            razor_p = nz & (~bad_pd) & (eigvals.amin(dim=-1) <= (1e-12 * eigvals.amax(dim=-1)))
            if bool(razor_p.any()):
                pd_err_p = (
                    f"{name} must be strictly positive definite (non-positive eigenvalue detected)"
                )
                flat_raw_p = m_raw_d.reshape(-1, n_m_p, n_m_p)
                flat_sc_p = mat_n_sym.reshape(-1, n_m_p, n_m_p)
                flat_ev_p = eigvals.reshape(-1, n_m_p)
                for si, is_rz in enumerate(razor_p.reshape(-1).tolist()):
                    if is_rz and not _certify_razor_pd_slice_fp64(
                        flat_raw_p[si], flat_sc_p[si], flat_ev_p[si]
                    ):
                        raise ValueError(pd_err_p)
        else:
            # P2-B5-16E + P2-B5-17D: Reject negative diagonals, nonzero off-diagonals on zero-diag
            # rows, and negative eigenvalues under dyadic congruence D_2 M D_2 (catches extreme
            # spreads such as diag(1e200, [[1, 2], [2, 1]]) where -1/1e200 > -psd_tol!).
            psd_err = f"{name} must be positive semidefinite (negative eigenvalue detected)"
            if bool((diag_d < 0.0).any()) or bool(((eigvals < -psd_tol) & nz.unsqueeze(-1)).any()):
                raise ValueError(psd_err)
            if bool(nz.any()):
                zero_d = (diag_d == 0.0) & nz.unsqueeze(-1)
                if bool(zero_d.any()):
                    zero_rc = zero_d.unsqueeze(-1) | zero_d.unsqueeze(-2)
                    if bool(((m_raw_d != 0.0) & zero_rc).any()):
                        raise ValueError(psd_err)
                pos_d = (diag_d > 0.0) & nz.unsqueeze(-1)
                safe_d_psd = torch.where(pos_d, diag_d, torch.ones_like(diag_d))
                _, exp_dp = torch.frexp(safe_d_psd)
                half_ep = torch.where(
                    pos_d,
                    -(exp_dp.to(torch.int64) // 2),
                    torch.zeros_like(exp_dp, dtype=torch.int64),
                )
                m_psd_sc = torch.ldexp(
                    torch.ldexp(m_raw_d, half_ep.unsqueeze(-1)), half_ep.unsqueeze(-2)
                )
                m_psd_cong = torch.where(
                    nz.unsqueeze(-1).unsqueeze(-1),
                    _symmetrize_preserve_diag_fp64(m_psd_sc),
                    torch.zeros_like(m_raw_d),
                )
                if not torch.isfinite(m_psd_cong).all():
                    raise ValueError(psd_err)
                ev_psd_c = torch.linalg.eigvalsh(m_psd_cong)
                ev_psd_scale = torch.clamp(ev_psd_c.amax(dim=-1, keepdim=True), min=1.0)
                if (not torch.isfinite(ev_psd_c).all()) or bool(
                    ((ev_psd_c < -psd_tol * ev_psd_scale) & nz.unsqueeze(-1)).any()
                ):
                    raise ValueError(psd_err)
    # P3-P1-2 + P1-B5-16B: Preserve exact odd-subnormal diagonals while symmetrizing overflow-free.
    sym_out = _symmetrize_preserve_diag_fp64(mat)
    if not torch.isfinite(sym_out).all():
        raise ValueError(f"{name} symmetrization produced non-finite values")
    return sym_out


def _select_independent_rows_fp64(
    C_f: Tensor,
    C_a: Tensor | None,
    rhs_c: Tensor | None,
    *,
    tol: float = 1e-11,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Select linearly independent rows of ``C_f`` via Gram-Schmidt in FP64."""
    m_rows = int(C_f.shape[0])
    if m_rows == 0:
        return C_f, C_a, rhs_c
    keep: list[int] = []
    basis: list[Tensor] = []
    for i in range(m_rows):
        v = C_f[i]
        v_norm = float(torch.linalg.vector_norm(v))
        if v_norm <= tol:
            continue
        r = v.clone()
        for q in basis:
            r = r - torch.dot(r, q) * q
        r_norm = float(torch.linalg.vector_norm(r))
        if r_norm > tol * max(1.0, v_norm):
            basis.append(r / r_norm)
            keep.append(i)
    if not keep:
        empty_f = C_f[:0]
        empty_a = C_a[:0] if C_a is not None else None
        empty_r = rhs_c[:0] if rhs_c is not None else None
        return empty_f, empty_a, empty_r
    idx_k = torch.tensor(keep, device=C_f.device, dtype=torch.long)
    return (
        C_f.index_select(0, idx_k),
        C_a.index_select(0, idx_k) if C_a is not None else None,
        rhs_c.index_select(0, idx_k) if rhs_c is not None else None,
    )


def _build_hold_chain_projection_mats(
    hold_eq_b: Tensor,  # [H-1, N] bool
    lo_b: Tensor,  # [H, N]
    hi_b: Tensor,  # [H, N]
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact block-average projection & tightened box bounds for chained hold equalities.

    Closes ``NEW-P1-1``: collapses arbitrarily long halt chains ``w_{h} == w_{h-1}`` into exact
    contiguous segments, rejecting inverted chain box intersections as proven
    ``HARD_EXECUTION_CONFLICT`` and enabling 1-sweep exact chain projection!
    """
    h_len, n_assets = lo_b.shape
    device = lo_b.device
    lo_tight = lo_b.clone()
    hi_tight = hi_b.clone()
    # Build per-asset block-average operator M_avg[n, h1, h2] = 1/|S| if h1, h2 in same hold chain
    avg_mat = (
        torch.eye(h_len, device=device, dtype=torch.float64).unsqueeze(0).repeat(n_assets, 1, 1)
    )
    hold_cpu = hold_eq_b.detach().cpu().tolist()
    for n_idx in range(n_assets):
        start = 0
        while start < h_len:
            end = start
            while end < h_len - 1 and bool(hold_cpu[end][n_idx]):
                end += 1
            if end > start:
                seg_len = end - start + 1
                avg_mat[n_idx, start : end + 1, start : end + 1] = 1.0 / float(seg_len)
                seg_lo = lo_b[start : end + 1, n_idx].amax()
                seg_hi = hi_b[start : end + 1, n_idx].amin()
                if bool(seg_lo > seg_hi):
                    raise ValueError(
                        "HARD_EXECUTION_CONFLICT: chained hold equalities intersect into an "
                        "empty box interval"
                    )
                lo_tight[start : end + 1, n_idx] = seg_lo
                hi_tight[start : end + 1, n_idx] = seg_hi
            start = end + 1
    return avg_mat, lo_tight, hi_tight


def _project_ow_feasible_batch(
    z_bhn: Tensor,
    lo_bhn: Tensor,
    hi_bhn: Tensor,
    *,
    market_neutral: bool,
    gross_cap: float,
    strict_feasibility: bool,
    trade_lo_tail: Tensor | None = None,
    trade_hi_tail: Tensor | None = None,
    precomputed_hold_plan: tuple[Tensor | None, Tensor, Tensor, bool, bool] | None = None,
) -> Tensor:
    """Exact projection onto per-step box/neutrality/gross (+ exact hold-chain & trade boxes).

    Hardened against ``NEW-P1-1`` & ``NEW-P2-2``:
    - Eliminates chained hold equalities ``w_h == w_{h-1}`` via exact collapsed-chain averaging
      BEFORE clamping to intersected chain box bounds (1-shot exact on 8-step halt + box!).
    - Zero per-iteration host syncs inside the projection loop (calls
      ``_project_box_neutral_gross_nosync`` strictly on device!).
    - Distinguishes proven infeasibility (``HARD_EXECUTION_CONFLICT``) from iteration exhaustion
      (``SOLVER_ITERATION_EXHAUSTION``).
    """
    b, h_len, n_assets = z_bhn.shape
    device = z_bhn.device

    if trade_lo_tail is None or trade_hi_tail is None or h_len <= 1:
        if strict_feasibility:
            return project_box_neutral_gross_exact(
                z_bhn.reshape(b * h_len, n_assets),
                lo_bhn.reshape(b * h_len, n_assets),
                hi_bhn.reshape(b * h_len, n_assets),
                market_neutral=market_neutral,
                target_sum=0.0,
                gross_cap=gross_cap,
                strict_feasibility=True,
            ).reshape(b, h_len, n_assets)
        tgt_0 = torch.zeros((b * h_len, 1), device=device, dtype=torch.float64)
        gc_t = torch.full((b * h_len, 1), float(gross_cap), device=device, dtype=torch.float64)
        return _project_box_neutral_gross_nosync(
            z_bhn.reshape(b * h_len, n_assets),
            lo_bhn.reshape(b * h_len, n_assets),
            hi_bhn.reshape(b * h_len, n_assets),
            market_neutral=market_neutral,
            tgt64=tgt_0,
            gcap64=gc_t,
        ).reshape(b, h_len, n_assets)

    if precomputed_hold_plan is not None:
        avg_mats, lo_eff, hi_eff, has_ineq_trade, gross_cannot_bind = precomputed_hold_plan
    else:
        hold_eq_mask = (trade_lo_tail == 0.0) & (trade_hi_tail == 0.0)  # [B, H-1, N]
        has_hold_eq = bool(hold_eq_mask.any())
        has_ineq_trade = bool(
            ((~hold_eq_mask) & ((trade_lo_tail > -1e8) | (trade_hi_tail < 1e8))).any()
        )
        lo_eff = lo_bhn.clone()
        hi_eff = hi_bhn.clone()
        avg_mats = None
        if has_hold_eq:
            avg_list: list[Tensor] = []
            for bi in range(b):
                avg_b, lo_t, hi_t = _build_hold_chain_projection_mats(
                    hold_eq_mask[bi], lo_eff[bi], hi_eff[bi]
                )
                avg_list.append(avg_b)
                lo_eff[bi] = lo_t
                hi_eff[bi] = hi_t
            avg_mats = torch.stack(avg_list, dim=0)  # [B, N, H, H]
        max_box_g = float(torch.maximum(lo_eff.abs(), hi_eff.abs()).sum(dim=-1).amax())
        gross_cannot_bind = (not market_neutral) and (max_box_g <= float(gross_cap))

    tgt_0 = torch.zeros((b * h_len, 1), device=device, dtype=torch.float64)
    gc_t = torch.full((b * h_len, 1), float(gross_cap), device=device, dtype=torch.float64)
    lo_flat = lo_eff.reshape(b * h_len, n_assets)
    hi_flat = hi_eff.reshape(b * h_len, n_assets)

    # Validate step-set feasibility ONCE outside the numerical loop when strict_feasibility=True!
    if strict_feasibility:
        _ = project_box_neutral_gross_exact(
            z_bhn.reshape(b * h_len, n_assets),
            lo_flat,
            hi_flat,
            market_neutral=market_neutral,
            target_sum=0.0,
            gross_cap=gross_cap,
            strict_feasibility=True,
        )

    def _proj_step_set_nosync(w_in: Tensor) -> Tensor:
        return _project_box_neutral_gross_nosync(
            w_in.reshape(b * h_len, n_assets),
            lo_flat,
            hi_flat,
            market_neutral=market_neutral,
            tgt64=tgt_0,
            gcap64=gc_t,
        ).reshape(b, h_len, n_assets)

    # NEW-P1-1 EXACT 1-SHOT PATH: When only hold-chain equalities + box/gross apply with
    # non-neutral single-asset OR non-binding gross cap, averaging onto each hold chain FIRST
    # and clamping ONCE to the intersected chain box [L_chain, U_chain] is the MATHEMATICALLY
    # EXACT Euclidean projection (zero Dykstra lag & 120x speedup on 8-step halt + box 0.25!)
    if avg_mats is not None and (not has_ineq_trade) and (not market_neutral):
        if gross_cannot_bind:
            x_avg = torch.einsum("bnhk,bkn->bhn", avg_mats, z_bhn)
            return torch.clamp(x_avg, min=lo_eff, max=hi_eff)
        if n_assets == 1:
            x_avg = torch.einsum("bnhk,bkn->bhn", avg_mats, z_bhn)
            return _proj_step_set_nosync(x_avg)

    # General zero-sync Dykstra with exact hold-chain projection FIRST in every sweep!
    x = z_bhn.clone()
    p_step = torch.zeros_like(x)
    p_chain = torch.zeros_like(x)
    p_trade = [torch.zeros_like(x) for _ in range(h_len - 1)] if has_ineq_trade else []

    if strict_feasibility:
        n_sweeps = 120 if has_ineq_trade else 80
    else:
        n_sweeps = 20 if has_ineq_trade else 14
    for _ in range(n_sweeps):
        if avg_mats is not None:
            z_ch = x + p_chain
            x_ch = torch.einsum("bnhk,bkn->bhn", avg_mats, z_ch)
            p_chain = z_ch - x_ch
            x = x_ch
        y = _proj_step_set_nosync(x + p_step)
        p_step = x + p_step - y
        x = y
        if has_ineq_trade:
            for h_idx in range(1, h_len):
                z_pair = x + p_trade[h_idx - 1]
                w_a = z_pair[:, h_idx - 1, :]
                w_b = z_pair[:, h_idx, :]
                diff = w_b - w_a
                lo_u = trade_lo_tail[:, h_idx - 1, :]
                hi_u = trade_hi_tail[:, h_idx - 1, :]
                diff_clamped = torch.clamp(diff, min=lo_u, max=hi_u)
                delta = 0.5 * (diff_clamped - diff)
                x_new = z_pair.clone()
                x_new[:, h_idx - 1, :] = w_a - delta
                x_new[:, h_idx, :] = w_b + delta
                p_trade[h_idx - 1] = z_pair - x_new
                x = x_new

    if avg_mats is not None and not has_ineq_trade:
        x = torch.einsum("bnhk,bkn->bhn", avg_mats, x)
        x = _proj_step_set_nosync(x)
    else:
        x = _proj_step_set_nosync(x)

    if strict_feasibility:
        tr_diff = x[:, 1:, :] - x[:, :-1, :]
        tr_viol = torch.clamp(tr_diff - trade_hi_tail, min=0.0) + torch.clamp(
            trade_lo_tail - tr_diff, min=0.0
        )
        hold_m_sf = (trade_lo_tail == 0.0) & (trade_hi_tail == 0.0)
        hold_nz_sf = bool(hold_m_sf.any()) and bool((tr_diff != 0.0)[hold_m_sf].any())
        max_tr_viol = float(tr_viol.amax())
        # P0-B5-6 & NEW-P1-1: If Dykstra leaves any residual or nonzero hold-chain trade, solve
        # the exact Euclidean projection QP (Q=I, r=z) via over-relaxed ADMM + collapsed polish!
        if max_tr_viol > 1e-13 or hold_nz_sf:
            hn_p = h_len * n_assets
            eye_q = (
                torch.eye(hn_p, device=device, dtype=torch.float64)
                .unsqueeze(0)
                .expand(b, -1, -1)
                .contiguous()
            )
            r_z = z_bhn.reshape(b, hn_p)
            ones_b = torch.ones((b,), device=device, dtype=torch.float64)
            x_admm = _solve_ow_qp_admm_nosync(
                eye_q,
                r_z,
                lo_eff,
                hi_eff,
                market_neutral=market_neutral,
                gross_cap=gross_cap,
                trade_lo_tail=trade_lo_tail,
                trade_hi_tail=trade_hi_tail,
                x_init=x.reshape(b, hn_p),
                lam_min_b=ones_b,
                lam_max_b=ones_b,
                n_iters=350,
            )
            r_sc_p = r_z.abs().amax(dim=-1).clamp(min=1.0)
            for bi in range(b):
                x_admm[bi] = _polish_ow_qp_collapsed_single(
                    eye_q[bi],
                    r_z[bi],
                    lo_eff[bi],
                    hi_eff[bi],
                    x_admm[bi],
                    market_neutral=market_neutral,
                    gross_cap=gross_cap,
                    tl_bi=trade_lo_tail[bi],
                    th_bi=trade_hi_tail[bi],
                    r_scale_bi=float(r_sc_p[bi]),
                )
            x = x_admm
            tr_diff = x[:, 1:, :] - x[:, :-1, :]
            tr_viol = torch.clamp(tr_diff - trade_hi_tail, min=0.0) + torch.clamp(
                trade_lo_tail - tr_diff, min=0.0
            )
            max_tr_viol = float(tr_viol.amax())
        if max_tr_viol > 1e-8:
            raise RuntimeError(
                f"SOLVER_ITERATION_EXHAUSTION: inter-step projection residual "
                f"{max_tr_viol:.3e} > 1e-8 after {n_sweeps} sweeps"
            )
    return x


def _solve_ow_qp_admm_nosync(
    Q_d: Tensor,  # [B, HN, HN]
    r_d: Tensor,  # [B, HN]
    lo_eff: Tensor,  # [B, H, N]
    hi_eff: Tensor,  # [B, H, N]
    *,
    market_neutral: bool,
    gross_cap: float,
    trade_lo_tail: Tensor,  # [B, H-1, N]
    trade_hi_tail: Tensor,  # [B, H-1, N]
    x_init: Tensor,  # [B, HN]
    lam_min_b: Tensor,  # [B]
    lam_max_b: Tensor,  # [B]
    n_iters: int = 350,
) -> Tensor:
    """Zero-host-sync over-relaxed 2-block ADMM for inter-step trade/halt constrained OW QPs.

    Splits ``min 0.5 w^T Q w - r^T w + I_S(z1) + I_{[u_lo, u_hi]}(z2)`` s.t. ``w = z1, D w = z2``.
    Each iteration solves a pre-Cholesky-factored constant SPD linear system, applies the exact
    1-shot analytical step projector ``_project_box_neutral_gross_nosync`` (ZERO Dykstra!),
    and clamps ``D w`` in one line (ZERO ``.item()`` host syncs inside loop!).
    """
    b, h_len, n_assets = lo_eff.shape
    hn = h_len * n_assets
    m_tr = (h_len - 1) * n_assets
    device = Q_d.device

    # Build constant (HN x HN) difference Gram matrix D_tail^T D_tail
    dtd = torch.zeros((hn, hn), device=device, dtype=torch.float64)
    for h_idx in range(1, h_len):
        p_off = (h_idx - 1) * n_assets
        c_off = h_idx * n_assets
        for n_idx in range(n_assets):
            pi = p_off + n_idx
            ci = c_off + n_idx
            dtd[pi, pi] += 1.0
            dtd[ci, ci] += 1.0
            dtd[pi, ci] -= 1.0
            dtd[ci, pi] -= 1.0

    eye_hn = torch.eye(hn, device=device, dtype=torch.float64)
    # Optimal Ghadimi-Teixeira-Shames-Johansson ADMM penalty rho = sqrt(lam_min * lam_max)
    rho_b = torch.sqrt(lam_min_b.clamp(min=1e-4) * lam_max_b.clamp(min=1e-4)).clamp(min=1e-3)
    k_mat = Q_d + rho_b.view(b, 1, 1) * (eye_hn + dtd).unsqueeze(0)
    k_sym = _symmetrize_preserve_diag_fp64(k_mat)
    L_k = torch.linalg.cholesky(k_sym)

    tgt_0 = torch.zeros((b * h_len, 1), device=device, dtype=torch.float64)
    gc_t = torch.full((b * h_len, 1), float(gross_cap), device=device, dtype=torch.float64)
    lo_flat = lo_eff.reshape(b * h_len, n_assets)
    hi_flat = hi_eff.reshape(b * h_len, n_assets)
    tl_flat = trade_lo_tail.reshape(b, m_tr)
    th_flat = trade_hi_tail.reshape(b, m_tr)

    z1 = _project_box_neutral_gross_nosync(
        x_init.reshape(b * h_len, n_assets),
        lo_flat,
        hi_flat,
        market_neutral=market_neutral,
        tgt64=tgt_0,
        gcap64=gc_t,
    ).reshape(b, hn)
    z1_bhn = z1.reshape(b, h_len, n_assets)
    z2 = torch.clamp(
        (z1_bhn[:, 1:, :] - z1_bhn[:, :-1, :]).reshape(b, m_tr), min=tl_flat, max=th_flat
    )
    v1 = torch.zeros_like(z1)
    v2 = torch.zeros_like(z2)
    rho_col = rho_b.view(b, 1)
    dt_buf = torch.zeros((b, h_len, n_assets), device=device, dtype=torch.float64)

    for _ in range(n_iters):
        u2_bhn = (z2 - v2).reshape(b, h_len - 1, n_assets)
        dt_buf.zero_()
        dt_buf[:, :-1, :] -= u2_bhn
        dt_buf[:, 1:, :] += u2_bhn
        rhs_w = r_d + rho_col * ((z1 - v1) + dt_buf.reshape(b, hn))
        w = torch.cholesky_solve(rhs_w.unsqueeze(-1), L_k).squeeze(-1)

        w_hat = 1.6 * w - 0.6 * z1
        z1 = _project_box_neutral_gross_nosync(
            (w_hat + v1).reshape(b * h_len, n_assets),
            lo_flat,
            hi_flat,
            market_neutral=market_neutral,
            tgt64=tgt_0,
            gcap64=gc_t,
        ).reshape(b, hn)
        w_bhn = w.reshape(b, h_len, n_assets)
        dw = (w_bhn[:, 1:, :] - w_bhn[:, :-1, :]).reshape(b, m_tr)
        dw_hat = 1.6 * dw - 0.6 * z2
        z2 = torch.clamp(dw_hat + v2, min=tl_flat, max=th_flat)
        v1 = v1 + w_hat - z1
        v2 = v2 + dw_hat - z2

    return z1.reshape(b, h_len, n_assets)


def _polish_ow_qp_collapsed_single(
    Q_bi: Tensor,  # [HN, HN]
    r_bi: Tensor,  # [HN]
    lo_bi: Tensor,  # [H, N]
    hi_bi: Tensor,  # [H, N]
    x_init_bi: Tensor,  # [H, N]
    *,
    market_neutral: bool,
    gross_cap: float,
    tl_bi: Tensor | None,  # [H-1, N] or None
    th_bi: Tensor | None,  # [H-1, N] or None
    r_scale_bi: float,
    max_rounds: int = 12,
) -> Tensor:
    """Exact collapsed-variable active-set KKT polish with bit-exact ``0.0`` hold-chain trades.

    Solves the reduced active-set KKT system in collapsed chain coordinates ``w = P y`` so
    every step along a mandatory hold chain (or binding zero-trade ``LIMIT_UP``/``LIMIT_DOWN``
    pair) receives the EXACT SAME FP64 bit pattern ``y_c`` (guaranteeing literal ``0.0`` ULP
    halt trades in BOTH FP64 and FP32!) and runs Nocedal-Wright primal blocking line search
    when an inactive inequality activates during polish.
    """
    h_len, n_assets = x_init_bi.shape
    hn = h_len * n_assets
    device = Q_bi.device
    x_cur = x_init_bi.clone()
    has_tail = (tl_bi is not None) and (th_bi is not None) and (h_len > 1)
    hold_eq_m = ((tl_bi == 0.0) & (th_bi == 0.0)) if has_tail else None

    def _eval_kkt(x_hn: Tensor) -> float:
        return float(
            _certify_ow_qp_kkt_independent_per_batch(
                Q_bi.unsqueeze(0),
                r_bi.unsqueeze(0),
                lo_bi.unsqueeze(0),
                hi_bi.unsqueeze(0),
                x_hn.unsqueeze(0),
                market_neutral=market_neutral,
                gross_cap=gross_cap,
                trade_lo_tail=(tl_bi.unsqueeze(0) if tl_bi is not None else None),
                trade_hi_tail=(th_bi.unsqueeze(0) if th_bi is not None else None),
            )[0]
        )

    def _eval_pv(x_hn: Tensor) -> float:
        pv = float((torch.clamp(x_hn - hi_bi, min=0.0) + torch.clamp(lo_bi - x_hn, min=0.0)).amax())
        pv = max(pv, float(torch.clamp(x_hn.abs().sum(dim=-1) - float(gross_cap), min=0.0).amax()))
        if market_neutral:
            pv = max(pv, float(x_hn.sum(dim=-1).abs().amax()))
        if has_tail:
            if tl_bi is None or th_bi is None:
                raise RuntimeError("Tail bounds tl_bi/th_bi unexpectedly None")
            du_c = x_hn[1:] - x_hn[:-1]
            pv = max(
                pv,
                float(
                    (torch.clamp(du_c - th_bi, min=0.0) + torch.clamp(tl_bi - du_c, min=0.0)).amax()
                ),
            )
        return pv

    def _snap_mandatory_holds_exact(x_hn: Tensor) -> Tensor:
        if not has_tail:
            return x_hn
        if tl_bi is None or th_bi is None:
            raise RuntimeError("Tail bounds tl_bi/th_bi unexpectedly None")
        out_hn = x_hn.clone()
        if hold_eq_m is not None and bool(hold_eq_m.any()):
            h_cpu = hold_eq_m.detach().cpu().tolist()
            for n_i in range(n_assets):
                st_h = 0
                while st_h < h_len:
                    en_h = st_h
                    while en_h < h_len - 1 and bool(h_cpu[en_h][n_i]):
                        en_h += 1
                    if en_h > st_h:
                        span_v = float(
                            out_hn[st_h : en_h + 1, n_i].amax()
                            - out_hn[st_h : en_h + 1, n_i].amin()
                        )
                        if span_v <= 1e-11:
                            # Anchor to locked h=0 value if step 0 is locked, else chain mean
                            if st_h == 0 and float(hi_bi[0, n_i]) <= float(lo_bi[0, n_i]):
                                c_val = out_hn[0, n_i].clone()
                            else:
                                lo_c = float(lo_bi[st_h : en_h + 1, n_i].amax())
                                hi_c = float(hi_bi[st_h : en_h + 1, n_i].amin())
                                c_val = torch.clamp(
                                    out_hn[st_h : en_h + 1, n_i].mean(), min=lo_c, max=hi_c
                                )
                            out_hn[st_h : en_h + 1, n_i] = c_val
                    st_h = en_h + 1
        # Snap 1-ULP binding LIMIT_UP (th==0) / LIMIT_DOWN (tl==0) trades to exact 0.0
        for h_i in range(1, h_len):
            for n_i in range(n_assets):
                lo_u = float(tl_bi[h_i - 1, n_i])
                hi_u = float(th_bi[h_i - 1, n_i])
                du_i = float(out_hn[h_i, n_i] - out_hn[h_i - 1, n_i])
                if hi_u == 0.0 and lo_u < 0.0 and 0.0 < du_i <= 1e-11:
                    out_hn[h_i, n_i] = out_hn[h_i - 1, n_i]
                elif lo_u == 0.0 and hi_u > 0.0 and -1e-11 <= du_i < 0.0:
                    out_hn[h_i, n_i] = out_hn[h_i - 1, n_i]
        return out_hn

    cur_kkt = _eval_kkt(x_cur)
    cur_pv = _eval_pv(x_cur)

    for _round in range(max_rounds):
        if cur_kkt <= 1e-14 * r_scale_bi and cur_pv <= 1e-14:
            break
        free_idx, act_idx, locked_m, at_lo_m, at_hi_m, C_f, _C_a, b_f = _extract_qp_active_system(
            Q_bi,
            r_bi,
            lo_bi,
            hi_bi,
            x_cur,
            market_neutral=market_neutral,
            gross_cap=gross_cap,
            trade_lo_b=tl_bi,
            trade_hi_b=th_bi,
        )
        n_free = int(free_idx.numel())
        x_cand = x_cur.reshape(hn).clone()
        lo_flat_bi = lo_bi.reshape(hn)
        hi_flat_bi = hi_bi.reshape(hn)
        x_cand = torch.where(locked_m | at_lo_m, lo_flat_bi, x_cand)
        x_cand = torch.where(at_hi_m, hi_flat_bi, x_cand)
        if act_idx.numel() > 0:
            zero_g = (~(locked_m | at_lo_m | at_hi_m)) & torch.isin(
                torch.arange(hn, device=device, dtype=torch.long), act_idx
            )
            x_cand = torch.where(zero_g, torch.zeros_like(x_cand), x_cand)

        if n_free > 0:
            # Build zero-trade collapsed chain map over free coordinates (mandatory holds AND
            # active zero-bound LIMIT_UP / LIMIT_DOWN equalities!)
            free_list = [int(i) for i in free_idx.detach().cpu().tolist()]
            free_pos = {fi: pos for pos, fi in enumerate(free_list)}
            parent_uf = list(range(n_free))

            def _uf_find(a: int, _p: list[int] = parent_uf) -> int:
                while _p[a] != a:
                    _p[a] = _p[_p[a]]
                    a = _p[a]
                return a

            def _uf_union(a: int, b_i: int, _p: list[int] = parent_uf) -> None:
                ra, rb = _uf_find(a, _p), _uf_find(b_i, _p)
                if ra != rb:
                    _p[rb] = ra

            if has_tail:
                if tl_bi is None or th_bi is None:
                    raise RuntimeError("Tail bounds tl_bi/th_bi unexpectedly None")
                for h_i in range(1, h_len):
                    for n_i in range(n_assets):
                        idx_p = (h_i - 1) * n_assets + n_i
                        idx_c = h_i * n_assets + n_i
                        if idx_p not in free_pos or idx_c not in free_pos:
                            continue
                        lo_u = float(tl_bi[h_i - 1, n_i])
                        hi_u = float(th_bi[h_i - 1, n_i])
                        du_now = float(x_cur[h_i, n_i] - x_cur[h_i - 1, n_i])
                        is_zero_eq = (
                            (lo_u == 0.0 and hi_u == 0.0)
                            or (hi_u == 0.0 and du_now >= -1e-9)
                            or (lo_u == 0.0 and du_now <= 1e-9)
                        )
                        if is_zero_eq:
                            # Verify equality row is actually active in C_f (or mandatory halt)
                            if lo_u == 0.0 and hi_u == 0.0:
                                _uf_union(free_pos[idx_p], free_pos[idx_c])
                            elif C_f.shape[0] > 0:
                                # Check if w_c - w_p == 0 is in row span of C_f
                                e_row = torch.zeros(n_free, device=device, dtype=torch.float64)
                                e_row[free_pos[idx_c]] = 1.0
                                e_row[free_pos[idx_p]] = -1.0
                                coef = torch.linalg.lstsq(C_f.T, e_row).solution
                                if float((C_f.T @ coef - e_row).abs().amax()) <= 1e-10:
                                    _uf_union(free_pos[idx_p], free_pos[idx_c])

            roots: dict[int, int] = {}
            for pos in range(n_free):
                rt = _uf_find(pos)
                if rt not in roots:
                    roots[rt] = len(roots)
            n_red = len(roots)
            P_free = torch.zeros((n_free, n_red), device=device, dtype=torch.float64)
            for pos in range(n_free):
                P_free[pos, roots[_uf_find(pos)]] = 1.0

            Q_ff = Q_bi.index_select(0, free_idx).index_select(1, free_idx)
            rhs_f = r_bi.index_select(0, free_idx)
            if act_idx.numel() > 0:
                Q_fa = Q_bi.index_select(0, free_idx).index_select(1, act_idx)
                rhs_f = rhs_f - Q_fa @ x_cand.index_select(0, act_idx)

            Q_red = P_free.T @ Q_ff @ P_free
            rhs_red = P_free.T @ rhs_f
            m_eq = int(C_f.shape[0])
            if m_eq > 0:
                C_red_raw = C_f @ P_free
                # Drop rows that collapsed to 0 identically under P_free!
                nz_rows = C_red_raw.abs().amax(dim=-1) > 1e-13
                if bool(nz_rows.any()):
                    C_red_nz = C_red_raw[nz_rows]
                    b_red_nz = b_f[nz_rows]
                    C_red, _ca_unused, b_red_sel = _select_independent_rows_fp64(
                        C_red_nz, None, b_red_nz
                    )
                    if b_red_sel is None:
                        raise RuntimeError("b_red_sel unexpectedly None")
                    b_red = b_red_sel
                    m_red = int(C_red.shape[0])
                else:
                    C_red = torch.zeros((0, n_red), device=device, dtype=torch.float64)
                    b_red = torch.zeros((0,), device=device, dtype=torch.float64)
                    m_red = 0
            else:
                C_red = torch.zeros((0, n_red), device=device, dtype=torch.float64)
                b_red = torch.zeros((0,), device=device, dtype=torch.float64)
                m_red = 0

            try:
                if m_red == 0:
                    y_sol = torch.linalg.solve(Q_red, rhs_red)
                else:
                    kkt_mat = torch.zeros(
                        (n_red + m_red, n_red + m_red), device=device, dtype=torch.float64
                    )
                    kkt_mat[:n_red, :n_red] = Q_red
                    kkt_mat[:n_red, n_red:] = C_red.T
                    kkt_mat[n_red:, :n_red] = C_red
                    rhs_kkt = torch.cat([rhs_red, b_red], dim=0)
                    y_sol = torch.linalg.solve(kkt_mat, rhs_kkt)[:n_red]
            except RuntimeError:
                break
            if not torch.isfinite(y_sol).all():
                break
            # Exact bit-identical broadcast to every step in each collapsed chain!
            sol_f = P_free @ y_sol
            x_cand[free_idx] = sol_f

        x_cand_hn = x_cand.reshape(h_len, n_assets)
        pv_cand = _eval_pv(x_cand_hn)
        if pv_cand <= 1e-13:
            cand_kkt = _eval_kkt(x_cand_hn)
            if cand_kkt < cur_kkt - 1e-15 or pv_cand < cur_pv - 1e-14:
                x_cur = x_cand_hn
                cur_kkt = cand_kkt
                cur_pv = pv_cand
                continue
            # Even at tied KKT, adopt bit-exact collapsed iterate if hold trades improved!
            if hold_eq_m is not None and bool(hold_eq_m.any()) and cand_kkt <= cur_kkt + 1e-14:
                du_old = (x_cur[1:] - x_cur[:-1]).abs()[hold_eq_m].amax()
                du_new = (x_cand_hn[1:] - x_cand_hn[:-1]).abs()[hold_eq_m].amax()
                if float(du_new) < float(du_old):
                    x_cur = x_cand_hn
                    cur_kkt = cand_kkt
                    cur_pv = pv_cand
            break

        # Nocedal-Wright primal blocking line search to the first violated inequality constraint!
        d_hn = x_cand_hn - x_cur
        if float(d_hn.abs().amax()) <= 1e-15:
            break
        alpha_step = 1.0
        for h_i in range(h_len):
            for n_i in range(n_assets):
                dv = float(d_hn[h_i, n_i])
                xv = float(x_cur[h_i, n_i])
                if dv > 1e-15 and xv + dv > float(hi_bi[h_i, n_i]):
                    alpha_step = min(alpha_step, max(0.0, (float(hi_bi[h_i, n_i]) - xv) / dv))
                elif dv < -1e-15 and xv + dv < float(lo_bi[h_i, n_i]):
                    alpha_step = min(alpha_step, max(0.0, (float(lo_bi[h_i, n_i]) - xv) / dv))
        if has_tail:
            if tl_bi is None or th_bi is None:
                raise RuntimeError("Tail bounds tl_bi/th_bi unexpectedly None")
            du_cur = x_cur[1:] - x_cur[:-1]
            du_dir = d_hn[1:] - d_hn[:-1]
            for h_i in range(h_len - 1):
                for n_i in range(n_assets):
                    ddv = float(du_dir[h_i, n_i])
                    uxv = float(du_cur[h_i, n_i])
                    if ddv > 1e-15 and uxv + ddv > float(th_bi[h_i, n_i]):
                        alpha_step = min(alpha_step, max(0.0, (float(th_bi[h_i, n_i]) - uxv) / ddv))
                    elif ddv < -1e-15 and uxv + ddv < float(tl_bi[h_i, n_i]):
                        alpha_step = min(alpha_step, max(0.0, (float(tl_bi[h_i, n_i]) - uxv) / ddv))
        # Bisect gross-cap blocking if linear step still exceeds gross_cap
        if alpha_step > 1e-12:
            x_try = x_cur + alpha_step * d_hn
            if (
                float(torch.clamp(x_try.abs().sum(dim=-1) - float(gross_cap), min=0.0).amax())
                > 1e-13
            ):
                lo_a, hi_a = 0.0, alpha_step
                for _ in range(48):
                    mid_a = 0.5 * (lo_a + hi_a)
                    xm = x_cur + mid_a * d_hn
                    if (
                        float(torch.clamp(xm.abs().sum(dim=-1) - float(gross_cap), min=0.0).amax())
                        > 0.0
                    ):
                        hi_a = mid_a
                    else:
                        lo_a = mid_a
                alpha_step = lo_a
        if alpha_step <= 1e-12:
            break
        x_step = x_cur + alpha_step * d_hn
        kkt_step = _eval_kkt(x_step)
        pv_step = _eval_pv(x_step)
        if pv_step <= max(cur_pv, 1e-13) + 1e-13:
            x_cur = x_step
            cur_kkt = kkt_step
            cur_pv = pv_step
        else:
            break

    # Final bit-exact snap on mandatory hold chains when already within 1e-11
    x_snapped = _snap_mandatory_holds_exact(x_cur)
    if _eval_pv(x_snapped) <= 1e-13 and _eval_kkt(x_snapped) <= cur_kkt + 1e-13:
        x_cur = x_snapped
    return x_cur


def _extract_qp_active_system(
    Q_b: Tensor,  # [HN, HN]
    r_b: Tensor,  # [HN]
    lo_b: Tensor,  # [H, N]
    hi_b: Tensor,  # [H, N]
    x_b: Tensor,  # [H, N]
    *,
    market_neutral: bool,
    gross_cap: float,
    trade_lo_b: Tensor | None = None,  # [H-1, N] or None
    trade_hi_b: Tensor | None = None,  # [H-1, N] or None
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Identify active bounds via FULL KKT Lagrangian multipliers & include inter-step equalities.

    Closes ``P1-B5-15``:
    - Saves active inter-step trade/halt equality rows (``w_h - w_{h-1} == u_bound``) into
      ``(C_f, C_a, b_f)``.
    - Uses exact equality ``hi_b <= lo_b`` for locks and verifies strict complementary slackness
      at coordinate scale (so interior ``w = 2^-34`` with ``g = 0`` stays strictly FREE!).
    """
    h_len, n_assets = x_b.shape
    hn = h_len * n_assets
    device = x_b.device
    x_flat = x_b.reshape(hn)
    g_flat = Q_b @ x_flat - r_b
    g_scale = max(1.0, float(g_flat.abs().amax()), float(r_b.abs().amax()))

    locked_hn = hi_b <= lo_b
    lo_band = 1e-13 * torch.maximum(lo_b.abs(), torch.ones_like(lo_b))
    hi_band = 1e-13 * torch.maximum(hi_b.abs(), torch.ones_like(hi_b))
    cand_lo_hn = (~locked_hn) & (x_b <= lo_b + lo_band)
    cand_hi_hn = (~locked_hn) & (x_b >= hi_b - hi_band)
    gross_h = x_b.abs().sum(dim=-1)  # [H]
    gross_bind_h = gross_h >= (float(gross_cap) - 1e-12 * max(1.0, float(gross_cap)))
    at_zero_gross_hn = (
        gross_bind_h.unsqueeze(-1) & (~(locked_hn | cand_lo_hn | cand_hi_hn)) & (x_b.abs() <= 1e-13)
    )

    # Build ALL candidate full-space equality rows A_eq x = rhs_eq (neutrality, gross, trade/halt)
    eq_rows_full: list[Tensor] = []
    eq_rhs_full: list[Tensor] = []
    eq_sign_kind: list[int] = []  # 0 = equality (free sign), +1 = upper ineq, -1 = lower ineq

    for h_idx in range(h_len):
        base = h_idx * n_assets
        if market_neutral:
            row = torch.zeros(hn, device=device, dtype=torch.float64)
            row[base : base + n_assets] = 1.0
            eq_rows_full.append(row)
            eq_rhs_full.append(torch.zeros((), device=device, dtype=torch.float64))
            eq_sign_kind.append(0)
        if bool(gross_bind_h[h_idx]):
            row = torch.zeros(hn, device=device, dtype=torch.float64)
            s_h = torch.sign(x_b[h_idx])
            # Exact directional subgradient of |w_i| at w_i == 0 on one-sided boxes
            # (lo_i >= 0 -> feasible perturbation +dw_i has d|w_i|/dw_i = +1; hi_i <= 0 -> -1!)
            s_h = torch.where((x_b[h_idx] == 0.0) & (lo_b[h_idx] >= 0.0), torch.ones_like(s_h), s_h)
            s_h = torch.where(
                (x_b[h_idx] == 0.0) & (hi_b[h_idx] <= 0.0), -torch.ones_like(s_h), s_h
            )
            row[base : base + n_assets] = s_h
            eq_rows_full.append(row)
            eq_rhs_full.append(torch.tensor(float(gross_cap), device=device, dtype=torch.float64))
            eq_sign_kind.append(+1)

    if trade_lo_b is not None and trade_hi_b is not None and h_len > 1:
        for h_idx in range(1, h_len):
            for n_idx in range(n_assets):
                lo_u = float(trade_lo_b[h_idx - 1, n_idx])
                hi_u = float(trade_hi_b[h_idx - 1, n_idx])
                diff_u = float(x_b[h_idx, n_idx] - x_b[h_idx - 1, n_idx])
                idx_prev = (h_idx - 1) * n_assets + n_idx
                idx_curr = h_idx * n_assets + n_idx
                if hi_u <= lo_u:
                    row = torch.zeros(hn, device=device, dtype=torch.float64)
                    row[idx_curr] = 1.0
                    row[idx_prev] = -1.0
                    eq_rows_full.append(row)
                    eq_rhs_full.append(torch.tensor(lo_u, device=device, dtype=torch.float64))
                    eq_sign_kind.append(0)
                elif hi_u < 1e8 and diff_u >= hi_u - 1e-11 * max(1.0, abs(hi_u)):
                    row = torch.zeros(hn, device=device, dtype=torch.float64)
                    row[idx_curr] = 1.0
                    row[idx_prev] = -1.0
                    eq_rows_full.append(row)
                    eq_rhs_full.append(torch.tensor(hi_u, device=device, dtype=torch.float64))
                    eq_sign_kind.append(+1)
                elif lo_u > -1e8 and diff_u <= lo_u + 1e-11 * max(1.0, abs(lo_u)):
                    row = torch.zeros(hn, device=device, dtype=torch.float64)
                    row[idx_curr] = 1.0
                    row[idx_prev] = -1.0
                    eq_rows_full.append(row)
                    eq_rhs_full.append(torch.tensor(lo_u, device=device, dtype=torch.float64))
                    eq_sign_kind.append(-1)

    # Full-Lagrangian active-set refinement: verify strict complementary slackness at coord scale!
    at_lo_hn = cand_lo_hn.clone()
    at_hi_hn = cand_hi_hn.clone()
    active_eq_mask = [True] * len(eq_rows_full)

    for _ in range(4):
        act_mask_cur = (locked_hn | at_lo_hn | at_hi_hn | at_zero_gross_hn).reshape(hn)
        free_cur = torch.nonzero(~act_mask_cur, as_tuple=False).reshape(-1)
        kept_eq_idx = [i for i, keep in enumerate(active_eq_mask) if keep]
        if kept_eq_idx and free_cur.numel() > 0:
            A_full = torch.stack([eq_rows_full[i] for i in kept_eq_idx], dim=0)  # [M, HN]
            A_f = A_full.index_select(1, free_cur)  # [M, n_free]
            nu_sol = torch.linalg.lstsq(A_f.T, -g_flat.index_select(0, free_cur)).solution
            g_lag = g_flat + A_full.T @ nu_sol
            dropped_any = False
            for loc_k, orig_i in enumerate(kept_eq_idx):
                kind = eq_sign_kind[orig_i]
                nv = float(nu_sol[loc_k])
                if kind == +1 and nv < -1e-9 * g_scale:
                    active_eq_mask[orig_i] = False
                    dropped_any = True
                elif kind == -1 and nv > 1e-9 * g_scale:
                    active_eq_mask[orig_i] = False
                    dropped_any = True
        else:
            g_lag = g_flat.clone()
            dropped_any = False

        g_lag_hn = g_lag.reshape(h_len, n_assets).clone()
        act_2d_cur = act_mask_cur.reshape(h_len, n_assets)
        # Solve exact hold-chain multipliers on ANY hold chain whose steps are ALL pinned
        # (including mixed portfolios where some assets are free while a halted asset is pinned!)
        if trade_lo_b is not None and trade_hi_b is not None and h_len > 1:
            hold_m = (trade_lo_b == 0.0) & (trade_hi_b == 0.0)
            if bool(hold_m.any()):
                h_cpu = hold_m.detach().cpu().tolist()
                for n_i in range(n_assets):
                    st_h = 0
                    while st_h < h_len:
                        en_h = st_h
                        while en_h < h_len - 1 and bool(h_cpu[en_h][n_i]):
                            en_h += 1
                        if en_h > st_h and bool(act_2d_cur[st_h : en_h + 1, n_i].all()):
                            g_lag_hn[st_h : en_h + 1, n_i] = g_lag_hn[st_h : en_h + 1, n_i].mean()
                        st_h = en_h + 1
        if market_neutral:
            for h_i in range(h_len):
                if bool(act_2d_cur[h_i].all()):
                    lo_h = cand_lo_hn[h_i] & (~locked_hn[h_i])
                    hi_h = cand_hi_hn[h_i] & (~locked_hn[h_i])
                    lb_nu = (
                        float((-g_lag_hn[h_i][lo_h]).amax()) if bool(lo_h.any()) else float("-inf")
                    )
                    ub_nu = (
                        float((-g_lag_hn[h_i][hi_h]).amin()) if bool(hi_h.any()) else float("inf")
                    )
                    if math.isfinite(lb_nu) and math.isfinite(ub_nu):
                        nu_h = 0.5 * (lb_nu + ub_nu)
                    elif math.isfinite(lb_nu):
                        nu_h = lb_nu
                    elif math.isfinite(ub_nu):
                        nu_h = ub_nu
                    else:
                        nu_h = 0.0
                    g_lag_hn[h_i] = g_lag_hn[h_i] + nu_h
        # Strict complementary slackness: only pin to bound when dual multiplier strictly pushes
        # into the bound (or exact boundary with non-opposing multiplier)!
        new_at_lo = cand_lo_hn & (
            (g_lag_hn > 1e-12 * g_scale) | ((x_b <= lo_b) & (g_lag_hn >= 0.0))
        )
        new_at_hi = cand_hi_hn & (
            (g_lag_hn < -1e-12 * g_scale) | ((x_b >= hi_b) & (g_lag_hn <= 0.0))
        )
        if (
            not dropped_any
            and bool(torch.equal(new_at_lo, at_lo_hn))
            and bool(torch.equal(new_at_hi, at_hi_hn))
        ):
            break
        at_lo_hn = new_at_lo
        at_hi_hn = new_at_hi

    active_mask = (locked_hn | at_lo_hn | at_hi_hn | at_zero_gross_hn).reshape(hn)
    free_idx = torch.nonzero(~active_mask, as_tuple=False).reshape(-1)
    act_idx = torch.nonzero(active_mask, as_tuple=False).reshape(-1)
    n_free = int(free_idx.numel())
    n_act = int(act_idx.numel())

    C_f_rows: list[Tensor] = []
    C_a_rows: list[Tensor] = []
    b_rows: list[Tensor] = []
    for orig_i, keep in enumerate(active_eq_mask):
        if not keep:
            continue
        row = eq_rows_full[orig_i]
        row_f = (
            row.index_select(0, free_idx)
            if n_free > 0
            else torch.zeros(0, device=device, dtype=torch.float64)
        )
        if n_free == 0 or float(row_f.abs().amax()) <= 1e-13:
            continue
        row_a = (
            row.index_select(0, act_idx)
            if n_act > 0
            else torch.zeros(0, device=device, dtype=torch.float64)
        )
        rhs_val = eq_rhs_full[orig_i] - (
            torch.dot(row_a, x_flat.index_select(0, act_idx))
            if n_act > 0
            else torch.zeros((), device=device, dtype=torch.float64)
        )
        C_f_rows.append(row_f)
        C_a_rows.append(row_a)
        b_rows.append(rhs_val)

    if C_f_rows:
        C_f = torch.stack(C_f_rows, dim=0)
        C_a = torch.stack(C_a_rows, dim=0)
        b_f = torch.stack(b_rows, dim=0)
        C_f, C_a_sel, b_f_sel = _select_independent_rows_fp64(C_f, C_a, b_f)
        if C_a_sel is None or b_f_sel is None:
            raise RuntimeError("C_a_sel / b_f_sel unexpectedly None")
        C_a, b_f = C_a_sel, b_f_sel
    else:
        C_f = torch.zeros((0, n_free), device=device, dtype=torch.float64)
        C_a = torch.zeros((0, n_act), device=device, dtype=torch.float64)
        b_f = torch.zeros((0,), device=device, dtype=torch.float64)

    return (
        free_idx,
        act_idx,
        locked_hn.reshape(hn),
        at_lo_hn.reshape(hn),
        at_hi_hn.reshape(hn),
        C_f,
        C_a,
        b_f,
    )


def _certify_ow_qp_kkt_independent_per_batch(
    Q_d: Tensor,  # [B, HN, HN]
    r_d: Tensor,  # [B, HN]
    lo_d: Tensor,  # [B, H, N]
    hi_d: Tensor,  # [B, H, N]
    x_bhn: Tensor,  # [B, H, N]
    *,
    market_neutral: bool,
    gross_cap: float,
    trade_lo_tail: Tensor | None,
    trade_hi_tail: Tensor | None,
) -> Tensor:
    """Independent per-batch primal-dual KKT stationarity certificate (NEW-P1-1 & P1-B5-15).

    NEVER trusts an approximate projector alone: verifies raw primal feasibility AND solves
    exact dual optimality on the active/collapsed-chain system independently per batch item!
    """
    b, h_len, n_assets = x_bhn.shape
    hn = h_len * n_assets
    device = x_bhn.device
    kkt_per_b = torch.zeros((b,), device=device, dtype=torch.float64)
    for bi in range(b):
        x_bi = x_bhn[bi]
        x_flat = x_bi.reshape(hn)
        g_flat = Q_d[bi] @ x_flat - r_d[bi]
        tl_bi = trade_lo_tail[bi] if trade_lo_tail is not None else None
        th_bi = trade_hi_tail[bi] if trade_hi_tail is not None else None

        # 1. Exact raw primal feasibility residuals
        primal_v = float(
            (torch.clamp(x_bi - hi_d[bi], min=0.0) + torch.clamp(lo_d[bi] - x_bi, min=0.0)).amax()
        )
        primal_v = max(
            primal_v,
            float(torch.clamp(x_bi.abs().sum(dim=-1) - float(gross_cap), min=0.0).amax()),
        )
        if market_neutral:
            primal_v = max(primal_v, float(x_bi.sum(dim=-1).abs().amax()))
        if tl_bi is not None and th_bi is not None and h_len > 1:
            du = x_bi[1:] - x_bi[:-1]
            tr_v = float(
                (torch.clamp(du - th_bi, min=0.0) + torch.clamp(tl_bi - du, min=0.0)).amax()
            )
            primal_v = max(primal_v, tr_v)

        # 2. Exact independent Lagrangian stationarity & dual-sign residual on original QP
        free_idx, act_idx, locked_m, at_lo_m, at_hi_m, C_f, C_a, _b_f = _extract_qp_active_system(
            Q_d[bi],
            r_d[bi],
            lo_d[bi],
            hi_d[bi],
            x_bi,
            market_neutral=market_neutral,
            gross_cap=gross_cap,
            trade_lo_b=tl_bi,
            trade_hi_b=th_bi,
        )
        n_free = int(free_idx.numel())
        m_eq = int(C_f.shape[0])
        if n_free > 0:
            g_f = g_flat.index_select(0, free_idx)
            if m_eq > 0:
                nu = torch.linalg.lstsq(C_f.T, -g_f).solution
                stat_f = float((g_f + C_f.T @ nu).abs().amax())
                g_act_lag = (
                    g_flat.index_select(0, act_idx) + C_a.T @ nu
                    if act_idx.numel() > 0
                    else torch.zeros(0, device=device, dtype=torch.float64)
                )
            else:
                stat_f = float(g_f.abs().amax())
                g_act_lag = (
                    g_flat.index_select(0, act_idx)
                    if act_idx.numel() > 0
                    else torch.zeros(0, device=device, dtype=torch.float64)
                )
        else:
            stat_f = 0.0
            g_act_lag = g_flat.index_select(0, act_idx) if act_idx.numel() > 0 else g_flat[:0]

        dual_v = 0.0
        if act_idx.numel() > 0:
            g_lag_full = torch.zeros(hn, device=device, dtype=torch.float64)
            g_lag_full[act_idx] = g_act_lag
            g_lag_hn = g_lag_full.reshape(h_len, n_assets).clone()
            act_hn = torch.zeros(hn, device=device, dtype=torch.bool)
            act_hn[act_idx] = True
            act_hn_2d = act_hn.reshape(h_len, n_assets)
            lo_only_2d = (at_lo_m & (~locked_m)).reshape(h_len, n_assets)
            hi_only_2d = (at_hi_m & (~locked_m)).reshape(h_len, n_assets)

            # Project pinned hold-chain gradients onto chain averages (exact hold multipliers!)
            if tl_bi is not None and th_bi is not None and h_len > 1:
                hold_m = (tl_bi == 0.0) & (th_bi == 0.0)
                if bool(hold_m.any()):
                    h_cpu = hold_m.detach().cpu().tolist()
                    for n_i in range(n_assets):
                        st_h = 0
                        while st_h < h_len:
                            en_h = st_h
                            while en_h < h_len - 1 and bool(h_cpu[en_h][n_i]):
                                en_h += 1
                            if en_h > st_h and bool(act_hn_2d[st_h : en_h + 1, n_i].all()):
                                g_lag_hn[st_h : en_h + 1, n_i] = g_lag_hn[
                                    st_h : en_h + 1, n_i
                                ].mean()
                            st_h = en_h + 1

            # Exact 1-D neutrality multiplier nu_h for any step where all assets are pinned!
            if market_neutral:
                for h_i in range(h_len):
                    if bool(act_hn_2d[h_i].all()):
                        lo_h = lo_only_2d[h_i]
                        hi_h = hi_only_2d[h_i]
                        lb_nu = (
                            float((-g_lag_hn[h_i][lo_h]).amax())
                            if bool(lo_h.any())
                            else float("-inf")
                        )
                        ub_nu = (
                            float((-g_lag_hn[h_i][hi_h]).amin())
                            if bool(hi_h.any())
                            else float("inf")
                        )
                        if math.isfinite(lb_nu) and math.isfinite(ub_nu):
                            nu_h = 0.5 * (lb_nu + ub_nu)
                        elif math.isfinite(lb_nu):
                            nu_h = lb_nu
                        elif math.isfinite(ub_nu):
                            nu_h = ub_nu
                        else:
                            nu_h = 0.0
                        g_lag_hn[h_i] = g_lag_hn[h_i] + nu_h

            if bool(lo_only_2d.any()):
                dual_v = max(dual_v, float(torch.clamp(-g_lag_hn[lo_only_2d], min=0.0).amax()))
            if bool(hi_only_2d.any()):
                dual_v = max(dual_v, float(torch.clamp(g_lag_hn[hi_only_2d], min=0.0).amax()))

        kkt_licq = max(primal_v, stat_f, dual_v)
        # Farkas-lemma exact active-cone dual stationarity verifier for LICQ-degenerate vertices
        # (e.g. binding gross_cap + binding LIMIT_UP simultaneously!): solves
        # min_{nu_ineq >= 0, nu_eq free} ||g_flat + A_act^T nu||_2^2 over ALL active constraints!
        if primal_v <= 1e-12 and max(stat_f, dual_v) > 1e-12:
            cone_rows: list[Tensor] = []
            cone_nonneg: list[bool] = []
            lo_b_bi = lo_d[bi]
            hi_b_bi = hi_d[bi]
            # Box & lock constraints
            for h_i in range(h_len):
                for n_i in range(n_assets):
                    idx_hn = h_i * n_assets + n_i
                    xv = float(x_bi[h_i, n_i])
                    lv = float(lo_b_bi[h_i, n_i])
                    hv = float(hi_b_bi[h_i, n_i])
                    if hv <= lv:
                        r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                        r_c[idx_hn] = 1.0
                        cone_rows.append(r_c)
                        cone_nonneg.append(False)
                    else:
                        if xv <= lv + 1e-11 * max(1.0, abs(lv)):
                            r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                            r_c[idx_hn] = -1.0  # -lam_lo with lam_lo >= 0
                            cone_rows.append(r_c)
                            cone_nonneg.append(True)
                        if xv >= hv - 1e-11 * max(1.0, abs(hv)):
                            r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                            r_c[idx_hn] = 1.0  # +lam_hi with lam_hi >= 0
                            cone_rows.append(r_c)
                            cone_nonneg.append(True)
            # Neutrality & gross cap
            for h_i in range(h_len):
                base_h = h_i * n_assets
                if market_neutral:
                    r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                    r_c[base_h : base_h + n_assets] = 1.0
                    cone_rows.append(r_c)
                    cone_nonneg.append(False)
                if float(x_bi[h_i].abs().sum()) >= float(gross_cap) - 1e-11 * max(
                    1.0, float(gross_cap)
                ):
                    r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                    s_h = torch.sign(x_bi[h_i])
                    s_h = torch.where(
                        (x_bi[h_i] == 0.0) & (lo_b_bi[h_i] >= 0.0), torch.ones_like(s_h), s_h
                    )
                    s_h = torch.where(
                        (x_bi[h_i] == 0.0) & (hi_b_bi[h_i] <= 0.0), -torch.ones_like(s_h), s_h
                    )
                    r_c[base_h : base_h + n_assets] = s_h
                    cone_rows.append(r_c)
                    cone_nonneg.append(True)
            # Active inter-step trade/halt constraints
            if tl_bi is not None and th_bi is not None and h_len > 1:
                for h_i in range(1, h_len):
                    for n_i in range(n_assets):
                        lo_u = float(tl_bi[h_i - 1, n_i])
                        hi_u = float(th_bi[h_i - 1, n_i])
                        du_i = float(x_bi[h_i, n_i] - x_bi[h_i - 1, n_i])
                        ip = (h_i - 1) * n_assets + n_i
                        ic = h_i * n_assets + n_i
                        if hi_u <= lo_u:
                            r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                            r_c[ic] = 1.0
                            r_c[ip] = -1.0
                            cone_rows.append(r_c)
                            cone_nonneg.append(False)
                        else:
                            if hi_u < 1e8 and du_i >= hi_u - 1e-11 * max(1.0, abs(hi_u)):
                                r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                                r_c[ic] = 1.0
                                r_c[ip] = -1.0
                                cone_rows.append(r_c)
                                cone_nonneg.append(True)
                            if lo_u > -1e8 and du_i <= lo_u + 1e-11 * max(1.0, abs(lo_u)):
                                r_c = torch.zeros(hn, device=device, dtype=torch.float64)
                                r_c[ic] = -1.0
                                r_c[ip] = 1.0
                                cone_rows.append(r_c)
                                cone_nonneg.append(True)
            if cone_rows:
                A_c = torch.stack(cone_rows, dim=0)  # [M_c, HN]
                nn_mask = torch.tensor(cone_nonneg, device=device, dtype=torch.bool)
                G_c = A_c @ A_c.T  # [M_c, M_c]
                b_c = A_c @ g_flat  # [M_c]
                l_lip = max(float(torch.linalg.eigvalsh(G_c)[-1]), 1e-12)
                step_c = 1.0 / l_lip
                nu_c = torch.zeros(len(cone_rows), device=device, dtype=torch.float64)
                y_c = nu_c.clone()
                t_c = 1.0
                for _ in range(300):
                    grad_c = G_c @ y_c + b_c
                    nu_next = y_c - step_c * grad_c
                    nu_next = torch.where(nn_mask, torch.clamp(nu_next, min=0.0), nu_next)
                    if float(torch.dot(y_c - nu_next, nu_next - nu_c)) > 0.0:
                        t_next = 1.0
                        y_c = nu_next
                    else:
                        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_c * t_c))
                        y_c = nu_next + ((t_c - 1.0) / t_next) * (nu_next - nu_c)
                    nu_c = nu_next
                    t_c = t_next
                cone_res = float((g_flat + A_c.T @ nu_c).abs().amax())
                kkt_licq = min(kkt_licq, max(primal_v, cone_res))

        kkt_per_b[bi] = kkt_licq
    return kkt_per_b


class _ImplicitBoxNeutralGrossQPFn(torch.autograd.Function):
    """Exact FP64 Hessian-metric constrained OW QP with active-set polish & implicit KKT backward.

    Solves ``min_{x in C} 0.5 x^T Q x - r^T x`` jointly across horizons ``h = 0..H-1``
    using zero-host-sync adaptive-restart FISTA + exact collapsed-chain projection +
    independent per-batch primal-dual KKT certification + overflow-free implicit backward.
    """

    @staticmethod
    def forward(
        ctx: Any,
        Q: Tensor,  # [B, HN, HN]
        r: Tensor,  # [B, HN]
        lo: Tensor,  # [B, H, N]
        hi: Tensor,  # [B, H, N]
        x_init: Tensor,  # [B, H, N]
        market_neutral: bool,
        gross_cap: float,
        strict_feasibility: bool,
        trade_lo_tail: Tensor | None,
        trade_hi_tail: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        Q_d = Q.detach().to(dtype=torch.float64)
        r_d = r.detach().to(dtype=torch.float64)
        lo_d = lo.detach().to(dtype=torch.float64)
        hi_d = hi.detach().to(dtype=torch.float64)
        b, h_len, n_assets = lo_d.shape
        hn = h_len * n_assets
        device = Q_d.device

        with torch.no_grad():
            eigs_q = torch.linalg.eigvalsh(Q_d)  # [B, HN]
            eig_max = eigs_q[:, -1].clamp(min=1e-12)  # [B]
            eig_min = eigs_q[:, 0].clamp(min=1e-12)  # [B]
            kappa_max = float((eig_max / eig_min).amax())
            step_alpha = (1.0 / eig_max).view(b, 1)  # [B, 1]
            r_scale = r_d.abs().amax(dim=-1).clamp(min=1.0)  # [B]
            res_scale = eig_max.clamp(min=1.0).view(b, 1)

            # Precompute hold-chain projection plan ONCE outside the loop (NEW-P2-2!)
            hold_plan: tuple[Tensor | None, Tensor, Tensor, bool, bool] | None = None
            has_any_tail_constraint = False
            lo_eff_qp = lo_d
            hi_eff_qp = hi_d
            if trade_lo_tail is not None and trade_hi_tail is not None and h_len > 1:
                hold_eq_mask = (trade_lo_tail == 0.0) & (trade_hi_tail == 0.0)
                has_hold_eq = bool(hold_eq_mask.any())
                has_ineq_trade = bool(
                    ((~hold_eq_mask) & ((trade_lo_tail > -1e8) | (trade_hi_tail < 1e8))).any()
                )
                has_any_tail_constraint = has_hold_eq or has_ineq_trade
                lo_eff_p = lo_d.clone()
                hi_eff_p = hi_d.clone()
                avg_mats_p: Tensor | None = None
                if has_hold_eq:
                    avg_list_p: list[Tensor] = []
                    for bi in range(b):
                        avg_b, lo_t, hi_t = _build_hold_chain_projection_mats(
                            hold_eq_mask[bi], lo_eff_p[bi], hi_eff_p[bi]
                        )
                        avg_list_p.append(avg_b)
                        lo_eff_p[bi] = lo_t
                        hi_eff_p[bi] = hi_t
                    avg_mats_p = torch.stack(avg_list_p, dim=0)
                lo_eff_qp = lo_eff_p
                hi_eff_qp = hi_eff_p
                max_box_g_p = float(
                    torch.maximum(lo_eff_p.abs(), hi_eff_p.abs()).sum(dim=-1).amax()
                )
                gross_cannot_bind_p = (not market_neutral) and (max_box_g_p <= float(gross_cap))
                hold_plan = (avg_mats_p, lo_eff_p, hi_eff_p, has_ineq_trade, gross_cannot_bind_p)

            def _proj(z_flat: Tensor, *, strict: bool = False) -> Tensor:
                return _project_ow_feasible_batch(
                    z_flat.reshape(b, h_len, n_assets),
                    lo_d,
                    hi_d,
                    market_neutral=market_neutral,
                    gross_cap=gross_cap,
                    strict_feasibility=strict,
                    trade_lo_tail=trade_lo_tail,
                    trade_hi_tail=trade_hi_tail,
                    precomputed_hold_plan=hold_plan,
                ).reshape(b, hn)

            if (
                has_any_tail_constraint
                and trade_lo_tail is not None
                and trade_hi_tail is not None
                and h_len > 1
            ):
                # P0-B5-6 & NEW-P1-1: Validate step-set feasibility ONCE when strict, then run
                # exact zero-host-sync over-relaxed 2-block ADMM (zero Dykstra lag!)
                if strict_feasibility:
                    _ = project_box_neutral_gross_exact(
                        x_init.detach().to(dtype=torch.float64).reshape(b * h_len, n_assets),
                        lo_eff_qp.reshape(b * h_len, n_assets),
                        hi_eff_qp.reshape(b * h_len, n_assets),
                        market_neutral=market_neutral,
                        target_sum=0.0,
                        gross_cap=gross_cap,
                        strict_feasibility=True,
                    )
                n_admm = min(800, max(350, int(math.ceil(60.0 * math.sqrt(max(kappa_max, 1.0))))))
                x_bhn = _solve_ow_qp_admm_nosync(
                    Q_d,
                    r_d,
                    lo_eff_qp,
                    hi_eff_qp,
                    market_neutral=market_neutral,
                    gross_cap=gross_cap,
                    trade_lo_tail=trade_lo_tail,
                    trade_hi_tail=trade_hi_tail,
                    x_init=x_init.detach().to(dtype=torch.float64).reshape(b, hn),
                    lam_min_b=eig_min,
                    lam_max_b=eig_max,
                    n_iters=n_admm,
                )
            else:
                x = _proj(
                    x_init.detach().to(dtype=torch.float64).reshape(b, hn),
                    strict=strict_feasibility,
                )
                y = x.clone()
                t_mom = torch.ones((b, 1), device=device, dtype=torch.float64)
                # NEW-P2-2: Strictly on-device FISTA loop (ZERO host syncs inside loop!); choose
                # iteration budget ONCE before the loop from condition number kappa_max!
                done_b = torch.zeros((b, 1), device=device, dtype=torch.bool)
                n_fista = min(240, max(32, int(math.ceil(20.0 * math.sqrt(max(kappa_max, 1.0))))))

                for it in range(n_fista):
                    g_y = torch.bmm(Q_d, y.unsqueeze(-1)).squeeze(-1) - r_d
                    x_cand_f = _proj(y - step_alpha * g_y, strict=False)
                    x_next = torch.where(done_b, x, x_cand_f)
                    dx = x_next - x
                    restart = ((y - x_next) * dx).sum(dim=-1, keepdim=True) > 0.0
                    t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_mom * t_mom))
                    beta = torch.where(restart, torch.zeros_like(t_mom), (t_mom - 1.0) / t_next)
                    t_mom = torch.where(
                        done_b, t_mom, torch.where(restart, torch.ones_like(t_mom), t_next)
                    )
                    y = torch.where(done_b, y, x_next + beta * dx)
                    x = x_next

                    if (it + 1) % 16 == 0:
                        g_x = torch.bmm(Q_d, x.unsqueeze(-1)).squeeze(-1) - r_d
                        x_pg = _proj(x - (1.0 / res_scale) * g_x, strict=False)
                        kkt_b = ((x - x_pg).abs() * res_scale).amax(dim=-1, keepdim=True)
                        done_b = done_b | (kkt_b <= (1e-13 * r_scale.view(b, 1)))
                x_bhn = x.reshape(b, h_len, n_assets).clone()

            # Exact collapsed-variable active-set KKT polish (bit-exact 0.0 hold-chain trades!)
            for bi in range(b):
                tl_bi = trade_lo_tail[bi] if trade_lo_tail is not None else None
                th_bi = trade_hi_tail[bi] if trade_hi_tail is not None else None
                x_bhn[bi] = _polish_ow_qp_collapsed_single(
                    Q_d[bi],
                    r_d[bi],
                    lo_eff_qp[bi],
                    hi_eff_qp[bi],
                    x_bhn[bi],
                    market_neutral=market_neutral,
                    gross_cap=gross_cap,
                    tl_bi=tl_bi,
                    th_bi=th_bi,
                    r_scale_bi=float(r_scale[bi]),
                )

            # Independent per-batch primal-dual KKT stationarity certificate (NEW-P1-1 & P1-B5-15)!
            kkt_per_b = _certify_ow_qp_kkt_independent_per_batch(
                Q_d,
                r_d,
                lo_d,
                hi_d,
                x_bhn,
                market_neutral=market_neutral,
                gross_cap=gross_cap,
                trade_lo_tail=trade_lo_tail,
                trade_hi_tail=trade_hi_tail,
            )
            kkt_res = kkt_per_b.amax()

        save_tl = (
            trade_lo_tail.detach()
            if trade_lo_tail is not None
            else torch.empty(0, device=device, dtype=torch.float64)
        )
        save_th = (
            trade_hi_tail.detach()
            if trade_hi_tail is not None
            else torch.empty(0, device=device, dtype=torch.float64)
        )
        ctx.save_for_backward(Q_d, r_d, lo_d, hi_d, x_bhn, save_tl, save_th, kkt_per_b, r_scale)
        ctx.has_trade_tails = (trade_lo_tail is not None) and (trade_hi_tail is not None)
        ctx.market_neutral = bool(market_neutral)
        ctx.gross_cap = float(gross_cap)
        ctx.mark_non_differentiable(kkt_res)
        return x_bhn, kkt_res

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        grad_x = grad_outputs[0]
        Q_d, r_d, lo_d, hi_d, x_bhn, save_tl, save_th, kkt_per_b, r_scale = ctx.saved_tensors
        b, h_len, n_assets = x_bhn.shape
        hn = h_len * n_assets
        device = x_bhn.device

        if grad_x is None:
            return (None,) * 10
        # P1-B5-15: Gate implicit backward PER BATCH ELEMENT (no large-scale peer dilution!)
        kkt_lim_b = torch.maximum(torch.full_like(r_scale, 1e-5), 1e-5 * r_scale)
        if not bool(torch.isfinite(kkt_per_b).all()) or bool((kkt_per_b > kkt_lim_b).any()):
            raise RuntimeError(
                f"OW_QP_KKT_UNCONVERGED: refusing implicit backward at per-batch KKT residual "
                f"{float(kkt_per_b.amax()):.3e} > {float(kkt_lim_b.amin()):.3e}"
            )
        gx64 = grad_x.to(device=device, dtype=torch.float64).reshape(b, hn)

        grad_Q = torch.zeros_like(Q_d)
        grad_r = torch.zeros_like(r_d)
        grad_lo = torch.zeros((b, hn), device=device, dtype=torch.float64)
        grad_hi = torch.zeros((b, hn), device=device, dtype=torch.float64)

        for bi in range(b):
            tl_bi = save_tl[bi] if ctx.has_trade_tails else None
            th_bi = save_th[bi] if ctx.has_trade_tails else None
            free_idx, act_idx, locked_m, at_lo_m, at_hi_m, C_f, C_a, _b_f = (
                _extract_qp_active_system(
                    Q_d[bi],
                    r_d[bi],
                    lo_d[bi],
                    hi_d[bi],
                    x_bhn[bi],
                    market_neutral=ctx.market_neutral,
                    gross_cap=ctx.gross_cap,
                    trade_lo_b=tl_bi,
                    trade_hi_b=th_bi,
                )
            )
            n_free = int(free_idx.numel())
            m_eq = int(C_f.shape[0])
            lam_full = torch.zeros(hn, device=device, dtype=torch.float64)
            eta = torch.zeros(m_eq, device=device, dtype=torch.float64)

            if n_free > 0:
                Q_ff = Q_d[bi].index_select(0, free_idx).index_select(1, free_idx)
                gx_f = gx64[bi].index_select(0, free_idx)
                if m_eq == 0:
                    lam_f = torch.linalg.solve(Q_ff, gx_f)
                else:
                    kkt_mat = torch.zeros(
                        (n_free + m_eq, n_free + m_eq), device=device, dtype=torch.float64
                    )
                    kkt_mat[:n_free, :n_free] = Q_ff
                    kkt_mat[:n_free, n_free:] = C_f.T
                    kkt_mat[n_free:, :n_free] = C_f
                    rhs_adj = torch.cat(
                        [gx_f, torch.zeros(m_eq, device=device, dtype=torch.float64)], dim=0
                    )
                    try:
                        sol_adj = torch.linalg.solve(kkt_mat, rhs_adj)
                    except RuntimeError:
                        sol_adj = torch.linalg.lstsq(kkt_mat, rhs_adj).solution
                    lam_f = sol_adj[:n_free]
                    eta = sol_adj[n_free:]
                lam_full[free_idx] = lam_f
            else:
                lam_f = torch.zeros(0, device=device, dtype=torch.float64)

            x_flat = x_bhn[bi].reshape(hn)
            grad_r[bi] = lam_full
            # P1-B5-15: Halve BEFORE adding so adjoint 1e308 at w=1 gives finite -1e308 (not -inf!)
            half_neg_lam = -0.5 * lam_full
            grad_Q[bi] = half_neg_lam.unsqueeze(-1) * x_flat.unsqueeze(-2) + x_flat.unsqueeze(
                -1
            ) * half_neg_lam.unsqueeze(-2)

            if act_idx.numel() > 0:
                adj_a = gx64[bi].index_select(0, act_idx).clone()
                if n_free > 0:
                    Q_af = Q_d[bi].index_select(0, act_idx).index_select(1, free_idx)
                    adj_a = adj_a - Q_af @ lam_f
                if m_eq > 0:
                    adj_a = adj_a - C_a.T @ eta
                adj_full = torch.zeros(hn, device=device, dtype=torch.float64)
                adj_full[act_idx] = adj_a
                grad_lo[bi] = torch.where(
                    at_lo_m,
                    adj_full,
                    torch.where(locked_m, 0.5 * adj_full, torch.zeros_like(adj_full)),
                )
                grad_hi[bi] = torch.where(
                    at_hi_m,
                    adj_full,
                    torch.where(locked_m, 0.5 * adj_full, torch.zeros_like(adj_full)),
                )

        return (
            grad_Q,
            grad_r,
            grad_lo.reshape(b, h_len, n_assets),
            grad_hi.reshape(b, h_len, n_assets),
            None,
            None,
            None,
            None,
            None,
            None,
        )


@dataclass(frozen=True)
class MultiHorizonOWConfig:
    """Configuration for ``DifferentiableMultiHorizonOWScheduler``."""

    lambda_risk: float = 1.0
    enforce_neutrality: bool = True
    long_only: bool = False
    max_weight: float = 0.25
    gross_cap: float = 1.0
    cross_resilience: float = 0.5
    ridge_eps: float = 1e-12
    residual_hidden_dim: int = 16
    apply_box_projection: bool = True
    conflict_policy: str = "raise"  # "raise" (fail-closed) or "hold_lawful"
    partition_gross_budgets: Mapping[int, float] | None = None
    seed: int = 150504
    enabled: bool = True

    def __post_init__(self) -> None:
        for _bname in ("enforce_neutrality", "long_only", "apply_box_projection", "enabled"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"MultiHorizonOWConfig.{_bname} must be strict bool, got {type(_bval).__name__}"
                )
        if assert_finite_fp64(self.lambda_risk, "lambda_risk") < 0.0:
            raise ValueError("lambda_risk must be >= 0")
        if assert_finite_fp64(self.max_weight, "max_weight") <= 0.0:
            raise ValueError("max_weight must be > 0")
        gc = assert_finite_fp64(self.gross_cap, "gross_cap")
        if gc <= 0.0:
            raise ValueError("gross_cap must be > 0")
        cr = assert_finite_fp64(self.cross_resilience, "cross_resilience")
        if not (0.0 <= cr < 1.0):
            raise ValueError(f"cross_resilience must lie in [0, 1), got {cr}")
        if assert_finite_fp64(self.ridge_eps, "ridge_eps") < 0.0:
            raise ValueError("ridge_eps must be >= 0")
        if self.residual_hidden_dim < 1:
            raise ValueError("residual_hidden_dim must be >= 1")
        if self.conflict_policy not in ("raise", "hold_lawful"):
            raise ValueError(
                f"conflict_policy must be 'raise' or 'hold_lawful', got {self.conflict_policy!r}"
            )
        if self.partition_gross_budgets is not None:
            tot_b = Fraction(0)
            for k_b, v_b in self.partition_gross_budgets.items():
                if isinstance(k_b, bool) or not isinstance(k_b, (int, np.integer)):
                    raise TypeError("partition_gross_budgets keys must be int partition codes")
                bv = assert_finite_fp64(v_b, f"partition_gross_budgets[{int(k_b)}]")
                if bv < 0.0:
                    raise ValueError("partition_gross_budgets entries must be >= 0")
                tot_b += Fraction(bv)
            if tot_b > Fraction(gc):
                raise ValueError("PARTITION_GROSS_BUDGETS_EXCEED_CAP")


@dataclass(frozen=True)
class MultiHorizonOWOutput:
    """Structured output of ``DifferentiableMultiHorizonOWScheduler``.

    Note (``P3-P1-4``): Emits continuous pre-rounding target weight schedules; integer
    exchange board-lot / min-sell compliance (e.g. CN 100-share buy lot) is certified at
    the downstream execution/order-validator boundary (``validate_ow_executable_quantities``).
    """

    weights: Tensor  # [B, H, N]
    trades: Tensor  # [B, H, N]
    unconstrained_weights: Tensor  # [B, H, N]
    ow_impact_trajectory: Tensor  # [B, H, N]
    expected_objective: Tensor  # [B] (assembled solver quadratic objective INCLUDING ridge_eps!)
    max_neutrality_residual: Tensor  # 0-D
    max_box_residual: Tensor  # 0-D
    max_gross_residual: Tensor  # 0-D
    kkt_stationarity_residual: Tensor  # 0-D
    economic_objective: Tensor | None = None  # [B] (P3-P2-1: unregularized economic objective)


def _helmert_orthonormal_basis_fp64(n_assets: int, device: torch.device) -> Tensor:
    """Exact Helmert orthonormal basis ``Z`` of ``1_N^perp`` (``Z^T Z = I_{N-1}, 1^T Z = 0``)."""
    if n_assets <= 1:
        return torch.zeros((n_assets, 0), device=device, dtype=torch.float64)
    m_dim = n_assets - 1
    z_mat = torch.zeros((n_assets, m_dim), device=device, dtype=torch.float64)
    for j in range(m_dim):
        m = j + 1
        inv_norm = 1.0 / math.sqrt(float(m * (m + 1)))
        z_mat[:m, j] = inv_norm
        z_mat[m, j] = -float(m) * inv_norm
    return z_mat


def estimate_qis_covariance_fp64(
    returns: Tensor,
    *,
    fm8_partition_id: Tensor | None = None,
    asset_vol: Tensor | None = None,
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    eig_floor: float = 1e-6,
    row_devolatilize: bool = False,
    demean: bool = False,
    check_finite: bool = True,
) -> Tensor:
    """Wire certified ``FE-3`` ``devolatilized_ledoit_wolf_qis_fp64`` for portfolio risk/OW.

    Defaults ``row_devolatilize=False, demean=False`` for exact parity with ``qis_covariance_fp64``;
    enable ``row_devolatilize=True`` with ``fm8_partition_id`` for multi-regime FM-8 isolation.
    """
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
        devolatilized_ledoit_wolf_qis_fp64,
    )

    return devolatilized_ledoit_wolf_qis_fp64(
        returns,
        fm8_partition_id=fm8_partition_id,
        asset_vol=asset_vol,
        valid_mask=valid_mask,
        era_tag=era_tag,
        row_devolatilize=row_devolatilize,
        eig_floor=eig_floor,
        demean=demean,
        check_finite=check_finite,
    )


def _factorize_psd_scaled_fp64(
    f_sym: Tensor,
) -> tuple[Tensor, int, bool, Tensor | None, Tensor | None]:
    """Diagonal-equilibrated PSD square root ``F_sym = (2^half_e * L_u)(2^half_e * L_u)^T``.

    Equilibrates by per-coordinate half-exponents ``d_e[k]`` before Cholesky/eigh so extreme
    multi-scale PSD matrices (e.g. ``F = diag(1e-320, 1e300)``) NEVER underflow small entries;
    every ``sqrt(F_kk)`` lies strictly inside normal FP64 ``[2^-537, 2^512]``.
    """
    device = f_sym.device
    k_fac = int(f_sym.shape[-1])
    if k_fac == 0:
        return torch.zeros((0, 0), device=device, dtype=torch.float64), 0, False, None, None
    f_scale = float(f_sym.abs().amax())
    if f_scale == 0.0:
        return (
            torch.zeros((k_fac, k_fac), device=device, dtype=torch.float64),
            0,
            False,
            None,
            None,
        )
    diag_f = torch.diagonal(f_sym)
    if bool((diag_f >= 0.0).all()):
        d_nz = diag_f > 0.0
        _, e_d = torch.frexp(torch.where(d_nz, diag_f, torch.ones_like(diag_f)))
        d_e = torch.where(
            d_nz,
            torch.div(e_d.to(torch.int64), 2, rounding_mode="floor"),
            torch.zeros((k_fac,), device=device, dtype=torch.int64),
        )
        f_eq = torch.ldexp(f_sym, -(d_e.unsqueeze(1) + d_e.unsqueeze(0)))
        if bool(torch.isfinite(f_eq).all()):
            cf_eq, inf_f = torch.linalg.cholesky_ex(f_eq)
            if (
                int(inf_f) == 0
                and bool(torch.isfinite(cf_eq).all())
                and float(torch.diagonal(cf_eq).abs().amin()) > 0.0
            ):
                return torch.ldexp(cf_eq, d_e.unsqueeze(1)), 0, True, None, None
            ev_f, q_f = torch.linalg.eigh(f_eq)
            ev_top = max(float(ev_f.amax()), 0.0) if ev_f.numel() > 0 else 0.0
            ev_tol = float(max(k_fac, 1)) * 16.0 * float(np.finfo(np.float64).eps) * ev_top
            s_f = torch.sqrt(torch.where(ev_f > ev_tol, ev_f, torch.zeros_like(ev_f)))
            lf_eq = q_f * s_f.unsqueeze(0)
            return torch.ldexp(lf_eq, d_e.unsqueeze(1)), 0, False, q_f, s_f
    _, e_f = math.frexp(f_scale)
    half_e_f = e_f // 2
    f_unit = torch.ldexp(f_sym, torch.tensor(-2 * half_e_f, device=device, dtype=torch.int64))
    cf_u, inf_f = torch.linalg.cholesky_ex(f_unit)
    if (
        int(inf_f) == 0
        and bool(torch.isfinite(cf_u).all())
        and float(torch.diagonal(cf_u).abs().amin()) > 0.0
    ):
        return cf_u, half_e_f, True, None, None
    ev_f, q_f = torch.linalg.eigh(f_unit)
    ev_top = max(float(ev_f.amax()), 0.0) if ev_f.numel() > 0 else 0.0
    ev_tol = float(max(k_fac, 1)) * 16.0 * float(np.finfo(np.float64).eps) * ev_top
    s_f = torch.sqrt(torch.where(ev_f > ev_tol, ev_f, torch.zeros_like(ev_f)))
    lf_unit = q_f * s_f.unsqueeze(0)
    return lf_unit, half_e_f, False, q_f, s_f


def _cholesky_dyadic_scaled_fp64(mat_sym: Tensor) -> tuple[Tensor, Tensor]:
    """Per-matrix overflow/underflow-safe FP64 Cholesky returning ``(L_unit, half_e)``.

    Computes an independent dyadic exponent over ``dim=(-2, -1)`` so multi-scale asset blocks
    (e.g. ``sigma = [1e200, 1e-200]``) NEVER cross-underflow (``P1-B5-14A``).
    """
    scale = mat_sym.abs().amax(dim=(-2, -1), keepdim=True)
    nz = scale > 0.0
    _, e_m = torch.frexp(torch.where(nz, scale, torch.ones_like(scale)))
    half_e = torch.div(e_m.to(torch.int64), 2, rounding_mode="floor")
    half_e = torch.where(nz, half_e, torch.zeros_like(half_e))
    m_unit = torch.ldexp(mat_sym, -2 * half_e)
    l_unit = torch.linalg.cholesky(m_unit)
    return l_unit, half_e


def _ow_whitened_dec_solve_rhs(
    cache: dict[str, Any],
    rhs_nh_dec: list[list[Decimal]],
) -> tuple[list[list[Decimal]], list[list[Decimal]], int]:
    """Solve cached ``_decimal`` Woodbury-KKT LU returning ``(w_hn, gamma_hk, max_cancel)``.

    Must be called inside an active ``decimal.localcontext`` matching ``cache['prec']``.
    """
    n_assets: int = cache["n_assets"]
    h_len: int = cache["h_len"]
    k_fac: int = cache["k_fac"]
    hk: int = cache["hk"]
    neut: bool = cache["neut"]
    Y_list: list[list[list[Decimal]]] = cache["Y_list"]
    B_dec: list[list[Decimal]] = cache["B_dec"]
    b_row_nz: list[list[int]] = cache["b_row_nz"]
    F_dec: list[list[Decimal]] = cache["F_dec"]
    f_row_nz: list[list[int]] = cache["f_row_nz"]
    lam_dec: Decimal = cache["lam_dec"]
    use_schur_neut: bool = cache["use_schur_neut"]

    max_cancel = 0
    prec = decimal.getcontext().prec
    w_floor = int(cache.get("w_floor", -345))
    g_floor = int(cache.get("g_floor", -345))
    # Anchor-shift RHS by row 0 only in Sterbenz same-sign constant-offset regime so tiny
    # entries (e.g. 1e-150 alongside ±1e10) are never swallowed into r0 (P1-B5-16D)!
    if neut and n_assets >= 2:
        r0 = rhs_nh_dec[0]
        shift_h: list[bool] = []
        for h in range(h_len):
            col_h = [rhs_nh_dec[n][h] for n in range(n_assets)]
            v0 = col_h[0]
            if not v0:
                shift_h.append(False)
                continue
            pos0 = v0 > _DEC_ZERO
            ok_s = True
            mn_d = abs(v0)
            mx_d = mn_d
            for dv in col_h[1:]:
                if (not dv) or ((dv > _DEC_ZERO) != pos0):
                    ok_s = False
                    break
                av = abs(dv)
                if av < mn_d:
                    mn_d = av
                elif av > mx_d:
                    mx_d = av
            shift_h.append(ok_s and (mn_d >= _DEC_HALF * mx_d))
        if any(shift_h):
            rhs_eff = [
                [rhs_nh_dec[n][h] - r0[h] if shift_h[h] else rhs_nh_dec[n][h] for h in range(h_len)]
                for n in range(n_assets)
            ]
        else:
            rhs_eff = rhs_nh_dec
    else:
        rhs_eff = rhs_nh_dec

    # u0[p][n] = (Y_n @ rhs_eff[n])[p]
    u0: list[list[Decimal]] = [[_DEC_ZERO] * n_assets for _ in range(h_len)]
    if h_len == 1:
        u0_0 = u0[0]
        for n in range(n_assets):
            rn0 = rhs_eff[n][0]
            if rn0:
                u0_0[n] = Y_list[n][0][0] * rn0
    else:
        for n in range(n_assets):
            Yn = Y_list[n]
            rn = rhs_eff[n]
            for p in range(h_len):
                Yn_p = Yn[p]
                s = _DEC_ZERO
                top_s = -(10**9)
                cnt_s = 0
                for q in range(h_len):
                    rq = rn[q]
                    if rq and Yn_p[q]:
                        t = Yn_p[q] * rq
                        te = t.adjusted()
                        if te > top_s:
                            top_s = te
                        s += t
                        cnt_s += 1
                if cnt_s >= 2:
                    if s:
                        cd = top_s - s.adjusted()
                        if cd > max_cancel:
                            max_cancel = cd
                    elif (top_s - prec) >= w_floor:
                        max_cancel = prec
                u0[p][n] = s

    d_sys = hk + (h_len if neut else 0)
    gamma: list[list[Decimal]] = [[_DEC_ZERO] * k_fac for _ in range(h_len)]
    nu: list[Decimal] = [_DEC_ZERO] * h_len
    if d_sys > 0:
        rhs_g = [_DEC_ZERO] * hk
        if hk > 0:
            for p in range(h_len):
                u0_p = u0[p]
                uB_p = [_DEC_ZERO] * k_fac
                top_ub = [-(10**9)] * k_fac
                min_ub = [10**9] * k_fac
                cnt_ub = [0] * k_fac
                for n in range(n_assets):
                    un = u0_p[n]
                    if not un:
                        continue
                    bn = B_dec[n]
                    for l_idx in b_row_nz[n]:
                        tb = bn[l_idx] * un
                        te = tb.adjusted()
                        if te > top_ub[l_idx]:
                            top_ub[l_idx] = te
                        if te < min_ub[l_idx]:
                            min_ub[l_idx] = te
                        uB_p[l_idx] += tb
                        cnt_ub[l_idx] += 1
                all_y_ex = bool(cache.get("all_y_exact", False))
                for l_idx in range(k_fac):
                    if cnt_ub[l_idx] >= 2:
                        ubv = uB_p[l_idx]
                        if (
                            (top_ub[l_idx] - min_ub[l_idx]) > (prec - 32)
                            or (not ubv)
                            or (top_ub[l_idx] - ubv.adjusted()) > (prec - 32)
                        ):
                            terms_ub = [
                                B_dec[n][l_idx] * u0_p[n]
                                for n in range(n_assets)
                                if u0_p[n] and B_dec[n][l_idx]
                            ]
                            ubv, cd = _dec_sum_cancel_aware(
                                terms_ub,
                                prec,
                                zero_floor=g_floor,
                                exact_terms=(all_y_ex and h_len == 1),
                            )
                            uB_p[l_idx] = ubv
                            if cd > max_cancel:
                                max_cancel = cd
                        else:
                            cd = top_ub[l_idx] - ubv.adjusted()
                            if cd > max_cancel:
                                max_cancel = cd
                base_p = p * k_fac
                for kp in range(k_fac):
                    nz_l = f_row_nz[kp]
                    if not nz_l:
                        continue
                    f_row = F_dec[kp]
                    acc = _DEC_ZERO
                    top_a = -(10**9)
                    cnt_a = 0
                    for l_idx in nz_l:
                        ul = uB_p[l_idx]
                        if ul:
                            tf = f_row[l_idx] * ul
                            te = tf.adjusted()
                            if te > top_a:
                                top_a = te
                            acc += tf
                            cnt_a += 1
                    if cnt_a >= 2:
                        if acc:
                            cd = top_a - acc.adjusted()
                            if cd > max_cancel:
                                max_cancel = cd
                        elif (top_a - prec) >= g_floor:
                            max_cancel = prec
                    if acc:
                        rhs_g[base_p + kp] = lam_dec * acc
        u_c: list[Decimal] = []
        if neut:
            all_y_ex_u = bool(cache.get("all_y_exact", False)) and h_len == 1
            for p in range(h_len):
                u0_p = u0[p]
                s_u = _DEC_ZERO
                top_u = -(10**9)
                min_u = 10**9
                cnt_u = 0
                for un in u0_p:
                    if un:
                        te = un.adjusted()
                        if te > top_u:
                            top_u = te
                        if te < min_u:
                            min_u = te
                        s_u += un
                        cnt_u += 1
                if cnt_u >= 2:
                    if (
                        (top_u - min_u) > (prec - 32)
                        or (not s_u)
                        or (top_u - s_u.adjusted()) > (prec - 32)
                    ):
                        s_u, cd = _dec_sum_cancel_aware(
                            [un for un in u0_p if un],
                            prec,
                            zero_floor=w_floor,
                            exact_terms=all_y_ex_u,
                        )
                        if cd > max_cancel:
                            max_cancel = cd
                    else:
                        cd = top_u - s_u.adjusted()
                        if cd > max_cancel:
                            max_cancel = cd
                u_c.append(s_u)

        if use_schur_neut:
            lu_k0 = cache["lu_k"]
            piv_k0 = cache["piv_k"]
            G_BC: list[list[Decimal]] = cache["G_BC"]
            Z_C: list[list[Decimal]] = cache["Z_C"]
            lu_sn = cache["lu_sn"]
            piv_sn = cache["piv_sn"]
            g0, sc1 = _dec_lu_solve(lu_k0, piv_k0, rhs_g, zero_floor=g_floor)
            if sc1 > max_cancel:
                max_cancel = sc1
            rhs_sn = [_DEC_ZERO] * h_len
            for p in range(h_len):
                ucp = u_c[p]
                top_sn = ucp.adjusted() if ucp else -(10**9)
                cnt_sn = 1 if ucp else 0
                acc = _DEC_ZERO
                for col in range(hk):
                    gc = g0[col]
                    if gc and G_BC[col][p]:
                        ts = G_BC[col][p] * gc
                        te = ts.adjusted()
                        if te > top_sn:
                            top_sn = te
                        acc += ts
                        cnt_sn += 1
                rsn = ucp - acc
                if cnt_sn >= 2:
                    if rsn:
                        cd = top_sn - rsn.adjusted()
                        if cd > max_cancel:
                            max_cancel = cd
                    elif (top_sn - prec) >= w_floor:
                        max_cancel = prec
                rhs_sn[p] = rsn
            nu_sol, sc2 = _dec_lu_solve(lu_sn, piv_sn, rhs_sn, zero_floor=w_floor)
            if sc2 > max_cancel:
                max_cancel = sc2
            nu = nu_sol
            for p in range(h_len):
                base_p = p * k_fac
                for kp in range(k_fac):
                    idx = base_p + kp
                    gv = g0[idx]
                    top_e = gv.adjusted() if gv else -(10**9)
                    sub = _DEC_ZERO
                    cnt_g = 1 if gv else 0
                    for q in range(h_len):
                        nq = nu[q]
                        zc = Z_C[q][idx]
                        if nq and zc:
                            t = zc * nq
                            te = t.adjusted()
                            if te > top_e:
                                top_e = te
                            sub += t
                            cnt_g += 1
                    res_g = gv - sub
                    if cnt_g >= 2:
                        if res_g:
                            cd = top_e - res_g.adjusted()
                            if cd > max_cancel:
                                max_cancel = cd
                        elif (top_e - prec) >= g_floor:
                            max_cancel = prec
                    gamma[p][kp] = res_g
        else:
            lu_k = cache["lu_k"]
            piv_k = cache["piv_k"]
            rhs_sys = rhs_g + u_c
            sol, sc = _dec_lu_solve(lu_k, piv_k, rhs_sys, zero_floor=min(g_floor, w_floor))
            if sc > max_cancel:
                max_cancel = sc
            if hk > 0:
                for p in range(h_len):
                    base_p = p * k_fac
                    for kp in range(k_fac):
                        gamma[p][kp] = sol[base_p + kp]
            if neut:
                for p in range(h_len):
                    nu[p] = sol[hk + p]

    # Recover w[p][n] = u0[p][n] - sum_q Y_n[p][q] * (sum_k B[n, k] * gamma[q, k] + nu[q])
    w_hn: list[list[Decimal]] = [[_DEC_ZERO] * n_assets for _ in range(h_len)]
    for n in range(n_assets):
        bn = B_dec[n]
        nz_k = b_row_nz[n] if hk > 0 else []
        adj_n: list[Decimal] = []
        for q in range(h_len):
            acc = nu[q]
            top_a = acc.adjusted() if acc else -(10**9)
            cnt_a = 1 if acc else 0
            gq = gamma[q]
            for k in nz_k:
                gk = gq[k]
                if gk:
                    ta = bn[k] * gk
                    te = ta.adjusted()
                    if te > top_a:
                        top_a = te
                    acc += ta
                    cnt_a += 1
            if cnt_a >= 2:
                cd = _dec_cancel_digits(acc, top_a, prec, g_floor)
                if cd > max_cancel:
                    max_cancel = cd
            adj_n.append(acc)
        Yn = Y_list[n]
        for p in range(h_len):
            Yn_p = Yn[p]
            corr = _DEC_ZERO
            top_c = -(10**9)
            cnt_c = 0
            for q in range(h_len):
                aq = adj_n[q]
                if aq and Yn_p[q]:
                    tc = Yn_p[q] * aq
                    te = tc.adjusted()
                    if te > top_c:
                        top_c = te
                    corr += tc
                    cnt_c += 1
            if cnt_c >= 2:
                cd = _dec_cancel_digits(corr, top_c, prec, w_floor)
                if cd > max_cancel:
                    max_cancel = cd
            u_pn = u0[p][n]
            wv = u_pn - corr
            if u_pn and corr:
                top_e = max(u_pn.adjusted(), corr.adjusted())
                cd = _dec_cancel_digits(wv, top_e, prec, w_floor)
                if cd > max_cancel:
                    max_cancel = cd
            w_hn[p][n] = wv
    return w_hn, gamma, max_cancel


def _ow_whitened_dec_estimate_prec(
    a_d: Tensor,
    fb_d: Tensor,
    ff_d: Tensor,
    lam_r_f: float,
    neut: bool,
) -> tuple[int, int, float, float, float]:
    """Overflow/underflow-safe dynamic decimal precision & floor estimates for Woodbury-KKT LU.

    Returns ``(prec0, pen_sum_req, max_b_lg, min_f_lg, max_a_inv_lg)``. Includes cross-asset
    inverse-``A`` dynamic range when ``neut=True`` (``P1-B5-15A``) and uses dyadic
    ``frexp``/``ldexp`` anchor subtraction to prevent ``±1e308`` overflow (``P1-B5-15C``).
    """
    n_assets, h_len, _ = a_d.shape
    k_fac = int(fb_d.shape[-1])
    a_diag = torch.diagonal(a_d, dim1=-2, dim2=-1).abs()  # [N, H]
    a_max_n = a_d.abs().amax(dim=(-2, -1)).cpu().tolist()
    a_min_n = a_diag.amin(dim=-1).cpu().tolist()
    lg_a_min: list[float] = []
    a_blk_span = 0.0
    for n in range(n_assets):
        amin = float(a_min_n[n]) if float(a_min_n[n]) > 0.0 else float(a_max_n[n])
        lmin = _log10_abs_fp64(amin) if amin > 0.0 else 0.0
        lg_a_min.append(lmin)
        if h_len > 1 and float(a_max_n[n]) > 0.0 and amin > 0.0:
            sp = _log10_abs_fp64(float(a_max_n[n])) - lmin
            if sp > a_blk_span:
                a_blk_span = sp
    finite_lg_a = [x for x in lg_a_min if math.isfinite(x)]
    a_cross_span = (
        (max(finite_lg_a) - min(finite_lg_a)) if (neut and n_assets >= 2 and finite_lg_a) else 0.0
    )
    extra_span = a_blk_span + a_cross_span
    max_a_inv_lg = max((-x for x in finite_lg_a), default=0.0)
    if k_fac == 0 or lam_r_f <= 0.0:
        p0 = _dec_estimate_bucket_prec([], extra=extra_span)
        return p0, p0, 0.0, 0.0, max_a_inv_lg

    lg_lam = _log10_abs_fp64(lam_r_f)
    f_row_max = _symmetrize_preserve_diag_fp64(ff_d).abs().amax(dim=-1).cpu().tolist()
    pens: list[float] = []
    max_b_lg = float("-inf")
    min_f_lg = float("inf")
    for k in range(k_fac):
        fk = float(f_row_max[k])
        col_k = fb_d[:, k]
        c_max = float(col_k.abs().amax())
        if c_max <= 0.0:
            if fk > 0.0:
                lfk = _log10_abs_fp64(fk)
                if lfk < min_f_lg:
                    min_f_lg = lfk
            continue
        col_vals_raw = [float(v) for v in col_k.cpu().tolist()]
        if neut and n_assets >= 2 and _is_sterbenz_offset_float(col_vals_raw):
            _, e_c = math.frexp(c_max)
            c_pre = torch.ldexp(col_k, torch.tensor(-e_c, device=col_k.device, dtype=torch.int64))
            vals_k = (c_pre - c_pre[0]).abs().cpu().tolist()
            shift_lg = float(e_c) * _DEC_LOG10_2
        else:
            vals_k = [abs(v) for v in col_vals_raw]
            shift_lg = 0.0
        best_ba2 = float("-inf")
        for n in range(n_assets):
            vk = float(vals_k[n])
            if vk > 0.0:
                lg_bk = _log10_abs_fp64(vk) + shift_lg
                if lg_bk > max_b_lg:
                    max_b_lg = lg_bk
                cand = 2.0 * lg_bk - lg_a_min[n]
                if cand > best_ba2:
                    best_ba2 = cand
        if fk > 0.0:
            lfk = _log10_abs_fp64(fk)
            if lfk < min_f_lg:
                min_f_lg = lfk
            if math.isfinite(best_ba2):
                pens.append(lg_lam + lfk + best_ba2)
    prec0 = _dec_estimate_bucket_prec(pens, extra=extra_span)
    pos_sum = sum(e for e in pens if e > 0.0 and math.isfinite(e))
    ext_pos = extra_span if (extra_span > 0.0 and math.isfinite(extra_span)) else 0.0
    pen_sum_req = max(80, min(4096, int(math.ceil(pos_sum + ext_pos)) + 64))
    return (
        prec0,
        pen_sum_req,
        max_b_lg if math.isfinite(max_b_lg) else 0.0,
        min_f_lg if math.isfinite(min_f_lg) else 0.0,
        max_a_inv_lg,
    )


def _ow_whitened_dec_factor_and_solve(
    a_d: Tensor,  # [N, H, H]
    r_d: Tensor,  # [N, H]
    fb_d: Tensor,  # [N, K]
    ff_d: Tensor,  # [K, K]
    lam_r_f: float,
    neut: bool,
    *,
    is_sparse: bool = False,
    min_prec: int = 80,
) -> tuple[Tensor, dict[str, Any]]:
    """0.5-ULP C-accelerated ``_decimal`` Woodbury-KKT LU forward solve.

    Solves ``(diag_n(A_n) + lam_r (I_H kron B F B^T)) w + (1_N nu^T if neut) = r`` directly
    WITHOUT inverting ``F`` or calling ``sqrt``/SVD — immune to oblique multi-scale smearing,
    cross-asset ``sigma`` underflow, ``math.ldexp`` overflow, rank-deficient/zero ``F``, and
    unbounded Python ``Fraction`` bit-growth (closes ``P1-B5-14C2`` & ``P1-B5-14D``).
    """
    n_assets, h_len, _ = a_d.shape
    k_fac = int(fb_d.shape[-1])
    device = a_d.device

    a_list = a_d.detach().cpu().tolist()
    r_list = r_d.detach().cpu().tolist()
    fb_list = fb_d.detach().cpu().tolist()
    ff_list = ff_d.detach().cpu().tolist()
    p_est, pen_sum_req, max_b_lg, min_f_lg, max_a_inv_lg = _ow_whitened_dec_estimate_prec(
        a_d, fb_d, ff_d, lam_r_f, neut
    )
    prec0 = max(int(min_prec), p_est)
    max_b_i = max(0, int(math.ceil(max_b_lg))) if math.isfinite(max_b_lg) else 0
    min_f_neg = max(0, int(math.ceil(-min_f_lg))) if math.isfinite(min_f_lg) else 0
    lam_lg = _log10_abs_fp64(lam_r_f) if lam_r_f > 0.0 else 0.0
    lam_pos = max(0, int(math.ceil(lam_lg))) if math.isfinite(lam_lg) else 0
    lam_neg = max(0, int(math.ceil(-lam_lg))) if math.isfinite(lam_lg) else 0
    a_inv_pos = max(0, int(math.ceil(max_a_inv_lg))) if math.isfinite(max_a_inv_lg) else 0
    w_floor = max(-1800, -345 - max_b_i - min(400, a_inv_pos) - min(400, lam_pos))
    g_floor = max(-1800, -345 - max_b_i - min_f_neg - min(400, lam_neg) - min(400, a_inv_pos))
    col_anchor_mask = [
        bool(
            neut
            and n_assets >= 2
            and _is_sterbenz_offset_float([float(fb_list[n][k]) for n in range(n_assets)])
        )
        for k in range(k_fac)
    ]

    def _run_at(
        prec: int,
    ) -> tuple[dict[str, Any], list[list[Decimal]], list[list[Decimal]], int]:
        ctx = _make_dec_ctx(prec)
        with decimal.localcontext(ctx):
            D = ctx.create_decimal_from_float
            lam_dec = D(float(lam_r_f))
            diag_cancel = 0

            # Invert each symmetric H x H asset block A_n (cache identical blocks!)
            Y_list: list[list[list[Decimal]]] = []
            y_memo: dict[tuple[float, ...], list[list[Decimal]]] = {}
            all_y_exact = h_len == 1
            for n in range(n_assets):
                an_raw = a_list[n]
                if h_len == 1:
                    a00_f = float(an_raw[0][0])
                    if a00_f <= 0.0:
                        raise RuntimeError("Non-PD A block in decimal OW solve")
                    key1 = (a00_f,)
                    yn_c = y_memo.get(key1)
                    if yn_c is None:
                        ctx.flags[decimal.Inexact] = False
                        yn_c = [[_DEC_ONE / D(a00_f)]]
                        if ctx.flags[decimal.Inexact]:
                            all_y_exact = False
                        y_memo[key1] = yn_c
                    Y_list.append(yn_c)
                else:
                    key_h = tuple(float(an_raw[p][q]) for p in range(h_len) for q in range(h_len))
                    yn_c = y_memo.get(key_h)
                    if yn_c is None:
                        An_d = [
                            [
                                (D(float(an_raw[p][q])) + D(float(an_raw[q][p]))) * _DEC_HALF
                                for q in range(h_len)
                            ]
                            for p in range(h_len)
                        ]
                        lu_a, piv_a, ca = _dec_lu_factor(An_d, zero_floor=w_floor)
                        if ca > diag_cancel:
                            diag_cancel = ca
                        Yn_cols: list[list[Decimal]] = []
                        for q in range(h_len):
                            eq = [_DEC_ONE if p == q else _DEC_ZERO for p in range(h_len)]
                            col_q, csq = _dec_lu_solve(lu_a, piv_a, eq, zero_floor=w_floor)
                            if csq > diag_cancel:
                                diag_cancel = csq
                            Yn_cols.append(col_q)
                        yn_c = [[Yn_cols[q][p] for q in range(h_len)] for p in range(h_len)]
                        y_memo[key_h] = yn_c
                    Y_list.append(yn_c)

            # Build sparse-preserving B_dec (anchor-shifted dense cols when neut=True!)
            b_anc = [
                D(float(fb_list[0][k])) if col_anchor_mask[k] else _DEC_ZERO for k in range(k_fac)
            ]
            B_dec: list[list[Decimal]] = []
            b_row_nz: list[list[int]] = []
            for n in range(n_assets):
                row_f = fb_list[n]
                row_d = [_DEC_ZERO] * k_fac
                nz_n: list[int] = []
                for k in range(k_fac):
                    vf = float(row_f[k])
                    if col_anchor_mask[k]:
                        dv = D(vf) - b_anc[k]
                        if dv:
                            row_d[k] = dv
                            nz_n.append(k)
                    elif vf != 0.0:
                        row_d[k] = D(vf)
                        nz_n.append(k)
                B_dec.append(row_d)
                b_row_nz.append(nz_n)

            F_dec: list[list[Decimal]] = [[_DEC_ZERO] * k_fac for _ in range(k_fac)]
            f_row_nz: list[list[int]] = [[] for _ in range(k_fac)]
            for k1 in range(k_fac):
                for k2 in range(k1, k_fac):
                    f12 = float(ff_list[k1][k2])
                    f21 = float(ff_list[k2][k1])
                    if f12 != 0.0 or f21 != 0.0:
                        dv = (D(f12) + D(f21)) * _DEC_HALF
                        if dv:
                            F_dec[k1][k2] = dv
                            f_row_nz[k1].append(k2)
                            if k2 != k1:
                                F_dec[k2][k1] = dv
                                f_row_nz[k2].append(k1)

            r_dec = [
                [
                    D(float(r_list[n][h])) if float(r_list[n][h]) != 0.0 else _DEC_ZERO
                    for h in range(h_len)
                ]
                for n in range(n_assets)
            ]

            hk = h_len * k_fac if (k_fac > 0 and bool(lam_dec)) else 0
            d_sys = hk + (h_len if neut else 0)
            use_schur_neut = bool(neut and hk > 0 and d_sys > 64 and is_sparse)
            lu_k: list[list[Decimal]] | None = None
            piv_k: list[int] | None = None
            G_BC: list[list[Decimal]] = []
            Z_C: list[list[Decimal]] = []
            lu_sn: list[list[Decimal]] | None = None
            piv_sn: list[int] | None = None

            if d_sys > 0:
                k_dim = hk if use_schur_neut else d_sys
                K_mat = [[_DEC_ZERO] * k_dim for _ in range(k_dim)]
                if hk > 0:
                    # Symmetric Gram G_B[(p, l), (q, k)] = sum_n B[n, l] * Y_n[p, q] * B[n, k]
                    # Track off-diagonal spans & re-sum wide/cancelling pairs (P1-B5-16D).
                    G_B = [[_DEC_ZERO] * hk for _ in range(hk)]
                    gb_top: dict[tuple[int, int], int] = {}
                    gb_min: dict[tuple[int, int], int] = {}
                    gb_cnt: dict[tuple[int, int], int] = {}
                    for n in range(n_assets):
                        nz_k = b_row_nz[n]
                        if not nz_k:
                            continue
                        bn = B_dec[n]
                        Yn = Y_list[n]
                        lnz = len(nz_k)
                        for p in range(h_len):
                            Yn_p = Yn[p]
                            base_p = p * k_fac
                            ypp = Yn_p[p]
                            if ypp:
                                for ai in range(lnz):
                                    l_i = nz_k[ai]
                                    bl_y = bn[l_i] * ypp
                                    r_i = base_p + l_i
                                    row_gb = G_B[r_i]
                                    row_gb[r_i] += bl_y * bn[l_i]
                                    for bi_k in range(ai + 1, lnz):
                                        k_i = nz_k[bi_k]
                                        val = bl_y * bn[k_i]
                                        c_i = base_p + k_i
                                        ve = val.adjusted()
                                        gk_key = (r_i, c_i)
                                        pc = gb_cnt.get(gk_key, 0)
                                        if pc == 0:
                                            gb_top[gk_key] = ve
                                            gb_min[gk_key] = ve
                                            gb_cnt[gk_key] = 1
                                        else:
                                            if ve > gb_top[gk_key]:
                                                gb_top[gk_key] = ve
                                            if ve < gb_min[gk_key]:
                                                gb_min[gk_key] = ve
                                            gb_cnt[gk_key] = pc + 1
                                        row_gb[c_i] += val
                                        G_B[c_i][r_i] += val
                            for q in range(p + 1, h_len):
                                ypq = Yn_p[q]
                                if not ypq:
                                    continue
                                base_q = q * k_fac
                                for l_i in nz_k:
                                    bl_y = bn[l_i] * ypq
                                    r_i = base_p + l_i
                                    row_gb = G_B[r_i]
                                    for k_i in nz_k:
                                        val = bl_y * bn[k_i]
                                        c_i = base_q + k_i
                                        ve = val.adjusted()
                                        gk_key = (r_i, c_i)
                                        pc = gb_cnt.get(gk_key, 0)
                                        if pc == 0:
                                            gb_top[gk_key] = ve
                                            gb_min[gk_key] = ve
                                            gb_cnt[gk_key] = 1
                                        else:
                                            if ve > gb_top[gk_key]:
                                                gb_top[gk_key] = ve
                                            if ve < gb_min[gk_key]:
                                                gb_min[gk_key] = ve
                                            gb_cnt[gk_key] = pc + 1
                                        row_gb[c_i] += val
                                        G_B[c_i][r_i] += val
                    gb_z_floor = min(g_floor, w_floor)
                    for (r_i, c_i), cnt in gb_cnt.items():
                        if cnt < 2:
                            continue
                        gv = G_B[r_i][c_i]
                        te_g = gb_top[(r_i, c_i)]
                        me_g = gb_min[(r_i, c_i)]
                        if (
                            (te_g - me_g) > (prec - 32)
                            or (not gv)
                            or (te_g - gv.adjusted()) > (prec - 32)
                        ):
                            p_g, l_g = divmod(r_i, k_fac)
                            q_g, k_g = divmod(c_i, k_fac)
                            terms_gb = [
                                B_dec[n][l_g] * Y_list[n][p_g][q_g] * B_dec[n][k_g]
                                for n in range(n_assets)
                                if B_dec[n][l_g] and B_dec[n][k_g] and Y_list[n][p_g][q_g]
                            ]
                            gv_acc, cd = _dec_sum_cancel_aware(
                                terms_gb, prec, zero_floor=gb_z_floor, exact_terms=all_y_exact
                            )
                            G_B[r_i][c_i] = gv_acc
                            G_B[c_i][r_i] = gv_acc
                            if cd > diag_cancel:
                                diag_cancel = cd

                    gb_nz_cols = [[c for c in range(hk) if G_B[r][c]] for r in range(hk)]
                    for p in range(h_len):
                        base_p = p * k_fac
                        for kp in range(k_fac):
                            row_k = K_mat[base_p + kp]
                            row_k[base_p + kp] = _DEC_ONE
                            nz_l = f_row_nz[kp]
                            if not nz_l:
                                continue
                            f_row = F_dec[kp]
                            for l_i in nz_l:
                                lf_kl = lam_dec * f_row[l_i]
                                r_gb = base_p + l_i
                                gb_row = G_B[r_gb]
                                for col in gb_nz_cols[r_gb]:
                                    row_k[col] += lf_kl * gb_row[col]

                if neut:
                    sa_base_fl = min(g_floor, w_floor)
                    S_A = [[_DEC_ZERO] * h_len for _ in range(h_len)]
                    for p in range(h_len):
                        S_A[p][p] = sum((Y_list[n][p][p] for n in range(n_assets)), _DEC_ZERO)
                    for p in range(h_len):
                        pe = S_A[p][p].adjusted() if S_A[p][p] else 0
                        for q in range(p + 1, h_len):
                            qe = S_A[q][q].adjusted() if S_A[q][q] else 0
                            sa_terms = [Y_list[n][p][q] for n in range(n_assets) if Y_list[n][p][q]]
                            sa_val, sa_cd = _dec_sum_cancel_aware(
                                sa_terms,
                                prec,
                                zero_floor=min(sa_base_fl, pe - 345, qe - 345),
                                exact_terms=all_y_exact,
                            )
                            S_A[p][q] = sa_val
                            S_A[q][p] = sa_val
                            if sa_cd > diag_cancel:
                                diag_cancel = sa_cd
                    if hk > 0:
                        G_BC = [[_DEC_ZERO] * h_len for _ in range(hk)]
                        gbc_top = [[-(10**9)] * h_len for _ in range(hk)]
                        gbc_min = [[10**9] * h_len for _ in range(hk)]
                        gbc_cnt = [[0] * h_len for _ in range(hk)]
                        for n in range(n_assets):
                            nz_l = b_row_nz[n]
                            if not nz_l:
                                continue
                            bn = B_dec[n]
                            Yn = Y_list[n]
                            for p in range(h_len):
                                Yn_p = Yn[p]
                                base_p = p * k_fac
                                for l_i in nz_l:
                                    bl = bn[l_i]
                                    r_bc = base_p + l_i
                                    row_gbc = G_BC[r_bc]
                                    for q in range(h_len):
                                        if Yn_p[q]:
                                            t_bc = bl * Yn_p[q]
                                            te_bc = t_bc.adjusted()
                                            if te_bc > gbc_top[r_bc][q]:
                                                gbc_top[r_bc][q] = te_bc
                                            if te_bc < gbc_min[r_bc][q]:
                                                gbc_min[r_bc][q] = te_bc
                                            gbc_cnt[r_bc][q] += 1
                                            row_gbc[q] += t_bc
                        bc_floor = min(g_floor, w_floor)
                        for p in range(h_len):
                            base_p = p * k_fac
                            for l_i in range(k_fac):
                                r_bc = base_p + l_i
                                for q in range(h_len):
                                    if gbc_cnt[r_bc][q] < 2:
                                        continue
                                    bv = G_BC[r_bc][q]
                                    if (
                                        (gbc_top[r_bc][q] - gbc_min[r_bc][q]) > (prec - 32)
                                        or (not bv)
                                        or (gbc_top[r_bc][q] - bv.adjusted()) > (prec - 32)
                                    ):
                                        terms_bc = [
                                            B_dec[n][l_i] * Y_list[n][p][q]
                                            for n in range(n_assets)
                                            if B_dec[n][l_i] and Y_list[n][p][q]
                                        ]
                                        bv_acc, cd = _dec_sum_cancel_aware(
                                            terms_bc,
                                            prec,
                                            zero_floor=bc_floor,
                                            exact_terms=all_y_exact,
                                        )
                                        G_BC[r_bc][q] = bv_acc
                                        if cd > diag_cancel:
                                            diag_cancel = cd
                    if use_schur_neut:
                        lu_k, piv_k, ck = _dec_lu_factor(K_mat, zero_floor=min(g_floor, w_floor))
                        if ck > diag_cancel:
                            diag_cancel = ck
                        # Top-right cols tr_cols[q][row] = (lam_r (I kron F) G_BC)[row, q]
                        Z_C = []
                        for q in range(h_len):
                            tr_q = [_DEC_ZERO] * hk
                            for p in range(h_len):
                                base_p = p * k_fac
                                for kp in range(k_fac):
                                    nz_l = f_row_nz[kp]
                                    if not nz_l:
                                        continue
                                    f_row = F_dec[kp]
                                    acc = _DEC_ZERO
                                    for l_i in nz_l:
                                        gv = G_BC[base_p + l_i][q]
                                        if gv:
                                            acc += f_row[l_i] * gv
                                    if acc:
                                        tr_q[base_p + kp] = lam_dec * acc
                            zq, cz = _dec_lu_solve(lu_k, piv_k, tr_q, zero_floor=g_floor)
                            if cz > diag_cancel:
                                diag_cancel = cz
                            Z_C.append(zq)
                        S_neut = [[_DEC_ZERO] * h_len for _ in range(h_len)]
                        for p in range(h_len):
                            for q in range(h_len):
                                acc = _DEC_ZERO
                                for col in range(hk):
                                    if G_BC[col][p] and Z_C[q][col]:
                                        acc += G_BC[col][p] * Z_C[q][col]
                                sv = S_A[p][q] - acc
                                if p == q and S_A[p][q] and acc:
                                    top_s = max(S_A[p][q].adjusted(), acc.adjusted())
                                    if sv:
                                        cd = top_s - sv.adjusted()
                                        if cd > diag_cancel:
                                            diag_cancel = cd
                                    elif (top_s - prec) >= w_floor:
                                        diag_cancel = prec
                                S_neut[p][q] = sv
                        lu_sn, piv_sn, csn = _dec_lu_factor(S_neut, zero_floor=w_floor)
                        if csn > diag_cancel:
                            diag_cancel = csn
                    else:
                        for p in range(h_len):
                            row_s = K_mat[hk + p]
                            for q in range(h_len):
                                row_s[hk + q] = S_A[p][q]
                        if hk > 0:
                            for p in range(h_len):
                                base_p = p * k_fac
                                for kp in range(k_fac):
                                    row_k = K_mat[base_p + kp]
                                    nz_l = f_row_nz[kp]
                                    if not nz_l:
                                        continue
                                    f_row = F_dec[kp]
                                    for l_i in nz_l:
                                        lf_kl = lam_dec * f_row[l_i]
                                        gbc_row = G_BC[base_p + l_i]
                                        for q in range(h_len):
                                            if gbc_row[q]:
                                                row_k[hk + q] += lf_kl * gbc_row[q]
                            for p in range(h_len):
                                row_bl = K_mat[hk + p]
                                for col in range(hk):
                                    row_bl[col] = G_BC[col][p]
                        lu_k, piv_k, ck = _dec_lu_factor(K_mat, zero_floor=min(g_floor, w_floor))
                        if ck > diag_cancel:
                            diag_cancel = ck
                else:
                    lu_k, piv_k, ck = _dec_lu_factor(K_mat, zero_floor=min(g_floor, w_floor))
                    if ck > diag_cancel:
                        diag_cancel = ck

            st: dict[str, Any] = {
                "prec": prec,
                "all_y_exact": all_y_exact,
                "n_assets": n_assets,
                "h_len": h_len,
                "k_fac": k_fac,
                "hk": hk,
                "neut": neut,
                "is_sparse": is_sparse,
                "use_schur_neut": use_schur_neut,
                "Y_list": Y_list,
                "B_dec": B_dec,
                "b_row_nz": b_row_nz,
                "F_dec": F_dec,
                "f_row_nz": f_row_nz,
                "lam_dec": lam_dec,
                "lu_k": lu_k,
                "piv_k": piv_k,
                "G_BC": G_BC,
                "Z_C": Z_C,
                "lu_sn": lu_sn,
                "piv_sn": piv_sn,
                "diag_cancel": diag_cancel,
                "a_d": a_d,
                "r_d": r_d,
                "fb_d": fb_d,
                "ff_d": ff_d,
                "lam_r_f": lam_r_f,
                "pen_sum_req": pen_sum_req,
                "w_floor": w_floor,
                "g_floor": g_floor,
                "lam_pos": lam_pos,
            }
            w_hn_d, gamma_w_d, sc = _ow_whitened_dec_solve_rhs(st, r_dec)
            st["w_hn_dec"] = w_hn_d
            st["gamma_w_dec"] = gamma_w_d
            st["fwd_solve_cancel"] = sc
            return st, w_hn_d, gamma_w_d, max(diag_cancel, sc)

    prec = prec0
    prev_w_flat: list[Decimal] | None = None
    prev_g_flat: list[Decimal] | None = None
    prev_prec = 0
    cache: dict[str, Any] = {}
    w_hn_d: list[list[Decimal]] = []
    for _attempt in range(7):
        try:
            cache, w_hn_d, gw_d, max_c = _run_at(prec)
        except RuntimeError as exc:
            if "Singular decimal LU system" in str(exc) and prec < 4096:
                prec = min(4096, prec * 2)
                continue
            raise
        neut_bad = False
        if neut and n_assets >= 2:
            with decimal.localcontext(_make_dec_ctx(max(64, prec))):
                for h in range(h_len):
                    wh = w_hn_d[h]
                    w_inf = _DEC_ZERO
                    w_sum = _DEC_ZERO
                    for v in wh:
                        av = abs(v)
                        if av > w_inf:
                            w_inf = av
                        w_sum += v
                    if w_inf and abs(w_sum) > w_inf * _DEC_NEUT_TOL:
                        neut_bad = True
                        break
        w_flat = [w_hn_d[h][n] for h in range(h_len) for n in range(n_assets)]
        g_flat = [gw_d[h][k] for h in range(h_len) for k in range(k_fac)]
        if prev_w_flat is not None and prev_g_flat is not None:
            dp = prec - prev_prec
            w_flat, conv_w = _dec_snap_exact_zeros(w_flat, prev_w_flat, dp, underflow_floor=w_floor)
            g_flat, conv_g = _dec_snap_exact_zeros(g_flat, prev_g_flat, dp, underflow_floor=g_floor)
            w_hn_d = [w_flat[h * n_assets : (h + 1) * n_assets] for h in range(h_len)]
            gw_d = [g_flat[h * k_fac : (h + 1) * k_fac] for h in range(h_len)]
            cache["w_hn_dec"] = w_hn_d
            cache["gamma_w_dec"] = gw_d
            if (
                conv_w
                and conv_g
                and (not neut_bad)
                and max_c < prec
                and (k_fac > 16 or prec >= pen_sum_req)
            ):
                break
        if (not neut_bad and (prec - max_c) >= 30) or prec >= 4096:
            break
        prev_w_flat, prev_g_flat, prev_prec = w_flat, g_flat, prec
        prec = min(4096, max(prec * 2, max_c + 64))

    w_out = torch.tensor(
        [[_dec_to_fp64(w_hn_d[h][n]) for n in range(n_assets)] for h in range(h_len)],
        device=device,
        dtype=torch.float64,
    )
    return w_out, cache


def _ow_whitened_dec_backward(
    gw64: Tensor,  # [H, N]
    cache: dict[str, Any],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """0.5-ULP C-accelerated ``_decimal`` adjoints reusing saved LU (+ full escalation guard)."""
    device = gw64.device
    n_assets: int = cache["n_assets"]
    h_len: int = cache["h_len"]
    k_fac: int = cache["k_fac"]
    neut: bool = bool(cache["neut"])
    gw_list = gw64.detach().cpu().tolist()

    cur_c = cache
    prev_l_flat: list[Decimal] | None = None
    prev_gl_flat: list[Decimal] | None = None
    prev_pw_flat: list[Decimal] | None = None
    prev_pl_flat: list[Decimal] | None = None
    prev_gfb_flat: list[Decimal] | None = None
    prev_gff_flat: list[Decimal] | None = None
    prev_prec = 0
    lam_hn_d: list[list[Decimal]] = []
    gamma_lam_d: list[list[Decimal]] = []
    pw: list[list[Decimal]] = []
    plam: list[list[Decimal]] = []
    grad_A_dec: list[list[list[Decimal]]] = []
    grad_fb_dec: list[list[Decimal]] = []
    grad_ff_dec: list[list[Decimal]] = []

    for _attempt in range(7):
        prec = int(cur_c["prec"])
        w_fl = int(cur_c.get("w_floor", -345))
        g_fl = int(cur_c.get("g_floor", -345))
        lam_pos = int(cur_c.get("lam_pos", 0))
        pen_sum_req = int(cur_c.get("pen_sum_req", 80))
        ctx = _make_dec_ctx(prec)
        with decimal.localcontext(ctx):
            D = ctx.create_decimal_from_float
            gw_nh_d = [
                [
                    D(float(gw_list[h][n])) if float(gw_list[h][n]) != 0.0 else _DEC_ZERO
                    for h in range(h_len)
                ]
                for n in range(n_assets)
            ]
            lam_hn_d, gamma_lam_d, sc = _ow_whitened_dec_solve_rhs(cur_c, gw_nh_d)
            neut_bad = False
            if neut and n_assets >= 2:
                for h in range(h_len):
                    lh = lam_hn_d[h]
                    l_inf = _DEC_ZERO
                    l_sum = _DEC_ZERO
                    for v in lh:
                        av = abs(v)
                        if av > l_inf:
                            l_inf = av
                        l_sum += v
                    if l_inf and abs(l_sum) > l_inf * _DEC_NEUT_TOL:
                        neut_bad = True
                        break

            w_hn_d: list[list[Decimal]] = cur_c["w_hn_dec"]
            gamma_w_d: list[list[Decimal]] = cur_c["gamma_w_dec"]
            B_dec: list[list[Decimal]] = cur_c["B_dec"]
            b_row_nz: list[list[int]] = cur_c["b_row_nz"]
            lam_dec: Decimal = cur_c["lam_dec"]
            has_fac = bool(k_fac > 0 and lam_dec)

            max_w_adj = -(10**9)
            for h in range(h_len):
                for v in w_hn_d[h]:
                    if v and v.adjusted() > max_w_adj:
                        max_w_adj = v.adjusted()
            l_floor = max(-1800, min(w_fl, -345 - max(0, max_w_adj)))

            diag_c = int(cur_c["diag_cancel"])
            w_sc = int(cur_c.get("fwd_solve_cancel", 0))
            w_loss = max(diag_c, w_sc)
            l_loss = max(diag_c, sc)
            eff_prec_w = max(1, prec - w_loss)
            eff_prec_l = max(1, prec - l_loss)
            p_cancel = 0
            pw_loss_k = [w_loss] * k_fac
            pl_loss_k = [l_loss] * k_fac
            pw_floor = -345
            pl_floor = -345
            pw = []
            plam = []
            if has_fac:
                pw = [[_DEC_ZERO] * k_fac for _ in range(h_len)]
                plam = [[_DEC_ZERO] * k_fac for _ in range(h_len)]
                top_w_all: list[list[int]] = []
                min_w_all: list[list[int]] = []
                top_l_all: list[list[int]] = []
                min_l_all: list[list[int]] = []
                cnt_w_all: list[list[int]] = []
                cnt_l_all: list[list[int]] = []
                max_pw_adj = -(10**9)
                max_pl_adj = -(10**9)
                for h in range(h_len):
                    wh = w_hn_d[h]
                    lh = lam_hn_d[h]
                    top_w = [-(10**9)] * k_fac
                    min_w = [10**9] * k_fac
                    top_l = [-(10**9)] * k_fac
                    min_l = [10**9] * k_fac
                    cnt_w = [0] * k_fac
                    cnt_l = [0] * k_fac
                    pwh = pw[h]
                    plh = plam[h]
                    for n in range(n_assets):
                        nz_k = b_row_nz[n]
                        if not nz_k:
                            continue
                        bn = B_dec[n]
                        wn = wh[n]
                        ln = lh[n]
                        if wn:
                            for k in nz_k:
                                tw = bn[k] * wn
                                te = tw.adjusted()
                                if te > top_w[k]:
                                    top_w[k] = te
                                if te < min_w[k]:
                                    min_w[k] = te
                                pwh[k] += tw
                                cnt_w[k] += 1
                        if ln:
                            for k in nz_k:
                                tl = bn[k] * ln
                                te = tl.adjusted()
                                if te > top_l[k]:
                                    top_l[k] = te
                                if te < min_l[k]:
                                    min_l[k] = te
                                plh[k] += tl
                                cnt_l[k] += 1
                    for k in range(k_fac):
                        if pwh[k] and pwh[k].adjusted() > max_pw_adj:
                            max_pw_adj = pwh[k].adjusted()
                        if plh[k] and plh[k].adjusted() > max_pl_adj:
                            max_pl_adj = plh[k].adjusted()
                    top_w_all.append(top_w)
                    min_w_all.append(min_w)
                    top_l_all.append(top_l)
                    min_l_all.append(min_l)
                    cnt_w_all.append(cnt_w)
                    cnt_l_all.append(cnt_l)
                pw_floor = max(-1800, -345 - min(400, lam_pos) - max(0, max_pl_adj))
                pl_floor = max(-1800, -345 - min(400, lam_pos) - max(0, max_pw_adj))
                w_is_exact_u0 = (
                    bool(cur_c.get("all_y_exact", False))
                    and h_len == 1
                    and (not neut)
                    and all(not v for v in gamma_w_d[0])
                )
                l_is_exact_u0 = (
                    bool(cur_c.get("all_y_exact", False))
                    and h_len == 1
                    and (not neut)
                    and all(not v for v in gamma_lam_d[0])
                )
                for h in range(h_len):
                    wh = w_hn_d[h]
                    lh = lam_hn_d[h]
                    pwh = pw[h]
                    plh = plam[h]
                    tw_h = top_w_all[h]
                    mw_h = min_w_all[h]
                    tl_h = top_l_all[h]
                    ml_h = min_l_all[h]
                    cw_h = cnt_w_all[h]
                    cl_h = cnt_l_all[h]
                    for k in range(k_fac):
                        if cw_h[k] >= 2:
                            pv_w = pwh[k]
                            if (
                                (tw_h[k] - mw_h[k]) > (prec - 32)
                                or (not pv_w)
                                or (tw_h[k] - pv_w.adjusted()) > (eff_prec_w - 32)
                            ):
                                terms_pw = [
                                    B_dec[n][k] * wh[n]
                                    for n in range(n_assets)
                                    if wh[n] and B_dec[n][k]
                                ]
                                pv_w, cd = _dec_sum_cancel_aware(
                                    terms_pw, prec, zero_floor=pw_floor, exact_terms=w_is_exact_u0
                                )
                                pwh[k] = pv_w
                                if (
                                    cd == 0
                                    and (not w_is_exact_u0)
                                    and (tw_h[k] - eff_prec_w) >= pw_floor
                                    and ((not pv_w) or pv_w.adjusted() < pw_floor)
                                ):
                                    cd = eff_prec_w
                            else:
                                cd = _dec_cancel_digits(pv_w, tw_h[k], eff_prec_w, pw_floor)
                            if cd > 0:
                                tot_w = w_loss + cd
                                if tot_w > p_cancel:
                                    p_cancel = tot_w
                                if tot_w > pw_loss_k[k]:
                                    pw_loss_k[k] = tot_w
                        if cl_h[k] >= 2:
                            pv_l = plh[k]
                            if (
                                (tl_h[k] - ml_h[k]) > (prec - 32)
                                or (not pv_l)
                                or (tl_h[k] - pv_l.adjusted()) > (eff_prec_l - 32)
                            ):
                                terms_pl = [
                                    B_dec[n][k] * lh[n]
                                    for n in range(n_assets)
                                    if lh[n] and B_dec[n][k]
                                ]
                                pv_l, cd = _dec_sum_cancel_aware(
                                    terms_pl, prec, zero_floor=pl_floor, exact_terms=l_is_exact_u0
                                )
                                plh[k] = pv_l
                                if (
                                    cd == 0
                                    and (not l_is_exact_u0)
                                    and (tl_h[k] - eff_prec_l) >= pl_floor
                                    and ((not pv_l) or pv_l.adjusted() < pl_floor)
                                ):
                                    cd = eff_prec_l
                            else:
                                cd = _dec_cancel_digits(pv_l, tl_h[k], eff_prec_l, pl_floor)
                            if cd > 0:
                                tot_l = l_loss + cd
                                if tot_l > p_cancel:
                                    p_cancel = tot_l
                                if tot_l > pl_loss_k[k]:
                                    pl_loss_k[k] = tot_l

            # Accumulate grad_A, grad_fb, grad_ff INSIDE the escalation loop with full
            # cancellation telemetry (including compounded stage loss & exact zero cancellation)!
            base_wl = max(w_loss, l_loss)
            eff_wl = max(1, prec - base_wl)
            g_cancel = 0
            grad_A_dec = [[[_DEC_ZERO] * h_len for _ in range(h_len)] for _ in range(n_assets)]
            for n in range(n_assets):
                ga_n = grad_A_dec[n]
                for p in range(h_len):
                    lp = lam_hn_d[p][n]
                    wp = w_hn_d[p][n]
                    if lp and wp:
                        ga_n[p][p] = -(lp * wp)
                    for q in range(p + 1, h_len):
                        lq = lam_hn_d[q][n]
                        wq = w_hn_d[q][n]
                        t1 = lp * wq if (lp and wq) else _DEC_ZERO
                        t2 = wp * lq if (wp and lq) else _DEC_ZERO
                        sm = t1 + t2
                        if t1 and t2:
                            te = max(t1.adjusted(), t2.adjusted())
                            cd = _dec_cancel_digits(sm, te, eff_wl, -345)
                            if cd > 0 and (base_wl + cd) > g_cancel:
                                g_cancel = base_wl + cd
                        if sm:
                            gv = _DEC_NEG_HALF * sm
                            ga_n[p][q] = gv
                            ga_n[q][p] = gv

            grad_fb_dec = []
            grad_ff_dec = []
            if has_fac:
                grad_fb_dec = [[_DEC_ZERO] * k_fac for _ in range(n_assets)]
                for n in range(n_assets):
                    row_fb = grad_fb_dec[n]
                    for k in range(k_fac):
                        acc = _DEC_ZERO
                        top_e = -(10**9)
                        t_cnt = 0
                        for h in range(h_len):
                            ln = lam_hn_d[h][n]
                            gwk = gamma_w_d[h][k]
                            if ln and gwk:
                                t1 = ln * gwk
                                te = t1.adjusted()
                                if te > top_e:
                                    top_e = te
                                acc += t1
                                t_cnt += 1
                            wn = w_hn_d[h][n]
                            glk = gamma_lam_d[h][k]
                            if wn and glk:
                                t2 = wn * glk
                                te = t2.adjusted()
                                if te > top_e:
                                    top_e = te
                                acc += t2
                                t_cnt += 1
                        if t_cnt >= 2:
                            cd = _dec_cancel_digits(acc, top_e, eff_wl, -345)
                            if cd > 0 and (base_wl + cd) > g_cancel:
                                g_cancel = base_wl + cd
                        if acc:
                            row_fb[k] = -acc

                neg_half_lam = _DEC_NEG_HALF * lam_dec
                lam_adj = lam_dec.adjusted()
                grad_ff_dec = [[_DEC_ZERO] * k_fac for _ in range(k_fac)]
                for k1 in range(k_fac):
                    for k2 in range(k1, k_fac):
                        acc = _DEC_ZERO
                        top_e = -(10**9)
                        t_cnt = 0
                        for h in range(h_len):
                            p1l = plam[h][k1]
                            p2w = pw[h][k2]
                            if p1l and p2w:
                                t1 = p1l * p2w
                                te = t1.adjusted()
                                if te > top_e:
                                    top_e = te
                                acc += t1
                                t_cnt += 1
                            p1w = pw[h][k1]
                            p2l = plam[h][k2]
                            if p1w and p2l:
                                t2 = p1w * p2l
                                te = t2.adjusted()
                                if te > top_e:
                                    top_e = te
                                acc += t2
                                t_cnt += 1
                        if t_cnt >= 2:
                            base_p = max(pw_loss_k[k1], pl_loss_k[k2], pw_loss_k[k2], pl_loss_k[k1])
                            cd = _dec_cancel_digits(
                                acc, top_e, max(1, prec - base_p), -345 - lam_adj
                            )
                            if cd > 0 and (base_p + cd) > g_cancel:
                                g_cancel = base_p + cd
                        if acc:
                            vd = neg_half_lam * acc
                            grad_ff_dec[k1][k2] = vd
                            grad_ff_dec[k2][k1] = vd

        max_c = max(diag_c, w_sc, sc, p_cancel, g_cancel)
        l_flat = [lam_hn_d[h][n] for h in range(h_len) for n in range(n_assets)]
        gl_flat = [gamma_lam_d[h][k] for h in range(h_len) for k in range(k_fac)] if has_fac else []
        pw_flat = [pw[h][k] for h in range(h_len) for k in range(k_fac)] if has_fac else []
        pl_flat = [plam[h][k] for h in range(h_len) for k in range(k_fac)] if has_fac else []
        gfb_flat = (
            [grad_fb_dec[n][k] for n in range(n_assets) for k in range(k_fac)] if has_fac else []
        )
        gff_flat = (
            [grad_ff_dec[k1][k2] for k1 in range(k_fac) for k2 in range(k1, k_fac)]
            if has_fac
            else []
        )
        if prev_l_flat is not None:
            dp = prec - prev_prec
            l_flat, conv_l = _dec_snap_exact_zeros(l_flat, prev_l_flat, dp, underflow_floor=l_floor)
            lam_hn_d = [l_flat[h * n_assets : (h + 1) * n_assets] for h in range(h_len)]
            conv_fac = True
            if (
                has_fac
                and prev_gl_flat is not None
                and prev_pw_flat is not None
                and prev_pl_flat is not None
                and prev_gfb_flat is not None
                and prev_gff_flat is not None
            ):
                gl_flat, cgl = _dec_snap_exact_zeros(
                    gl_flat, prev_gl_flat, dp, underflow_floor=g_fl
                )
                pw_flat, cw = _dec_snap_exact_zeros(
                    pw_flat, prev_pw_flat, dp, underflow_floor=pw_floor
                )
                pl_flat, cl = _dec_snap_exact_zeros(
                    pl_flat, prev_pl_flat, dp, underflow_floor=pl_floor
                )
                gfb_flat, cgfb = _dec_snap_exact_zeros(
                    gfb_flat, prev_gfb_flat, dp, underflow_floor=-345
                )
                gff_flat, cgff = _dec_snap_exact_zeros(
                    gff_flat, prev_gff_flat, dp, underflow_floor=-345
                )
                grad_fb_dec = [gfb_flat[n * k_fac : (n + 1) * k_fac] for n in range(n_assets)]
                idx_ff = 0
                for k1 in range(k_fac):
                    for k2 in range(k1, k_fac):
                        vf_d = gff_flat[idx_ff]
                        idx_ff += 1
                        grad_ff_dec[k1][k2] = vf_d
                        grad_ff_dec[k2][k1] = vf_d
                conv_fac = cgl and cw and cl and cgfb and cgff
            if (
                conv_l
                and conv_fac
                and (not neut_bad)
                and (prec - g_cancel) >= 24
                and max_c < prec
                and (k_fac > 16 or prec >= pen_sum_req)
            ):
                break
        if (not neut_bad and (prec - max_c) >= 30) or prec >= 4096:
            break
        prev_l_flat = l_flat
        prev_gl_flat = gl_flat
        prev_pw_flat = pw_flat
        prev_pl_flat = pl_flat
        prev_gfb_flat = gfb_flat
        prev_gff_flat = gff_flat
        prev_prec = prec
        next_prec = min(4096, max(prec * 2, max_c + 64))
        _, cur_c = _ow_whitened_dec_factor_and_solve(
            cur_c["a_d"],
            cur_c["r_d"],
            cur_c["fb_d"],
            cur_c["ff_d"],
            cur_c["lam_r_f"],
            cur_c["neut"],
            is_sparse=cur_c["is_sparse"],
            min_prec=next_prec,
        )

    grad_rhs = torch.tensor(
        [[_dec_to_fp64(lam_hn_d[h][n]) for h in range(h_len)] for n in range(n_assets)],
        device=device,
        dtype=torch.float64,
    )
    grad_A = torch.tensor(
        [
            [[_dec_to_fp64(grad_A_dec[n][p][q]) for q in range(h_len)] for p in range(h_len)]
            for n in range(n_assets)
        ],
        device=device,
        dtype=torch.float64,
    )
    if k_fac == 0 or not cur_c["lam_dec"]:
        return (
            grad_A,
            grad_rhs,
            torch.zeros((n_assets, k_fac), device=device, dtype=torch.float64),
            torch.zeros((k_fac, k_fac), device=device, dtype=torch.float64),
        )
    grad_fb = torch.tensor(
        [[_dec_to_fp64(grad_fb_dec[n][k]) for k in range(k_fac)] for n in range(n_assets)],
        device=device,
        dtype=torch.float64,
    )
    grad_ff = torch.tensor(
        [[_dec_to_fp64(grad_ff_dec[k1][k2]) for k2 in range(k_fac)] for k1 in range(k_fac)],
        device=device,
        dtype=torch.float64,
    )
    return grad_A, grad_rhs, grad_fb, grad_ff


def _whiten_scaled_factor_cols_fp64(
    u_unit: Tensor,  # [M, C]
    e_u_cols: list[int],  # [C]
    la_unit: Tensor,  # [N, H, H] if !neut else [HM, HM]
    half_e_a: Tensor,  # [N, 1, 1] if !neut else [1, 1]
    *,
    h_len: int,
    enforce_neutrality: bool,
) -> tuple[Tensor, list[int]]:
    """Apply ``L_A^{-1} (I_H kron U)`` in exponent-tracked form so ``v_unit`` stays ``O(1)``."""
    dev = u_unit.device
    m_rows, c_cols = u_unit.shape
    hm = h_len * m_rows
    hc = h_len * c_cols
    if c_cols == 0 or m_rows == 0:
        return torch.zeros((hm, hc), device=dev, dtype=torch.float64), [0] * hc

    if enforce_neutrality:
        ea_int = int(half_e_a.reshape(-1)[0].item())
        u_mat = torch.zeros((h_len, m_rows, h_len, c_cols), device=dev, dtype=torch.float64)
        e_v_cols: list[int] = []
        for hi in range(h_len):
            u_mat[hi, :, hi, :] = u_unit
            for ci in range(c_cols):
                e_v_cols.append(int(e_u_cols[ci]) - ea_int)
        v_raw = torch.linalg.solve_triangular(la_unit, u_mat.reshape(hm, hc), upper=False)
        v_cols_u: list[Tensor] = []
        for j in range(hc):
            col_j = v_raw[:, j]
            sc_j = float(col_j.abs().amax())
            if sc_j == 0.0:
                v_cols_u.append(col_j)
                e_v_cols[j] = 0
            else:
                _, ej = math.frexp(sc_j)
                v_cols_u.append(
                    torch.ldexp(col_j, torch.tensor(-ej, device=dev, dtype=torch.int64))
                )
                e_v_cols[j] += ej
        return torch.stack(v_cols_u, dim=-1), e_v_cols

    # Non-neutral: per-asset [N, H, H] block Cholesky with independent per-asset half_e_a[n]!
    eye_h = torch.eye(h_len, device=dev, dtype=torch.float64)
    la_inv_u = torch.linalg.solve_triangular(
        la_unit, eye_h.unsqueeze(0).expand(m_rows, -1, -1), upper=False
    )  # [N, H, H]
    ea_1d = [int(v) for v in half_e_a.reshape(m_rows).tolist()]
    v_cols_u = []
    e_v_cols = []
    for hi in range(h_len):
        for ci in range(c_cols):
            u_c = u_unit[:, ci]  # [N]
            ec = int(e_u_cols[ci])
            nz_rows = [n for n in range(m_rows) if float(u_c[n]) != 0.0]
            if not nz_rows:
                v_cols_u.append(torch.zeros((hm,), device=dev, dtype=torch.float64))
                e_v_cols.append(0)
                continue
            e_col_max = max(ec - ea_1d[n] for n in nz_rows)
            shifts = torch.tensor(
                [max(-1100, (ec - ea_1d[n]) - e_col_max) for n in range(m_rows)],
                device=dev,
                dtype=torch.int64,
            )
            u_c_shifted = torch.ldexp(u_c, shifts)  # [N]
            # (p, n) entries: la_inv_u[n, p, hi] * u_c_shifted[n]
            col_pn = la_inv_u[:, :, hi].transpose(0, 1) * u_c_shifted.unsqueeze(0)  # [H, N]
            col_1d = col_pn.reshape(hm)
            sc_c = float(col_1d.abs().amax())
            if sc_c == 0.0:
                v_cols_u.append(col_1d)
                e_v_cols.append(0)
            else:
                _, ej = math.frexp(sc_c)
                v_cols_u.append(
                    torch.ldexp(col_1d, torch.tensor(-ej, device=dev, dtype=torch.int64))
                )
                e_v_cols.append(e_col_max + ej)
    return torch.stack(v_cols_u, dim=-1), e_v_cols


class _ExactWhitenedFactorSolveFn(torch.autograd.Function):
    """Exact 106-bit/rational whitened factor-model OW solve with cancellation-free adjoints.

    Closes ``P1-B5-14`` (incl. Pass 6 ``P1-B5-14A/B/C``):
    - Per-matrix dyadic Cholesky + exponent-tracked ``(v_unit, e_v_cols)`` construction prevents
      cross-asset underflow (``sigma=[1e200, 1e-200]``) and ``v_mat`` overflow (``||V|| > 1e308``).
    - Enforces ``C w = 0`` directly in the Helmert orthonormal nullspace ``Z`` of ``1_N^perp``.
    - Retains scaled cancellation-free ``(th_unit, th_exp)`` for BOTH primal ``w`` and adjoint
      ``lam``, plus symmetry-projected ``((I+VV^T)^{-1} y_null)^T r_tilde`` for rank-deficient
      ``F`` nullspaces and fail-closed ``NaN`` propagation for non-finite upstream cotangents.
    """

    @staticmethod
    def _solve_from_factors(
        la_unit: Tensor,  # [N, H, H] if !neut else [HM, HM]
        half_e_a: Tensor,  # [N, 1, 1] if !neut else [1, 1]
        factors_v: list[dict[str, Any]],
        vec_nh: Tensor,  # [N, H]
        *,
        h_len: int,
        n_assets: int,
        k_fac: int,
        enforce_neutrality: bool,
        z_mat: Tensor | None,  # [N, N-1] if neut else None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Solve system returning ``(w_hn, th_u [H,K], th_e [H,K], u_hm, r_tilde)``."""
        device = vec_nh.device
        hk = h_len * k_fac
        if not enforce_neutrality:
            r_tilde_nh = torch.ldexp(
                torch.linalg.solve_triangular(la_unit, vec_nh.unsqueeze(-1), upper=False),
                -half_e_a,
            ).squeeze(-1)  # [N, H]
            r_tilde = r_tilde_nh.transpose(0, 1).reshape(h_len * n_assets)
            if not bool(torch.isfinite(r_tilde).all()):
                nan_w = torch.full(
                    (h_len, n_assets), float("nan"), device=device, dtype=torch.float64
                )
                nan_tu = torch.full(
                    (h_len, k_fac), float("nan"), device=device, dtype=torch.float64
                )
                z_te = torch.zeros((h_len, k_fac), device=device, dtype=torch.int64)
                return nan_w, nan_tu, z_te, nan_w, r_tilde
            if factors_v:
                r_v, th_u_1d, th_e_1d = _factor_neutralize_schur_solve_scaled_single(
                    r_tilde, factors_v, hk
                )
            else:
                r_v = r_tilde.clone()
                th_u_1d = torch.zeros((hk,), device=device, dtype=torch.float64)
                th_e_1d = torch.zeros((hk,), device=device, dtype=torch.int64)
            wt_nh = r_v.reshape(h_len, n_assets).transpose(0, 1).unsqueeze(-1)
            w_nh = torch.ldexp(
                torch.linalg.solve_triangular(la_unit.transpose(-1, -2), wt_nh, upper=True),
                -half_e_a,
            ).squeeze(-1)
            w_hn = w_nh.transpose(0, 1)  # [H, N]
            return (
                w_hn,
                th_u_1d.reshape(h_len, k_fac),
                th_e_1d.reshape(h_len, k_fac),
                w_hn,
                r_tilde,
            )

        if z_mat is None:
            raise RuntimeError("z_mat unexpectedly None")
        m_dim = int(z_mat.shape[1])
        vec_hn = vec_nh.transpose(0, 1)  # [H, N]
        if not bool(torch.isfinite(vec_hn).all()):
            nan_w = torch.full((h_len, n_assets), float("nan"), device=device, dtype=torch.float64)
            nan_u = torch.full((h_len, m_dim), float("nan"), device=device, dtype=torch.float64)
            nan_tu = torch.full((h_len, k_fac), float("nan"), device=device, dtype=torch.float64)
            z_te = torch.zeros((h_len, k_fac), device=device, dtype=torch.int64)
            nan_rt = torch.full((h_len * m_dim,), float("nan"), device=device, dtype=torch.float64)
            return nan_w, nan_tu, z_te, nan_u, nan_rt
        # P2-B5-16E: Dyadic-scale vec_hn before subtracting col 0 so ±1e308 never overflows!
        v_max_all = float(vec_hn.abs().amax())
        ev_all = math.frexp(v_max_all)[1] if v_max_all > 0.0 else 0
        ev_t = torch.tensor(ev_all, device=device, dtype=torch.int64)
        vec_pre = torch.ldexp(vec_hn, -ev_t) if ev_all != 0 else vec_hn
        r_hm_u = (vec_pre - vec_pre[:, :1]) @ z_mat  # [H, M]
        ea_t = -half_e_a.reshape(1, 1)
        r_tilde_u = torch.ldexp(
            torch.linalg.solve_triangular(la_unit, r_hm_u.reshape(h_len * m_dim, 1), upper=False),
            ea_t,
        ).squeeze(-1)
        if not bool(torch.isfinite(r_tilde_u).all()):
            nan_w = torch.full((h_len, n_assets), float("nan"), device=device, dtype=torch.float64)
            nan_u = torch.full((h_len, m_dim), float("nan"), device=device, dtype=torch.float64)
            nan_tu = torch.full((h_len, k_fac), float("nan"), device=device, dtype=torch.float64)
            z_te = torch.zeros((h_len, k_fac), device=device, dtype=torch.int64)
            return nan_w, nan_tu, z_te, nan_u, r_tilde_u
        if factors_v:
            r_v_u, th_u_1d, th_e_1d = _factor_neutralize_schur_solve_scaled_single(
                r_tilde_u, factors_v, hk
            )
        else:
            r_v_u = r_tilde_u.clone()
            th_u_1d = torch.zeros((hk,), device=device, dtype=torch.float64)
            th_e_1d = torch.zeros((hk,), device=device, dtype=torch.int64)
        u_hm_u = torch.ldexp(
            torch.linalg.solve_triangular(
                la_unit.transpose(-1, -2), r_v_u.unsqueeze(-1), upper=True
            ),
            ea_t,
        ).reshape(h_len, m_dim)
        w_hn = torch.ldexp(u_hm_u @ z_mat.T, ev_t) if ev_all != 0 else (u_hm_u @ z_mat.T)
        u_hm = torch.ldexp(u_hm_u, ev_t) if ev_all != 0 else u_hm_u
        r_tilde = torch.ldexp(r_tilde_u, ev_t) if ev_all != 0 else r_tilde_u
        if ev_all != 0 and hk > 0:
            th_e_1d = torch.where(th_u_1d != 0.0, th_e_1d + ev_all, th_e_1d)
        return (
            w_hn,
            th_u_1d.reshape(h_len, k_fac),
            th_e_1d.reshape(h_len, k_fac),
            u_hm,
            r_tilde,
        )

    @staticmethod
    def forward(
        ctx: Any,
        A_bi: Tensor,  # [N, H, H]
        rhs_bi: Tensor,  # [N, H]
        fb_bi: Tensor,  # [N, K]
        ff_bi: Tensor,  # [K, K]
        lam_r: float,
        enforce_neutrality: bool,
    ) -> Tensor:
        with torch.no_grad():
            a_d = A_bi.detach().to(dtype=torch.float64)
            r_d = rhs_bi.detach().to(dtype=torch.float64)
            fb_d = fb_bi.detach().to(dtype=torch.float64)
            ff_d = ff_bi.detach().to(dtype=torch.float64)
            n_assets, h_len, _ = a_d.shape
            k_fac = int(fb_d.shape[-1])
            device = a_d.device
            lam_r_f = float(lam_r)
            neut = bool(enforce_neutrality)

            ctx.a_shape = tuple(a_d.shape)
            ctx.r_shape = tuple(r_d.shape)
            ctx.fb_shape = tuple(fb_d.shape)
            ctx.ff_shape = tuple(ff_d.shape)
            ctx.device = device
            ctx.exact_ow_cache = None

            if (
                not bool(torch.isfinite(a_d).all())
                or not bool(torch.isfinite(fb_d).all())
                or not bool(torch.isfinite(ff_d).all())
            ):
                raise ValueError("NON_FINITE_FACTOR_MATRIX_IN_SCHUR_SVD")

            if neut and n_assets == 1:
                w_zero = torch.zeros((h_len, 1), device=device, dtype=torch.float64)
                empty = torch.zeros(0, device=device, dtype=torch.float64)
                ctx.save_for_backward(
                    a_d,
                    r_d,
                    fb_d,
                    ff_d,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                )
                ctx.trivial_n1 = True
                ctx.factors_v = []
                ctx.lam_r = lam_r_f
                ctx.enforce_neutrality = True
                ctx.half_e_f = 0
                ctx.is_chol = False
                ctx.f_is_zero = True
                ctx.h_len = h_len
                ctx.n_assets = n_assets
                ctx.k_fac = k_fac
                return w_zero

            # P1-B5-14C2 + P1-B5-14D: Unified C-accelerated _decimal Woodbury-KKT LU (zero 48-dim
            # cliff, >600x faster than Python Fraction LU, sub-ms on sparse blocks up to d=2048!)
            d_exact = (h_len * k_fac if lam_r_f != 0.0 else 0) + (h_len if neut else 0)
            b_nnz = int((fb_d != 0.0).sum().item()) if k_fac > 0 else 0
            f_nnz = int((ff_d != 0.0).sum().item()) if k_fac > 0 else 0
            is_sparse = (b_nnz <= 8 * max(n_assets, k_fac, 1)) and (f_nnz <= 8 * max(k_fac, 1))
            use_dec_ow = bool(torch.isfinite(r_d).all()) and (
                (d_exact <= 256 and (n_assets * h_len) <= 8192)
                or (d_exact <= 2048 and (n_assets * h_len) <= 16384 and is_sparse)
            )
            if use_dec_ow:
                try:
                    w_ex, ow_cache = _ow_whitened_dec_factor_and_solve(
                        a_d, r_d, fb_d, ff_d, lam_r_f, neut, is_sparse=is_sparse
                    )
                    ctx.trivial_n1 = False
                    ctx.exact_ow_cache = ow_cache
                    return w_ex
                except RuntimeError:
                    # Only possible if a direct caller passed a non-PD A or singular indefinite F;
                    # fall through to the PSD-clamped Cholesky/eigh path below.
                    ctx.exact_ow_cache = None

            a_sym = _symmetrize_preserve_diag_fp64(a_d)
            f_sym = _symmetrize_preserve_diag_fp64(ff_d)
            lf_unit, half_e_f, _is_chol, _q_f, _s_f = _factorize_psd_scaled_fp64(f_sym)
            f_is_zero = (k_fac == 0) or (float(f_sym.abs().amax()) == 0.0)
            sqrt_lr = math.sqrt(max(lam_r_f, 0.0))

            # Large-scale (> 256 dense / > 2048 sparse) fallback: dyadic-scale each column before
            # subtracting row 0 so ±1e308 inputs never overflow to -inf (P1-B5-15C).
            if neut and k_fac > 0 and n_assets >= 2:
                b_shift = torch.empty_like(fb_d)
                b_shift_exps: list[int] | None = [0] * k_fac
                for ki in range(k_fac):
                    col_k = fb_d[:, ki]
                    c_max = float(col_k.abs().amax())
                    if c_max > 0.0:
                        _, ek = math.frexp(c_max)
                        col_pre = torch.ldexp(
                            col_k, torch.tensor(-ek, device=device, dtype=torch.int64)
                        )
                        b_shift[:, ki] = col_pre - col_pre[0]
                        b_shift_exps[ki] = ek
                    else:
                        b_shift[:, ki] = 0.0
            else:
                b_shift = fb_d
                b_shift_exps = None
            lf_row_exps: list[int] = []
            for ki in range(k_fac):
                rn = float(torch.linalg.vector_norm(lf_unit[ki, :]))
                lf_row_exps.append(math.frexp(rn)[1] if rn > 0.0 else -(1 << 20))
            q_b, r_hat_b, e_b_cols = _col_pivoted_dd_qr_scaled_fp64(
                b_shift, col_scale_exps=lf_row_exps, extra_col_exps=b_shift_exps
            )
            r_b = int(q_b.shape[1])

            if not neut:
                z_mat: Tensor | None = None
                la_unit, half_e_a = _cholesky_dyadic_scaled_fp64(a_sym)  # [N, H, H], [N, 1, 1]
                q_p = q_b  # [N, r_b]
            else:
                m_dim = n_assets - 1
                z_mat = _helmert_orthonormal_basis_fp64(n_assets, device)  # [N, M]
                a_tilde = torch.einsum("ni,npq,nj->piqj", z_mat, a_sym, z_mat).reshape(
                    h_len * m_dim, h_len * m_dim
                )
                a_tilde = _symmetrize_preserve_diag_fp64(a_tilde)
                la_unit, half_e_a = _cholesky_dyadic_scaled_fp64(a_tilde)  # [HM, HM], [1, 1]
                q_p = z_mat.T @ q_b  # [M, r_b]

            # Form overflow-free row-scaled core M_R = R_B L_F = diag(2^e_mr) M_{R,unit} [r_b, K]
            c_is_full_qr = True
            e_mr: list[int] = [0] * r_b
            lc_unit = torch.zeros((r_b, r_b), device=device, dtype=torch.float64)
            qm_t = torch.zeros((r_b, k_fac), device=device, dtype=torch.float64)
            u_c_full = torch.zeros((r_b, r_b), device=device, dtype=torch.float64)
            s_c_vec = torch.zeros((r_b,), device=device, dtype=torch.float64)
            vh_c_act = torch.zeros((0, k_fac), device=device, dtype=torch.float64)
            act_idx: list[int] = []
            r_eff = 0
            factors_v: list[dict[str, Any]] = []

            if r_b > 0 and not f_is_zero and sqrt_lr > 0.0:
                mr_unit = torch.zeros((r_b, k_fac), device=device, dtype=torch.float64)
                for ri in range(r_b):
                    term_exps: list[int] = []
                    for ki in range(k_fac):
                        rv_ik = float(r_hat_b[ri, ki])
                        if rv_ik == 0.0:
                            continue
                        _, er_ik = math.frexp(abs(rv_ik))
                        for ci in range(k_fac):
                            lf_kc = float(lf_unit[ki, ci])
                            if lf_kc != 0.0:
                                _, el_kc = math.frexp(abs(lf_kc))
                                term_exps.append(e_b_cols[ki] + er_ik + el_kc)
                    if not term_exps:
                        continue
                    e_row_max = max(term_exps)
                    row_acc = torch.zeros((k_fac,), device=device, dtype=torch.float64)
                    for ki in range(k_fac):
                        rv_ik = float(r_hat_b[ri, ki])
                        if rv_ik == 0.0:
                            continue
                        mr_ik, er_ik = math.frexp(rv_ik)
                        for ci in range(k_fac):
                            lf_kc = float(lf_unit[ki, ci])
                            if lf_kc == 0.0:
                                continue
                            ml_kc, el_kc = math.frexp(lf_kc)
                            sh_tot = (e_b_cols[ki] + er_ik + el_kc) - e_row_max
                            if sh_tot > -1100:
                                row_acc[ci] = row_acc[ci] + math.ldexp(mr_ik * ml_kc, sh_tot)
                    sc_r = float(row_acc.abs().amax())
                    if sc_r > 0.0:
                        _, er_n = math.frexp(sc_r)
                        mr_unit[ri, :] = torch.ldexp(
                            row_acc, torch.tensor(-er_n, device=device, dtype=torch.int64)
                        )
                        e_mr[ri] = e_row_max + er_n + int(half_e_f)

                if float(mr_unit.abs().amax()) > 0.0:
                    if r_b == 1:
                        nrm1 = float(torch.linalg.vector_norm(mr_unit[0]))
                        lc_unit = torch.tensor([[nrm1]], device=device, dtype=torch.float64)
                        qm_t = mr_unit / nrm1
                        c_is_full_qr = True
                        r_eff = 1
                    else:
                        q_m, r_m = torch.linalg.qr(mr_unit.T, mode="reduced")
                        m_qr = int(r_m.shape[0])
                        d_rm = torch.diagonal(r_m).abs() if m_qr > 0 else torch.zeros(0)
                        if (
                            m_qr == r_b
                            and d_rm.numel() == r_b
                            and float(d_rm.amin()) > 1e-12 * max(float(d_rm.amax()), 1e-300)
                        ):
                            lc_unit = r_m.T  # [r_b, r_b] lower triangular
                            qm_t = q_m.T  # [r_b, K] orthonormal rows
                            c_is_full_qr = True
                            r_eff = r_b
                        else:
                            u_c_full, s_c_raw, vh_c_all = torch.linalg.svd(
                                mr_unit, full_matrices=True
                            )
                            s_c_vec = torch.zeros((r_b,), device=device, dtype=torch.float64)
                            s_c_vec[: s_c_raw.numel()] = s_c_raw
                            s_top = float(s_c_raw[0]) if s_c_raw.numel() > 0 else 0.0
                            act_idx = [
                                j
                                for j in range(int(s_c_raw.numel()))
                                if float(s_c_raw[j]) > 1e-26 * max(s_top, 1e-300)
                            ]
                            vh_c_act = vh_c_all[act_idx, :]
                            c_is_full_qr = False
                            r_eff = len(act_idx)

                    if r_eff > 0:
                        # Build U = sqrt(lam_r) * (q_p @ diag(2^e_mr) @ R_core) [M, r_eff]
                        if c_is_full_qr:
                            core_mat = lc_unit  # [r_b, r_b]
                        else:
                            core_mat = u_c_full[:, act_idx] * s_c_vec[act_idx].unsqueeze(0)
                        # Column-wise overflow-free product q_p @ diag(2^e_mr) @ core_mat
                        m_rows_p = int(q_p.shape[0])
                        m_srl, e_srl = math.frexp(sqrt_lr)
                        u_cols_l: list[Tensor] = []
                        e_u_cols: list[int] = []
                        for ci in range(r_eff):
                            t_exps = [
                                e_mr[ri] + math.frexp(abs(float(core_mat[ri, ci])))[1]
                                for ri in range(r_b)
                                if float(core_mat[ri, ci]) != 0.0
                                and float(q_p[:, ri].abs().amax()) > 0.0
                            ]
                            if not t_exps:
                                u_cols_l.append(
                                    torch.zeros((m_rows_p,), device=device, dtype=torch.float64)
                                )
                                e_u_cols.append(0)
                                continue
                            e_cm = max(t_exps)
                            acc_u = torch.zeros((m_rows_p,), device=device, dtype=torch.float64)
                            for ri in range(r_b):
                                cv = float(core_mat[ri, ci])
                                if cv != 0.0:
                                    m_cv, e_cv = math.frexp(cv)
                                    sh = (e_mr[ri] + e_cv) - e_cm
                                    if sh > -1100:
                                        acc_u = acc_u + q_p[:, ri] * math.ldexp(m_cv, sh)
                            sc_u = float(acc_u.abs().amax())
                            if sc_u == 0.0:
                                u_cols_l.append(acc_u)
                                e_u_cols.append(0)
                            else:
                                _, eu = math.frexp(sc_u)
                                u_cols_l.append(
                                    torch.ldexp(
                                        acc_u * m_srl,
                                        torch.tensor(-eu, device=device, dtype=torch.int64),
                                    )
                                )
                                e_u_cols.append(e_cm + eu + e_srl)
                        u_unit = torch.stack(u_cols_l, dim=-1)  # [M, r_eff]
                        if float(u_unit.abs().amax()) > 0.0:
                            v_unit, e_v_cols = _whiten_scaled_factor_cols_fp64(
                                u_unit,
                                e_u_cols,
                                la_unit,
                                half_e_a,
                                h_len=h_len,
                                enforce_neutrality=neut,
                            )
                            factors_v = (
                                _factor_neutralize_schur_factorize_single(
                                    v_unit, 1.0, col_exponents=e_v_cols
                                )
                                if float(v_unit.abs().amax()) > 0.0
                                else []
                            )

            w_hn, th_w_u, th_w_e, u_hm, r_tilde = _ExactWhitenedFactorSolveFn._solve_from_factors(
                la_unit,
                half_e_a,
                factors_v,
                r_d,
                h_len=h_len,
                n_assets=n_assets,
                k_fac=r_eff,
                enforce_neutrality=neut,
                z_mat=z_mat,
            )

        empty = torch.zeros(0, device=device, dtype=torch.float64)
        ctx.save_for_backward(
            la_unit,
            half_e_a,
            q_p,
            r_hat_b,
            lf_unit,
            lc_unit,
            qm_t,
            u_c_full,
            s_c_vec,
            vh_c_act,
            w_hn,
            th_w_u,
            th_w_e,
            u_hm,
            r_tilde,
            z_mat if z_mat is not None else empty,
            fb_d,
            ff_d,
        )
        ctx.trivial_n1 = False
        ctx.factors_v = factors_v
        ctx.lam_r = lam_r_f
        ctx.enforce_neutrality = neut
        ctx.half_e_f = int(half_e_f)
        ctx.f_is_zero = bool(f_is_zero)
        ctx.h_len = h_len
        ctx.n_assets = n_assets
        ctx.k_fac = k_fac
        ctx.r_b = r_b
        ctx.r_eff = r_eff
        ctx.e_b_cols = e_b_cols
        ctx.e_mr = e_mr
        ctx.c_is_full_qr = bool(c_is_full_qr)
        ctx.act_idx = act_idx
        return w_hn

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        grad_w = grad_outputs[0]
        if grad_w is None:
            return (None,) * 6
        device = ctx.device
        gw64 = grad_w.to(device=device, dtype=torch.float64)  # [H, N]
        # P1-B5-14B: Never silently zero NaN/Inf upstream cotangents on ANY branch!
        if not bool(torch.isfinite(gw64).all()):
            return (
                torch.full(ctx.a_shape, float("nan"), device=device, dtype=torch.float64),
                torch.full(ctx.r_shape, float("nan"), device=device, dtype=torch.float64),
                torch.full(ctx.fb_shape, float("nan"), device=device, dtype=torch.float64),
                torch.full(ctx.ff_shape, float("nan"), device=device, dtype=torch.float64),
                None,
                None,
            )
        if ctx.trivial_n1:
            return (
                torch.zeros(ctx.a_shape, device=device, dtype=torch.float64),
                torch.zeros(ctx.r_shape, device=device, dtype=torch.float64),
                torch.zeros(ctx.fb_shape, device=device, dtype=torch.float64),
                torch.zeros(ctx.ff_shape, device=device, dtype=torch.float64),
                None,
                None,
            )
        if ctx.exact_ow_cache is not None:
            grad_A, grad_rhs, grad_fb, grad_ff = _ow_whitened_dec_backward(gw64, ctx.exact_ow_cache)
            return grad_A, grad_rhs, grad_fb, grad_ff, None, None

        (
            la_unit,
            half_e_a,
            q_p,
            r_hat_b,
            lf_unit,
            lc_unit,
            qm_t,
            u_c_full,
            s_c_vec,
            vh_c_act,
            w_hn,
            th_w_u,
            th_w_e,
            u_hm,
            r_tilde,
            save_z,
            fb_d,
            ff_d,
        ) = ctx.saved_tensors
        z_mat: Tensor | None = save_z if ctx.enforce_neutrality else None

        lam_hn, th_lam_u, th_lam_e, u_lam_hm, gw_tilde = (
            _ExactWhitenedFactorSolveFn._solve_from_factors(
                la_unit,
                half_e_a,
                ctx.factors_v,
                gw64.transpose(0, 1),
                h_len=ctx.h_len,
                n_assets=ctx.n_assets,
                k_fac=ctx.r_eff,
                enforce_neutrality=ctx.enforce_neutrality,
                z_mat=z_mat,
            )
        )

        grad_rhs = lam_hn.transpose(0, 1)  # [N, H]
        w_nh = w_hn.transpose(0, 1)  # [N, H]
        lam_nh = lam_hn.transpose(0, 1)  # [N, H]
        half_neg_lam = -0.5 * lam_nh
        grad_A = half_neg_lam.unsqueeze(-1) * w_nh.unsqueeze(-2) + w_nh.unsqueeze(
            -1
        ) * half_neg_lam.unsqueeze(-2)

        lam_r_f = float(ctx.lam_r)
        r_b = int(ctx.r_b)
        r_eff = int(ctx.r_eff)
        if ctx.k_fac == 0 or r_b == 0 or lam_r_f == 0.0:
            return (
                grad_A,
                grad_rhs,
                torch.zeros_like(fb_d),
                torch.zeros_like(ff_d),
                None,
                None,
            )

        e_b_cols: list[int] = ctx.e_b_cols
        e_mr: list[int] = ctx.e_mr

        if ctx.f_is_zero or r_eff == 0:
            grad_fb = torch.zeros_like(fb_d)
            # Undamped exact bt_w = (u_hm @ q_p) @ (r_hat_b * 2^e_b)
            qw_z = u_hm @ q_p  # [H, r_b]
            ql_z = u_lam_hm @ q_p  # [H, r_b]
            eb_t = torch.tensor(e_b_cols, device=device, dtype=torch.int64).unsqueeze(0)
            bt_w = torch.ldexp(qw_z @ r_hat_b, torch.clamp(eb_t, min=-1100, max=1000))
            bt_lam = torch.ldexp(ql_z @ r_hat_b, torch.clamp(eb_t, min=-1100, max=1000))
            gf_raw = bt_lam.T @ bt_w
            grad_ff = -0.5 * lam_r_f * (gf_raw + gf_raw.T)
            return grad_A, grad_rhs, grad_fb, grad_ff, None, None

        sqrt_lr = math.sqrt(lam_r_f)
        half_e_f_i = int(ctx.half_e_f)
        right_q = qm_t if ctx.c_is_full_qr else vh_c_act  # [r_eff, K]
        # Exact cancellation-free & overflow-free w_bf = (th_C @ right_q) @ L_F^T!
        qlf_t = right_q @ lf_unit.T  # [r_eff, K]

        def _scaled_outer_th_qlf(lhs_hn: Tensor, th_u: Tensor, th_e: Tensor) -> Tensor:
            l_sc = float(lhs_hn.abs().amax())
            if l_sc == 0.0 or float(th_u.abs().amax()) == 0.0:
                return torch.zeros_like(fb_d)
            _, el = math.frexp(l_sc)
            lhs_u = torch.ldexp(lhs_hn, torch.tensor(-el, device=device, dtype=torch.int64))
            th_s = torch.ldexp(th_u, torch.clamp(th_e + (half_e_f_i + el), min=-1100, max=1000))
            return lhs_u.T @ (th_s @ qlf_t)

        grad_fb = -sqrt_lr * (
            _scaled_outer_th_qlf(lam_hn, th_w_u, th_w_e)
            + _scaled_outer_th_qlf(w_hn, th_lam_u, th_lam_e)
        )

        # Recover q_w = sqrt(lam_r) * (w_hn @ Q_B) in exponent-tracked form (q_u, q_e [H, r_b])
        # and then p_w = q_w @ R_B = q_w @ (r_hat_b * 2^e_b_cols) with ZERO L_F^{-1} cancellation!
        e_mr_t = torch.tensor(e_mr, device=device, dtype=torch.int64).unsqueeze(0)  # [1, r_b]
        if ctx.c_is_full_qr:
            off_diag = (
                float((lc_unit - torch.diag(torch.diagonal(lc_unit))).abs().amax())
                if r_b > 1
                else 0.0
            )
            if r_b == 1 or off_diag == 0.0:
                d_lc = torch.diagonal(lc_unit)
                d_m, d_e = torch.frexp(d_lc)
                d_e_i64 = d_e.to(torch.int64).unsqueeze(0)
                qw_u = th_w_u / d_m.unsqueeze(0)
                qw_e = th_w_e - (d_e_i64 + e_mr_t)
                ql_u = th_lam_u / d_m.unsqueeze(0)
                ql_e = th_lam_e - (d_e_i64 + e_mr_t)
            else:
                d_lc = torch.diagonal(lc_unit).abs()
                _, e_dlc = torch.frexp(d_lc.clamp(min=1e-300))
                e_dlc_i64 = e_dlc.to(torch.int64)
                l_norm = torch.ldexp(lc_unit, -e_dlc_i64.unsqueeze(0))

                def _solve_lc_scaled(th_u: Tensor, th_e: Tensor) -> tuple[Tensor, Tensor]:
                    q_u_out = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.float64)
                    q_e_out = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.int64)
                    for hi in range(ctx.h_len):
                        nz_h = th_u[hi].abs() > 0.0
                        if not bool(nz_h.any()):
                            continue
                        e_adj = th_e[hi] - e_dlc_i64
                        e_ref = int(e_adj[nz_h].amax().item())
                        rhs_h = torch.ldexp(th_u[hi], torch.clamp(e_adj - e_ref, min=-1100))
                        sol_h = torch.linalg.solve_triangular(
                            l_norm.T, rhs_h.unsqueeze(-1), upper=True
                        ).squeeze(-1)
                        sm, se = torch.frexp(sol_h)
                        q_u_out[hi] = sm
                        q_e_out[hi] = (se.to(torch.int64) + e_ref) - e_mr_t.squeeze(0)
                    return q_u_out, q_e_out

                qw_u, qw_e = _solve_lc_scaled(th_w_u, th_w_e)
                ql_u, ql_e = _solve_lc_scaled(th_lam_u, th_lam_e)
        else:
            # Rank-deficient core C = D_r U_C diag(s_C^2) U_C^T D_r: active via th/s, null via
            # exact symmetry identity y_null^T (I+VV^T)^{-1} r = ((I+VV^T)^{-1} y_null)^T r!
            act_idx: list[int] = ctx.act_idx
            act_set = set(act_idx)
            null_idx = [j for j in range(r_b) if j not in act_set]
            # Build qd_w = q_w @ D_r @ U_C [H, r_b] with per-entry exponents
            qdw_u = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.float64)
            qdw_e = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.int64)
            qdl_u = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.float64)
            qdl_e = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.int64)
            for pos_i, j in enumerate(act_idx):
                sm_j, se_j = math.frexp(float(s_c_vec[j]))
                qdw_u[:, j] = th_w_u[:, pos_i] / sm_j
                qdw_e[:, j] = th_w_e[:, pos_i] - se_j
                qdl_u[:, j] = th_lam_u[:, pos_i] / sm_j
                qdl_e[:, j] = th_lam_e[:, pos_i] - se_j

            if null_idx:
                m_rows_p = int(q_p.shape[0])
                m_srl, e_srl = math.frexp(sqrt_lr)
                u_null_cols: list[Tensor] = []
                e_null_cols: list[int] = []
                for j in null_idx:
                    uj_col = u_c_full[:, j]  # [r_b]
                    t_exps = [
                        e_mr[ri] + math.frexp(abs(float(uj_col[ri])))[1]
                        for ri in range(r_b)
                        if float(uj_col[ri]) != 0.0 and float(q_p[:, ri].abs().amax()) > 0.0
                    ]
                    if not t_exps:
                        u_null_cols.append(
                            torch.zeros((m_rows_p,), device=device, dtype=torch.float64)
                        )
                        e_null_cols.append(0)
                        continue
                    e_cm = max(t_exps)
                    acc_n = torch.zeros((m_rows_p,), device=device, dtype=torch.float64)
                    for ri in range(r_b):
                        uv = float(uj_col[ri])
                        if uv != 0.0:
                            m_uv, e_uv = math.frexp(uv)
                            sh = (e_mr[ri] + e_uv) - e_cm
                            if sh > -1100:
                                acc_n = acc_n + q_p[:, ri] * math.ldexp(m_uv, sh)
                    sc_n = float(acc_n.abs().amax())
                    if sc_n == 0.0:
                        u_null_cols.append(acc_n)
                        e_null_cols.append(0)
                    else:
                        _, en = math.frexp(sc_n)
                        u_null_cols.append(
                            torch.ldexp(
                                acc_n * m_srl,
                                torch.tensor(-en, device=device, dtype=torch.int64),
                            )
                        )
                        e_null_cols.append(e_cm + en + e_srl)
                u_null_mat = torch.stack(u_null_cols, dim=-1)  # [M, C_null]
                y_null_u, e_y_cols = _whiten_scaled_factor_cols_fp64(
                    u_null_mat,
                    e_null_cols,
                    la_unit,
                    half_e_a,
                    h_len=ctx.h_len,
                    enforce_neutrality=ctx.enforce_neutrality,
                )
                c_null = len(null_idx)
                hr_eff = ctx.h_len * r_eff
                for hi in range(ctx.h_len):
                    for ni, j in enumerate(null_idx):
                        col_idx = hi * c_null + ni
                        y_u = y_null_u[:, col_idx]
                        ey = int(e_y_cols[col_idx])
                        if float(y_u.abs().amax()) == 0.0:
                            continue
                        y_damped, _, _ = _factor_neutralize_schur_solve_scaled_single(
                            y_u, ctx.factors_v, hr_eff, z_exp=ey
                        )
                        vw = float(torch.dot(y_damped, r_tilde))
                        vl = float(torch.dot(y_damped, gw_tilde))
                        if vw != 0.0:
                            mw, ew = math.frexp(abs(vw))
                            qdw_u[hi, j] = mw if vw > 0.0 else -mw
                            qdw_e[hi, j] = ew
                        if vl != 0.0:
                            ml, el = math.frexp(abs(vl))
                            qdl_u[hi, j] = ml if vl > 0.0 else -ml
                            qdl_e[hi, j] = el

            # Rotate q_w = (q_w D_r U_C) @ U_C^T @ D_r^{-1} in exponent-tracked form
            def _rotate_back_uc(qd_u: Tensor, qd_e: Tensor) -> tuple[Tensor, Tensor]:
                q_u_o = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.float64)
                q_e_o = torch.zeros((ctx.h_len, r_b), device=device, dtype=torch.int64)
                for hi in range(ctx.h_len):
                    for ri in range(r_b):
                        terms_r = [
                            (float(qd_u[hi, j]) * float(u_c_full[ri, j]), int(qd_e[hi, j]))
                            for j in range(r_b)
                            if float(qd_u[hi, j]) != 0.0 and float(u_c_full[ri, j]) != 0.0
                        ]
                        if not terms_r:
                            continue
                        e_m = max(et + math.frexp(abs(vt))[1] for vt, et in terms_r)
                        acc = sum(
                            math.ldexp(vt, et - e_m) for vt, et in terms_r if (et - e_m) > -1100
                        )
                        if acc != 0.0:
                            ma, ea = math.frexp(abs(acc))
                            q_u_o[hi, ri] = ma if acc > 0.0 else -ma
                            q_e_o[hi, ri] = (e_m + ea) - e_mr[ri]
                return q_u_o, q_e_o

            qw_u, qw_e = _rotate_back_uc(qdw_u, qdw_e)
            ql_u, ql_e = _rotate_back_uc(qdl_u, qdl_e)

        # Form p_w = q_w @ (r_hat_b * 2^e_b_cols) and p_lam = q_lam @ (r_hat_b * 2^e_b_cols)
        def _apply_rb_scaled(q_u: Tensor, q_e: Tensor) -> Tensor:
            p_out = torch.zeros((ctx.h_len, ctx.k_fac), device=device, dtype=torch.float64)
            for hi in range(ctx.h_len):
                for ki in range(ctx.k_fac):
                    ek = e_b_cols[ki]
                    terms_k = [
                        (float(q_u[hi, ri]) * float(r_hat_b[ri, ki]), int(q_e[hi, ri]) + ek)
                        for ri in range(r_b)
                        if float(q_u[hi, ri]) != 0.0 and float(r_hat_b[ri, ki]) != 0.0
                    ]
                    if not terms_k:
                        continue
                    e_m = max(et + math.frexp(abs(vt))[1] for vt, et in terms_k)
                    acc = sum(math.ldexp(vt, et - e_m) for vt, et in terms_k if (et - e_m) > -1100)
                    if acc != 0.0 and e_m > -1100:
                        p_out[hi, ki] = math.ldexp(acc, min(1020, e_m))
            return p_out

        p_w = _apply_rb_scaled(qw_u, qw_e)
        p_lam = _apply_rb_scaled(ql_u, ql_e)
        gf_raw = p_lam.T @ p_w  # [K, K]
        grad_ff = -0.5 * (gf_raw + gf_raw.T)
        return grad_A, grad_rhs, grad_fb, grad_ff, None, None


def _safe_anchor_shift_rhs(x: Tensor, dim: int) -> Tensor:
    """Overflow-safe detached anchor subtraction ``x - x_0`` along ``dim`` (``P1-B5-15A``).

    For dollar-neutral solves (``1_N^T w = 0``), shifting ``rhs`` by row 0 is an exact
    invariant that eliminates catastrophic cancellation on large constant offsets (e.g.
    ``mu = [1e16, 1e16 + 2, 1e16]`` via Sterbenz's lemma) while leaving slices unchanged
    whenever ``x - x_0`` would overflow FP64 (e.g. ``[1e308, -1e308, 0]``) or contain
    ``NaN``/``Inf`` (preserving ``P1-B5-14B`` cotangent propagation).
    """
    if int(x.shape[dim]) <= 1:
        return x
    with torch.no_grad():
        all_fin = torch.isfinite(x).all(dim=dim, keepdim=True)
        same_sign = (x > 0.0).all(dim=dim, keepdim=True) | (x < 0.0).all(dim=dim, keepdim=True)
        ax = x.abs()
        sterbenz = same_sign & (
            ax.amin(dim=dim, keepdim=True) >= 0.5 * ax.amax(dim=dim, keepdim=True)
        )
    anc = x.select(dim, 0).unsqueeze(dim).detach()
    shifted = x - anc
    ok = all_fin & sterbenz & torch.isfinite(shifted).all(dim=dim, keepdim=True)
    return torch.where(ok, shifted, x)


class _SafeNeutralAnchorOutFn(torch.autograd.Function):
    """Identity forward on neutral weights ``w``; anchor-shifts incoming ``grad_w`` backward."""

    @staticmethod
    def forward(ctx: Any, w: Tensor) -> Tensor:
        return w

    @staticmethod
    def backward(ctx: Any, grad_w: Tensor) -> Tensor:
        return _safe_anchor_shift_rhs(grad_w, dim=-1)


def _coupled_neutral_dec_factor_and_solve(
    q_d: Tensor,  # [HN, HN]
    r_d: Tensor,  # [HN]
    h_len: int,
    n_assets: int,
    *,
    min_prec: int = 80,
) -> tuple[Tensor, dict[str, Any]]:
    """Exact ``_decimal`` saddle-point KKT solver for ill-conditioned ``sigma_is_full=True``."""
    hn = h_len * n_assets
    device = q_d.device
    q_sym = _symmetrize_preserve_diag_fp64(q_d.detach())
    q_abs_max = float(q_sym.abs().amax()) if hn > 0 else 0.0
    q_diag_vals = [float(v) for v in torch.diagonal(q_sym).abs().cpu().tolist() if float(v) > 0.0]
    max_q_lg = _log10_abs_fp64(q_abs_max) if q_abs_max > 0.0 else 0.0
    min_q_lg = min((_log10_abs_fp64(v) for v in q_diag_vals), default=max_q_lg)
    q_span = max(0.0, max_q_lg - min_q_lg)
    prec0 = max(int(min_prec), min(4096, int(math.ceil(q_span)) + 64))
    q_inv_pos = max(0, int(math.ceil(-min_q_lg))) if math.isfinite(min_q_lg) else 0
    x_floor = max(-1800, -345 - min(400, q_inv_pos))
    e_max_2 = math.frexp(q_abs_max)[1] if q_abs_max > 0.0 else 0
    q_d_min = min(q_diag_vals) if q_diag_vals else q_abs_max
    e_min_2 = math.frexp(q_d_min)[1] if q_d_min > 0.0 else e_max_2
    e_mid_2 = (e_max_2 + e_min_2) // 2

    q_list = q_d.detach().cpu().tolist()
    r_list = r_d.detach().cpu().tolist()
    dim_k = hn + h_len

    def _run_at(prec: int) -> tuple[dict[str, Any], list[Decimal], int]:
        ctx_d = _make_dec_ctx(prec)
        with decimal.localcontext(ctx_d):
            D = ctx_d.create_decimal_from_float
            c_sc = _DEC_TWO**e_mid_2
            K_mat: list[list[Decimal]] = [[_DEC_ZERO] * dim_k for _ in range(dim_k)]
            for i in range(hn):
                qi = q_list[i]
                row_i = K_mat[i]
                row_i[i] = D(float(qi[i]))
                for j in range(i + 1, hn):
                    qij = float(qi[j])
                    qji = float(q_list[j][i])
                    if qij != 0.0 or qji != 0.0:
                        dv = (D(qij) + D(qji)) * _DEC_HALF
                        row_i[j] = dv
                        K_mat[j][i] = dv
            for h in range(h_len):
                rh = hn + h
                base = h * n_assets
                row_h = K_mat[rh]
                for ni in range(n_assets):
                    col_i = base + ni
                    K_mat[col_i][rh] = c_sc
                    row_h[col_i] = c_sc
            lu_k, piv_k, dc = _dec_lu_factor(K_mat, zero_floor=x_floor)
            rhs_k = [_DEC_ZERO] * dim_k
            for h in range(h_len):
                base = h * n_assets
                row_rf = [float(r_list[base + ni]) for ni in range(n_assets)]
                if n_assets >= 2 and _is_sterbenz_offset_float(row_rf):
                    r0 = D(row_rf[0])
                    for ni in range(1, n_assets):
                        rhs_k[base + ni] = D(row_rf[ni]) - r0
                else:
                    for ni in range(n_assets):
                        if row_rf[ni] != 0.0:
                            rhs_k[base + ni] = D(row_rf[ni])
            sol, sc = _dec_lu_solve(lu_k, piv_k, rhs_k, zero_floor=x_floor)
            x_dec = sol[:hn]
            st: dict[str, Any] = {
                "prec": prec,
                "h_len": h_len,
                "n_assets": n_assets,
                "hn": hn,
                "dim_k": dim_k,
                "lu_k": lu_k,
                "piv_k": piv_k,
                "diag_cancel": dc,
                "x_dec": x_dec,
                "x_floor": x_floor,
                "q_d": q_d,
                "r_d": r_d,
            }
            return st, x_dec, max(dc, sc)

    prec = prec0
    prev_x: list[Decimal] | None = None
    prev_prec = 0
    cache: dict[str, Any] = {}
    x_dec: list[Decimal] = []
    for _attempt in range(7):
        try:
            cache, x_dec, max_c = _run_at(prec)
        except RuntimeError as exc:
            if "Singular decimal LU system" in str(exc) and prec < 4096:
                prec = min(4096, prec * 2)
                continue
            raise
        neut_bad = False
        if n_assets >= 2:
            with decimal.localcontext(_make_dec_ctx(max(64, prec))):
                for h in range(h_len):
                    base = h * n_assets
                    x_inf = _DEC_ZERO
                    x_sum = _DEC_ZERO
                    for ni in range(n_assets):
                        xv = x_dec[base + ni]
                        ax = abs(xv)
                        if ax > x_inf:
                            x_inf = ax
                        x_sum += xv
                    if x_inf and abs(x_sum) > x_inf * _DEC_NEUT_TOL:
                        neut_bad = True
                        break
        if prev_x is not None:
            dp = prec - prev_prec
            x_dec, conv_x = _dec_snap_exact_zeros(x_dec, prev_x, dp, underflow_floor=x_floor)
            cache["x_dec"] = x_dec
            if conv_x and (not neut_bad) and max_c < prec:
                break
        if (not neut_bad and (prec - max_c) >= 30) or prec >= 4096:
            break
        prev_x, prev_prec = x_dec, prec
        prec = min(4096, max(prec * 2, max_c + 64))

    w_out = torch.tensor(
        [[_dec_to_fp64(x_dec[h * n_assets + ni]) for ni in range(n_assets)] for h in range(h_len)],
        device=device,
        dtype=torch.float64,
    )
    return w_out, cache


class _ExactCoupledNeutralSolveFn(torch.autograd.Function):
    """Exact ``_decimal`` saddle-point KKT forward + implicit adjoint for coupled neutral OW."""

    @staticmethod
    def forward(
        ctx: Any,
        q_mat: Tensor,
        rhs_vec: Tensor,
        h_len: int,
        n_assets: int,
    ) -> Tensor:
        w_out, cache = _coupled_neutral_dec_factor_and_solve(
            q_mat.detach(), rhs_vec.detach(), int(h_len), int(n_assets)
        )
        ctx.kkt_cache = cache
        return w_out

    @staticmethod
    def backward(ctx: Any, grad_w: Tensor) -> tuple[Tensor, Tensor, None, None]:
        cur_c: dict[str, Any] = ctx.kkt_cache
        h_len: int = cur_c["h_len"]
        n_assets: int = cur_c["n_assets"]
        hn: int = cur_c["hn"]
        dim_k: int = cur_c["dim_k"]
        dev = grad_w.device
        gw64 = grad_w.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(gw64).all()):
            return (
                torch.full((hn, hn), float("nan"), device=dev, dtype=torch.float64),
                torch.full((hn,), float("nan"), device=dev, dtype=torch.float64),
                None,
                None,
            )
        gw_list = gw64.reshape(hn).cpu().tolist()
        prev_l: list[Decimal] | None = None
        prev_prec = 0
        lam_dec: list[Decimal] = []
        gq_dec: list[list[Decimal]] = []
        for _attempt in range(7):
            prec = int(cur_c["prec"])
            x_fl = int(cur_c["x_floor"])
            ctx_d = _make_dec_ctx(prec)
            with decimal.localcontext(ctx_d):
                D = ctx_d.create_decimal_from_float
                rhs_k = [_DEC_ZERO] * dim_k
                for h in range(h_len):
                    base = h * n_assets
                    row_gf = [float(gw_list[base + ni]) for ni in range(n_assets)]
                    if n_assets >= 2 and _is_sterbenz_offset_float(row_gf):
                        g0 = D(row_gf[0])
                        for ni in range(1, n_assets):
                            rhs_k[base + ni] = D(row_gf[ni]) - g0
                    else:
                        for ni in range(n_assets):
                            if row_gf[ni] != 0.0:
                                rhs_k[base + ni] = D(row_gf[ni])
                x_dec: list[Decimal] = cur_c["x_dec"]
                max_x_adj = max((v.adjusted() for v in x_dec if v), default=-(10**9))
                l_floor = max(-1800, min(x_fl, -345 - max(0, max_x_adj)))
                sol, sc = _dec_lu_solve(cur_c["lu_k"], cur_c["piv_k"], rhs_k, zero_floor=l_floor)
                lam_dec = sol[:hn]
                neut_bad = False
                if n_assets >= 2:
                    for h in range(h_len):
                        base = h * n_assets
                        l_inf = _DEC_ZERO
                        l_sum = _DEC_ZERO
                        for ni in range(n_assets):
                            lv = lam_dec[base + ni]
                            al = abs(lv)
                            if al > l_inf:
                                l_inf = al
                            l_sum += lv
                        if l_inf and abs(l_sum) > l_inf * _DEC_NEUT_TOL:
                            neut_bad = True
                            break
                g_cancel = 0
                gq_dec = [[_DEC_ZERO] * hn for _ in range(hn)]
                for i in range(hn):
                    li = lam_dec[i]
                    xi = x_dec[i]
                    if li and xi:
                        gq_dec[i][i] = -(li * xi)
                    for j in range(i + 1, hn):
                        lj = lam_dec[j]
                        xj = x_dec[j]
                        t1 = li * xj if (li and xj) else _DEC_ZERO
                        t2 = xi * lj if (xi and lj) else _DEC_ZERO
                        sm = t1 + t2
                        if t1 and t2:
                            te = max(t1.adjusted(), t2.adjusted())
                            cd = _dec_cancel_digits(sm, te, prec, -345)
                            if cd > g_cancel:
                                g_cancel = cd
                        if sm:
                            gv = _DEC_NEG_HALF * sm
                            gq_dec[i][j] = gv
                            gq_dec[j][i] = gv
            max_c = max(int(cur_c["diag_cancel"]), sc, g_cancel)
            if prev_l is not None:
                dp = prec - prev_prec
                lam_dec, conv_l = _dec_snap_exact_zeros(
                    lam_dec, prev_l, dp, underflow_floor=l_floor
                )
                if conv_l and (not neut_bad) and (prec - g_cancel) >= 24 and max_c < prec:
                    break
            if (not neut_bad and (prec - max_c) >= 30) or prec >= 4096:
                break
            prev_l, prev_prec = lam_dec, prec
            next_prec = min(4096, max(prec * 2, max_c + 64))
            _, cur_c = _coupled_neutral_dec_factor_and_solve(
                cur_c["q_d"], cur_c["r_d"], h_len, n_assets, min_prec=next_prec
            )

        grad_rhs = torch.tensor(
            [_dec_to_fp64(lam_dec[i]) for i in range(hn)], device=dev, dtype=torch.float64
        )
        grad_q = torch.tensor(
            [[_dec_to_fp64(gq_dec[i][j]) for j in range(hn)] for i in range(hn)],
            device=dev,
            dtype=torch.float64,
        )
        return grad_q, grad_rhs, None, None


class DifferentiableMultiHorizonOWScheduler(nn.Module):
    """Closed-form FP64 Cholesky & exact Hessian-metric constrained OW multi-horizon scheduler.

    Solves the exact SPD Linear-Quadratic Fredholm system over horizon ``H`` with:
    - Fast diagonal asset-wise Cholesky ($O(B N H^3)$) + exact low-rank Woodbury Cholesky,
    - Exact coupled dense multi-asset Cholesky ($O(B H^3 N^3)$) with individual PD/PSD
      admissibility guards on ``sigma``, ``factor_F``, and ``cross_impact`` (``P1-B5-13``),
    - Exact joint ``HN``-D Hessian-metric constrained QP with active-set KKT polish &
      implicit KKT differentiation when boxes/gross/tradability caps bind (``P1-B5-15``),
    - Fail-closed Tier A ``build_box_constraints_v15`` (``vol_raw`` halt, ``LIMIT_UP``,
      ``LIMIT_DOWN``, CN ``T+1``, router-authorized ``CapacityBridgeBounds``) (``P0-B5-6/7``),
    - Hard internal FM-8 partition isolation (``P0-B5-5``),
    - Single-Zero ``W_out = 0`` baseline blending & ``enabled=False => 0.000e+00`` (``P1-B5-1``).
    """

    def __init__(self, config: MultiHorizonOWConfig | None = None) -> None:
        super().__init__()
        self.config = config or MultiHorizonOWConfig()
        self.enabled = bool(self.config.enabled)

        # Optional Single-Zero residual alpha-schedule refinement over [mu_h, I_prior_h, w0]
        self.res_in_proj = _make_isolated_linear(
            3, int(self.config.residual_hidden_dim), bias=True, dtype=torch.float32
        )
        self.res_out_proj = _make_isolated_linear(
            int(self.config.residual_hidden_dim), 1, bias=False, dtype=torch.float32
        )
        _init_orthogonal_isolated(self.res_in_proj.weight, seed=int(self.config.seed))
        with torch.no_grad():
            self.res_in_proj.bias.zero_()
            self.res_out_proj.weight.zero_()

        # P1-B5-1: Single-Zero W_out = 0 baseline blending gate when baseline_weights is supplied
        self.base_gate_in = _make_isolated_linear(
            3, int(self.config.residual_hidden_dim), bias=True, dtype=torch.float32
        )
        self.base_gate_out = _make_isolated_linear(
            int(self.config.residual_hidden_dim), 1, bias=False, dtype=torch.float32
        )
        _init_orthogonal_isolated(self.base_gate_in.weight, seed=int(self.config.seed) + 17)
        with torch.no_grad():
            self.base_gate_in.bias.fill_(0.25)
            self.base_gate_out.weight.zero_()

    def _build_coupled_q_r(
        self,
        mu_eff: Tensor,  # [B, H, N]
        w0: Tensor,  # [B, N]
        i_prior: Tensor,  # [B, H, N]
        sigma_full: Tensor,  # [B, H, N, N]
        ow_lambda: Tensor,  # [B, N]
        rho: Tensor,  # [B, N]
        gamma_temp: Tensor,  # [B, H, N]
        D: Tensor,  # [H, H]
        cross_impact: Tensor | None,  # [B, N, N]
    ) -> tuple[Tensor, Tensor]:
        """Assemble exact symmetric SPD ``Q [B, HN, HN]`` and linear RHS ``r [B, HN]``."""
        b, h_len, n_assets = mu_eff.shape
        hn = h_len * n_assets
        device = mu_eff.device
        cfg = self.config

        G_self = build_ow_kernel_matrix(h_len, rho, ow_lambda=ow_lambda)  # [B, N, H, H]
        eye_n = torch.eye(n_assets, device=device, dtype=torch.float64)
        eye_h = torch.eye(h_len, device=device, dtype=torch.float64)
        G_5d = torch.einsum("bnpq,nm->bpnqm", G_self, eye_n)
        G_5d = G_5d + torch.einsum("bpn,pq,nm->bpnqm", gamma_temp, eye_h, eye_n)

        if cross_impact is not None:
            lam_c = _symmetrize_preserve_diag_fp64(cross_impact)
            idx_h = torch.arange(h_len, device=device, dtype=torch.float64)
            dist = (idx_h.unsqueeze(1) - idx_h.unsqueeze(0)).abs()
            if float(cfg.cross_resilience) == 0.0:
                T_cross = eye_h
            else:
                T_cross = torch.pow(float(cfg.cross_resilience), dist)
            G_5d = G_5d + torch.einsum("pq,bij->bpiqj", T_cross, lam_c)

        G_full = _symmetrize_preserve_diag_fp64(G_5d.reshape(b, hn, hn))

        D_kron = torch.kron(D, eye_n).unsqueeze(0)  # [1, HN, HN]
        Dt_kron = D_kron.transpose(-1, -2)

        Q_risk = torch.einsum("bpnm,pq->bpnqm", float(cfg.lambda_risk) * sigma_full, eye_h)
        Q = _symmetrize_preserve_diag_fp64(Q_risk.reshape(b, hn, hn) + Dt_kron @ G_full @ D_kron)
        if float(cfg.ridge_eps) > 0.0:
            Q = Q + float(cfg.ridge_eps) * torch.eye(hn, device=device, dtype=torch.float64)
        if not torch.isfinite(Q).all():
            raise ValueError("Assembled OW quadratic matrix Q overflowed to non-finite")

        e1_w0 = torch.zeros((b, h_len, n_assets), device=device, dtype=torch.float64)
        e1_w0[:, 0, :] = w0
        rhs_u = torch.bmm(G_full, e1_w0.reshape(b, hn, 1)) - i_prior.reshape(b, hn, 1)
        rhs = (mu_eff.reshape(b, hn, 1) + torch.bmm(Dt_kron.expand(b, -1, -1), rhs_u)).squeeze(-1)
        return Q, rhs

    def _solve_lq_diagonal_or_woodbury(
        self,
        mu_eff: Tensor,  # [B, H, N]
        w0: Tensor,  # [B, N]
        i_prior: Tensor,  # [B, H, N]
        sigma_diag: Tensor,  # [B, H, N]
        ow_lambda: Tensor,  # [B, N]
        rho: Tensor,  # [B, N]
        gamma_temp: Tensor,  # [B, H, N]
        D: Tensor,  # [H, H]
        factor_B: Tensor | None,  # [B, N, K]
        factor_F: Tensor | None,  # [B, K, K]
    ) -> Tensor:
        """Solve exact multi-horizon LQ system via diagonal Cholesky (+ Woodbury if factor)."""
        b, h_len, n_assets = mu_eff.shape
        device = mu_eff.device
        cfg = self.config

        G_ow = build_ow_kernel_matrix(h_len, rho, ow_lambda=ow_lambda)  # [B, N, H, H]
        eye_h = torch.eye(h_len, device=device, dtype=torch.float64)
        G_tot = G_ow + torch.diag_embed(gamma_temp.transpose(1, 2))  # [B, N, H, H]

        Dt = D.T.unsqueeze(0).unsqueeze(0)  # [1, 1, H, H]
        D_b = D.unsqueeze(0).unsqueeze(0)
        A = float(cfg.lambda_risk) * torch.diag_embed(sigma_diag.transpose(1, 2)) + Dt @ G_tot @ D_b
        if float(cfg.ridge_eps) > 0.0:
            A = A + float(cfg.ridge_eps) * eye_h

        e1_w0 = torch.zeros((b, n_assets, h_len), device=device, dtype=torch.float64)
        e1_w0[:, :, 0] = w0
        g_e1 = torch.matmul(G_tot, e1_w0.unsqueeze(-1)).squeeze(-1)  # [B, N, H]
        rhs_u = g_e1 - i_prior.transpose(1, 2)  # [B, N, H]
        rhs = mu_eff.transpose(1, 2) + torch.matmul(Dt, rhs_u.unsqueeze(-1)).squeeze(
            -1
        )  # [B, N, H]

        lam_r = float(cfg.lambda_risk)
        # P1-B5-14 + P1-B5-15A: When factor_B/F are None OR lam_r == 0.0, factor risk vanishes ->
        # pure diagonal branch WITH anchor-shifted RHS, cross-asset sigma spread guard, explicit
        # |1_N^T w| residual check, and exact _decimal escalation on ill-conditioned slices!
        if factor_B is None or factor_F is None or lam_r == 0.0:
            if not cfg.enforce_neutrality:
                chol_A = torch.linalg.cholesky(A)  # [B, N, H, H]
                return torch.cholesky_solve(rhs.unsqueeze(-1), chol_A).squeeze(-1).transpose(1, 2)
            if n_assets == 1:
                return 0.0 * rhs.transpose(1, 2)
            rhs_eff = _safe_anchor_shift_rhs(rhs, dim=1)
            with torch.no_grad():
                chol_A_ng, info_A_ng = torch.linalg.cholesky_ex(A)
                eye_exp_ng = eye_h.unsqueeze(0).unsqueeze(0).expand(b, n_assets, h_len, h_len)
                safe_cA_ng = torch.where(
                    (info_A_ng == 0).unsqueeze(-1).unsqueeze(-1), chol_A_ng, eye_exp_ng
                )
                Y_ng = torch.cholesky_solve(eye_exp_ng, safe_cA_ng)
                w0_ng = (
                    torch.cholesky_solve(rhs_eff.unsqueeze(-1), safe_cA_ng)
                    .squeeze(-1)
                    .transpose(1, 2)
                )
                S_ng = Y_ng.sum(dim=1)
                S_sym_ng = _symmetrize_preserve_diag_fp64(S_ng)
                chol_S_ng, info_S_ng = torch.linalg.cholesky_ex(S_sym_ng)
                eye_hb = eye_h.unsqueeze(0).expand(b, -1, -1)
                safe_cS_ng = torch.where((info_S_ng == 0).view(b, 1, 1), chol_S_ng, eye_hb)
                nu_ng = torch.cholesky_solve(w0_ng.sum(dim=-1, keepdim=True), safe_cS_ng)
                w_ng = w0_ng - torch.matmul(Y_ng, nu_ng.unsqueeze(1)).squeeze(-1).transpose(1, 2)
                a_diag_ng = torch.diagonal(A, dim1=-2, dim2=-1).abs()
                a_spread_bad = a_diag_ng.amax(dim=(-2, -1)) > (
                    1e8 * a_diag_ng.amin(dim=(-2, -1)).clamp(min=1e-300)
                )
                neut_res_ng = w_ng.sum(dim=-1).abs().amax(dim=-1)
                neut_bad_ng = neut_res_ng > (
                    1e-12 * w_ng.abs().amax(dim=(-2, -1)).clamp(min=1e-300)
                )
                rhs_ovf_ng = ~torch.isfinite(rhs - rhs[:, :1, :]).all(dim=(-2, -1))
                diag_bad_b = (
                    (info_A_ng != 0).any(dim=-1)
                    | (info_S_ng != 0)
                    | (~torch.isfinite(chol_A_ng).all(dim=(-3, -2, -1)))
                    | (~torch.isfinite(Y_ng).all(dim=(-3, -2, -1)))
                    | (~torch.isfinite(S_sym_ng).all(dim=(-2, -1)))
                    | (~torch.isfinite(chol_S_ng).all(dim=(-2, -1)))
                    | (~torch.isfinite(w_ng).all(dim=(-2, -1)))
                    | a_spread_bad
                    | neut_bad_ng
                    | rhs_ovf_ng
                )
                bad_diag = [bi for bi in range(b) if bool(diag_bad_b[bi])]

            def _solve_diag_clean_subset(idx_list: list[int]) -> Tensor:
                idx_t = torch.tensor(idx_list, device=device, dtype=torch.long)
                bs = len(idx_list)
                cA_s = torch.linalg.cholesky(A.index_select(0, idx_t))
                rhs_s = rhs_eff.index_select(0, idx_t)
                eye_s = eye_h.unsqueeze(0).unsqueeze(0).expand(bs, n_assets, h_len, h_len)
                Y_s = torch.cholesky_solve(eye_s, cA_s)
                w0_s = torch.cholesky_solve(rhs_s.unsqueeze(-1), cA_s).squeeze(-1).transpose(1, 2)
                S_s = Y_s.sum(dim=1)
                chol_S_s = torch.linalg.cholesky(_symmetrize_preserve_diag_fp64(S_s))
                nu_s = torch.cholesky_solve(w0_s.sum(dim=-1, keepdim=True), chol_S_s)
                w_s = w0_s - torch.matmul(Y_s, nu_s.unsqueeze(1)).squeeze(-1).transpose(1, 2)
                return _SafeNeutralAnchorOutFn.apply(w_s)

            if not bad_diag:
                return _solve_diag_clean_subset(list(range(b)))
            good_diag = [bi for bi in range(b) if bi not in bad_diag]
            out_diag: list[Tensor | None] = [None] * b
            if good_diag:
                w_gd = _solve_diag_clean_subset(good_diag)
                for pos, bi in enumerate(good_diag):
                    out_diag[bi] = w_gd[pos]
            z_fb = torch.zeros((n_assets, 0), device=device, dtype=torch.float64)
            z_ff = torch.zeros((0, 0), device=device, dtype=torch.float64)
            for bi in bad_diag:
                out_diag[bi] = _ExactWhitenedFactorSolveFn.apply(
                    A[bi], rhs[bi], z_fb, z_ff, 0.0, True
                )
            return torch.stack([t for t in out_diag if t is not None], dim=0)

        k_fac = int(factor_B.shape[-1])
        # P1-B5-14: For N == 1 with enforce_neutrality=True, sum_i w_{h,i} == 0 forces exact w == 0
        # identically with exact finite 0.0 gradients w.r.t. mu, w0, factor_B, factor_F!
        if n_assets == 1 and cfg.enforce_neutrality:
            z_zero = (
                0.0 * rhs.transpose(1, 2)
                + 0.0 * factor_B.sum(dim=(-2, -1), keepdim=True)
                + 0.0 * factor_F.sum(dim=(-2, -1), keepdim=True)
            )
            return z_zero

        def _solve_whitened_factor_exact_single(bi: int) -> Tensor:
            """Exact ``_decimal`` / 106-bit whitened factor solve + implicit adjoint for ``bi``."""
            return _ExactWhitenedFactorSolveFn.apply(
                A[bi],
                rhs[bi],
                factor_B[bi],
                factor_F[bi],
                float(lam_r),
                bool(cfg.enforce_neutrality),
            )

        F_sym = _symmetrize_preserve_diag_fp64(factor_F)
        rhs_eff = _safe_anchor_shift_rhs(rhs, dim=1) if cfg.enforce_neutrality else rhs

        # P1-B5-14 + P1-B5-15A: Pre-check A/Woodbury factorization, cross-asset sigma spread,
        # stationarity residual, AND neutrality residual under torch.no_grad() FIRST so a failed
        # cholesky_ex or overflowing A_inv NEVER enters the autograd graph!
        with torch.no_grad():
            chol_A_ng, info_A_ng = torch.linalg.cholesky_ex(A)
            eye_exp_ng = eye_h.unsqueeze(0).unsqueeze(0).expand(b, n_assets, h_len, h_len)
            safe_cA_ng = torch.where(
                (info_A_ng == 0).unsqueeze(-1).unsqueeze(-1), chol_A_ng, eye_exp_ng
            )
            A_inv_ng = torch.cholesky_solve(eye_exp_ng, safe_cA_ng)

            def _apply_q0_inv_ng(v_bnh: Tensor) -> Tensor:
                return torch.cholesky_solve(v_bnh, safe_cA_ng)

            ut_qinv_u_ng = torch.einsum(
                "bnr,bnpq,bns->bprqs", factor_B, A_inv_ng, factor_B
            ).reshape(b, h_len * k_fac, h_len * k_fac)
            chol_F_ng, info_F_ng = torch.linalg.cholesky_ex(F_sym)
            eye_k = (
                torch.eye(k_fac, device=device, dtype=torch.float64).unsqueeze(0).expand(b, -1, -1)
            )
            safe_cF_ng = torch.where((info_F_ng == 0).view(b, 1, 1), chol_F_ng, eye_k)
            F_inv_ng = torch.cholesky_solve(eye_k, safe_cF_ng)
            cw_inv_ng = torch.zeros(
                (b, h_len, k_fac, h_len, k_fac), device=device, dtype=torch.float64
            )
            for h_idx in range(h_len):
                cw_inv_ng[:, h_idx, :, h_idx, :] = F_inv_ng / lam_r
            M_cap_ng = cw_inv_ng.reshape(b, h_len * k_fac, h_len * k_fac) + ut_qinv_u_ng
            M_sym_ng = _symmetrize_preserve_diag_fp64(M_cap_ng)
            chol_M_ng, info_M_ng = torch.linalg.cholesky_ex(M_sym_ng)
            eye_hk = (
                torch.eye(h_len * k_fac, device=device, dtype=torch.float64)
                .unsqueeze(0)
                .expand(b, -1, -1)
            )
            safe_cM_ng = torch.where((info_M_ng == 0).view(b, 1, 1), chol_M_ng, eye_hk)

            def _apply_q_inv_ng(v_bhn: Tensor) -> Tensor:
                q0_v = (
                    _apply_q0_inv_ng(v_bhn.transpose(1, 2).unsqueeze(-1))
                    .squeeze(-1)
                    .transpose(1, 2)
                )
                ut_v = torch.einsum("bnk,bhn->bhk", factor_B, q0_v).reshape(b, h_len * k_fac, 1)
                z_hk = torch.cholesky_solve(ut_v, safe_cM_ng).reshape(b, h_len, k_fac)
                u_z = torch.einsum("bnk,bhk->bhn", factor_B, z_hk)
                q0_uz = (
                    _apply_q0_inv_ng(u_z.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
                )
                return q0_v - q0_uz

            w0_ng = _apply_q_inv_ng(rhs_eff.transpose(1, 2))
            info_S_ng = torch.zeros((b,), device=device, dtype=torch.int32)
            S_sym_ng = torch.zeros((b, h_len, h_len), device=device, dtype=torch.float64)
            chol_S_ng = eye_h.unsqueeze(0).expand(b, -1, -1)
            s_damped_b = torch.zeros((b,), device=device, dtype=torch.bool)
            neut_bad_b = torch.zeros((b,), device=device, dtype=torch.bool)
            a_spread_b = torch.zeros((b,), device=device, dtype=torch.bool)
            rhs_ovf_b = torch.zeros((b,), device=device, dtype=torch.bool)
            if not cfg.enforce_neutrality:
                w_wb_ng = w0_ng
                nu_ng: Tensor | None = None
            else:
                Y_cols_ng: list[Tensor] = []
                for h_idx in range(h_len):
                    basis = torch.zeros((b, h_len, n_assets), device=device, dtype=torch.float64)
                    basis[:, h_idx, :] = 1.0
                    Y_cols_ng.append(_apply_q_inv_ng(basis))
                Y_stack_ng = torch.stack(Y_cols_ng, dim=-1)
                S_ng = Y_stack_ng.sum(dim=2)
                S_sym_ng = _symmetrize_preserve_diag_fp64(S_ng)
                chol_S_ng, info_S_ng = torch.linalg.cholesky_ex(S_sym_ng)
                eye_hb = eye_h.unsqueeze(0).expand(b, -1, -1)
                safe_cS_ng = torch.where((info_S_ng == 0).view(b, 1, 1), chol_S_ng, eye_hb)
                nu_ng = torch.cholesky_solve(w0_ng.sum(dim=-1, keepdim=True), safe_cS_ng)
                w_wb_ng = w0_ng - torch.einsum("bhnj,bjm->bhn", Y_stack_ng, nu_ng)
                a_sum_diag = (
                    torch.diagonal(A_inv_ng.sum(dim=1), dim1=-2, dim2=-1).abs().amax(dim=-1)
                )
                cS_min_diag = torch.diagonal(chol_S_ng, dim1=-2, dim2=-1).abs().amin(dim=-1)
                s_damped_b = cS_min_diag <= (1e-3 * torch.sqrt(a_sum_diag.clamp(min=0.0)))
                neut_res_b = w_wb_ng.sum(dim=-1).abs().amax(dim=-1)
                neut_bad_b = neut_res_b > (
                    1e-12 * w_wb_ng.abs().amax(dim=(-2, -1)).clamp(min=1e-300)
                )
                a_diag_ng = torch.diagonal(A, dim1=-2, dim2=-1).abs()
                a_spread_b = a_diag_ng.amax(dim=(-2, -1)) > (
                    1e8 * a_diag_ng.amin(dim=(-2, -1)).clamp(min=1e-300)
                )
                rhs_ovf_b = ~torch.isfinite(rhs - rhs[:, :1, :]).all(dim=(-2, -1))

            aw = torch.matmul(A, w_wb_ng.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
            bt_w = torch.einsum("bnk,bhn->bhk", factor_B, w_wb_ng)
            f_btw = torch.einsum("bkl,bhl->bhk", F_sym, bt_w)
            fac_w = lam_r * torch.einsum("bnk,bhk->bhn", factor_B, f_btw)
            lhs_w = aw + fac_w + (nu_ng if nu_ng is not None else 0.0)
            rhs_bhn = rhs_eff.transpose(1, 2)
            res_num_b = (lhs_w - rhs_bhn).abs().amax(dim=(-2, -1))
            res_den_b = (
                aw.abs().amax(dim=(-2, -1))
                + fac_w.abs().amax(dim=(-2, -1))
                + rhs_bhn.abs().amax(dim=(-2, -1))
            ).clamp(min=1e-30)
            cw_inv_diag = torch.diagonal(
                cw_inv_ng.reshape(b, h_len * k_fac, h_len * k_fac), dim1=-2, dim2=-1
            ).abs()
            ut_diag = torch.diagonal(ut_qinv_u_ng, dim1=-2, dim2=-1).abs()
            wb_cancel_b = (ut_diag > (1e8 * cw_inv_diag.clamp(min=1e-300))).any(dim=-1)
            cF_diag = torch.diagonal(chol_F_ng, dim1=-2, dim2=-1).abs()
            cM_diag = torch.diagonal(chol_M_ng, dim1=-2, dim2=-1).abs()
            wb_ill_b = (cF_diag.amin(dim=-1) <= (1e-5 * cF_diag.amax(dim=-1))) | (
                cM_diag.amin(dim=-1) <= (1e-5 * cM_diag.amax(dim=-1))
            )
            # P1-B5-14 + P1-B5-15A: PyTorch CPU cholesky_ex([[+inf]]) returns info==0! Enforce
            # explicit finiteness on all factors + conditioning + neutrality guards.
            wb_bad_b = (
                (info_A_ng != 0).any(dim=-1)
                | (info_F_ng != 0)
                | (info_M_ng != 0)
                | (info_S_ng != 0)
                | (~torch.isfinite(chol_A_ng).all(dim=(-3, -2, -1)))
                | (~torch.isfinite(A_inv_ng).all(dim=(-3, -2, -1)))
                | (~torch.isfinite(F_sym).all(dim=(-2, -1)))
                | (~torch.isfinite(chol_F_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(F_inv_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(ut_qinv_u_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(M_sym_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(chol_M_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(S_sym_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(chol_S_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(w_wb_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(res_num_b))
                | (~torch.isfinite(res_den_b))
                | wb_cancel_b
                | wb_ill_b
                | s_damped_b
                | neut_bad_b
                | a_spread_b
                | rhs_ovf_b
                | (res_num_b > (1e-10 * res_den_b))
            )
            bad_list = [bi for bi in range(b) if bool(wb_bad_b[bi])]

        def _solve_woodbury_clean_subset(idx_list: list[int]) -> Tensor:
            idx_t = torch.tensor(idx_list, device=device, dtype=torch.long)
            bs = len(idx_list)
            fb_s = factor_B.index_select(0, idx_t)
            ff_s = F_sym.index_select(0, idx_t)
            cA_s = torch.linalg.cholesky(A.index_select(0, idx_t))
            eye_s = eye_h.unsqueeze(0).unsqueeze(0).expand(bs, n_assets, h_len, h_len)
            ai_s = torch.cholesky_solve(eye_s, cA_s)
            rhs_s = rhs_eff.index_select(0, idx_t)

            def _q0_inv_s(x_nhm: Tensor) -> Tensor:
                return torch.cholesky_solve(x_nhm, cA_s)

            ut_qinv_u_s = torch.einsum("bnr,bnpq,bns->bprqs", fb_s, ai_s, fb_s).reshape(
                bs, h_len * k_fac, h_len * k_fac
            )
            chol_F_s = torch.linalg.cholesky(ff_s)
            eye_ks = (
                torch.eye(k_fac, device=device, dtype=torch.float64).unsqueeze(0).expand(bs, -1, -1)
            )
            F_inv_s = torch.cholesky_solve(eye_ks, chol_F_s)
            cw_inv_s = torch.zeros(
                (bs, h_len, k_fac, h_len, k_fac), device=device, dtype=torch.float64
            )
            for h_idx in range(h_len):
                cw_inv_s[:, h_idx, :, h_idx, :] = F_inv_s / lam_r
            M_cap_s = cw_inv_s.reshape(bs, h_len * k_fac, h_len * k_fac) + ut_qinv_u_s
            chol_M_s = torch.linalg.cholesky(_symmetrize_preserve_diag_fp64(M_cap_s))

            def _q_inv_s(v_bhn: Tensor) -> Tensor:
                q0_v = _q0_inv_s(v_bhn.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
                ut_v = torch.einsum("bnk,bhn->bhk", fb_s, q0_v).reshape(bs, h_len * k_fac, 1)
                z_hk = torch.cholesky_solve(ut_v, chol_M_s).reshape(bs, h_len, k_fac)
                u_z = torch.einsum("bnk,bhk->bhn", fb_s, z_hk)
                q0_uz = _q0_inv_s(u_z.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
                return q0_v - q0_uz

            w0_s = _q_inv_s(rhs_s.transpose(1, 2))
            if not cfg.enforce_neutrality:
                return w0_s
            Y_cols_s: list[Tensor] = []
            for h_idx in range(h_len):
                basis = torch.zeros((bs, h_len, n_assets), device=device, dtype=torch.float64)
                basis[:, h_idx, :] = 1.0
                Y_cols_s.append(_q_inv_s(basis))
            Y_stack_s = torch.stack(Y_cols_s, dim=-1)
            S_s = Y_stack_s.sum(dim=2)
            chol_S_s = torch.linalg.cholesky(_symmetrize_preserve_diag_fp64(S_s))
            nu_s = torch.cholesky_solve(w0_s.sum(dim=-1, keepdim=True), chol_S_s)
            w_s = w0_s - torch.einsum("bhnj,bjm->bhn", Y_stack_s, nu_s)
            return _SafeNeutralAnchorOutFn.apply(w_s)

        if not bad_list:
            return _solve_woodbury_clean_subset(list(range(b)))
        good_list = [bi for bi in range(b) if bi not in bad_list]
        out_slices: list[Tensor | None] = [None] * b
        if good_list:
            w_good = _solve_woodbury_clean_subset(good_list)
            for pos, bi in enumerate(good_list):
                out_slices[bi] = w_good[pos]
        for bi in bad_list:
            out_slices[bi] = _solve_whitened_factor_exact_single(bi)
        return torch.stack([t for t in out_slices if t is not None], dim=0)

    def _solve_lq_coupled_from_qr(
        self,
        Q: Tensor,  # [B, HN, HN]
        rhs: Tensor,  # [B, HN]
        h_len: int,
        n_assets: int,
    ) -> Tensor:
        """Solve exact coupled HN x HN SPD multi-horizon LQ system from assembled ``(Q, rhs)``."""
        b = int(Q.shape[0])
        hn = h_len * n_assets
        device = Q.device
        if not self.config.enforce_neutrality:
            chol_Q = torch.linalg.cholesky(Q)
            x0 = torch.cholesky_solve(rhs.unsqueeze(-1), chol_Q)  # [B, HN, 1]
            return x0.reshape(b, h_len, n_assets)
        if n_assets == 1:
            return 0.0 * rhs.reshape(b, h_len, n_assets)

        rhs_bhn = rhs.reshape(b, h_len, n_assets)
        rhs_eff = _safe_anchor_shift_rhs(rhs_bhn, dim=2).reshape(b, hn)
        C = torch.kron(
            torch.eye(h_len, device=device, dtype=torch.float64),
            torch.ones((1, n_assets), device=device, dtype=torch.float64),
        )  # [H, HN]

        with torch.no_grad():
            Q_sym_ng = _symmetrize_preserve_diag_fp64(Q)
            chol_Q_ng, info_Q_ng = torch.linalg.cholesky_ex(Q_sym_ng)
            eye_hn = (
                torch.eye(hn, device=device, dtype=torch.float64).unsqueeze(0).expand(b, -1, -1)
            )
            safe_cQ_ng = torch.where((info_Q_ng == 0).view(b, 1, 1), chol_Q_ng, eye_hn)
            x0_ng = torch.cholesky_solve(rhs_eff.unsqueeze(-1), safe_cQ_ng)
            C_exp_ng = C.unsqueeze(0).expand(b, -1, -1)
            Y_ng = torch.cholesky_solve(C.T.unsqueeze(0).expand(b, -1, -1), safe_cQ_ng)
            S_ng = torch.bmm(C_exp_ng, Y_ng)
            S_sym_ng = _symmetrize_preserve_diag_fp64(S_ng)
            chol_S_ng, info_S_ng = torch.linalg.cholesky_ex(S_sym_ng)
            eye_hb = (
                torch.eye(h_len, device=device, dtype=torch.float64).unsqueeze(0).expand(b, -1, -1)
            )
            safe_cS_ng = torch.where((info_S_ng == 0).view(b, 1, 1), chol_S_ng, eye_hb)
            nu_ng = torch.cholesky_solve(torch.bmm(C_exp_ng, x0_ng), safe_cS_ng)
            w_ng = (x0_ng - torch.bmm(Y_ng, nu_ng)).reshape(b, h_len, n_assets)
            q_diag = torch.diagonal(Q_sym_ng, dim1=-2, dim2=-1).abs()
            q_spread_bad = q_diag.amax(dim=-1) > (1e8 * q_diag.amin(dim=-1).clamp(min=1e-300))
            cQ_diag = torch.diagonal(chol_Q_ng, dim1=-2, dim2=-1).abs()
            q_ill_bad = cQ_diag.amin(dim=-1) <= (1e-5 * cQ_diag.amax(dim=-1))
            neut_res = w_ng.sum(dim=-1).abs().amax(dim=-1)
            neut_bad = neut_res > (1e-12 * w_ng.abs().amax(dim=(-2, -1)).clamp(min=1e-300))
            rhs_ovf = ~torch.isfinite(rhs_bhn - rhs_bhn[:, :, :1]).all(dim=(-2, -1))
            can_dec = (
                (hn + h_len <= 256)
                & torch.isfinite(Q).all(dim=(-2, -1))
                & torch.isfinite(rhs).all(dim=-1)
            )
            bad_b = can_dec & (
                (info_Q_ng != 0)
                | (info_S_ng != 0)
                | (~torch.isfinite(chol_Q_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(Y_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(S_sym_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(chol_S_ng).all(dim=(-2, -1)))
                | (~torch.isfinite(w_ng).all(dim=(-2, -1)))
                | q_spread_bad
                | q_ill_bad
                | neut_bad
                | rhs_ovf
            )
            bad_list = [bi for bi in range(b) if bool(bad_b[bi])]

        def _solve_coupled_clean_subset(idx_list: list[int]) -> Tensor:
            idx_t = torch.tensor(idx_list, device=device, dtype=torch.long)
            bs = len(idx_list)
            chol_Q_s = torch.linalg.cholesky(Q.index_select(0, idx_t))
            x0_s = torch.cholesky_solve(rhs_eff.index_select(0, idx_t).unsqueeze(-1), chol_Q_s)
            Ct_s = C.T.unsqueeze(0).expand(bs, -1, -1)
            C_s = C.unsqueeze(0).expand(bs, -1, -1)
            Y_s = torch.cholesky_solve(Ct_s, chol_Q_s)
            S_s = torch.bmm(C_s, Y_s)
            c_x0_s = torch.bmm(C_s, x0_s)
            nu_s = torch.cholesky_solve(
                c_x0_s, torch.linalg.cholesky(_symmetrize_preserve_diag_fp64(S_s))
            )
            w_s = (x0_s - torch.bmm(Y_s, nu_s)).reshape(bs, h_len, n_assets)
            return _SafeNeutralAnchorOutFn.apply(w_s)

        if not bad_list:
            return _solve_coupled_clean_subset(list(range(b)))
        good_list = [bi for bi in range(b) if bi not in bad_list]
        out_slices: list[Tensor | None] = [None] * b
        if good_list:
            w_good = _solve_coupled_clean_subset(good_list)
            for pos, bi in enumerate(good_list):
                out_slices[bi] = w_good[pos]
        for bi in bad_list:
            out_slices[bi] = _ExactCoupledNeutralSolveFn.apply(Q[bi], rhs[bi], h_len, n_assets)
        return torch.stack([t for t in out_slices if t is not None], dim=0)

    def _forward_single_partition(
        self,
        mu64: Tensor,  # [B, H, N]
        w064: Tensor,  # [B, N]
        *,
        i064: Tensor,  # [B, N]
        sigma_diag: Tensor | None,
        sigma_full: Tensor | None,
        fb64: Tensor | None,
        ff64: Tensor | None,
        rho64: Tensor,  # [B, N]
        lam64: Tensor,  # [B, N]
        gam64: Tensor,  # [B, H, N]
        ci64: Tensor | None,
        tradability_bits_bh: np.ndarray | None,  # [B, H, N] uint32 or None
        vol_raw_bh: np.ndarray | None,  # [B, H, N] float64 or None
        lbt: Tensor,  # [B, N]
        has_locked_buy: bool,
        is_cn_t1: bool,
        cap_lo_bn: Tensor,  # [B, N]
        cap_hi_bn: Tensor,  # [B, N]
        baseline_weights_64: Tensor | None,  # [B, H, N] or None
        partition_gross_cap: float,
        out_dtype: torch.dtype = torch.float64,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Execute full OW solve on a single homogeneous FM-8 partition."""
        b, h_len, n_assets = mu64.shape
        device = mu64.device
        cfg = self.config

        steps_1h = torch.arange(1, h_len + 1, device=device, dtype=torch.float64).view(1, h_len, 1)
        i_prior = torch.pow(rho64.unsqueeze(1), steps_1h) * i064.unsqueeze(1)  # [B, H, N]

        # Single-Zero W_out=0 learned alpha-schedule refinement (exact 0.0 at step 0!)
        res_feats = torch.stack(
            (
                torch.tanh(mu64),
                torch.tanh(i_prior),
                torch.tanh(w064.unsqueeze(1).expand(b, h_len, n_assets)),
            ),
            dim=-1,
        )
        h_r = torch.tanh(
            F.linear(
                res_feats,
                self.res_in_proj.weight.to(device=device, dtype=torch.float64),
                self.res_in_proj.bias.to(device=device, dtype=torch.float64),
            )
        )
        delta_mu = F.linear(
            h_r, self.res_out_proj.weight.to(device=device, dtype=torch.float64)
        ).squeeze(-1)
        mu_eff = mu64 + delta_mu

        D = torch.as_tensor(build_difference_operator(h_len), device=device, dtype=torch.float64)

        use_coupled = (sigma_full is not None) or (ci64 is not None)
        Q_dense: Tensor | None = None
        rhs_dense: Tensor | None = None
        sigma_eff_full: Tensor | None = sigma_full

        if use_coupled:
            if sigma_eff_full is None:
                if sigma_diag is None:
                    raise RuntimeError("sigma_diag unexpectedly None")
                sigma_eff_full = torch.diag_embed(sigma_diag)
            # P1-B5-14: Fold factor_B @ factor_F @ factor_B^T into coupled sigma_eff_full!
            if fb64 is not None and ff64 is not None:
                fac_cov = torch.einsum("bnk,bkl,bml->bnm", fb64, ff64, fb64)
                sigma_eff_full = sigma_eff_full + fac_cov.unsqueeze(1)
            Q_dense, rhs_dense = self._build_coupled_q_r(
                mu_eff, w064, i_prior, sigma_eff_full, lam64, rho64, gam64, D, ci64
            )
            w_unc = self._solve_lq_coupled_from_qr(Q_dense, rhs_dense, h_len, n_assets)
        else:
            if sigma_diag is None:
                raise RuntimeError("sigma_diag unexpectedly None")
            w_unc = self._solve_lq_diagonal_or_woodbury(
                mu_eff, w064, i_prior, sigma_diag, lam64, rho64, gam64, D, fb64, ff64
            )

        neut_res = torch.zeros((), device=device, dtype=torch.float64)
        box_res = torch.zeros((), device=device, dtype=torch.float64)
        gross_res = torch.zeros((), device=device, dtype=torch.float64)
        kkt_res = torch.zeros((), device=device, dtype=torch.float64)

        if not cfg.apply_box_projection:
            w_proj = w_unc
            with torch.no_grad():
                if cfg.enforce_neutrality:
                    neut_res = w_proj.sum(dim=-1).abs().amax()
        else:
            # Build per-step hard box bounds + Tier A exchange-law tradability bounds (P0-B5-6)
            box_lo_all = cap_lo_bn.unsqueeze(1).expand(b, h_len, n_assets).clone()
            box_hi_all = cap_hi_bn.unsqueeze(1).expand(b, h_len, n_assets).clone()
            trade_lo_tail: Tensor | None = None
            trade_hi_tail: Tensor | None = None
            has_tail_trade_limits = False

            has_exchange_law = (
                (tradability_bits_bh is not None)
                or (vol_raw_bh is not None)
                or is_cn_t1
                or has_locked_buy
            )
            law_lo_0_save: Tensor | None = None
            law_hi_0_save: Tensor | None = None
            halted_0_save: Tensor | None = None
            if has_exchange_law:
                tr_lo_list: list[Tensor] = []
                tr_hi_list: list[Tensor] = []
                for h_idx in range(h_len):
                    u_lo_rows: list[Tensor] = []
                    u_hi_rows: list[Tensor] = []
                    for bi in range(b):
                        tb_bh = (
                            tradability_bits_bh[bi, h_idx]
                            if tradability_bits_bh is not None
                            else np.zeros(n_assets, dtype=np.uint32)
                        )
                        v_bh = vol_raw_bh[bi, h_idx] if vol_raw_bh is not None else None
                        locked_b = (
                            lbt[bi].detach().cpu().numpy() if h_idx == 0 else np.zeros(n_assets)
                        )
                        w_ref_np = (
                            w064[bi].detach().cpu().numpy()
                            if h_idx == 0
                            else np.zeros(n_assets, dtype=np.float64)
                        )
                        u_lo_np, u_hi_np = build_box_constraints_v15(
                            w_ref_np,
                            tb_bh,
                            base_u_min=-1e9,
                            base_u_max=1e9,
                            vol_raw=v_bh,
                            w_locked_buy_today=locked_b,
                            is_cn_t1=bool(is_cn_t1 and h_idx == 0),
                        )
                        u_lo_rows.append(
                            torch.as_tensor(u_lo_np, device=device, dtype=torch.float64)
                        )
                        u_hi_rows.append(
                            torch.as_tensor(u_hi_np, device=device, dtype=torch.float64)
                        )
                    u_lo_t = torch.stack(u_lo_rows, dim=0)  # [B, N]
                    u_hi_t = torch.stack(u_hi_rows, dim=0)  # [B, N]

                    if h_idx == 0:
                        if is_cn_t1:
                            sellable = torch.clamp(w064 - lbt, min=0.0)
                            u_lo_t = torch.maximum(u_lo_t, -sellable)
                        halted_0 = (u_lo_t == 0.0) & (u_hi_t == 0.0)
                        law_lo_0 = w064 + u_lo_t
                        law_hi_0 = w064 + u_hi_t
                        law_lo_0_save = law_lo_0
                        law_hi_0_save = law_hi_0
                        halted_0_save = halted_0
                        lo_int = torch.maximum(box_lo_all[:, 0, :], law_lo_0)
                        hi_int = torch.minimum(box_hi_all[:, 0, :], law_hi_0)
                        # P0-B5-6: Strict zero-tolerance directional conflict check (NEVER widen
                        # LIMIT_UP / LIMIT_DOWN bounds via maximum on 2^-42 inversions!)
                        conflict = (~halted_0) & (lo_int > hi_int)
                        if bool(conflict.any()):
                            if cfg.conflict_policy == "raise":
                                raise ValueError(
                                    "HARD_EXECUTION_CONFLICT: box/capacity bounds conflict with "
                                    "exchange tradability limits (LIMIT_UP/LIMIT_DOWN/CN_T1)"
                                )
                            # hold_lawful: hold strictly at w0 on conflicting coordinates (0 trade!)
                            lo_int = torch.where(conflict, w064, lo_int)
                            hi_int = torch.where(conflict, w064, hi_int)
                        # Halted assets physically lock strictly at w0
                        box_lo_all[:, 0, :] = torch.where(halted_0, w064, lo_int)
                        box_hi_all[:, 0, :] = torch.where(halted_0, w064, hi_int)
                    else:
                        # Propagate exact locked holds across consecutive halted steps (exact!)
                        prev_locked = box_hi_all[:, h_idx - 1, :] <= box_lo_all[:, h_idx - 1, :]
                        halted_h = (u_lo_t == 0.0) & (u_hi_t == 0.0)
                        prop_lock = prev_locked & halted_h
                        if bool(prop_lock.any()):
                            prev_val = box_lo_all[:, h_idx - 1, :]
                            box_lo_all[:, h_idx, :] = torch.where(
                                prop_lock, prev_val, box_lo_all[:, h_idx, :]
                            )
                            box_hi_all[:, h_idx, :] = torch.where(
                                prop_lock, prev_val, box_hi_all[:, h_idx, :]
                            )
                            u_lo_t = torch.where(prop_lock, torch.full_like(u_lo_t, -1e9), u_lo_t)
                            u_hi_t = torch.where(prop_lock, torch.full_like(u_hi_t, 1e9), u_hi_t)
                        if bool(((u_lo_t > -1e8) | (u_hi_t < 1e8)).any()):
                            has_tail_trade_limits = True
                        tr_lo_list.append(u_lo_t)
                        tr_hi_list.append(u_hi_t)

                if has_tail_trade_limits and tr_lo_list:
                    trade_lo_tail = torch.stack(tr_lo_list, dim=1)  # [B, H-1, N]
                    trade_hi_tail = torch.stack(tr_hi_list, dim=1)  # [B, H-1, N]

            # Check whether unconstrained solution is already strictly feasible (fast path!)
            # P0-B5-6: ZERO tolerance on exchange-law directional/halt locks (never admit 1e-12
            # illegal buy/sell on LIMIT_UP/LIMIT_DOWN/halt)!
            with torch.no_grad():
                bv_u = (
                    torch.clamp(w_unc - box_hi_all, min=0.0)
                    + torch.clamp(box_lo_all - w_unc, min=0.0)
                ).amax()
                gv_u = torch.clamp(
                    w_unc.abs().sum(dim=-1) - float(partition_gross_cap), min=0.0
                ).amax()
                nv_u = (
                    w_unc.sum(dim=-1).abs().amax()
                    if cfg.enforce_neutrality
                    else torch.zeros((), device=device, dtype=torch.float64)
                )
                tv_u = torch.zeros((), device=device, dtype=torch.float64)
                strict_law_viol_u = False
                if halted_0_save is not None and bool(halted_0_save.any()):
                    if bool(((w_unc[:, 0, :] - w064) != 0.0)[halted_0_save].any()):
                        strict_law_viol_u = True
                if law_lo_0_save is not None and law_hi_0_save is not None:
                    if bool(
                        (w_unc[:, 0, :] < law_lo_0_save).any()
                        or (w_unc[:, 0, :] > law_hi_0_save).any()
                    ):
                        strict_law_viol_u = True
                if trade_lo_tail is not None and trade_hi_tail is not None and h_len > 1:
                    d_u = w_unc[:, 1:, :] - w_unc[:, :-1, :]
                    tv_u = (
                        torch.clamp(d_u - trade_hi_tail, min=0.0)
                        + torch.clamp(trade_lo_tail - d_u, min=0.0)
                    ).amax()
                    if bool((d_u < trade_lo_tail).any() or (d_u > trade_hi_tail).any()):
                        strict_law_viol_u = True
                unc_is_feasible = (not strict_law_viol_u) and bool(
                    (bv_u <= 1e-14) and (gv_u <= 1e-14) and (nv_u <= 1e-14) and (tv_u == 0.0)
                )

            if unc_is_feasible:
                w_proj = w_unc
                kkt_res = torch.zeros((), device=device, dtype=torch.float64)
            else:
                # P1-B5-15: Exact joint HN-D Hessian-metric constrained OW QP!
                if Q_dense is None or rhs_dense is None:
                    if sigma_diag is None:
                        raise RuntimeError("sigma_diag unexpectedly None")
                    s_full_qp = torch.diag_embed(sigma_diag)
                    if fb64 is not None and ff64 is not None:
                        fac_cov = torch.einsum("bnk,bkl,bml->bnm", fb64, ff64, fb64)
                        s_full_qp = s_full_qp + fac_cov.unsqueeze(1)
                    Q_dense, rhs_dense = self._build_coupled_q_r(
                        mu_eff, w064, i_prior, s_full_qp, lam64, rho64, gam64, D, ci64
                    )
                w_proj, kkt_res = _ImplicitBoxNeutralGrossQPFn.apply(
                    Q_dense,
                    rhs_dense,
                    box_lo_all,
                    box_hi_all,
                    w_unc,
                    cfg.enforce_neutrality,
                    float(partition_gross_cap),
                    True,
                    trade_lo_tail,
                    trade_hi_tail,
                )

        # P1-B5-1 & P0-B5-6: Validate baseline_weights compatibility BEFORE blending, reproject if
        # trained gate extrapolates, and ALWAYS verify hard constraints on emitted trades!
        if baseline_weights_64 is not None:
            if cfg.apply_box_projection:
                with torch.no_grad():
                    bw_box_v = (
                        torch.clamp(baseline_weights_64 - box_hi_all, min=0.0)
                        + torch.clamp(box_lo_all - baseline_weights_64, min=0.0)
                    ).amax()
                    bw_gross_v = torch.clamp(
                        baseline_weights_64.abs().sum(dim=-1) - float(partition_gross_cap), min=0.0
                    ).amax()
                    bw_neut_v = (
                        baseline_weights_64.sum(dim=-1).abs().amax()
                        if cfg.enforce_neutrality
                        else torch.zeros((), device=device, dtype=torch.float64)
                    )
                    bw_tr_v = torch.zeros((), device=device, dtype=torch.float64)
                    if trade_lo_tail is not None and trade_hi_tail is not None and h_len > 1:
                        bd_u = baseline_weights_64[:, 1:, :] - baseline_weights_64[:, :-1, :]
                        bw_tr_v = (
                            torch.clamp(bd_u - trade_hi_tail, min=0.0)
                            + torch.clamp(trade_lo_tail - bd_u, min=0.0)
                        ).amax()
                    bw_law_viol = False
                    if halted_0_save is not None and bool(halted_0_save.any()):
                        if bool(
                            ((baseline_weights_64[:, 0, :] - w064) != 0.0)[halted_0_save].any()
                        ):
                            bw_law_viol = True
                    if law_lo_0_save is not None and law_hi_0_save is not None:
                        if bool(
                            (baseline_weights_64[:, 0, :] < law_lo_0_save - 1e-14).any()
                            or (baseline_weights_64[:, 0, :] > law_hi_0_save + 1e-14).any()
                        ):
                            bw_law_viol = True
                    if (
                        bw_law_viol
                        or float(bw_box_v) > 1e-11
                        or float(bw_gross_v) > 1e-11
                        or float(bw_neut_v) > 1e-11
                        or float(bw_tr_v) > 1e-11
                    ):
                        raise ValueError(
                            "INCOMPATIBLE_BASELINE_WEIGHTS: baseline_weights violates hard "
                            "execution, tradability, box, neutrality, or gross_cap constraints"
                        )

            diff_bw = w_proj - baseline_weights_64
            g_feats = torch.stack(
                (
                    torch.tanh(mu64),
                    torch.tanh(diff_bw),
                    torch.tanh(w064.unsqueeze(1).expand(b, h_len, n_assets)),
                ),
                dim=-1,
            )  # [B, H, N, 3]
            h_g = torch.tanh(
                F.linear(
                    g_feats,
                    self.base_gate_in.weight.to(device=device, dtype=torch.float64),
                    self.base_gate_in.bias.to(device=device, dtype=torch.float64),
                )
            )
            alpha_g = torch.tanh(
                F.linear(h_g, self.base_gate_out.weight.to(device=device, dtype=torch.float64))
                .squeeze(-1)
                .mean(dim=-1, keepdim=True)
            )  # [B, H, 1] -> exact 0.0 at step 0!
            w_cand_b = baseline_weights_64 + alpha_g * diff_bw
            if cfg.apply_box_projection:
                with torch.no_grad():
                    # P0-B5-6: Recheck ALL steps (including tail trade/halt constraints & neutrality
                    # under horizon-varying gates!) — convex combinations of feasible schedules can
                    # break inter-step halts when alpha_g[h] != alpha_g[h-1]!
                    tail_viol_b = False
                    if trade_lo_tail is not None and trade_hi_tail is not None and h_len > 1:
                        du_b = w_cand_b[:, 1:, :] - w_cand_b[:, :-1, :]
                        tail_viol_b = bool(
                            (du_b < trade_lo_tail).any() or (du_b > trade_hi_tail).any()
                        )
                    law0_viol_b = False
                    if halted_0_save is not None and bool(halted_0_save.any()):
                        if bool(((w_cand_b[:, 0, :] - w064) != 0.0)[halted_0_save].any()):
                            law0_viol_b = True
                    if law_lo_0_save is not None and law_hi_0_save is not None:
                        if bool(
                            (w_cand_b[:, 0, :] < law_lo_0_save).any()
                            or (w_cand_b[:, 0, :] > law_hi_0_save).any()
                        ):
                            law0_viol_b = True
                    neut_viol_b = (
                        bool((w_cand_b.sum(dim=-1).abs() > 1e-13).any())
                        if cfg.enforce_neutrality
                        else False
                    )
                    need_rp_b = bool(
                        tail_viol_b
                        or law0_viol_b
                        or neut_viol_b
                        or (alpha_g < 0.0).any()
                        or (alpha_g > 1.0).any()
                        or (w_cand_b > box_hi_all + 1e-14).any()
                        or (w_cand_b < box_lo_all - 1e-14).any()
                        or (w_cand_b.abs().sum(dim=-1) > float(partition_gross_cap) + 1e-14).any()
                    )
                if need_rp_b:
                    w_proj = _project_ow_feasible_batch(
                        w_cand_b,
                        box_lo_all,
                        box_hi_all,
                        market_neutral=cfg.enforce_neutrality,
                        gross_cap=float(partition_gross_cap),
                        strict_feasibility=True,
                        trade_lo_tail=trade_lo_tail,
                        trade_hi_tail=trade_hi_tail,
                    )
                else:
                    w_proj = w_cand_b
            else:
                w_proj = w_cand_b

        # Exact trade trajectory U = D W - e_1 w_0^T and OW impact evolution
        w_prev_all = torch.cat([w064.unsqueeze(1), w_proj[:, :-1, :]], dim=1)
        trades64 = w_proj - w_prev_all

        # P0-B5-6: Certify ALL residuals & exchange-law bounds across EVERY step h=0..H-1 on BOTH
        # internal FP64 AND the ACTUAL published out_dtype (literal 0.0 halt trades, truthful FP32
        # box_res/neut_res/gross_res, and exact step-0 + tail exchange-law bounds)!
        with torch.no_grad():
            w_pub_p = w_proj.to(dtype=out_dtype)
            w0_pub_p = w064.to(dtype=out_dtype)
            w_prev_pub_p = torch.cat([w0_pub_p.unsqueeze(1), w_pub_p[:, :-1, :]], dim=1)
            trades_pub_p = w_pub_p - w_prev_pub_p
            w_pub_p64 = w_pub_p.to(dtype=torch.float64)
            trades_pub_p64 = trades_pub_p.to(dtype=torch.float64)

            if cfg.enforce_neutrality:
                neut_res = w_pub_p64.sum(dim=-1).abs().amax()
            if cfg.apply_box_projection:
                box_res = (
                    torch.clamp(w_pub_p64 - box_hi_all, min=0.0)
                    + torch.clamp(box_lo_all - w_pub_p64, min=0.0)
                ).amax()
                gross_res = torch.clamp(
                    w_pub_p64.abs().sum(dim=-1) - float(partition_gross_cap), min=0.0
                ).amax()
                # Strict post-emission certification of step-0 AND tail exchange-law bounds
                # directly on BOTH FP64 and published out_dtype!
                if halted_0_save is not None and bool(halted_0_save.any()):
                    if bool((trades64[:, 0, :] != 0.0)[halted_0_save].any()) or bool(
                        (trades_pub_p[:, 0, :] != 0.0)[halted_0_save].any()
                    ):
                        raise ValueError(
                            "HARD_EXECUTION_VIOLATION: emitted schedule traded a halted asset (h=0)"
                        )
                if law_lo_0_save is not None and law_hi_0_save is not None:
                    if bool(
                        (w_proj[:, 0, :] < law_lo_0_save - 1e-14).any()
                        or (w_proj[:, 0, :] > law_hi_0_save + 1e-14).any()
                        or (w_pub_p64[:, 0, :] < law_lo_0_save - 1e-14).any()
                        or (w_pub_p64[:, 0, :] > law_hi_0_save + 1e-14).any()
                    ):
                        raise ValueError(
                            "HARD_EXECUTION_VIOLATION: emitted schedule broke h=0 exchange limits"
                        )
                if trade_lo_tail is not None and trade_hi_tail is not None and h_len > 1:
                    u_tail = trades64[:, 1:, :]
                    u_tail_pub = trades_pub_p[:, 1:, :]
                    u_tail_pub64 = trades_pub_p64[:, 1:, :]
                    hold_tail = (trade_lo_tail == 0.0) & (trade_hi_tail == 0.0)
                    if bool(hold_tail.any()) and (
                        bool((u_tail != 0.0)[hold_tail].any())
                        or bool((u_tail_pub != 0.0)[hold_tail].any())
                    ):
                        raise ValueError(
                            "HARD_EXECUTION_VIOLATION: emitted schedule traded during a tail halt"
                        )
                    if bool(
                        (u_tail < trade_lo_tail - 1e-13).any()
                        or (u_tail > trade_hi_tail + 1e-13).any()
                        or (u_tail_pub64 < trade_lo_tail - 1e-13).any()
                        or (u_tail_pub64 > trade_hi_tail + 1e-13).any()
                    ):
                        raise ValueError(
                            "HARD_EXECUTION_VIOLATION: emitted schedule broke tail trade limits"
                        )
        ow_traj_list: list[Tensor] = []
        i_cur = i064
        for h_idx in range(h_len):
            i_cur = rho64 * i_cur + lam64 * trades64[:, h_idx, :]
            ow_traj_list.append(i_cur)
        ow_traj = torch.stack(ow_traj_list, dim=1)

        # Evaluate exact multi-horizon expected LQ objective (P3-P2-1: expected_objective includes
        # 0.5*ridge_eps*||w||^2 matching assembled Q; economic_objective omits ridge separately!)
        alpha_term = -(mu_eff * w_proj).sum(dim=(-2, -1))
        if sigma_eff_full is not None:
            risk_term = (
                0.5
                * float(cfg.lambda_risk)
                * torch.einsum("bhi,bhij,bhj->b", w_proj, sigma_eff_full, w_proj)
            )
        else:
            if sigma_diag is None:
                raise RuntimeError("sigma_diag unexpectedly None")
            risk_term = (
                0.5 * float(cfg.lambda_risk) * (w_proj * w_proj * sigma_diag).sum(dim=(-2, -1))
            )
            if fb64 is not None and ff64 is not None:
                btw = torch.einsum("bnk,bhn->bhk", fb64, w_proj)
                risk_term = risk_term + 0.5 * float(cfg.lambda_risk) * torch.einsum(
                    "bhk,bkl,bhl->b", btw, ff64, btw
                )
        prior_term = (trades64 * i_prior).sum(dim=(-2, -1))
        G_self_eval = build_ow_kernel_matrix(h_len, rho64, ow_lambda=lam64)
        u_bnh = trades64.transpose(1, 2)
        ow_quad = 0.5 * torch.einsum("bnh,bnhk,bnk->b", u_bnh, G_self_eval, u_bnh)
        if ci64 is not None:
            idx_h_e = torch.arange(h_len, device=device, dtype=torch.float64)
            dist_e = (idx_h_e.unsqueeze(1) - idx_h_e.unsqueeze(0)).abs()
            T_c_e = (
                torch.eye(h_len, device=device, dtype=torch.float64)
                if float(cfg.cross_resilience) == 0.0
                else torch.pow(float(cfg.cross_resilience), dist_e)
            )
            ow_quad = ow_quad + 0.5 * torch.einsum(
                "bhi,hk,bij,bkj->b", trades64, T_c_e, ci64, trades64
            )
        temp_quad = 0.5 * (gam64 * trades64 * trades64).sum(dim=(-2, -1))
        econ_obj = alpha_term + risk_term + prior_term + ow_quad + temp_quad
        ridge_quad = 0.5 * float(cfg.ridge_eps) * (w_proj * w_proj).sum(dim=(-2, -1))
        exp_obj = econ_obj + ridge_quad

        return (
            w_proj,
            trades64,
            w_unc,
            ow_traj,
            exp_obj,
            econ_obj,
            neut_res,
            box_res,
            gross_res,
            kkt_res,
        )

    def forward(
        self,
        mu_hat: Tensor,
        w0: Tensor,
        *,
        i0: Tensor | None = None,
        sigma: Tensor | None = None,
        sigma_is_full: bool | None = None,
        factor_B: Tensor | None = None,
        factor_F: Tensor | None = None,
        rho: Tensor | float = 0.5,
        ow_lambda: Tensor | float = 0.01,
        gamma_temp: Tensor | float = 0.01,
        cross_impact: Tensor | None = None,
        tradability_bits: np.ndarray | None = None,
        vol_raw: np.ndarray | None = None,
        w_locked_buy_today: Tensor | None = None,
        is_cn_t1: bool = False,
        capacity_max_weights: Tensor | CapacityBridgeBounds | None = None,
        capacity_bounds: CapacityBridgeBounds | None = None,
        capacity_lower_weights: Tensor | None = None,
        capacity_upper_weights: Tensor | None = None,
        baseline_weights: Tensor | None = None,
        market_id: Any = None,
        instrument_type: Any = None,
        asset_partition_ids: Any = None,
        asset_markets: Sequence[Any] | None = None,
        asset_instruments: Sequence[Any] | None = None,
        partition_gross_budgets: Mapping[int, float] | None = None,
    ) -> MultiHorizonOWOutput:
        """Compute exact multi-horizon OW execution schedule ``w_{1..H}, u_{1..H}``."""
        assert_strict_ieee_fp32_runtime_policy(device=mu_hat.device)
        _assert_ieee_fp32_or_fp64(mu_hat, "mu_hat")
        _assert_ieee_fp32_or_fp64(w0, "w0")
        if mu_hat.ndim == 2:
            mu_3d = mu_hat.unsqueeze(0)
            w0_2d = w0.unsqueeze(0) if w0.ndim == 1 else w0
            squeeze_b = True
        elif mu_hat.ndim == 3:
            mu_3d = mu_hat
            w0_2d = w0
            squeeze_b = False
        else:
            raise ValueError(f"mu_hat must be [B, H, N] or [H, N], got {tuple(mu_hat.shape)}")

        b, h_len, n_assets = mu_3d.shape
        if tuple(w0_2d.shape) != (b, n_assets):
            raise ValueError(f"w0 shape {tuple(w0_2d.shape)} != {(b, n_assets)}")
        if h_len < 1 or n_assets < 1:
            raise ValueError("H and N must be >= 1")

        out_dtype = torch.promote_types(mu_hat.dtype, w0.dtype)
        if baseline_weights is not None:
            _assert_ieee_fp32_or_fp64(baseline_weights, "baseline_weights")
            out_dtype = torch.promote_types(out_dtype, baseline_weights.dtype)
        if w_locked_buy_today is not None:
            _assert_ieee_fp32_or_fp64(w_locked_buy_today, "w_locked_buy_today")
            out_dtype = torch.promote_types(out_dtype, w_locked_buy_today.dtype)
        device = mu_3d.device
        mu64 = mu_3d.to(dtype=torch.float64)
        w064 = w0_2d.to(device=device, dtype=torch.float64)
        if not (torch.isfinite(mu64).all() and torch.isfinite(w064).all()):
            raise ValueError("mu_hat and w0 must be finite")

        bw_64: Tensor | None = None
        if baseline_weights is not None:
            _assert_ieee_fp32_or_fp64(baseline_weights, "baseline_weights")
            bw_3d = (
                baseline_weights.unsqueeze(0)
                if (squeeze_b and baseline_weights.ndim == 2)
                else baseline_weights
            )
            if tuple(bw_3d.shape) != (b, h_len, n_assets):
                raise ValueError(
                    f"baseline_weights shape {tuple(bw_3d.shape)} != {(b, h_len, n_assets)}"
                )
            bw_64 = bw_3d.to(device=device, dtype=torch.float64)
            if not torch.isfinite(bw_64).all():
                raise ValueError("baseline_weights must be finite")

        if not self.enabled:
            if baseline_weights is not None:
                bw_nat = (
                    baseline_weights.unsqueeze(0)
                    if (squeeze_b and baseline_weights.ndim == 2)
                    else baseline_weights
                )
                w_base = bw_nat.to(device=device, dtype=out_dtype)
            else:
                w_base = (
                    w0_2d.to(device=device, dtype=out_dtype)
                    .unsqueeze(1)
                    .expand(b, h_len, n_assets)
                    .clone()
                )
            w_prev_s = torch.cat(
                [w0_2d.to(device=device, dtype=out_dtype).unsqueeze(1), w_base[:, :-1, :]], dim=1
            )
            u_base = w_base - w_prev_s
            z_0 = torch.zeros((), device=device, dtype=torch.float64)
            z_b = torch.zeros((b,), device=device, dtype=out_dtype)
            if squeeze_b:
                w_base = w_base.squeeze(0)
                u_base = u_base.squeeze(0)
            return MultiHorizonOWOutput(
                weights=w_base,
                trades=u_base,
                unconstrained_weights=w_base,
                ow_impact_trajectory=torch.zeros_like(w_base),
                expected_objective=z_b.squeeze(0) if squeeze_b else z_b,
                max_neutrality_residual=z_0,
                max_box_residual=z_0,
                max_gross_residual=z_0,
                kkt_stationarity_residual=z_0,
            )

        cfg = self.config
        # P0-B5-6: Reject hard execution/capacity constraints when apply_box_projection=False!
        if not cfg.apply_box_projection and (
            tradability_bits is not None
            or vol_raw is not None
            or w_locked_buy_today is not None
            or bool(is_cn_t1)
            or capacity_max_weights is not None
            or capacity_bounds is not None
            or capacity_lower_weights is not None
            or capacity_upper_weights is not None
        ):
            raise ValueError(
                "HARD_EXECUTION_UNENFORCED: tradability_bits, vol_raw, w_locked_buy_today, "
                "is_cn_t1, and capacity limits cannot be supplied when apply_box_projection=False"
            )

        # P0-B5-5 & NEW-P0-2: Resolve FM-8 partition groups & fixed partition gross budgets!
        explicit_part_ow = (
            (asset_partition_ids is not None)
            or (asset_markets is not None)
            or (asset_instruments is not None)
        )
        eff_budgets_ow = (
            partition_gross_budgets
            if partition_gross_budgets is not None
            else cfg.partition_gross_budgets
        )
        if (
            market_id is None
            and instrument_type is None
            and asset_partition_ids is None
            and asset_markets is None
            and asset_instruments is None
        ):
            eff_mid: Any = MarketId.US_EQ
            eff_inst: Any = InstrumentType.SINGLE_STOCK_US
        else:
            eff_mid = market_id
            eff_inst = instrument_type
        part_groups = _resolve_asset_partition_groups(
            n_assets,
            market_id=eff_mid,
            instrument_type=eff_inst,
            asset_partition_ids=asset_partition_ids,
            asset_markets=asset_markets,
            asset_instruments=asset_instruments,
        )
        part_budgets = _resolve_partition_gross_budgets(
            part_groups,
            cfg.gross_cap,
            eff_budgets_ow,
            explicit_partitioning=explicit_part_ow,
        )

        # Broadcast rho [B, N], ow_lambda [B, N], gamma_temp [B, H, N], i0 [B, N]
        if isinstance(rho, Tensor):
            _assert_ieee_fp32_or_fp64(rho, "rho")
            rho64 = rho.to(device=device, dtype=torch.float64)
            if rho64.ndim == 0:
                rho64 = rho64.expand(b, n_assets)
            elif rho64.ndim == 1:
                rho64 = rho64.unsqueeze(0).expand(b, n_assets)
        else:
            rho64 = torch.full((b, n_assets), float(rho), device=device, dtype=torch.float64)
        if not torch.isfinite(rho64).all() or ((rho64 <= 0.0) | (rho64 >= 1.0)).any():
            raise ValueError("rho must be finite strictly in (0, 1)")

        if isinstance(ow_lambda, Tensor):
            _assert_ieee_fp32_or_fp64(ow_lambda, "ow_lambda")
            lam64 = ow_lambda.to(device=device, dtype=torch.float64)
            if lam64.ndim == 0:
                lam64 = lam64.expand(b, n_assets)
            elif lam64.ndim == 1:
                lam64 = lam64.unsqueeze(0).expand(b, n_assets)
        else:
            lam64 = torch.full((b, n_assets), float(ow_lambda), device=device, dtype=torch.float64)
        if not torch.isfinite(lam64).all() or (lam64 < 0.0).any():
            raise ValueError("ow_lambda must be finite >= 0")

        if isinstance(gamma_temp, Tensor):
            _assert_ieee_fp32_or_fp64(gamma_temp, "gamma_temp")
            gam64 = gamma_temp.to(device=device, dtype=torch.float64)
            if gam64.ndim == 0:
                gam64 = gam64.expand(b, h_len, n_assets)
            elif gam64.ndim == 1:
                gam64 = gam64.view(1, 1, n_assets).expand(b, h_len, n_assets)
            elif gam64.ndim == 2:
                if tuple(gam64.shape) == (h_len, n_assets):
                    gam64 = gam64.unsqueeze(0).expand(b, h_len, n_assets)
                elif tuple(gam64.shape) == (b, n_assets):
                    gam64 = gam64.unsqueeze(1).expand(b, h_len, n_assets)
        else:
            gam64 = torch.full(
                (b, h_len, n_assets), float(gamma_temp), device=device, dtype=torch.float64
            )
        if not torch.isfinite(gam64).all() or (gam64 < 0.0).any():
            raise ValueError("gamma_temp must be finite >= 0")

        if i0 is not None:
            _assert_ieee_fp32_or_fp64(i0, "i0")
            i0_2d = i0.unsqueeze(0) if (squeeze_b and i0.ndim == 1) else i0
            i064 = i0_2d.to(device=device, dtype=torch.float64)
            if tuple(i064.shape) != (b, n_assets) or not torch.isfinite(i064).all():
                raise ValueError("i0 must be finite [B, N]")
        else:
            i064 = torch.zeros((b, n_assets), device=device, dtype=torch.float64)

        # P1-B5-14: Validate factor_B / factor_F pairing & individual PD admissibility (P1-B5-13)
        if (factor_B is None) != (factor_F is None):
            raise ValueError("factor_B and factor_F must both be provided or both be None")
        fb64: Tensor | None = None
        ff64: Tensor | None = None
        if factor_B is not None and factor_F is not None:
            _assert_ieee_fp32_or_fp64(factor_B, "factor_B")
            _assert_ieee_fp32_or_fp64(factor_F, "factor_F")
            fb64 = factor_B.to(device=device, dtype=torch.float64)
            ff64 = factor_F.to(device=device, dtype=torch.float64)
            if fb64.ndim == 2:
                fb64 = fb64.unsqueeze(0).expand(b, -1, -1)
            if ff64.ndim == 2:
                ff64 = ff64.unsqueeze(0).expand(b, -1, -1)
            if fb64.ndim != 3 or int(fb64.shape[0]) != b or int(fb64.shape[1]) != n_assets:
                raise ValueError(f"Incompatible factor_B shape {tuple(fb64.shape)}")
            k_fac = int(fb64.shape[2])
            if k_fac < 1 or tuple(ff64.shape) != (b, k_fac, k_fac):
                raise ValueError(f"Incompatible factor_F shape {tuple(ff64.shape)} for K={k_fac}")
            if not torch.isfinite(fb64).all():
                raise ValueError("factor_B must be finite")
            ff64 = _assert_sym_psd_fp64(ff64, "factor_F", strict_pd=True)

        # P1-B5-13 & P1-B5-14: Unambiguous sigma dispatch & strict PD guard on dense covariance
        sigma_diag: Tensor | None = None
        sigma_full: Tensor | None = None
        if sigma is None:
            sigma_diag = torch.ones((b, h_len, n_assets), device=device, dtype=torch.float64)
        else:
            _assert_ieee_fp32_or_fp64(sigma, "sigma")
            s64 = sigma.to(device=device, dtype=torch.float64)
            if not torch.isfinite(s64).all():
                raise ValueError("sigma must be finite")
            if s64.ndim == 1 and int(s64.shape[0]) == n_assets:
                if sigma_is_full is True:
                    raise ValueError("sigma_is_full=True incompatible with 1-D sigma")
                sigma_diag = s64.view(1, 1, n_assets).expand(b, h_len, n_assets)
            elif s64.ndim == 2:
                if sigma_is_full is True:
                    if tuple(s64.shape) != (n_assets, n_assets):
                        raise ValueError(
                            f"sigma_is_full=True requires ({n_assets}, {n_assets}), got {s64.shape}"
                        )
                    s_valid = _assert_sym_psd_fp64(s64, "sigma", strict_pd=True)
                    sigma_full = s_valid.view(1, 1, n_assets, n_assets).expand(
                        b, h_len, n_assets, n_assets
                    )
                elif sigma_is_full is False:
                    if tuple(s64.shape) == (b, n_assets):
                        sigma_diag = s64.unsqueeze(1).expand(b, h_len, n_assets)
                    elif squeeze_b and tuple(s64.shape) == (h_len, n_assets):
                        sigma_diag = s64.unsqueeze(0)
                    else:
                        raise ValueError(
                            f"sigma_is_full=False incompatible with shape {tuple(s64.shape)}"
                        )
                elif (not squeeze_b and b == n_assets and tuple(s64.shape) == (b, n_assets)) or (
                    squeeze_b and h_len == n_assets and tuple(s64.shape) == (n_assets, n_assets)
                ):
                    raise ValueError(
                        "Ambiguous 2-D sigma shape; pass [B, H, N], [B, H, N, N], "
                        "or explicit sigma_is_full=True/False"
                    )
                elif tuple(s64.shape) == (n_assets, n_assets):
                    s_valid = _assert_sym_psd_fp64(s64, "sigma", strict_pd=True)
                    sigma_full = s_valid.view(1, 1, n_assets, n_assets).expand(
                        b, h_len, n_assets, n_assets
                    )
                elif tuple(s64.shape) == (b, n_assets):
                    sigma_diag = s64.unsqueeze(1).expand(b, h_len, n_assets)
                elif squeeze_b and tuple(s64.shape) == (h_len, n_assets):
                    sigma_diag = s64.unsqueeze(0)
                else:
                    raise ValueError(
                        f"Incompatible 2-D sigma shape {tuple(s64.shape)} "
                        f"for B={b}, H={h_len}, N={n_assets}"
                    )
            elif s64.ndim == 3:
                is_bhn = tuple(s64.shape) == (b, h_len, n_assets)
                is_bnn = tuple(s64.shape) == (b, n_assets, n_assets)
                is_hnn = squeeze_b and tuple(s64.shape) == (h_len, n_assets, n_assets)
                if sigma_is_full is True:
                    if is_bnn:
                        s_valid = _assert_sym_psd_fp64(s64, "sigma", strict_pd=True)
                        sigma_full = s_valid.unsqueeze(1).expand(b, h_len, n_assets, n_assets)
                    elif is_hnn:
                        s_valid = _assert_sym_psd_fp64(s64, "sigma", strict_pd=True)
                        sigma_full = s_valid.unsqueeze(0)
                    else:
                        raise ValueError(
                            f"sigma_is_full=True incompatible with 3-D shape {tuple(s64.shape)} "
                            f"for B={b}, H={h_len}, N={n_assets}"
                        )
                elif sigma_is_full is False:
                    if is_bhn:
                        sigma_diag = s64
                    else:
                        raise ValueError(
                            f"sigma_is_full=False incompatible with 3-D shape {tuple(s64.shape)} "
                            f"for B={b}, H={h_len}, N={n_assets}"
                        )
                else:
                    if is_bhn and (is_bnn or is_hnn):
                        raise ValueError(
                            f"Ambiguous 3-D sigma shape {tuple(s64.shape)} when H == N; "
                            "pass explicit sigma_is_full=True/False or 4-D [B, H, N, N]"
                        )
                    if is_bhn:
                        sigma_diag = s64
                    elif is_bnn:
                        s_valid = _assert_sym_psd_fp64(s64, "sigma", strict_pd=True)
                        sigma_full = s_valid.unsqueeze(1).expand(b, h_len, n_assets, n_assets)
                    elif is_hnn:
                        s_valid = _assert_sym_psd_fp64(s64, "sigma", strict_pd=True)
                        sigma_full = s_valid.unsqueeze(0)
                    else:
                        raise ValueError(
                            f"Incompatible 3-D sigma shape {tuple(s64.shape)} "
                            f"for B={b}, H={h_len}, N={n_assets}"
                        )
            elif s64.ndim == 4 and tuple(s64.shape) == (b, h_len, n_assets, n_assets):
                if sigma_is_full is False:
                    raise ValueError("sigma_is_full=False incompatible with 4-D dense sigma")
                sigma_full = _assert_sym_psd_fp64(s64, "sigma", strict_pd=True)
            else:
                raise ValueError(
                    f"Incompatible sigma shape {tuple(s64.shape)} "
                    f"for B={b}, H={h_len}, N={n_assets}"
                )

        if sigma_diag is not None and (sigma_diag < 0.0).any():
            raise ValueError("Diagonal sigma variances must be non-negative")

        # P1-B5-13: Validate cross_impact symmetry & PSD BEFORE assembly!
        ci64: Tensor | None = None
        if cross_impact is not None:
            _assert_ieee_fp32_or_fp64(cross_impact, "cross_impact")
            ci_t = cross_impact.to(device=device, dtype=torch.float64)
            if ci_t.ndim == 2 and tuple(ci_t.shape) == (n_assets, n_assets):
                ci_valid = _assert_sym_psd_fp64(ci_t, "cross_impact", strict_pd=False)
                ci64 = ci_valid.unsqueeze(0).expand(b, n_assets, n_assets)
            elif ci_t.ndim == 3 and tuple(ci_t.shape) == (b, n_assets, n_assets):
                ci64 = _assert_sym_psd_fp64(ci_t, "cross_impact", strict_pd=False)
            else:
                raise ValueError(f"Incompatible cross_impact shape {tuple(ci_t.shape)}")

        # Per-asset box bounds combining max_weight, long_only, and signed capacity bounds (P0-B5-7)
        cap_lo_bn = (
            torch.zeros((b, n_assets), device=device, dtype=torch.float64)
            if cfg.long_only
            else torch.full(
                (b, n_assets), -float(cfg.max_weight), device=device, dtype=torch.float64
            )
        )
        cap_hi_bn = torch.full(
            (b, n_assets), float(cfg.max_weight), device=device, dtype=torch.float64
        )
        eff_capacity_bounds = capacity_bounds
        if capacity_max_weights is not None:
            if isinstance(capacity_max_weights, _InformationalCapacityMagnitudes):
                raise ValueError(
                    "UNSIGNED_ROUTER_CAPS_FORBIDDEN: extract_capacity_weight_caps() is "
                    "informational magnitude-only and drops router-authorized side; pass "
                    "extract_capacity_bridge_bounds() via capacity_bounds="
                )
            if isinstance(capacity_max_weights, CapacityBridgeBounds):
                if eff_capacity_bounds is not None:
                    raise ValueError("Pass capacity_bounds OR capacity_max_weights, not both")
                eff_capacity_bounds = capacity_max_weights
            else:
                # P0-B5-7: Unsigned scalar caps MUST NOT silently authorize bilateral [-c, +c]
                # shorts when long_only=False unless a signed CapacityBridgeBounds OR BOTH explicit
                # (capacity_lower_weights AND capacity_upper_weights) endpoints are provided!
                if (
                    not cfg.long_only
                    and eff_capacity_bounds is None
                    and not (
                        capacity_lower_weights is not None and capacity_upper_weights is not None
                    )
                ):
                    raise ValueError(
                        "UNSIGNED_CAPACITY_MAX_WEIGHTS_FORBIDDEN: unsigned capacity_max_weights "
                        "cannot carry router-authorized direction when long_only=False; pass "
                        "signed CapacityBridgeBounds via capacity_bounds= or BOTH explicit "
                        "(capacity_lower_weights, capacity_upper_weights)"
                    )
                _assert_ieee_fp32_or_fp64(capacity_max_weights, "capacity_max_weights")
                cap_t = capacity_max_weights.to(device=device, dtype=torch.float64)
                if cap_t.ndim == 1:
                    cap_t = cap_t.unsqueeze(0).expand(b, n_assets)
                if (
                    tuple(cap_t.shape) != (b, n_assets)
                    or not torch.isfinite(cap_t).all()
                    or (cap_t < 0.0).any()
                ):
                    raise ValueError(
                        "capacity_max_weights must be finite >= 0 with shape [B, N] or [N]"
                    )
                cap_lo_bn = torch.maximum(cap_lo_bn, -cap_t)
                cap_hi_bn = torch.minimum(cap_hi_bn, cap_t)

        if capacity_lower_weights is not None or capacity_upper_weights is not None:
            if capacity_lower_weights is not None:
                _assert_ieee_fp32_or_fp64(capacity_lower_weights, "capacity_lower_weights")
                clo_t = capacity_lower_weights.to(device=device, dtype=torch.float64)
                if clo_t.ndim == 1:
                    clo_t = clo_t.unsqueeze(0).expand(b, n_assets)
                if tuple(clo_t.shape) != (b, n_assets) or not torch.isfinite(clo_t).all():
                    raise ValueError("capacity_lower_weights must be finite [B, N] or [N]")
                cap_lo_bn = torch.maximum(cap_lo_bn, clo_t)
            if capacity_upper_weights is not None:
                _assert_ieee_fp32_or_fp64(capacity_upper_weights, "capacity_upper_weights")
                chi_t = capacity_upper_weights.to(device=device, dtype=torch.float64)
                if chi_t.ndim == 1:
                    chi_t = chi_t.unsqueeze(0).expand(b, n_assets)
                if tuple(chi_t.shape) != (b, n_assets) or not torch.isfinite(chi_t).all():
                    raise ValueError("capacity_upper_weights must be finite [B, N] or [N]")
                cap_hi_bn = torch.minimum(cap_hi_bn, chi_t)
            if bool((cap_lo_bn > cap_hi_bn).any()):
                raise ValueError(
                    "HARD_EXECUTION_CONFLICT: capacity_lower_weights > capacity_upper_weights"
                )

        if eff_capacity_bounds is not None:
            cb_lo = torch.as_tensor(
                np.array(eff_capacity_bounds.lower_weights, dtype=np.float64, copy=True),
                device=device,
                dtype=torch.float64,
            )
            cb_hi = torch.as_tensor(
                np.array(eff_capacity_bounds.upper_weights, dtype=np.float64, copy=True),
                device=device,
                dtype=torch.float64,
            )
            if cb_lo.shape != (n_assets,) or cb_hi.shape != (n_assets,):
                raise ValueError(f"capacity_bounds length must equal N={n_assets}")
            if not (torch.isfinite(cb_lo).all() and torch.isfinite(cb_hi).all()) or bool(
                (cb_lo > cb_hi).any()
            ):
                raise ValueError("capacity_bounds must be finite with lower <= upper")
            cap_lo_bn = torch.maximum(cap_lo_bn, cb_lo.unsqueeze(0).expand(b, n_assets))
            cap_hi_bn = torch.minimum(cap_hi_bn, cb_hi.unsqueeze(0).expand(b, n_assets))
            if bool((cap_lo_bn > cap_hi_bn).any()):
                raise ValueError(
                    "HARD_EXECUTION_CONFLICT: capacity_bounds conflict with long_only/max_weight"
                )

        if w_locked_buy_today is not None:
            _assert_ieee_fp32_or_fp64(w_locked_buy_today, "w_locked_buy_today")
            lbt = w_locked_buy_today.to(device=device, dtype=torch.float64)
            if lbt.ndim == 1:
                lbt = lbt.unsqueeze(0).expand(b, n_assets)
            if (
                tuple(lbt.shape) != (b, n_assets)
                or not torch.isfinite(lbt).all()
                or (lbt < 0.0).any()
            ):
                raise ValueError("w_locked_buy_today must be finite >= 0")
        else:
            lbt = torch.zeros((b, n_assets), device=device, dtype=torch.float64)

        # Normalize tradability_bits & vol_raw to [B, H, N] (P0-B5-6: reject B==H>1 2-D ambiguity!)
        tb_bh_arr: np.ndarray | None = None
        if tradability_bits is not None:
            tb_raw = np.asarray(tradability_bits, dtype=np.uint32)
            if tb_raw.ndim == 1 and tb_raw.shape == (n_assets,):
                tb_bh_arr = np.broadcast_to(tb_raw[None, None, :], (b, h_len, n_assets)).copy()
            elif tb_raw.ndim == 2:
                if (not squeeze_b) and (b == h_len) and (b > 1) and tb_raw.shape == (b, n_assets):
                    raise ValueError(
                        f"AMBIGUOUS_EXECUTION_AXIS: 2-D tradability_bits shape {tb_raw.shape} is "
                        f"ambiguous when B == H == {b}; pass 3-D [B, H, N] or 1-D [N]"
                    )
                if squeeze_b and tb_raw.shape == (h_len, n_assets):
                    tb_bh_arr = np.broadcast_to(tb_raw[None, :, :], (b, h_len, n_assets)).copy()
                elif tb_raw.shape == (h_len, n_assets) and b != h_len:
                    tb_bh_arr = np.broadcast_to(tb_raw[None, :, :], (b, h_len, n_assets)).copy()
                elif tb_raw.shape == (b, n_assets):
                    tb_bh_arr = np.broadcast_to(tb_raw[:, None, :], (b, h_len, n_assets)).copy()
                else:
                    raise ValueError(f"Incompatible tradability_bits shape {tb_raw.shape}")
            elif tb_raw.ndim == 3 and tb_raw.shape == (b, h_len, n_assets):
                tb_bh_arr = tb_raw.copy()
            else:
                raise ValueError(f"Incompatible tradability_bits shape {tb_raw.shape}")

        vol_bh_arr: np.ndarray | None = None
        if vol_raw is not None:
            vr_raw = np.asarray(vol_raw, dtype=np.float64)
            if vr_raw.ndim == 1 and vr_raw.shape == (n_assets,):
                vol_bh_arr = np.broadcast_to(vr_raw[None, None, :], (b, h_len, n_assets)).copy()
            elif vr_raw.ndim == 2:
                if (not squeeze_b) and (b == h_len) and (b > 1) and vr_raw.shape == (b, n_assets):
                    raise ValueError(
                        f"AMBIGUOUS_EXECUTION_AXIS: 2-D vol_raw shape {vr_raw.shape} is "
                        f"ambiguous when B == H == {b}; pass 3-D [B, H, N] or 1-D [N]"
                    )
                if squeeze_b and vr_raw.shape == (h_len, n_assets):
                    vol_bh_arr = np.broadcast_to(vr_raw[None, :, :], (b, h_len, n_assets)).copy()
                elif vr_raw.shape == (h_len, n_assets) and b != h_len:
                    vol_bh_arr = np.broadcast_to(vr_raw[None, :, :], (b, h_len, n_assets)).copy()
                elif vr_raw.shape == (b, n_assets):
                    vol_bh_arr = np.broadcast_to(vr_raw[:, None, :], (b, h_len, n_assets)).copy()
                else:
                    raise ValueError(f"Incompatible vol_raw shape {vr_raw.shape}")
            elif vr_raw.ndim == 3 and vr_raw.shape == (b, h_len, n_assets):
                vol_bh_arr = vr_raw.copy()
            else:
                raise ValueError(f"Incompatible vol_raw shape {vr_raw.shape}")

        # Execute single or independent FM-8 partitions with fixed budgets & per-market T+1
        # (P0-B5-5, NEW-P0-2, P3-P1-4, P3-P2-1)
        if len(part_groups) == 1:
            _pc0, m0_i, _inst0_i, _idxs0 = part_groups[0]
            part_cn_t1_0 = (
                (m0_i == MarketId.CN_A)
                if explicit_part_ow
                else (bool(is_cn_t1) or (m0_i == MarketId.CN_A))
            )
            (
                w_proj,
                trades64,
                w_unc,
                ow_traj,
                exp_obj,
                econ_obj,
                neut_res,
                box_res,
                gross_res,
                kkt_res,
            ) = self._forward_single_partition(
                mu64,
                w064,
                i064=i064,
                sigma_diag=sigma_diag,
                sigma_full=sigma_full,
                fb64=fb64,
                ff64=ff64,
                rho64=rho64,
                lam64=lam64,
                gam64=gam64,
                ci64=ci64,
                tradability_bits_bh=tb_bh_arr,
                vol_raw_bh=vol_bh_arr,
                lbt=lbt,
                has_locked_buy=(w_locked_buy_today is not None),
                is_cn_t1=part_cn_t1_0,
                cap_lo_bn=cap_lo_bn,
                cap_hi_bn=cap_hi_bn,
                baseline_weights_64=bw_64,
                partition_gross_cap=part_budgets[0],
                out_dtype=out_dtype,
            )
        else:
            slot_w: list[Tensor | None] = [None] * n_assets
            slot_u: list[Tensor | None] = [None] * n_assets
            slot_wunc: list[Tensor | None] = [None] * n_assets
            slot_ow: list[Tensor | None] = [None] * n_assets
            exp_obj = torch.zeros((b,), device=device, dtype=torch.float64)
            econ_obj = torch.zeros((b,), device=device, dtype=torch.float64)
            neut_res = torch.zeros((), device=device, dtype=torch.float64)
            box_res = torch.zeros((), device=device, dtype=torch.float64)
            gross_res = torch.zeros((), device=device, dtype=torch.float64)
            kkt_res = torch.zeros((), device=device, dtype=torch.float64)

            for (_pcode, m_i, _inst_i, idxs), bud_p in zip(part_groups, part_budgets, strict=True):
                idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                s_full_p = (
                    sigma_full.index_select(2, idx_t).index_select(3, idx_t)
                    if sigma_full is not None
                    else None
                )
                ci_p = (
                    ci64.index_select(1, idx_t).index_select(2, idx_t) if ci64 is not None else None
                )
                # P3-P1-4: CN_A T+1 applies strictly to CN_A partitions (never leaking to US/Crypto
                # and never silently disabled on CN_A when is_cn_t1=False)!
                part_cn_t1 = m_i == MarketId.CN_A
                wp, up, wup, owp, objp, econp, nrp, brp, _grp, kkp = self._forward_single_partition(
                    mu64.index_select(2, idx_t),
                    w064.index_select(1, idx_t),
                    i064=i064.index_select(1, idx_t),
                    sigma_diag=sigma_diag.index_select(2, idx_t)
                    if sigma_diag is not None
                    else None,
                    sigma_full=s_full_p,
                    fb64=fb64.index_select(1, idx_t) if fb64 is not None else None,
                    ff64=ff64,
                    rho64=rho64.index_select(1, idx_t),
                    lam64=lam64.index_select(1, idx_t),
                    gam64=gam64.index_select(2, idx_t),
                    ci64=ci_p,
                    tradability_bits_bh=(tb_bh_arr[:, :, idxs] if tb_bh_arr is not None else None),
                    vol_raw_bh=(vol_bh_arr[:, :, idxs] if vol_bh_arr is not None else None),
                    lbt=lbt.index_select(1, idx_t),
                    has_locked_buy=(w_locked_buy_today is not None),
                    is_cn_t1=part_cn_t1,
                    cap_lo_bn=cap_lo_bn.index_select(1, idx_t),
                    cap_hi_bn=cap_hi_bn.index_select(1, idx_t),
                    baseline_weights_64=(
                        bw_64.index_select(2, idx_t) if bw_64 is not None else None
                    ),
                    partition_gross_cap=bud_p,
                    out_dtype=out_dtype,
                )
                for loc_j, orig_j in enumerate(idxs):
                    slot_w[orig_j] = wp[:, :, loc_j]
                    slot_u[orig_j] = up[:, :, loc_j]
                    slot_wunc[orig_j] = wup[:, :, loc_j]
                    slot_ow[orig_j] = owp[:, :, loc_j]
                exp_obj = exp_obj + objp
                econ_obj = econ_obj + econp
                neut_res = torch.maximum(neut_res, nrp)
                box_res = torch.maximum(box_res, brp)
                kkt_res = torch.maximum(kkt_res, kkp)

            w_proj = torch.stack([t for t in slot_w if t is not None], dim=-1)
            w_unc = torch.stack([t for t in slot_wunc if t is not None], dim=-1)
            ow_traj = torch.stack([t for t in slot_ow if t is not None], dim=-1)

            # NEW-P0-2: Certify gross exposure on the COMPLETE ASSEMBLED ROW before emission!
            if cfg.apply_box_projection:
                with torch.no_grad():
                    gross_res = torch.clamp(
                        w_proj.abs().sum(dim=-1) - float(cfg.gross_cap), min=0.0
                    ).amax()
                    if float(gross_res) > 1e-8:
                        raise ValueError(
                            f"PORTFOLIO_GROSS_CAP_EXCEEDED: assembled row gross violation "
                            f"{float(gross_res):.3e} > 1e-8"
                        )

        # P0-B5-6: Re-compute trades & certify published representation in actual out_dtype!
        w_pub = w_proj.to(dtype=out_dtype)
        w0_pub = w0_2d.to(device=device, dtype=out_dtype)
        w_prev_pub = torch.cat([w0_pub.unsqueeze(1), w_pub[:, :-1, :]], dim=1)
        trades_pub = w_pub - w_prev_pub
        if out_dtype != torch.float64:
            with torch.no_grad():
                w_pub64 = w_pub.to(dtype=torch.float64)
                if cfg.enforce_neutrality:
                    neut_res = torch.zeros((), device=device, dtype=torch.float64)
                    for _pc, _m, _inst, idxs in part_groups:
                        idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                        neut_res = torch.maximum(
                            neut_res, w_pub64.index_select(2, idx_t).sum(dim=-1).abs().amax()
                        )
                if cfg.apply_box_projection:
                    gross_res = torch.clamp(
                        w_pub64.abs().sum(dim=-1) - float(cfg.gross_cap), min=0.0
                    ).amax()

        if squeeze_b:
            w_pub = w_pub.squeeze(0)
            trades_pub = trades_pub.squeeze(0)
            w_unc = w_unc.squeeze(0)
            ow_traj = ow_traj.squeeze(0)
            exp_obj = exp_obj.squeeze(0)
            econ_obj = econ_obj.squeeze(0)

        return MultiHorizonOWOutput(
            weights=attach_strict_ieee_fp32_backward_guard(w_pub),
            trades=attach_strict_ieee_fp32_backward_guard(trades_pub),
            unconstrained_weights=attach_strict_ieee_fp32_backward_guard(w_unc.to(dtype=out_dtype)),
            ow_impact_trajectory=attach_strict_ieee_fp32_backward_guard(
                ow_traj.to(dtype=out_dtype)
            ),
            expected_objective=attach_strict_ieee_fp32_backward_guard(exp_obj.to(dtype=out_dtype)),
            max_neutrality_residual=neut_res,
            max_box_residual=box_res,
            max_gross_residual=gross_res,
            kkt_stationarity_residual=kkt_res,
            economic_objective=attach_strict_ieee_fp32_backward_guard(econ_obj.to(dtype=out_dtype)),
        )


# ---------------------------------------------------------------------------
# PRIMITIVE 5: ConformalDecisionEValueGovernor (CDT + Uncapped E-Process + Euler-CVaR)
# ---------------------------------------------------------------------------


def _safe_ratio_fp64(num: float, den: float) -> float:
    """Compute exact ``num / den`` via ``frexp``/``ldexp`` without subnormal ``1/den`` overflow."""
    if num == 0.0:
        return 0.0
    m_n, e_n = math.frexp(num)
    m_d, e_d = math.frexp(den)
    q_m = m_n / m_d
    exp_diff = e_n - e_d
    if exp_diff > 1024:
        return math.copysign(float("inf"), q_m)
    if exp_diff < -1075:
        return 0.0
    return math.ldexp(q_m, exp_diff)


def _sum_mant_exp_fp64(u: float, v: float) -> tuple[float, int]:
    """Compute exact normalized ``(m, e)`` for ``u + v = m * 2^e`` without overflow/underflow.

    Uses exact power-of-2 exponent scaling (preserving 100% of binary64 mantissa bits) so
    ``1e308 + 9e307`` NEVER overflows and ``2^-1000 + 0`` NEVER underflows!
    """
    if u == 0.0 and v == 0.0:
        return 0.0, 0
    if u == 0.0:
        return math.frexp(v)
    if v == 0.0:
        return math.frexp(u)
    s = max(abs(u), abs(v))
    _, e_s = math.frexp(s)
    us = math.ldexp(u, -e_s)
    vs = math.ldexp(v, -e_s)
    sm = us + vs
    if sm == 0.0:
        return 0.0, 0
    m_sm, e_sm = math.frexp(sm)
    return m_sm, e_s + e_sm


def _safe_scaled_affine_ratio_fp64(
    a: float,
    b_sign: float,
    b: float,
    c: float,
    d: float,
) -> tuple[float, float, int]:
    """Compute ``(a + b_sign * b) / (c + d)`` normalizing numerator & denominator SEPARATELY.

    Closes ``P1-B5-16``: prevents BOTH ``1e308 + 9e307`` overflow AND common-exponent
    denominator underflow on ``L=2^-1000, U=R=2^1000`` by carrying exact ``(q_m, e_diff)``
    with ``0.5 <= |q_m| < 1.0`` into log space!
    """
    m_n, e_n = _sum_mant_exp_fp64(a, b_sign * b)
    m_d, e_d = _sum_mant_exp_fp64(c, d)
    if not (math.isfinite(m_n) and math.isfinite(m_d)) or m_d <= 0.0:
        return float("nan"), float("nan"), 0
    if m_n == 0.0:
        return 0.0, 0.0, 0
    q_raw = m_n / m_d
    q_m, q_e = math.frexp(q_raw)
    e_diff = e_n - e_d + q_e
    if e_diff > 1024:
        ratio = math.copysign(float("inf"), q_m)
    elif e_diff < -1075:
        ratio = 0.0
    else:
        ratio = math.ldexp(q_m, e_diff)
    return ratio, q_m, e_diff


@dataclass(frozen=True)
class ConformalEValueConfig:
    """Configuration for ``ConformalDecisionEValueGovernor``."""

    # CDT (Lekeufack et al. ICRA 2024, arXiv:2310.05921)
    target_risk_epsilon: float = 0.10
    cdt_step_gamma: float = 0.25
    cdt_beta_scale: float = 1.0
    lambda_min: float = 0.0
    lambda_max: float = 5.0
    lambda_init: float = 0.0
    base_gross_cap: float = 1.0
    require_upstream_cap: bool = True

    # Anytime-Valid Bounded-Domain Raw-Return E-Processes (Ramdas & Wang 2024; WWZ26; P0-B5-4)
    alpha_hurdle: float = 0.0
    alpha_promo_level: float = 0.05  # log_M_alpha >= -log(0.05) = log(20)
    deg_margin: float = 0.0
    deg_alarm_level: float = 0.05  # log_M_deg >= -log(0.05) = log(20)
    e_return_lower_bound: float = 1.0  # Declared domain lower bound L > 0: net_return >= -L
    e_return_upper_bound: float = 1.0  # Declared domain upper bound U > 0: net_return <= +U
    e_return_scale: float = 0.02  # Retained & validated for telemetry/API compatibility
    e_bound_z: float = 3.0  # Retained & validated for telemetry/API compatibility
    e_nu_max: float = 0.50
    e_nu_init: float = 0.15
    deg_throttle_beta: float = 1.0
    deg_floor_scale: float = 0.0

    # Exact Tier A Euler-CVaR Sleeve Risk Budgeting (strictly over F1..F5 sleeves)
    sleeve_names: tuple[str, ...] = CANONICAL_FAMILIES
    sleeve_families: Mapping[str, str] | None = None
    sleeve_risk_budgets: tuple[float, ...] | None = None
    sleeve_reconcile_tol: float = 1e-6
    cvar_p_tail: float = 0.05
    cvar_window: int = 252
    cvar_min_obs: int = 20

    data_mode: DataMode = DataMode.MODE_B_LIVE_T0
    enabled: bool = True

    def __post_init__(self) -> None:
        for _bname in ("require_upstream_cap", "enabled"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"ConformalEValueConfig.{_bname} must be strict bool, "
                    f"got {type(_bval).__name__}"
                )
        mode = coerce_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        eps = assert_finite_fp64(self.target_risk_epsilon, "target_risk_epsilon")
        if not (0.0 < eps < 1.0):
            raise ValueError(f"target_risk_epsilon must lie in (0, 1), got {eps}")
        gam = assert_finite_fp64(self.cdt_step_gamma, "cdt_step_gamma")
        if gam <= 0.0:
            raise ValueError("cdt_step_gamma must be > 0")
        if assert_finite_fp64(self.cdt_beta_scale, "cdt_beta_scale") <= 0.0:
            raise ValueError("cdt_beta_scale must be > 0")
        lmin = assert_finite_fp64(self.lambda_min, "lambda_min")
        lmax = assert_finite_fp64(self.lambda_max, "lambda_max")
        linit = assert_finite_fp64(self.lambda_init, "lambda_init")
        if not (lmin <= linit <= lmax) or lmin == lmax:
            raise ValueError(
                "Require lambda_min <= lambda_init <= lambda_max with lambda_min < lambda_max"
            )
        if assert_finite_fp64(self.base_gross_cap, "base_gross_cap") <= 0.0:
            raise ValueError("base_gross_cap must be > 0")
        if not (0.0 < assert_finite_fp64(self.alpha_promo_level, "alpha_promo_level") < 1.0):
            raise ValueError("alpha_promo_level must lie in (0, 1)")
        if not (0.0 < assert_finite_fp64(self.deg_alarm_level, "deg_alarm_level") < 1.0):
            raise ValueError("deg_alarm_level must lie in (0, 1)")

        # P1-B5-16 & P0-B5-4: Validate ALL config scalars & declared bounded return domain!
        lo_b = assert_finite_fp64(self.e_return_lower_bound, "e_return_lower_bound")
        hi_b = assert_finite_fp64(self.e_return_upper_bound, "e_return_upper_bound")
        if lo_b <= 0.0 or hi_b <= 0.0:
            raise ValueError("e_return_lower_bound and e_return_upper_bound must be > 0")
        ah = assert_finite_fp64(self.alpha_hurdle, "alpha_hurdle")
        dm = assert_finite_fp64(self.deg_margin, "deg_margin")
        if not (-lo_b < ah < hi_b):
            raise ValueError(f"alpha_hurdle ({ah}) must lie strictly inside (-{lo_b}, +{hi_b})")
        if not (-hi_b < dm < lo_b):
            raise ValueError(f"deg_margin ({dm}) must lie strictly inside (-{hi_b}, +{lo_b})")
        if assert_finite_fp64(self.e_return_scale, "e_return_scale") <= 0.0:
            raise ValueError("e_return_scale must be > 0")
        if assert_finite_fp64(self.e_bound_z, "e_bound_z") <= 0.0:
            raise ValueError("e_bound_z must be > 0")
        nu_max = assert_finite_fp64(self.e_nu_max, "e_nu_max")
        nu_init = assert_finite_fp64(self.e_nu_init, "e_nu_init")
        if not (0.0 < nu_max < 1.0) or not (0.0 <= nu_init <= nu_max):
            raise ValueError("Require 0 < e_nu_max < 1 and 0 <= e_nu_init <= e_nu_max")
        if assert_finite_fp64(self.deg_throttle_beta, "deg_throttle_beta") < 0.0:
            raise ValueError("deg_throttle_beta must be finite >= 0")
        if not (0.0 <= assert_finite_fp64(self.deg_floor_scale, "deg_floor_scale") <= 1.0):
            raise ValueError("deg_floor_scale must lie in [0, 1]")
        if assert_finite_fp64(self.sleeve_reconcile_tol, "sleeve_reconcile_tol") < 0.0:
            raise ValueError("sleeve_reconcile_tol must be finite >= 0")
        if not (0.0 < assert_finite_fp64(self.cvar_p_tail, "cvar_p_tail") < 1.0):
            raise ValueError("cvar_p_tail must lie in (0, 1)")
        if self.cvar_window < 2 or self.cvar_min_obs < 2:
            raise ValueError("cvar_window and cvar_min_obs must be >= 2")
        if self.cvar_min_obs > self.cvar_window:
            raise ValueError(
                f"cvar_min_obs ({self.cvar_min_obs}) must be <= cvar_window ({self.cvar_window})"
            )

        s_names = tuple(str(n).strip() for n in self.sleeve_names)
        if len(s_names) < 1 or len(set(s_names)) != len(s_names):
            raise ValueError("sleeve_names must be non-empty and unique")
        for nm in s_names:
            infer_canonical_family(nm, family_map=self.sleeve_families)
        object.__setattr__(self, "sleeve_names", s_names)

        if self.sleeve_risk_budgets is not None:
            if len(self.sleeve_risk_budgets) != len(s_names):
                raise ValueError("sleeve_risk_budgets length must match sleeve_names")
            b_vals = [
                assert_finite_fp64(x, "sleeve_risk_budgets") for x in self.sleeve_risk_budgets
            ]
            if any(x <= 0.0 for x in b_vals) or abs(math.fsum(b_vals) - 1.0) > 1e-6:
                raise ValueError("sleeve_risk_budgets must be strictly positive and sum to 1.0")


@dataclass
class _PendingGovernorOutcome:
    """Deferred outcome: future return payloads NEVER inspected until ``matured_ts_ns <= dec``."""

    emit_ts_ns: int
    matured_ts_ns: int
    seq_id: int
    decision_loss: Any
    net_return: Any
    sleeve_returns: Any
    sleeve_weights: np.ndarray | None  # P1-B5-17: immutable read-only copy bound at issuance!
    sleeve_pnl_preweighted: bool
    nu_alpha_emit: float
    nu_deg_emit: float
    e_active_at_emit: bool  # P0-B5-4: reserved non-overlapping bet eligibility at issuance!


@dataclass
class _GovernorIssuanceRecord:
    """Pre-committed bet issuance record binding bets & sleeve weights strictly BEFORE maturity."""

    issuance_id: int
    emit_ts_ns: int
    matured_ts_ns: int
    nu_alpha_emit: float
    nu_deg_emit: float
    e_active_at_emit: bool
    sleeve_weights: np.ndarray | None
    consumed: bool = False


@dataclass
class _GovernorPartitionState:
    cdt_lambda: float
    n_matured: int
    cum_decision_loss: float
    log_m_alpha: float  # UNCAPPED log-space test supermartingale!
    log_m_deg: float  # UNCAPPED log-space degradation supermartingale!
    alpha_ruined: bool  # Explicit absorbing zero-wealth flag
    alpha_infinite: bool  # Explicit absorbing +inf wealth flag
    deg_ruined: bool  # Explicit absorbing zero-wealth flag
    deg_infinite: bool  # Explicit absorbing +inf wealth flag
    nu_alpha: float
    ons_a_alpha: float
    nu_deg: float
    ons_a_deg: float
    alpha_promoted: bool
    degradation_latched: bool  # PERMANENT absorbing rejection latch (P1-B4-15!)
    sleeve_loss_history: list[np.ndarray]
    last_decision_ts_ns: int | None
    last_e_matured_ts_ns: int | None  # Non-overlapping martingale barrier at maturity
    reserved_e_matured_ts_ns: int | None  # P0-B5-4: active interval reserved AT ISSUANCE!
    last_upstream_decision_ts_ns: int | None  # P0-B5-3: monotonic upstream kill-switch clock!
    last_upstream_step_index: int | None  # P0-B5-3: verified upstream sequence disambiguator!
    last_upstream_gross_cap: float | None  # P0-B5-3: equal-clock upstream cap conflict guard!
    last_killswitch_gross_cap: float | None
    next_seq_id: int
    next_issuance_id: int
    issuances: dict[int, _GovernorIssuanceRecord]
    pending: list[_PendingGovernorOutcome]


@dataclass(frozen=True)
class GovernorDecision:
    """Auditable downstream governance decision for a single FM-8 partition."""

    partition_code: int
    decision_ts_ns: int
    killswitch_gross_cap: float
    cdt_gross_cap: float
    effective_gross_cap: float  # min(killswitch_gross_cap, cdt_gross_cap)
    cdt_lambda: float
    cdt_scale: float
    deg_scale: float
    log_m_alpha: float
    log_m_deg: float
    alpha_promoted: bool
    degradation_latched: bool
    n_matured: int
    n_pending_immature: int
    empirical_risk_mean: float
    euler_cvar_ready: bool
    euler_var: float | None
    euler_es: float | None
    euler_rc: np.ndarray | None
    sleeve_caps: np.ndarray


class ConformalDecisionEValueGovernor:
    """Strictly causal downstream decision governor unifying CDT, E-processes, and Euler-CVaR.

    Sits strictly downstream of ``RegimeShiftKillSwitch``:
        ``effective_gross_cap = min(ks_cap, cdt_gross_cap)``.
    Hardened against ALL Pass-1 failure modes:
    - ``P0-B5-2``: explicit shallow copy of committed state (NEVER deepcopies immature payloads!).
    - ``P0-B5-3``: Mode A clock seal & causality check on ``killswitch_decision.decision_ts_ns``,
      mandatory upstream cap (never silently reopens zero upstream cap!).
    - ``P0-B5-4``: UNCLIPPED bounded-domain raw-return test supermartingales (exact ``E[e] <= 1``
      under ``H0`` on arbitrarily skewed bounded distributions!), emission-bound bets, and Tier A
      non-overlapping exposure barrier.
    - ``P1-B5-16``: ``frexp``/``ldexp`` ratio, ``log1p``, ``-log(level)`` thresholds, explicit
      absorbing ``0``/``+inf`` wealth states, and post-decision atomic commit.
    - ``P1-B5-17``: signed as-of ``sleeve_weights`` or verified preweighted component P&L
      reconciled with ``net_return`` before Tier A ``euler_cvar_attribution``.
    """

    def __init__(self, config: ConformalEValueConfig | None = None) -> None:
        self.config = config or ConformalEValueConfig()
        self.enabled = bool(self.config.enabled)
        k = len(self.config.sleeve_names)
        if self.config.sleeve_risk_budgets is not None:
            self._budgets = np.asarray(self.config.sleeve_risk_budgets, dtype=np.float64)
        else:
            self._budgets = np.full(k, 1.0 / float(k), dtype=np.float64)
        # P1-B5-16: Exact -log(level) avoids 1/level overflow on level=1e-320!
        self._log_promo_thr = -math.log(float(self.config.alpha_promo_level))
        self._log_deg_thr = -math.log(float(self.config.deg_alarm_level))
        self._partitions: dict[int, _GovernorPartitionState] = {}

    def _get_or_init_partition(self, pcode: int) -> _GovernorPartitionState:
        st = self._partitions.get(pcode)
        if st is None:
            st = _GovernorPartitionState(
                cdt_lambda=float(self.config.lambda_init),
                n_matured=0,
                cum_decision_loss=0.0,
                log_m_alpha=0.0,
                log_m_deg=0.0,
                alpha_ruined=False,
                alpha_infinite=False,
                deg_ruined=False,
                deg_infinite=False,
                nu_alpha=float(self.config.e_nu_init),
                ons_a_alpha=1.0,
                nu_deg=float(self.config.e_nu_init),
                ons_a_deg=1.0,
                alpha_promoted=False,
                degradation_latched=False,
                sleeve_loss_history=[],
                last_decision_ts_ns=None,
                last_e_matured_ts_ns=None,
                reserved_e_matured_ts_ns=None,
                last_upstream_decision_ts_ns=None,
                last_upstream_step_index=None,
                last_upstream_gross_cap=None,
                last_killswitch_gross_cap=None,
                next_seq_id=0,
                next_issuance_id=0,
                issuances={},
                pending=[],
            )
            self._partitions[pcode] = st
        return st

    @staticmethod
    def _clone_committed_state(
        st: _GovernorPartitionState,
        *,
        pending_ref: list[_PendingGovernorOutcome],
        last_decision_ts_ns: int | None,
    ) -> _GovernorPartitionState:
        """Shallow-copy ONLY committed numerical state & sleeve history (ZERO immature touch!)."""
        return _GovernorPartitionState(
            cdt_lambda=st.cdt_lambda,
            n_matured=st.n_matured,
            cum_decision_loss=st.cum_decision_loss,
            log_m_alpha=st.log_m_alpha,
            log_m_deg=st.log_m_deg,
            alpha_ruined=st.alpha_ruined,
            alpha_infinite=st.alpha_infinite,
            deg_ruined=st.deg_ruined,
            deg_infinite=st.deg_infinite,
            nu_alpha=st.nu_alpha,
            ons_a_alpha=st.ons_a_alpha,
            nu_deg=st.nu_deg,
            ons_a_deg=st.ons_a_deg,
            alpha_promoted=st.alpha_promoted,
            degradation_latched=st.degradation_latched,
            sleeve_loss_history=[arr.copy() for arr in st.sleeve_loss_history],
            last_decision_ts_ns=last_decision_ts_ns,
            last_e_matured_ts_ns=st.last_e_matured_ts_ns,
            reserved_e_matured_ts_ns=st.reserved_e_matured_ts_ns,
            last_upstream_decision_ts_ns=st.last_upstream_decision_ts_ns,
            last_upstream_step_index=st.last_upstream_step_index,
            last_upstream_gross_cap=st.last_upstream_gross_cap,
            last_killswitch_gross_cap=st.last_killswitch_gross_cap,
            next_seq_id=st.next_seq_id,
            next_issuance_id=st.next_issuance_id,
            issuances=st.issuances,
            pending=pending_ref,
        )

    def register_issuance(
        self,
        market_id: Any,
        instrument_type: Any,
        *,
        emit_ts_ns: int,
        matured_ts_ns: int,
        sleeve_weights: Any = None,
    ) -> int:
        """Pre-commit a bet issuance BEFORE maturity for late-delivered feedback (P3-P0-1)."""
        pcode = fm8_partition_code(market_id, instrument_type)
        emit_i = validate_timestamp_ns(emit_ts_ns, "emit_ts_ns", data_mode=self.config.data_mode)
        mat_i = validate_timestamp_ns(
            matured_ts_ns, "matured_ts_ns", data_mode=self.config.data_mode
        )
        if mat_i <= emit_i:
            raise ValueError(
                f"CAUSALITY_VIOLATION: matured_ts_ns ({mat_i}) must be strictly > "
                f"emit_ts_ns ({emit_i})"
            )
        sw_frozen: np.ndarray | None = None
        if sleeve_weights is not None:
            k = len(self.config.sleeve_names)
            sw_copy = np.array(sleeve_weights, dtype=np.float64, copy=True).reshape(-1)
            if sw_copy.size != k or not bool(np.all(np.isfinite(sw_copy))):
                raise ValueError(f"sleeve_weights must be finite length-{k} vector")
            sw_frozen = _immutable_np_array(sw_copy, np.float64)
        if not self.enabled:
            return 0
        st = self._get_or_init_partition(pcode)
        if st.last_decision_ts_ns is not None and (
            emit_i < st.last_decision_ts_ns or mat_i <= st.last_decision_ts_ns
        ):
            raise ValueError(
                f"BACKDATED_ISSUANCE_REJECTED: issuance ({emit_i}, {mat_i}) precedes or already "
                f"matured at current partition clock ({st.last_decision_ts_ns})"
            )
        e_active_emit = (st.reserved_e_matured_ts_ns is None) or (
            emit_i >= st.reserved_e_matured_ts_ns
        )
        if e_active_emit:
            st.reserved_e_matured_ts_ns = mat_i
        iid = st.next_issuance_id
        st.next_issuance_id += 1
        st.issuances[iid] = _GovernorIssuanceRecord(
            issuance_id=iid,
            emit_ts_ns=emit_i,
            matured_ts_ns=mat_i,
            nu_alpha_emit=float(st.nu_alpha),
            nu_deg_emit=float(st.nu_deg),
            e_active_at_emit=e_active_emit,
            sleeve_weights=sw_frozen,
            consumed=False,
        )
        return iid

    def submit_outcome(
        self,
        market_id: Any,
        instrument_type: Any,
        *,
        emit_ts_ns: int,
        matured_ts_ns: int,
        decision_loss: Any,
        net_return: Any,
        sleeve_returns: Any = None,
        sleeve_weights: Any = None,
        sleeve_pnl_preweighted: bool = False,
        issuance_id: int | None = None,
    ) -> int:
        """Enqueue delayed outcome keyed strictly by maturity clock (zero future payload touch!).

        Hardened against ``P0-B5-4``, ``P3-P0-1``, and ``P1-B5-17``:
        - Requires strictly positive bet duration ``matured_ts_ns > emit_ts_ns`` (Tier A parity).
        - Rejects backdated unissued outcomes once the partition clock has reached or passed
          maturity (``P3-P0-1``); late feedback MUST reference a pre-committed ``issuance_id``
          registered via ``register_issuance()`` strictly before maturity!
        - Reserves the active non-overlapping E-process interval AT ISSUANCE so concurrent
          overlapping bets receive unit factor ``1.0`` (forbidding 22x multiplication of 1 bet!).
        - Snapshots an immutable bytes-backed copy of known as-of ``sleeve_weights`` AT ISSUANCE
          while keeping future ``decision_loss``, ``net_return``, ``sleeve_returns`` opaque.
        """
        pcode = fm8_partition_code(market_id, instrument_type)
        emit_i = validate_timestamp_ns(emit_ts_ns, "emit_ts_ns", data_mode=self.config.data_mode)
        mat_i = validate_timestamp_ns(
            matured_ts_ns, "matured_ts_ns", data_mode=self.config.data_mode
        )
        if mat_i <= emit_i:
            raise ValueError(
                f"CAUSALITY_VIOLATION: matured_ts_ns ({mat_i}) must be strictly > "
                f"emit_ts_ns ({emit_i}); zero-duration intervals cannot separate unsettled bets"
            )
        sw_frozen: np.ndarray | None = None
        if sleeve_weights is not None:
            if sleeve_pnl_preweighted:
                raise ValueError(
                    "Specify either sleeve_weights or sleeve_pnl_preweighted=True, not both"
                )
            k = len(self.config.sleeve_names)
            sw_copy = np.array(sleeve_weights, dtype=np.float64, copy=True).reshape(-1)
            if sw_copy.size != k or not bool(np.all(np.isfinite(sw_copy))):
                raise ValueError(f"sleeve_weights must be finite length-{k} vector")
            sw_frozen = _immutable_np_array(sw_copy, np.float64)
        if not self.enabled:
            return 0
        st = self._get_or_init_partition(pcode)

        # P3-P0-1: Bind late outcomes to a pre-committed issuance OR require unmatured live clock!
        if issuance_id is not None:
            if isinstance(issuance_id, bool) or not isinstance(issuance_id, (int, np.integer)):
                raise TypeError(f"issuance_id must be int, got {type(issuance_id).__name__}")
            rec = st.issuances.get(int(issuance_id))
            if rec is None or rec.consumed:
                raise ValueError(
                    f"INVALID_OR_CONSUMED_ISSUANCE_ID: issuance_id={issuance_id!r} does not "
                    "match an open pre-committed issuance"
                )
            if rec.emit_ts_ns != emit_i or rec.matured_ts_ns != mat_i:
                raise ValueError(
                    f"ISSUANCE_CLOCK_MISMATCH: submitted ({emit_i}, {mat_i}) != registered "
                    f"({rec.emit_ts_ns}, {rec.matured_ts_ns})"
                )
            if rec.sleeve_weights is not None and sw_frozen is not None:
                if not np.array_equal(rec.sleeve_weights, sw_frozen):
                    raise ValueError(
                        "ISSUANCE_SLEEVE_WEIGHTS_MISMATCH: submitted sleeve_weights differ from "
                        "weights frozen at issuance"
                    )
            if rec.sleeve_weights is not None and sleeve_pnl_preweighted:
                raise ValueError(
                    "Specify either sleeve_weights (at issuance) or sleeve_pnl_preweighted=True"
                )
            eff_sw = rec.sleeve_weights if rec.sleeve_weights is not None else sw_frozen
            nu_a_emit = rec.nu_alpha_emit
            nu_d_emit = rec.nu_deg_emit
            e_active_emit = rec.e_active_at_emit
            rec.consumed = True
        else:
            if st.last_decision_ts_ns is not None and (
                emit_i < st.last_decision_ts_ns or mat_i <= st.last_decision_ts_ns
            ):
                raise ValueError(
                    f"BACKDATED_OUTCOME_SUBMISSION_REJECTED: unissued outcome ({emit_i}, {mat_i}) "
                    f"precedes or already matured at current partition clock "
                    f"({st.last_decision_ts_ns}); call register_issuance() before maturity"
                )
            # P0-B5-4: Reserve active exposure interval AT ISSUANCE (preventing overlapping reuse!)
            e_active_emit = (st.reserved_e_matured_ts_ns is None) or (
                emit_i >= st.reserved_e_matured_ts_ns
            )
            if e_active_emit:
                st.reserved_e_matured_ts_ns = mat_i
            eff_sw = sw_frozen
            nu_a_emit = float(st.nu_alpha)
            nu_d_emit = float(st.nu_deg)

        seq = st.next_seq_id
        st.next_seq_id += 1
        st.pending.append(
            _PendingGovernorOutcome(
                emit_ts_ns=emit_i,
                matured_ts_ns=mat_i,
                seq_id=seq,
                decision_loss=decision_loss,
                net_return=net_return,
                sleeve_returns=sleeve_returns,
                sleeve_weights=eff_sw,
                sleeve_pnl_preweighted=bool(sleeve_pnl_preweighted),
                nu_alpha_emit=nu_a_emit,
                nu_deg_emit=nu_d_emit,
                e_active_at_emit=e_active_emit,
            )
        )
        return len(st.pending)

    def _apply_matured_outcome(
        self,
        st: _GovernorPartitionState,
        item: _PendingGovernorOutcome,
    ) -> None:
        cfg = self.config
        loss_val = assert_finite_fp64(item.decision_loss, "decision_loss")
        if not (0.0 <= loss_val <= 1.0):
            raise ValueError(f"decision_loss must lie in [0, 1], got {loss_val}")
        ret_val = assert_finite_fp64(item.net_return, "net_return")

        # P0-B5-4: Enforce declared bounded return domain [-L, +U] FAIL-CLOSED (NEVER clip!)
        lo_b = float(cfg.e_return_lower_bound)
        hi_b = float(cfg.e_return_upper_bound)
        if ret_val < -lo_b or ret_val > hi_b:
            raise ValueError(
                f"RETURN_OUT_OF_EPROCESS_DOMAIN: net_return ({ret_val}) outside declared "
                f"bounded support [-{lo_b}, +{hi_b}]; refusing to clip"
            )

        # P1-B5-17: Signed component losses via sleeve_weights or verified preweighted P&L
        k = len(cfg.sleeve_names)
        if item.sleeve_returns is not None:
            sr = np.asarray(item.sleeve_returns, dtype=np.float64).reshape(-1)
            if sr.size != k or not bool(np.all(np.isfinite(sr))):
                raise ValueError(f"sleeve_returns must be finite length-{k} vector")
            if item.sleeve_weights is not None:
                if item.sleeve_pnl_preweighted:
                    raise ValueError(
                        "Specify either sleeve_weights or sleeve_pnl_preweighted=True, not both"
                    )
                sw = np.asarray(item.sleeve_weights, dtype=np.float64).reshape(-1)
                if sw.size != k or not bool(np.all(np.isfinite(sw))):
                    raise ValueError(f"sleeve_weights must be finite length-{k} vector")
                comp_pnl = sw * sr
            elif item.sleeve_pnl_preweighted:
                comp_pnl = sr
            else:
                raise ValueError(
                    "SLEEVE_WEIGHTS_REQUIRED: supply signed as-of sleeve_weights or set "
                    "sleeve_pnl_preweighted=True so Euler-CVaR receives true component losses"
                )
            pnl_sum = math.fsum(float(v) for v in comp_pnl)
            rec_scale = max(1.0, abs(ret_val), math.fsum(abs(float(v)) for v in comp_pnl))
            if abs(pnl_sum - ret_val) > float(cfg.sleeve_reconcile_tol) * rec_scale:
                raise ValueError(
                    f"SLEEVE_PNL_RECONCILIATION_MISMATCH: sum(component_pnl)={pnl_sum:.6e} != "
                    f"net_return={ret_val:.6e}"
                )
            st.sleeve_loss_history.append(-comp_pnl)
            if len(st.sleeve_loss_history) > int(cfg.cvar_window):
                st.sleeve_loss_history = st.sleeve_loss_history[-int(cfg.cvar_window) :]

        # 1. CDT update (Lekeufack et al. ICRA 2024)
        lam_next = st.cdt_lambda + float(cfg.cdt_step_gamma) * (
            loss_val - float(cfg.target_risk_epsilon)
        )
        st.cdt_lambda = min(max(lam_next, float(cfg.lambda_min)), float(cfg.lambda_max))
        st.cum_decision_loss += loss_val
        st.n_matured += 1

        # P0-B5-4: Non-overlapping active-bet barrier enforced BOTH at issuance & at maturity!
        is_active_e = bool(item.e_active_at_emit) and (
            (st.last_e_matured_ts_ns is None) or (item.emit_ts_ns >= st.last_e_matured_ts_ns)
        )
        if not is_active_e:
            return
        st.last_e_matured_ts_ns = (
            item.matured_ts_ns
            if st.last_e_matured_ts_ns is None
            else max(st.last_e_matured_ts_ns, item.matured_ts_ns)
        )

        def _eval_log_e_factor(
            nu_val: float,
            ratio_f: float,
            q_m: float,
            e_diff: int,
        ) -> tuple[bool, float, float]:
            """Return ``(is_ruined, log_increment, grad_x_over_e)`` across full binary64 range."""
            if math.isnan(q_m):
                raise ValueError("NaN encountered in E-process scaled ratio")
            if nu_val == 0.0 or q_m == 0.0:
                g0 = ratio_f if math.isfinite(ratio_f) else math.copysign(1e15, q_m)
                return False, 0.0, g0
            # P1-B5-16: Evaluate inc = nu * (q_m * 2^e_diff) strictly in mantissa/exponent space!
            m_nu, e_nu = math.frexp(nu_val)
            pm, pe = math.frexp(m_nu * q_m)
            prod_m = pm
            prod_e = e_nu + e_diff + pe
            if prod_e > 60:
                if prod_m > 0.0:
                    log_inc = math.log(prod_m) + float(prod_e) * math.log(2.0)
                    return False, log_inc, 1.0 / nu_val
                return True, float("-inf"), 0.0
            if prod_e < -1075:
                g_tiny = ratio_f if math.isfinite(ratio_f) else math.copysign(1e15, q_m)
                return False, 0.0, g_tiny
            inc = math.ldexp(prod_m, prod_e)
            if not math.isfinite(inc):
                if prod_m > 0.0:
                    log_inc = math.log(prod_m) + float(prod_e) * math.log(2.0)
                    return False, log_inc, 1.0 / nu_val
                raise ValueError("Non-finite E-process increment")
            if inc <= -1.0:
                return True, float("-inf"), 0.0
            e_val = 1.0 + inc
            if e_val <= 1e-12:
                g_val = 0.0
            elif e_diff > 50:
                g_val = math.copysign(1e15, q_m)
            else:
                g_val = math.ldexp(q_m / e_val, e_diff)
            return False, math.log1p(inc), g_val

        # 2. Exact UNCLIPPED bounded-domain Net-Alpha E-Process (H0: E[r_t] <= alpha_hurdle)
        # P1-B5-16: Scaled power-of-2 differences/sums BEFORE division (L=U=1e308, hurdle=9e307!)
        x_alpha, qm_a, ed_a = _safe_scaled_affine_ratio_fp64(
            ret_val, -1.0, float(cfg.alpha_hurdle), lo_b, float(cfg.alpha_hurdle)
        )
        nu_a = float(item.nu_alpha_emit)
        ruined_a, log_inc_a, grad_a = _eval_log_e_factor(nu_a, x_alpha, qm_a, ed_a)

        if ruined_a:
            st.alpha_ruined = True
            st.log_m_alpha = float("-inf")
        elif (not st.alpha_ruined) and (not st.alpha_infinite):
            new_log_a = st.log_m_alpha + log_inc_a
            if math.isnan(new_log_a):
                raise ValueError("NaN encountered in log_m_alpha update")
            if new_log_a == float("inf"):
                st.alpha_infinite = True
                st.log_m_alpha = float("inf")
            elif new_log_a == float("-inf"):
                st.alpha_ruined = True
                st.log_m_alpha = float("-inf")
            else:
                st.log_m_alpha = new_log_a
        if st.alpha_infinite or (not st.alpha_ruined and st.log_m_alpha >= self._log_promo_thr):
            st.alpha_promoted = True

        # Predictable ONS bet update strictly AFTER observing x_alpha (used for FUTURE emissions!)
        ons_coeff = 2.0 / (2.0 - math.log(3.0))
        if (not ruined_a) and math.isfinite(grad_a):
            g_a = max(-10.0, min(10.0, grad_a))
            st.ons_a_alpha += g_a * g_a
            st.nu_alpha = min(
                max(st.nu_alpha + ons_coeff * (g_a / st.ons_a_alpha), 0.0), float(cfg.e_nu_max)
            )

        # 3. Exact UNCLIPPED bounded-domain Degradation E-Process (H0: E[r_t] >= -deg_margin)
        x_deg, qm_d, ed_d = _safe_scaled_affine_ratio_fp64(
            -ret_val, -1.0, float(cfg.deg_margin), hi_b, float(cfg.deg_margin)
        )
        nu_d = float(item.nu_deg_emit)
        ruined_d, log_inc_d, grad_d = _eval_log_e_factor(nu_d, x_deg, qm_d, ed_d)

        if ruined_d:
            st.deg_ruined = True
            st.log_m_deg = float("-inf")
        elif (not st.deg_ruined) and (not st.deg_infinite):
            new_log_d = st.log_m_deg + log_inc_d
            if math.isnan(new_log_d):
                raise ValueError("NaN encountered in log_m_deg update")
            if new_log_d == float("inf"):
                st.deg_infinite = True
                st.log_m_deg = float("inf")
            elif new_log_d == float("-inf"):
                st.deg_ruined = True
                st.log_m_deg = float("-inf")
            else:
                st.log_m_deg = new_log_d
        if st.deg_infinite or (not st.deg_ruined and st.log_m_deg >= self._log_deg_thr):
            st.degradation_latched = True

        if (not ruined_d) and math.isfinite(grad_d):
            g_d = max(-10.0, min(10.0, grad_d))
            st.ons_a_deg += g_d * g_d
            st.nu_deg = min(
                max(st.nu_deg + ons_coeff * (g_d / st.ons_a_deg), 0.0), float(cfg.e_nu_max)
            )

    def _prepare_drain(
        self,
        pcode: int,
        dec_i: int,
    ) -> tuple[_GovernorPartitionState, int]:
        """Build transactional candidate state for ``dec_i`` WITHOUT committing yet."""
        st = self._get_or_init_partition(pcode)
        if st.last_decision_ts_ns is not None and dec_i < st.last_decision_ts_ns:
            raise ValueError(
                f"MONOTONIC_CLOCK_VIOLATION: decision_ts_ns ({dec_i}) < "
                f"last_decision_ts_ns ({st.last_decision_ts_ns}) on partition {pcode}"
            )

        matured = [item for item in st.pending if item.matured_ts_ns <= dec_i]
        still_pending = [item for item in st.pending if item.matured_ts_ns > dec_i]
        # P0-B5-2: Explicit shallow copy carrying immature records strictly by reference!
        cand = self._clone_committed_state(st, pending_ref=still_pending, last_decision_ts_ns=dec_i)
        if not matured:
            return cand, 0

        matured.sort(key=lambda x: (x.matured_ts_ns, x.emit_ts_ns, x.seq_id))
        for item in matured:
            self._apply_matured_outcome(cand, item)
        return cand, len(matured)

    def drain_matured(
        self,
        market_id: Any,
        instrument_type: Any,
        decision_ts_ns: int,
    ) -> int:
        """Atomically drain strictly matured outcomes ``matured_ts_ns <= decision_ts_ns``."""
        pcode = fm8_partition_code(market_id, instrument_type)
        dec_i = validate_timestamp_ns(
            decision_ts_ns, "decision_ts_ns", data_mode=self.config.data_mode
        )
        if not self.enabled:
            return 0
        cand, n_mat = self._prepare_drain(pcode, dec_i)
        self._partitions[pcode] = cand
        return n_mat

    def step(
        self,
        market_id: Any,
        instrument_type: Any,
        *,
        decision_ts_ns: int,
        killswitch_decision: Any = None,
        killswitch_gross_cap: float | None = None,
    ) -> GovernorDecision:
        """Drain matured outcomes and emit downstream ``min(ks_cap, cdt_cap)`` governance."""
        pcode = fm8_partition_code(market_id, instrument_type)
        dec_i = validate_timestamp_ns(
            decision_ts_ns, "decision_ts_ns", data_mode=self.config.data_mode
        )

        # P0-B5-3: Validate killswitch_decision clock under caller's mode, causality <= dec_i,
        # strict monotonicity against last accepted upstream clock/sequence, AND reject
        # conflicting equal-clock upstream cap replays (zero -> one at same t)!
        ks_ts_accepted: int | None = None
        ks_seq_accepted: int | None = None
        ks_raw_cap_accepted: float | None = None
        prev_st_cur = self._partitions.get(pcode)
        advanced_upstream_seq = False
        if killswitch_decision is not None:
            if not hasattr(killswitch_decision, "decision_ts_ns") or (
                killswitch_decision.decision_ts_ns is None
            ):
                raise ValueError(
                    "KILLSWITCH_CLOCK_MISSING: killswitch_decision must expose decision_ts_ns"
                )
            ks_ts_i = validate_timestamp_ns(
                killswitch_decision.decision_ts_ns,
                "killswitch_decision.decision_ts_ns",
                data_mode=self.config.data_mode,
            )
            if ks_ts_i > dec_i:
                raise ValueError(
                    f"CAUSALITY_VIOLATION: killswitch_decision.decision_ts_ns ({ks_ts_i}) > "
                    f"decision_ts_ns ({dec_i})"
                )
            raw_seq = getattr(killswitch_decision, "step_index", None)
            if raw_seq is not None:
                if isinstance(raw_seq, bool) or not isinstance(raw_seq, (int, np.integer)):
                    raise TypeError(
                        f"killswitch_decision.step_index must be canonical int, got {raw_seq!r}"
                    )
                ks_seq_accepted = int(raw_seq)
            ks_raw_cap = assert_finite_fp64(
                killswitch_decision.gross_exposure_cap, "killswitch_decision.gross_exposure_cap"
            )
            if prev_st_cur is not None and prev_st_cur.last_upstream_decision_ts_ns is not None:
                if ks_ts_i < prev_st_cur.last_upstream_decision_ts_ns:
                    raise ValueError(
                        "STALE_UPSTREAM_KILLSWITCH_REPLAY: killswitch_decision.decision_ts_ns "
                        f"({ks_ts_i}) < last accepted upstream clock "
                        f"({prev_st_cur.last_upstream_decision_ts_ns})"
                    )
                if (
                    ks_seq_accepted is not None
                    and prev_st_cur.last_upstream_step_index is not None
                    and ks_seq_accepted < prev_st_cur.last_upstream_step_index
                ):
                    raise ValueError(
                        "STALE_UPSTREAM_KILLSWITCH_REPLAY: killswitch_decision.step_index "
                        f"({ks_seq_accepted}) < last accepted upstream sequence "
                        f"({prev_st_cur.last_upstream_step_index})"
                    )
                if ks_ts_i == prev_st_cur.last_upstream_decision_ts_ns:
                    advanced_upstream_seq = (
                        ks_seq_accepted is not None
                        and prev_st_cur.last_upstream_step_index is not None
                        and ks_seq_accepted > prev_st_cur.last_upstream_step_index
                    )
                    if (
                        not advanced_upstream_seq
                        and prev_st_cur.last_upstream_gross_cap is not None
                        and ks_raw_cap != prev_st_cur.last_upstream_gross_cap
                    ):
                        raise ValueError(
                            "CONFLICTING_EQUAL_CLOCK_UPSTREAM_KILLSWITCH: equal-clock upstream "
                            f"cap changed ({prev_st_cur.last_upstream_gross_cap} -> {ks_raw_cap}) "
                            "at identical decision_ts_ns without a strictly advancing step_index"
                        )
            ks_ts_accepted = ks_ts_i
            ks_raw_cap_accepted = ks_raw_cap
            ks_pcode = getattr(killswitch_decision, "partition_code", None)
            if ks_pcode is not None and int(ks_pcode) != pcode:
                raise ValueError(
                    f"FM8_PARTITION_MISMATCH: killswitch partition {ks_pcode} != {pcode}"
                )
            ks_cap = ks_raw_cap
            if killswitch_gross_cap is not None:
                ks_cap = min(
                    ks_cap, assert_finite_fp64(killswitch_gross_cap, "killswitch_gross_cap")
                )
        elif killswitch_gross_cap is not None:
            ks_cap = assert_finite_fp64(killswitch_gross_cap, "killswitch_gross_cap")
        else:
            if self.config.require_upstream_cap:
                raise ValueError(
                    "UPSTREAM_KILLSWITCH_CAP_REQUIRED: supply killswitch_decision or "
                    "killswitch_gross_cap (omitting both is rejected fail-closed)"
                )
            prev_ks = prev_st_cur.last_killswitch_gross_cap if prev_st_cur is not None else None
            ks_cap = (
                min(float(self.config.base_gross_cap), prev_ks)
                if prev_ks is not None
                else float(self.config.base_gross_cap)
            )
        if ks_cap < 0.0:
            raise ValueError(f"killswitch gross cap must be >= 0, got {ks_cap}")
        # P0-B5-3: Also reject equal-clock scalar/effective cap conflicts without sequence advance!
        if (
            prev_st_cur is not None
            and prev_st_cur.last_decision_ts_ns == dec_i
            and prev_st_cur.last_killswitch_gross_cap is not None
            and (not advanced_upstream_seq)
            and ks_cap != prev_st_cur.last_killswitch_gross_cap
        ):
            raise ValueError(
                "CONFLICTING_EQUAL_CLOCK_UPSTREAM_KILLSWITCH: killswitch gross cap changed "
                f"({prev_st_cur.last_killswitch_gross_cap} -> {ks_cap}) at identical "
                f"decision_ts_ns ({dec_i}) without a strictly advancing upstream sequence"
            )

        k = len(self.config.sleeve_names)
        if not self.enabled:
            return GovernorDecision(
                partition_code=pcode,
                decision_ts_ns=dec_i,
                killswitch_gross_cap=ks_cap,
                cdt_gross_cap=ks_cap,
                effective_gross_cap=ks_cap,
                cdt_lambda=float(self.config.lambda_init),
                cdt_scale=1.0,
                deg_scale=1.0,
                log_m_alpha=0.0,
                log_m_deg=0.0,
                alpha_promoted=False,
                degradation_latched=False,
                n_matured=0,
                n_pending_immature=0,
                empirical_risk_mean=0.0,
                euler_cvar_ready=False,
                euler_var=None,
                euler_es=None,
                euler_rc=None,
                sleeve_caps=np.ones(k, dtype=np.float64),
            )

        # P1-B5-16: Prepare candidate state WITHOUT committing until full decision succeeds!
        cand, _ = self._prepare_drain(pcode, dec_i)
        cand.last_killswitch_gross_cap = ks_cap
        if ks_ts_accepted is not None:
            cand.last_upstream_decision_ts_ns = ks_ts_accepted
            cand.last_upstream_gross_cap = ks_raw_cap_accepted
        if ks_seq_accepted is not None:
            cand.last_upstream_step_index = ks_seq_accepted

        cdt_scale = math.exp(-float(self.config.cdt_beta_scale) * max(cand.cdt_lambda, 0.0))
        if cand.degradation_latched or cand.deg_infinite:
            deg_scale = float(self.config.deg_floor_scale)
        elif (not cand.deg_ruined) and cand.log_m_deg > 0.0:
            ratio = _safe_ratio_fp64(cand.log_m_deg, self._log_deg_thr)
            deg_scale = max(
                float(self.config.deg_floor_scale),
                math.exp(-float(self.config.deg_throttle_beta) * ratio),
            )
        else:
            deg_scale = 1.0

        cdt_gross_cap = float(self.config.base_gross_cap) * cdt_scale * deg_scale
        effective_cap = min(ks_cap, cdt_gross_cap)
        if not (
            math.isfinite(cdt_scale)
            and math.isfinite(deg_scale)
            and math.isfinite(cdt_gross_cap)
            and math.isfinite(effective_cap)
        ):
            raise ValueError("Non-finite governance scale computed; aborting commit")

        # Wire locked Tier A euler_cvar_attribution directly over signed component losses!
        sleeve_caps = np.ones(k, dtype=np.float64)
        euler_ready = len(cand.sleeve_loss_history) >= int(self.config.cvar_min_obs)
        euler_var: float | None = None
        euler_es: float | None = None
        euler_rc: np.ndarray | None = None
        if euler_ready:
            comp_losses = np.stack(cand.sleeve_loss_history, axis=0)  # [T_mat, K]
            rc, var_val, es_val = euler_cvar_attribution(
                comp_losses, p_tail=float(self.config.cvar_p_tail)
            )
            euler_rc = rc
            euler_var = float(var_val)
            euler_es = float(es_val)
            if es_val > 1e-12:
                for idx in range(k):
                    frac_k = float(rc[idx]) / es_val
                    if frac_k > float(self._budgets[idx]):
                        sleeve_caps[idx] = min(1.0, max(0.0, float(self._budgets[idx]) / frac_k))

        emp_risk = cand.cum_decision_loss / float(cand.n_matured) if cand.n_matured > 0 else 0.0
        decision = GovernorDecision(
            partition_code=pcode,
            decision_ts_ns=dec_i,
            killswitch_gross_cap=ks_cap,
            cdt_gross_cap=cdt_gross_cap,
            effective_gross_cap=effective_cap,
            cdt_lambda=float(cand.cdt_lambda),
            cdt_scale=float(cdt_scale),
            deg_scale=float(deg_scale),
            log_m_alpha=float(cand.log_m_alpha),
            log_m_deg=float(cand.log_m_deg),
            alpha_promoted=bool(cand.alpha_promoted),
            degradation_latched=bool(cand.degradation_latched),
            n_matured=int(cand.n_matured),
            n_pending_immature=len(cand.pending),
            empirical_risk_mean=float(emp_risk),
            euler_cvar_ready=euler_ready,
            euler_var=euler_var,
            euler_es=euler_es,
            euler_rc=euler_rc,
            sleeve_caps=sleeve_caps,
        )
        # Commit atomically ONLY AFTER full GovernorDecision construction succeeds!
        self._partitions[pcode] = cand
        return decision

    def reset_partition(self, market_id: Any, instrument_type: Any) -> None:
        """Explicit audited reset of one FM-8 partition (clears permanent rejection latch)."""
        pcode = fm8_partition_code(market_id, instrument_type)
        self._partitions.pop(pcode, None)


# ---------------------------------------------------------------------------
# PRIMITIVE 6: PDCFRPlusPSROMetaSolver + DifferentiableEntropicNashLayer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PDCFRPlusConfig:
    """Configuration for ``PDCFRPlusPSROMetaSolver`` (Xu et al. AAAI 2026)."""

    alpha_pos: float = 1.5
    gamma_avg: float = 2.0
    max_iter: int = 2500
    target_nash_conv: float = 1e-6
    allow_relative_only: bool = False  # P1-B5-18: release certificate enforces absolute NashConv!
    enable_support_polish: bool = True
    check_interval: int = 50
    data_mode: DataMode = DataMode.MODE_B_LIVE_T0
    enabled: bool = True

    def __post_init__(self) -> None:
        for _bname in ("allow_relative_only", "enable_support_polish", "enabled"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"PDCFRPlusConfig.{_bname} must be strict bool, got {type(_bval).__name__}"
                )
        object.__setattr__(self, "data_mode", coerce_data_mode(self.data_mode))
        if assert_finite_fp64(self.alpha_pos, "alpha_pos") <= 0.0:
            raise ValueError("alpha_pos must be > 0")
        if assert_finite_fp64(self.gamma_avg, "gamma_avg") < 0.0:
            raise ValueError("gamma_avg must be >= 0")
        if self.max_iter < 1 or self.check_interval < 1:
            raise ValueError("max_iter and check_interval must be >= 1")
        if assert_finite_fp64(self.target_nash_conv, "target_nash_conv") < 0.0:
            raise ValueError("target_nash_conv must be >= 0")


@dataclass(frozen=True)
class LeaguePayoffSnapshot:
    """Dated, temporally sealed head-to-head payoff snapshot for Mode A / as-of league solves.

    Hardened against ``P0-B5-3``:
    - Stores bytes-backed immutable NumPy arrays (``setflags(write=True)`` raises ``ValueError``).
    - Binds historical PFSP hyperparameters (``pfsp_power``, ``pfsp_eps``), frozen historical
      eligibility (``frozen_snapshot_ids``), and optional canonical ``snapshot_families`` directly
      to the sealed snapshot so live league mutations NEVER alter historical solves!
    """

    snapshot_ids: tuple[str, ...]
    win_rates: np.ndarray  # [K, K] finite in [0, 1]
    as_of_ts_ns: int
    match_avail_ts_ns: np.ndarray  # int64 availability clocks of all aggregated matches
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    pfsp_power: float = 2.0
    pfsp_eps: float = 0.05
    frozen_snapshot_ids: tuple[str, ...] | None = None
    snapshot_families: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        mode = coerce_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        as_of_i = validate_timestamp_ns(self.as_of_ts_ns, "as_of_ts_ns", data_mode=mode)
        object.__setattr__(self, "as_of_ts_ns", as_of_i)

        p_pow = assert_finite_fp64(self.pfsp_power, "pfsp_power")
        if p_pow < 0.0:
            raise ValueError(f"pfsp_power must be finite >= 0, got {p_pow}")
        object.__setattr__(self, "pfsp_power", p_pow)
        p_eps = assert_finite_fp64(self.pfsp_eps, "pfsp_eps")
        if p_eps <= 0.0:
            raise ValueError(f"pfsp_eps must be finite > 0, got {p_eps}")
        object.__setattr__(self, "pfsp_eps", p_eps)

        ids = tuple(str(s) for s in self.snapshot_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("LeaguePayoffSnapshot.snapshot_ids must be non-empty and unique")
        object.__setattr__(self, "snapshot_ids", ids)

        if self.frozen_snapshot_ids is not None:
            f_ids = tuple(str(s) for s in self.frozen_snapshot_ids)
            if len(set(f_ids)) != len(f_ids):
                raise ValueError("frozen_snapshot_ids must contain unique IDs")
            unknown_f = [s for s in f_ids if s not in set(ids)]
            if unknown_f:
                raise ValueError(f"frozen_snapshot_ids {unknown_f} absent from snapshot_ids")
            object.__setattr__(self, "frozen_snapshot_ids", f_ids)

        if self.snapshot_families is not None:
            fam_clean: dict[str, str] = {}
            for sid_k, fam_v in self.snapshot_families.items():
                if not isinstance(fam_v, str) or fam_v not in CANONICAL_FAMILIES:
                    raise ValueError(
                        f"INVALID_LEAGUE_FAMILY: snapshot_families[{sid_k!r}]={fam_v!r} not in "
                        f"{CANONICAL_FAMILIES}"
                    )
                fam_clean[str(sid_k)] = fam_v
            object.__setattr__(self, "snapshot_families", MappingProxyType(fam_clean))

        wr = np.asarray(self.win_rates, dtype=np.float64)
        k = len(ids)
        if wr.shape != (k, k) or not bool(np.all(np.isfinite(wr))):
            raise ValueError(f"win_rates must be finite ({k}, {k}), got {wr.shape}")
        if bool(np.any((wr < 0.0) | (wr > 1.0))):
            raise ValueError("win_rates must lie in [0, 1]")
        object.__setattr__(self, "win_rates", _immutable_np_array(wr, np.float64))

        av = validate_timestamp_array_ns(
            self.match_avail_ts_ns, "match_avail_ts_ns", data_mode=mode
        )
        if av.size == 0:
            raise ValueError("match_avail_ts_ns must be non-empty")
        if bool(np.any(av > as_of_i)):
            raise ValueError(
                f"CAUSALITY_VIOLATION: match_avail_ts_ns contains timestamp > "
                f"as_of_ts_ns ({as_of_i})"
            )
        object.__setattr__(self, "match_avail_ts_ns", _immutable_np_array(av, np.int64))


@dataclass(frozen=True)
class NashMetaSolution:
    """Verified Nash equilibrium mixture and exact exploitability certificate."""

    row_strategy: np.ndarray  # [K1], simplex
    col_strategy: np.ndarray  # [K2], simplex
    game_value: float
    row_best_response_value: float
    col_best_response_value: float
    nash_conv: float  # exact max_i (M y)_i - min_j (x^T M)_j >= 0
    nash_conv_rel: float
    n_iter: int
    converged: bool
    used_support_polish: bool


def _np_two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Knuth TwoSum (exact 106-bit sum ``a + b = s + e``)."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _np_two_prod_bounded(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Veltkamp-Dekker TwoProd for ``|a|, |b| <= 2^500`` (no split overflow)."""
    p = a * b
    split = 134217729.0  # 2^27 + 1
    ca = split * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = split * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def _np_dd_add(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Full 106-bit double-double addition."""
    sh, sl = _np_two_sum(ah, bh)
    th, tl = _np_two_sum(al, bl)
    c = sl + th
    vh, vl = _np_two_sum(sh, c)
    w = tl + vl
    return _np_two_sum(vh, w)


def _np_dd_sum_axis1(hi: np.ndarray, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Balanced O(log C) tree reduction of 2-D double-double array across axis 1."""
    h = hi
    l_arr = lo
    while h.shape[1] > 1:
        m = h.shape[1]
        half = m // 2
        sh, sl = _np_dd_add(
            h[:, :half], l_arr[:, :half], h[:, half : 2 * half], l_arr[:, half : 2 * half]
        )
        if m % 2 == 1:
            h = np.concatenate([sh, h[:, -1:]], axis=1)
            l_arr = np.concatenate([sl, l_arr[:, -1:]], axis=1)
        else:
            h, l_arr = sh, sl
    return h[:, 0], l_arr[:, 0]


def _np_dd_div_scalar_denom(
    ah: np.ndarray, al: np.ndarray, dh: float, dl: float
) -> tuple[np.ndarray, np.ndarray]:
    """Divide double-double array ``(ah, al)`` by scalar ``(dh, dl)`` near 1.0."""
    q1 = ah / dh
    p1h, p1l = _np_two_prod_bounded(q1, np.full_like(q1, dh))
    rh, rl = _np_dd_add(ah, al, -p1h, -p1l)
    p2h, p2l = _np_two_prod_bounded(q1, np.full_like(q1, dl))
    rh, rl = _np_dd_add(rh, rl, -p2h, -p2l)
    q2 = rh / dh
    return _np_two_sum(q1, q2)


def _dd_scalar_sub(ah: float, al: float, bh: float, bl: float) -> tuple[float, float]:
    """Exact 106-bit scalar double-double subtraction ``(ah + al) - (bh + bl)``."""
    s = ah - bh
    v = s - ah
    e = (ah - (s - v)) + (-bh - v)
    t = al - bl
    vt = t - al
    et = (al - (t - vt)) + (-bl - vt)
    c = e + t
    vh = s + c
    vv = vh - s
    vl = (s - (vh - vv)) + (c - vv)
    w = et + vl
    oh = vh + w
    ov = oh - vh
    ol = (vh - (oh - ov)) + (w - ov)
    return oh, ol


def _dd_argmax_1d(hi: np.ndarray, lo: np.ndarray) -> tuple[int, float, float]:
    """Return ``(idx, val_hi, val_lo)`` of exact 106-bit maximum."""
    max_h = float(np.max(hi))
    cands = np.flatnonzero(hi >= np.nextafter(max_h, float("-inf")))
    best_i = int(cands[0])
    bh, bl = float(hi[best_i]), float(lo[best_i])
    for idx in cands[1:]:
        i = int(idx)
        ch, cl = float(hi[i]), float(lo[i])
        dh, dl = _dd_scalar_sub(ch, cl, bh, bl)
        if dh > 0.0 or (dh == 0.0 and dl > 0.0):
            best_i, bh, bl = i, ch, cl
    return best_i, bh, bl


def _dd_argmin_1d(hi: np.ndarray, lo: np.ndarray) -> tuple[int, float, float]:
    """Return ``(idx, val_hi, val_lo)`` of exact 106-bit minimum."""
    min_h = float(np.min(hi))
    cands = np.flatnonzero(hi <= np.nextafter(min_h, float("inf")))
    best_i = int(cands[0])
    bh, bl = float(hi[best_i]), float(lo[best_i])
    for idx in cands[1:]:
        i = int(idx)
        ch, cl = float(hi[i]), float(lo[i])
        dh, dl = _dd_scalar_sub(ch, cl, bh, bl)
        if dh < 0.0 or (dh == 0.0 and dl < 0.0):
            best_i, bh, bl = i, ch, cl
    return best_i, bh, bl


def _eval_exact_nash_conv_fp64(
    M: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Evaluate exact ``(gv, br_row, br_col, nash_conv, nash_conv_rel)`` at EVERY matrix size.

    Closes ``P1-B5-18``:
    - Uses exact power-of-2 scaled vectorized 106-bit Dekker/Knuth double-double arithmetic
      across EVERY matrix dimension (NO ``m*n <= 2048`` cutoff — solves 65x65 ``C=2^54, C+4``
      to exact ``2.0`` in < 1 ms!).
    - Computes relative span strictly in scaled coordinates so ``[-1e308, +1e308]`` NEVER
      overflows ``span`` into a bogus relative gap of ``0.0`` (gives exact ``0.5``!).
    - Falls back to exact ``fractions.Fraction`` whenever extreme exponent gaps (> 2^90) or
      near-106-bit cancellation occurs, and explicitly rejects non-finite certificates.
    """
    k1, k2 = M.shape
    m_min = float(np.min(M))
    m_max = float(np.max(M))
    max_abs = float(np.max(np.abs(M)))

    if m_min == m_max:
        return m_min, m_min, m_min, 0.0, 0.0

    # Power-of-2 scaling preserves 100% of binary64 mantissa bits with |M_s| in [0, 1)
    _, e_scale = math.frexp(max_abs)
    M_s = np.ldexp(M, -e_scale)
    min_s = float(np.min(M_s))
    max_s = float(np.max(M_s))
    span_sh, span_sl = _dd_scalar_sub(max_s, 0.0, min_s, 0.0)
    span_s = span_sh + span_sl  # Guaranteed strictly in (0, 2.0]!

    # Check if any nonzero entry underflowed below double-double dynamic range under -e_scale
    nz_mask = M != 0.0
    underflowed_entries = bool(np.any(nz_mask & (M_s == 0.0)))

    # 106-bit simplex sums so constant shifts (+2^50) cancel identically!
    sx_h_arr, sx_l_arr = _np_dd_sum_axis1(x[None, :], np.zeros((1, k1), dtype=np.float64))
    sy_h_arr, sy_l_arr = _np_dd_sum_axis1(y[None, :], np.zeros((1, k2), dtype=np.float64))
    sx_h, sx_l = float(sx_h_arr[0]), float(sx_l_arr[0])
    sy_h, sy_l = float(sy_h_arr[0]), float(sy_l_arr[0])

    # Vectorized 106-bit M_s @ y and M_s^T @ x
    p_my_h, p_my_l = _np_two_prod_bounded(M_s, y[None, :])
    my_h, my_l = _np_dd_sum_axis1(p_my_h, p_my_l)
    if sy_h > 0.0:
        my_h, my_l = _np_dd_div_scalar_denom(my_h, my_l, sy_h, sy_l)

    p_mtx_h, p_mtx_l = _np_two_prod_bounded(M_s.T, x[None, :])
    mtx_h, mtx_l = _np_dd_sum_axis1(p_mtx_h, p_mtx_l)
    if sx_h > 0.0:
        mtx_h, mtx_l = _np_dd_div_scalar_denom(mtx_h, mtx_l, sx_h, sx_l)

    _i_br, br_rh, br_rl = _dd_argmax_1d(my_h, my_l)
    _j_br, br_ch, br_cl = _dd_argmin_1d(mtx_h, mtx_l)

    # 106-bit game value x^T (M_s y) / sum(x)
    p_gv_h, p_gv_l = _np_two_prod_bounded(x[None, :], my_h[None, :])
    p_gv_l2 = p_gv_l + (x * my_l)[None, :]
    gv_h_arr, gv_l_arr = _np_dd_sum_axis1(p_gv_h, p_gv_l2)
    if sx_h > 0.0:
        gv_h_arr, gv_l_arr = _np_dd_div_scalar_denom(gv_h_arr, gv_l_arr, sx_h, sx_l)
    gv_s = float(gv_h_arr[0]) + float(gv_l_arr[0])

    nc_sh, nc_sl = _dd_scalar_sub(br_rh, br_rl, br_ch, br_cl)
    nc_s = nc_sh + nc_sl
    if nc_s < 0.0:
        nc_s = 0.0

    # Exact Fraction fallback ONLY when extreme exponent spread underflowed M_s or near-106-bit
    # cancellation occurs on small/1-sided matrices (guarantees bit-exactness across 2^1000!)
    needs_fraction = underflowed_entries or (
        (k1 == 1 or k2 == 1 or k1 * k2 <= 4096) and nc_s > 0.0 and nc_s < 1e-24 * max(1.0, span_s)
    )
    if needs_fraction:
        fx_raw = [Fraction(float(v)) for v in x]
        fy_raw = [Fraction(float(v)) for v in y]
        fx_sum = sum(fx_raw)
        fy_sum = sum(fy_raw)
        fx = [v / fx_sum for v in fx_raw] if fx_sum > 0 else fx_raw
        fy = [v / fy_sum for v in fy_raw] if fy_sum > 0 else fy_raw
        if k1 == 1:
            row0 = [Fraction(float(M[0, j])) for j in range(k2)]
            gv_fr = sum(row0[j] * fy[j] for j in range(k2))
            br_r_fr = gv_fr
            br_c_fr = min(row0)
        elif k2 == 1:
            col0 = [Fraction(float(M[i, 0])) for i in range(k1)]
            gv_fr = sum(col0[i] * fx[i] for i in range(k1))
            br_r_fr = max(col0)
            br_c_fr = gv_fr
        else:
            my_fr = [sum(Fraction(float(M[i, j])) * fy[j] for j in range(k2)) for i in range(k1)]
            mtx_fr = [sum(fx[i] * Fraction(float(M[i, j])) for i in range(k1)) for j in range(k2)]
            br_r_fr = max(my_fr)
            br_c_fr = min(mtx_fr)
            gv_fr = sum(fx[i] * my_fr[i] for i in range(k1))
        nc_fr = max(br_r_fr - br_c_fr, Fraction(0))
        span_fr = Fraction(m_max) - Fraction(m_min)
        try:
            gv_out = float(gv_fr)
            br_r_out = float(br_r_fr)
            br_c_out = float(br_c_fr)
            nc_out = float(nc_fr)
            nc_rel_out = float(nc_fr / span_fr) if span_fr > 0 else 0.0
        except OverflowError as exc:
            raise ValueError(
                "NONFINITE_NASHCONV_CERTIFICATE: exact payoff evaluation overflowed"
            ) from exc
        if not (
            math.isfinite(gv_out)
            and math.isfinite(br_r_out)
            and math.isfinite(br_c_out)
            and math.isfinite(nc_out)
            and math.isfinite(nc_rel_out)
        ):
            raise ValueError("NONFINITE_NASHCONV_CERTIFICATE: exact payoff evaluation overflowed")
        return gv_out, br_r_out, br_c_out, nc_out, nc_rel_out

    try:
        gv_out = math.ldexp(gv_s, e_scale)
        br_r_out = math.ldexp(br_rh + br_rl, e_scale)
        br_c_out = math.ldexp(br_ch + br_cl, e_scale)
        nc_out = math.ldexp(nc_s, e_scale)
    except OverflowError as exc:
        raise ValueError(
            "NONFINITE_NASHCONV_CERTIFICATE: exact payoff evaluation overflowed"
        ) from exc
    nc_rel_out = nc_s / span_s if span_s > 0.0 else 0.0
    if not (
        math.isfinite(gv_out)
        and math.isfinite(br_r_out)
        and math.isfinite(br_c_out)
        and math.isfinite(nc_out)
        and math.isfinite(nc_rel_out)
    ):
        raise ValueError("NONFINITE_NASHCONV_CERTIFICATE: NashConv evaluation overflowed")
    return gv_out, br_r_out, br_c_out, nc_out, nc_rel_out


def verify_nash_conv_certificate(
    payoff_matrix: np.ndarray,
    row_strategy: np.ndarray,
    col_strategy: np.ndarray,
    *,
    max_nash_conv: float | None = 1e-6,
    max_nash_conv_rel: float | None = None,
    declared_nash_conv: float | None = None,
    simplex_tol: float = 1e-9,
) -> float:
    """Independently verify simplex feasibility and exact ``NashConv`` (fail-closed!).

    Hardened for ``P1-B5-18``: evaluates exact best-response differences on original unshifted
    entries with compensated ``math.fsum`` and exact ``Fraction`` fallback (eliminating lossy
    anchor rounding on ``[[2^54, 1, 0]]``), and rejects non-finite certificates explicitly.
    """
    if max_nash_conv is None and max_nash_conv_rel is None:
        raise ValueError("At least one of max_nash_conv or max_nash_conv_rel must be specified")
    M = np.asarray(payoff_matrix, dtype=np.float64)
    x = np.asarray(row_strategy, dtype=np.float64).reshape(-1)
    y = np.asarray(col_strategy, dtype=np.float64).reshape(-1)
    if M.ndim != 2 or M.shape != (x.size, y.size) or x.size < 1 or y.size < 1:
        raise ValueError(f"Incompatible payoff/strategy shapes: {M.shape}, {x.shape}, {y.shape}")
    if not (
        bool(np.all(np.isfinite(M)))
        and bool(np.all(np.isfinite(x)))
        and bool(np.all(np.isfinite(y)))
    ):
        raise ValueError("Payoff matrix and strategies must be finite")
    if bool(np.any(x < -simplex_tol)) or abs(math.fsum(float(v) for v in x) - 1.0) > simplex_tol:
        raise ValueError("row_strategy violates simplex constraints")
    if bool(np.any(y < -simplex_tol)) or abs(math.fsum(float(v) for v in y) - 1.0) > simplex_tol:
        raise ValueError("col_strategy violates simplex constraints")

    _gv, _br_r, _br_c, exact_nc, exact_nc_rel = _eval_exact_nash_conv_fp64(M, x, y)

    if declared_nash_conv is not None:
        dec = assert_finite_fp64(declared_nash_conv, "declared_nash_conv")
        if abs(dec - exact_nc) > max(1e-9, 1e-6 * max(exact_nc, 1.0)):
            raise ValueError(
                f"FORGED_NASHCONV_CERTIFICATE: declared={dec:.3e} != exact={exact_nc:.3e}"
            )
    if max_nash_conv is not None:
        thr_abs = assert_finite_fp64(max_nash_conv, "max_nash_conv")
        if thr_abs < 0.0:
            raise ValueError("max_nash_conv must be >= 0")
        if exact_nc > thr_abs:
            raise ValueError(
                f"UNCONVERGED_NASH_EQUILIBRIUM: exact NashConv={exact_nc:.3e} > {thr_abs:.3e}"
            )
    if max_nash_conv_rel is not None:
        thr_rel = assert_finite_fp64(max_nash_conv_rel, "max_nash_conv_rel")
        if thr_rel < 0.0:
            raise ValueError("max_nash_conv_rel must be >= 0")
        if exact_nc_rel > thr_rel:
            raise ValueError(
                f"UNCONVERGED_NASH_EQUILIBRIUM: exact NashConv_rel={exact_nc_rel:.3e} > "
                f"{thr_rel:.3e}"
            )
    return exact_nc


def _deduplicate_matrix_indices(
    M: np.ndarray,
    weights: np.ndarray,
    *,
    axis: int,
    tol: float,
) -> np.ndarray:
    """Select one canonical representative per group of identical rows (axis=0) or cols (axis=1)."""
    order = np.argsort(-weights)
    reps: list[int] = []
    for idx in order:
        i = int(idx)
        vec = M[i, :] if axis == 0 else M[:, i]
        is_dup = False
        for r in reps:
            r_vec = M[r, :] if axis == 0 else M[:, r]
            if float(np.max(np.abs(vec - r_vec))) <= tol:
                is_dup = True
                break
        if not is_dup:
            reps.append(i)
    return np.sort(np.asarray(reps, dtype=np.int64))


def _support_indifference_polish(
    M_eval: np.ndarray,
    x_init: np.ndarray,
    y_init: np.ndarray,
    best_nc: float,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Pure linear-algebra support indifference polish (ZERO scipy.optimize.linprog).

    Hardened for ``P1-B5-18``:
    - Checks exact pure saddle points in O(K1*K2).
    - Deduplicates identical/tied rows & columns BEFORE solving indifference systems
      (solves degenerate tied games like 4 identical ``[-3, 2]`` rows + ``[1, -1]`` to 0.0!).
    - Handles unequal support sizes via combinatorial subset enumeration / QR rank selection.
    - Scales submatrix internally so extreme payoff spans (e.g. ``2^45``) keep condition
      number O(1) while evaluating exact ``NashConv`` directly on ``M_eval``.
    """
    k1, k2 = M_eval.shape
    span = float(np.max(np.abs(M_eval)))
    if span == 0.0:
        return x_init, y_init, 0.0, False
    dup_tol = 1e-12 * max(1.0, span)
    best_x, best_y = x_init, y_init
    improved = False

    # 0. Exact O(K1*K2) pure-strategy saddle point check
    row_mins = np.min(M_eval, axis=1)
    col_maxs = np.max(M_eval, axis=0)
    maximin = float(np.max(row_mins))
    minimax = float(np.min(col_maxs))
    if minimax - maximin <= 1e-13 * max(1.0, span):
        i_s = int(np.argmax(row_mins))
        j_s = int(np.argmin(col_maxs))
        xc = np.zeros(k1, dtype=np.float64)
        yc = np.zeros(k2, dtype=np.float64)
        xc[i_s] = 1.0
        yc[j_s] = 1.0
        nc_s = max(float(np.max(M_eval @ yc) - np.min(xc @ M_eval)), 0.0)
        if nc_s < best_nc:
            best_x, best_y, best_nc, improved = xc, yc, nc_s, True
            if best_nc == 0.0:
                return best_x, best_y, best_nc, improved

    def _try_square_support(sx: np.ndarray, sy: np.ndarray) -> bool:
        nonlocal best_x, best_y, best_nc, improved
        if sx.size == 0 or sy.size == 0 or sx.size != sy.size:
            return False
        m = int(sx.size)
        sub = M_eval[np.ix_(sx, sy)]
        s_sub = float(np.max(np.abs(sub)))
        if s_sub == 0.0:
            return False
        ys: np.ndarray
        xs: np.ndarray
        # P1-B5-18: When span > 2^45 and m <= 16, solve support indifference in exact Fraction
        # so extreme payoff spans mixed with O(1) entries never lose precision!
        if span > 3.5e13 and m <= 16:
            try:
                ay_fr = [[Fraction(0)] * (m + 1) for _ in range(m + 1)]
                ax_fr = [[Fraction(0)] * (m + 1) for _ in range(m + 1)]
                for ii in range(m):
                    for jj in range(m):
                        v_fr = Fraction(float(sub[ii, jj]))
                        ay_fr[ii][jj] = v_fr
                        ax_fr[jj][ii] = v_fr
                    ay_fr[ii][m] = Fraction(-1)
                    ay_fr[m][ii] = Fraction(1)
                    ax_fr[ii][m] = Fraction(-1)
                    ax_fr[m][ii] = Fraction(1)
                rhs_fr = [Fraction(0)] * m + [Fraction(1)]
                sy_fr = _solve_linear_exact_fraction(ay_fr, rhs_fr)[:m]
                sx_fr = _solve_linear_exact_fraction(ax_fr, rhs_fr)[:m]
                ys = np.array([float(v) for v in sy_fr], dtype=np.float64)
                xs = np.array([float(v) for v in sx_fr], dtype=np.float64)
            except (ZeroDivisionError, ValueError, ArithmeticError):
                return False
        else:
            sub_s = sub / s_sub
            A_y = np.zeros((m + 1, m + 1), dtype=np.float64)
            A_y[:m, :m] = sub_s
            A_y[:m, m] = -1.0
            A_y[m, :m] = 1.0
            A_x = np.zeros((m + 1, m + 1), dtype=np.float64)
            A_x[:m, :m] = sub_s.T
            A_x[:m, m] = -1.0
            A_x[m, :m] = 1.0
            rhs = np.zeros(m + 1, dtype=np.float64)
            rhs[m] = 1.0
            try:
                sol_y = np.linalg.solve(A_y, rhs)
                sol_x = np.linalg.solve(A_x, rhs)
            except np.linalg.LinAlgError:
                return False
            ys = sol_y[:m]
            xs = sol_x[:m]
        if not (bool(np.all(np.isfinite(ys))) and bool(np.all(np.isfinite(xs)))):
            return False
        if bool(np.all(ys >= -1e-11)) and bool(np.all(xs >= -1e-11)):
            ys = np.maximum(ys, 0.0)
            xs = np.maximum(xs, 0.0)
            sy_sum = math.fsum(float(v) for v in ys)
            sx_sum = math.fsum(float(v) for v in xs)
            if sy_sum <= 0.0 or sx_sum <= 0.0:
                return False
            ys = ys / sy_sum
            xs = xs / sx_sum
            xc = np.zeros(k1, dtype=np.float64)
            yc = np.zeros(k2, dtype=np.float64)
            xc[sx] = xs
            yc[sy] = ys
            if span > 3.5e13:
                _gv_c, _br_c, _bc_c, nc_c, _nr_c = _eval_exact_nash_conv_fp64(M_eval, xc, yc)
            else:
                nc_c = max(float(np.max(M_eval @ yc) - np.min(xc @ M_eval)), 0.0)
            if nc_c < best_nc:
                best_nc = nc_c
                best_x = xc
                best_y = yc
                improved = True
                return True
        return False

    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    candidates: list[tuple[np.ndarray, np.ndarray]] = []

    def _enqueue_pair(sx: np.ndarray, sy: np.ndarray) -> None:
        if sx.size == 0 or sy.size == 0:
            return
        if sx.size == sy.size:
            key = (tuple(int(i) for i in sx), tuple(int(j) for j in sy))
            if key not in seen:
                seen.add(key)
                candidates.append((sx, sy))
            return
        # Handle unequal support sizes cleanly via bounded subset search on the larger side
        m = min(int(sx.size), int(sy.size))
        if sx.size > sy.size:
            larger, smaller, row_is_larger = sx, sy, True
            scores = x_init[sx]
        else:
            larger, smaller, row_is_larger = sy, sx, False
            scores = y_init[sy]
        ord_l = larger[np.argsort(-scores)]
        # Always include top-m by weight
        sub_list: list[np.ndarray] = [np.sort(ord_l[:m])]
        # Bounded combinatorial sweep when C(len(larger), m) <= 64
        if int(larger.size) <= 10 and math.comb(int(larger.size), m) <= 64:
            from itertools import combinations

            for comb in combinations(ord_l.tolist(), m):
                sub_list.append(np.sort(np.asarray(comb, dtype=np.int64)))
        for s_sub in sub_list:
            sx_c, sy_c = (s_sub, smaller) if row_is_larger else (smaller, s_sub)
            key = (tuple(int(i) for i in sx_c), tuple(int(j) for j in sy_c))
            if key not in seen:
                seen.add(key)
                candidates.append((sx_c, sy_c))

    # Deduplicate identical rows/cols up front!
    uniq_rows = _deduplicate_matrix_indices(M_eval, x_init, axis=0, tol=dup_tol)
    uniq_cols = _deduplicate_matrix_indices(M_eval, y_init, axis=1, tol=dup_tol)
    _enqueue_pair(uniq_rows, uniq_cols)

    # Complementary-slackness best-response regret gaps (scale-normalized!)
    my = M_eval @ y_init
    mtx = x_init @ M_eval
    gap_row = (float(np.max(my)) - my) / span
    gap_col = (mtx - float(np.min(mtx))) / span

    for g_thr in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-8):
        sx = np.intersect1d(np.flatnonzero(gap_row <= g_thr), uniq_rows)
        sy = np.intersect1d(np.flatnonzero(gap_col <= g_thr), uniq_cols)
        _enqueue_pair(sx, sy)

    for p_thr in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6):
        sx = np.intersect1d(np.flatnonzero(x_init > p_thr), uniq_rows)
        sy = np.intersect1d(np.flatnonzero(y_init > p_thr), uniq_cols)
        _enqueue_pair(sx, sy)

    row_order = uniq_rows[np.argsort(gap_row[uniq_rows])]
    col_order = uniq_cols[np.argsort(gap_col[uniq_cols])]
    m_est = max(int(np.sum(x_init[uniq_rows] > 1e-4)), int(np.sum(y_init[uniq_cols] > 1e-4)))
    for m in range(max(1, m_est - 2), min(int(uniq_rows.size), int(uniq_cols.size), m_est + 3) + 1):
        _enqueue_pair(np.sort(row_order[:m]), np.sort(col_order[:m]))

    for sx, sy in candidates:
        if _try_square_support(sx, sy) and best_nc <= 1e-13:
            break
    return best_x, best_y, best_nc, improved


class PDCFRPlusPSROMetaSolver:
    """Strictly additive FP64 Predictive Discounted CFR+ (``PDCFR+``) PSRO meta-solver.

    Eliminates rock-paper-scissors cycling in ``SelfPlayLeagueManager`` and produces
    exact verifiable absolute ``NashConv`` certificates over zero-sum empirical payoff matrices.
    """

    def __init__(self, config: PDCFRPlusConfig | None = None) -> None:
        self.config = config or PDCFRPlusConfig()
        self.enabled = bool(self.config.enabled)

    def solve(self, payoff_matrix: np.ndarray) -> NashMetaSolution:
        """Compute exact FP64 ``PDCFR+`` Nash equilibrium mixture for payoff matrix ``M``."""
        M = np.asarray(payoff_matrix, dtype=np.float64)
        if M.ndim != 2 or M.shape[0] < 1 or M.shape[1] < 1:
            raise ValueError(f"payoff_matrix must be non-empty 2-D, got {M.shape}")
        if not bool(np.all(np.isfinite(M))):
            raise ValueError("payoff_matrix contains non-finite values")

        k1, k2 = M.shape
        m_min_s = float(np.min(M))
        m_max_s = float(np.max(M))
        half_span = 0.5 * m_max_s - 0.5 * m_min_s
        span = half_span  # half-span is guaranteed finite even for [-1e308, +1e308]!
        cfg = self.config

        if not self.enabled:
            x_u = np.full(k1, 1.0 / float(k1), dtype=np.float64)
            y_u = np.full(k2, 1.0 / float(k2), dtype=np.float64)
            gv_e, br_r_e, br_c_e, nc, nc_rel = _eval_exact_nash_conv_fp64(M, x_u, y_u)
            conv_off = (
                (math.isfinite(nc_rel) and nc_rel <= float(cfg.target_nash_conv))
                if cfg.allow_relative_only
                else (math.isfinite(nc) and nc <= float(cfg.target_nash_conv))
            )
            return NashMetaSolution(
                row_strategy=x_u,
                col_strategy=y_u,
                game_value=gv_e,
                row_best_response_value=br_r_e,
                col_best_response_value=br_c_e,
                nash_conv=nc,
                nash_conv_rel=nc_rel,
                n_iter=0,
                converged=conv_off,
                used_support_polish=False,
            )

        if span == 0.0:
            x_u = np.full(k1, 1.0 / float(k1), dtype=np.float64)
            y_u = np.full(k2, 1.0 / float(k2), dtype=np.float64)
            return NashMetaSolution(
                row_strategy=x_u,
                col_strategy=y_u,
                game_value=m_min_s,
                row_best_response_value=m_min_s,
                col_best_response_value=m_min_s,
                nash_conv=0.0,
                nash_conv_rel=0.0,
                n_iter=1,
                converged=True,
                used_support_polish=False,
            )

        # P1-B5-18: Check exact pure-strategy saddle point AND iterated strict dominance + exact
        # duplicate elimination on ORIGINAL UNSHIFTED M BEFORE any centering (prevents 2^54+
        # anchor shift from erasing small differences like 1 vs 0 on 2x3 games!).
        row_mins_orig = np.min(M, axis=1)
        col_maxs_orig = np.max(M, axis=0)
        maximin_orig = float(np.max(row_mins_orig))
        minimax_orig = float(np.min(col_maxs_orig))
        if maximin_orig == minimax_orig:
            i_s = int(np.argmax(row_mins_orig))
            j_s = int(np.argmin(col_maxs_orig))
            x_star = np.zeros(k1, dtype=np.float64)
            y_star = np.zeros(k2, dtype=np.float64)
            x_star[i_s] = 1.0
            y_star[j_s] = 1.0
            v_val = float(M[i_s, j_s])
            return NashMetaSolution(
                row_strategy=x_star,
                col_strategy=y_star,
                game_value=v_val,
                row_best_response_value=v_val,
                col_best_response_value=v_val,
                nash_conv=0.0,
                nash_conv_rel=0.0,
                n_iter=1,
                converged=True,
                used_support_polish=False,
            )

        # Iterated strict dominance + exact bit-identical deduplication on ORIGINAL unshifted M
        # (von Neumann theorem: strictly dominated strategies carry exact 0 weight in EVERY Nash!).
        act_rows = list(range(k1))
        act_cols = list(range(k2))
        if max(k1, k2) <= 256:
            while True:
                changed = False
                # Exact bit-identical row dedup on active columns
                if len(act_rows) > 1:
                    m_sub = M[np.ix_(act_rows, act_cols)]
                    keep_r: list[int] = []
                    for ri_pos, _r_orig in enumerate(act_rows):
                        dup = False
                        for kp in keep_r:
                            if np.array_equal(m_sub[ri_pos], m_sub[kp]):
                                dup = True
                                break
                        if not dup:
                            keep_r.append(ri_pos)
                    if len(keep_r) < len(act_rows):
                        act_rows = [act_rows[p] for p in keep_r]
                        changed = True
                # Exact bit-identical col dedup on active rows
                if len(act_cols) > 1:
                    m_sub = M[np.ix_(act_rows, act_cols)]
                    keep_c: list[int] = []
                    for ci_pos, _c_orig in enumerate(act_cols):
                        dup = False
                        for kp in keep_c:
                            if np.array_equal(m_sub[:, ci_pos], m_sub[:, kp]):
                                dup = True
                                break
                        if not dup:
                            keep_c.append(ci_pos)
                    if len(keep_c) < len(act_cols):
                        act_cols = [act_cols[p] for p in keep_c]
                        changed = True
                # Strict row dominance (row i2 strictly dominates i iff M[i2, :] > M[i, :] all j)
                if len(act_rows) > 1:
                    m_sub = M[np.ix_(act_rows, act_cols)]
                    nr_cur = len(act_rows)
                    dom_r = [False] * nr_cur
                    for i1 in range(nr_cur):
                        for i2 in range(nr_cur):
                            if i1 != i2 and bool(np.all(m_sub[i2] > m_sub[i1])):
                                dom_r[i1] = True
                                break
                    if any(dom_r):
                        act_rows = [act_rows[i] for i in range(nr_cur) if not dom_r[i]]
                        changed = True
                # Strict col dominance (col j2 strictly dominates j iff M[:, j2] < M[:, j] all i)
                if len(act_cols) > 1:
                    m_sub = M[np.ix_(act_rows, act_cols)]
                    nc_cur = len(act_cols)
                    dom_c = [False] * nc_cur
                    for j1 in range(nc_cur):
                        for j2 in range(nc_cur):
                            if j1 != j2 and bool(np.all(m_sub[:, j2] < m_sub[:, j1])):
                                dom_c[j1] = True
                                break
                    if any(dom_c):
                        act_cols = [act_cols[j] for j in range(nc_cur) if not dom_c[j]]
                        changed = True
                if not changed:
                    break

        M_red = M[np.ix_(act_rows, act_cols)]
        kr1, kr2 = M_red.shape
        # Check pure saddle on reduced subgame (catches 1xK / Kx1 / post-dominance saddles!)
        rm_r = np.min(M_red, axis=1)
        cm_r = np.max(M_red, axis=0)
        if float(np.max(rm_r)) == float(np.min(cm_r)):
            ir_s = int(np.argmax(rm_r))
            jr_s = int(np.argmin(cm_r))
            x_star = np.zeros(k1, dtype=np.float64)
            y_star = np.zeros(k2, dtype=np.float64)
            x_star[act_rows[ir_s]] = 1.0
            y_star[act_cols[jr_s]] = 1.0
            gv_e, br_r_e, br_c_e, nc_e, nc_rel_e = _eval_exact_nash_conv_fp64(M, x_star, y_star)
            return NashMetaSolution(
                row_strategy=x_star,
                col_strategy=y_star,
                game_value=gv_e,
                row_best_response_value=br_r_e,
                col_best_response_value=br_c_e,
                nash_conv=nc_e,
                nash_conv_rel=nc_rel_e,
                n_iter=1,
                converged=True,
                used_support_polish=False,
            )

        # Center & scale STRICTLY on the dominance-reduced subgame M_red!
        r_min_s = float(np.min(M_red))
        r_max_s = float(np.max(M_red))
        r_half_span = 0.5 * r_max_s - 0.5 * r_min_s
        r_mid_s = 0.5 * r_min_s + 0.5 * r_max_s
        span_r = max(r_half_span, 1e-300)
        M_red_centered = (0.5 * M_red - 0.5 * r_mid_s) if r_half_span > 1e300 else (M_red - r_mid_s)
        # Keep unshifted M_red for polish whenever span_r > 2^45 so Fraction polish sees exact bits!
        M_polish_eval = M_red if span_r > 3.5e13 else M_red_centered
        Ms = M_red_centered / (0.5 * span_r if r_half_span > 1e300 else span_r)
        # P1-B5-18: Enforce absolute target_nash_conv unless allow_relative_only=True!
        abs_tol = float(cfg.target_nash_conv)
        rel_stop = abs_tol if cfg.allow_relative_only else (abs_tol / max(span_r, 1.0))

        Rp = np.zeros(kr1, dtype=np.float64)
        Qp = np.zeros(kr2, dtype=np.float64)
        u_prev = np.zeros(kr1, dtype=np.float64)
        v_prev = np.zeros(kr2, dtype=np.float64)
        x_acc = np.zeros(kr1, dtype=np.float64)
        y_acc = np.zeros(kr2, dtype=np.float64)
        w_sum = 0.0

        best_x_r = np.full(kr1, 1.0 / float(kr1), dtype=np.float64)
        best_y_r = np.full(kr2, 1.0 / float(kr2), dtype=np.float64)
        if span_r > 3.5e13:
            best_nc_exact = _eval_exact_nash_conv_fp64(M_red, best_x_r, best_y_r)[3]
        else:
            best_nc_exact = max(
                float(np.max(M_red_centered @ best_y_r) - np.min(best_x_r @ M_red_centered)), 0.0
            )
        used_polish = False

        def _rm(reg: np.ndarray) -> np.ndarray:
            s = math.fsum(float(v) for v in reg)
            return (
                reg / s if s > 0.0 else np.full(reg.size, 1.0 / float(reg.size), dtype=np.float64)
            )

        def _is_target_met(nc_abs: float) -> bool:
            if cfg.allow_relative_only:
                return (nc_abs / span_r) <= abs_tol
            return (nc_abs <= abs_tol) and ((nc_abs / span_r) <= abs_tol)

        # Check immediate deduplicated support/saddle polish before long loop
        if cfg.enable_support_polish:
            px, py, pnc, imp = _support_indifference_polish(
                M_polish_eval, best_x_r, best_y_r, best_nc_exact
            )
            if imp:
                best_x_r, best_y_r, best_nc_exact = px, py, pnc
                used_polish = True

        iters_run = 0
        if not _is_target_met(best_nc_exact):
            for t in range(1, int(cfg.max_iter) + 1):
                iters_run = t
                x = _rm(np.maximum(Rp + u_prev, 0.0))
                y = _rm(np.maximum(Qp + v_prev, 0.0))

                My = Ms @ y
                g = float(x @ My)
                u = My - g
                Mtx = Ms.T @ x
                v = g - Mtx

                ta = float(t) ** float(cfg.alpha_pos)
                disc = ta / (ta + 1.0)
                Rp = disc * np.maximum(Rp + u, 0.0)
                Qp = disc * np.maximum(Qp + v, 0.0)
                u_prev = u
                v_prev = v

                wt = float(t) ** float(cfg.gamma_avg)
                x_acc += wt * x
                y_acc += wt * y
                w_sum += wt

                if t % int(cfg.check_interval) == 0 or t == int(cfg.max_iter):
                    xb = x_acc / w_sum
                    yb = y_acc / w_sum
                    nc_avg = (
                        _eval_exact_nash_conv_fp64(M_red, xb, yb)[3]
                        if span_r > 3.5e13
                        else max(
                            float(np.max(M_red_centered @ yb) - np.min(xb @ M_red_centered)), 0.0
                        )
                    )
                    if nc_avg < best_nc_exact:
                        best_nc_exact = nc_avg
                        best_x_r = xb
                        best_y_r = yb
                    nc_last = (
                        _eval_exact_nash_conv_fp64(M_red, x, y)[3]
                        if span_r > 3.5e13
                        else max(
                            float(np.max(M_red_centered @ y) - np.min(x @ M_red_centered)), 0.0
                        )
                    )
                    if nc_last < best_nc_exact:
                        best_nc_exact = nc_last
                        best_x_r = x.copy()
                        best_y_r = y.copy()

                    # Trigger polish directly on M_polish_eval whenever absolute/rel gap remains!
                    if cfg.enable_support_polish and (
                        _is_target_met(best_nc_exact)
                        or (best_nc_exact / span_r) <= max(rel_stop, 1e-6)
                        or t in (50, 250, 500, 1000, int(cfg.max_iter))
                    ):
                        px, py, pnc, imp = _support_indifference_polish(
                            M_polish_eval, best_x_r, best_y_r, best_nc_exact
                        )
                        if imp:
                            best_x_r, best_y_r, best_nc_exact = px, py, pnc
                            used_polish = True
                    if _is_target_met(best_nc_exact):
                        break

        best_x_r = np.maximum(best_x_r, 0.0)
        best_x_r = best_x_r / math.fsum(float(v) for v in best_x_r)
        best_y_r = np.maximum(best_y_r, 0.0)
        best_y_r = best_y_r / math.fsum(float(v) for v in best_y_r)
        best_x = np.zeros(k1, dtype=np.float64)
        best_y = np.zeros(k2, dtype=np.float64)
        best_x[act_rows] = best_x_r
        best_y[act_cols] = best_y_r

        gv_exact, br_row_exact, br_col_exact, nc_exact, nc_rel = _eval_exact_nash_conv_fp64(
            M, best_x, best_y
        )
        converged = (
            (math.isfinite(nc_rel) and nc_rel <= abs_tol)
            if cfg.allow_relative_only
            else (math.isfinite(nc_exact) and nc_exact <= abs_tol and nc_rel <= abs_tol)
        )
        return NashMetaSolution(
            row_strategy=best_x,
            col_strategy=best_y,
            game_value=gv_exact,
            row_best_response_value=br_row_exact,
            col_best_response_value=br_col_exact,
            nash_conv=nc_exact,
            nash_conv_rel=nc_rel,
            n_iter=max(iters_run, 1),
            converged=converged,
            used_support_polish=used_polish,
        )

    def solve_league_meta_nash(
        self,
        league: Any,
        *,
        learner_id: str | None = None,
        snapshot_ids: Sequence[str] | None = None,
        as_of_ts_ns: int | None = None,
        data_mode: DataMode | None = None,
        payoff_snapshot: LeaguePayoffSnapshot | None = None,
    ) -> tuple[dict[str, float], NashMetaSolution | None]:
        """Additive plugin for ``SelfPlayLeagueManager`` returning certified Nash opponent mixture.

        Hardened against ``P0-B5-1``, ``P0-B5-3``, and ``P1-B5-18``:
        - Resolves every unique snapshot ID strictly against ``league._snapshots`` (rejecting
          unregistered IDs, duplicate IDs, non-canonical families outside ``F1``-``F5``,
          unfrozen opponents, and learner self-inclusion when ``learner_id`` is supplied).
        - For Mode A or explicit ``as_of_ts_ns`` historical calls, requires a dated, sealed
          ``LeaguePayoffSnapshot`` (refusing un-timestamped all-history ``league.win_rate``).
        - Withholds uncertified opponent mixtures when ``not sol.converged``.
        - When ``enabled=False`` and ``learner_id`` is provided, delegates verbatim to
          ``league.pfsp_probabilities(learner_id)`` (``0.000e+00`` diff pass-through!).
        """
        eff_mode = coerce_data_mode(data_mode) if data_mode is not None else self.config.data_mode
        as_of_i: int | None = None
        if as_of_ts_ns is not None:
            as_of_i = validate_timestamp_ns(as_of_ts_ns, "as_of_ts_ns", data_mode=eff_mode)

        # P0-B5-3: Historical Mode A / as_of_ts_ns calls MUST use a dated sealed payoff snapshot!
        if eff_mode == DataMode.MODE_A_PRE2024 or as_of_i is not None:
            if payoff_snapshot is None:
                raise ValueError(
                    "SEALED_PAYOFF_SNAPSHOT_REQUIRED: historical Mode A / as_of_ts_ns league "
                    "solve requires a dated sealed LeaguePayoffSnapshot (all-history "
                    "league.win_rate has no as-of boundary)"
                )
            snap_as_of = validate_timestamp_ns(
                payoff_snapshot.as_of_ts_ns,
                "payoff_snapshot.as_of_ts_ns",
                data_mode=eff_mode,
            )
            snap_av = validate_timestamp_array_ns(
                payoff_snapshot.match_avail_ts_ns,
                "payoff_snapshot.match_avail_ts_ns",
                data_mode=eff_mode,
            )
            eff_cutoff = as_of_i if as_of_i is not None else snap_as_of
            if snap_as_of > eff_cutoff or bool(np.any(snap_av > eff_cutoff)):
                raise ValueError(
                    f"CAUSALITY_VIOLATION: payoff_snapshot timestamp exceeds "
                    f"as_of_ts_ns ({eff_cutoff})"
                )
        elif payoff_snapshot is not None:
            validate_timestamp_ns(
                payoff_snapshot.as_of_ts_ns,
                "payoff_snapshot.as_of_ts_ns",
                data_mode=eff_mode,
            )
            validate_timestamp_array_ns(
                payoff_snapshot.match_avail_ts_ns,
                "payoff_snapshot.match_avail_ts_ns",
                data_mode=eff_mode,
            )

        # P0-B5-1: Strict five-family league registry & eligibility resolution!
        registry = getattr(league, "_snapshots", None)
        if not isinstance(registry, Mapping):
            raise ValueError("league must expose registered _snapshots mapping")

        def _assert_exact_league_family(sid_label: str) -> None:
            if (
                payoff_snapshot is not None
                and payoff_snapshot.snapshot_families is not None
                and sid_label in payoff_snapshot.snapshot_families
            ):
                fam: Any = payoff_snapshot.snapshot_families[sid_label]
            elif sid_label in registry:
                fam = getattr(registry[sid_label], "family_name", None)
            else:
                fam = None
            if not isinstance(fam, str) or fam not in CANONICAL_FAMILIES:
                raise ValueError(
                    f"INVALID_LEAGUE_FAMILY: snapshot {sid_label!r} has family_name={fam!r}; "
                    f"must be exact canonical family in {CANONICAL_FAMILIES}"
                )

        # P0-B5-3: Bind historical eligibility directly to payoff_snapshot when provided!
        hist_frozen_set: set[str] | None = None
        if payoff_snapshot is not None:
            if payoff_snapshot.frozen_snapshot_ids is not None:
                hist_frozen_set = set(payoff_snapshot.frozen_snapshot_ids)
            else:
                hist_frozen_set = set(payoff_snapshot.snapshot_ids)

        if learner_id is not None:
            lid = str(learner_id)
            in_snap = (payoff_snapshot is not None) and (lid in set(payoff_snapshot.snapshot_ids))
            if (lid not in registry) and (not in_snap):
                raise ValueError(
                    f"UNREGISTERED_LEARNER: learner_id {lid!r} is not registered in league"
                )
            _assert_exact_league_family(lid)
        else:
            lid = None

        if snapshot_ids is not None:
            raw_ids = [str(s) for s in snapshot_ids]
            if not raw_ids:
                raise ValueError("snapshot_ids must be non-empty")
            if len(set(raw_ids)) != len(raw_ids):
                raise ValueError("DUPLICATE_SNAPSHOT_IDS: snapshot_ids must contain unique IDs")
            for sid in raw_ids:
                if lid is not None and sid == lid:
                    raise ValueError(
                        f"LEARNER_SELF_OPPONENT_REJECTED: learner {lid!r} cannot be an opponent"
                    )
                if hist_frozen_set is not None:
                    if sid not in set(payoff_snapshot.snapshot_ids):  # type: ignore[union-attr]
                        raise ValueError(
                            f"MISSING_PAYOFF_SNAPSHOT_IDS: [{sid!r}] absent from payoff_snapshot"
                        )
                    if sid not in hist_frozen_set:
                        raise ValueError(
                            f"UNFROZEN_OPPONENT_REJECTED: snapshot {sid!r} was not frozen in "
                            "historical payoff_snapshot"
                        )
                    _assert_exact_league_family(sid)
                else:
                    if sid not in registry:
                        raise ValueError(
                            f"UNREGISTERED_LEAGUE_SNAPSHOT: {sid!r} is not registered in league"
                        )
                    snap = registry[sid]
                    _assert_exact_league_family(sid)
                    # P0-B5-1: Require frozen=True for EVERY returned opponent (even when lid=None!)
                    if not bool(getattr(snap, "frozen", False)):
                        raise ValueError(
                            f"UNFROZEN_OPPONENT_REJECTED: snapshot {sid!r} must be frozen"
                        )
            ids = raw_ids
        else:
            if hist_frozen_set is not None:
                ids = sorted(sid for sid in hist_frozen_set if lid is None or sid != lid)
                if not ids:
                    raise ValueError("No eligible frozen snapshots in historical payoff_snapshot")
                for sid in ids:
                    _assert_exact_league_family(sid)
            else:
                ids = sorted(
                    str(sid)
                    for sid, snap in registry.items()
                    if bool(getattr(snap, "frozen", False)) and (lid is None or str(sid) != lid)
                )
                if not ids:
                    raise ValueError("No eligible frozen league snapshots registered")
                for sid in ids:
                    _assert_exact_league_family(sid)

        if not self.enabled:
            if lid is not None:
                # P0-B5-3: Historical disabled PFSP uses ONLY snapshot-bound rates & PFSP params
                # (NEVER live league.pfsp_power / league.pfsp_eps / league.win_rate!)
                if payoff_snapshot is not None:
                    snap_idx_p = {sid: idx for idx, sid in enumerate(payoff_snapshot.snapshot_ids)}
                    missing_p = [sid for sid in [lid, *ids] if sid not in snap_idx_p]
                    if missing_p:
                        raise ValueError(
                            f"MISSING_PAYOFF_SNAPSHOT_IDS: {missing_p} absent from payoff_snapshot"
                        )
                    pfsp_eps = float(payoff_snapshot.pfsp_eps)
                    pfsp_power = float(payoff_snapshot.pfsp_power)
                    lid_i = snap_idx_p[lid]
                    wrs = [float(payoff_snapshot.win_rates[lid_i, snap_idx_p[oid]]) for oid in ids]
                    hard_raw = [((1.0 - p) + pfsp_eps) ** pfsp_power for p in wrs]
                    var_raw = [(p * (1.0 - p)) + pfsp_eps for p in wrs]
                    hard_sum = math.fsum(hard_raw)
                    var_sum = math.fsum(var_raw)
                    unif = 1.0 / float(len(ids))
                    mixed = [
                        0.70 * (h / hard_sum) + 0.20 * (v / var_sum) + 0.10 * unif
                        for h, v in zip(hard_raw, var_raw, strict=True)
                    ]
                    tot_m = math.fsum(mixed)
                    return {oid: m / tot_m for oid, m in zip(ids, mixed, strict=True)}, None

                # P0-B5-1: Live Mode B disabled PFSP — if snapshot_ids was explicitly pinned,
                # compute strictly over validated `ids` (immune to concurrent registration!); if
                # delegating to league.pfsp_probabilities(lid), strictly validate returned keys,
                # learner exclusion, and simplex before release!
                if snapshot_ids is None:
                    raw_pfsp = dict(league.pfsp_probabilities(lid))
                    if lid in raw_pfsp or set(raw_pfsp.keys()) != set(ids):
                        raise ValueError(
                            "LEAGUE_PFSP_ELIGIBLE_SET_MISMATCH: league.pfsp_probabilities() keys "
                            f"{sorted(raw_pfsp.keys())} != validated eligible set {sorted(ids)}"
                        )
                    clean_pfsp: dict[str, float] = {}
                    for oid in ids:
                        pv = assert_finite_fp64(raw_pfsp[oid], f"pfsp[{oid}]")
                        if pv < 0.0:
                            raise ValueError(
                                f"LEAGUE_PFSP_INVALID_SIMPLEX: negative prob {pv} for {oid!r}"
                            )
                        clean_pfsp[oid] = pv
                    if abs(math.fsum(clean_pfsp.values()) - 1.0) > 1e-12:
                        raise ValueError(
                            "LEAGUE_PFSP_INVALID_SIMPLEX: delegated PFSP probs do not sum to 1"
                        )
                    return clean_pfsp, None

                pfsp_eps = assert_finite_fp64(getattr(league, "pfsp_eps", 0.05), "pfsp_eps")
                pfsp_power = assert_finite_fp64(getattr(league, "pfsp_power", 2.0), "pfsp_power")
                if pfsp_eps <= 0.0 or pfsp_power < 0.0:
                    raise ValueError("Invalid league PFSP parameters")
                wrs = [float(league.win_rate(lid, oid)) for oid in ids]
                hard_raw = [((1.0 - p) + pfsp_eps) ** pfsp_power for p in wrs]
                var_raw = [(p * (1.0 - p)) + pfsp_eps for p in wrs]
                hard_sum = math.fsum(hard_raw)
                var_sum = math.fsum(var_raw)
                unif = 1.0 / float(len(ids))
                mixed = [
                    0.70 * (h / hard_sum) + 0.20 * (v / var_sum) + 0.10 * unif
                    for h, v in zip(hard_raw, var_raw, strict=True)
                ]
                tot_m = math.fsum(mixed)
                return {oid: m / tot_m for oid, m in zip(ids, mixed, strict=True)}, None
            u = 1.0 / float(len(ids))
            return {sid: u for sid in ids}, None

        k = len(ids)
        M = np.zeros((k, k), dtype=np.float64)
        if payoff_snapshot is not None:
            snap_idx = {sid: idx for idx, sid in enumerate(payoff_snapshot.snapshot_ids)}
            missing = [sid for sid in ids if sid not in snap_idx]
            if missing:
                raise ValueError(
                    f"MISSING_PAYOFF_SNAPSHOT_IDS: {missing} absent from payoff_snapshot"
                )
            for i, sid_i in enumerate(ids):
                for j, sid_j in enumerate(ids):
                    if i != j:
                        M[i, j] = (
                            float(payoff_snapshot.win_rates[snap_idx[sid_i], snap_idx[sid_j]]) - 0.5
                        )
        else:
            for i, sid_i in enumerate(ids):
                for j, sid_j in enumerate(ids):
                    if i != j:
                        M[i, j] = float(league.win_rate(sid_i, sid_j)) - 0.5

        M_skew = 0.5 * (M - M.T)
        sol = self.solve(M_skew)
        # P1-B5-18: Withhold uncertified league mixtures!
        if not sol.converged:
            raise ValueError(
                f"UNCERTIFIED_LEAGUE_NASH: exact NashConv={sol.nash_conv:.3e} exceeds target "
                f"{self.config.target_nash_conv:.3e}; refusing to emit uncertified mixture"
            )
        verify_nash_conv_certificate(
            M_skew,
            sol.row_strategy,
            sol.col_strategy,
            max_nash_conv=(
                None if self.config.allow_relative_only else self.config.target_nash_conv
            ),
            max_nash_conv_rel=(
                self.config.target_nash_conv if self.config.allow_relative_only else None
            ),
            declared_nash_conv=sol.nash_conv,
        )
        probs = {sid: float(sol.row_strategy[i]) for i, sid in enumerate(ids)}
        return probs, sol


def _torch_dd_bmm_vec_fp64(M64: Tensor, vec64: Tensor) -> tuple[Tensor, Tensor]:
    """Exact 106-bit batched matrix-vector product ``(hi, lo)`` on ORIGINAL entries (P1-B5-19)."""
    p_hi, p_lo = _torch_two_prod_fp64(M64, vec64.unsqueeze(1))
    return _torch_dd_sum_last_dim_fp64(p_hi, p_lo)


def _entropic_nash_logits_from_orig_fp64(
    M64_raw: Tensor,
    Mt_raw: Tensor,
    x: Tensor,
    y: Tensor,
    tau_f: float,
    *,
    ia: Tensor | None = None,
    ja: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute exact original-entry entropic logits ``(logit_x, logit_y, sm_x, sm_y)`` (P1-B5-19).

    NEVER pre-centers ``M64_raw`` (which would erase ``1 vs 0`` next to ``2^54`` in
    ``[[2^54, 1, 0]]``!): evaluates ``M @ y`` and ``-M^T @ x`` directly in 106-bit Dekker/Knuth
    double-double arithmetic and shifts each player's logits by their OWN anchor/max in 106-bit!
    """
    inv_t = 1.0 / float(tau_f)
    my_hi, my_lo = _torch_dd_bmm_vec_fp64(M64_raw, y)
    mtx_hi, mtx_lo = _torch_dd_bmm_vec_fp64(Mt_raw, x)
    col_hi, col_lo = -mtx_hi, -mtx_lo

    ia_eff = my_hi.argmax(dim=-1, keepdim=True) if ia is None else ia
    ja_eff = col_hi.argmax(dim=-1, keepdim=True) if ja is None else ja

    # Subtract anchor in 106-bit DD so additive shifts (+2^50) cancel identically while preserving
    # 100% of small entry differences ([[2^54, 1, 0]] anchors col at 0.0 -> [-2^54, -1.0, 0.0]!)
    dx_h, dx_e = _torch_two_sum_fp64(my_hi, -my_hi.gather(-1, ia_eff))
    lx = (dx_h + (dx_e + (my_lo - my_lo.gather(-1, ia_eff)))) * inv_t

    dy_h, dy_e = _torch_two_sum_fp64(col_hi, -col_hi.gather(-1, ja_eff))
    ly = (dy_h + (dy_e + (col_lo - col_lo.gather(-1, ja_eff)))) * inv_t

    sm_x = torch.softmax(lx - lx.amax(dim=-1, keepdim=True), dim=-1)
    sm_y = torch.softmax(ly - ly.amax(dim=-1, keepdim=True), dim=-1)
    return lx, ly, sm_x, sm_y


class _ImplicitEntropicNashFn(torch.autograd.Function):
    """Original-entry 106-bit homotopy Newton + verified implicit backward (P1-B5-19)."""

    @staticmethod
    def _damped_newton_stage(
        M64_raw: Tensor,
        Mt_raw: Tensor,
        u: Tensor,
        v: Tensor,
        tau_stage: float,
        n_steps: int,
        eye_x: Tensor,
        eye_y: Tensor,
    ) -> tuple[Tensor, Tensor]:
        bsz, k1, k2 = M64_raw.shape
        inv_t = 1.0 / float(tau_stage)
        reg_eye = 1e-12 * torch.eye(k1 + k2, device=M64_raw.device, dtype=torch.float64).unsqueeze(
            0
        )

        for _ in range(n_steps):
            x = torch.softmax(u, dim=-1)
            y = torch.softmax(v, dim=-1)
            ia = x.argmax(dim=-1, keepdim=True)
            ja = y.argmax(dim=-1, keepdim=True)
            u = u - u.gather(-1, ia)
            v = v - v.gather(-1, ja)

            lx, ly, sm_x0, sm_y0 = _entropic_nash_logits_from_orig_fp64(
                M64_raw, Mt_raw, x, y, tau_stage, ia=ia, ja=ja
            )
            fp0 = torch.maximum(
                (x - sm_x0).abs().amax(dim=-1, keepdim=True),
                (y - sm_y0).abs().amax(dim=-1, keepdim=True),
            )
            # NEW-P2-2: Strictly device-side convergence mask (ZERO host sync in Newton loop!)
            active_row = fp0 > 1e-14

            ru = u - lx
            rv = v - ly
            cur_res = ru.pow(2).sum(dim=-1, keepdim=True) + rv.pow(2).sum(dim=-1, keepdim=True)

            # Exact Jacobian blocks anchored at winning (ia, ja):
            # (M - M[:, :, ja]) @ Py == M @ Py identically since Py @ 1 == 0!
            # And row-difference M_row - M_row[:, :, ja] cancels +2^50 without erasing 1 vs 0!
            M_row_diff = M64_raw - M64_raw.gather(1, ia.unsqueeze(-1).expand(bsz, 1, k2))
            M_j_x = (M_row_diff - M_row_diff.gather(2, ja.unsqueeze(1).expand(bsz, k1, 1))) * inv_t
            Mt_col_diff = Mt_raw - Mt_raw.gather(1, ja.unsqueeze(-1).expand(bsz, 1, k1))
            Mt_j_y = (
                Mt_col_diff - Mt_col_diff.gather(2, ia.unsqueeze(1).expand(bsz, k2, 1))
            ) * inv_t

            Px = torch.diag_embed(x) - x.unsqueeze(-1) * x.unsqueeze(-2)
            Py = torch.diag_embed(y) - y.unsqueeze(-1) * y.unsqueeze(-2)
            J_top = torch.cat([eye_x, -torch.bmm(M_j_x, Py)], dim=-1)
            J_bot = torch.cat([torch.bmm(Mt_j_y, Px), eye_y], dim=-1)
            J = torch.cat([J_top, J_bot], dim=-2)
            rhs = -torch.cat([ru, rv], dim=-1).unsqueeze(-1)
            try:
                delta = torch.linalg.solve(J, rhs).squeeze(-1)
            except RuntimeError:
                delta = torch.linalg.solve(J + reg_eye, rhs).squeeze(-1)
            du, dv = delta[:, :k1], delta[:, k1:]

            best_u, best_v, best_fp, best_r = u, v, fp0, cur_res
            for alpha_ls in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
                uc = u + alpha_ls * du
                vc = v + alpha_ls * dv
                uc = uc - uc.gather(-1, ia)
                vc = vc - vc.gather(-1, ja)
                xc = torch.softmax(uc, dim=-1)
                yc = torch.softmax(vc, dim=-1)
                lxc, lyc, sm_xc, sm_yc = _entropic_nash_logits_from_orig_fp64(
                    M64_raw, Mt_raw, xc, yc, tau_stage, ia=ia, ja=ja
                )
                ruc = uc - lxc
                rvc = vc - lyc
                rc = ruc.pow(2).sum(dim=-1, keepdim=True) + rvc.pow(2).sum(dim=-1, keepdim=True)
                fpc = torch.maximum(
                    (xc - sm_xc).abs().amax(dim=-1, keepdim=True),
                    (yc - sm_yc).abs().amax(dim=-1, keepdim=True),
                )
                imp = (
                    active_row
                    & torch.isfinite(rc)
                    & ((rc < best_r) | ((rc <= best_r * 1.01) & (fpc < best_fp)))
                )
                best_u = torch.where(imp, uc, best_u)
                best_v = torch.where(imp, vc, best_v)
                best_fp = torch.where(imp, fpc, best_fp)
                best_r = torch.where(imp, rc, best_r)
            u, v = best_u, best_v
        return u, v

    @staticmethod
    def forward(
        ctx: Any,
        payoff_matrix: Tensor,
        tau: float,
        n_extragrad: int,
        n_newton: int,
        max_kkt_residual: float,
        use_continuation: bool,
    ) -> tuple[Tensor, Tensor]:
        M64_raw = payoff_matrix.detach().to(dtype=torch.float64)
        Mt_raw = M64_raw.transpose(-1, -2).contiguous()
        bsz, k1, k2 = M64_raw.shape
        device = M64_raw.device
        tau_f = float(tau)

        # P1-B5-19: Exact 1-sided closed form directly on ORIGINAL entries (zero centering loss!)
        if k1 == 1:
            x_star = torch.ones((bsz, 1), device=device, dtype=torch.float64)
            col_u = -M64_raw[:, 0, :]
            ly = (col_u - col_u.amax(dim=-1, keepdim=True)) / tau_f
            y_star = torch.softmax(ly, dim=-1)
        elif k2 == 1:
            y_star = torch.ones((bsz, 1), device=device, dtype=torch.float64)
            row_u = M64_raw[:, :, 0]
            lx = (row_u - row_u.amax(dim=-1, keepdim=True)) / tau_f
            x_star = torch.softmax(lx, dim=-1)
        else:
            # Measure true entry variation without destructive scalar pre-centering
            m_min_b = M64_raw.amin(dim=(-2, -1))
            m_max_b = M64_raw.amax(dim=(-2, -1))
            half_span_b = 0.5 * m_max_b - 0.5 * m_min_b
            m_span = float(half_span_b.amax())

            u = torch.zeros((bsz, k1), device=device, dtype=torch.float64)
            v = torch.zeros((bsz, k2), device=device, dtype=torch.float64)

            if m_span > 0.0:
                eye_x = (
                    torch.eye(k1, device=device, dtype=torch.float64)
                    .unsqueeze(0)
                    .expand(bsz, -1, -1)
                )
                eye_y = (
                    torch.eye(k2, device=device, dtype=torch.float64)
                    .unsqueeze(0)
                    .expand(bsz, -1, -1)
                )

                if use_continuation and m_span > 2.0 * tau_f:
                    ratio_log = math.log(max(m_span / tau_f, 1.0))
                    n_stages = min(75, max(2, int(math.ceil(ratio_log / math.log(2.85))) + 1))
                    stages = [
                        m_span * ((tau_f / m_span) ** (float(si) / float(n_stages - 1)))
                        for si in range(n_stages - 1)
                    ]
                    stages.append(tau_f)
                    per_stage_steps = max(4, min(10, int(n_newton)))
                    for st_idx, tau_s in enumerate(stages):
                        steps_here = int(n_newton) if st_idx == len(stages) - 1 else per_stage_steps
                        u, v = _ImplicitEntropicNashFn._damped_newton_stage(
                            M64_raw, Mt_raw, u, v, tau_s, steps_here, eye_x, eye_y
                        )
                else:
                    m_norm = half_span_b.clamp(min=1e-12).unsqueeze(-1)
                    eta = (0.35 * tau_f / m_norm).clamp(min=1e-6, max=0.5)
                    for _ in range(int(n_extragrad)):
                        x = torch.softmax(u, dim=-1)
                        y = torch.softmax(v, dim=-1)
                        gu, gv, _, _ = _entropic_nash_logits_from_orig_fp64(
                            M64_raw, Mt_raw, x, y, tau_f
                        )
                        gu = gu - gu.amax(dim=-1, keepdim=True)
                        gv = gv - gv.amax(dim=-1, keepdim=True)
                        u_mid = (1.0 - eta) * u + eta * gu
                        v_mid = (1.0 - eta) * v + eta * gv
                        x_mid = torch.softmax(u_mid, dim=-1)
                        y_mid = torch.softmax(v_mid, dim=-1)
                        gu2, gv2, _, _ = _entropic_nash_logits_from_orig_fp64(
                            M64_raw, Mt_raw, x_mid, y_mid, tau_f
                        )
                        gu2 = gu2 - gu2.amax(dim=-1, keepdim=True)
                        gv2 = gv2 - gv2.amax(dim=-1, keepdim=True)
                        u = (1.0 - eta) * u + eta * gu2
                        v = (1.0 - eta) * v + eta * gv2

                    u, v = _ImplicitEntropicNashFn._damped_newton_stage(
                        M64_raw, Mt_raw, u, v, tau_f, int(n_newton), eye_x, eye_y
                    )

            x_star = torch.softmax(u, dim=-1)
            y_star = torch.softmax(v, dim=-1)

        # P1-B5-19: Certify ACTUAL RETURNED dtype strategies against the ORIGINAL game M64_raw!
        x_out = x_star.to(dtype=payoff_matrix.dtype)
        y_out = y_star.to(dtype=payoff_matrix.dtype)
        x_pub64 = x_out.to(dtype=torch.float64)
        y_pub64 = y_out.to(dtype=torch.float64)
        _, _, sm_x, sm_y = _entropic_nash_logits_from_orig_fp64(
            M64_raw, Mt_raw, x_pub64, y_pub64, tau_f
        )
        fp_res_per_game = torch.maximum(
            (x_pub64 - sm_x).abs().amax(dim=-1), (y_pub64 - sm_y).abs().amax(dim=-1)
        )
        fp_res = fp_res_per_game.amax()
        req_tol = float(max_kkt_residual)
        if (
            not (torch.isfinite(x_pub64).all() and torch.isfinite(y_pub64).all())
            or not bool(torch.isfinite(fp_res_per_game).all())
            or bool((fp_res_per_game > req_tol).any())
        ):
            raise RuntimeError(
                f"ENTROPIC_NASH_UNCONVERGED: fixed-point KKT residual {float(fp_res):.3e} > "
                f"max_kkt_residual {req_tol:.3e}; refusing to differentiate unconverged iterate"
            )

        # Save verified ORIGINAL game M64_raw + verified equilibrium for exact implicit backward!
        ctx.save_for_backward(M64_raw, x_star, y_star)
        ctx.tau = tau_f
        ctx.orig_dtype = payoff_matrix.dtype
        return x_out, y_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        gx, gy = grad_outputs[0], grad_outputs[1]
        M64_raw, x, y = ctx.saved_tensors
        inv_tau = 1.0 / float(ctx.tau)
        bsz, k1, k2 = M64_raw.shape
        device = M64_raw.device

        gx64 = (
            torch.zeros((bsz, k1), device=device, dtype=torch.float64)
            if gx is None
            else gx.to(device=device, dtype=torch.float64)
        )
        gy64 = (
            torch.zeros((bsz, k2), device=device, dtype=torch.float64)
            if gy is None
            else gy.to(device=device, dtype=torch.float64)
        )
        Px = torch.diag_embed(x) - x.unsqueeze(-1) * x.unsqueeze(-2)
        Py = torch.diag_embed(y) - y.unsqueeze(-1) * y.unsqueeze(-2)
        eye_x = torch.eye(k1, device=device, dtype=torch.float64).unsqueeze(0).expand(bsz, -1, -1)
        eye_y = torch.eye(k2, device=device, dtype=torch.float64).unsqueeze(0).expand(bsz, -1, -1)
        Mt_raw = M64_raw.transpose(-1, -2)

        # Exact invariant anchoring at winning (ia, ja):
        # (M - M[:, :, ja]) @ Py == M @ Py identically (Py @ 1 == 0) AND
        # (M^T - M^T[:, :, ia]) @ Px == M^T @ Px identically (Px @ 1 == 0)!
        ia = x.argmax(dim=-1, keepdim=True)
        ja = y.argmax(dim=-1, keepdim=True)
        M_col_anc = M64_raw - M64_raw.gather(2, ja.unsqueeze(1).expand(bsz, k1, 1))
        Mt_row_anc = Mt_raw - Mt_raw.gather(2, ia.unsqueeze(1).expand(bsz, k2, 1))

        # Adjoint linear system J^T [lam_x; lam_y] = [g_x; g_y] (guaranteed non-singular!)
        JT_top = torch.cat([eye_x, inv_tau * torch.bmm(M_col_anc, Py)], dim=-1)
        JT_bot = torch.cat([-inv_tau * torch.bmm(Mt_row_anc, Px), eye_y], dim=-1)
        JT = torch.cat([JT_top, JT_bot], dim=-2)
        rhs = torch.cat([gx64, gy64], dim=-1).unsqueeze(-1)
        lam = torch.linalg.solve(JT, rhs).squeeze(-1)
        lam_x, lam_y = lam[:, :k1], lam[:, k1:]
        Px_lx = torch.bmm(Px, lam_x.unsqueeze(-1)).squeeze(-1)
        Py_ly = torch.bmm(Py, lam_y.unsqueeze(-1)).squeeze(-1)
        grad_M = inv_tau * (
            Px_lx.unsqueeze(-1) * y.unsqueeze(-2) - x.unsqueeze(-1) * Py_ly.unsqueeze(-2)
        )
        return grad_M.to(dtype=ctx.orig_dtype), None, None, None, None, None


@dataclass(frozen=True)
class EntropicNashOutput:
    """Output of ``DifferentiableEntropicNashLayer``."""

    row_strategy: Tensor  # [..., K1]
    col_strategy: Tensor  # [..., K2]
    game_value: Tensor  # [...]
    fixed_point_residual: Tensor  # 0-D scalar tensor computed on RETURNED strategies!
    is_baseline_decision: bool = False  # P1-B5-19: distinguishes baseline pass-through/blend!
    equilibrium_certified: bool = True  # True iff returned strategies satisfy fixed-point tol!


class DifferentiableEntropicNashLayer(nn.Module):
    """Implicit-differentiation entropic zero-sum Nash equilibrium layer (FP64 gradcheckable).

    Solves ``max_{x in Delta} min_{y in Delta} x^T M y + tau * H(x) - tau * H(y)`` via
    homotopy-continuation FP64 zero-mean logit Newton, gates output & implicit adjoint on
    a verified KKT residual (``P1-B5-19``), and provides a Single-Zero ``W_out = 0`` baseline
    blending gate when ``baseline_row``/``baseline_col`` are supplied (``P1-B5-1``).
    """

    def __init__(
        self,
        *,
        tau: float = 0.5,
        n_extragrad: int = 35,
        n_newton: int = 20,
        max_kkt_residual: float = 1e-7,
        use_continuation: bool = True,
        residual_hidden_dim: int = 16,
        seed: int = 150506,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(tau)) or float(tau) <= 0.0:
            raise ValueError(f"tau must be finite > 0, got {tau}")
        if n_extragrad < 1 or n_newton < 1:
            raise ValueError("n_extragrad and n_newton must be >= 1")
        if not math.isfinite(float(max_kkt_residual)) or float(max_kkt_residual) <= 0.0:
            raise ValueError(f"max_kkt_residual must be finite > 0, got {max_kkt_residual}")
        if residual_hidden_dim < 1:
            raise ValueError("residual_hidden_dim must be >= 1")
        self.tau = float(tau)
        self.n_extragrad = int(n_extragrad)
        self.n_newton = int(n_newton)
        self.max_kkt_residual = float(max_kkt_residual)
        self.use_continuation = bool(use_continuation)
        self.enabled = bool(enabled)

        # P1-B5-1: Single-Zero W_out = 0 baseline blending gate (step-0 exact baseline identity!)
        self.base_gate_in = _make_isolated_linear(
            3, int(residual_hidden_dim), bias=True, dtype=torch.float32
        )
        self.base_gate_out = _make_isolated_linear(
            int(residual_hidden_dim), 1, bias=False, dtype=torch.float32
        )
        _init_orthogonal_isolated(self.base_gate_in.weight, seed=int(seed))
        with torch.no_grad():
            self.base_gate_in.bias.fill_(0.25)
            self.base_gate_out.weight.zero_()

    @staticmethod
    def _validate_baseline_strategy(
        strat: Tensor,
        name: str,
        b: int,
        k: int,
        squeeze_b: bool,
        device: torch.device,
    ) -> Tensor:
        _assert_ieee_fp32_or_fp64(strat, name)
        s_2d = strat.unsqueeze(0) if (squeeze_b and strat.ndim == 1) else strat
        if tuple(s_2d.shape) != (b, k):
            raise ValueError(f"{name} shape {tuple(s_2d.shape)} != {(b, k)}")
        s64 = s_2d.to(device=device, dtype=torch.float64)
        if not torch.isfinite(s64).all():
            raise ValueError(f"{name} must be finite")
        if bool((s64 < -1e-9).any()) or bool(((s64.sum(dim=-1) - 1.0).abs() > 1e-6).any()):
            raise ValueError(f"{name} must be a valid probability simplex strategy")
        return s64

    def forward(
        self,
        payoff_matrix: Tensor,
        *,
        baseline_row: Tensor | None = None,
        baseline_col: Tensor | None = None,
    ) -> EntropicNashOutput:
        """Compute differentiable entropic Nash strategies ``(row_strategy, col_strategy)``."""
        assert_strict_ieee_fp32_runtime_policy(device=payoff_matrix.device)
        _assert_ieee_fp32_or_fp64(payoff_matrix, "payoff_matrix")
        if payoff_matrix.ndim == 2:
            m3 = payoff_matrix.unsqueeze(0)
            squeeze_b = True
        elif payoff_matrix.ndim == 3:
            m3 = payoff_matrix
            squeeze_b = False
        else:
            raise ValueError(
                f"payoff_matrix must be [B, K1, K2] or [K1, K2], got {tuple(payoff_matrix.shape)}"
            )
        if not torch.isfinite(m3).all():
            raise ValueError("payoff_matrix contains non-finite values")
        b, k1, k2 = m3.shape
        device = m3.device
        out_dtype = m3.dtype

        m64 = m3.to(dtype=torch.float64)
        mt64 = m64.transpose(-1, -2).contiguous()

        def _compute_public_fp_residual(x_eval: Tensor, y_eval: Tensor) -> Tensor:
            """Evaluate fixed-point residual directly against ORIGINAL m64 in 106-bit (P1-B5-19)."""
            with torch.no_grad():
                _, _, sm_x_e, sm_y_e = _entropic_nash_logits_from_orig_fp64(
                    m64, mt64, x_eval, y_eval, self.tau
                )
                return torch.maximum((x_eval - sm_x_e).abs().amax(), (y_eval - sm_y_e).abs().amax())

        def _compute_game_value(x_eval: Tensor, y_eval: Tensor) -> Tensor:
            """Compute exact game value x^T M y without destructive scalar centering."""
            return torch.einsum("bi,bij,bj->b", x_eval, m64, y_eval)

        # P3-P1-5: Construct BOTH baseline sides consistently (defaulting omitted side to uniform)
        # BEFORE enabled/disabled branching so one-sided baselines have 0.000e+00 step-0 parity!
        has_baseline = (baseline_row is not None) or (baseline_col is not None)
        br64 = (
            self._validate_baseline_strategy(baseline_row, "baseline_row", b, k1, squeeze_b, device)
            if baseline_row is not None
            else torch.full((b, k1), 1.0 / float(k1), device=device, dtype=torch.float64)
        )
        bc64 = (
            self._validate_baseline_strategy(baseline_col, "baseline_col", b, k2, squeeze_b, device)
            if baseline_col is not None
            else torch.full((b, k2), 1.0 / float(k2), device=device, dtype=torch.float64)
        )

        if not self.enabled:
            x_u = br64.to(dtype=out_dtype)
            y_u = bc64.to(dtype=out_dtype)
            x_u64 = x_u.to(dtype=torch.float64)
            y_u64 = y_u.to(dtype=torch.float64)
            gv = _compute_game_value(x_u64, y_u64)
            fp_off = _compute_public_fp_residual(x_u64, y_u64)
            return EntropicNashOutput(
                row_strategy=x_u.squeeze(0) if squeeze_b else x_u,
                col_strategy=y_u.squeeze(0) if squeeze_b else y_u,
                game_value=(gv.squeeze(0) if squeeze_b else gv).to(dtype=out_dtype),
                fixed_point_residual=fp_off,
                is_baseline_decision=True,
                equilibrium_certified=False,
            )

        # P1-B5-19: Pass ORIGINAL m3 directly (NO lossy scalar pre-centering!)
        x_s, y_s = _ImplicitEntropicNashFn.apply(
            m3,
            self.tau,
            self.n_extragrad,
            self.n_newton,
            self.max_kkt_residual,
            self.use_continuation,
        )
        x64 = x_s.to(dtype=torch.float64)
        y64 = y_s.to(dtype=torch.float64)

        # P1-B5-1 & P3-P1-5: When ANY baseline side is provided, anchor BOTH sides identically to
        # the consistent (br64, bc64) baseline pair at step 0 via Single-Zero W_out = 0 gate!
        if has_baseline:
            d_row_mag = (x64 - br64).pow(2).mean(dim=-1)
            d_col_mag = (y64 - bc64).pow(2).mean(dim=-1)
            m_half_span = 0.5 * m64.amax(dim=(-2, -1)) - 0.5 * m64.amin(dim=(-2, -1))
            m_mag = torch.where(
                m_half_span > 1e6,
                torch.full_like(m_half_span, 1e6),
                m_half_span,
            )
            g_feats = torch.stack(
                (torch.tanh(d_row_mag), torch.tanh(d_col_mag), torch.tanh(m_mag)), dim=-1
            )  # [B, 3]
            h_g = torch.tanh(
                F.linear(
                    g_feats,
                    self.base_gate_in.weight.to(device=device, dtype=torch.float64),
                    self.base_gate_in.bias.to(device=device, dtype=torch.float64),
                )
            )
            alpha_g = torch.tanh(
                F.linear(h_g, self.base_gate_out.weight.to(device=device, dtype=torch.float64))
            )  # [B, 1] -> exact 0.0 at step 0!
            x_cand = br64 + alpha_g * (x64 - br64)
            if bool((x_cand < 0.0).any()):
                x_pos = F.relu(x_cand)
                x_cand = x_pos / x_pos.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            x64 = x_cand
            x_s = x64.to(dtype=out_dtype)

            y_cand = bc64 + alpha_g * (y64 - bc64)
            if bool((y_cand < 0.0).any()):
                y_pos = F.relu(y_cand)
                y_cand = y_pos / y_pos.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            y64 = y_cand
            y_s = y64.to(dtype=out_dtype)

        # P1-B5-19: ALWAYS compute public residual on the ACTUAL RETURNED out_dtype strategies!
        x_pub64 = x_s.to(dtype=torch.float64)
        y_pub64 = y_s.to(dtype=torch.float64)
        fp_res = _compute_public_fp_residual(x_pub64, y_pub64)
        eq_cert = (not has_baseline) and (float(fp_res) <= self.max_kkt_residual)
        gv = _compute_game_value(x64, y64)

        return EntropicNashOutput(
            row_strategy=attach_strict_ieee_fp32_backward_guard(
                x_s.squeeze(0) if squeeze_b else x_s
            ),
            col_strategy=attach_strict_ieee_fp32_backward_guard(
                y_s.squeeze(0) if squeeze_b else y_s
            ),
            game_value=attach_strict_ieee_fp32_backward_guard(
                (gv.squeeze(0) if squeeze_b else gv).to(dtype=out_dtype)
            ),
            fixed_point_residual=fp_res,
            is_baseline_decision=has_baseline,
            equilibrium_certified=eq_cert,
        )


# ---------------------------------------------------------------------------
# Unified Strictly Additive Facade: V15SotaDecisionStack
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V15SotaDecisionStackConfig:
    """Unified configuration composing all 6 strictly additive SOTA decision primitives."""

    spectral_kelly: SpectralKellyConfig = SpectralKellyConfig()
    adahedge: AdaHedgeConfig = AdaHedgeConfig()
    proximal_dfl: ProximalDFLConfig = ProximalDFLConfig()
    multi_horizon_ow: MultiHorizonOWConfig = MultiHorizonOWConfig()
    governor: ConformalEValueConfig = ConformalEValueConfig()
    pdcfr_plus: PDCFRPlusConfig = PDCFRPlusConfig()
    entropic_nash_tau: float = 0.5
    entropic_nash_enabled: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        for _bname in ("entropic_nash_enabled", "enabled"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"V15SotaDecisionStackConfig.{_bname} must be strict bool, "
                    f"got {type(_bval).__name__}"
                )
        tau_v = assert_finite_fp64(self.entropic_nash_tau, "entropic_nash_tau")
        if tau_v <= 0.0:
            raise ValueError(f"entropic_nash_tau must be > 0, got {tau_v}")


class V15SotaDecisionStack(nn.Module):
    """Unified strictly-additive orchestrator for all 6 ``v15-b5`` SOTA decision primitives.

    Operates exclusively inside MARS-TITAN's 5 canonical families ``F1``-``F5`` and their
    internal variations. Setting ``enabled=False`` bypasses every stage with ``0.000e+00``
    bit-identical pass-through and zero global RNG mutation; re-enabling preserves per-component
    configured opt-outs (``P2-B5-8``).
    """

    def __init__(
        self,
        config: V15SotaDecisionStackConfig | None = None,
        *,
        base_dfl: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config or V15SotaDecisionStackConfig()
        self.enabled = bool(self.config.enabled)

        # P2-B5-8: Preserve per-component configured enabled flags across master toggle!
        self._configured_enabled: dict[str, bool] = {
            "spectral_kelly": bool(self.config.spectral_kelly.enabled),
            "adahedge_aggregator": bool(self.config.adahedge.enabled),
            "adahedge_bridge": bool(self.config.adahedge.enabled),
            "proximal_dfl": bool(self.config.proximal_dfl.enabled),
            "ow_scheduler": bool(self.config.multi_horizon_ow.enabled),
            "governor": bool(self.config.governor.enabled),
            "meta_solver": bool(self.config.pdcfr_plus.enabled),
            "entropic_nash": bool(self.config.entropic_nash_enabled),
        }

        sk_cfg = (
            self.config.spectral_kelly
            if self.enabled
            else SpectralKellyConfig(**{**self.config.spectral_kelly.__dict__, "enabled": False})
        )
        ah_cfg = (
            self.config.adahedge
            if self.enabled
            else AdaHedgeConfig(**{**self.config.adahedge.__dict__, "enabled": False})
        )
        dfl_cfg = (
            self.config.proximal_dfl
            if self.enabled
            else ProximalDFLConfig(**{**self.config.proximal_dfl.__dict__, "enabled": False})
        )
        ow_cfg = (
            self.config.multi_horizon_ow
            if self.enabled
            else MultiHorizonOWConfig(**{**self.config.multi_horizon_ow.__dict__, "enabled": False})
        )
        gov_cfg = (
            self.config.governor
            if self.enabled
            else ConformalEValueConfig(**{**self.config.governor.__dict__, "enabled": False})
        )
        cfr_cfg = (
            self.config.pdcfr_plus
            if self.enabled
            else PDCFRPlusConfig(**{**self.config.pdcfr_plus.__dict__, "enabled": False})
        )

        self.spectral_kelly = DistributionalSpectralKellyHead(sk_cfg)
        self.adahedge_aggregator = CausalAdaHedgeFixedShareAggregator(ah_cfg)
        self.adahedge_bridge = AdaHedgeFusionBridge(
            enabled=self.enabled and self._configured_enabled["adahedge_bridge"]
        )
        self.proximal_dfl = SmoothProximalFactorNeutralDFLLayer(dfl_cfg, base_dfl=base_dfl)
        self.ow_scheduler = DifferentiableMultiHorizonOWScheduler(ow_cfg)
        self.governor = ConformalDecisionEValueGovernor(gov_cfg)
        self.meta_solver = PDCFRPlusPSROMetaSolver(cfr_cfg)
        self.entropic_nash = DifferentiableEntropicNashLayer(
            tau=self.config.entropic_nash_tau,
            enabled=self.enabled and self._configured_enabled["entropic_nash"],
        )

    def set_enabled(self, enabled: bool) -> None:
        """Toggle master pass-through switch across all 6 primitives while honoring opt-outs."""
        flag = bool(enabled)
        self.enabled = flag
        self.spectral_kelly.enabled = flag and self._configured_enabled["spectral_kelly"]
        self.adahedge_aggregator.enabled = flag and self._configured_enabled["adahedge_aggregator"]
        self.adahedge_bridge.enabled = flag and self._configured_enabled["adahedge_bridge"]
        self.proximal_dfl.enabled = flag and self._configured_enabled["proximal_dfl"]
        self.ow_scheduler.enabled = flag and self._configured_enabled["ow_scheduler"]
        self.governor.enabled = flag and self._configured_enabled["governor"]
        self.meta_solver.enabled = flag and self._configured_enabled["meta_solver"]
        self.entropic_nash.enabled = flag and self._configured_enabled["entropic_nash"]

"""V15 Tier B Commit 3: 100x Ultra-Granular Observability, Hash-Chained Traces & Circuit-Breaker.

Production-grade, fail-closed observability, cryptographic audit logging, deferred zero-host-sync
GPU telemetry, and automatic root-cause circuit-breaker strictly aligned with MARS-TITAN V15:

1. **Hash-Chained Structured JSONL Trace Ledger (``HashChainedTraceLedger``):**
   - Cryptographic SHA-256 chain (``entry_hash = sha256(prev_hash + "\\n" + canonical_payload)``),
     monotonic ``seq``, ``schema_version``, UTC ISO-8601 timestamp, ``run_id``,
     ``rung`` (``rung1``/``rung2``/``rung3``), ``mode`` (``mode_a_dev``/``mode_b_sealed``),
     ``slot_id`` in ``{0, 1}`` (fail-closed if ``slot_id not in (0, 1)`` or ``max_parallel > 2``).
   - Bounded in-memory ring buffer, configurable size/count file rotation with chain continuity,
     optional atomic staging writes & ``fsync``, symlink refusal (``O_NOFOLLOW`` + ``dir_fd``),
     ``..`` path-traversal refusal, secret key/value redaction, strict RFC 8259 JSON canonical
     serialization (tagged IEEE non-finite strings or strict rejection), and
     ``verify_trace_ledger`` / ``verify_rotated_trace_ledgers`` with exact 1-indexed first bad line.
2. **Deferred Zero-Host-Sync GPU Telemetry Collector (``StepTelemetryCollector``):**
   - ``enabled=False`` exact zero-overhead no-op (``0.000e+00`` tensor/grad/RNG perturbation).
   - Configurable ``collect_every`` and ``flush_every`` cadences, async pinned-memory CPU staging
     via ``non_blocking=True`` DMA and ``torch.cuda.Event`` timing (zero per-step ``.item()`` or
     device sync inside tight training loops until ``flush()``).
   - Anchor-shifted Double-Double compensated ``OnlineWelfordFP64`` + ``NeumaierAccumulatorFP64``
     (exact on ``1e16 + x`` without catastrophic cancellation) and deterministic rank-preserving
     quantile sketch.
3. **Ultra-Granular 5-Family (``F1``-``F5``), Data, Uncertainty, RL & Hardware Observers:**
   - ``GradientWeightObserver`` (per-module & per-family norms, exact update ratio, clip ratio,
     finite/zero fractions, dead activations).
   - ``SingleZeroWakeUpMonitor`` (exact ``W_out = 0`` initial check, first non-zero grad/weight
     step, wake-up norm curve, ``silent_adapter_dead`` alert).
   - ``SymplecticSO2Observer`` (``F2`` upward ``FP64`` ``||Q^T Q - I||_F`` & ``|det(Q) - 1|``).
   - ``MoERouterObserver`` (Shannon & normalized entropy, load-balance CV, Gini concentration,
     dead-expert patience detector, dominance alarm, ``FM-8`` x regime cross-tab).
   - ``AttentionStabilityObserver`` (max pre-softmax logit, attention entropy, head collapse ratio,
     ``RMSNorm`` scale trajectory).
   - ``UncertaintyCalibrationObserver`` (``KillSwitch`` trigger rate,
     ``AntiHallucinationConfidenceGate`` abstention rate, causal rolling conformal coverage error,
     19-quantile monotonicity crossing counter).
   - ``DataSourceQualityObserver`` (hard ``FM-8`` isolation, causal lagged rolling SNR, tri-state
     ``FRESH (+1) / STALE_PIT (0) / ERA_ABSENT (-1)`` shares across all 8 canonical sources,
     anomaly clip counts, fail-closed ``Mode A < 2024-01-01T00:00:00Z`` seal).
   - ``PostTrainRLObserver`` (``Dr. GRPO``, ``Cal-QL`` ``min(Q_cal - V^DFL)`` safety margin,
     ``PRM``, ``CAGrad`` dual optimality gap, decomposed rewards, reward-hacking sentinels).
   - ``HardwareSlotMonitor`` (VRAM allocated/reserved/peak, live Linux CPU RSS & peak HWM,
     ``samples/s``, ``world_steps/s``, phase wall-clock ms breakdown, tagged with ``slot_id``).
4. **Automatic Root-Cause Circuit-Breaker (``AnomalyCircuitBreaker``):**
   - Emits canonical SHA-256-sealed forensic snapshot JSON on all 10 trigger codes
     (``NAN_OR_INF``, ``PRECISION_BREACH_1934``, ``MODE_B_LEAK``, ``QUANTILE_CROSSING``,
     ``GRAD_EXPLOSION``, ``SILENT_VANISHING``, ``MOE_DEAD_EXPERT``, ``SO2_DRIFT``,
     ``CALQL_SAFETY_BREACH``, ``REWARD_HACK_SENTINEL``) with both ``strict_raise=True``
     (fail-closed) and ``strict_raise=False`` modes.
5. **Summary Aggregator (``TraceSummaryAggregator``):**
   - Deterministic, tamper-verified run-level aggregation across metrics, families, ``FM-8``
     buckets, anomaly triggers, and hardware telemetry.

Hard Policy Invariants:
- **#1934 Pure IEEE ``FP32`` EVERYWHERE:** Zero ``BF16``, ``FP16``, ``FP8``, ``TF32``, or
  ``torch.amp.autocast`` in both ``forward()`` and ``.backward()`` (internal ``FP64`` Welford /
  Neumaier / DD64 telemetry reductions explicitly supported).
- **Closed 5 Canonical Families:** ``("F1", "F2", "F3", "F4", "F5")`` ONLY.
- **Canonical ``H_O2O``:** Never ``O20`` / ``H_O20`` (explicitly rejected fail-closed).
- **Hard ``FM-8`` Isolation:** Validated strictly against ``LEGAL_FM8_PARTITION_IDS``.
"""

from __future__ import annotations

import bisect
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import re
import resource
import stat
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

# P0-5: Do NOT mutate torch.backends.cudnn.allow_tf32 at module import time; callers invoke
# enforce_strict_ieee_fp32() explicitly at runtime entrypoints.
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_10_HORIZONS,
    CANONICAL_12_HORIZON_CODES,
    CANONICAL_19Q_TAUS,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.kernels.exact_numerics import dd64_add, dd64_add_dd, two_prod_f64, two_sum

# Sibling Tier-B modules may query legacy torch.get_float32_matmul_precision() / allow_tf32 at
# import time, which raises RuntimeError in PyTorch 2.14+ if a caller mutated the new
# *.fp32_precision API before importing. If a mixed-API conflict is active, temporarily reset
# legacy + new knobs strictly across those two imports and immediately restore the caller's
# exact pre-import parent/leaf knob states (including asymmetric cudnn.{conv,rnn}) in finally:.
_saved_fp32_knobs: list[tuple[Any, str]] = []
_saved_legacy_mm: str | None = None
_saved_legacy_mm_tf32: bool | None = None
_saved_legacy_cd_tf32: bool | None = None
_did_mixed_import_guard = False
try:
    torch.get_float32_matmul_precision()
    _mm_probe = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if _mm_probe is not None:
        with contextlib.suppress(AttributeError):
            _ = _mm_probe.allow_tf32
    _cd_probe = getattr(torch.backends, "cudnn", None)
    if _cd_probe is not None:
        with contextlib.suppress(AttributeError):
            _ = _cd_probe.allow_tf32
except RuntimeError:
    _did_mixed_import_guard = True
    _be_p = torch.backends
    _cd_p = getattr(_be_p, "cudnn", None)
    _mk_p = getattr(_be_p, "mkldnn", None)
    _mm_p = getattr(getattr(_be_p, "cuda", None), "matmul", None)
    with contextlib.suppress(RuntimeError):
        _saved_legacy_mm = str(torch.get_float32_matmul_precision())
    if _mm_p is not None:
        with contextlib.suppress(AttributeError, RuntimeError):
            _saved_legacy_mm_tf32 = bool(_mm_p.allow_tf32)
    if _cd_p is not None:
        with contextlib.suppress(AttributeError, RuntimeError):
            _saved_legacy_cd_tf32 = bool(_cd_p.allow_tf32)
    # Save parents BEFORE leaves so forward replay restores exact asymmetric leaf states.
    for _kobj in (
        _be_p,
        _cd_p,
        _mk_p,
        _mm_p,
        getattr(_cd_p, "conv", None),
        getattr(_cd_p, "rnn", None),
        getattr(_mk_p, "matmul", None),
        getattr(_mk_p, "conv", None),
        getattr(_mk_p, "rnn", None),
    ):
        if _kobj is not None:
            with contextlib.suppress(AttributeError, RuntimeError):
                _kv = _kobj.fp32_precision
                if isinstance(_kv, str) and _kv != "none":
                    _saved_fp32_knobs.append((_kobj, _kv))
    # Reset legacy knobs first, then new knobs to "ieee" (clears all 3 legacy getters cleanly).
    with contextlib.suppress(RuntimeError):
        torch.set_float32_matmul_precision("highest")
    if _mm_p is not None:
        with contextlib.suppress(AttributeError, RuntimeError):
            _mm_p.allow_tf32 = False
    if _cd_p is not None:
        with contextlib.suppress(AttributeError, RuntimeError):
            _cd_p.allow_tf32 = False
    for _kobj in (
        _be_p,
        _mm_p,
        _cd_p,
        getattr(_cd_p, "conv", None),
        getattr(_cd_p, "rnn", None),
        _mk_p,
        getattr(_mk_p, "matmul", None),
        getattr(_mk_p, "conv", None),
        getattr(_mk_p, "rnn", None),
    ):
        if _kobj is not None:
            with contextlib.suppress(AttributeError, RuntimeError):
                _kobj.fp32_precision = "none"

try:
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        CANONICAL_FIVE_FAMILIES,
        FM8_INSTRUMENT_STRIDE,
        assert_canonical_family_id,
    )
    from mars_titan.v15.tier_b.regime_killswitch_ttt import (
        CANONICAL_MACRO_VOL_REGIMES,
        LEGAL_FM8_MARKET_INSTRUMENT_PAIRS,
        LEGAL_FM8_PARTITION_IDS,
        KillSwitchDecision,
        MacroVolRegime,
        RegimeAlertLevel,
        encode_fm8_partition_id,
    )
finally:
    if _did_mixed_import_guard:
        if _saved_legacy_mm is not None:
            with contextlib.suppress(RuntimeError):
                torch.set_float32_matmul_precision(_saved_legacy_mm)
        if _saved_legacy_mm_tf32 is not None and _mm_p is not None:
            with contextlib.suppress(AttributeError, RuntimeError):
                _mm_p.allow_tf32 = _saved_legacy_mm_tf32
        if _saved_legacy_cd_tf32 is not None and _cd_p is not None:
            with contextlib.suppress(AttributeError, RuntimeError):
                _cd_p.allow_tf32 = _saved_legacy_cd_tf32
        for _kobj, _kv in _saved_fp32_knobs:
            with contextlib.suppress(AttributeError, RuntimeError):
                _kobj.fp32_precision = _kv
    del (
        _saved_fp32_knobs,
        _saved_legacy_mm,
        _saved_legacy_mm_tf32,
        _saved_legacy_cd_tf32,
        _did_mixed_import_guard,
    )

__all__ = [
    "ALLOWED_SLOT_IDS",
    "BIT_ERATAG_ALL_ABSENT",
    "BIT_ERATAG_INVALID",
    "BIT_FAMO_ROLLBACK",
    "BIT_FM8_ALL_PAD",
    "BIT_FM8_ILLEGAL",
    "BIT_GRAD_SPIKE",
    "BIT_MODE_A_SEAL_OR_OVF",
    "BIT_NAN_ALPHA",
    "BIT_NAN_GRAD",
    "BIT_NAN_LOSS",
    "BIT_NAN_QUANTILE",
    "BIT_PRECISION_1934",
    "BIT_QUANTILE_CROSSING",
    "BIT_SO2_ORTHO_DRIFT",
    "BIT_STEP_REJECTED",
    "BIT_WAVE3_NUMERICAL",
    "CANONICAL_10_HORIZONS",
    "CANONICAL_12_HORIZON_CODES",
    "CANONICAL_19Q_TAUS",
    "CANONICAL_DATA_SOURCES",
    "CANONICAL_FIVE_FAMILIES",
    "CANONICAL_MACRO_VOL_REGIMES",
    "CANONICAL_PHASES",
    "CANONICAL_QUANTILE_COUNT",
    "EARLIEST_VALID_TS_NS",
    "ERA_ABSENT",
    "FM8_INSTRUMENT_STRIDE",
    "GENESIS_HASH",
    "IEEE_TAG_NAN",
    "IEEE_TAG_NEG_INF",
    "IEEE_TAG_POS_INF",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "LEGAL_FM8_PARTITION_IDS",
    "MAX_PARALLEL_SLOTS",
    "MODE_B_CUTOFF_ISO",
    "MODE_B_CUTOFF_TS_NS",
    "PRESENCE_ERA_ABSENT",
    "PRESENCE_FRESH",
    "PRESENCE_STALE_PIT",
    "REDACTED_SENTINEL",
    "SEAL_CUTOFF_TS_NS",
    "V15_OBSERVABILITY_SCHEMA_VERSION",
    "AnomalyCircuitBreaker",
    "AttentionStabilityObserver",
    "CircuitBreakerConfig",
    "CircuitBreakerEvent",
    "CircuitBreakerTrippedError",
    "DataSourceQualityObserver",
    "GradientWeightObserver",
    "HardwareSlotMonitor",
    "HashChainedTraceLedger",
    "ModeBLeakBreakerError",
    "MoERouterObserver",
    "NeumaierAccumulatorFP64",
    "NonFiniteJsonError",
    "OnlineWelfordFP64",
    "PathSecurityError",
    "PostTrainRLObserver",
    "PrecisionBreach1934Error",
    "PrecisionBreachBreakerError",
    "RLStepMetrics",
    "RunTelemetrySummary",
    "RungId",
    "SecurityViolationError",
    "SingleZeroWakeUpMonitor",
    "SlotPolicyError",
    "StepTelemetryCollector",
    "StepTelemetryConfig",
    "StrictFP32AutogradGuard",
    "SymplecticSO2Observer",
    "TraceLedgerConfig",
    "TraceLedgerVerificationResult",
    "TraceMode",
    "TraceSummaryAggregator",
    "TriggerCode",
    "UncertaintyCalibrationObserver",
    "V15TraceHubConfig",
    "V15ZeroSyncTraceHub",
    "assert_canonical_family_id",
    "assert_module_params_fp32",
    "assert_strict_ieee_fp32_runtime",
    "assert_tensor_fp32",
    "attach_fp32_module_hooks",
    "canonical_json_dumps",
    "canonical_json_loads",
    "coerce_rung_id",
    "coerce_trace_mode",
    "compute_param_grad_digest",
    "decode_v15_trace_fault_bits",
    "encode_fm8_partition_id",
    "enforce_strict_ieee_fp32",
    "get_active_v15_trace_hub",
    "guard_fp32_forward_backward",
    "parse_utc_ts_ns",
    "read_process_memory_bytes",
    "redact_secrets",
    "snapshot_precision_policy_1934",
    "v15_trace_hub_context",
    "validate_data_source",
    "validate_fm8_bucket",
    "validate_horizon_code",
    "validate_mode_timestamp_ns",
    "validate_safe_path",
    "validate_slot_policy",
    "verify_forensic_snapshot",
    "verify_rotated_trace_ledgers",
    "verify_trace_ledger",
]

# ---------------------------------------------------------------------------
# Canonical Schema, Policy & Security Constants
# ---------------------------------------------------------------------------

V15_OBSERVABILITY_SCHEMA_VERSION: str = "v15.tier_b.observability_traces.1"
GENESIS_HASH: str = "0" * 64
ALLOWED_SLOT_IDS: tuple[int, int] = (0, 1)
MAX_PARALLEL_SLOTS: int = 2

MODE_B_CUTOFF_TS_NS: int = SEAL_CUTOFF_TS_NS  # 2024-01-01T00:00:00Z
MODE_B_CUTOFF_ISO: str = "2024-01-01T00:00:00Z"
_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62

PRESENCE_ERA_ABSENT: int = int(EraTag.ERA_ABSENT)  # -1
PRESENCE_STALE_PIT: int = int(EraTag.STALE_PIT)  # 0
PRESENCE_FRESH: int = int(EraTag.FRESH)  # +1
_VALID_PRESENCE_VALUES: frozenset[int] = frozenset(
    {PRESENCE_ERA_ABSENT, PRESENCE_STALE_PIT, PRESENCE_FRESH}
)

CANONICAL_DATA_SOURCES: tuple[str, ...] = (
    "ds_1926",
    "ds_2000",
    "d2_macro",
    "d3_overlays",
    "d9_1m",
    "b9_hd",
    "b3_news",
    "candles",
)
_CANONICAL_DATA_SOURCE_SET: frozenset[str] = frozenset(CANONICAL_DATA_SOURCES)

CANONICAL_PHASES: tuple[str, ...] = ("data", "fwd", "bwd", "opt", "telemetry")
_CANONICAL_PHASE_SET: frozenset[str] = frozenset(CANONICAL_PHASES)

CANONICAL_QUANTILE_COUNT: int = len(CANONICAL_19Q_TAUS)  # 19

_CANONICAL_HORIZON_CODE_SET: frozenset[str] = frozenset(
    set(CANONICAL_12_HORIZON_CODES) | {"H_1MIN", "H_7D", "H_O2O"}
)
_FORBIDDEN_HORIZON_TYPOS: frozenset[str] = frozenset({"O20", "H_O20", "o20", "h_o20"})

IEEE_TAG_NAN: str = "__IEEE_FP_NAN__"
IEEE_TAG_POS_INF: str = "__IEEE_FP_POS_INF__"
IEEE_TAG_NEG_INF: str = "__IEEE_FP_NEG_INF__"
_IEEE_TAG_PREFIX: str = "__IEEE_FP_"
_IEEE_ESCAPE_PREFIX: str = "__IEEE_LIT__"
REDACTED_SENTINEL: str = "[REDACTED]"
_MAX_JSON_DEPTH: int = 64
_MAX_RUN_ID_LEN: int = 128
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_ENVELOPE_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "seq",
        "ts_utc",
        "run_id",
        "rung",
        "mode",
        "slot_id",
        "max_parallel",
        "event_type",
        "prev_hash",
        "payload",
    }
)
_ENVELOPE_FULL_KEYS: frozenset[str] = _ENVELOPE_PAYLOAD_KEYS | {"entry_hash"}

# Non-secret ML token-counter keys that must NOT be falsely redacted when scanning for "token".
_SAFE_ML_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "n_tokens",
        "num_tokens",
        "token_count",
        "tokens_per_sec",
        "active_tokens",
        "valid_tokens",
        "masked_tokens",
        "total_tokens",
        "seq_tokens",
        "dead_token_frac",
        "era_absent_tokens",
        "stale_tokens",
        "fresh_tokens",
        "max_tokens",
        "batch_tokens",
        "tokens",
    }
)
_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "password",
    "passwd",
    "secret",
    "private_key",
    "privatekey",
    "signing_key",
    "signingkey",
    "access_key",
    "accesskey",
    "session_key",
    "sessionkey",
    "authorization",
    "credential",
    "bearer",
    "cookie",
    "ssh_key",
    "pem_key",
    "private_pem",
    "privatepem",
    "hmac_key",
    "hmackey",
    "encryption_key",
    "encryptionkey",
    "auth_header",
)
_CAMEL_BOUNDARY_1_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_2_RE = re.compile(r"([a-z0-9])([A-Z])")
_SECRET_KEY_WORD_RE = re.compile(
    r"(^|_)(tokens?|pwds?|auths?|passphrases?|jwts?|oauths?|pats?|secrets?|passwords?|"
    r"credentials?|cookies?|bearers?)\d*(_|$)"
)
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"(?i)\bbasic\s+[A-Za-z0-9+/=]{8,}"),
    re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/@]*:[^\s/@]+@[^\s/]+"),
    re.compile(
        r"(?i)\b(api[_-]?key|apikey|password|passwd|pwd|secret|client[_-]?secret|"
        r"private[_-]?key|private[_-]?pem|hmac[_-]?key|encryption[_-]?key|"
        r"access[_-]?token|auth[_-]?token|refresh[_-]?token|"
        r"session[_-]?token|token)[\"']?\s*[:=]\s*[\"']?[^\s,;\"']+"
    ),
)

_FORBIDDEN_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    dt_obj
    for name in (
        "float16",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
    )
    if (dt_obj := getattr(torch, name, None)) is not None
)
_SAFE_ISFINITE_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float32, torch.float64, torch.float16, torch.bfloat16}
)
_ROT_FILE_INDEX_RE = re.compile(r"\.rot(\d{6})$")


# ---------------------------------------------------------------------------
# Enums & Exceptions
# ---------------------------------------------------------------------------


class RungId(StrEnum):
    """Closed 3-rung tournament campaign identifier."""

    RUNG1 = "rung1"
    RUNG2 = "rung2"
    RUNG3 = "rung3"


class TraceMode(StrEnum):
    """Strict Mode A (dev, < 2024-01-01T00:00:00Z) vs Mode B (sealed, >= 2024-01-01Z)."""

    MODE_A_DEV = "mode_a_dev"
    MODE_B_SEALED = "mode_b_sealed"


class TriggerCode(StrEnum):
    """Closed set of automatic root-cause circuit-breaker trigger codes."""

    NAN_OR_INF = "NAN_OR_INF"
    PRECISION_BREACH_1934 = "PRECISION_BREACH_1934"
    MODE_B_LEAK = "MODE_B_LEAK"
    QUANTILE_CROSSING = "QUANTILE_CROSSING"
    GRAD_EXPLOSION = "GRAD_EXPLOSION"
    SILENT_VANISHING = "SILENT_VANISHING"
    MOE_DEAD_EXPERT = "MOE_DEAD_EXPERT"
    SO2_DRIFT = "SO2_DRIFT"
    CALQL_SAFETY_BREACH = "CALQL_SAFETY_BREACH"
    REWARD_HACK_SENTINEL = "REWARD_HACK_SENTINEL"
    # StrEnum alias onto sealed 10-code set so len(TriggerCode) == 10 remains invariant while
    # exposing TriggerCode.FM8_ISOLATION_BREACH for V15ZeroSyncTraceHub fault-bit dispatch.
    FM8_ISOLATION_BREACH = "MODE_B_LEAK"


class SecurityViolationError(ValueError):
    """Base exception for security/hardening violations."""


class PathSecurityError(SecurityViolationError):
    """Raised on symlink encounters, ``..`` path traversal, or non-regular file targets."""


class NonFiniteJsonError(ValueError):
    """Raised when ``NaN`` or ``+/-Infinity`` is encountered under strict JSON mode."""


class SlotPolicyError(ValueError):
    """Raised when ``slot_id`` or ``max_parallel`` violates the 2-slot cap (``{0, 1}``)."""


class PrecisionBreach1934Error(RuntimeError):
    """Raised when V15 #1934 pure IEEE FP32 precision policy is violated."""


class CircuitBreakerTrippedError(RuntimeError):
    """Raised when ``AnomalyCircuitBreaker`` trips with ``strict_raise=True``."""

    def __init__(self, event: CircuitBreakerEvent, message: str | None = None) -> None:
        self.event = event
        super().__init__(
            message
            or (
                f"V15 AnomalyCircuitBreaker tripped [{event.trigger_code}] "
                f"module={event.offending_module!r} step={event.step}: {event.reason}"
            )
        )


class ModeBLeakBreakerError(CircuitBreakerTrippedError, SealViolationError):
    """Raised on Mode B (>= 2024-01-01Z) leak during ``mode_a_dev`` (is also SealViolationError)."""


class PrecisionBreachBreakerError(CircuitBreakerTrippedError, PrecisionBreach1934Error):
    """Raised on #1934 breach through the circuit breaker (is also PrecisionBreach1934Error)."""


# ---------------------------------------------------------------------------
# Strict Boundary Validators
# ---------------------------------------------------------------------------


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(value).__name__} ({value!r})")
    return value


def _safe_int_repr(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _safe_val_repr(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return _safe_int_repr(val)
    return repr(val)


def _require_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(value) is int:
        iv = value
    elif (
        isinstance(value, np.signedinteger)
        and not isinstance(value, (np.timedelta64, np.datetime64, np.bool_))
        and value.dtype.kind == "i"
    ):
        iv = int(value)
    else:
        raise TypeError(
            f"{name} must be exact integer (signed), got {type(value).__name__} "
            f"({_safe_val_repr(value)})"
        )
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr(iv)}")
    return iv


def _assert_numpy_no_subfp32(arr: np.ndarray, name: str) -> None:
    """Reject sub-32-bit NumPy floats (``float16``) and complex dtypes under #1934."""
    if arr.dtype == np.dtype(np.float16):
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: numpy.float16 is forbidden"
        )
    if arr.dtype.kind == "c":
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: complex dtype {arr.dtype} is forbidden"
        )


def _assert_raw_no_subfp32_seq(
    raw: Any,
    name: str,
    *,
    allow_bool: bool = False,
    _depth: int = 0,
) -> None:
    """Reject nested containers holding ``np.float16``, complex, sub-FP32 tensors, or bools."""
    if _depth > 16:
        raise SecurityViolationError(f"{name!r} nesting depth exceeds limit (16)")
    if isinstance(raw, (str, bytes, bytearray)):
        return
    if isinstance(raw, np.ndarray):
        _assert_numpy_no_subfp32(raw, name)
        if not allow_bool and raw.dtype == np.bool_:
            raise TypeError(f"{name} must not contain boolean values")
        if raw.dtype == np.dtype(object):
            for item in raw.flat:
                _assert_raw_no_subfp32_seq(item, name, allow_bool=allow_bool, _depth=_depth + 1)
        return
    if isinstance(raw, Tensor):
        if raw.dtype == torch.bool:
            if not allow_bool:
                raise TypeError(f"{name} must not contain boolean tensor")
            return
        if raw.is_floating_point() or raw.is_complex() or raw.dtype in _FORBIDDEN_FLOAT_DTYPES:
            assert_tensor_fp32(raw, name, allow_fp64=True)
        return
    if isinstance(raw, (bool, np.bool_)):
        if not allow_bool:
            raise TypeError(f"{name} must not contain boolean scalar ({raw!r})")
        return
    if isinstance(raw, np.float16):
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: numpy.float16 scalar is forbidden"
        )
    if isinstance(raw, (complex, np.complexfloating)):
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: complex scalar is forbidden"
        )
    if isinstance(raw, Mapping):
        for mk, mv in raw.items():
            _assert_raw_no_subfp32_seq(
                mv, f"{name}[{mk!r}]", allow_bool=allow_bool, _depth=_depth + 1
            )
        return
    if isinstance(raw, Collection):
        for item in raw:
            _assert_raw_no_subfp32_seq(item, name, allow_bool=allow_bool, _depth=_depth + 1)


def _freeze_json_value(obj: Any) -> Any:
    """Recursively freeze dicts/lists into immutable ``MappingProxyType`` / ``tuple`` views."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze_json_value(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze_json_value(item) for item in obj)
    if isinstance(obj, tuple):
        return tuple(_freeze_json_value(item) for item in obj)
    return obj


def _unfreeze_json_value(obj: Any) -> Any:
    """Recursively convert ``MappingProxyType`` / ``tuple`` views into fresh plain dicts/lists."""
    if isinstance(obj, Mapping):
        return {k: _unfreeze_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_unfreeze_json_value(item) for item in obj]
    return obj


def _clone_json_value(obj: Any) -> Any:
    """Fast deep copy specialized for already-sanitized JSON dicts/lists and immutable leaves."""
    if type(obj) is dict:
        return {k: _clone_json_value(v) for k, v in obj.items()}
    if type(obj) is list:
        return [_clone_json_value(item) for item in obj]
    if isinstance(obj, Mapping):
        return {k: _clone_json_value(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_clone_json_value(item) for item in obj]
    return obj


def _contains_neg_zero(obj: Any) -> bool:
    """Iteratively detect IEEE-754 ``-0.0`` anywhere inside a parsed JSON structure."""
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if type(cur) is float:
            if cur == 0.0 and math.copysign(1.0, cur) < 0.0:
                return True
        elif type(cur) is dict:
            stack.extend(cur.values())
        elif type(cur) is list:
            stack.extend(cur)
    return False


def _format_subfp32_diag(obj: Any, *, _depth: int = 0) -> Any:
    """Replace forbidden sub-FP32/complex diagnostic objects with ASCII tags for breaker trips."""
    if _depth > _MAX_JSON_DEPTH:
        return "<max-depth>"
    if isinstance(obj, np.float16):
        return f"<np.float16 {float(obj)!r}>"
    if isinstance(obj, (complex, np.complexfloating)):
        return f"<{type(obj).__name__} {obj!r}>"
    if isinstance(obj, np.ndarray) and (obj.dtype == np.float16 or obj.dtype.kind == "c"):
        return f"<ndarray dtype={obj.dtype} shape={obj.shape}>"
    if isinstance(obj, Tensor) and (
        obj.is_complex()
        or obj.dtype in _FORBIDDEN_FLOAT_DTYPES
        or (obj.is_floating_point() and obj.dtype not in (torch.float32, torch.float64))
    ):
        return f"<Tensor dtype={obj.dtype} shape={tuple(obj.shape)}>"
    if isinstance(obj, Mapping):
        return {k: _format_subfp32_diag(v, _depth=_depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_format_subfp32_diag(item, _depth=_depth + 1) for item in obj]
    return obj


def _dense_values_and_implicit_zeros(t: Tensor) -> tuple[Tensor, int]:
    """Return ``(values_tensor, implicit_zero_count)`` handling sparse tensors safely."""
    det = t.detach()
    if det.is_sparse:
        coal = det.coalesce()
        vals = coal.values()
        return vals, int(det.numel() - vals.numel())
    return det, 0


def _require_strict_float(
    value: Any,
    name: str,
    *,
    allow_nonfinite: bool = False,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, np.floating) and value.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: numpy.{value.dtype} scalar is forbidden"
        )
    if isinstance(value, (complex, np.complexfloating)):
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: complex scalar is forbidden"
        )
    if type(value) is float:
        fv = value
    elif type(value) is int:
        if value.bit_length() > 1024:
            if allow_nonfinite:
                fv = float("inf") if value >= 0 else float("-inf")
            else:
                raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr(value)})")
        else:
            try:
                fv = float(value)
            except OverflowError as exc:
                if allow_nonfinite:
                    fv = float("inf") if value >= 0 else float("-inf")
                else:
                    raise ValueError(
                        f"{name} overflows IEEE FP64 ({_safe_int_repr(value)})"
                    ) from exc
    elif (
        isinstance(value, np.signedinteger)
        and not isinstance(value, (np.timedelta64, np.datetime64, np.bool_))
        and value.dtype.kind == "i"
    ):
        fv = float(value)
    elif isinstance(value, np.floating):
        fv = float(value)
    else:
        raise TypeError(
            f"{name} must be real scalar, got {type(value).__name__} ({_safe_val_repr(value)})"
        )
    if not allow_nonfinite and not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    if math.isfinite(fv):
        if min_value is not None and fv < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fv}")
        if max_value is not None and fv > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {fv}")
    return 0.0 if fv == 0.0 else fv


def _validate_run_id(run_id: Any) -> str:
    if type(run_id) is not str:
        raise TypeError(f"run_id must be str, got {type(run_id).__name__}")
    if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
        raise SecurityViolationError(
            f"Invalid run_id {run_id!r}: must match {_RUN_ID_RE.pattern} and contain no '..'"
        )
    return run_id


def coerce_rung_id(rung: RungId | str) -> RungId:
    """Validate and coerce tournament rung to canonical ``RungId``."""
    if isinstance(rung, RungId):
        return rung
    if type(rung) is not str:
        raise TypeError(f"rung must be RungId or str, got {type(rung).__name__}")
    try:
        return RungId(rung)
    except ValueError as exc:
        raise ValueError(
            f"Invalid rung {rung!r}; expected one of {[r.value for r in RungId]}"
        ) from exc


def coerce_trace_mode(mode: TraceMode | DataMode | str) -> TraceMode:
    """Validate and coerce mode strictly to ``TraceMode`` (``mode_a_dev`` / ``mode_b_sealed``)."""
    if isinstance(mode, TraceMode):
        return mode
    if type(mode) is DataMode:
        return TraceMode.MODE_A_DEV if mode == DataMode.MODE_A_PRE2024 else TraceMode.MODE_B_SEALED
    if type(mode) is str:
        if mode in ("mode_a_dev", "MODE_A_PRE2024", "RESEARCH_HISTORICAL"):
            return TraceMode.MODE_A_DEV
        if mode in ("mode_b_sealed", "MODE_B_LIVE_T0", "LIVE_PRODUCTION"):
            return TraceMode.MODE_B_SEALED
        raise ValueError(
            f"Invalid mode {mode!r}; expected 'mode_a_dev' or 'mode_b_sealed' "
            "(or canonical DataMode enum)"
        )
    raise TypeError(f"mode must be TraceMode, DataMode, or str, got {type(mode).__name__}")


def validate_slot_policy(slot_id: Any, max_parallel: Any = MAX_PARALLEL_SLOTS) -> tuple[int, int]:
    """Fail closed if ``slot_id not in (0, 1)`` or ``max_parallel not in (1, 2)``."""
    if isinstance(slot_id, (bool, np.bool_, Enum)) or not isinstance(slot_id, (int, np.integer)):
        raise SlotPolicyError(
            f"slot_id must be exact integer in {ALLOWED_SLOT_IDS}, got {type(slot_id).__name__}"
        )
    if isinstance(max_parallel, (bool, np.bool_, Enum)) or not isinstance(
        max_parallel, (int, np.integer)
    ):
        raise SlotPolicyError(
            f"max_parallel must be exact integer in (1, 2), got {type(max_parallel).__name__}"
        )
    sid = int(slot_id)
    mp = int(max_parallel)
    if mp < 1 or mp > MAX_PARALLEL_SLOTS:
        raise SlotPolicyError(
            f"max_parallel={mp} violates hard dual-slot cap "
            f"(must be in {{1, {MAX_PARALLEL_SLOTS}}})"
        )
    if sid not in ALLOWED_SLOT_IDS:
        raise SlotPolicyError(
            f"slot_id={sid} violates closed slot policy (must be in {ALLOWED_SLOT_IDS})"
        )
    if sid >= mp:
        raise SlotPolicyError(f"slot_id={sid} must be strictly less than max_parallel={mp}")
    return sid, mp


def validate_fm8_bucket(fm8_bucket: Any, name: str = "fm8_bucket") -> int:
    """Validate an exact ``FM-8`` partition code against ``LEGAL_FM8_PARTITION_IDS``."""
    if isinstance(fm8_bucket, tuple) and len(fm8_bucket) == 2:
        m_id, i_type = fm8_bucket
        if type(m_id) is MarketId and type(i_type) is InstrumentType:
            return encode_fm8_partition_id(m_id, i_type)
    iv = _require_strict_int(fm8_bucket, name)
    if iv not in LEGAL_FM8_PARTITION_IDS:
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_ID: {name}={iv} not in {sorted(LEGAL_FM8_PARTITION_IDS)}"
        )
    return iv


def validate_data_source(source: Any) -> str:
    """Validate a canonical V15 data source identifier."""
    if type(source) is not str or source not in _CANONICAL_DATA_SOURCE_SET:
        raise ValueError(
            f"INVALID_DATA_SOURCE: {source!r}; expected one of {CANONICAL_DATA_SOURCES}"
        )
    return source


def validate_horizon_code(horizon: HorizonId | str) -> str:
    """Validate canonical horizon identifier, explicitly rejecting ``O20``/``H_O20`` typos."""
    if type(horizon) is HorizonId:
        return horizon.name
    if type(horizon) is not str:
        raise TypeError(f"horizon must be str or HorizonId, got {type(horizon).__name__}")
    if horizon in _FORBIDDEN_HORIZON_TYPOS:
        raise ValueError(
            f"INVALID_HORIZON_CODE: {horizon!r} uses zero ('0') instead of letter 'O'; "
            "canonical open-to-open horizon is strictly 'H_O2O'."
        )
    if horizon not in _CANONICAL_HORIZON_CODE_SET:
        raise ValueError(
            f"INVALID_HORIZON_CODE: {horizon!r}; expected one of "
            f"{sorted(_CANONICAL_HORIZON_CODE_SET)}"
        )
    return horizon


def parse_utc_ts_ns(value: int | np.integer | str | dt.datetime) -> int:
    """Parse UTC timestamp (int64 ns, aware ``datetime``, or ISO-8601 UTC string) to int64 ns."""
    if isinstance(value, (bool, np.bool_, Enum)):
        raise TypeError(f"timestamp must not be bool/Enum, got {type(value).__name__}")
    if isinstance(value, (int, np.integer)):
        ts_ns = int(value)
    elif isinstance(value, dt.datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"Naive datetime rejected (UTC timezone required): {value!r}")
        utc_dt = value.astimezone(dt.UTC)
        epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
        delta = utc_dt - epoch
        ts_ns = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000
    elif type(value) is str:
        raw = value.strip()
        if not raw:
            raise ValueError("Empty timestamp string rejected")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        parsed = dt.datetime.fromisoformat(raw)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"ISO timestamp must carry explicit UTC offset or 'Z': {value!r}")
        return parse_utc_ts_ns(parsed)
    else:
        raise TypeError(
            f"timestamp must be int64 ns, aware datetime, or ISO str, got {type(value).__name__}"
        )
    if ts_ns < INT64_MIN or ts_ns > INT64_MAX or ts_ns == INT64_MIN:
        raise ValueError(f"Timestamp out of valid signed int64 range or NaT sentinel: {ts_ns}")
    if ts_ns < EARLIEST_VALID_TS_NS or ts_ns >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(
            f"Timestamp {ts_ns} outside V15 valid domain "
            f"[{EARLIEST_VALID_TS_NS}, {_MAX_VALID_TS_NS_EXCLUSIVE})"
        )
    return ts_ns


def validate_mode_timestamp_ns(ts_ns: int, mode: TraceMode | DataMode | str) -> int:
    """Enforce Mode A (``< 2024-01-01T00:00:00Z``) temporal seal fail-closed."""
    resolved_mode = coerce_trace_mode(mode)
    checked_ns = parse_utc_ts_ns(ts_ns)
    if resolved_mode == TraceMode.MODE_A_DEV and checked_ns >= MODE_B_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_B_LEAK: timestamp {checked_ns} ns (>= {MODE_B_CUTOFF_TS_NS} / "
            f"{MODE_B_CUTOFF_ISO}) is forbidden during mode_a_dev"
        )
    return checked_ns


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Security Hardening: Safe Paths, Secret Redaction & Strict Canonical JSON
# ---------------------------------------------------------------------------


def _assert_no_raw_traversal(raw_str: str) -> None:
    if not raw_str:
        raise PathSecurityError("Empty filesystem path rejected")
    if "\x00" in raw_str:
        raise PathSecurityError("Null byte in filesystem path rejected")
    if any(ord(ch) < 32 or ord(ch) == 0x7F for ch in raw_str):
        raise PathSecurityError(f"Control character in filesystem path rejected: {raw_str!r}")
    if "\\" in raw_str:
        for seg in raw_str.split("\\"):
            if seg == "..":
                raise PathSecurityError(f"Path traversal '..' rejected: {raw_str!r}")
    for part in Path(raw_str).parts:
        if part == "..":
            raise PathSecurityError(f"Path traversal '..' rejected: {raw_str!r}")


def _check_no_symlink_prefixes(path: Path) -> None:
    parts = path.parts
    if not parts:
        return
    cur = Path(parts[0])
    for part in parts[1:]:
        cur = cur / part
        if os.path.lexists(cur) and cur.is_symlink():
            raise PathSecurityError(f"Symlink component rejected: {cur}")


def validate_safe_path(
    path: str | os.PathLike[str],
    *,
    allowed_root: str | os.PathLike[str] | None = None,
    allow_directory: bool = False,
) -> Path:
    """Reject ``..`` path traversal, control/DEL/null bytes, symlinks, hardlinks & root escapes."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be str or PathLike, got {type(path).__name__}")
    raw_str = os.fspath(path)
    if not isinstance(raw_str, str):
        raise TypeError("bytes paths are not supported; pass str or Path")
    _assert_no_raw_traversal(raw_str)

    candidate = Path(raw_str)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate

    if allowed_root is not None:
        root_raw = os.fspath(allowed_root)
        if not isinstance(root_raw, str):
            raise TypeError("allowed_root must be str or Path")
        _assert_no_raw_traversal(root_raw)
        root_path = Path(root_raw)
        if not root_path.is_absolute():
            root_path = Path.cwd() / root_path
        _check_no_symlink_prefixes(root_path)
        if not root_path.exists() or not root_path.is_dir():
            raise PathSecurityError(f"allowed_root must be an existing directory: {root_path}")
        root_resolved = root_path.resolve(strict=True)
        rel_parts: tuple[str, ...] | None = None
        for base in (root_path, root_resolved):
            try:
                rel_parts = candidate.relative_to(base).parts
                break
            except ValueError:
                continue
        if rel_parts is None:
            raise PathSecurityError(f"Path {candidate} escapes allowed_root {root_resolved}")
        cur = root_resolved
        for part in rel_parts:
            cur = cur / part
            if os.path.lexists(cur) and cur.is_symlink():
                raise PathSecurityError(f"Symlink component rejected: {cur}")
        final_path = cur
    else:
        _check_no_symlink_prefixes(candidate)
        final_path = candidate

    if os.path.lexists(final_path):
        st = os.lstat(final_path)
        if stat.S_ISLNK(st.st_mode):
            raise PathSecurityError(f"Symlink target rejected: {final_path}")
        if stat.S_ISDIR(st.st_mode):
            if not allow_directory:
                raise PathSecurityError(
                    f"Directory target rejected where file expected: {final_path}"
                )
        elif not stat.S_ISREG(st.st_mode):
            raise PathSecurityError(f"Non-regular file target rejected: {final_path}")
        elif st.st_nlink > 1:
            raise PathSecurityError(
                f"Hardlinked file target rejected (st_nlink={st.st_nlink}): {final_path}"
            )

    return final_path


def _ensure_safe_dir(directory: Path, *, allowed_root: Path | None = None) -> None:
    """Create missing directories safely while rejecting any symlink along the path."""
    checked = validate_safe_path(directory, allowed_root=allowed_root, allow_directory=True)
    if checked.exists():
        if not checked.is_dir():
            raise PathSecurityError(f"Expected directory, found non-directory: {checked}")
        return
    # Create one component at a time checking for symlinks
    missing: list[Path] = []
    cur = checked
    while not os.path.lexists(cur):
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    if cur.is_symlink() or not cur.is_dir():
        raise PathSecurityError(f"Invalid ancestor directory (symlink or non-dir): {cur}")
    for d in reversed(missing):
        try:
            os.mkdir(d, 0o750)
        except FileExistsError:
            if d.is_symlink() or not d.is_dir():
                raise PathSecurityError(f"Race-created symlink or non-dir rejected: {d}") from None


def _open_parent_dir_fd(parent: Path) -> int:
    """Walk ``parent`` stepwise from ``/`` with ``O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC``."""
    abs_parent = parent if parent.is_absolute() else (Path.cwd() / parent)
    parts = abs_parent.parts
    if not parts:
        raise PathSecurityError(f"Empty parent directory: {parent}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        cur_fd = os.open(parts[0], flags)
    except OSError as exc:
        raise PathSecurityError(f"Refused unsafe root directory {parts[0]}: {exc}") from exc
    for seg in parts[1:]:
        if seg in ("", "."):
            continue
        if seg == "..":
            os.close(cur_fd)
            raise PathSecurityError(f"Path traversal '..' rejected in parent: {parent}")
        try:
            nxt_fd = os.open(seg, flags, dir_fd=cur_fd)
        except OSError as exc:
            os.close(cur_fd)
            raise PathSecurityError(
                f"Refused unsafe directory component {seg!r} in {parent}: {exc}"
            ) from exc
        os.close(cur_fd)
        cur_fd = nxt_fd
    return cur_fd


def _open_regular_nofollow(
    path: Path,
    flags: int,
    mode: int = 0o640,
    *,
    allowed_root: Path | None = None,
) -> int:
    """Open a regular file with stepwise ``dir_fd``, ``O_NOFOLLOW | O_NONBLOCK`` & ``fstat``."""
    checked = validate_safe_path(path, allowed_root=allowed_root, allow_directory=False)
    dfd = _open_parent_dir_fd(checked.parent)
    open_flags = (
        flags
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        try:
            # Check existing entry via lstat(dir_fd) BEFORE O_TRUNC to protect hardlinks.
            if flags & os.O_TRUNC:
                try:
                    pre_st = os.lstat(checked.name, dir_fd=dfd)
                except FileNotFoundError:
                    pre_st = None
                if pre_st is not None:
                    if stat.S_ISLNK(pre_st.st_mode):
                        raise PathSecurityError(f"Symlink target rejected: {checked}")
                    if not stat.S_ISREG(pre_st.st_mode):
                        raise PathSecurityError(f"Non-regular file target rejected: {checked}")
                    if pre_st.st_nlink > 1:
                        raise PathSecurityError(
                            f"Hardlinked file rejected before truncate "
                            f"(st_nlink={pre_st.st_nlink}): {checked}"
                        )
            fd = os.open(checked.name, open_flags, mode, dir_fd=dfd)
        except PathSecurityError:
            raise
        except OSError as exc:
            raise PathSecurityError(f"Refused unsafe file open for {checked}: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PathSecurityError(f"Non-regular file rejected on fstat: {checked}")
            if st.st_nlink > 1:
                raise PathSecurityError(
                    f"Hardlinked file rejected on fstat (st_nlink={st.st_nlink}): {checked}"
                )
        except BaseException:
            os.close(fd)
            raise
        return fd
    finally:
        os.close(dfd)


def _atomic_write_bytes_nofollow(
    path: Path,
    data: bytes,
    *,
    allowed_root: Path | None = None,
    fsync: bool = True,
) -> None:
    """Atomically write ``data`` to ``path`` using ``O_EXCL | O_NOFOLLOW`` temp + ``os.replace``."""
    checked = validate_safe_path(path, allowed_root=allowed_root, allow_directory=False)
    _ensure_safe_dir(checked.parent, allowed_root=allowed_root)
    dfd = _open_parent_dir_fd(checked.parent)
    tmp_name = f".{checked.name}.tmp.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}"
    tmp_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    fd: int | None = None
    created = False
    try:
        fd = os.open(tmp_name, tmp_flags, 0o640, dir_fd=dfd)
        created = True
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write to temporary file {tmp_name}")
            written += n
        if fsync:
            os.fsync(fd)
        os.close(fd)
        fd = None
        # Refuse via dir_fd lstat if a symlink, non-regular file, or hardlink sits at destination
        try:
            dst_st = os.lstat(checked.name, dir_fd=dfd)
        except FileNotFoundError:
            dst_st = None
        if dst_st is not None:
            if stat.S_ISLNK(dst_st.st_mode):
                raise PathSecurityError(f"Symlink target appeared before replace: {checked}")
            if not stat.S_ISREG(dst_st.st_mode):
                raise PathSecurityError(f"Non-regular target appeared before replace: {checked}")
            if dst_st.st_nlink > 1:
                raise PathSecurityError(
                    f"Hardlinked target rejected before replace "
                    f"(st_nlink={dst_st.st_nlink}): {checked}"
                )
        os.replace(tmp_name, checked.name, src_dir_fd=dfd, dst_dir_fd=dfd)
        created = False
        if fsync:
            with contextlib.suppress(OSError):
                os.fsync(dfd)
    finally:
        if fd is not None:
            os.close(fd)
        if created:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dfd)
        os.close(dfd)


def _is_secret_key(key: str) -> bool:
    raw = str.__str__(key).strip()
    split = _CAMEL_BOUNDARY_1_RE.sub(r"\1_\2", raw)
    split = _CAMEL_BOUNDARY_2_RE.sub(r"\1_\2", split)
    norm = split.lower().replace("-", "_").replace(" ", "_").replace(".", "_")
    if norm in _SAFE_ML_TOKEN_KEYS:
        return False
    if any(sub in norm for sub in _SECRET_KEY_SUBSTRINGS):
        return True
    return _SECRET_KEY_WORD_RE.search(norm) is not None


def _redact_string_value(val: str) -> str:
    raw = str.__str__(val)
    for pat in _SECRET_VALUE_PATTERNS:
        if pat.search(raw):
            return REDACTED_SENTINEL
    return raw


def redact_secrets(obj: Any, *, strict_keys: bool = True, _depth: int = 0) -> Any:
    """Recursively redact secret-like keys and credential-shaped string values."""
    if _depth > _MAX_JSON_DEPTH:
        raise SecurityViolationError(
            f"Payload nesting depth exceeds security limit ({_MAX_JSON_DEPTH})"
        )
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if strict_keys:
                if type(k) is not str:
                    raise TypeError(
                        f"redact_secrets requires exact str mapping keys, got {type(k).__name__}"
                    )
                k_str = k
            else:
                k_str = str.__str__(k) if isinstance(k, str) else str(k)
            if k_str in out:
                raise ValueError(f"Colliding mapping key rejected during redaction: {k_str!r}")
            if _is_secret_key(k_str):
                out[k_str] = REDACTED_SENTINEL
            else:
                out[k_str] = redact_secrets(v, strict_keys=strict_keys, _depth=_depth + 1)
        return out
    if isinstance(obj, list):
        return [redact_secrets(item, strict_keys=strict_keys, _depth=_depth + 1) for item in obj]
    if isinstance(obj, tuple):
        return [redact_secrets(item, strict_keys=strict_keys, _depth=_depth + 1) for item in obj]
    if isinstance(obj, str):
        return _redact_string_value(obj)
    return obj


def _normalize_float_for_json(
    value: float,
    nonfinite_mode: Literal["tag", "reject"],
) -> float | str:
    if math.isnan(value):
        if nonfinite_mode == "reject":
            raise NonFiniteJsonError("Strict JSON rejected NaN float value")
        return IEEE_TAG_NAN
    if math.isinf(value):
        if nonfinite_mode == "reject":
            raise NonFiniteJsonError(f"Strict JSON rejected infinite float value: {value}")
        return IEEE_TAG_POS_INF if value > 0.0 else IEEE_TAG_NEG_INF
    return 0.0 if value == 0.0 else value


def _sanitize_for_canonical_json(
    obj: Any,
    *,
    nonfinite_mode: Literal["tag", "reject"],
    _depth: int = 0,
) -> Any:
    if _depth > _MAX_JSON_DEPTH:
        raise SecurityViolationError(
            f"JSON nesting depth exceeds security limit ({_MAX_JSON_DEPTH})"
        )
    if obj is None or type(obj) is bool:
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, StrEnum):
        return _sanitize_for_canonical_json(
            obj.value, nonfinite_mode=nonfinite_mode, _depth=_depth + 1
        )
    if isinstance(obj, Enum):
        return _sanitize_for_canonical_json(
            obj.value, nonfinite_mode=nonfinite_mode, _depth=_depth + 1
        )
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, np.float16):
        raise PrecisionBreach1934Error("V15 #1934 violation in canonical JSON: numpy.float16")
    if isinstance(obj, (complex, np.complexfloating)):
        raise PrecisionBreach1934Error("V15 #1934 violation in canonical JSON: complex scalar")
    if isinstance(obj, (float, np.floating)):
        return _normalize_float_for_json(float(obj), nonfinite_mode)
    if isinstance(obj, Decimal):
        if obj.is_nan():
            return _normalize_float_for_json(math.nan, nonfinite_mode)
        if obj.is_infinite():
            return _normalize_float_for_json(math.inf if obj > 0 else -math.inf, nonfinite_mode)
        return _normalize_float_for_json(float(obj), nonfinite_mode)
    if isinstance(obj, str):
        raw_s = str.__str__(obj)
        if nonfinite_mode == "tag" and (
            raw_s.startswith(_IEEE_TAG_PREFIX) or raw_s.startswith(_IEEE_ESCAPE_PREFIX)
        ):
            return _IEEE_ESCAPE_PREFIX + raw_s
        return raw_s
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        _assert_numpy_no_subfp32(obj, "canonical_json.ndarray")
        return _sanitize_for_canonical_json(
            obj.tolist(), nonfinite_mode=nonfinite_mode, _depth=_depth + 1
        )
    if isinstance(obj, Tensor):
        if obj.is_floating_point() or obj.is_complex() or obj.dtype in _FORBIDDEN_FLOAT_DTYPES:
            assert_tensor_fp32(obj, "canonical_json.tensor", allow_fp64=True)
        det = obj.detach().to_dense() if obj.is_sparse else obj.detach()
        return _sanitize_for_canonical_json(
            det.cpu().tolist(), nonfinite_mode=nonfinite_mode, _depth=_depth + 1
        )
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if type(k) is not str:
                raise TypeError(
                    f"Canonical JSON requires exact str mapping keys, got {type(k).__name__}"
                )
            if k in cleaned:
                raise ValueError(f"Duplicate mapping key rejected: {k!r}")
            cleaned[k] = _sanitize_for_canonical_json(
                v, nonfinite_mode=nonfinite_mode, _depth=_depth + 1
            )
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [
            _sanitize_for_canonical_json(item, nonfinite_mode=nonfinite_mode, _depth=_depth + 1)
            for item in obj
        ]
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def canonical_json_dumps(
    obj: Any,
    *,
    nonfinite_mode: Literal["tag", "reject"] = "tag",
    redact: bool = False,
) -> str:
    """Serialize ``obj`` to deterministic canonical strict RFC 8259 JSON (``allow_nan=False``)."""
    if nonfinite_mode not in ("tag", "reject"):
        raise ValueError(f"nonfinite_mode must be 'tag' or 'reject', got {nonfinite_mode!r}")
    data = redact_secrets(obj) if redact else obj
    sanitized = _sanitize_for_canonical_json(data, nonfinite_mode=nonfinite_mode)
    return json.dumps(
        sanitized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _reject_json_constant(token: str) -> Any:
    raise NonFiniteJsonError(f"Strict JSON rejected non-standard constant token: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key rejected: {k!r}")
        out[k] = v
    return out


def _parse_strict_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise NonFiniteJsonError(f"Strict JSON rejected out-of-range float literal: {token!r}")
    return val


def _parse_strict_finite_no_neg_zero(token: str) -> float:
    val = _parse_strict_finite_float(token)
    if val == 0.0 and math.copysign(1.0, val) < 0.0:
        raise ValueError(f"Non-canonical negative zero literal rejected: {token!r}")
    return val


def canonical_json_loads(raw: str, *, reject_neg_zero: bool = False) -> Any:
    """Parse strict RFC 8259 JSON, rejecting ``NaN``/``Inf``, ``1e400`` & duplicate keys."""
    if type(raw) is not str:
        raise TypeError(f"raw must be str, got {type(raw).__name__}")
    return json.loads(
        raw,
        parse_float=(
            _parse_strict_finite_no_neg_zero if reject_neg_zero else _parse_strict_finite_float
        ),
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


# ---------------------------------------------------------------------------
# V15 #1934 Pure IEEE FP32 Runtime & Forward/Backward Autograd Guards
# ---------------------------------------------------------------------------


def _iter_fp32_precision_knobs() -> list[tuple[str, Any]]:
    be = torch.backends
    cuda_mm = getattr(getattr(be, "cuda", None), "matmul", None)
    cudnn_be = getattr(be, "cudnn", None)
    mkldnn_be = getattr(be, "mkldnn", None)
    return [
        ("backends", be),
        ("cuda.matmul", cuda_mm),
        ("cudnn", cudnn_be),
        ("cudnn.conv", getattr(cudnn_be, "conv", None)),
        ("cudnn.rnn", getattr(cudnn_be, "rnn", None)),
        ("mkldnn", mkldnn_be),
        ("mkldnn.matmul", getattr(mkldnn_be, "matmul", None)),
        ("mkldnn.conv", getattr(mkldnn_be, "conv", None)),
        ("mkldnn.rnn", getattr(mkldnn_be, "rnn", None)),
    ]


def enforce_strict_ieee_fp32() -> None:
    """Configure all legacy and PyTorch 2.14+ runtime knobs strictly for IEEE ``FP32`` (#1934)."""
    torch.set_default_dtype(torch.float32)
    # Clear legacy APIs FIRST so mixed legacy/new getters reset cleanly without RuntimeError
    # (never mutate mkldnn.allow_tf32, which emits an Intel-GPU UserWarning under -W error).
    with contextlib.suppress(RuntimeError):
        torch.set_float32_matmul_precision("highest")
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        with contextlib.suppress(AttributeError, RuntimeError):
            matmul_be.allow_tf32 = False
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        with contextlib.suppress(AttributeError, RuntimeError):
            cudnn_be.allow_tf32 = False
    for _name, obj in _iter_fp32_precision_knobs():
        if obj is None:
            continue
        with contextlib.suppress(AttributeError, RuntimeError):
            obj.fp32_precision = "ieee"


def _safe_read_fp32_precision(obj: Any, label: str, violations: list[str]) -> str | None:
    if obj is None:
        return None
    try:
        val = obj.fp32_precision
    except AttributeError:
        return None
    except RuntimeError as exc:
        violations.append(f"V15 #1934 {label}.fp32_precision mixed-API error: {exc}")
        return "ERROR"
    return None if val is None else str(val)


def snapshot_precision_policy_1934(
    device: torch.device | None = None,
    *,
    check_cudnn_tf32: bool = True,
    allow_fp64_default: bool = False,
) -> dict[str, Any]:
    """Capture a deterministic snapshot of all PyTorch #1934 pure IEEE ``FP32`` policy knobs."""
    autocast_cpu = bool(torch.is_autocast_enabled("cpu"))
    autocast_cuda = bool(torch.is_autocast_enabled("cuda"))
    autocast_other = False
    if device is not None and device.type not in ("cpu", "cuda"):
        autocast_other = bool(torch.is_autocast_enabled(device.type))

    default_dtype = torch.get_default_dtype()
    violations: list[str] = []
    if autocast_cpu:
        violations.append("autocast_cpu=True")
    if autocast_cuda:
        violations.append("autocast_cuda=True")
    if autocast_other and device is not None:
        violations.append(f"autocast_{device.type}=True")

    allowed_defaults = (torch.float32, torch.float64) if allow_fp64_default else (torch.float32,)
    if default_dtype not in allowed_defaults:
        violations.append(f"default_dtype={default_dtype}")

    # Inspect PyTorch 2.14+ per-backend fp32_precision knobs FIRST (zero legacy mixed-API crash!)
    knob_vals: dict[str, str | None] = {}
    for label, obj in _iter_fp32_precision_knobs():
        is_cudnn_knob = label.startswith("cudnn")
        val = _safe_read_fp32_precision(obj, label, violations)
        knob_vals[label] = val
        if val is None or val == "ERROR":
            continue
        if is_cudnn_knob and not check_cudnn_tf32:
            continue
        if val.lower() not in ("ieee", "none"):
            violations.append(f"{label}.fp32_precision={val!r}")

    # Legacy float32_matmul_precision check (guarded against mixed-API RuntimeError)
    matmul_precision: str
    mm_new_ieee = (knob_vals.get("cuda.matmul") or "").lower() == "ieee" and (
        knob_vals.get("mkldnn.matmul") in (None, "none", "ieee")
    )
    try:
        matmul_precision = str(torch.get_float32_matmul_precision())
        if matmul_precision != "highest":
            violations.append(f"float32_matmul_precision={matmul_precision!r}")
    except RuntimeError as exc:
        matmul_precision = "mixed_api"
        if not mm_new_ieee and not violations:
            violations.append(f"V15 #1934 mixed legacy/new matmul API: {exc}")

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    allow_tf32_matmul = False
    if matmul_be is not None:
        with contextlib.suppress(AttributeError):
            try:
                allow_tf32_matmul = bool(matmul_be.allow_tf32)
                if allow_tf32_matmul:
                    violations.append("cuda.matmul.allow_tf32=True")
            except RuntimeError as exc:
                if (knob_vals.get("cuda.matmul") or "").lower() != "ieee":
                    violations.append(f"V15 #1934 cuda.matmul.allow_tf32 mixed-API: {exc}")

    cudnn_be = getattr(torch.backends, "cudnn", None)
    allow_tf32_cudnn = False
    cudnn_all_ieee = all(
        (knob_vals.get(k) or "").lower() == "ieee" for k in ("cudnn", "cudnn.conv", "cudnn.rnn")
    )
    if check_cudnn_tf32 and cudnn_be is not None:
        with contextlib.suppress(AttributeError):
            try:
                allow_tf32_cudnn = bool(cudnn_be.allow_tf32)
                if allow_tf32_cudnn:
                    violations.append("cudnn.allow_tf32=True")
            except RuntimeError as exc:
                if not cudnn_all_ieee:
                    violations.append(f"V15 #1934 cudnn.allow_tf32 mixed-API: {exc}")

    # Read mkldnn.allow_tf32 only if available without mutating (mutating emits Intel-GPU warning)
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    allow_tf32_mkldnn = False
    if mkldnn_be is not None:
        with contextlib.suppress(AttributeError):
            try:
                raw_mk = mkldnn_be.allow_tf32
                if raw_mk is True:
                    allow_tf32_mkldnn = True
                    violations.append("mkldnn.allow_tf32=True")
            except RuntimeError as exc:
                if (knob_vals.get("mkldnn") or "").lower() != "ieee":
                    violations.append(f"V15 #1934 mkldnn.allow_tf32 mixed-API: {exc}")

    return {
        "autocast_cpu": autocast_cpu,
        "autocast_cuda": autocast_cuda,
        "autocast_other": autocast_other,
        "default_dtype": str(default_dtype),
        "float32_matmul_precision": matmul_precision,
        "allow_tf32_matmul": allow_tf32_matmul,
        "allow_tf32_cudnn": allow_tf32_cudnn,
        "allow_tf32_mkldnn": allow_tf32_mkldnn,
        "matmul_fp32_precision": knob_vals.get("cuda.matmul"),
        "mkldnn_fp32_precision": knob_vals.get("mkldnn"),
        "mkldnn_matmul_fp32_precision": knob_vals.get("mkldnn.matmul"),
        "mkldnn_conv_fp32_precision": knob_vals.get("mkldnn.conv"),
        "mkldnn_rnn_fp32_precision": knob_vals.get("mkldnn.rnn"),
        "backends_fp32_precision": knob_vals.get("backends"),
        "cudnn_fp32_precision": knob_vals.get("cudnn"),
        "cudnn_conv_fp32_precision": knob_vals.get("cudnn.conv"),
        "cudnn_rnn_fp32_precision": knob_vals.get("cudnn.rnn"),
        "check_cudnn_tf32": bool(check_cudnn_tf32),
        "device": None if device is None else str(device),
        "compliant": len(violations) == 0,
        "violations": violations,
    }


def assert_strict_ieee_fp32_runtime(
    device: torch.device | None = None,
    *,
    check_cudnn_tf32: bool = True,
    allow_fp64_default: bool = False,
) -> dict[str, Any]:
    """Fail closed with ``PrecisionBreach1934Error`` on any #1934 runtime policy breach."""
    snap = snapshot_precision_policy_1934(
        device=device,
        check_cudnn_tf32=check_cudnn_tf32,
        allow_fp64_default=allow_fp64_default,
    )
    if not snap["compliant"]:
        raise PrecisionBreach1934Error(
            "V15 #1934 pure IEEE FP32 violation: " + ", ".join(snap["violations"])
        )
    return snap


def assert_tensor_fp32(
    tensor: Any,
    name: str = "tensor",
    *,
    allow_fp64: bool = False,
) -> Tensor:
    """Assert ``tensor`` is an IEEE ``torch.float32`` tensor (or ``float64`` when permitted)."""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype in _FORBIDDEN_FLOAT_DTYPES:
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: sub-32-bit dtype {tensor.dtype} is forbidden"
        )
    allowed = (torch.float32, torch.float64) if allow_fp64 else (torch.float32,)
    if tensor.dtype not in allowed:
        raise PrecisionBreach1934Error(
            f"V15 #1934 violation on {name!r}: expected {allowed}, got {tensor.dtype}"
        )
    return tensor


def assert_module_params_fp32(
    module: nn.Module,
    *,
    check_grads: bool = True,
    check_floating_buffers: bool = True,
) -> None:
    """Fail closed if any ``nn.Parameter`` (or ``.grad`` / floating buffer) breaches #1934."""
    if not isinstance(module, nn.Module):
        raise TypeError(f"module must be nn.Module, got {type(module).__name__}")
    for p_name, param in module.named_parameters():
        if param.dtype != torch.float32:
            raise PrecisionBreach1934Error(
                f"V15 #1934 parameter violation on {p_name!r}: "
                f"expected torch.float32, got {param.dtype}"
            )
        if check_grads and param.grad is not None and param.grad.dtype != torch.float32:
            raise PrecisionBreach1934Error(
                f"V15 #1934 gradient violation on {p_name!r}: "
                f"expected torch.float32, got {param.grad.dtype}"
            )
    if check_floating_buffers:
        for b_name, buf in module.named_buffers():
            if buf.is_complex():
                raise PrecisionBreach1934Error(
                    f"V15 #1934 buffer violation on {b_name!r}: "
                    f"complex dtype {buf.dtype} is forbidden"
                )
            if buf.dtype in _FORBIDDEN_FLOAT_DTYPES or (
                buf.is_floating_point() and buf.dtype not in (torch.float32, torch.float64)
            ):
                raise PrecisionBreach1934Error(
                    f"V15 #1934 buffer violation on {b_name!r}: "
                    f"sub-32-bit/exotic floating dtype {buf.dtype} is forbidden"
                )


class StrictFP32AutogradGuard(torch.autograd.Function):
    """Autograd identity enforcing #1934 invariants inside BOTH ``forward()`` and ``backward()``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        module_ref: nn.Module | None,
        allow_fp64: bool,
        check_cudnn_tf32: bool,
    ) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError(
                f"V15 #1934 StrictFP32AutogradGuard.forward expected Tensor, got {type(x).__name__}"
            )
        assert_strict_ieee_fp32_runtime(x.device, check_cudnn_tf32=check_cudnn_tf32)
        assert_tensor_fp32(x, "forward_tensor", allow_fp64=allow_fp64)
        if module_ref is not None:
            assert_module_params_fp32(module_ref, check_grads=False)
        ctx.module_ref = module_ref
        ctx.allow_fp64 = allow_fp64
        ctx.check_cudnn_tf32 = check_cudnn_tf32
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None, None, None]:
        if not isinstance(grad_output, Tensor):
            raise TypeError(
                "V15 #1934 StrictFP32AutogradGuard.backward expected Tensor, "
                f"got {type(grad_output).__name__}"
            )
        assert_strict_ieee_fp32_runtime(grad_output.device, check_cudnn_tf32=ctx.check_cudnn_tf32)
        assert_tensor_fp32(grad_output, "grad_output", allow_fp64=ctx.allow_fp64)
        mod_ref: nn.Module | None = ctx.module_ref
        if mod_ref is not None:
            assert_module_params_fp32(mod_ref, check_grads=True)
        return grad_output, None, None, None


def guard_fp32_forward_backward(
    tensor: Tensor,
    module: nn.Module | None = None,
    *,
    allow_fp64: bool = False,
    check_cudnn_tf32: bool = True,
) -> Tensor:
    """Enforce #1934 immediately AND attach ``StrictFP32AutogradGuard`` on tracked tensors."""
    if torch.is_grad_enabled() and isinstance(tensor, Tensor) and tensor.requires_grad:
        guarded: Tensor = StrictFP32AutogradGuard.apply(
            tensor, module, allow_fp64, check_cudnn_tf32
        )
        return guarded
    assert_strict_ieee_fp32_runtime(
        tensor.device if isinstance(tensor, Tensor) else None,
        check_cudnn_tf32=check_cudnn_tf32,
    )
    assert_tensor_fp32(tensor, "tensor", allow_fp64=allow_fp64)
    if module is not None:
        assert_module_params_fp32(module, check_grads=False)
    return tensor


def _check_nested_tensors_fp32(
    obj: Any,
    prefix: str,
    *,
    allow_fp64: bool,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> None:
    if _depth > _MAX_JSON_DEPTH:
        raise SecurityViolationError(
            f"{prefix!r} nesting depth exceeds security limit ({_MAX_JSON_DEPTH})"
        )
    if isinstance(obj, Tensor):
        if obj.is_floating_point() or obj.is_complex() or obj.dtype in _FORBIDDEN_FLOAT_DTYPES:
            assert_tensor_fp32(obj, prefix, allow_fp64=allow_fp64)
        return
    if isinstance(obj, (str, bytes, bytearray, np.ndarray)):
        return
    if isinstance(obj, (Mapping, Collection)):
        seen = _seen if _seen is not None else set()
        oid = id(obj)
        if oid in seen:
            raise SecurityViolationError(f"Cyclic container rejected in {prefix!r}")
        seen.add(oid)
        try:
            if isinstance(obj, Mapping):
                for k, v in obj.items():
                    _check_nested_tensors_fp32(
                        v, f"{prefix}.{k}", allow_fp64=allow_fp64, _depth=_depth + 1, _seen=seen
                    )
            else:
                for idx, item in enumerate(obj):
                    _check_nested_tensors_fp32(
                        item,
                        f"{prefix}[{idx}]",
                        allow_fp64=allow_fp64,
                        _depth=_depth + 1,
                        _seen=seen,
                    )
        finally:
            seen.discard(oid)


@contextlib.contextmanager
def attach_fp32_module_hooks(
    module: nn.Module,
    *,
    allow_fp64_io: bool = False,
    check_cudnn_tf32: bool = True,
    breaker: AnomalyCircuitBreaker | None = None,
    step_getter: Callable[[], int] | None = None,
    family: str | None = None,
) -> Iterator[nn.Module]:
    """Attach forward & backward #1934 strict IEEE ``FP32`` enforcement hooks to ``module``."""

    def _report_or_raise(exc: PrecisionBreach1934Error, mod_name: str) -> None:
        if breaker is not None:
            breaker.trip(
                trigger_code=TriggerCode.PRECISION_BREACH_1934,
                offending_module=mod_name,
                step=step_getter() if step_getter is not None else 0,
                reason=str(exc),
                family=family,
                module=module,
            )
            return
        raise exc

    def _fwd_pre(mod: nn.Module, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        try:
            first_dev = next(
                (t.device for t in (*inputs, *kwargs.values()) if isinstance(t, Tensor)),
                None,
            )
            assert_strict_ieee_fp32_runtime(first_dev, check_cudnn_tf32=check_cudnn_tf32)
            assert_module_params_fp32(mod, check_grads=False)
            _check_nested_tensors_fp32(inputs, "forward_input", allow_fp64=allow_fp64_io)
            _check_nested_tensors_fp32(kwargs, "forward_kwarg", allow_fp64=allow_fp64_io)
        except PrecisionBreach1934Error as exc:
            _report_or_raise(exc, type(mod).__name__)

    def _fwd_post(mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        try:
            assert_strict_ieee_fp32_runtime(check_cudnn_tf32=check_cudnn_tf32)
            _check_nested_tensors_fp32(output, "forward_output", allow_fp64=allow_fp64_io)
        except PrecisionBreach1934Error as exc:
            _report_or_raise(exc, type(mod).__name__)
        return output

    def _bwd_pre(
        mod: nn.Module,
        grad_output: tuple[Tensor | None, ...],
    ) -> None:
        try:
            first_dev = next((t.device for t in grad_output if isinstance(t, Tensor)), None)
            assert_strict_ieee_fp32_runtime(first_dev, check_cudnn_tf32=check_cudnn_tf32)
            assert_module_params_fp32(mod, check_grads=True)
            _check_nested_tensors_fp32(grad_output, "grad_output", allow_fp64=allow_fp64_io)
        except PrecisionBreach1934Error as exc:
            _report_or_raise(exc, type(mod).__name__)

    def _make_param_grad_hook(p_name: str, mod_name: str) -> Callable[[Tensor], None]:
        def _param_hook(grad: Tensor) -> None:
            try:
                assert_strict_ieee_fp32_runtime(grad.device, check_cudnn_tf32=check_cudnn_tf32)
                assert_tensor_fp32(grad, f"param_grad:{p_name}", allow_fp64=False)
            except PrecisionBreach1934Error as exc:
                _report_or_raise(exc, f"{mod_name}.{p_name}")

        return _param_hook

    handles = [
        module.register_forward_pre_hook(_fwd_pre, with_kwargs=True),
        module.register_forward_hook(_fwd_post),
        module.register_full_backward_pre_hook(_bwd_pre),
    ]
    mod_cls_name = type(module).__name__
    for p_name, param in module.named_parameters():
        if param.requires_grad:
            handles.append(param.register_hook(_make_param_grad_hook(p_name, mod_cls_name)))
    try:
        yield module
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Pure FP64 / DD64 Compensated Streaming Stats & Deterministic Quantile Sketch
# ---------------------------------------------------------------------------


@dataclass
class NeumaierAccumulatorFP64:
    """Neumaier (1974) improved Kahan-Babuska scalar compensated sum in IEEE ``FP64``."""

    total: float = 0.0
    comp: float = 0.0
    count: int = 0

    def add(self, value: float) -> None:
        if isinstance(value, Tensor):
            if value.dtype == torch.bool:
                raise TypeError("NeumaierAccumulatorFP64 rejects boolean Tensor")
            if (
                value.is_floating_point()
                or value.is_complex()
                or value.dtype in _FORBIDDEN_FLOAT_DTYPES
            ):
                assert_tensor_fp32(value, "NeumaierAccumulatorFP64.value", allow_fp64=True)
            if value.numel() != 1:
                raise ValueError(
                    "NeumaierAccumulatorFP64 requires scalar Tensor, "
                    f"got shape={tuple(value.shape)}"
                )
            v = float(value.detach().reshape(()).item())
        elif isinstance(value, np.ndarray):
            _assert_numpy_no_subfp32(value, "NeumaierAccumulatorFP64.value")
            if value.dtype == np.bool_:
                raise TypeError("NeumaierAccumulatorFP64 rejects boolean ndarray")
            if value.size != 1:
                raise ValueError(
                    f"NeumaierAccumulatorFP64 requires scalar ndarray, got shape={value.shape}"
                )
            v = float(value.reshape(()).item())
        elif isinstance(value, np.float16):
            raise PrecisionBreach1934Error("NeumaierAccumulatorFP64 rejects numpy.float16 (#1934)")
        elif isinstance(value, (complex, np.complexfloating)):
            raise PrecisionBreach1934Error("NeumaierAccumulatorFP64 rejects complex scalar (#1934)")
        elif isinstance(value, (bool, np.bool_)):
            raise TypeError(f"Expected real numeric scalar, got bool ({value!r})")
        elif not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"Expected real numeric scalar, got {type(value).__name__} ({value!r})")
        else:
            v = float(value)
        self.count += 1
        t = self.total + v
        if not math.isfinite(t):
            self.total = t
            self.comp = 0.0
            return
        if abs(self.total) >= abs(v):
            self.comp += (self.total - t) + v
        else:
            self.comp += (v - t) + self.total
        self.total = t

    @property
    def value(self) -> float:
        out = self.total + self.comp
        return 0.0 if out == 0.0 else out

    def merge(self, other: NeumaierAccumulatorFP64) -> None:
        if other.count == 0:
            return
        self.add(other.total)
        self.add(other.comp)
        self.count += other.count - 2


class _DeterministicQuantileSketch:
    """Deterministic, zero-RNG bounded weighted quantile summary preserving exact ``min``/``max``.

    - Exact order statistics while ``total_weight <= max_bins``.
    - Deterministic rank-preserving neighbor compaction once ``len(values) > max_bins``,
      always keeping exact endpoints (``min`` and ``max``) unmerged.
    """

    __slots__ = ("_max_bins", "_values", "_weights", "_total")

    def __init__(self, max_bins: int = 256) -> None:
        self._max_bins = _require_strict_int(max_bins, "quantile_bins", min_value=8)
        self._values: list[float] = []
        self._weights: list[int] = []
        self._total: int = 0

    def add(self, x: float, weight: int = 1) -> None:
        if not math.isfinite(x) or weight <= 0:
            return
        v = 0.0 if x == 0.0 else float(x)
        idx = bisect.bisect_left(self._values, v)
        if idx < len(self._values) and self._values[idx] == v:
            self._weights[idx] += weight
        else:
            self._values.insert(idx, v)
            self._weights.insert(idx, weight)
        self._total += weight
        if len(self._values) > self._max_bins:
            self._compact()

    def _compact(self) -> None:
        # Merge adjacent interior pair minimizing combined weight * gap (tie-break by left index).
        n = len(self._values)
        if n <= self._max_bins or n <= 3:
            return
        best_i = 1
        best_score = math.inf
        vals = self._values
        wts = self._weights
        for i in range(1, n - 2):
            gap = vals[i + 1] - vals[i]
            w_sum = wts[i] + wts[i + 1]
            score = gap * float(w_sum)
            if score < best_score:
                best_score = score
                best_i = i
        w_l = wts[best_i]
        w_r = wts[best_i + 1]
        w_new = w_l + w_r
        v_l = vals[best_i]
        v_r = vals[best_i + 1]
        # Shift-safe weighted average staying strictly in [v_l, v_r]
        merged = v_l + (v_r - v_l) * (float(w_r) / float(w_new))
        vals[best_i] = min(max(merged, v_l), v_r)
        wts[best_i] = w_new
        del vals[best_i + 1]
        del wts[best_i + 1]

    def merge(self, other: _DeterministicQuantileSketch) -> None:
        for v, w in zip(other._values, other._weights, strict=True):
            self.add(v, w)

    def quantile(self, q: float) -> float:
        qf = _require_strict_float(q, "q", min_value=0.0, max_value=1.0)
        if self._total == 0:
            return math.nan
        if qf <= 0.0 or len(self._values) == 1:
            return self._values[0]
        if qf >= 1.0:
            return self._values[-1]
        # Exact linear interpolation on empirical order statistics when all weights == 1
        if len(self._values) == self._total:
            pos = qf * float(self._total - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, self._total - 1)
            frac = pos - float(lo)
            v_lo = self._values[lo]
            v_hi = self._values[hi]
            return v_lo + (v_hi - v_lo) * frac
        target = qf * float(self._total)
        cum = 0
        for v, w in zip(self._values, self._weights, strict=True):
            cum += w
            if float(cum) >= target:
                return v
        return self._values[-1]


def _shewchuk_compress(exp: list[float]) -> list[float] | None:
    """Losslessly compress a floating-point expansion using exact ``TwoSum`` passes."""
    if len(exp) <= 2:
        return exp
    q = exp[-1]
    top: list[float] = []
    for i in range(len(exp) - 2, -1, -1):
        s, err = two_sum(q, exp[i])
        if not (math.isfinite(s) and math.isfinite(err)):
            return None
        if err != 0.0:
            top.append(s)
            q = err
        else:
            q = s
    top.append(q)
    q = top[-1]
    out: list[float] = []
    for i in range(len(top) - 2, -1, -1):
        s, err = two_sum(top[i], q)
        if not (math.isfinite(s) and math.isfinite(err)):
            return None
        if err != 0.0:
            out.append(err)
        q = s
    if q != 0.0:
        out.append(q)
    return out


def _shewchuk_add(expansion: list[float], x: float) -> list[float] | None:
    """Exact Shewchuk (1997) Grow-Expansion accumulating ``x`` without cancellation loss.

    Returns ``None`` if any intermediate ``TwoSum`` overflows IEEE ``FP64`` range.
    """
    if x == 0.0:
        return list(expansion)
    q = x
    out: list[float] = []
    for e in expansion:
        s, err = two_sum(q, e)
        if not (math.isfinite(s) and math.isfinite(err)):
            return None
        if err != 0.0:
            out.append(err)
        q = s
    if q != 0.0:
        out.append(q)
    if len(out) > 16:
        return _shewchuk_compress(out)
    return out


def _expansion_mean_dd(exp: list[float], count: int) -> tuple[float, float] | None:
    """Compute a 106-bit Double-Double ``(hi, lo)`` mean directly from a Shewchuk expansion."""
    if count == 0:
        return 0.0, 0.0
    if not exp:
        return 0.0, 0.0
    try:
        s_hi = math.fsum(exp)
    except OverflowError:
        return None
    if not math.isfinite(s_hi):
        return None
    n_f = float(count)
    q_hi = s_hi / n_f
    p_hi, p_lo = two_prod_f64(q_hi, n_f)
    if math.isfinite(p_hi) and math.isfinite(p_lo):
        rem = math.fsum([*exp, -p_hi, -p_lo])
        q_lo = rem / n_f
        hi, lo = two_sum(q_hi, q_lo)
        if math.isfinite(hi) and math.isfinite(lo):
            return (0.0 if hi == 0.0 else float(hi)), (0.0 if lo == 0.0 else float(lo))
    elif abs(q_hi) >= 1e200:
        exp_sc = [math.ldexp(e, -64) for e in exp]
        q_sc = math.ldexp(q_hi, -64)
        p_hi_s, p_lo_s = two_prod_f64(q_sc, n_f)
        if math.isfinite(p_hi_s) and math.isfinite(p_lo_s):
            rem_sc = math.fsum([*exp_sc, -p_hi_s, -p_lo_s])
            q_lo = math.ldexp(rem_sc / n_f, 64)
            hi, lo = two_sum(q_hi, q_lo)
            if math.isfinite(hi) and math.isfinite(lo):
                return (0.0 if hi == 0.0 else float(hi)), (0.0 if lo == 0.0 else float(lo))
    return (0.0 if q_hi == 0.0 else float(q_hi)), 0.0


class OnlineWelfordFP64:
    """Shewchuk-compensated Double-Double Welford streaming statistics in IEEE ``FP64``.

    Eliminates catastrophic cancellation on both constant huge offsets (``1e16 + x``) and
    alternating opposite-sign cancellation (``[1e16, 1.0, -1e16]``, opposite-anchor merges) via:
    1. Exact Shewchuk (1997) ``Grow-Expansion`` raw sum (``_sum_exp``) using Knuth ``TwoSum``.
    2. 106-bit Double-Double ``mean_dd`` and ``TwoSum``-compensated ``m2`` residual updates
       reusing ``mars_titan.v15.kernels.exact_numerics``.
    3. Independent overflow-safe half-scaled fallback when sums or squares exceed ``FP64`` range.
    4. Exact Chan-Golub-LeVeque (1979) parallel ``merge()`` preserving opposite-anchor precision.
    5. Optional deterministic, zero-RNG bounded quantile sketch.
    """

    def __init__(
        self,
        *,
        strict_finite: bool = True,
        track_quantiles: bool = True,
        quantile_bins: int = 256,
    ) -> None:
        self.strict_finite = _require_strict_bool(strict_finite, "strict_finite")
        self.track_quantiles = _require_strict_bool(track_quantiles, "track_quantiles")
        self.count: int = 0
        self.nonfinite_count: int = 0
        self._sum_exp: list[float] | None = []
        self._m2_hi: float = 0.0
        self._m2_lo: float = 0.0
        self._m2_overflow: bool = False
        self._ov_mean: float = 0.0
        self._ov_m2: float = 0.0
        self._min_val: float = math.inf
        self._max_val: float = -math.inf
        self._last_val: float = math.nan
        self._sketch: _DeterministicQuantileSketch | None = (
            _DeterministicQuantileSketch(max_bins=quantile_bins) if track_quantiles else None
        )

    def _validate_scalar(self, x: Any) -> float:
        if isinstance(x, np.floating) and x.dtype not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            raise PrecisionBreach1934Error(f"OnlineWelfordFP64 rejects numpy.{x.dtype} (#1934)")
        if isinstance(x, (complex, np.complexfloating)):
            raise PrecisionBreach1934Error("OnlineWelfordFP64 rejects complex scalar (#1934)")
        if type(x) is float:
            v = x
        elif type(x) is int:
            if x.bit_length() > 1024:
                if self.strict_finite:
                    raise ValueError(
                        f"OnlineWelfordFP64 integer overflows IEEE FP64 ({_safe_int_repr(x)})"
                    )
                return float("inf") if x >= 0 else float("-inf")
            try:
                v = float(x)
            except OverflowError as exc:
                if self.strict_finite:
                    raise ValueError(
                        f"OnlineWelfordFP64 integer overflows IEEE FP64 ({_safe_int_repr(x)})"
                    ) from exc
                return float("inf") if x >= 0 else float("-inf")
        elif (
            isinstance(x, np.signedinteger)
            and not isinstance(x, (np.timedelta64, np.datetime64, np.bool_))
            and x.dtype.kind == "i"
        ):
            v = float(x)
        elif isinstance(x, np.floating):
            v = float(x)
        else:
            raise TypeError(
                f"Expected real numeric scalar, got {type(x).__name__} ({_safe_val_repr(x)})"
            )
        if not math.isfinite(v) and self.strict_finite:
            raise ValueError(f"OnlineWelfordFP64 received non-finite value: {v!r}")
        return v

    def update(self, x: float | int | np.floating[Any] | np.integer[Any]) -> None:
        """Incorporate a single scalar observation ``x``."""
        v = self._validate_scalar(x)
        if not math.isfinite(v):
            self.nonfinite_count += 1
            return
        if v == 0.0:
            v = 0.0
        self._last_val = v
        if v < self._min_val:
            self._min_val = v
        if v > self._max_val:
            self._max_val = v
        if self._sketch is not None:
            self._sketch.add(v)

        if self.count == 0:
            self.count = 1
            self._sum_exp = [v] if v != 0.0 else []
            self._ov_mean = v
            return

        prev_mean_dd: tuple[float, float] | None = None
        if self._sum_exp is not None:
            prev_mean_dd = _expansion_mean_dd(self._sum_exp, self.count)
            new_exp = _shewchuk_add(self._sum_exp, v)
            new_mean_dd = (
                _expansion_mean_dd(new_exp, self.count + 1) if new_exp is not None else None
            )
        else:
            new_exp = None
            new_mean_dd = None

        if prev_mean_dd is not None and new_exp is not None and new_mean_dd is not None:
            pm_hi, pm_lo = prev_mean_dd
            nm_hi, nm_lo = new_mean_dd
            self._sum_exp = new_exp
            self.count += 1
            self._ov_mean = nm_hi + nm_lo
            if not self._m2_overflow:
                d1_hi, d1_lo = two_sum(v, -pm_hi)
                d2_hi, d2_lo = two_sum(v, -nm_hi)
                if (
                    math.isfinite(d1_hi)
                    and math.isfinite(d1_lo)
                    and math.isfinite(d2_hi)
                    and math.isfinite(d2_lo)
                ):
                    delta1 = d1_hi + (d1_lo - pm_lo)
                    delta2 = d2_hi + (d2_lo - nm_lo)
                    term = delta1 * delta2
                    if math.isfinite(term):
                        m2_hi, m2_lo = dd64_add(self._m2_hi, self._m2_lo, term)
                        if math.isfinite(m2_hi) and math.isfinite(m2_lo):
                            self._m2_hi = m2_hi
                            self._m2_lo = m2_lo
                            return
                self._m2_overflow = True
                self._ov_m2 = max(0.0, self._m2_hi + self._m2_lo)
            half_d1 = 0.5 * v - 0.5 * (pm_hi + pm_lo)
            half_d2 = 0.5 * v - 0.5 * (nm_hi + nm_lo)
            m1, e1 = math.frexp(half_d1)
            m2, e2 = math.frexp(half_d2)
            exp_sum = e1 + e2 + 2
            if exp_sum < 1024:
                self._ov_m2 += math.ldexp(m1 * m2, exp_sum)
            else:
                self._ov_m2 = math.inf
            return

        # Sum expansion overflowed FP64 range -> transition cleanly to half-scaled Welford
        if self._sum_exp is not None:
            if prev_mean_dd is not None:
                self._ov_mean = prev_mean_dd[0] + prev_mean_dd[1]
            self._sum_exp = None
        if not self._m2_overflow:
            self._m2_overflow = True
            self._ov_m2 = max(0.0, self._m2_hi + self._m2_lo)

        self.count += 1
        n_f = float(self.count)
        half_d1 = 0.5 * v - 0.5 * self._ov_mean
        self._ov_mean = ((n_f - 1.0) / n_f) * self._ov_mean + (1.0 / n_f) * v
        half_d2 = 0.5 * v - 0.5 * self._ov_mean
        m1, e1 = math.frexp(half_d1)
        m2, e2 = math.frexp(half_d2)
        exp_sum = e1 + e2 + 2
        if exp_sum < 1024:
            self._ov_m2 += math.ldexp(m1 * m2, exp_sum)
        else:
            self._ov_m2 = math.inf

    def update_batch(self, values: Sequence[float] | np.ndarray | Tensor) -> None:
        """Atomically validate and incorporate a batch of numeric values."""
        if isinstance(values, Tensor):
            if values.dtype == torch.bool:
                raise TypeError("OnlineWelfordFP64 rejects boolean tensor")
            if (
                values.is_floating_point()
                or values.is_complex()
                or values.dtype in _FORBIDDEN_FLOAT_DTYPES
            ):
                assert_tensor_fp32(values, "values", allow_fp64=True)
            raw_items: Sequence[Any] = (
                values.detach().to(device="cpu", dtype=torch.float64).ravel().tolist()
            )
        elif isinstance(values, np.ndarray):
            _assert_numpy_no_subfp32(values, "values")
            if values.dtype == np.bool_:
                raise TypeError("OnlineWelfordFP64 rejects boolean ndarray")
            raw_items = values.astype(np.float64, copy=False).ravel().tolist()
        else:
            _assert_raw_no_subfp32_seq(values, "values", allow_bool=False)
            raw_items = list(values)

        validated = [self._validate_scalar(x) for x in raw_items]
        for v in validated:
            self.update(v)

    def merge(self, other: OnlineWelfordFP64) -> None:
        """Merge ``other`` into ``self`` via exact Shewchuk-aware Chan-Golub-LeVeque (1979)."""
        self.nonfinite_count += other.nonfinite_count
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            self._sum_exp = list(other._sum_exp) if other._sum_exp is not None else None
            self._m2_hi = other._m2_hi
            self._m2_lo = other._m2_lo
            self._m2_overflow = other._m2_overflow
            self._ov_mean = other._ov_mean
            self._ov_m2 = other._ov_m2
            self._min_val = other._min_val
            self._max_val = other._max_val
            self._last_val = other._last_val
            if self._sketch is not None and other._sketch is not None:
                self._sketch.merge(other._sketch)
            return

        ma_hi, ma_lo = self.mean_dd
        mb_hi, mb_lo = other.mean_dd
        mean_a = self.mean
        mean_b = other.mean
        m2_a = self.m2
        m2_b = other.m2

        self._min_val = min(self._min_val, other._min_val)
        self._max_val = max(self._max_val, other._max_val)
        self._last_val = other._last_val
        if self._sketch is not None and other._sketch is not None:
            self._sketch.merge(other._sketch)

        n_a = float(self.count)
        n_b = float(other.count)
        n_tot = self.count + other.count

        merged_exp: list[float] | None = None
        if self._sum_exp is not None and other._sum_exp is not None:
            acc: list[float] | None = list(self._sum_exp)
            for term in other._sum_exp:
                if acc is None:
                    break
                acc = _shewchuk_add(acc, term)
            if acc is not None and _expansion_mean_dd(acc, n_tot) is not None:
                merged_exp = acc

        if merged_exp is not None:
            self._sum_exp = merged_exp
            m_dd = _expansion_mean_dd(merged_exp, n_tot)
            if m_dd is None:
                raise RuntimeError("_expansion_mean_dd returned None for non-empty expansion")
            self._ov_mean = m_dd[0] + m_dd[1]
        else:
            self._sum_exp = None
            self._ov_mean = (n_a / float(n_tot)) * mean_a + (n_b / float(n_tot)) * mean_b

        if not self._m2_overflow and not other._m2_overflow:
            delta_hi, delta_lo = dd64_add_dd(mb_hi, mb_lo, -ma_hi, -ma_lo)
            if math.isfinite(delta_hi) and math.isfinite(delta_lo):
                delta = delta_hi + delta_lo
                cross = delta * delta * (n_a * n_b / float(n_tot))
                if math.isfinite(cross):
                    m2_hi, m2_lo = dd64_add_dd(self._m2_hi, self._m2_lo, other._m2_hi, other._m2_lo)
                    m2_hi, m2_lo = dd64_add(m2_hi, m2_lo, cross)
                    if math.isfinite(m2_hi) and math.isfinite(m2_lo):
                        self._m2_hi = m2_hi
                        self._m2_lo = m2_lo
                        self.count = n_tot
                        return

        self._m2_overflow = True
        half_d = 0.5 * mean_b - 0.5 * mean_a
        scale = 4.0 * (n_a * n_b / float(n_tot))
        cross_ov = half_d * half_d * scale
        self._ov_m2 = m2_a + m2_b + cross_ov
        self.count = n_tot

    @property
    def mean_dd(self) -> tuple[float, float]:
        """Return Double-Double ``(hi, lo)`` mean pair preserving 106 bits of precision."""
        if self.count == 0:
            return math.nan, 0.0
        if self._sum_exp is not None:
            m_dd = _expansion_mean_dd(self._sum_exp, self.count)
            if m_dd is not None:
                return m_dd
        return (0.0 if self._ov_mean == 0.0 else self._ov_mean), 0.0

    @property
    def mean(self) -> float:
        hi, lo = self.mean_dd
        if math.isnan(hi):
            return math.nan
        val = hi + lo
        return 0.0 if val == 0.0 else val

    @property
    def sum(self) -> float:
        if self.count == 0:
            return 0.0
        if self._sum_exp is not None:
            try:
                val = math.fsum(self._sum_exp)
            except OverflowError:
                return self._ov_mean * float(self.count)
            return 0.0 if val == 0.0 else val
        return self._ov_mean * float(self.count)

    @property
    def m2(self) -> float:
        if self.count == 0:
            return 0.0
        raw = self._ov_m2 if self._m2_overflow else (self._m2_hi + self._m2_lo)
        return max(0.0, raw)

    @property
    def min(self) -> float:
        return math.nan if self.count == 0 else self._min_val

    @property
    def max(self) -> float:
        return math.nan if self.count == 0 else self._max_val

    @property
    def last(self) -> float:
        return self._last_val

    def variance(self, *, ddof: int = 0) -> float:
        d = _require_strict_int(ddof, "ddof", min_value=0)
        if self.count <= d:
            return 0.0 if self.count > 0 and d == 0 else math.nan
        return max(0.0, self.m2 / float(self.count - d))

    def std(self, *, ddof: int = 0) -> float:
        var = self.variance(ddof=ddof)
        return math.nan if math.isnan(var) else math.sqrt(var)

    def quantile(self, q: float) -> float:
        if self._sketch is None:
            raise RuntimeError("Quantile tracking disabled on this OnlineWelfordFP64 instance")
        return self._sketch.quantile(q)

    def to_dict(self) -> dict[str, Any]:
        if self.count == 0:
            return {
                "count": 0,
                "nonfinite_count": self.nonfinite_count,
                "mean": None,
                "std": None,
                "variance": None,
                "min": None,
                "max": None,
                "last": None,
            }
        out: dict[str, Any] = {
            "count": self.count,
            "nonfinite_count": self.nonfinite_count,
            "mean": self.mean,
            "std": self.std(ddof=0),
            "variance": self.variance(ddof=0),
            "min": self.min,
            "max": self.max,
            "last": self.last,
        }
        if self._sketch is not None:
            out["p50"] = self._sketch.quantile(0.50)
            out["p95"] = self._sketch.quantile(0.95)
            out["p99"] = self._sketch.quantile(0.99)
        return out


# ---------------------------------------------------------------------------
# 1. Hash-Chained Structured JSONL Trace Ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceLedgerConfig:
    """Configuration for ``HashChainedTraceLedger``."""

    run_id: str
    rung: RungId | str = RungId.RUNG1
    mode: TraceMode | DataMode | str = TraceMode.MODE_A_DEV
    slot_id: int = 0
    max_parallel: int = 1
    path: Path | str | None = None
    allowed_root: Path | str | None = None
    ring_buffer_size: int = 1024
    max_bytes_per_file: int = 64 * 1024 * 1024
    max_entries_per_file: int | None = None
    max_rotated_files: int = 8
    fsync_on_write: bool = False
    atomic_write: bool = False
    nonfinite_mode: Literal["tag", "reject"] = "tag"
    redact_secrets_enabled: bool = True
    resume: bool = False
    resume_expected_prev_hash: str | None = None
    resume_expected_start_seq: int | None = None
    schema_version: str = V15_OBSERVABILITY_SCHEMA_VERSION
    deterministic_clock: Callable[[], str] | None = None

    def __post_init__(self) -> None:
        _validate_run_id(self.run_id)
        object.__setattr__(self, "rung", coerce_rung_id(self.rung))
        object.__setattr__(self, "mode", coerce_trace_mode(self.mode))
        sid, mp = validate_slot_policy(self.slot_id, self.max_parallel)
        object.__setattr__(self, "slot_id", sid)
        object.__setattr__(self, "max_parallel", mp)
        _require_strict_int(self.ring_buffer_size, "ring_buffer_size", min_value=1)
        _require_strict_int(self.max_bytes_per_file, "max_bytes_per_file", min_value=512)
        if self.max_entries_per_file is not None:
            _require_strict_int(self.max_entries_per_file, "max_entries_per_file", min_value=1)
        _require_strict_int(self.max_rotated_files, "max_rotated_files", min_value=0)
        _require_strict_bool(self.fsync_on_write, "fsync_on_write")
        _require_strict_bool(self.atomic_write, "atomic_write")
        _require_strict_bool(self.redact_secrets_enabled, "redact_secrets_enabled")
        _require_strict_bool(self.resume, "resume")
        if (self.resume_expected_prev_hash is None) != (self.resume_expected_start_seq is None):
            raise ValueError(
                "resume_expected_prev_hash and resume_expected_start_seq must be set together"
            )
        if self.resume_expected_prev_hash is not None:
            if type(self.resume_expected_prev_hash) is not str or not _HEX64_RE.fullmatch(
                self.resume_expected_prev_hash
            ):
                raise ValueError(
                    "resume_expected_prev_hash must be 64 lowercase hex chars: "
                    f"{self.resume_expected_prev_hash!r}"
                )
            _require_strict_int(
                self.resume_expected_start_seq, "resume_expected_start_seq", min_value=0
            )
        if self.nonfinite_mode not in ("tag", "reject"):
            raise ValueError(
                f"nonfinite_mode must be 'tag' or 'reject', got {self.nonfinite_mode!r}"
            )
        if type(self.schema_version) is not str or not self.schema_version.strip():
            raise ValueError("schema_version must be non-empty str")
        if self.allowed_root is not None:
            checked_root = validate_safe_path(self.allowed_root, allow_directory=True)
            object.__setattr__(self, "allowed_root", checked_root)
        if self.path is not None:
            checked_path = validate_safe_path(
                self.path, allowed_root=self.allowed_root, allow_directory=False
            )
            object.__setattr__(self, "path", checked_path)


@dataclass(frozen=True)
class TraceLedgerVerificationResult:
    """Audit result returned by ``verify_trace_ledger`` and ``verify_rotated_trace_ledgers``."""

    ok: bool
    path: str
    entry_count: int
    first_bad_line: int | None
    reason: str | None
    detail: str | None
    genesis_hash: str
    head_hash: str
    file_sha256: str
    last_valid_seq: int | None


def _compute_entry_hash(prev_hash: str, canonical_payload: str) -> str:
    msg = (prev_hash + "\n" + canonical_payload).encode("utf-8")
    return hashlib.sha256(msg).hexdigest()


def _read_all_regular_nofollow(
    path: Path, *, allowed_root: Path | None = None
) -> tuple[bytes, str]:
    """Open ``path`` once with ``O_NOFOLLOW | O_NONBLOCK`` and return ``(bytes, sha256_hex)``."""
    fd = _open_regular_nofollow(path, os.O_RDONLY, allowed_root=allowed_root)
    try:
        chunks: list[bytes] = []
        hasher = hashlib.sha256()
        while chunk := os.read(fd, 1 << 20):
            hasher.update(chunk)
            chunks.append(chunk)
        return b"".join(chunks), hasher.hexdigest()
    finally:
        os.close(fd)


def _discover_rotated_siblings(
    active_path: Path, allowed_root: Path | None
) -> list[tuple[int, Path]]:
    """Find and security-validate sibling ``{stem}.rotNNNNNN{suffix}`` ledger segments."""
    stem = active_path.stem
    suffix = active_path.suffix
    prefix = f"{stem}.rot"
    found: list[tuple[int, Path]] = []
    with os.scandir(active_path.parent) as it:
        for entry in it:
            name = entry.name
            if not name.startswith(prefix):
                continue
            if suffix and not name.endswith(suffix):
                continue
            base = name[: -len(suffix)] if suffix else name
            tail = base[len(stem) :]
            m = _ROT_FILE_INDEX_RE.fullmatch(tail)
            if m is None:
                continue
            idx = int(m.group(1))
            if idx < 1:
                continue
            checked = validate_safe_path(
                active_path.parent / name, allowed_root=allowed_root, allow_directory=False
            )
            found.append((idx, checked))
    found.sort(key=lambda pair: pair[0])
    return found


def _extract_segment_anchor(path: Path, allowed_root: Path | None) -> tuple[str, int] | None:
    """Read ``(prev_hash, seq)`` from the first line of an evicted-prefix rotated segment."""
    raw, _ = _read_all_regular_nofollow(path, allowed_root=allowed_root)
    if not raw:
        return None
    first_nl = raw.find(b"\n")
    if first_nl < 0:
        raise ValueError(f"Cannot extract anchor from truncated segment {path}")
    first_raw = raw[:first_nl]
    if first_raw.endswith(b"\r"):
        raise ValueError(f"Non-canonical CRLF in rotated segment {path}")
    obj = canonical_json_loads(first_raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid envelope in rotated segment {path}")
    prev_h = obj.get("prev_hash")
    seq_v = obj.get("seq")
    if type(prev_h) is not str or not _HEX64_RE.fullmatch(prev_h):
        raise ValueError(f"Invalid prev_hash in rotated segment {path}: {prev_h!r}")
    if type(seq_v) is not int or seq_v < 0:
        raise ValueError(f"Invalid seq in rotated segment {path}: {seq_v!r}")
    if seq_v == 0 and prev_h != GENESIS_HASH:
        raise ValueError(f"Segment {path} seq=0 must anchor at GENESIS_HASH")
    return prev_h, seq_v


class HashChainedTraceLedger:
    """Append-only cryptographic SHA-256 hash-chained structured JSONL trace ledger."""

    def __init__(self, config: TraceLedgerConfig) -> None:
        if not isinstance(config, TraceLedgerConfig):
            raise TypeError(f"config must be TraceLedgerConfig, got {type(config).__name__}")
        self.config = config
        self._lock = threading.Lock()
        self._ring: deque[dict[str, Any]] = deque(maxlen=config.ring_buffer_size)
        self._seq: int = 0
        self._prev_hash: str = GENESIS_HASH
        self._fd: int | None = None
        self._file_bytes: int = 0
        self._file_entries: int = 0
        self._rotation_index: int = 0
        self._rotated_paths: list[Path] = []
        self._closed: bool = False

        if config.path is not None:
            if not isinstance(config.path, Path):
                raise TypeError(f"config.path must be Path, got {type(config.path).__name__}")
            root = config.allowed_root if isinstance(config.allowed_root, Path) else None
            _ensure_safe_dir(config.path.parent, allowed_root=root)
            if config.resume and os.path.lexists(config.path):
                sibs = _discover_rotated_siblings(config.path, root)
                if config.resume_expected_prev_hash is not None:
                    if config.resume_expected_start_seq is None:
                        raise ValueError(
                            "resume_expected_start_seq must be set when "
                            "resume_expected_prev_hash is set"
                        )
                    ver = verify_trace_ledger(
                        config.path,
                        expected_prev_hash=config.resume_expected_prev_hash,
                        expected_start_seq=config.resume_expected_start_seq,
                        allowed_root=root,
                    )
                    if not ver.ok:
                        raise ValueError(
                            f"Cannot resume corrupted trace ledger {config.path}: "
                            f"line={ver.first_bad_line} reason={ver.reason} ({ver.detail})"
                        )
                    if sibs:
                        self._rotation_index = sibs[-1][0]
                        self._rotated_paths = [p for _, p in sibs]
                    active_entries = ver.entry_count
                elif sibs:
                    min_idx = sibs[0][0]
                    max_idx = sibs[-1][0]
                    expected_indices = list(range(min_idx, max_idx + 1))
                    actual_indices = [idx for idx, _ in sibs]
                    if actual_indices != expected_indices:
                        raise ValueError(
                            f"Cannot resume trace ledger {config.path}: "
                            f"missing rotated segment index (got {actual_indices})"
                        )
                    rot_paths = [p for _, p in sibs]
                    if min_idx == 1:
                        start_hash, start_seq = GENESIS_HASH, 0
                    else:
                        anchor: tuple[str, int] | None = None
                        for seg in (*rot_paths, config.path):
                            anchor = _extract_segment_anchor(seg, root)
                            if anchor is not None:
                                break
                        start_hash, start_seq = anchor if anchor is not None else (GENESIS_HASH, 0)
                    rot_ver = verify_rotated_trace_ledgers(
                        rot_paths,
                        expected_prev_hash=start_hash,
                        expected_start_seq=start_seq,
                        allowed_root=root,
                    )
                    if not rot_ver.ok:
                        raise ValueError(
                            f"Cannot resume corrupted rotated ledger {rot_ver.path}: "
                            f"line={rot_ver.first_bad_line} reason={rot_ver.reason} "
                            f"({rot_ver.detail})"
                        )
                    next_seq = (
                        start_seq if rot_ver.last_valid_seq is None else rot_ver.last_valid_seq + 1
                    )
                    ver = verify_trace_ledger(
                        config.path,
                        expected_prev_hash=rot_ver.head_hash,
                        expected_start_seq=next_seq,
                        allowed_root=root,
                    )
                    if not ver.ok:
                        raise ValueError(
                            f"Cannot resume corrupted trace ledger {config.path}: "
                            f"line={ver.first_bad_line} reason={ver.reason} ({ver.detail})"
                        )
                    self._rotation_index = max_idx
                    self._rotated_paths = rot_paths
                    active_entries = ver.entry_count
                    if ver.last_valid_seq is None and rot_ver.last_valid_seq is not None:
                        ver = TraceLedgerVerificationResult(
                            ok=True,
                            path=ver.path,
                            entry_count=0,
                            first_bad_line=None,
                            reason=None,
                            detail=None,
                            genesis_hash=rot_ver.genesis_hash,
                            head_hash=rot_ver.head_hash,
                            file_sha256=ver.file_sha256,
                            last_valid_seq=rot_ver.last_valid_seq,
                        )
                else:
                    ver = verify_trace_ledger(config.path, allowed_root=root)
                    if not ver.ok:
                        raise ValueError(
                            f"Cannot resume corrupted trace ledger {config.path}: "
                            f"line={ver.first_bad_line} reason={ver.reason} ({ver.detail})"
                        )
                    active_entries = ver.entry_count

                self._prev_hash = ver.head_hash
                self._seq = (
                    (
                        config.resume_expected_start_seq
                        if config.resume_expected_start_seq is not None
                        else 0
                    )
                    if ver.last_valid_seq is None
                    else ver.last_valid_seq + 1
                )
                self._file_entries = active_entries
                self._file_bytes = os.lstat(config.path).st_size
                if not config.atomic_write:
                    self._fd = _open_regular_nofollow(
                        config.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, allowed_root=root
                    )
            else:
                if config.atomic_write:
                    _atomic_write_bytes_nofollow(
                        config.path, b"", allowed_root=root, fsync=config.fsync_on_write
                    )
                else:
                    self._fd = _open_regular_nofollow(
                        config.path,
                        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                        allowed_root=root,
                    )

    def __enter__(self) -> HashChainedTraceLedger:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def head_hash(self) -> str:
        with self._lock:
            return self._prev_hash

    @property
    def rotated_paths(self) -> tuple[Path, ...]:
        with self._lock:
            return tuple(self._rotated_paths)

    @property
    def all_segment_paths(self) -> tuple[Path, ...]:
        with self._lock:
            if self.config.path is None:
                return ()
            if not isinstance(self.config.path, Path):
                raise TypeError(
                    f"self.config.path must be Path, got {type(self.config.path).__name__}"
                )
            return (*self._rotated_paths, self.config.path)

    def ring_snapshot(self, last_n: int | None = None) -> list[dict[str, Any]]:
        """Return isolated deep copies of the most recent entries from the bounded ring buffer."""
        with self._lock:
            items = list(self._ring)
        if last_n is not None:
            n = _require_strict_int(last_n, "last_n", min_value=0)
            sliced = items[-n:] if n > 0 else []
        else:
            sliced = items
        return [_clone_json_value(entry) for entry in sliced]

    def append(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        ts_utc: str | None = None,
    ) -> dict[str, Any]:
        """Append one cryptographically chained structured entry and return an isolated copy."""
        if type(event_type) is not str or not event_type.strip() or len(event_type) > 128:
            raise ValueError(f"event_type must be non-empty str (<=128 chars), got {event_type!r}")
        if not isinstance(payload, Mapping):
            raise TypeError(f"payload must be Mapping, got {type(payload).__name__}")

        if ts_utc is not None:
            if type(ts_utc) is not str or not ts_utc.strip():
                raise ValueError(f"ts_utc must be non-empty ISO-8601 str, got {ts_utc!r}")
            # Validate UTC timestamp string syntax
            parse_utc_ts_ns(ts_utc)
            stamp = ts_utc
        elif self.config.deterministic_clock is not None:
            stamp = self.config.deterministic_clock()
            if type(stamp) is not str or not stamp.strip():
                raise ValueError(
                    f"deterministic_clock must return non-empty ISO-8601 str, got {stamp!r}"
                )
            parse_utc_ts_ns(stamp)
        else:
            stamp = _utc_now_iso()

        cleaned_payload = (
            redact_secrets(payload) if self.config.redact_secrets_enabled else dict(payload)
        )
        sanitized_payload = _sanitize_for_canonical_json(
            cleaned_payload, nonfinite_mode=self.config.nonfinite_mode
        )

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot append to a closed HashChainedTraceLedger")
            seq = self._seq
            prev_hash = self._prev_hash
            payload_obj: dict[str, Any] = {
                "schema_version": self.config.schema_version,
                "seq": seq,
                "ts_utc": stamp,
                "run_id": self.config.run_id,
                "rung": str(self.config.rung),
                "mode": str(self.config.mode),
                "slot_id": self.config.slot_id,
                "max_parallel": self.config.max_parallel,
                "event_type": event_type,
                "prev_hash": prev_hash,
                "payload": sanitized_payload,
            }
            canonical_payload = json.dumps(
                payload_obj,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            entry_hash = _compute_entry_hash(prev_hash, canonical_payload)
            full_obj = {**payload_obj, "entry_hash": entry_hash}
            line_bytes = (
                json.dumps(
                    full_obj,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")

            if self.config.path is not None:
                self._write_line_locked(line_bytes)

            self._seq = seq + 1
            self._prev_hash = entry_hash
            self._ring.append(full_obj)
            return _clone_json_value(full_obj)

    def _needs_rotation_locked(self, incoming_len: int) -> bool:
        if self._file_entries == 0:
            return False
        if self._file_bytes + incoming_len > self.config.max_bytes_per_file:
            return True
        return (
            self.config.max_entries_per_file is not None
            and self._file_entries >= self.config.max_entries_per_file
        )

    def _rotate_locked(self) -> None:
        if not isinstance(self.config.path, Path):
            raise TypeError(f"self.config.path must be Path, got {type(self.config.path).__name__}")
        root = self.config.allowed_root if isinstance(self.config.allowed_root, Path) else None
        next_idx = self._rotation_index + 1
        stem = self.config.path.stem
        suffix = self.config.path.suffix
        rot_name = f"{stem}.rot{next_idx:06d}{suffix}"
        rot_path: Path | None = None
        if self.config.max_rotated_files > 0:
            # Validate target BEFORE closing self._fd or advancing _rotation_index!
            rot_path = validate_safe_path(
                self.config.path.parent / rot_name, allowed_root=root, allow_directory=False
            )

        dfd = _open_parent_dir_fd(self.config.path.parent)
        try:
            if rot_path is not None:
                try:
                    dst_st = os.lstat(rot_path.name, dir_fd=dfd)
                except FileNotFoundError:
                    dst_st = None
                if dst_st is not None:
                    if stat.S_ISLNK(dst_st.st_mode):
                        raise PathSecurityError(f"Symlink rotation target rejected: {rot_path}")
                    if not stat.S_ISREG(dst_st.st_mode):
                        raise PathSecurityError(f"Non-regular rotation target rejected: {rot_path}")
                    if dst_st.st_nlink > 1:
                        raise PathSecurityError(
                            f"Hardlinked rotation target rejected (nlink={dst_st.st_nlink}): "
                            f"{rot_path}"
                        )
                excess = len(self._rotated_paths) + 1 - self.config.max_rotated_files
                for old_p in self._rotated_paths[: max(0, excess)]:
                    validate_safe_path(old_p, allowed_root=root, allow_directory=False)

            had_fd = self._fd is not None
            if self._fd is not None:
                if self.config.fsync_on_write:
                    os.fsync(self._fd)
                os.close(self._fd)
                self._fd = None

            try:
                if rot_path is not None:
                    os.replace(self.config.path.name, rot_path.name, src_dir_fd=dfd, dst_dir_fd=dfd)
                    self._rotation_index = next_idx
                    self._rotated_paths.append(rot_path)
                    while len(self._rotated_paths) > self.config.max_rotated_files:
                        oldest = self._rotated_paths.pop(0)
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(oldest.name, dir_fd=dfd)
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(self.config.path.name, dir_fd=dfd)
                    self._rotation_index = next_idx
            except BaseException:
                if had_fd and not self.config.atomic_write and self._fd is None:
                    with contextlib.suppress(OSError, PathSecurityError):
                        self._fd = _open_regular_nofollow(
                            self.config.path,
                            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                            allowed_root=root,
                        )
                raise

            if self.config.fsync_on_write:
                with contextlib.suppress(OSError):
                    os.fsync(dfd)
        finally:
            os.close(dfd)

        self._file_bytes = 0
        self._file_entries = 0
        if self.config.atomic_write:
            _atomic_write_bytes_nofollow(
                self.config.path, b"", allowed_root=root, fsync=self.config.fsync_on_write
            )
        else:
            self._fd = _open_regular_nofollow(
                self.config.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, allowed_root=root
            )

    def _write_line_locked(self, line_bytes: bytes) -> None:
        if not isinstance(self.config.path, Path):
            raise TypeError(f"self.config.path must be Path, got {type(self.config.path).__name__}")
        root = self.config.allowed_root if isinstance(self.config.allowed_root, Path) else None
        if self._needs_rotation_locked(len(line_bytes)):
            self._rotate_locked()

        if self.config.atomic_write:
            existing = b""
            if os.path.lexists(self.config.path):
                rfd = _open_regular_nofollow(self.config.path, os.O_RDONLY, allowed_root=root)
                try:
                    chunks: list[bytes] = []
                    while chunk := os.read(rfd, 1 << 20):
                        chunks.append(chunk)
                    existing = b"".join(chunks)
                finally:
                    os.close(rfd)
            _atomic_write_bytes_nofollow(
                self.config.path,
                existing + line_bytes,
                allowed_root=root,
                fsync=self.config.fsync_on_write,
            )
        else:
            if self._fd is None:
                raise RuntimeError(
                    f"Trace ledger file descriptor is unavailable for {self.config.path} "
                    "(previous rotation and reopen both failed)"
                )
            view = memoryview(line_bytes)
            written = 0
            while written < len(view):
                n = os.write(self._fd, view[written:])
                if n <= 0:
                    raise OSError(f"Short write to ledger {self.config.path}")
                written += n
            if self.config.fsync_on_write:
                os.fsync(self._fd)
        self._file_bytes += len(line_bytes)
        self._file_entries += 1

    def flush(self, *, fsync: bool = False) -> None:
        """Flush (and optionally ``fsync``) the underlying ledger file descriptor."""
        with self._lock:
            if self._fd is not None and fsync:
                os.fsync(self._fd)

    def close(self) -> None:
        """Close the underlying file descriptor safely (idempotent)."""
        with self._lock:
            if self._fd is not None:
                with contextlib.suppress(OSError):
                    if self.config.fsync_on_write:
                        os.fsync(self._fd)
                os.close(self._fd)
                self._fd = None
            self._closed = True


def _fail_verification(
    path_str: str,
    entry_count: int,
    line_no: int,
    reason: str,
    detail: str,
    genesis_hash: str,
    head_hash: str,
    file_sha256: str,
    last_valid_seq: int | None,
) -> TraceLedgerVerificationResult:
    return TraceLedgerVerificationResult(
        ok=False,
        path=path_str,
        entry_count=entry_count,
        first_bad_line=line_no,
        reason=reason,
        detail=detail,
        genesis_hash=genesis_hash,
        head_hash=head_hash,
        file_sha256=file_sha256,
        last_valid_seq=last_valid_seq,
    )


def _verify_trace_ledger_bytes(
    raw_bytes: bytes,
    file_digest: str,
    path_str: str,
    *,
    expected_prev_hash: str = GENESIS_HASH,
    expected_start_seq: int = 0,
    collect_envelopes: bool = False,
) -> tuple[TraceLedgerVerificationResult, list[dict[str, Any]]]:
    """Verify hash-chain integrity strictly from an in-memory buffer read via a single open."""
    exp_seq = _require_strict_int(expected_start_seq, "expected_start_seq", min_value=0)
    envelopes: list[dict[str, Any]] = []
    if not raw_bytes:
        return (
            TraceLedgerVerificationResult(
                ok=True,
                path=path_str,
                entry_count=0,
                first_bad_line=None,
                reason=None,
                detail=None,
                genesis_hash=expected_prev_hash,
                head_hash=expected_prev_hash,
                file_sha256=file_digest,
                last_valid_seq=None,
            ),
            envelopes,
        )

    lines = raw_bytes.splitlines(keepends=True)
    prev_hash = expected_prev_hash
    valid_count = 0
    last_valid_seq: int | None = None

    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line.endswith(b"\n"):
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "TRUNCATED_LINE_MISSING_NEWLINE",
                    "Line lacks terminating LF newline (likely truncated tail)",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )
        if raw_line.endswith(b"\r\n"):
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "NON_CANONICAL_ENCODING",
                    "CRLF line ending is not canonical LF JSONL",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )
        try:
            line_str = raw_line[:-1].decode("utf-8")
        except UnicodeDecodeError as exc:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "INVALID_UTF8",
                    str(exc),
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )
        if not line_str:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "MALFORMED_JSON",
                    "Blank line inside hash-chained ledger",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )
        try:
            obj = canonical_json_loads(line_str)
        except NonFiniteJsonError as exc:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "NONFINITE_JSON_CONSTANT",
                    str(exc),
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )
        except ValueError as exc:
            reason = "DUPLICATE_JSON_KEY" if "Duplicate JSON" in str(exc) else "MALFORMED_JSON"
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    reason,
                    str(exc),
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )
        if not isinstance(obj, dict) or set(obj.keys()) != _ENVELOPE_FULL_KEYS:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "INVALID_ENVELOPE_SCHEMA",
                    f"Unexpected envelope keys at line {line_no}",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )

        # Metadata checks
        try:
            _validate_run_id(obj["run_id"])
            coerce_rung_id(obj["rung"])
            if obj["mode"] not in (TraceMode.MODE_A_DEV.value, TraceMode.MODE_B_SEALED.value):
                raise ValueError(f"Invalid mode {obj['mode']!r}")
            validate_slot_policy(obj["slot_id"], obj["max_parallel"])
            if type(obj["schema_version"]) is not str or not obj["schema_version"]:
                raise ValueError("Invalid schema_version")
            if type(obj["event_type"]) is not str or not obj["event_type"]:
                raise ValueError("Invalid event_type")
            if type(obj["ts_utc"]) is not str or not obj["ts_utc"]:
                raise ValueError("Invalid ts_utc")
            parse_utc_ts_ns(obj["ts_utc"])
            if not isinstance(obj["payload"], dict):
                raise ValueError("payload must be JSON object")
            if type(obj["prev_hash"]) is not str or not _HEX64_RE.fullmatch(obj["prev_hash"]):
                raise ValueError("Invalid prev_hash format")
            if type(obj["entry_hash"]) is not str or not _HEX64_RE.fullmatch(obj["entry_hash"]):
                raise ValueError("Invalid entry_hash format")
        except (TypeError, ValueError) as exc:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "INVALID_METADATA",
                    str(exc),
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )

        seq_val = obj["seq"]
        if type(seq_val) is not int or seq_val != exp_seq:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "SEQ_DISCONTINUITY",
                    f"Expected seq={exp_seq}, got {seq_val!r}",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )
        if obj["prev_hash"] != prev_hash:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "PREV_HASH_MISMATCH",
                    f"Expected prev_hash={prev_hash}, got {obj['prev_hash']}",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )

        payload_obj = {k: obj[k] for k in _ENVELOPE_PAYLOAD_KEYS}
        canonical_payload = json.dumps(
            payload_obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        expected_entry_hash = _compute_entry_hash(prev_hash, canonical_payload)
        if obj["entry_hash"] != expected_entry_hash:
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "ENTRY_HASH_MISMATCH",
                    f"Expected entry_hash={expected_entry_hash}, got {obj['entry_hash']}",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )

        expected_canonical_line = json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        if line_str != expected_canonical_line or _contains_neg_zero(obj):
            return (
                _fail_verification(
                    path_str,
                    valid_count,
                    line_no,
                    "NON_CANONICAL_ENCODING",
                    "Line bytes differ from canonical compact sorted ASCII JSON (or contain -0.0)",
                    expected_prev_hash,
                    prev_hash,
                    file_digest,
                    last_valid_seq,
                ),
                [],
            )

        prev_hash = expected_entry_hash
        last_valid_seq = seq_val
        exp_seq += 1
        valid_count += 1
        if collect_envelopes:
            envelopes.append(obj)

    return (
        TraceLedgerVerificationResult(
            ok=True,
            path=path_str,
            entry_count=valid_count,
            first_bad_line=None,
            reason=None,
            detail=None,
            genesis_hash=expected_prev_hash,
            head_hash=prev_hash,
            file_sha256=file_digest,
            last_valid_seq=last_valid_seq,
        ),
        envelopes,
    )


def verify_trace_ledger(
    path: str | os.PathLike[str],
    *,
    expected_prev_hash: str = GENESIS_HASH,
    expected_start_seq: int = 0,
    allowed_root: str | os.PathLike[str] | None = None,
) -> TraceLedgerVerificationResult:
    """Verify cryptographic SHA-256 chain, strict JSON, canonical encoding, and tail integrity."""
    if not _HEX64_RE.fullmatch(expected_prev_hash):
        raise ValueError(
            f"expected_prev_hash must be 64 lowercase hex chars: {expected_prev_hash!r}"
        )
    exp_seq = _require_strict_int(expected_start_seq, "expected_start_seq", min_value=0)
    root = (
        validate_safe_path(allowed_root, allow_directory=True) if allowed_root is not None else None
    )
    checked = validate_safe_path(path, allowed_root=root, allow_directory=False)
    raw_bytes, file_digest = _read_all_regular_nofollow(checked, allowed_root=root)
    res, _ = _verify_trace_ledger_bytes(
        raw_bytes,
        file_digest,
        str(checked),
        expected_prev_hash=expected_prev_hash,
        expected_start_seq=exp_seq,
        collect_envelopes=False,
    )
    return res


def verify_rotated_trace_ledgers(
    paths: Sequence[str | os.PathLike[str]],
    *,
    expected_prev_hash: str = GENESIS_HASH,
    expected_start_seq: int = 0,
    allowed_root: str | os.PathLike[str] | None = None,
) -> TraceLedgerVerificationResult:
    """Verify chain continuity across an ordered list of rotated ledger segment files."""
    if not paths:
        raise ValueError("paths must be non-empty")
    cur_hash = expected_prev_hash
    cur_seq = _require_strict_int(expected_start_seq, "expected_start_seq", min_value=0)
    total_entries = 0
    last_valid_seq: int | None = None
    comb_hasher = hashlib.sha256()

    for p in paths:
        res = verify_trace_ledger(
            p,
            expected_prev_hash=cur_hash,
            expected_start_seq=cur_seq,
            allowed_root=allowed_root,
        )
        comb_hasher.update(res.file_sha256.encode("ascii"))
        if not res.ok:
            return TraceLedgerVerificationResult(
                ok=False,
                path=res.path,
                entry_count=total_entries + res.entry_count,
                first_bad_line=res.first_bad_line,
                reason=res.reason,
                detail=res.detail,
                genesis_hash=expected_prev_hash,
                head_hash=res.head_hash,
                file_sha256=comb_hasher.hexdigest(),
                last_valid_seq=(
                    res.last_valid_seq if res.last_valid_seq is not None else last_valid_seq
                ),
            )
        cur_hash = res.head_hash
        total_entries += res.entry_count
        if res.last_valid_seq is not None:
            last_valid_seq = res.last_valid_seq
            cur_seq = res.last_valid_seq + 1

    return TraceLedgerVerificationResult(
        ok=True,
        path=str(paths[-1]),
        entry_count=total_entries,
        first_bad_line=None,
        reason=None,
        detail=None,
        genesis_hash=expected_prev_hash,
        head_hash=cur_hash,
        file_sha256=comb_hasher.hexdigest(),
        last_valid_seq=last_valid_seq,
    )


# ---------------------------------------------------------------------------
# 4. Automatic Root-Cause Circuit-Breaker (placed before observers for typing)
# ---------------------------------------------------------------------------


def _tensor_raw_bytes_capped(cpu_t: Tensor, max_bytes: int) -> tuple[bytes, int]:
    """Extract up to ``max_bytes`` raw bytes from a contiguous CPU tensor of ANY dtype."""
    total_bytes = int(cpu_t.nbytes)
    if total_bytes == 0 or max_bytes <= 0:
        return b"", total_bytes
    cap = min(total_bytes, max_bytes)
    try:
        u8 = cpu_t.reshape(-1).view(torch.uint8)
        return u8[:cap].numpy().tobytes(), total_bytes
    except (RuntimeError, TypeError):
        storage = cpu_t.untyped_storage()
        offset_b = int(cpu_t.storage_offset()) * int(cpu_t.element_size())
        return bytes(storage)[offset_b : offset_b + cap], total_bytes


def _hash_tensor_forensic(
    hasher: Any, name: str, tensor: Tensor, max_bytes: int
) -> tuple[bool, bool]:
    """Feed ``tensor`` metadata & raw bytes into ``hasher`` safely for sparse/FP8/FP4/complex.

    Returns ``(checked_finiteness, has_nonfinite)``.
    """
    det = tensor.detach().to(device="cpu")
    if det.is_sparse:
        coal = det.coalesce()
        idx_t = coal.indices().contiguous()
        val_t = coal.values().contiguous()
        checked_fin = val_t.dtype in _SAFE_ISFINITE_DTYPES or val_t.dtype in (
            torch.complex64,
            torch.complex128,
        )
        has_nf = bool(
            checked_fin and val_t.numel() > 0 and not bool(torch.isfinite(val_t).all().item())
        )
        raw_i, len_i = _tensor_raw_bytes_capped(idx_t, max_bytes)
        raw_v, len_v = _tensor_raw_bytes_capped(val_t, max_bytes)
        meta = (
            f"sparse|{name}|{tensor.dtype}|{tuple(tensor.shape)}|nnz={coal._nnz()}|{len_i}|{len_v}|"
        ).encode()
        hasher.update(meta)
        hasher.update(raw_i)
        hasher.update(raw_v)
        return checked_fin, has_nf

    cpu_t = det.contiguous()
    checked_fin = cpu_t.dtype in _SAFE_ISFINITE_DTYPES or cpu_t.dtype in (
        torch.complex64,
        torch.complex128,
    )
    has_nf = bool(
        checked_fin and cpu_t.numel() > 0 and not bool(torch.isfinite(cpu_t).all().item())
    )
    raw, total_len = _tensor_raw_bytes_capped(cpu_t, max_bytes)
    meta = f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|{total_len}|".encode()
    hasher.update(meta)
    hasher.update(raw)
    return checked_fin, has_nf


def compute_param_grad_digest(
    module: nn.Module | None,
    *,
    max_bytes_per_tensor: int = 1 << 20,
) -> dict[str, Any]:
    """Compute a deterministic SHA-256 forensic digest of a module's parameters and grads."""
    if module is None:
        return {"present": False, "param_sha256": None, "grad_sha256": None, "num_params": 0}
    p_hasher = hashlib.sha256()
    g_hasher = hashlib.sha256()
    n_params = 0
    n_grads = 0
    nonfinite_params: list[str] = []
    nonfinite_grads: list[str] = []
    dtype_violations: list[str] = []

    with torch.no_grad():
        for name, param in sorted(module.named_parameters(), key=lambda kv: kv[0]):
            n_params += 1
            if param.dtype != torch.float32:
                dtype_violations.append(f"param:{name}={param.dtype}")
            _, p_nf = _hash_tensor_forensic(p_hasher, name, param, max_bytes_per_tensor)
            if p_nf:
                nonfinite_params.append(name)

            if param.grad is not None:
                n_grads += 1
                if param.grad.dtype != torch.float32:
                    dtype_violations.append(f"grad:{name}={param.grad.dtype}")
                _, g_nf = _hash_tensor_forensic(g_hasher, name, param.grad, max_bytes_per_tensor)
                if g_nf:
                    nonfinite_grads.append(name)

        for bname, buf in sorted(module.named_buffers(), key=lambda kv: kv[0]):
            if (
                buf.is_complex()
                or buf.dtype in _FORBIDDEN_FLOAT_DTYPES
                or (buf.is_floating_point() and buf.dtype not in (torch.float32, torch.float64))
            ):
                dtype_violations.append(f"buffer:{bname}={buf.dtype}")

    return {
        "present": True,
        "num_params": n_params,
        "num_grads": n_grads,
        "param_sha256": p_hasher.hexdigest(),
        "grad_sha256": g_hasher.hexdigest() if n_grads > 0 else None,
        "nonfinite_params": nonfinite_params,
        "nonfinite_grads": nonfinite_grads,
        "dtype_violations": dtype_violations,
        "truncated_bytes_cap": max_bytes_per_tensor,
    }


@dataclass(frozen=True)
class CircuitBreakerConfig:
    """Configuration for ``AnomalyCircuitBreaker``."""

    strict_raise: bool = True
    snapshot_dir: Path | str | None = None
    allowed_root: Path | str | None = None
    snapshot_ring_depth: int = 32
    fsync_snapshots: bool = True
    run_id: str = "default-run"
    rung: RungId | str = RungId.RUNG1
    mode: TraceMode | DataMode | str = TraceMode.MODE_A_DEV
    slot_id: int = 0
    max_parallel: int = 1
    seed: int | None = None
    grad_explosion_threshold: float = 1e4
    silent_vanishing_threshold: float = 1e-12
    silent_vanishing_patience: int = 16
    so2_ortho_tol: float = 1e-4
    so2_det_tol: float = 1e-4
    calql_safety_tol: float = 0.0
    max_events_retained: int = 256
    deterministic_clock: Callable[[], str] | None = None

    def __post_init__(self) -> None:
        _require_strict_bool(self.strict_raise, "strict_raise")
        _require_strict_int(self.snapshot_ring_depth, "snapshot_ring_depth", min_value=0)
        _require_strict_bool(self.fsync_snapshots, "fsync_snapshots")
        _validate_run_id(self.run_id)
        object.__setattr__(self, "rung", coerce_rung_id(self.rung))
        object.__setattr__(self, "mode", coerce_trace_mode(self.mode))
        sid, mp = validate_slot_policy(self.slot_id, self.max_parallel)
        object.__setattr__(self, "slot_id", sid)
        object.__setattr__(self, "max_parallel", mp)
        if self.seed is not None:
            _require_strict_int(self.seed, "seed")
        _require_strict_float(
            self.grad_explosion_threshold, "grad_explosion_threshold", min_value=0.0
        )
        _require_strict_float(
            self.silent_vanishing_threshold, "silent_vanishing_threshold", min_value=0.0
        )
        _require_strict_int(
            self.silent_vanishing_patience, "silent_vanishing_patience", min_value=1
        )
        _require_strict_float(self.so2_ortho_tol, "so2_ortho_tol", min_value=0.0)
        _require_strict_float(self.so2_det_tol, "so2_det_tol", min_value=0.0)
        _require_strict_float(self.calql_safety_tol, "calql_safety_tol", min_value=0.0)
        _require_strict_int(self.max_events_retained, "max_events_retained", min_value=1)
        if self.allowed_root is not None:
            object.__setattr__(
                self,
                "allowed_root",
                validate_safe_path(self.allowed_root, allow_directory=True),
            )
        if self.snapshot_dir is not None:
            object.__setattr__(
                self,
                "snapshot_dir",
                validate_safe_path(
                    self.snapshot_dir, allowed_root=self.allowed_root, allow_directory=True
                ),
            )


@dataclass(frozen=True)
class CircuitBreakerEvent:
    """Immutable structured event emitted when ``AnomalyCircuitBreaker`` trips."""

    trigger_code: TriggerCode
    offending_module: str
    step: int
    reason: str
    family: str | None
    fm8_bucket: int | None
    seed: int | None
    slot_id: int
    chain_hash: str
    snapshot_sha256: str
    snapshot_path: str | None
    snapshot: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "snapshot", _freeze_json_value(self.snapshot))

    def snapshot_dict(self) -> dict[str, Any]:
        """Return a fresh mutable plain-dict copy of ``snapshot``."""
        return _unfreeze_json_value(self.snapshot)


class AnomalyCircuitBreaker:
    """Automatic root-cause circuit-breaker producing tamper-evident forensic snapshots."""

    def __init__(
        self,
        config: CircuitBreakerConfig | None = None,
        *,
        ledger: HashChainedTraceLedger | None = None,
    ) -> None:
        self.config = config if config is not None else CircuitBreakerConfig()
        self._ledger = ledger
        self._lock = threading.Lock()
        self._events: deque[CircuitBreakerEvent] = deque(maxlen=self.config.max_events_retained)
        self._event_seq: int = 0
        self._counts: dict[str, int] = {code.value: 0 for code in TriggerCode}

    @property
    def events(self) -> tuple[CircuitBreakerEvent, ...]:
        with self._lock:
            return tuple(self._events)

    @property
    def trigger_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    @property
    def tripped(self) -> bool:
        with self._lock:
            return self._event_seq > 0

    def trip(
        self,
        *,
        trigger_code: TriggerCode | str,
        offending_module: str,
        step: int,
        reason: str,
        family: str | None = None,
        fm8_bucket: int | None = None,
        seed: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        module: nn.Module | None = None,
        device: torch.device | None = None,
        strict_raise: bool | None = None,
        sub_code: str | None = None,
    ) -> CircuitBreakerEvent:
        """Record a forensic snapshot for ``trigger_code`` and optionally raise fail-closed."""
        code = (
            trigger_code
            if isinstance(trigger_code, TriggerCode)
            else TriggerCode(str(trigger_code))
        )
        if type(offending_module) is not str or not offending_module.strip():
            raise ValueError("offending_module must be non-empty str")
        step_i = _require_strict_int(step, "step", min_value=0)
        if type(reason) is not str or not reason.strip():
            raise ValueError("reason must be non-empty str")

        fam_checked: str | None = None
        if family is not None:
            assert_canonical_family_id(family)
            fam_checked = family

        fm8_checked: int | None = None
        if fm8_bucket is not None:
            fm8_checked = validate_fm8_bucket(fm8_bucket)

        eff_seed = self.config.seed if seed is None else _require_strict_int(seed, "seed")
        eff_raise = (
            self.config.strict_raise
            if strict_raise is None
            else _require_strict_bool(strict_raise, "strict_raise")
        )

        if self.config.deterministic_clock is not None:
            ts_utc = self.config.deterministic_clock()
            if type(ts_utc) is not str or not ts_utc.strip():
                raise ValueError(
                    f"deterministic_clock must return non-empty ISO-8601 str, got {ts_utc!r}"
                )
            parse_utc_ts_ns(ts_utc)
        else:
            ts_utc = _utc_now_iso()
        policy_dump = snapshot_precision_policy_1934(device=device)
        pg_digest = compute_param_grad_digest(module)
        redacted_metrics = (
            _format_subfp32_diag(redact_secrets(dict(metrics))) if metrics is not None else {}
        )

        recent_ring: list[dict[str, Any]] = []
        prev_chain_hash = GENESIS_HASH
        if self._ledger is not None:
            prev_chain_hash = self._ledger.head_hash
            raw_ring = self._ledger.ring_snapshot(self.config.snapshot_ring_depth)
            redacted_ring = [redact_secrets(entry) for entry in raw_ring]
            if self._ledger.config.nonfinite_mode == "tag":
                # Already canonically IEEE-tagged; skip re-sanitizing to avoid double-escaping.
                recent_ring = redacted_ring
            else:
                # nonfinite_mode="reject" stores literal "__IEEE_FP_*" strings unescaped;
                # escape them so they cannot collide with tagged real NaN/Inf in this snapshot.
                recent_ring = _sanitize_for_canonical_json(redacted_ring, nonfinite_mode="tag")

        with self._lock:
            self._event_seq += 1
            ev_seq = self._event_seq
            self._counts[code.value] += 1

        chain_hash = prev_chain_hash
        if self._ledger is not None:
            ledger_metrics = (
                _sanitize_for_canonical_json(redacted_metrics, nonfinite_mode="tag")
                if self._ledger.config.nonfinite_mode == "reject"
                else redacted_metrics
            )
            entry = self._ledger.append(
                event_type="circuit_breaker",
                payload={
                    "trigger_code": code.value,
                    "sub_code": sub_code,
                    "offending_module": offending_module,
                    "step": step_i,
                    "family": fam_checked,
                    "fm8_bucket": fm8_checked,
                    "seed": eff_seed,
                    "reason": _redact_string_value(reason),
                    "metrics": ledger_metrics,
                    "param_grad_digest": pg_digest,
                },
                ts_utc=ts_utc,
            )
            chain_hash = entry["entry_hash"]

        snapshot_body_no_ring: dict[str, Any] = {
            "schema_version": V15_OBSERVABILITY_SCHEMA_VERSION,
            "event_seq": ev_seq,
            "ts_utc": ts_utc,
            "run_id": self.config.run_id,
            "rung": str(self.config.rung),
            "mode": str(self.config.mode),
            "slot_id": self.config.slot_id,
            "max_parallel": self.config.max_parallel,
            "trigger_code": code.value,
            "sub_code": sub_code,
            "offending_module": offending_module,
            "step": step_i,
            "family": fam_checked,
            "fm8_bucket": fm8_checked,
            "seed": eff_seed,
            "reason": _redact_string_value(reason),
            "metrics": redacted_metrics,
            "param_grad_digest": pg_digest,
            "precision_policy_1934": policy_dump,
            "prev_chain_hash": prev_chain_hash,
            "chain_hash": chain_hash,
        }
        sanitized_body = _sanitize_for_canonical_json(
            redact_secrets(snapshot_body_no_ring), nonfinite_mode="tag"
        )
        sanitized_body["recent_ring_summaries"] = recent_ring
        canonical_body = json.dumps(
            sanitized_body,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        snap_sha = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
        full_snapshot = {**canonical_json_loads(canonical_body), "snapshot_sha256": snap_sha}

        snap_path_str: str | None = None
        if self.config.snapshot_dir is not None:
            if not isinstance(self.config.snapshot_dir, Path):
                raise TypeError(
                    f"snapshot_dir must be Path, got {type(self.config.snapshot_dir).__name__}"
                )
            root = self.config.allowed_root if isinstance(self.config.allowed_root, Path) else None
            fname = (
                f"forensic_{code.value}_step{step_i:08d}"
                f"_slot{self.config.slot_id}_{ev_seq:04d}.json"
            )
            snap_path = self.config.snapshot_dir / fname
            snap_bytes = (
                json.dumps(
                    full_snapshot,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            _atomic_write_bytes_nofollow(
                snap_path,
                snap_bytes,
                allowed_root=root,
                fsync=self.config.fsync_snapshots,
            )
            snap_path_str = str(snap_path)

        event = CircuitBreakerEvent(
            trigger_code=code,
            offending_module=offending_module,
            step=step_i,
            reason=_redact_string_value(reason),
            family=fam_checked,
            fm8_bucket=fm8_checked,
            seed=eff_seed,
            slot_id=self.config.slot_id,
            chain_hash=chain_hash,
            snapshot_sha256=snap_sha,
            snapshot_path=snap_path_str,
            snapshot=full_snapshot,
        )
        with self._lock:
            self._events.append(event)

        if eff_raise:
            if code == TriggerCode.MODE_B_LEAK:
                raise ModeBLeakBreakerError(event)
            if code == TriggerCode.PRECISION_BREACH_1934:
                raise PrecisionBreachBreakerError(event)
            raise CircuitBreakerTrippedError(event)
        return event


def verify_forensic_snapshot(
    path: str | os.PathLike[str],
    *,
    allowed_root: str | os.PathLike[str] | None = None,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Verify strict JSON & SHA-256 integrity of a saved forensic snapshot JSON file."""
    root = (
        validate_safe_path(allowed_root, allow_directory=True) if allowed_root is not None else None
    )
    checked = validate_safe_path(path, allowed_root=root, allow_directory=False)
    fd = _open_regular_nofollow(checked, os.O_RDONLY, allowed_root=root)
    try:
        chunks: list[bytes] = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    if not raw.endswith(b"\n"):
        return False, "TRUNCATED_SNAPSHOT_MISSING_NEWLINE", None
    if raw.endswith(b"\r\n"):
        return False, "NON_CANONICAL_ENCODING", None
    try:
        line_str = raw[:-1].decode("utf-8")
        obj = canonical_json_loads(line_str)
    except (UnicodeDecodeError, ValueError, NonFiniteJsonError) as exc:
        return False, f"INVALID_JSON:{exc}", None
    if not isinstance(obj, dict) or "snapshot_sha256" not in obj:
        return False, "MISSING_SNAPSHOT_SHA256", None
    claimed = obj["snapshot_sha256"]
    if type(claimed) is not str or not _HEX64_RE.fullmatch(claimed):
        return False, "MALFORMED_SNAPSHOT_SHA256", None
    body = {k: v for k, v in obj.items() if k != "snapshot_sha256"}
    canonical_body = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    expected = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
    if claimed != expected:
        return False, "SNAPSHOT_SHA256_MISMATCH", None
    expected_canonical_line = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    if line_str != expected_canonical_line or _contains_neg_zero(obj):
        return False, "NON_CANONICAL_ENCODING", None
    return True, None, obj


# ---------------------------------------------------------------------------
# 3. Ultra-Granular Observers (5-Family, Data, Uncertainty, RL, Hardware)
# ---------------------------------------------------------------------------


class GradientWeightObserver:
    """Tracks per-module & per-family (``F1``-``F5``) parameter, gradient, update & dead stats."""

    def __init__(
        self,
        *,
        default_family: str = "F1",
        param_family_map: Mapping[str, str] | None = None,
        eps: float = 1e-12,
        dead_activation_eps: float = 1e-7,
        track_update_ratio: bool = True,
        grad_explosion_threshold: float = 1e4,
        vanishing_grad_threshold: float = 1e-12,
        vanishing_patience: int = 16,
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        assert_canonical_family_id(default_family)
        self.default_family = default_family
        self.param_family_map: dict[str, str] = {}
        if param_family_map is not None:
            for k, fam in param_family_map.items():
                assert_canonical_family_id(fam)
                self.param_family_map[str(k)] = fam
        self.eps = _require_strict_float(eps, "eps", min_value=1e-30)
        self.dead_activation_eps = _require_strict_float(
            dead_activation_eps, "dead_activation_eps", min_value=0.0
        )
        self.track_update_ratio = _require_strict_bool(track_update_ratio, "track_update_ratio")
        self.grad_explosion_threshold = _require_strict_float(
            grad_explosion_threshold, "grad_explosion_threshold", min_value=0.0
        )
        self.vanishing_grad_threshold = _require_strict_float(
            vanishing_grad_threshold, "vanishing_grad_threshold", min_value=0.0
        )
        self.vanishing_patience = _require_strict_int(
            vanishing_patience, "vanishing_patience", min_value=1
        )
        self._sorted_family_prefixes: tuple[tuple[str, str], ...] = tuple(
            sorted(self.param_family_map.items(), key=lambda kv: (-len(kv[0]), kv[0]))
        )
        self._breaker = breaker
        self._prev_params: dict[str, Tensor] = {}
        self._vanishing_streak: dict[str, int] = {}

    def _resolve_family(self, param_name: str) -> str:
        if param_name in self.param_family_map:
            return self.param_family_map[param_name]
        for prefix, fam in self._sorted_family_prefixes:
            if param_name.startswith(prefix + "."):
                return fam
        return self.default_family

    def snapshot_weights(self, module: nn.Module) -> None:
        """Capture pure-``FP32`` parameter copies for exact ``||d_theta||_2`` calculation."""
        assert_module_params_fp32(module, check_grads=False)
        with torch.no_grad():
            self._prev_params = {name: p.detach().clone() for name, p in module.named_parameters()}

    def observe(
        self,
        module: nn.Module,
        *,
        step: int,
        activations: Mapping[str, Tensor] | None = None,
        max_grad_norm: float | None = None,
        pre_clip_grad_norm: float | None = None,
        check_runtime_1934: bool = True,
    ) -> dict[str, Any]:
        """Compute exact upward-``FP64`` gradient, weight, update, and activation dynamics."""
        step_i = _require_strict_int(step, "step", min_value=0)
        mgn_val: float | None = (
            _require_strict_float(max_grad_norm, "max_grad_norm", min_value=0.0)
            if max_grad_norm is not None
            else None
        )
        pre_clip_val: float | None = (
            _require_strict_float(pre_clip_grad_norm, "pre_clip_grad_norm", allow_nonfinite=True)
            if pre_clip_grad_norm is not None
            else None
        )
        if activations is not None:
            for a_name, act in activations.items():
                assert_tensor_fp32(act, f"activation:{a_name}", allow_fp64=True)
        if check_runtime_1934:
            first_p = next(module.parameters(), None)
            first_b = next(module.buffers(), None) if first_p is None else None
            rt_dev = (
                first_p.device
                if first_p is not None
                else (first_b.device if first_b is not None else None)
            )
            try:
                assert_strict_ieee_fp32_runtime(rt_dev)
                assert_module_params_fp32(module, check_grads=True)
            except PrecisionBreach1934Error as exc:
                if self._breaker is not None:
                    self._breaker.trip(
                        trigger_code=TriggerCode.PRECISION_BREACH_1934,
                        offending_module=type(module).__name__,
                        step=step_i,
                        reason=str(exc),
                        family=self.default_family,
                        module=module,
                        device=rt_dev,
                    )
                    return {
                        "step": step_i,
                        "precision_breach_1934": True,
                        "reason": str(exc),
                        "global": {"numel": 0, "nonfinite_hits": []},
                        "per_family": {},
                        "per_param": {},
                        "dead_activations": {},
                    }
                raise

        per_param: dict[str, dict[str, Any]] = {}
        fam_p_sq: dict[str, float] = {f: 0.0 for f in CANONICAL_FIVE_FAMILIES}
        fam_g_sq: dict[str, float] = {f: 0.0 for f in CANONICAL_FIVE_FAMILIES}
        fam_d_sq: dict[str, float] = {f: 0.0 for f in CANONICAL_FIVE_FAMILIES}
        fam_prev_sq: dict[str, float] = {f: 0.0 for f in CANONICAL_FIVE_FAMILIES}
        fam_numel: dict[str, int] = {f: 0 for f in CANONICAL_FIVE_FAMILIES}
        fam_p_fin: dict[str, int] = {f: 0 for f in CANONICAL_FIVE_FAMILIES}
        fam_g_numel: dict[str, int] = {f: 0 for f in CANONICAL_FIVE_FAMILIES}
        fam_g_fin: dict[str, int] = {f: 0 for f in CANONICAL_FIVE_FAMILIES}
        fam_p_zero: dict[str, int] = {f: 0 for f in CANONICAL_FIVE_FAMILIES}
        fam_g_zero: dict[str, int] = {f: 0 for f in CANONICAL_FIVE_FAMILIES}
        fam_has_update: dict[str, bool] = {f: False for f in CANONICAL_FIVE_FAMILIES}

        nonfinite_hits: list[str] = []
        exploding_hits: list[tuple[str, str, float]] = []
        vanishing_hits: list[tuple[str, str, float]] = []

        # Batch all GPU scalar reductions into ONE single D2H transfer per device
        # (eliminates ~3,000+ sequential `.item()` CUDA pipeline stalls per observe() call
        # while staying 0-ULP bit-identical to scalar `.item()` reductions!).
        param_entries: list[
            tuple[str, nn.Parameter, str, int, int, int, int, int, int, int, int]
        ] = []
        gpu_slots: dict[torch.device, list[Tensor]] = {}

        def _alloc_slot(t_scalar: Tensor) -> tuple[torch.device, int]:
            dev_k = t_scalar.device
            buf = gpu_slots.setdefault(dev_k, [])
            idx_s = len(buf)
            buf.append(t_scalar.reshape(()).to(dtype=torch.float64))
            return dev_k, idx_s

        slot_refs: list[dict[str, tuple[torch.device, int] | None]] = []
        with torch.no_grad():
            for name, param in module.named_parameters():
                fam = self._resolve_family(name)
                n_el = param.numel()
                p_vals, p_imp_zero = _dense_values_and_implicit_zeros(param)
                p_vals64 = p_vals.to(dtype=torch.float64)
                p_v_el = p_vals64.numel()
                refs: dict[str, tuple[torch.device, int] | None] = {
                    "p_fin": _alloc_slot(torch.isfinite(p_vals64).sum()) if n_el > 0 else None,
                    "p_zero": _alloc_slot((p_vals64 == 0.0).sum()) if n_el > 0 else None,
                    "p_sq": _alloc_slot(torch.sum(p_vals64 * p_vals64)) if p_v_el > 0 else None,
                    "d_sq": None,
                    "prev_sq": None,
                    "g_fin": None,
                    "g_zero": None,
                    "g_sq": None,
                }
                has_zero_upd = 0
                if self.track_update_ratio and name in self._prev_params:
                    prev = self._prev_params[name]
                    if prev.shape == param.shape and prev.device == param.device:
                        if n_el > 0:
                            p_dense = (
                                param.detach().to_dense().to(dtype=torch.float64)
                                if param.is_sparse
                                else p_vals64
                            )
                            prev64 = (
                                prev.to_dense().to(dtype=torch.float64)
                                if prev.is_sparse
                                else prev.to(dtype=torch.float64)
                            )
                            diff64 = p_dense - prev64
                            refs["d_sq"] = _alloc_slot(torch.sum(diff64 * diff64))
                            refs["prev_sq"] = _alloc_slot(torch.sum(prev64 * prev64))
                        else:
                            has_zero_upd = 1
                if self.track_update_ratio:
                    self._prev_params[name] = param.detach().clone()

                g_imp_zero = 0
                has_grad = param.grad is not None
                if has_grad:
                    assert param.grad is not None
                    g_vals, g_imp_zero = _dense_values_and_implicit_zeros(param.grad)
                    g_vals64 = g_vals.to(dtype=torch.float64)
                    g_v_el = g_vals64.numel()
                    if n_el > 0:
                        refs["g_fin"] = _alloc_slot(torch.isfinite(g_vals64).sum())
                        refs["g_zero"] = _alloc_slot((g_vals64 == 0.0).sum())
                    if g_v_el > 0:
                        refs["g_sq"] = _alloc_slot(torch.sum(g_vals64 * g_vals64))

                param_entries.append(
                    (
                        name,
                        param,
                        fam,
                        n_el,
                        p_imp_zero,
                        p_v_el,
                        1 if has_grad else 0,
                        g_imp_zero,
                        1 if (refs["d_sq"] is not None) else 0,
                        1 if param.requires_grad else 0,
                        has_zero_upd,
                    )
                )
                slot_refs.append(refs)

            host_vals: dict[torch.device, list[float]] = {
                dev_k: torch.stack(t_list).cpu().tolist()
                for dev_k, t_list in gpu_slots.items()
                if t_list
            }

            def _read_slot(key_ref: tuple[torch.device, int] | None, default: float = 0.0) -> float:
                if key_ref is None:
                    return default
                return float(host_vals[key_ref[0]][key_ref[1]])

            top_param_grad_name: str | None = None
            top_param_grad_sq = 0.0
            dead_grad_param_count = 0

            for entry, refs in zip(param_entries, slot_refs, strict=True):
                (
                    name,
                    param,
                    fam,
                    n_el,
                    p_imp_zero,
                    _pv,
                    has_g_i,
                    g_imp_zero,
                    has_u_i,
                    req_i,
                    has_zero_upd_i,
                ) = entry
                p_fin_cnt = (
                    int(round(_read_slot(refs["p_fin"], 0.0))) + p_imp_zero if n_el > 0 else 0
                )
                p_zero_cnt = (
                    int(round(_read_slot(refs["p_zero"], 0.0))) + p_imp_zero if n_el > 0 else 0
                )
                p_sq = _read_slot(refs["p_sq"], 0.0)
                p_norm = math.sqrt(p_sq) if (math.isfinite(p_sq) and p_sq >= 0.0) else p_sq

                if p_fin_cnt < n_el or not math.isfinite(p_norm):
                    nonfinite_hits.append(f"param:{name}")

                upd_ratio: float | None = None
                upd_norm: float | None = None
                if has_u_i:
                    d_sq = _read_slot(refs["d_sq"], 0.0)
                    prev_sq = _read_slot(refs["prev_sq"], 0.0)
                    upd_norm = math.sqrt(d_sq) if (math.isfinite(d_sq) and d_sq >= 0.0) else d_sq
                    prev_norm = (
                        math.sqrt(prev_sq)
                        if (math.isfinite(prev_sq) and prev_sq >= 0.0)
                        else prev_sq
                    )
                    upd_ratio = upd_norm / max(prev_norm, self.eps)
                    fam_d_sq[fam] += d_sq
                    fam_prev_sq[fam] += prev_sq
                    fam_has_update[fam] = True
                elif has_zero_upd_i:
                    upd_norm = 0.0
                    upd_ratio = 0.0
                    fam_has_update[fam] = True

                g_norm: float | None = None
                g_fin_frac: float | None = None
                g_zero_frac: float | None = None
                if has_g_i:
                    g_fin_cnt = (
                        int(round(_read_slot(refs["g_fin"], 0.0))) + g_imp_zero if n_el > 0 else 0
                    )
                    g_zero_cnt = (
                        int(round(_read_slot(refs["g_zero"], 0.0))) + g_imp_zero if n_el > 0 else 0
                    )
                    g_sq = _read_slot(refs["g_sq"], 0.0)
                    g_norm = math.sqrt(g_sq) if (math.isfinite(g_sq) and g_sq >= 0.0) else g_sq
                    g_fin_frac = (g_fin_cnt / n_el) if n_el > 0 else 1.0
                    g_zero_frac = (g_zero_cnt / n_el) if n_el > 0 else 0.0
                    fam_g_sq[fam] += g_sq
                    fam_g_numel[fam] += n_el
                    fam_g_fin[fam] += g_fin_cnt
                    fam_g_zero[fam] += g_zero_cnt
                    if math.isfinite(g_sq) and g_sq > top_param_grad_sq:
                        top_param_grad_sq = g_sq
                        top_param_grad_name = name
                    if req_i and (g_norm == 0.0):
                        dead_grad_param_count += 1
                    if g_fin_cnt < n_el or not math.isfinite(g_norm):
                        nonfinite_hits.append(f"grad:{name}")
                    else:
                        if g_norm > self.grad_explosion_threshold:
                            exploding_hits.append((name, fam, g_norm))
                        if param.requires_grad and g_norm <= self.vanishing_grad_threshold:
                            streak = self._vanishing_streak.get(name, 0) + 1
                            self._vanishing_streak[name] = streak
                            if streak >= self.vanishing_patience:
                                vanishing_hits.append((name, fam, g_norm))
                        else:
                            self._vanishing_streak[name] = 0
                elif req_i:
                    dead_grad_param_count += 1

                fam_p_sq[fam] += p_sq
                fam_numel[fam] += n_el
                fam_p_fin[fam] += p_fin_cnt
                fam_p_zero[fam] += p_zero_cnt

                per_param[name] = {
                    "family": fam,
                    "numel": n_el,
                    "param_l2_norm": p_norm,
                    "grad_l2_norm": g_norm,
                    "update_l2_norm": upd_norm,
                    "update_ratio": upd_ratio,
                    "param_finite_frac": (p_fin_cnt / n_el) if n_el > 0 else 1.0,
                    "param_zero_frac": (p_zero_cnt / n_el) if n_el > 0 else 0.0,
                    "grad_finite_frac": g_fin_frac,
                    "grad_zero_frac": g_zero_frac,
                }

        dead_act_stats: dict[str, dict[str, float]] = {}
        if activations is not None:
            with torch.no_grad():
                for a_name, act in activations.items():
                    assert_tensor_fp32(act, f"activation:{a_name}", allow_fp64=True)
                    a64 = act.detach().to(dtype=torch.float64)
                    n_el = a64.numel()
                    if n_el == 0:
                        dead_act_stats[a_name] = {
                            "dead_unit_frac": 0.0,
                            "zero_elem_frac": 0.0,
                            "finite_frac": 1.0,
                        }
                        continue
                    fin_cnt = int(torch.isfinite(a64).sum().item())
                    if fin_cnt < n_el:
                        nonfinite_hits.append(f"activation:{a_name}")
                    zero_frac = float((a64 == 0.0).sum().item()) / float(n_el)
                    if a64.ndim >= 2:
                        flat = a64.reshape(-1, a64.shape[-1])
                        unit_max = flat.abs().max(dim=0).values
                        dead_frac = float(
                            (unit_max <= self.dead_activation_eps).float().mean().item()
                        )
                    else:
                        dead_frac = float(
                            (a64.abs() <= self.dead_activation_eps).float().mean().item()
                        )
                    dead_act_stats[a_name] = {
                        "dead_unit_frac": dead_frac,
                        "zero_elem_frac": zero_frac,
                        "finite_frac": float(fin_cnt) / float(n_el),
                    }

        per_family: dict[str, dict[str, Any]] = {}
        tot_p_sq = 0.0
        tot_g_sq = 0.0
        tot_numel = 0
        tot_p_fin = 0
        tot_g_numel = 0
        tot_g_fin = 0
        tot_p_zero = 0
        tot_g_zero = 0
        for fam in CANONICAL_FIVE_FAMILIES:
            tot_p_sq += fam_p_sq[fam]
            tot_g_sq += fam_g_sq[fam]
            tot_numel += fam_numel[fam]
            tot_p_fin += fam_p_fin[fam]
            tot_g_numel += fam_g_numel[fam]
            tot_g_fin += fam_g_fin[fam]
            tot_p_zero += fam_p_zero[fam]
            tot_g_zero += fam_g_zero[fam]
            if fam_numel[fam] == 0:
                continue
            p_n = math.sqrt(fam_p_sq[fam]) if math.isfinite(fam_p_sq[fam]) else fam_p_sq[fam]
            g_n = (
                (math.sqrt(fam_g_sq[fam]) if math.isfinite(fam_g_sq[fam]) else fam_g_sq[fam])
                if fam_g_numel[fam] > 0
                else None
            )
            u_r: float | None = None
            if fam_has_update[fam]:
                dn = math.sqrt(fam_d_sq[fam]) if math.isfinite(fam_d_sq[fam]) else fam_d_sq[fam]
                pn = (
                    math.sqrt(fam_prev_sq[fam])
                    if math.isfinite(fam_prev_sq[fam])
                    else fam_prev_sq[fam]
                )
                u_r = dn / max(pn, self.eps)
            per_family[fam] = {
                "numel": fam_numel[fam],
                "param_l2_norm": p_n,
                "grad_l2_norm": g_n,
                "update_ratio": u_r,
                "finite_fraction": (fam_p_fin[fam] / fam_numel[fam]),
                "grad_finite_fraction": (
                    (fam_g_fin[fam] / fam_g_numel[fam]) if fam_g_numel[fam] > 0 else None
                ),
                "zero_fraction": (fam_p_zero[fam] / fam_numel[fam]),
                "grad_zero_fraction": (
                    (fam_g_zero[fam] / fam_g_numel[fam]) if fam_g_numel[fam] > 0 else None
                ),
            }

        global_p_norm = math.sqrt(tot_p_sq) if math.isfinite(tot_p_sq) else tot_p_sq
        global_g_norm = (
            (math.sqrt(tot_g_sq) if math.isfinite(tot_g_sq) else tot_g_sq)
            if tot_g_numel > 0
            else None
        )
        ref_g_norm = pre_clip_val if pre_clip_val is not None else global_g_norm
        clip_ratio: float | None = None
        was_clipped = False
        if mgn_val is not None and ref_g_norm is not None and math.isfinite(ref_g_norm):
            if ref_g_norm > mgn_val and ref_g_norm > self.eps:
                clip_ratio = mgn_val / ref_g_norm
                was_clipped = True
            else:
                clip_ratio = 1.0

        top_grad_share = (
            (top_param_grad_sq / tot_g_sq) if (math.isfinite(tot_g_sq) and tot_g_sq > 0.0) else 0.0
        )
        report = {
            "step": step_i,
            "global": {
                "numel": tot_numel,
                "param_l2_norm": global_p_norm,
                "grad_l2_norm": global_g_norm,
                "clip_ratio": clip_ratio,
                "was_clipped": was_clipped,
                "top_param_grad_name": top_param_grad_name,
                "top_param_grad_l2": math.sqrt(top_param_grad_sq)
                if top_param_grad_sq > 0.0
                else 0.0,
                "top_param_grad_share": top_grad_share,
                "dead_grad_param_count": dead_grad_param_count,
                "finite_fraction": (tot_p_fin / tot_numel) if tot_numel > 0 else 1.0,
                "grad_finite_fraction": (tot_g_fin / tot_g_numel) if tot_g_numel > 0 else None,
                "zero_fraction": (tot_p_zero / tot_numel) if tot_numel > 0 else 0.0,
                "grad_zero_fraction": (tot_g_zero / tot_g_numel) if tot_g_numel > 0 else None,
                "nonfinite_hits": nonfinite_hits,
            },
            "per_family": per_family,
            "per_param": per_param,
            "dead_activations": dead_act_stats,
        }

        if self._breaker is not None:
            if nonfinite_hits:
                self._breaker.trip(
                    trigger_code=TriggerCode.NAN_OR_INF,
                    offending_module=nonfinite_hits[0],
                    step=step_i,
                    reason=f"Non-finite values detected in {nonfinite_hits[:5]}",
                    family=self.default_family,
                    metrics={"nonfinite_hits": nonfinite_hits},
                    module=module,
                )
            elif exploding_hits:
                p_name, fam, gn = exploding_hits[0]
                self._breaker.trip(
                    trigger_code=TriggerCode.GRAD_EXPLOSION,
                    offending_module=p_name,
                    step=step_i,
                    reason=f"grad_l2_norm={gn:.4e} > threshold={self.grad_explosion_threshold:.4e}",
                    family=fam,
                    metrics={"param": p_name, "grad_l2_norm": gn},
                    module=module,
                )
            elif vanishing_hits:
                p_name, fam, gn = vanishing_hits[0]
                self._breaker.trip(
                    trigger_code=TriggerCode.SILENT_VANISHING,
                    offending_module=p_name,
                    step=step_i,
                    reason=(
                        f"grad_l2_norm={gn:.4e} <= {self.vanishing_grad_threshold:.4e} "
                        f"for {self.vanishing_patience} consecutive steps"
                    ),
                    family=fam,
                    metrics={"param": p_name, "grad_l2_norm": gn},
                    module=module,
                )
        return report


@dataclass
class _AdapterWakeState:
    name: str
    family: str
    initial_exact_zero: bool
    initial_linf: float
    first_nonzero_grad_step: int | None = None
    first_nonzero_weight_step: int | None = None
    steps_observed: int = 0
    consecutive_zero_grad_steps: int = 0
    consecutive_zero_weight_steps: int = 0
    alert_dead: bool = False
    norm_curve: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=256))


class SingleZeroWakeUpMonitor:
    """Monitors Single-Zero ``W_out = 0`` residual adapters from exact zero init through wake-up."""

    def __init__(
        self,
        *,
        max_silent_steps: int = 10,
        grad_eps: float = 0.0,
        weight_eps: float = 0.0,
        strict_init_zero: bool = True,
        max_curve_len: int = 256,
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        self.max_silent_steps = _require_strict_int(
            max_silent_steps, "max_silent_steps", min_value=1
        )
        self.grad_eps = _require_strict_float(grad_eps, "grad_eps", min_value=0.0)
        self.weight_eps = _require_strict_float(weight_eps, "weight_eps", min_value=0.0)
        self.strict_init_zero = _require_strict_bool(strict_init_zero, "strict_init_zero")
        self.max_curve_len = _require_strict_int(max_curve_len, "max_curve_len", min_value=1)
        self._breaker = breaker
        self._params: dict[str, nn.Parameter] = {}
        self._states: dict[str, _AdapterWakeState] = {}

    def register(self, name: str, param: nn.Parameter, *, family: str = "F1") -> dict[str, Any]:
        """Register a ``W_out`` parameter and verify exact ``0.0`` Single-Zero initialization."""
        if type(name) is not str or not name.strip():
            raise ValueError("adapter parameter name must be non-empty str")
        if not isinstance(param, nn.Parameter):
            raise TypeError(f"Expected nn.Parameter for {name!r}, got {type(param).__name__}")
        assert_tensor_fp32(param, name)
        assert_canonical_family_id(family)
        with torch.no_grad():
            p_vals, _ = _dense_values_and_implicit_zeros(param)
            linf = float(p_vals.to(torch.float64).abs().max().item()) if p_vals.numel() else 0.0
        exact_zero = linf == 0.0
        if self.strict_init_zero and not exact_zero:
            raise ValueError(
                f"Single-Zero W_out=0 init violation on {name!r}: max(|theta|)={linf:.6e} != 0.0"
            )
        state = _AdapterWakeState(
            name=name,
            family=family,
            initial_exact_zero=exact_zero,
            initial_linf=linf,
            norm_curve=deque(maxlen=self.max_curve_len),
        )
        self._params[name] = param
        self._states[name] = state
        return {
            "name": name,
            "family": family,
            "initial_exact_zero": exact_zero,
            "initial_linf": linf,
        }

    def step(self, step: int) -> dict[str, Any]:
        """Observe all registered ``W_out`` parameters at training ``step``."""
        step_i = _require_strict_int(step, "step", min_value=0)
        results: dict[str, dict[str, Any]] = {}
        alerts: list[dict[str, Any]] = []

        with torch.no_grad():
            for name, param in self._params.items():
                assert_tensor_fp32(param, name)
                st = self._states[name]
                st.steps_observed += 1
                p_vals, _ = _dense_values_and_implicit_zeros(param)
                p64 = p_vals.to(torch.float64)
                w_l2 = float(torch.linalg.vector_norm(p64).item()) if p64.numel() else 0.0
                w_linf = float(p64.abs().max().item()) if p64.numel() else 0.0
                w_finite = (
                    (bool(torch.isfinite(p64).all().item()) if p64.numel() else True)
                    and math.isfinite(w_l2)
                    and math.isfinite(w_linf)
                )

                g_l2: float | None = None
                g_linf: float | None = None
                g_finite = True
                if param.grad is not None:
                    assert_tensor_fp32(param.grad, f"{name}.grad")
                    g_vals, _ = _dense_values_and_implicit_zeros(param.grad)
                    g64 = g_vals.to(torch.float64)
                    g_l2 = float(torch.linalg.vector_norm(g64).item()) if g64.numel() else 0.0
                    g_linf = float(g64.abs().max().item()) if g64.numel() else 0.0
                    g_finite = (
                        (bool(torch.isfinite(g64).all().item()) if g64.numel() else True)
                        and math.isfinite(g_l2)
                        and math.isfinite(g_linf)
                    )

                has_nonfinite = (not w_finite) or (not g_finite)
                if not has_nonfinite:
                    if g_linf is not None and g_linf > self.grad_eps:
                        if st.first_nonzero_grad_step is None:
                            st.first_nonzero_grad_step = step_i
                        st.consecutive_zero_grad_steps = 0
                    else:
                        st.consecutive_zero_grad_steps += 1

                    if w_linf > self.weight_eps:
                        if st.first_nonzero_weight_step is None:
                            st.first_nonzero_weight_step = step_i
                        st.consecutive_zero_weight_steps = 0
                    else:
                        st.consecutive_zero_weight_steps += 1

                dead_grad = (not has_nonfinite) and (
                    st.consecutive_zero_grad_steps >= self.max_silent_steps
                )
                dead_weight = (
                    (not has_nonfinite)
                    and st.steps_observed >= self.max_silent_steps
                    and st.first_nonzero_weight_step is None
                )
                is_dead = dead_grad or dead_weight
                st.alert_dead = is_dead

                point = {
                    "step": step_i,
                    "weight_l2": w_l2,
                    "weight_linf": w_linf,
                    "grad_l2": g_l2,
                    "grad_linf": g_linf,
                }
                st.norm_curve.append(point)
                alert_label = (
                    "nonfinite_detected"
                    if has_nonfinite
                    else ("silent_adapter_dead" if is_dead else None)
                )
                entry = {
                    "family": st.family,
                    "initial_exact_zero": st.initial_exact_zero,
                    "weight_l2": w_l2,
                    "weight_linf": w_linf,
                    "grad_l2": g_l2,
                    "grad_linf": g_linf,
                    "first_nonzero_grad_step": st.first_nonzero_grad_step,
                    "first_nonzero_weight_step": st.first_nonzero_weight_step,
                    "steps_observed": st.steps_observed,
                    "consecutive_zero_grad_steps": st.consecutive_zero_grad_steps,
                    "consecutive_zero_weight_steps": st.consecutive_zero_weight_steps,
                    "double_zero_fm5_suspect": (
                        (not has_nonfinite)
                        and step_i == 0
                        and w_linf == 0.0
                        and (g_linf is None or g_linf == 0.0)
                    ),
                    "alert": alert_label,
                }
                results[name] = entry
                if has_nonfinite:
                    which = "weight" if not w_finite else "grad"
                    reason = (
                        f"nonfinite_detected in Single-Zero adapter {name!r} ({which}: "
                        f"weight_linf={w_linf!r}, grad_linf={g_linf!r})"
                    )
                    alerts.append({"code": "nonfinite_detected", "adapter": name, "reason": reason})
                    if self._breaker is not None:
                        self._breaker.trip(
                            trigger_code=TriggerCode.NAN_OR_INF,
                            sub_code="adapter_nonfinite",
                            offending_module=name,
                            step=step_i,
                            reason=reason,
                            family=st.family,
                            metrics=entry,
                        )
                elif is_dead:
                    reason = (
                        f"silent_adapter_dead on {name!r} after {st.steps_observed} steps "
                        f"(zero_grad_streak={st.consecutive_zero_grad_steps}, "
                        f"zero_weight_streak={st.consecutive_zero_weight_steps})"
                    )
                    alerts.append(
                        {"code": "silent_adapter_dead", "adapter": name, "reason": reason}
                    )
                    if self._breaker is not None:
                        self._breaker.trip(
                            trigger_code=TriggerCode.SILENT_VANISHING,
                            sub_code="silent_adapter_dead",
                            offending_module=name,
                            step=step_i,
                            reason=reason,
                            family=st.family,
                            metrics=entry,
                        )

        return {"step": step_i, "adapters": results, "alerts": alerts}

    def get_curve(self, name: str) -> list[dict[str, Any]]:
        return [dict(pt) for pt in self._states[name].norm_curve]


class SymplecticSO2Observer:
    """Exact upward-``FP64`` ``F2`` symplectic ``SO(2)`` orthogonality & determinant monitor."""

    def __init__(
        self,
        *,
        ortho_tol: float = 1e-4,
        det_tol: float = 1e-4,
        family: str = "F2",
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        assert_canonical_family_id(family)
        self.family = family
        self.ortho_tol = _require_strict_float(ortho_tol, "ortho_tol", min_value=0.0)
        self.det_tol = _require_strict_float(det_tol, "det_tol", min_value=0.0)
        self._breaker = breaker
        self.ortho_stats = OnlineWelfordFP64(strict_finite=False)
        self.det_stats = OnlineWelfordFP64(strict_finite=False)

    def observe_matrices(
        self,
        q: Tensor,
        *,
        step: int,
        module_name: str = "f2_symplectic_so2",
    ) -> dict[str, Any]:
        """Measure exact ``FP64`` ``||Q^T Q - I||_F`` and ``|det(Q) - 1|`` on ``[..., d, d]``."""
        step_i = _require_strict_int(step, "step", min_value=0)
        assert_tensor_fp32(q, "q", allow_fp64=True)
        if q.ndim < 2 or q.shape[-1] != q.shape[-2] or q.shape[-1] < 2:
            raise ValueError(f"Expected square matrices [..., d, d] (d>=2), got {tuple(q.shape)}")
        if q.numel() == 0:
            raise ValueError(f"Empty matrix batch rejected: shape={tuple(q.shape)}")

        with torch.no_grad():
            q64 = q.detach().to(device="cpu", dtype=torch.float64)
            finite_all = bool(torch.isfinite(q64).all().item())
            if not finite_all:
                out_nf = {
                    "step": step_i,
                    "family": self.family,
                    "module": module_name,
                    "finite": False,
                    "ortho_frob_max": math.nan,
                    "ortho_frob_mean": math.nan,
                    "det_drift_max": math.nan,
                    "det_drift_mean": math.nan,
                    "min_det": math.nan,
                    "max_det": math.nan,
                    "reflection_count": 0,
                    "drift_alert": True,
                }
                if self._breaker is not None:
                    self._breaker.trip(
                        trigger_code=TriggerCode.NAN_OR_INF,
                        offending_module=module_name,
                        step=step_i,
                        reason="Non-finite entries in F2 SO(2) matrix",
                        family=self.family,
                        metrics=out_nf,
                    )
                return out_nf

            d = q64.shape[-1]
            eye = torch.eye(d, dtype=torch.float64)
            gram = torch.matmul(q64.transpose(-1, -2), q64)
            diff = gram - eye
            frob = torch.linalg.matrix_norm(diff, ord="fro")
            dets = torch.linalg.det(q64)
            det_drift = (dets - 1.0).abs()

            ortho_max = float(frob.max().item())
            ortho_mean = float(frob.mean().item())
            det_max = float(det_drift.max().item())
            det_mean = float(det_drift.mean().item())
            min_det = float(dets.min().item())
            max_det = float(dets.max().item())
            refl_count = int((dets < 0.0).sum().item())

        self.ortho_stats.update(ortho_max)
        self.det_stats.update(det_max)
        alert = ortho_max > self.ortho_tol or det_max > self.det_tol or refl_count > 0

        out = {
            "step": step_i,
            "family": self.family,
            "module": module_name,
            "finite": True,
            "ortho_frob_max": ortho_max,
            "ortho_frob_mean": ortho_mean,
            "det_drift_max": det_max,
            "det_drift_mean": det_mean,
            "min_det": min_det,
            "max_det": max_det,
            "reflection_count": refl_count,
            "drift_alert": alert,
        }
        if alert and self._breaker is not None:
            self._breaker.trip(
                trigger_code=TriggerCode.SO2_DRIFT,
                offending_module=module_name,
                step=step_i,
                reason=(
                    f"SO(2) drift breach: ||Q^T Q - I||_F={ortho_max:.3e} "
                    f"(tol={self.ortho_tol:.3e}), |det-1|={det_max:.3e} (tol={self.det_tol:.3e}), "
                    f"reflections={refl_count}"
                ),
                family=self.family,
                metrics=out,
            )
        return out

    def observe_phase_pairs(
        self,
        cos_sin: Tensor,
        *,
        step: int,
        module_name: str = "f2_symplectic_phase",
    ) -> dict[str, Any]:
        """Measure ``SO(2)`` drift on pairwise ``(cos, sin)`` tensor of shape ``[..., 2]``."""
        assert_tensor_fp32(cos_sin, "cos_sin", allow_fp64=True)
        if cos_sin.ndim < 1 or cos_sin.shape[-1] != 2:
            raise ValueError(f"Expected [..., 2] (cos, sin) tensor, got {tuple(cos_sin.shape)}")
        with torch.no_grad():
            cs = cos_sin.detach().to(device="cpu", dtype=torch.float64)
            c = cs[..., 0]
            s = cs[..., 1]
            row0 = torch.stack((c, -s), dim=-1)
            row1 = torch.stack((s, c), dim=-1)
            mats = torch.stack((row0, row1), dim=-2)
        return self.observe_matrices(mats, step=step, module_name=module_name)


def _gini_coefficient_fp64(shares: np.ndarray) -> float:
    e = shares.shape[0]
    if e <= 1:
        return 0.0
    total = float(np.sum(shares))
    if total <= 0.0 or not math.isfinite(total):
        return 0.0
    sorted_s = np.sort(shares)
    idx = np.arange(1, e + 1, dtype=np.float64)
    num = float(np.sum((2.0 * idx - float(e) - 1.0) * sorted_s))
    return max(0.0, num / (float(e) * total))


class MoERouterObserver:
    """Monitors MoE routing entropy, load-balance CV, Gini, dead experts & ``FM-8`` cross-tabs."""

    def __init__(
        self,
        *,
        num_experts: int,
        min_expert_share: float = 0.01,
        dead_expert_patience: int = 8,
        dominance_threshold: float = 0.85,
        family: str = "F3",
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        self.num_experts = _require_strict_int(num_experts, "num_experts", min_value=1)
        self.min_expert_share = _require_strict_float(
            min_expert_share, "min_expert_share", min_value=0.0, max_value=1.0
        )
        self.dead_expert_patience = _require_strict_int(
            dead_expert_patience, "dead_expert_patience", min_value=1
        )
        self.dominance_threshold = _require_strict_float(
            dominance_threshold, "dominance_threshold", min_value=0.0, max_value=1.0
        )
        assert_canonical_family_id(family)
        self.family = family
        self._breaker = breaker
        self._dead_streaks: list[int] = [0] * self.num_experts

    def observe(
        self,
        *,
        step: int,
        probs: Tensor | None = None,
        logits: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | np.ndarray | Sequence[int] | None = None,
        regime_ids: Tensor | np.ndarray | Sequence[int | str] | None = None,
        module_name: str = "moe_router",
    ) -> dict[str, Any]:
        """Compute exact ``FP64`` router health metrics and ``FM-8`` x regime cross-tabs."""
        step_i = _require_strict_int(step, "step", min_value=0)
        if (probs is None) == (logits is None):
            raise ValueError("Provide exactly one of 'probs' or 'logits'")

        with torch.no_grad():
            if logits is not None:
                assert_tensor_fp32(logits, "logits", allow_fp64=True)
                raw = logits.detach().to(device="cpu", dtype=torch.float64)
                if raw.shape[-1] != self.num_experts:
                    raise ValueError(f"Expected {self.num_experts} experts, got {raw.shape[-1]}")
                if not bool(torch.isfinite(raw).all().item()):
                    return self._handle_nonfinite(step_i, module_name)
                shifted = raw - raw.max(dim=-1, keepdim=True).values
                exp_x = torch.exp(shifted)
                p64 = exp_x / exp_x.sum(dim=-1, keepdim=True)
            else:
                if probs is None:
                    raise ValueError("probs unexpectedly None")
                assert_tensor_fp32(probs, "probs", allow_fp64=True)
                p64 = probs.detach().to(device="cpu", dtype=torch.float64)
                if p64.shape[-1] != self.num_experts:
                    raise ValueError(f"Expected {self.num_experts} experts, got {p64.shape[-1]}")
                if not bool(torch.isfinite(p64).all().item()):
                    return self._handle_nonfinite(step_i, module_name)
                if bool((p64 < -1e-6).any().item()):
                    raise ValueError("Router probabilities must be >= 0")

            lead_shape = p64.shape[:-1]
            p_flat_t = p64.reshape(-1, self.num_experts)
            n_total = p_flat_t.shape[0]

            if valid_mask is not None:
                if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool:
                    got = (
                        f"Tensor(dtype={valid_mask.dtype})"
                        if isinstance(valid_mask, Tensor)
                        else type(valid_mask).__name__
                    )
                    raise TypeError(
                        f"valid_mask must be a torch.bool Tensor (blocks tri-state -1 coercion), "
                        f"got {got}"
                    )
                if tuple(valid_mask.shape) != tuple(lead_shape):
                    raise ValueError(
                        f"valid_mask shape {tuple(valid_mask.shape)} != {tuple(lead_shape)}"
                    )
                m_flat = valid_mask.detach().to(device="cpu").reshape(-1).numpy()
            else:
                m_flat = np.ones(n_total, dtype=bool)

            if probs is not None and bool(m_flat.any()):
                act_t = p_flat_t[torch.from_numpy(m_flat)]
                row_sums = act_t.sum(dim=-1)
                if bool(((row_sums - 1.0).abs() > 1e-4).any().item()):
                    raise ValueError("Active router probabilities must sum to 1 along last axis")
            p_flat_t = p_flat_t.clamp(min=0.0)
            p_flat_t = p_flat_t / p_flat_t.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            p_flat = p_flat_t.numpy()

            fm8_flat: list[int] | None = None
            if fm8_partition_ids is not None:
                if isinstance(fm8_partition_ids, Tensor):
                    raw_fm8 = fm8_partition_ids.detach().to(device="cpu").reshape(-1).tolist()
                elif isinstance(fm8_partition_ids, np.ndarray):
                    raw_fm8 = fm8_partition_ids.reshape(-1).tolist()
                else:
                    raw_fm8 = list(fm8_partition_ids)
                if len(raw_fm8) != n_total:
                    raise ValueError(
                        f"fm8_partition_ids length {len(raw_fm8)} != num_tokens {n_total}"
                    )
                fm8_flat = []
                for i, v in enumerate(raw_fm8):
                    if m_flat[i]:
                        fm8_flat.append(validate_fm8_bucket(v, f"fm8_partition_ids[{i}]"))
                    else:
                        iv = _require_strict_int(v, f"fm8_partition_ids[{i}]")
                        if iv != -1 and iv not in LEGAL_FM8_PARTITION_IDS:
                            raise ValueError(f"ILLEGAL_FM8_PARTITION_ID on masked token {i}: {iv}")
                        fm8_flat.append(-1)

            reg_flat: list[str] | None = None
            if regime_ids is not None:
                if isinstance(regime_ids, Tensor):
                    raw_reg = regime_ids.detach().to(device="cpu").reshape(-1).tolist()
                elif isinstance(regime_ids, np.ndarray):
                    raw_reg = regime_ids.reshape(-1).tolist()
                else:
                    raw_reg = list(regime_ids)
                if len(raw_reg) != n_total:
                    raise ValueError(f"regime_ids length {len(raw_reg)} != num_tokens {n_total}")
                reg_flat = []
                for i, rv in enumerate(raw_reg):
                    if isinstance(rv, MacroVolRegime):
                        reg_flat.append(rv.name)
                    elif type(rv) is str:
                        reg_flat.append(rv)
                    elif not m_flat[i]:
                        ri = _require_strict_int(rv, f"regime_ids[{i}]")
                        if ri == -1:
                            reg_flat.append("MASKED")
                        elif ri >= 0:
                            reg_flat.append(
                                MacroVolRegime(ri).name
                                if ri < len(CANONICAL_MACRO_VOL_REGIMES)
                                else f"REGIME_{ri}"
                            )
                        else:
                            raise ValueError(f"Invalid regime_id on masked token {i}: {ri}")
                    else:
                        ri = _require_strict_int(rv, f"regime_ids[{i}]", min_value=0)
                        reg_flat.append(
                            MacroVolRegime(ri).name
                            if ri < len(CANONICAL_MACRO_VOL_REGIMES)
                            else f"REGIME_{ri}"
                        )

        active_p = p_flat[m_flat]
        n_active = int(active_p.shape[0])
        if n_active == 0:
            return {
                "step": step_i,
                "family": self.family,
                "module": module_name,
                "active_tokens": 0,
                "shannon_entropy": 0.0,
                "normalized_entropy": 0.0,
                "load_balance_cv": 0.0,
                "gini": 0.0,
                "expert_shares": [0.0] * self.num_experts,
                "dead_experts": [],
                "dead_streaks": list(self._dead_streaks),
                "dominance_alarm": False,
                "max_expert_share": 0.0,
                "fm8_regime_crosstab": {},
            }

        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where(active_p > 0.0, np.log(active_p), 0.0)
        tok_ent = -np.sum(np.where(active_p > 0.0, active_p * log_p, 0.0), axis=-1)
        ent_mean = float(np.mean(tok_ent))
        norm_ent = (
            max(0.0, min(1.0, ent_mean / math.log(float(self.num_experts))))
            if self.num_experts > 1
            else 0.0
        )

        shares = np.mean(active_p, axis=0)
        mean_share = float(np.mean(shares))
        std_share = float(np.std(shares, ddof=0))
        cv = std_share / mean_share if mean_share > 0.0 else 0.0
        gini = _gini_coefficient_fp64(shares)
        max_share = float(np.max(shares))
        dominance_alarm = self.num_experts > 1 and max_share > self.dominance_threshold

        dead_experts: list[int] = []
        for e_idx in range(self.num_experts):
            if float(shares[e_idx]) < self.min_expert_share:
                self._dead_streaks[e_idx] += 1
            else:
                self._dead_streaks[e_idx] = 0
            if self._dead_streaks[e_idx] >= self.dead_expert_patience:
                dead_experts.append(e_idx)

        crosstab: dict[str, dict[str, Any]] = {}
        if fm8_flat is not None:
            active_indices = np.flatnonzero(m_flat)
            buckets: dict[tuple[str, str], list[int]] = {}
            for i in active_indices.tolist():
                bk = str(fm8_flat[i])
                rk = reg_flat[i] if reg_flat is not None else "ALL"
                buckets.setdefault((bk, rk), []).append(i)
            for (bk, rk), idxs in sorted(buckets.items()):
                sub = p_flat[idxs]
                sub_shares = np.mean(sub, axis=0)
                crosstab.setdefault(bk, {})[rk] = {
                    "token_count": len(idxs),
                    "expert_shares": [float(v) for v in sub_shares],
                }

        report = {
            "step": step_i,
            "family": self.family,
            "module": module_name,
            "active_tokens": n_active,
            "shannon_entropy": ent_mean,
            "normalized_entropy": norm_ent,
            "load_balance_cv": cv,
            "gini": gini,
            "expert_shares": [float(v) for v in shares],
            "dead_experts": dead_experts,
            "dead_streaks": list(self._dead_streaks),
            "dominance_alarm": dominance_alarm,
            "max_expert_share": max_share,
            "fm8_regime_crosstab": crosstab,
        }
        if dead_experts and self._breaker is not None:
            self._breaker.trip(
                trigger_code=TriggerCode.MOE_DEAD_EXPERT,
                offending_module=module_name,
                step=step_i,
                reason=(
                    f"Dead MoE expert(s) {dead_experts} below share={self.min_expert_share} "
                    f"for >= {self.dead_expert_patience} consecutive steps"
                ),
                family=self.family,
                metrics=report,
            )
        return report

    def _handle_nonfinite(self, step_i: int, module_name: str) -> dict[str, Any]:
        out = {
            "step": step_i,
            "family": self.family,
            "module": module_name,
            "finite": False,
        }
        if self._breaker is not None:
            self._breaker.trip(
                trigger_code=TriggerCode.NAN_OR_INF,
                offending_module=module_name,
                step=step_i,
                reason="Non-finite MoE router logits/probabilities",
                family=self.family,
                metrics=out,
            )
        return out


class AttentionStabilityObserver:
    """Monitors ``QK-Norm`` pre-softmax logits, attention entropy, collapse & RMSNorm scales."""

    def __init__(
        self,
        *,
        collapse_entropy_threshold: float = 0.05,
        max_logit_alert: float = 100.0,
        rmsnorm_min_scale: float = 1e-3,
        rmsnorm_max_scale: float = 100.0,
        family: str = "F1",
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        assert_canonical_family_id(family)
        self.family = family
        self.collapse_entropy_threshold = _require_strict_float(
            collapse_entropy_threshold, "collapse_entropy_threshold", min_value=0.0, max_value=1.0
        )
        self.max_logit_alert = _require_strict_float(
            max_logit_alert, "max_logit_alert", min_value=0.0
        )
        self.rmsnorm_min_scale = _require_strict_float(
            rmsnorm_min_scale, "rmsnorm_min_scale", min_value=0.0
        )
        self.rmsnorm_max_scale = _require_strict_float(
            rmsnorm_max_scale, "rmsnorm_max_scale", min_value=self.rmsnorm_min_scale
        )
        self._breaker = breaker
        self._scale_trajectories: dict[str, OnlineWelfordFP64] = {}

    def observe(
        self,
        *,
        step: int,
        pre_softmax_logits: Tensor | None = None,
        attn_mask: Tensor | None = None,
        attn_probs: Tensor | None = None,
        rmsnorm_scales: Mapping[str, Tensor] | None = None,
        module_name: str = "attention_qk_norm",
    ) -> dict[str, Any]:
        """Compute exact ``FP64`` attention & ``RMSNorm`` stability diagnostics."""
        step_i = _require_strict_int(step, "step", min_value=0)
        max_logit: float | None = None
        min_logit: float | None = None
        logit_abs_max: float | None = None
        logit_alert = False
        ent_mean: float | None = None
        ent_min: float | None = None
        ent_norm_mean: float | None = None
        head_collapse_ratio: float | None = None
        nonfinite_found = False

        with torch.no_grad():
            probs_cpu: Tensor | None = None
            valid_key_counts: Tensor | None = None
            if pre_softmax_logits is not None:
                assert_tensor_fp32(pre_softmax_logits, "pre_softmax_logits", allow_fp64=True)
                lg = pre_softmax_logits.detach().to(device="cpu", dtype=torch.float64)
                if lg.ndim < 3:
                    raise ValueError(
                        "pre_softmax_logits must have shape [..., H, T_q, T_k], "
                        f"got {tuple(lg.shape)}"
                    )
                if lg.numel() == 0:
                    raise ValueError(f"Empty pre_softmax_logits rejected: shape={tuple(lg.shape)}")
                if attn_mask is not None:
                    if not isinstance(attn_mask, Tensor):
                        raise TypeError(
                            f"attn_mask must be a Tensor, got {type(attn_mask).__name__}"
                        )
                    if attn_mask.dtype == torch.bool:
                        unmasked = attn_mask.detach().to(device="cpu").expand_as(lg)
                    elif (
                        attn_mask.is_floating_point()
                        or attn_mask.is_complex()
                        or attn_mask.dtype in _FORBIDDEN_FLOAT_DTYPES
                    ):
                        assert_tensor_fp32(attn_mask, "attn_mask", allow_fp64=True)
                        am = attn_mask.detach().to(device="cpu")
                        unmasked = torch.isfinite(am).expand_as(lg)
                    else:
                        raise TypeError(
                            f"attn_mask must be bool or float32/float64 tensor, "
                            f"got {attn_mask.dtype}"
                        )
                else:
                    # Standard causal masking uses -inf; +inf and NaN are always errors
                    unmasked = ~(torch.isneginf(lg))

                has_nan = bool(torch.isnan(lg).any().item())
                has_posinf = bool(torch.isposinf(lg).any().item())
                unmasked_vals = lg[unmasked]
                if (
                    has_nan
                    or has_posinf
                    or (
                        unmasked_vals.numel() > 0
                        and not bool(torch.isfinite(unmasked_vals).all().item())
                    )
                ):
                    nonfinite_found = True
                elif unmasked_vals.numel() > 0:
                    max_logit = float(unmasked_vals.max().item())
                    min_logit = float(unmasked_vals.min().item())
                    logit_abs_max = max(abs(max_logit), abs(min_logit))
                    logit_alert = logit_abs_max > self.max_logit_alert
                    if attn_probs is None:
                        masked_lg = torch.where(unmasked, lg, torch.full_like(lg, -math.inf))
                        valid_key_counts = unmasked.sum(dim=-1)
                        row_max = masked_lg.max(dim=-1, keepdim=True).values
                        safe_max = torch.where(
                            torch.isfinite(row_max), row_max, torch.zeros_like(row_max)
                        )
                        ex = torch.where(
                            unmasked, torch.exp(masked_lg - safe_max), torch.zeros_like(lg)
                        )
                        denom = ex.sum(dim=-1, keepdim=True).clamp(min=1e-30)
                        probs_cpu = ex / denom

            has_valid_row: Tensor | None = None
            if attn_probs is not None:
                assert_tensor_fp32(attn_probs, "attn_probs", allow_fp64=True)
                probs_cpu = attn_probs.detach().to(device="cpu", dtype=torch.float64)
                if probs_cpu.ndim < 3:
                    raise ValueError(
                        "attn_probs must have shape [..., H, T_q, T_k], "
                        f"got {tuple(probs_cpu.shape)}"
                    )
                if probs_cpu.numel() == 0:
                    raise ValueError(f"Empty attn_probs rejected: shape={tuple(probs_cpu.shape)}")
                if not bool(torch.isfinite(probs_cpu).all().item()):
                    nonfinite_found = True
                else:
                    if bool((probs_cpu < -1e-6).any().item()):
                        raise ValueError("attn_probs must be >= 0")
                    row_sums = probs_cpu.sum(dim=-1)
                    nonzero_rows = row_sums > 0.0
                    if bool(nonzero_rows.any().item()) and bool(
                        ((row_sums[nonzero_rows] - 1.0).abs() > 1e-4).any().item()
                    ):
                        raise ValueError(
                            "Non-zero attn_probs rows must sum to 1 along the last axis"
                        )
                    has_valid_row = (
                        valid_key_counts > 0 if valid_key_counts is not None else nonzero_rows
                    )

            if probs_cpu is not None and not nonfinite_found:
                t_k = probs_cpu.shape[-1]
                safe_p = probs_cpu.clamp(min=0.0)
                log_p = torch.where(
                    safe_p > 0.0, torch.log(safe_p.clamp(min=1e-300)), torch.zeros_like(safe_p)
                )
                row_ent = (-(safe_p * log_p).sum(dim=-1)).clamp(min=0.0)  # [..., H, T_q]
                if valid_key_counts is None:
                    k_cnt = torch.full_like(row_ent, float(t_k))
                    active_rows = (
                        has_valid_row
                        if has_valid_row is not None
                        else torch.ones_like(row_ent, dtype=torch.bool)
                    )
                else:
                    k_cnt = valid_key_counts.to(torch.float64)
                    active_rows = valid_key_counts > 0
                multi_key = (k_cnt > 1.0) & active_rows
                denom_log = torch.where(
                    multi_key, torch.log(k_cnt.clamp(min=2.0)), torch.ones_like(k_cnt)
                )
                row_norm_ent = torch.where(multi_key, row_ent / denom_log, torch.ones_like(row_ent))
                # Per-head mean normalized entropy across batch & queries with >1 valid key
                n_heads = row_ent.shape[-2]
                head_norm = row_norm_ent.reshape(-1, n_heads, row_ent.shape[-1])
                head_mk = multi_key.reshape(-1, n_heads, row_ent.shape[-1])
                head_collapsed = 0
                valid_heads = 0
                for h_i in range(n_heads):
                    vals = head_norm[:, h_i, :][head_mk[:, h_i, :]]
                    if vals.numel() > 0:
                        valid_heads += 1
                        if float(vals.mean().item()) < self.collapse_entropy_threshold:
                            head_collapsed += 1
                valid_ent = row_ent[active_rows]
                if valid_ent.numel() > 0:
                    em = float(valid_ent.mean().item())
                    en = float(valid_ent.min().item())
                    ent_mean = 0.0 if em == 0.0 else em
                    ent_min = 0.0 if en == 0.0 else en
                else:
                    ent_mean = 0.0
                    ent_min = 0.0
                ent_norm_mean = (
                    float(row_norm_ent[multi_key].mean().item())
                    if bool(multi_key.any().item())
                    else 0.0
                )
                head_collapse_ratio = (
                    float(head_collapsed) / float(valid_heads) if valid_heads > 0 else 0.0
                )

            scale_stats: dict[str, dict[str, Any]] = {}
            if rmsnorm_scales is not None:
                for s_name, gamma in rmsnorm_scales.items():
                    assert_tensor_fp32(gamma, f"rmsnorm:{s_name}", allow_fp64=True)
                    g64 = gamma.detach().to(device="cpu", dtype=torch.float64)
                    if g64.numel() == 0:
                        continue
                    if not bool(torch.isfinite(g64).all().item()):
                        nonfinite_found = True
                        scale_stats[s_name] = {"finite": False}
                        continue
                    g_np = g64.numpy().reshape(-1)
                    g_min = float(np.min(g_np))
                    g_max = float(np.max(g_np))
                    g_mx = max(abs(g_min), abs(g_max))
                    if g_mx == 0.0:
                        g_mean, g_std, g_l2 = 0.0, 0.0, 0.0
                    else:
                        _, g_exp = math.frexp(g_mx)
                        g_sc = np.ldexp(g_np, -g_exp)
                        n_g = float(g_sc.size)
                        mu_sc = math.fsum(g_sc.tolist()) / n_g
                        d0 = g_sc - float(g_sc[0])
                        dev = d0 - math.fsum(d0.tolist()) / n_g
                        dev_mx = float(np.max(np.abs(dev)))
                        if dev_mx == 0.0:
                            g_std = 0.0
                        else:
                            _, d_exp = math.frexp(dev_mx)
                            dev_s = np.ldexp(dev, -d_exp)
                            g_std = math.ldexp(
                                math.sqrt(math.fsum((dev_s * dev_s).tolist()) / n_g),
                                g_exp + d_exp,
                            )
                        g_mean = math.ldexp(mu_sc, g_exp)
                        l2_sc = math.sqrt(math.fsum((g_sc * g_sc).tolist()))
                        try:
                            g_l2 = math.ldexp(l2_sc, g_exp)
                        except OverflowError:
                            g_l2 = float("inf")
                    if not (math.isfinite(g_mean) and math.isfinite(g_std) and math.isfinite(g_l2)):
                        nonfinite_found = True
                        scale_stats[s_name] = {
                            "finite": False,
                            "mean": g_mean,
                            "std": g_std,
                            "min": g_min,
                            "max": g_max,
                            "l2_norm": g_l2,
                        }
                        continue
                    traj = self._scale_trajectories.setdefault(
                        s_name, OnlineWelfordFP64(strict_finite=True)
                    )
                    traj.update(g_mean)
                    scale_stats[s_name] = {
                        "finite": True,
                        "mean": g_mean,
                        "std": g_std,
                        "min": g_min,
                        "max": g_max,
                        "l2_norm": g_l2,
                        "running_mean_of_mean": traj.mean,
                        "scale_alert": (
                            g_min < self.rmsnorm_min_scale or g_max > self.rmsnorm_max_scale
                        ),
                    }

        report = {
            "step": step_i,
            "family": self.family,
            "module": module_name,
            "finite": not nonfinite_found,
            "max_pre_softmax_logit": max_logit,
            "min_pre_softmax_logit": min_logit,
            "logit_abs_max": logit_abs_max,
            "logit_alert": logit_alert,
            "attention_entropy_mean": ent_mean,
            "attention_entropy_min": ent_min,
            "attention_entropy_norm": ent_norm_mean,
            "head_collapse_ratio": head_collapse_ratio,
            "rmsnorm_scales": scale_stats,
        }
        if nonfinite_found and self._breaker is not None:
            self._breaker.trip(
                trigger_code=TriggerCode.NAN_OR_INF,
                offending_module=module_name,
                step=step_i,
                reason="Non-finite attention logits, probabilities, or RMSNorm scale",
                family=self.family,
                metrics=report,
            )
        return report


class UncertaintyCalibrationObserver:
    """Tracks KillSwitch, AntiHallucinationConfidenceGate, causal conformal & 19Q crossings."""

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        conformal_window: int = 256,
        abstain_prob_threshold: float = 0.5,
        gate_abstain_eps: float = 1e-3,
        quantile_crossing_tol: float = 0.0,
        family: str = "F1",
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        self.alpha = _require_strict_float(alpha, "alpha", min_value=0.0, max_value=1.0)
        self.target_coverage = 1.0 - self.alpha
        self.conformal_window = _require_strict_int(
            conformal_window, "conformal_window", min_value=1
        )
        self.abstain_prob_threshold = _require_strict_float(
            abstain_prob_threshold, "abstain_prob_threshold", min_value=0.0, max_value=1.0
        )
        self.gate_abstain_eps = _require_strict_float(
            gate_abstain_eps, "gate_abstain_eps", min_value=0.0, max_value=1.0
        )
        self.quantile_crossing_tol = _require_strict_float(
            quantile_crossing_tol, "quantile_crossing_tol", min_value=0.0
        )
        assert_canonical_family_id(family)
        self.family = family
        self._breaker = breaker

        self._ks_total: int = 0
        self._ks_triggered: int = 0
        self._abstain_total: int = 0
        self._abstain_count: int = 0
        self._cov_window: deque[float] = deque(maxlen=self.conformal_window)
        self._cov_total: int = 0
        self._cov_hits: int = 0
        self._total_quantile_crossings: int = 0

    def observe(
        self,
        *,
        step: int,
        killswitch_decision: KillSwitchDecision | None = None,
        killswitch_triggered: bool | None = None,
        p_abstain: Tensor | np.ndarray | Sequence[float] | None = None,
        confidence_gate_eff: Tensor | np.ndarray | Sequence[float] | None = None,
        conformal_covered: Tensor | np.ndarray | Sequence[bool | int | float] | None = None,
        conformal_label_avail_ts_ns: Sequence[int] | np.ndarray | None = None,
        decision_ts_ns: int | None = None,
        quantiles_19: Tensor | np.ndarray | None = None,
        horizon_code: str | HorizonId | None = None,
        fm8_bucket: int | None = None,
        module_name: str = "uncertainty_calibration",
    ) -> dict[str, Any]:
        """Observe calibration, abstention, KillSwitch, and 19-quantile monotonicity."""
        step_i = _require_strict_int(step, "step", min_value=0)
        h_str = validate_horizon_code(horizon_code) if horizon_code is not None else None
        fm8_id = validate_fm8_bucket(fm8_bucket) if fm8_bucket is not None else None

        # 1. Validate KillSwitch input (deferred atomic commit below)
        ks_step_trig: bool | None = None
        if killswitch_decision is not None:
            if not isinstance(killswitch_decision, KillSwitchDecision):
                raise TypeError(
                    f"killswitch_decision must be KillSwitchDecision, got "
                    f"{type(killswitch_decision).__name__}"
                )
            ks_step_trig = bool(
                killswitch_decision.regime_alert_level != RegimeAlertLevel.NORMAL
                or killswitch_decision.flash_crash_triggered
                or killswitch_decision.edet_alarm_active
                or killswitch_decision.conformal_violation
                or killswitch_decision.nonfinite_failsafe_triggered
                or killswitch_decision.gross_exposure_cap < 1.0 - 1e-12
            )
        elif killswitch_triggered is not None:
            ks_step_trig = _require_strict_bool(killswitch_triggered, "killswitch_triggered")

        # 2. Validate AntiHallucinationConfidenceGate / abstention rate
        ab_delta_total = 0
        ab_delta_count = 0
        step_abstain_rate: float | None = None
        mean_p_abstain: float | None = None
        nonfinite_field: str | None = None
        if p_abstain is not None:
            arr_p = self._to_fp64_1d(p_abstain, "p_abstain")
            if arr_p.size > 0:
                if not bool(np.isfinite(arr_p).all()):
                    nonfinite_field = "p_abstain"
                else:
                    ab_cnt = int(np.sum(arr_p >= self.abstain_prob_threshold))
                    ab_delta_total = int(arr_p.size)
                    ab_delta_count = ab_cnt
                    step_abstain_rate = float(ab_cnt) / float(arr_p.size)
                    mean_p_abstain = float(np.mean(arr_p))
        elif confidence_gate_eff is not None:
            arr_g = self._to_fp64_1d(confidence_gate_eff, "confidence_gate_eff")
            if arr_g.size > 0:
                if not bool(np.isfinite(arr_g).all()):
                    nonfinite_field = "confidence_gate_eff"
                else:
                    ab_cnt = int(np.sum(arr_g <= self.gate_abstain_eps))
                    ab_delta_total = int(arr_g.size)
                    ab_delta_count = ab_cnt
                    step_abstain_rate = float(ab_cnt) / float(arr_g.size)
                    mean_p_abstain = float(1.0 - np.mean(np.clip(arr_g, 0.0, 1.0)))

        # 3. Validate strictly causal rolling conformal coverage indicators
        validated_cov: list[float] = []
        if conformal_covered is not None:
            cov_arr = self._to_fp64_1d(conformal_covered, "conformal_covered", allow_bool=True)
            if conformal_label_avail_ts_ns is not None:
                if decision_ts_ns is None:
                    raise ValueError(
                        "decision_ts_ns is required when conformal_label_avail_ts_ns is provided"
                    )
                dec_ns = parse_utc_ts_ns(decision_ts_ns)
                if isinstance(conformal_label_avail_ts_ns, Tensor):
                    if (
                        conformal_label_avail_ts_ns.is_floating_point()
                        or conformal_label_avail_ts_ns.is_complex()
                        or conformal_label_avail_ts_ns.dtype == torch.bool
                    ):
                        raise TypeError(
                            "conformal_label_avail_ts_ns tensor must be integer dtype, "
                            f"got {conformal_label_avail_ts_ns.dtype}"
                        )
                    raw_avail: Sequence[Any] = (
                        conformal_label_avail_ts_ns.detach().to("cpu").reshape(-1).tolist()
                    )
                elif isinstance(conformal_label_avail_ts_ns, np.ndarray):
                    if conformal_label_avail_ts_ns.dtype.kind not in ("i", "u"):
                        raise TypeError(
                            "conformal_label_avail_ts_ns ndarray must be integer dtype, "
                            f"got {conformal_label_avail_ts_ns.dtype}"
                        )
                    raw_avail = conformal_label_avail_ts_ns.reshape(-1).tolist()
                else:
                    raw_avail = list(conformal_label_avail_ts_ns)
                avail_list = [parse_utc_ts_ns(t) for t in raw_avail]
                if len(avail_list) != cov_arr.size:
                    raise ValueError("conformal_label_avail_ts_ns length != conformal_covered")
                for av_ns in avail_list:
                    if av_ns > dec_ns:
                        raise ValueError(
                            f"CONFORMAL_LOOKAHEAD: label_avail_ts_ns={av_ns} > "
                            f"decision_ts_ns={dec_ns} (immature label rejected)"
                        )
            for c_val in cov_arr.tolist():
                if c_val not in (0.0, 1.0):
                    raise ValueError(f"conformal_covered indicators must be 0/1, got {c_val!r}")
                validated_cov.append(c_val)

        # 4. Validate 19-quantile monotonicity crossing inputs
        crossing_count: int | None = None
        tie_count: int | None = None
        max_crossing_mag: float | None = None
        if quantiles_19 is not None:
            if isinstance(quantiles_19, Tensor):
                if quantiles_19.dtype == torch.bool:
                    raise TypeError("quantiles_19 must not be boolean tensor")
                assert_tensor_fp32(quantiles_19, "quantiles_19", allow_fp64=True)
                q_np = quantiles_19.detach().to(device="cpu", dtype=torch.float64).numpy()
            else:
                _assert_raw_no_subfp32_seq(quantiles_19, "quantiles_19", allow_bool=False)
                raw_q_np = np.asarray(quantiles_19)
                _assert_numpy_no_subfp32(raw_q_np, "quantiles_19")
                if raw_q_np.dtype == np.bool_:
                    raise TypeError("quantiles_19 must not be boolean array")
                q_np = raw_q_np.astype(np.float64, copy=False)
            if q_np.ndim < 1 or q_np.shape[-1] != CANONICAL_QUANTILE_COUNT:
                raise ValueError(
                    f"quantiles_19 last dimension must equal {CANONICAL_QUANTILE_COUNT}, "
                    f"got shape {q_np.shape}"
                )
            if not bool(np.isfinite(q_np).all()):
                if nonfinite_field is None:
                    nonfinite_field = "quantiles_19"
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    diffs = np.diff(q_np, axis=-1)
                inversions = diffs < -self.quantile_crossing_tol
                crossing_count = int(np.sum(inversions))
                tie_count = int(np.sum(diffs == 0.0))
                max_crossing_mag = float(np.max(-diffs[inversions])) if crossing_count > 0 else 0.0

        if nonfinite_field is not None:
            return self._trip_nonfinite(step_i, module_name, nonfinite_field, fm8_id)

        # All validations passed — commit state atomically
        if ks_step_trig is not None:
            self._ks_total += 1
            if ks_step_trig:
                self._ks_triggered += 1
        self._abstain_total += ab_delta_total
        self._abstain_count += ab_delta_count
        for c_val in validated_cov:
            self._cov_window.append(c_val)
            self._cov_total += 1
            self._cov_hits += int(c_val)
        if crossing_count is not None:
            self._total_quantile_crossings += crossing_count

        rolling_cov: float | None = None
        rolling_cov_err: float | None = None
        if len(self._cov_window) > 0:
            rolling_cov = math.fsum(self._cov_window) / float(len(self._cov_window))
            rolling_cov_err = abs(rolling_cov - self.target_coverage)

        report = {
            "step": step_i,
            "family": self.family,
            "horizon": h_str,
            "fm8_bucket": fm8_id,
            "killswitch_step_triggered": ks_step_trig,
            "killswitch_trigger_rate": (
                float(self._ks_triggered) / float(self._ks_total) if self._ks_total > 0 else None
            ),
            "killswitch_total_steps": self._ks_total,
            "step_abstention_rate": step_abstain_rate,
            "cumulative_abstention_rate": (
                float(self._abstain_count) / float(self._abstain_total)
                if self._abstain_total > 0
                else None
            ),
            "mean_p_abstain": mean_p_abstain,
            "conformal_target_coverage": self.target_coverage,
            "conformal_rolling_coverage": rolling_cov,
            "conformal_rolling_coverage_error": rolling_cov_err,
            "conformal_window_count": len(self._cov_window),
            "conformal_cumulative_coverage": (
                float(self._cov_hits) / float(self._cov_total) if self._cov_total > 0 else None
            ),
            "quantile_crossing_count": crossing_count,
            "quantile_tie_count": tie_count,
            "quantile_max_crossing_magnitude": max_crossing_mag,
            "cumulative_quantile_crossings": self._total_quantile_crossings,
            "quantile_crossing_alert": bool(crossing_count is not None and crossing_count > 0),
        }

        if crossing_count is not None and crossing_count > 0 and self._breaker is not None:
            self._breaker.trip(
                trigger_code=TriggerCode.QUANTILE_CROSSING,
                offending_module=module_name,
                step=step_i,
                reason=(
                    f"Detected {crossing_count} 19-quantile monotonicity crossing(s) "
                    f"(max_mag={max_crossing_mag:.6e}, horizon={h_str})"
                ),
                family=self.family,
                fm8_bucket=fm8_id,
                metrics=report,
            )
        return report

    def _to_fp64_1d(
        self,
        raw: Tensor | np.ndarray | Sequence[Any],
        name: str,
        *,
        allow_bool: bool = False,
    ) -> np.ndarray:
        if isinstance(raw, Tensor):
            if raw.dtype == torch.bool:
                if not allow_bool:
                    raise TypeError(f"{name} must not be boolean tensor")
                return raw.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
            if raw.is_floating_point() or raw.is_complex() or raw.dtype in _FORBIDDEN_FLOAT_DTYPES:
                assert_tensor_fp32(raw, name, allow_fp64=True)
            return raw.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
        _assert_raw_no_subfp32_seq(raw, name, allow_bool=allow_bool)
        arr = np.asarray(raw)
        _assert_numpy_no_subfp32(arr, name)
        if arr.dtype == np.bool_ and not allow_bool:
            raise TypeError(f"{name} must not be boolean array")
        return arr.astype(np.float64, copy=False).reshape(-1)

    def _trip_nonfinite(
        self,
        step_i: int,
        module_name: str,
        field_name: str,
        fm8_id: int | None,
    ) -> dict[str, Any]:
        out = {
            "step": step_i,
            "family": self.family,
            "fm8_bucket": fm8_id,
            "finite": False,
            "nonfinite_field": field_name,
        }
        if self._breaker is not None:
            self._breaker.trip(
                trigger_code=TriggerCode.NAN_OR_INF,
                offending_module=f"{module_name}.{field_name}",
                step=step_i,
                reason=f"Non-finite values in {field_name}",
                family=self.family,
                fm8_bucket=fm8_id,
                metrics=out,
            )
        return out


@dataclass
class _SourceBucketState:
    window: deque[float]
    fresh_count: int = 0
    stale_count: int = 0
    absent_count: int = 0
    clip_count: int = 0
    snr_stats: OnlineWelfordFP64 = field(
        default_factory=lambda: OnlineWelfordFP64(strict_finite=False, track_quantiles=False)
    )


class DataSourceQualityObserver:
    """Hard ``FM-8``-isolated per-source signal quality, causal SNR, presence & Mode A guard."""

    def __init__(
        self,
        *,
        mode: TraceMode | DataMode | str = TraceMode.MODE_A_DEV,
        snr_window: int = 64,
        clip_z_threshold: float = 8.0,
        snr_var_floor: float = 1e-12,
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        self.mode = coerce_trace_mode(mode)
        self.snr_window = _require_strict_int(snr_window, "snr_window", min_value=2)
        self.clip_z_threshold = _require_strict_float(
            clip_z_threshold, "clip_z_threshold", min_value=0.0
        )
        self.snr_var_floor = _require_strict_float(snr_var_floor, "snr_var_floor", min_value=1e-30)
        self._breaker = breaker
        self._states: dict[tuple[str, int], _SourceBucketState] = {}

    def _get_state(self, source: str, fm8_bucket: int) -> _SourceBucketState:
        key = (source, fm8_bucket)
        st = self._states.get(key)
        if st is None:
            st = _SourceBucketState(window=deque(maxlen=self.snr_window))
            self._states[key] = st
        return st

    def observe(
        self,
        *,
        step: int,
        source: str,
        fm8_bucket: int | tuple[MarketId, InstrumentType],
        presence: Tensor | np.ndarray | Sequence[int],
        timestamps_ns: Tensor | np.ndarray | Sequence[int | str | dt.datetime],
        values: Tensor | np.ndarray | Sequence[float] | None = None,
        avail_ts_ns: Tensor | np.ndarray | Sequence[int | str | dt.datetime] | None = None,
        explicit_clip_count: int = 0,
        family: str | None = None,
    ) -> dict[str, Any]:
        """Validate Mode A boundary & compute isolated causal SNR + tri-state shares atomically."""
        step_i = _require_strict_int(step, "step", min_value=0)
        src = validate_data_source(source)
        bucket = validate_fm8_bucket(fm8_bucket)
        exp_clips = _require_strict_int(explicit_clip_count, "explicit_clip_count", min_value=0)
        if family is not None:
            assert_canonical_family_id(family)

        # Normalize & validate ALL timestamps BEFORE mutating any state (atomic fail-closed!)
        ts_list = self._parse_ts_sequence(timestamps_ns, "timestamps_ns")
        if self.mode == TraceMode.MODE_A_DEV:
            leaks = [t for t in ts_list if t >= MODE_B_CUTOFF_TS_NS]
            if leaks:
                reason = (
                    f"MODE_B_LEAK in source={src!r} fm8_bucket={bucket}: "
                    f"max_ts_ns={max(leaks)} >= {MODE_B_CUTOFF_TS_NS} ({MODE_B_CUTOFF_ISO}) "
                    f"({len(leaks)} leaking sample(s))"
                )
                if self._breaker is not None:
                    self._breaker.trip(
                        trigger_code=TriggerCode.MODE_B_LEAK,
                        offending_module=f"data_source.{src}",
                        step=step_i,
                        reason=reason,
                        family=family,
                        fm8_bucket=bucket,
                        metrics={
                            "source": src,
                            "fm8_bucket": bucket,
                            "leak_count": len(leaks),
                            "max_ts_ns": max(leaks),
                            "cutoff_ts_ns": MODE_B_CUTOFF_TS_NS,
                        },
                        strict_raise=True,
                    )
                raise SealViolationError(reason)

        if avail_ts_ns is not None:
            av_list = self._parse_ts_sequence(avail_ts_ns, "avail_ts_ns")
            if len(av_list) != len(ts_list):
                raise ValueError("avail_ts_ns length != timestamps_ns length")
            for idx, (av, dec) in enumerate(zip(av_list, ts_list, strict=True)):
                if av > dec:
                    raise ValueError(
                        f"CAUSAL_AVAIL_VIOLATION at idx={idx}: avail_ts_ns={av} > "
                        f"decision_ts_ns={dec}"
                    )

        # Validate tri-state presence codes strictly in {-1, 0, +1}
        pres_list = self._parse_presence_sequence(presence)
        if len(pres_list) != len(ts_list):
            raise ValueError(
                f"presence length ({len(pres_list)}) != timestamps_ns length ({len(ts_list)})"
            )

        vals_list: list[float] | None = None
        if values is not None:
            if isinstance(values, Tensor):
                if values.dtype == torch.bool:
                    raise TypeError(f"values:{src} must not be boolean tensor")
                assert_tensor_fp32(values, f"values:{src}", allow_fp64=True)
                v_np = values.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
            else:
                _assert_raw_no_subfp32_seq(values, f"values:{src}", allow_bool=False)
                raw_v_np = np.asarray(values)
                _assert_numpy_no_subfp32(raw_v_np, f"values:{src}")
                if raw_v_np.dtype == np.bool_:
                    raise TypeError(f"values:{src} must not be boolean array")
                v_np = raw_v_np.astype(np.float64, copy=False).reshape(-1)
            if v_np.size != len(pres_list):
                raise ValueError(
                    f"values length ({v_np.size}) != presence length ({len(pres_list)})"
                )
            vals_list = v_np.tolist()
            # Check non-finite strictly on active (non-ERA_ABSENT) cells
            bad_nf = [
                i
                for i, (pr, xv) in enumerate(zip(pres_list, vals_list, strict=True))
                if pr != PRESENCE_ERA_ABSENT and not math.isfinite(xv)
            ]
            if bad_nf:
                nf_report = {
                    "step": step_i,
                    "source": src,
                    "fm8_bucket": bucket,
                    "mode": str(self.mode),
                    "finite": False,
                    "nonfinite_count": len(bad_nf),
                }
                if self._breaker is not None:
                    self._breaker.trip(
                        trigger_code=TriggerCode.NAN_OR_INF,
                        offending_module=f"data_source.{src}",
                        step=step_i,
                        reason=f"Non-finite active observation(s) in {src} bucket={bucket}",
                        family=family,
                        fm8_bucket=bucket,
                        metrics=nf_report,
                    )
                    return nf_report
                raise ValueError(f"Non-finite active observation(s) in {src} bucket={bucket}")

        # Atomic state commit strictly inside (src, bucket)
        st = self._get_state(src, bucket)
        step_fresh = 0
        step_stale = 0
        step_absent = 0
        step_auto_clips = 0
        last_snr_linear: float | None = None
        last_snr_db: float | None = None

        for idx, pr in enumerate(pres_list):
            if pr == PRESENCE_FRESH:
                step_fresh += 1
                if vals_list is not None:
                    xv = vals_list[idx]
                    # Strictly causal shift-1 evaluation against trailing PAST window ONLY
                    w_len = len(st.window)
                    if w_len >= 2:
                        w_vals = list(st.window)
                        w_len_f = float(w_len)
                        try:
                            w_sum = math.fsum(w_vals)
                        except OverflowError:
                            w_sum = math.inf
                        if math.isfinite(w_sum):
                            mu_hi = w_sum / w_len_f
                            p_hi, p_lo = two_prod_f64(mu_hi, w_len_f)
                            if math.isfinite(p_hi) and math.isfinite(p_lo):
                                rem = math.fsum([*w_vals, -p_hi, -p_lo])
                                mu_hi, mu_lo = two_sum(mu_hi, rem / w_len_f)
                            else:
                                mu_lo = 0.0
                            buf = np.asarray(w_vals, dtype=np.float64)
                            with np.errstate(over="ignore", invalid="ignore"):
                                centered = (buf - mu_hi) - mu_lo
                                ss = float(np.sum(centered * centered))
                            if math.isfinite(mu_hi) and math.isfinite(ss):
                                mu_sum = mu_hi + mu_lo
                                mu_past = 0.0 if mu_sum == 0.0 else mu_sum
                                var_past = max(ss / float(w_len - 1), self.snr_var_floor)
                            else:
                                w_stats = OnlineWelfordFP64(
                                    strict_finite=True, track_quantiles=False
                                )
                                w_stats.update_batch(w_vals)
                                mu_past = w_stats.mean
                                var_past = max(w_stats.variance(ddof=1), self.snr_var_floor)
                        else:
                            w_stats = OnlineWelfordFP64(strict_finite=True, track_quantiles=False)
                            w_stats.update_batch(w_vals)
                            mu_past = w_stats.mean
                            var_past = max(w_stats.variance(ddof=1), self.snr_var_floor)
                        sig_past = math.sqrt(var_past)
                        if abs(xv - mu_past) > self.clip_z_threshold * sig_past:
                            step_auto_clips += 1
                        if math.isinf(var_past):
                            snr_lin = 0.0 if math.isfinite(mu_past) else math.nan
                        else:
                            mu_sq = mu_past * mu_past
                            if math.isfinite(mu_sq):
                                snr_lin = mu_sq / var_past
                            else:
                                ratio = abs(mu_past) / sig_past if sig_past > 0.0 else math.inf
                                snr_lin = ratio * ratio
                        snr_db = (
                            10.0 * math.log10(max(snr_lin, 1e-30))
                            if not math.isnan(snr_lin)
                            else math.nan
                        )
                        last_snr_linear = snr_lin
                        last_snr_db = snr_db
                        st.snr_stats.update(snr_db)
                    st.window.append(xv)
            elif pr == PRESENCE_STALE_PIT:
                step_stale += 1
            else:
                step_absent += 1

        st.fresh_count += step_fresh
        st.stale_count += step_stale
        st.absent_count += step_absent
        step_clips = exp_clips + step_auto_clips
        st.clip_count += step_clips

        n_step = len(pres_list)
        n_cum = st.fresh_count + st.stale_count + st.absent_count
        return {
            "step": step_i,
            "source": src,
            "fm8_bucket": bucket,
            "mode": str(self.mode),
            "step_count": n_step,
            "step_fresh_share": (step_fresh / n_step) if n_step > 0 else 0.0,
            "step_stale_pit_share": (step_stale / n_step) if n_step > 0 else 0.0,
            "step_era_absent_share": (step_absent / n_step) if n_step > 0 else 0.0,
            "cum_fresh_share": (st.fresh_count / n_cum) if n_cum > 0 else 0.0,
            "cum_stale_pit_share": (st.stale_count / n_cum) if n_cum > 0 else 0.0,
            "cum_era_absent_share": (st.absent_count / n_cum) if n_cum > 0 else 0.0,
            "step_clip_count": step_clips,
            "cum_clip_count": st.clip_count,
            "causal_snr_linear": last_snr_linear,
            "causal_snr_db": last_snr_db,
            "causal_snr_db_mean": st.snr_stats.mean if st.snr_stats.count > 0 else None,
            "max_ts_ns": max(ts_list) if ts_list else None,
        }

    def bucket_snapshot(self, source: str, fm8_bucket: int) -> dict[str, Any]:
        """Return isolated cumulative summary strictly for ``(source, fm8_bucket)``."""
        src = validate_data_source(source)
        bucket = validate_fm8_bucket(fm8_bucket)
        st = self._states.get((src, bucket))
        if st is None:
            return {
                "source": src,
                "fm8_bucket": bucket,
                "total": 0,
                "fresh_count": 0,
                "stale_count": 0,
                "absent_count": 0,
                "fresh_share": 0.0,
                "stale_pit_share": 0.0,
                "era_absent_share": 0.0,
                "clip_count": 0,
                "window_len": 0,
                "causal_snr_db_mean": None,
            }
        total = st.fresh_count + st.stale_count + st.absent_count
        return {
            "source": src,
            "fm8_bucket": bucket,
            "total": total,
            "fresh_count": st.fresh_count,
            "stale_count": st.stale_count,
            "absent_count": st.absent_count,
            "fresh_share": st.fresh_count / total if total else 0.0,
            "stale_pit_share": st.stale_count / total if total else 0.0,
            "era_absent_share": st.absent_count / total if total else 0.0,
            "clip_count": st.clip_count,
            "window_len": len(st.window),
            "causal_snr_db_mean": st.snr_stats.mean if st.snr_stats.count > 0 else None,
        }

    def _parse_ts_sequence(self, raw: Any, name: str) -> list[int]:
        if isinstance(raw, Tensor):
            if raw.is_floating_point() or raw.is_complex() or raw.dtype == torch.bool:
                raise TypeError(f"{name} tensor must be integer dtype, got {raw.dtype}")
            items = raw.detach().to(device="cpu").reshape(-1).tolist()
        elif isinstance(raw, np.ndarray):
            if raw.dtype.kind not in ("i", "u"):
                raise TypeError(f"{name} ndarray must be integer dtype, got {raw.dtype}")
            items = raw.reshape(-1).tolist()
        else:
            items = list(raw)
        return [parse_utc_ts_ns(item) for item in items]

    def _parse_presence_sequence(self, raw: Any) -> list[int]:
        if isinstance(raw, Tensor):
            if raw.is_floating_point() or raw.is_complex() or raw.dtype == torch.bool:
                raise TypeError(f"presence tensor must be signed int dtype, got {raw.dtype}")
            items = raw.detach().to(device="cpu").reshape(-1).tolist()
        elif isinstance(raw, np.ndarray):
            if raw.dtype.kind not in ("i", "u"):
                raise TypeError(f"presence ndarray must be integer dtype, got {raw.dtype}")
            items = raw.reshape(-1).tolist()
        else:
            items = list(raw)
        out: list[int] = []
        for idx, item in enumerate(items):
            val = _require_strict_int(item, f"presence[{idx}]")
            if val not in _VALID_PRESENCE_VALUES:
                raise ValueError(
                    f"INVALID_PRESENCE_CODE at idx={idx}: {val} not in "
                    f"{{{PRESENCE_ERA_ABSENT}, {PRESENCE_STALE_PIT}, {PRESENCE_FRESH}}}"
                )
            out.append(val)
        return out


@dataclass(frozen=True)
class RLStepMetrics:
    """Structured observation input for ``PostTrainRLObserver`` (Dr. GRPO/Cal-QL/PRM/CAGrad)."""

    step: int
    reward_terms: Mapping[str, float] = field(default_factory=dict)
    adv_std: float | None = None
    kl_vs_ref: float | None = None
    ratio_clip_fraction: float | None = None
    q_cal: Tensor | np.ndarray | Sequence[float] | float | None = None
    v_dfl: Tensor | np.ndarray | Sequence[float] | float | None = None
    min_q_cal_minus_v_dfl: float | None = None
    cagrad_dual_gap: float | None = None
    prm_scores: Tensor | np.ndarray | Sequence[float] | None = None
    turnover: float | None = None
    gross_leverage: float | None = None
    action_std: float | None = None
    policy_entropy: float | None = None
    abstain_bonus: float | None = None
    exploit_b_hit: bool = False
    family: str = "F5"
    fm8_bucket: int | None = None
    module_name: str = "posttrain_rl"


class PostTrainRLObserver:
    """Monitors ``Dr. GRPO``, ``Cal-QL``, ``PRM``, ``CAGrad`` & reward-hacking sentinels."""

    def __init__(
        self,
        *,
        min_adv_std: float = 1e-4,
        max_kl_vs_ref: float = 1.0,
        calql_safety_tol: float = 0.0,
        max_cagrad_dual_gap: float = 1e-3,
        max_turnover: float = 2.0,
        leverage_sat_threshold: float = 0.995,
        leverage_sat_patience: int = 1,
        min_action_std: float = 1e-5,
        min_policy_entropy: float = 1e-4,
        breaker: AnomalyCircuitBreaker | None = None,
    ) -> None:
        self.min_adv_std = _require_strict_float(min_adv_std, "min_adv_std", min_value=0.0)
        self.max_kl_vs_ref = _require_strict_float(max_kl_vs_ref, "max_kl_vs_ref", min_value=0.0)
        self.calql_safety_tol = _require_strict_float(
            calql_safety_tol, "calql_safety_tol", min_value=0.0
        )
        self.max_cagrad_dual_gap = _require_strict_float(
            max_cagrad_dual_gap, "max_cagrad_dual_gap", min_value=0.0
        )
        self.max_turnover = _require_strict_float(max_turnover, "max_turnover", min_value=0.0)
        self.leverage_sat_threshold = _require_strict_float(
            leverage_sat_threshold, "leverage_sat_threshold", min_value=0.0
        )
        self.leverage_sat_patience = _require_strict_int(
            leverage_sat_patience, "leverage_sat_patience", min_value=1
        )
        self.min_action_std = _require_strict_float(min_action_std, "min_action_std", min_value=0.0)
        self.min_policy_entropy = _require_strict_float(
            min_policy_entropy, "min_policy_entropy", min_value=0.0
        )
        self._breaker = breaker
        self._leverage_sat_streak: int = 0
        self.reward_total_stats = OnlineWelfordFP64(strict_finite=False)
        self.calql_margin_stats = OnlineWelfordFP64(strict_finite=False)

    def observe(self, metrics: RLStepMetrics) -> dict[str, Any]:
        """Validate RL/SFT step telemetry and fire Cal-QL / reward-hack / NaN alarms."""
        if not isinstance(metrics, RLStepMetrics):
            raise TypeError(f"Expected RLStepMetrics, got {type(metrics).__name__}")
        step_i = _require_strict_int(metrics.step, "step", min_value=0)
        assert_canonical_family_id(metrics.family)
        fm8_id = validate_fm8_bucket(metrics.fm8_bucket) if metrics.fm8_bucket is not None else None
        exploit_b = _require_strict_bool(metrics.exploit_b_hit, "exploit_b_hit")

        nonfinite_fields: list[str] = []
        reward_sum = NeumaierAccumulatorFP64()
        decomposed: dict[str, float] = {}
        for k, v in metrics.reward_terms.items():
            fv = _require_strict_float(v, f"reward_terms[{k!r}]", allow_nonfinite=True)
            decomposed[str(k)] = fv
            if not math.isfinite(fv):
                nonfinite_fields.append(f"reward_terms.{k}")
            else:
                reward_sum.add(fv)
        total_reward = (
            reward_sum.value
            if (decomposed and not nonfinite_fields)
            else (math.nan if nonfinite_fields else None)
        )

        def _check_opt(val: float | None, name: str) -> float | None:
            if val is None:
                return None
            fv = _require_strict_float(val, name, allow_nonfinite=True)
            if not math.isfinite(fv):
                nonfinite_fields.append(name)
            return fv

        adv_std = _check_opt(metrics.adv_std, "adv_std")
        kl_vs_ref = _check_opt(metrics.kl_vs_ref, "kl_vs_ref")
        clip_frac = _check_opt(metrics.ratio_clip_fraction, "ratio_clip_fraction")
        if clip_frac is not None and math.isfinite(clip_frac) and not (0.0 <= clip_frac <= 1.0):
            raise ValueError(f"ratio_clip_fraction must be in [0, 1], got {clip_frac}")
        cagrad_gap = _check_opt(metrics.cagrad_dual_gap, "cagrad_dual_gap")
        turnover = _check_opt(metrics.turnover, "turnover")
        gross_lev = _check_opt(metrics.gross_leverage, "gross_leverage")
        action_std = _check_opt(metrics.action_std, "action_std")
        policy_ent = _check_opt(metrics.policy_entropy, "policy_entropy")
        abstain_bonus = _check_opt(metrics.abstain_bonus, "abstain_bonus")

        # Cal-QL min(Q_cal - V^DFL) safety margin (overflow-safe, zero RuntimeWarning)
        min_margin: float | None = None
        mean_margin: float | None = None
        pending_margin_stat: float | None = None
        if metrics.q_cal is not None or metrics.v_dfl is not None:
            if metrics.q_cal is None or metrics.v_dfl is None:
                raise ValueError("Provide both q_cal and v_dfl together")
            q_arr = self._to_fp64_arr(metrics.q_cal, "q_cal")
            v_arr = self._to_fp64_arr(metrics.v_dfl, "v_dfl")
            if q_arr.shape != v_arr.shape:
                raise ValueError(f"q_cal shape {q_arr.shape} != v_dfl shape {v_arr.shape}")
            if not bool(np.isfinite(q_arr).all()) or not bool(np.isfinite(v_arr).all()):
                nonfinite_fields.append("q_cal_minus_v_dfl")
                min_margin = math.nan
                mean_margin = math.nan
            elif q_arr.size > 0:
                with np.errstate(over="ignore", invalid="ignore"):
                    diff = q_arr - v_arr
                    min_margin = float(np.min(diff))
                    mean_margin = float(np.mean(diff))
                pending_margin_stat = min_margin
        elif metrics.min_q_cal_minus_v_dfl is not None:
            min_margin = _check_opt(metrics.min_q_cal_minus_v_dfl, "min_q_cal_minus_v_dfl")
            if min_margin is not None and math.isfinite(min_margin):
                pending_margin_stat = min_margin

        prm_summary: dict[str, float] | None = None
        if metrics.prm_scores is not None:
            prm_arr = self._to_fp64_arr(metrics.prm_scores, "prm_scores")
            if not bool(np.isfinite(prm_arr).all()):
                nonfinite_fields.append("prm_scores")
            elif prm_arr.size > 0:
                p_flat = prm_arr.reshape(-1)
                p_min = float(np.min(p_flat))
                p_max = float(np.max(p_flat))
                p_mx = max(abs(p_min), abs(p_max))
                if p_mx == 0.0:
                    p_mean, p_std = 0.0, 0.0
                else:
                    _, p_exp = math.frexp(p_mx)
                    p_sc = np.ldexp(p_flat, -p_exp)
                    n_p = float(p_sc.size)
                    p_mean = math.ldexp(math.fsum(p_sc.tolist()) / n_p, p_exp)
                    d0 = p_sc - float(p_sc[0])
                    dev = d0 - math.fsum(d0.tolist()) / n_p
                    dev_mx = float(np.max(np.abs(dev)))
                    if dev_mx == 0.0:
                        p_std = 0.0
                    else:
                        _, d_exp = math.frexp(dev_mx)
                        dev_s = np.ldexp(dev, -d_exp)
                        p_std = math.ldexp(
                            math.sqrt(math.fsum((dev_s * dev_s).tolist()) / n_p),
                            p_exp + d_exp,
                        )
                prm_summary = {
                    "mean": p_mean,
                    "std": p_std,
                    "min": p_min,
                    "max": p_max,
                }

        # All validations passed — commit running stats atomically
        if total_reward is not None and math.isfinite(total_reward):
            self.reward_total_stats.update(total_reward)
        if pending_margin_stat is not None:
            self.calql_margin_stats.update(pending_margin_stat)

        calql_breach = bool(
            min_margin is not None
            and not math.isnan(min_margin)
            and min_margin < -self.calql_safety_tol
        )
        kl_alert = bool(
            kl_vs_ref is not None
            and math.isfinite(kl_vs_ref)
            and (kl_vs_ref > self.max_kl_vs_ref or kl_vs_ref < -1e-7)
        )
        cagrad_alert = bool(
            cagrad_gap is not None
            and math.isfinite(cagrad_gap)
            and (cagrad_gap > self.max_cagrad_dual_gap or cagrad_gap < -1e-9)
        )

        # Reward-hacking sentinels
        sentinels: list[str] = []
        if turnover is not None and math.isfinite(turnover) and turnover > self.max_turnover:
            sentinels.append(f"turnover_spike({turnover:.4f}>{self.max_turnover:.4f})")
        if gross_lev is not None and math.isfinite(gross_lev):
            if gross_lev >= self.leverage_sat_threshold:
                self._leverage_sat_streak += 1
                if self._leverage_sat_streak >= self.leverage_sat_patience:
                    sentinels.append(
                        f"leverage_saturation({gross_lev:.4f}>={self.leverage_sat_threshold:.4f})"
                    )
            else:
                self._leverage_sat_streak = 0
        if adv_std is not None and math.isfinite(adv_std) and adv_std < self.min_adv_std:
            sentinels.append(f"zero_diversity_adv_std({adv_std:.3e}<{self.min_adv_std:.3e})")
        if (
            action_std is not None
            and math.isfinite(action_std)
            and action_std < self.min_action_std
        ):
            sentinels.append(
                f"zero_diversity_action_std({action_std:.3e}<{self.min_action_std:.3e})"
            )
        if (
            policy_ent is not None
            and math.isfinite(policy_ent)
            and policy_ent < self.min_policy_entropy
        ):
            sentinels.append(
                f"zero_diversity_entropy({policy_ent:.3e}<{self.min_policy_entropy:.3e})"
            )
        if abstain_bonus is not None and math.isfinite(abstain_bonus) and abstain_bonus > 0.0:
            sentinels.append(f"positive_abstain_bonus({abstain_bonus:.3e}>0)")
        if exploit_b:
            sentinels.append("exploit_b_hit")

        report = {
            "step": step_i,
            "family": metrics.family,
            "fm8_bucket": fm8_id,
            "module": metrics.module_name,
            "reward_terms": decomposed,
            "total_reward": total_reward,
            "adv_std": adv_std,
            "kl_vs_ref": kl_vs_ref,
            "kl_alert": kl_alert,
            "ratio_clip_fraction": clip_frac,
            "min_q_cal_minus_v_dfl": min_margin,
            "mean_q_cal_minus_v_dfl": mean_margin,
            "calql_safety_breach": calql_breach,
            "cagrad_dual_gap": cagrad_gap,
            "cagrad_gap_alert": cagrad_alert,
            "prm_scores": prm_summary,
            "turnover": turnover,
            "gross_leverage": gross_lev,
            "leverage_sat_streak": self._leverage_sat_streak,
            "action_std": action_std,
            "policy_entropy": policy_ent,
            "exploit_b_hit": exploit_b,
            "reward_hack_sentinels": sentinels,
            "nonfinite_fields": nonfinite_fields,
        }

        if self._breaker is not None:
            if nonfinite_fields:
                self._breaker.trip(
                    trigger_code=TriggerCode.NAN_OR_INF,
                    offending_module=metrics.module_name,
                    step=step_i,
                    reason=f"Non-finite RL telemetry in {nonfinite_fields}",
                    family=metrics.family,
                    fm8_bucket=fm8_id,
                    metrics=report,
                )
            elif calql_breach:
                self._breaker.trip(
                    trigger_code=TriggerCode.CALQL_SAFETY_BREACH,
                    offending_module=metrics.module_name,
                    step=step_i,
                    reason=(
                        f"Cal-QL safety violation: min(Q_cal - V^DFL)={min_margin:.6e} "
                        f"< {-self.calql_safety_tol:.6e}"
                    ),
                    family=metrics.family,
                    fm8_bucket=fm8_id,
                    metrics=report,
                )
            elif sentinels:
                self._breaker.trip(
                    trigger_code=TriggerCode.REWARD_HACK_SENTINEL,
                    offending_module=metrics.module_name,
                    step=step_i,
                    reason="Reward-hacking sentinel triggered: " + "; ".join(sentinels),
                    family=metrics.family,
                    fm8_bucket=fm8_id,
                    metrics=report,
                )
        return report

    def _to_fp64_arr(self, raw: Any, name: str) -> np.ndarray:
        if isinstance(raw, Tensor):
            if raw.dtype == torch.bool:
                raise TypeError(f"{name} must not be boolean tensor")
            assert_tensor_fp32(raw, name, allow_fp64=True)
            return raw.detach().to(device="cpu", dtype=torch.float64).numpy()
        _assert_raw_no_subfp32_seq(raw, name, allow_bool=False)
        arr = np.asarray(raw)
        _assert_numpy_no_subfp32(arr, name)
        if arr.dtype == np.bool_:
            raise TypeError(f"{name} must not be boolean array")
        return arr.astype(np.float64, copy=False)


def read_process_memory_bytes() -> tuple[int, int]:
    """Return ``(current_rss_bytes, peak_rss_bytes)`` without external dependencies."""
    rss_bytes = 0
    hwm_bytes = 0
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        with contextlib.suppress(OSError, ValueError, IndexError):
            text = proc_status.read_text(encoding="ascii", errors="ignore")
            for line in text.splitlines():
                if line.startswith("VmRSS:"):
                    rss_bytes = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    hwm_bytes = int(line.split()[1]) * 1024
    if hwm_bytes == 0:
        # On Linux ru_maxrss is in KiB
        hwm_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    if rss_bytes == 0:
        rss_bytes = hwm_bytes
    return rss_bytes, hwm_bytes


class HardwareSlotMonitor:
    """Monitors VRAM, CPU RSS, throughput & wall-clock breakdown tagged with ``slot_id``."""

    def __init__(
        self,
        *,
        slot_id: int = 0,
        max_parallel: int = 1,
        device: torch.device | str | None = None,
        slot_vram_cap_gib: float | None = None,
    ) -> None:
        sid, mp = validate_slot_policy(slot_id, max_parallel)
        self.slot_id = sid
        self.max_parallel = mp
        self.device = torch.device(device) if device is not None else None
        self.slot_vram_cap_gib = (
            _require_strict_float(slot_vram_cap_gib, "slot_vram_cap_gib", min_value=0.0)
            if slot_vram_cap_gib is not None
            else None
        )

    def snapshot(
        self,
        *,
        step: int,
        step_ms_breakdown: Mapping[str, float] | None = None,
        batch_samples: int | None = None,
        world_steps: int | None = None,
        step_wall_ms: float | None = None,
    ) -> dict[str, Any]:
        """Collect hardware & throughput snapshot for ``slot_id`` (zero CUDA crash on CPU)."""
        step_i = _require_strict_int(step, "step", min_value=0)
        rss_b, peak_rss_b = read_process_memory_bytes()

        use_cuda = torch.cuda.is_available() and (self.device is None or self.device.type == "cuda")
        vram_alloc = 0
        vram_res = 0
        vram_peak_alloc = 0
        vram_peak_res = 0
        dev_name = "cpu"
        if use_cuda:
            dev = self.device if self.device is not None else torch.device("cuda:0")
            try:
                vram_alloc = int(torch.cuda.memory_allocated(dev))
                vram_res = int(torch.cuda.memory_reserved(dev))
                vram_peak_alloc = int(torch.cuda.max_memory_allocated(dev))
                vram_peak_res = int(torch.cuda.max_memory_reserved(dev))
                dev_name = str(torch.cuda.get_device_name(dev))
            except RuntimeError:
                use_cuda = False

        breakdown: dict[str, float] = {}
        if step_ms_breakdown is not None:
            for k, v in step_ms_breakdown.items():
                if k not in _CANONICAL_PHASE_SET and k != "total":
                    raise ValueError(
                        f"Unknown timing phase {k!r}; expected one of {CANONICAL_PHASES} or 'total'"
                    )
                breakdown[k] = _require_strict_float(v, f"step_ms_breakdown[{k!r}]", min_value=0.0)
            if "total" not in breakdown:
                breakdown["total"] = math.fsum(breakdown.values())

        eff_wall_ms = (
            _require_strict_float(step_wall_ms, "step_wall_ms", min_value=0.0)
            if step_wall_ms is not None
            else breakdown.get("total")
        )
        wall_s = (eff_wall_ms / 1000.0) if (eff_wall_ms is not None and eff_wall_ms > 0.0) else None

        samples_per_s: float | None = None
        if batch_samples is not None:
            bs = _require_strict_int(batch_samples, "batch_samples", min_value=0)
            if wall_s is not None:
                samples_per_s = float(bs) / wall_s

        world_steps_per_s: float | None = None
        if world_steps is not None:
            ws = _require_strict_int(world_steps, "world_steps", min_value=0)
            if wall_s is not None:
                world_steps_per_s = float(ws) / wall_s

        mib = float(1 << 20)
        gib = float(1 << 30)
        vram_cap_exceeded = bool(
            self.slot_vram_cap_gib is not None and (vram_peak_alloc / gib) > self.slot_vram_cap_gib
        )
        return {
            "step": step_i,
            "slot_id": self.slot_id,
            "max_parallel": self.max_parallel,
            "cuda_active": use_cuda,
            "device_name": dev_name,
            "vram_allocated_bytes": vram_alloc,
            "vram_reserved_bytes": vram_res,
            "vram_peak_allocated_bytes": vram_peak_alloc,
            "vram_peak_reserved_bytes": vram_peak_res,
            "vram_allocated_mib": vram_alloc / mib,
            "vram_reserved_mib": vram_res / mib,
            "vram_peak_allocated_mib": vram_peak_alloc / mib,
            "vram_peak_reserved_mib": vram_peak_res / mib,
            "vram_cap_gib": self.slot_vram_cap_gib,
            "vram_cap_exceeded": vram_cap_exceeded,
            "cpu_rss_bytes": rss_b,
            "cpu_peak_rss_bytes": peak_rss_b,
            "cpu_rss_mib": rss_b / mib,
            "cpu_peak_rss_mib": peak_rss_b / mib,
            "samples_per_sec": samples_per_s,
            "world_steps_per_sec": world_steps_per_s,
            "step_ms_breakdown": breakdown,
        }


# ---------------------------------------------------------------------------
# 2. Deferred Zero-Host-Sync GPU Telemetry Collector
# ---------------------------------------------------------------------------


class _NoOpContextManager:
    """Singleton zero-allocation context manager used when ``enabled=False``."""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: Any) -> Literal[False]:
        return False


_NOOP_CTX = _NoOpContextManager()


@dataclass
class _CpuPhaseTimer:
    collector: StepTelemetryCollector
    phase: str
    _t0_ns: int = 0

    def __enter__(self) -> None:
        self._t0_ns = time.perf_counter_ns()

    def __exit__(self, *_exc: Any) -> Literal[False]:
        elapsed_ms = (time.perf_counter_ns() - self._t0_ns) / 1e6
        self.collector._record_cpu_phase_ms(self.phase, elapsed_ms)
        return False


@dataclass
class _CudaPhaseTimer:
    collector: StepTelemetryCollector
    phase: str
    _start: Any = None
    _end: Any = None

    def __enter__(self) -> None:
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)
        self._start.record()

    def __exit__(self, *_exc: Any) -> Literal[False]:
        self._end.record()
        self.collector._record_cuda_phase_event(self.phase, self._start, self._end)
        return False


@dataclass
class _PendingStagedStep:
    step: int
    family: str
    fm8_bucket: int | None
    keys: tuple[str, ...]
    cpu_buffer: Tensor
    cuda_event: Any | None
    extra_scalars: dict[str, Any]
    cpu_phase_ms: dict[str, float]
    cuda_phase_events: dict[str, list[tuple[Any, Any]]]
    batch_samples: int | None
    world_steps: int | None
    step_wall_ms: float | None


@dataclass(frozen=True)
class StepTelemetryConfig:
    """Configuration for ``StepTelemetryCollector``."""

    enabled: bool = True
    collect_every: int = 1
    flush_every: int = 16
    slot_id: int = 0
    max_parallel: int = 1
    default_family: str = "F1"
    use_cuda_events: bool = True
    use_pinned_staging: bool = True
    check_runtime_1934: bool = True
    grad_explosion_threshold: float = 1e4
    include_hardware_on_flush: bool = True
    track_quantiles: bool = True
    quantile_bins: int = 256
    slot_vram_cap_gib: float | None = None
    reduction_mode: Literal["fp32_foreach", "fp64_exact"] = "fp32_foreach"

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_int(self.collect_every, "collect_every", min_value=1)
        _require_strict_int(self.flush_every, "flush_every", min_value=1)
        sid, mp = validate_slot_policy(self.slot_id, self.max_parallel)
        object.__setattr__(self, "slot_id", sid)
        object.__setattr__(self, "max_parallel", mp)
        assert_canonical_family_id(self.default_family)
        _require_strict_bool(self.use_cuda_events, "use_cuda_events")
        _require_strict_bool(self.use_pinned_staging, "use_pinned_staging")
        _require_strict_bool(self.check_runtime_1934, "check_runtime_1934")
        _require_strict_float(
            self.grad_explosion_threshold, "grad_explosion_threshold", min_value=0.0
        )
        _require_strict_bool(self.include_hardware_on_flush, "include_hardware_on_flush")
        _require_strict_bool(self.track_quantiles, "track_quantiles")
        _require_strict_int(self.quantile_bins, "quantile_bins", min_value=8)
        if self.reduction_mode not in ("fp32_foreach", "fp64_exact"):
            raise ValueError(
                "reduction_mode must be 'fp32_foreach' or 'fp64_exact', "
                f"got {self.reduction_mode!r}"
            )


class StepTelemetryCollector:
    """Deferred zero-host-sync GPU/CPU telemetry collector with ``enabled=False`` exact no-op.

    In tight training loops (``flush_every > 1``), CUDA reductions remain completely asynchronous
    on-device and are copied into distinct pre-allocated pinned CPU staging slots using
    ``non_blocking=True``. Zero ``.item()`` / ``torch.cuda.synchronize()`` calls occur until
    ``flush()`` fires (every ``flush_every`` collected steps or explicitly requested).
    """

    def __init__(
        self,
        config: StepTelemetryConfig | None = None,
        *,
        ledger: HashChainedTraceLedger | None = None,
        breaker: AnomalyCircuitBreaker | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config if config is not None else StepTelemetryConfig()
        self.enabled: bool = self.config.enabled
        self.ledger = ledger
        self.breaker = breaker
        self.device = torch.device(device) if device is not None else None
        self.hw_monitor = HardwareSlotMonitor(
            slot_id=self.config.slot_id,
            max_parallel=self.config.max_parallel,
            device=self.device,
            slot_vram_cap_gib=self.config.slot_vram_cap_gib,
        )
        self._pending: list[_PendingStagedStep] = []
        self._staging_pool: dict[int, list[Tensor]] = {}
        self._staging_cursor: dict[int, int] = {}
        self._cur_cpu_phase_ms: dict[str, float] = {}
        self._cur_cuda_phase_events: dict[str, list[tuple[Any, Any]]] = {}
        self._stats: dict[str, OnlineWelfordFP64] = {}
        self._flushed_records: deque[dict[str, Any]] = deque(maxlen=1024)
        self._total_flushed_count: int = 0
        self.host_sync_count: int = 0
        self.collected_steps: int = 0
        self.skipped_steps: int = 0
        self.flush_count: int = 0
        self._has_cuda_for_timers: bool = bool(
            self.enabled
            and self.config.use_cuda_events
            and self.device is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        )

    def should_collect(self, step: int) -> bool:
        if not self.enabled:
            return False
        return (step % self.config.collect_every) == 0

    def phase_timer(
        self, phase: str, *, is_cuda: bool | None = None
    ) -> _NoOpContextManager | _CpuPhaseTimer | _CudaPhaseTimer:
        """Context manager timing a canonical step phase (zero overhead when disabled)."""
        if not self.enabled:
            return _NOOP_CTX
        if phase not in _CANONICAL_PHASE_SET:
            raise ValueError(f"Unknown phase {phase!r}; expected one of {CANONICAL_PHASES}")
        use_cuda = (
            self._has_cuda_for_timers
            if is_cuda is None
            else (is_cuda and self.config.use_cuda_events and torch.cuda.is_available())
        )
        if use_cuda:
            return _CudaPhaseTimer(self, phase)
        return _CpuPhaseTimer(self, phase)

    def _record_cpu_phase_ms(self, phase: str, elapsed_ms: float) -> None:
        self._cur_cpu_phase_ms[phase] = self._cur_cpu_phase_ms.get(phase, 0.0) + elapsed_ms

    def _record_cuda_phase_event(self, phase: str, start_evt: Any, end_evt: Any) -> None:
        self._cur_cuda_phase_events.setdefault(phase, []).append((start_evt, end_evt))

    def _acquire_staging_slot(self, width: int, *, pinned: bool) -> Tensor:
        cap = self.config.flush_every + 1
        key = width if pinned else -width
        pool = self._staging_pool.get(key)
        if pool is None:
            pool = [torch.empty(width, dtype=torch.float64, pin_memory=pinned) for _ in range(cap)]
            self._staging_pool[key] = pool
            self._staging_cursor[key] = 0
        idx = self._staging_cursor[key]
        self._staging_cursor[key] = (idx + 1) % cap
        return pool[idx]

    def _overflow_safe_fp32_l2_norm_nosync(
        self, tensors: list[Tensor], device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """Single-pass upward-``FP64`` zero-host-sync L2 norm safe on all IEEE ``FP32`` values.

        Because ``FLT_MAX**2 ~= 1.16e77 << DBL_MAX ~= 1.80e308`` and
        ``FLT_TRUE_MIN**2 ~= 1.96e-90 >> DBL_MIN ~= 2.23e-308``, accumulating ``vector_norm`` in
        ``float64`` cannot overflow or underflow for any finite ``FP32`` tensor while avoiding
        multi-pass global-memory scaling traffic and maintaining zero host sync.
        """
        if not tensors:
            return (
                torch.zeros((), device=device, dtype=torch.float64),
                torch.ones((), device=device, dtype=torch.float64),
            )
        norms = torch.stack(
            [torch.linalg.vector_norm(t, 2.0, dtype=torch.float64) for t in tensors]
        )
        all_fin = torch.isfinite(norms).all().to(torch.float64)
        return torch.sqrt(torch.sum(norms.square())), all_fin

    def _trip_or_raise_1934(
        self,
        exc: PrecisionBreach1934Error,
        *,
        offending_module: str,
        step_i: int,
        fam: str,
        fm8_id: int | None,
        module: nn.Module | None,
        device: torch.device | None,
    ) -> None:
        if self.breaker is not None:
            self.breaker.trip(
                trigger_code=TriggerCode.PRECISION_BREACH_1934,
                offending_module=offending_module,
                step=step_i,
                reason=str(exc),
                family=fam,
                fm8_bucket=fm8_id,
                module=module,
                device=device,
            )
            return
        raise exc

    def _validate_host_scalars_1934(self, host_scalars: Mapping[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for k, v in host_scalars.items():
            if type(k) is not str:
                raise TypeError(f"host_scalars keys must be exact str, got {type(k).__name__}")
            _assert_raw_no_subfp32_seq(v, f"host_scalars[{k!r}]", allow_bool=True)
            cleaned[k] = _clone_json_value(v)
        return cleaned

    def record_step(
        self,
        *,
        step: int,
        module: nn.Module | None = None,
        tensor_scalars: Mapping[str, Tensor] | None = None,
        host_scalars: Mapping[str, float | int | bool | str | None] | None = None,
        family: str | None = None,
        fm8_bucket: int | None = None,
        batch_samples: int | None = None,
        world_steps: int | None = None,
        step_wall_ms: float | None = None,
        force_collect: bool = False,
        force_flush: bool = False,
    ) -> list[dict[str, Any]] | None:
        """Stage a training step's telemetry with ZERO per-step GPU-to-CPU sync until flush."""
        if not self.enabled:
            return None

        step_i = _require_strict_int(step, "step", min_value=0)
        if not force_collect and (step_i % self.config.collect_every) != 0:
            self.skipped_steps += 1
            self._cur_cpu_phase_ms.clear()
            self._cur_cuda_phase_events.clear()
            return None

        fam = self.config.default_family if family is None else family
        assert_canonical_family_id(fam)
        fm8_id = validate_fm8_bucket(fm8_bucket) if fm8_bucket is not None else None

        extra: dict[str, Any] = {}
        if host_scalars is not None:
            try:
                extra = self._validate_host_scalars_1934(host_scalars)
            except PrecisionBreach1934Error as exc:
                self._trip_or_raise_1934(
                    exc,
                    offending_module=f"step_telemetry.{fam}.host_scalars",
                    step_i=step_i,
                    fam=fam,
                    fm8_id=fm8_id,
                    module=module,
                    device=self.device,
                )
                return None

        keys: list[str] = []
        gpu_scalars: list[Tensor] = []
        target_dev: torch.device | None = None

        with torch.no_grad():
            if module is not None:
                params = list(module.parameters())
                first_buf = next(module.buffers(), None) if not params else None
                rt_dev = (
                    params[0].device
                    if params
                    else (first_buf.device if first_buf is not None else self.device)
                )
                if self.config.check_runtime_1934:
                    try:
                        assert_strict_ieee_fp32_runtime(rt_dev)
                        assert_module_params_fp32(
                            module, check_grads=True, check_floating_buffers=True
                        )
                    except PrecisionBreach1934Error as exc:
                        self._trip_or_raise_1934(
                            exc,
                            offending_module=type(module).__name__,
                            step_i=step_i,
                            fam=fam,
                            fm8_id=fm8_id,
                            module=module,
                            device=rt_dev,
                        )
                        return None

                if params:
                    target_dev = params[0].device
                    # Pure on-device reductions — ZERO .item() / host sync!
                    p_pairs = [_dense_values_and_implicit_zeros(p) for p in params if p.numel() > 0]
                    has_any_grad = any(p.numel() > 0 and p.grad is not None for p in params)
                    g_pairs = [
                        _dense_values_and_implicit_zeros(p.grad)
                        for p in params
                        if p.numel() > 0 and p.grad is not None
                    ]
                    dense_p = [vals for vals, _ in p_pairs if vals.numel() > 0]
                    dense_g = [vals for vals, _ in g_pairs if vals.numel() > 0]
                    if (
                        self.config.reduction_mode == "fp32_foreach"
                        and p_pairs
                        and all(
                            t.device == target_dev and t.dtype == torch.float32 for t in dense_p
                        )
                        and all(
                            t.device == target_dev and t.dtype == torch.float32 for t in dense_g
                        )
                    ):
                        # Overflow/underflow-safe zero-sync pure IEEE FP32 scaled norm
                        p_tot_norm, p_all_fin = self._overflow_safe_fp32_l2_norm_nosync(
                            dense_p, target_dev
                        )
                        keys.extend(("param_l2_norm", "param_all_finite"))
                        gpu_scalars.extend((p_tot_norm, p_all_fin))
                        if has_any_grad:
                            g_tot_norm, g_all_fin = self._overflow_safe_fp32_l2_norm_nosync(
                                dense_g, target_dev
                            )
                            keys.extend(("grad_l2_norm", "grad_all_finite"))
                            gpu_scalars.extend((g_tot_norm, g_all_fin))
                    else:
                        p_sq_sum = torch.zeros((), device=target_dev, dtype=torch.float64)
                        p_fin_sum = torch.zeros((), device=target_dev, dtype=torch.float64)
                        p_zero_sum = torch.zeros((), device=target_dev, dtype=torch.float64)
                        total_p_numel = 0
                        g_sq_sum = torch.zeros((), device=target_dev, dtype=torch.float64)
                        g_fin_sum = torch.zeros((), device=target_dev, dtype=torch.float64)
                        g_zero_sum = torch.zeros((), device=target_dev, dtype=torch.float64)
                        total_g_numel = 0

                        for p in params:
                            n_el = p.numel()
                            if n_el == 0:
                                continue
                            total_p_numel += n_el
                            p_vals, p_imp_zero = _dense_values_and_implicit_zeros(p)
                            if p_vals.numel() > 0:
                                p_sq_sum = p_sq_sum + torch.sum(
                                    p_vals.to(torch.float64).square()
                                ).to(target_dev)
                                p_fin_sum = p_fin_sum + torch.isfinite(p_vals).sum(
                                    dtype=torch.float64
                                ).to(target_dev)
                                p_zero_sum = p_zero_sum + (p_vals == 0.0).sum(
                                    dtype=torch.float64
                                ).to(target_dev)
                            if p_imp_zero > 0:
                                p_fin_sum = p_fin_sum + float(p_imp_zero)
                                p_zero_sum = p_zero_sum + float(p_imp_zero)
                            if p.grad is not None:
                                total_g_numel += n_el
                                g_vals, g_imp_zero = _dense_values_and_implicit_zeros(p.grad)
                                if g_vals.numel() > 0:
                                    g_sq_sum = g_sq_sum + torch.sum(
                                        g_vals.to(torch.float64).square()
                                    ).to(target_dev)
                                    g_fin_sum = g_fin_sum + torch.isfinite(g_vals).sum(
                                        dtype=torch.float64
                                    ).to(target_dev)
                                    g_zero_sum = g_zero_sum + (g_vals == 0.0).sum(
                                        dtype=torch.float64
                                    ).to(target_dev)
                                if g_imp_zero > 0:
                                    g_fin_sum = g_fin_sum + float(g_imp_zero)
                                    g_zero_sum = g_zero_sum + float(g_imp_zero)

                        denom_p = float(max(total_p_numel, 1))
                        p_all_fin_t = (p_fin_sum >= float(total_p_numel)).to(torch.float64)
                        keys.extend(
                            (
                                "param_l2_norm",
                                "param_finite_frac",
                                "param_zero_frac",
                                "param_all_finite",
                            )
                        )
                        gpu_scalars.extend(
                            (
                                torch.sqrt(p_sq_sum),
                                p_fin_sum / denom_p,
                                p_zero_sum / denom_p,
                                p_all_fin_t,
                            )
                        )
                        if total_g_numel > 0:
                            denom_g = float(total_g_numel)
                            g_all_fin_t = (g_fin_sum >= float(total_g_numel)).to(torch.float64)
                            keys.extend(
                                (
                                    "grad_l2_norm",
                                    "grad_finite_frac",
                                    "grad_zero_frac",
                                    "grad_all_finite",
                                )
                            )
                            gpu_scalars.extend(
                                (
                                    torch.sqrt(g_sq_sum),
                                    g_fin_sum / denom_g,
                                    g_zero_sum / denom_g,
                                    g_all_fin_t,
                                )
                            )
            elif self.config.check_runtime_1934:
                first_t = (
                    next(iter(tensor_scalars.values()), None)
                    if tensor_scalars is not None
                    else None
                )
                rt_dev = first_t.device if isinstance(first_t, Tensor) else self.device
                try:
                    assert_strict_ieee_fp32_runtime(rt_dev)
                except PrecisionBreach1934Error as exc:
                    self._trip_or_raise_1934(
                        exc,
                        offending_module=f"step_telemetry.{fam}",
                        step_i=step_i,
                        fam=fam,
                        fm8_id=fm8_id,
                        module=None,
                        device=rt_dev,
                    )
                    return None

            if tensor_scalars is not None:
                for k, t in tensor_scalars.items():
                    if (
                        t.is_floating_point()
                        or t.is_complex()
                        or t.dtype in _FORBIDDEN_FLOAT_DTYPES
                    ):
                        try:
                            assert_tensor_fp32(t, f"tensor_scalars[{k!r}]", allow_fp64=True)
                        except PrecisionBreach1934Error as exc:
                            self._trip_or_raise_1934(
                                exc,
                                offending_module=f"step_telemetry.{fam}.{k}",
                                step_i=step_i,
                                fam=fam,
                                fm8_id=fm8_id,
                                module=module,
                                device=t.device,
                            )
                            return None
                    if t.numel() != 1:
                        raise ValueError(
                            f"tensor_scalars[{k!r}] must be scalar (numel==1), got {tuple(t.shape)}"
                        )
                    if target_dev is None:
                        target_dev = t.device
                    keys.append(str(k))
                    gpu_scalars.append(
                        t.detach().reshape(()).to(device=target_dev, dtype=torch.float64)
                    )

            cuda_evt: Any | None = None
            is_cuda_step = target_dev is not None and target_dev.type == "cuda"
            if gpu_scalars:
                packed = torch.stack(gpu_scalars)
                use_pin = bool(is_cuda_step and self.config.use_pinned_staging)
                slot_buf = self._acquire_staging_slot(len(gpu_scalars), pinned=use_pin)
                slot_buf.copy_(packed, non_blocking=use_pin)
                if is_cuda_step:
                    cur_stream = torch.cuda.current_stream(target_dev)
                    cuda_evt = torch.cuda.Event(enable_timing=False)
                    cuda_evt.record(cur_stream)
            else:
                slot_buf = torch.empty(0, dtype=torch.float64)

        cpu_phases = dict(self._cur_cpu_phase_ms)
        cuda_phases = dict(self._cur_cuda_phase_events)
        self._cur_cpu_phase_ms.clear()
        self._cur_cuda_phase_events.clear()

        if cuda_phases and cuda_evt is None and torch.cuda.is_available():
            cur_stream = torch.cuda.current_stream(target_dev)
            cuda_evt = torch.cuda.Event(enable_timing=False)
            cuda_evt.record(cur_stream)

        self._pending.append(
            _PendingStagedStep(
                step=step_i,
                family=fam,
                fm8_bucket=fm8_id,
                keys=tuple(keys),
                cpu_buffer=slot_buf,
                cuda_event=cuda_evt,
                extra_scalars=extra,
                cpu_phase_ms=cpu_phases,
                cuda_phase_events=cuda_phases,
                batch_samples=batch_samples,
                world_steps=world_steps,
                step_wall_ms=step_wall_ms,
            )
        )
        self.collected_steps += 1

        if force_flush or len(self._pending) >= self.config.flush_every:
            return self.flush()
        return None

    def flush(self, *, fsync_ledger: bool = False) -> list[dict[str, Any]]:
        """Drain all staged steps (multi-stream safe; 1 host sync on single stream)."""
        if not self.enabled or not self._pending:
            return []

        pending = self._pending
        self._pending = []

        # Synchronize the newest CUDA event unconditionally (deterministic 1 host sync on a
        # single stream even for fast tiny kernels), then verify EVERY remaining CUDA event and
        # phase end-event in strict reverse order via `not evt.query()` so multi-stream,
        # re-entrant/out-of-order phase timers, cross-GPU stream-0, and pointer reuse cannot race.
        did_sync_any = False
        for item in reversed(pending):
            if item.cuda_event is not None and (not did_sync_any or not item.cuda_event.query()):
                item.cuda_event.synchronize()
                self.host_sync_count += 1
                did_sync_any = True
            for pairs in reversed(list(item.cuda_phase_events.values())):
                for _s_evt, e_evt in reversed(pairs):
                    if not did_sync_any or not e_evt.query():
                        e_evt.synchronize()
                        self.host_sync_count += 1
                        did_sync_any = True
        self.flush_count += 1

        flushed: list[dict[str, Any]] = []
        for idx, item in enumerate(pending):
            try:
                metrics: dict[str, Any] = dict(item.extra_scalars)
                if item.keys:
                    vals = item.cpu_buffer.detach().numpy().tolist()
                    for k, v in zip(item.keys, vals, strict=True):
                        metrics[k] = float(v)

                phase_ms: dict[str, float] = dict(item.cpu_phase_ms)
                for p_name, pairs in item.cuda_phase_events.items():
                    ms_sum = math.fsum(float(s.elapsed_time(e)) for s, e in pairs)
                    phase_ms[p_name] = phase_ms.get(p_name, 0.0) + max(0.0, ms_sum)

                # Update FP64 Welford accumulators
                nonfinite_keys: list[str] = []
                for k, v in metrics.items():
                    if isinstance(v, (bool, np.bool_)) or not isinstance(
                        v, (int, float, np.integer, np.floating)
                    ):
                        continue
                    fv = float(v)
                    stat_acc = self._stats.get(k)
                    if stat_acc is None:
                        stat_acc = OnlineWelfordFP64(
                            strict_finite=False,
                            track_quantiles=self.config.track_quantiles,
                            quantile_bins=self.config.quantile_bins,
                        )
                        self._stats[k] = stat_acc
                    stat_acc.update(fv)
                    if not math.isfinite(fv):
                        nonfinite_keys.append(k)

                hw: dict[str, Any] | None = None
                if self.config.include_hardware_on_flush and (
                    idx == len(pending) - 1 or phase_ms or item.batch_samples is not None
                ):
                    hw = self.hw_monitor.snapshot(
                        step=item.step,
                        step_ms_breakdown=phase_ms or None,
                        batch_samples=item.batch_samples,
                        world_steps=item.world_steps,
                        step_wall_ms=item.step_wall_ms,
                    )

                rec: dict[str, Any] = {
                    "step": item.step,
                    "family": item.family,
                    "fm8_bucket": item.fm8_bucket,
                    "slot_id": self.config.slot_id,
                    "max_parallel": self.config.max_parallel,
                    "metrics": metrics,
                }
                if phase_ms:
                    rec["step_ms_breakdown"] = {**phase_ms, "total": math.fsum(phase_ms.values())}
                if hw is not None:
                    rec["hardware"] = hw

                if self.ledger is not None:
                    self.ledger.append(event_type="step_telemetry", payload=rec)

                self._flushed_records.append(rec)
                self._total_flushed_count += 1
                flushed.append(_clone_json_value(rec))

                # Post-flush anomaly checks via AnomalyCircuitBreaker
                if self.breaker is not None:
                    has_frac_nf = any(
                        isinstance(metrics.get(fk), float)
                        and math.isfinite(metrics[fk])
                        and metrics[fk] < 1.0
                        for fk in (
                            "param_all_finite",
                            "grad_all_finite",
                            "param_finite_frac",
                            "grad_finite_frac",
                        )
                    )
                    if nonfinite_keys or has_frac_nf:
                        self.breaker.trip(
                            trigger_code=TriggerCode.NAN_OR_INF,
                            offending_module=f"step_telemetry.{item.family}",
                            step=item.step,
                            reason=f"Non-finite staged telemetry keys={nonfinite_keys}",
                            family=item.family,
                            fm8_bucket=item.fm8_bucket,
                            metrics=metrics,
                        )
                    else:
                        gn = metrics.get("grad_l2_norm")
                        if (
                            isinstance(gn, float)
                            and math.isfinite(gn)
                            and gn > self.config.grad_explosion_threshold
                        ):
                            self.breaker.trip(
                                trigger_code=TriggerCode.GRAD_EXPLOSION,
                                offending_module=f"step_telemetry.{item.family}",
                                step=item.step,
                                reason=(
                                    f"grad_l2_norm={gn:.4e} > "
                                    f"{self.config.grad_explosion_threshold:.4e}"
                                ),
                                family=item.family,
                                fm8_bucket=item.fm8_bucket,
                                metrics=metrics,
                            )
            except BaseException:
                # Preserve remaining already-synced staged steps (detach cloned CPU buffers so
                # staging pool recycling cannot overwrite them!).
                remaining = pending[idx + 1 :]
                for rem_item in remaining:
                    rem_item.cpu_buffer = rem_item.cpu_buffer.clone()
                    rem_item.cuda_event = None
                self._pending = remaining + self._pending
                raise

        if self.ledger is not None and fsync_ledger:
            self.ledger.flush(fsync=True)
        return flushed

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def metric_summary(self) -> dict[str, dict[str, Any]]:
        return {k: acc.to_dict() for k, acc in sorted(self._stats.items())}

    def summarize(self) -> RunTelemetrySummary:
        """Build a deterministic ``RunTelemetrySummary`` with explicit ring-truncation honesty."""
        agg = TraceSummaryAggregator(track_quantiles=self.config.track_quantiles)
        if self.ledger is not None:
            ring_items = self.ledger.ring_snapshot()
            emitted = self.ledger.seq
            head_hash = self.ledger.head_hash
            for entry in ring_items:
                agg.ingest_envelope(entry)
            is_trunc = len(ring_items) < emitted
            return agg.build(
                ledger_head_hash=head_hash,
                verified=not is_trunc,
                total_events_emitted=emitted,
                truncated=is_trunc,
                trigger_counts_override=(
                    self.breaker.trigger_counts if self.breaker is not None else None
                ),
            )
        recs = list(self._flushed_records)
        emitted = self._total_flushed_count
        for rec in recs:
            agg.ingest_step_payload(rec)
        is_trunc = len(recs) < emitted
        return agg.build(
            ledger_head_hash=GENESIS_HASH,
            verified=not is_trunc,
            total_events_emitted=emitted,
            truncated=is_trunc,
            trigger_counts_override=(
                self.breaker.trigger_counts if self.breaker is not None else None
            ),
        )


# ---------------------------------------------------------------------------
# 5. Summary Aggregator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunTelemetrySummary:
    """Immutable deterministic run-level telemetry summary with canonical SHA-256 digest."""

    schema_version: str
    entry_count: int
    total_events_emitted: int
    truncated: bool
    step_count: int
    verified: bool
    ledger_head_hash: str
    event_type_counts: Mapping[str, int]
    family_counts: Mapping[str, int]
    fm8_bucket_counts: Mapping[str, int]
    slot_counts: Mapping[str, int]
    trigger_counts: Mapping[str, int]
    metrics: Mapping[str, Mapping[str, Any]]
    peak_vram_allocated_mib: float
    peak_cpu_rss_mib: float
    summary_sha256: str

    def __post_init__(self) -> None:
        for fname in (
            "event_type_counts",
            "family_counts",
            "fm8_bucket_counts",
            "slot_counts",
            "trigger_counts",
            "metrics",
        ):
            object.__setattr__(self, fname, _freeze_json_value(getattr(self, fname)))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mutable plain-dict copy of the summary."""
        return {
            "schema_version": self.schema_version,
            "entry_count": self.entry_count,
            "total_events_emitted": self.total_events_emitted,
            "truncated": self.truncated,
            "step_count": self.step_count,
            "verified": self.verified,
            "ledger_head_hash": self.ledger_head_hash,
            "event_type_counts": _unfreeze_json_value(self.event_type_counts),
            "family_counts": _unfreeze_json_value(self.family_counts),
            "fm8_bucket_counts": _unfreeze_json_value(self.fm8_bucket_counts),
            "slot_counts": _unfreeze_json_value(self.slot_counts),
            "trigger_counts": _unfreeze_json_value(self.trigger_counts),
            "metrics": _unfreeze_json_value(self.metrics),
            "peak_vram_allocated_mib": self.peak_vram_allocated_mib,
            "peak_cpu_rss_mib": self.peak_cpu_rss_mib,
            "summary_sha256": self.summary_sha256,
        }


class TraceSummaryAggregator:
    """Aggregates verified JSONL trace ledgers or in-memory envelopes in exact ``FP64``."""

    def __init__(self, *, track_quantiles: bool = True, quantile_bins: int = 256) -> None:
        self._track_quantiles = _require_strict_bool(track_quantiles, "track_quantiles")
        self._quantile_bins = _require_strict_int(quantile_bins, "quantile_bins", min_value=8)
        self._entry_count: int = 0
        self._step_count: int = 0
        self._event_types: dict[str, int] = {}
        self._families: dict[str, int] = {}
        self._fm8_buckets: dict[str, int] = {}
        self._slots: dict[str, int] = {}
        self._triggers: dict[str, int] = {c.value: 0 for c in TriggerCode}
        self._metrics: dict[str, OnlineWelfordFP64] = {}
        self._peak_vram_mib: float = 0.0
        self._peak_rss_mib: float = 0.0

    def _add_metric(self, key: str, value: Any) -> None:
        if isinstance(value, (bool, np.bool_)):
            return
        if isinstance(value, (int, float, np.integer, np.floating)):
            fv = float(value)
        elif value in (IEEE_TAG_NAN, IEEE_TAG_POS_INF, IEEE_TAG_NEG_INF):
            fv = (
                math.nan
                if value == IEEE_TAG_NAN
                else (math.inf if value == IEEE_TAG_POS_INF else -math.inf)
            )
        else:
            return
        acc = self._metrics.get(key)
        if acc is None:
            acc = OnlineWelfordFP64(
                strict_finite=False,
                track_quantiles=self._track_quantiles,
                quantile_bins=self._quantile_bins,
            )
            self._metrics[key] = acc
        acc.update(fv)

    def ingest_step_payload(self, payload: Mapping[str, Any]) -> None:
        self._entry_count += 1
        self._step_count += 1
        fam = payload.get("family")
        if isinstance(fam, str):
            self._families[fam] = self._families.get(fam, 0) + 1
        bucket = payload.get("fm8_bucket")
        if bucket is not None:
            bk = str(bucket)
            self._fm8_buckets[bk] = self._fm8_buckets.get(bk, 0) + 1
        slot = payload.get("slot_id")
        if slot is not None:
            sk = str(slot)
            self._slots[sk] = self._slots.get(sk, 0) + 1
        metrics = payload.get("metrics")
        if isinstance(metrics, Mapping):
            for k, v in metrics.items():
                self._add_metric(str(k), v)
        hw = payload.get("hardware")
        if isinstance(hw, Mapping):
            vram = hw.get("vram_peak_allocated_mib")
            if isinstance(vram, (int, float)) and math.isfinite(vram):
                self._peak_vram_mib = max(self._peak_vram_mib, float(vram))
            rss = hw.get("cpu_peak_rss_mib")
            if isinstance(rss, (int, float)) and math.isfinite(rss):
                self._peak_rss_mib = max(self._peak_rss_mib, float(rss))
            for k in ("samples_per_sec", "world_steps_per_sec"):
                if hw.get(k) is not None:
                    self._add_metric(f"hw.{k}", hw[k])
        bd = payload.get("step_ms_breakdown")
        if isinstance(bd, Mapping):
            for k, v in bd.items():
                self._add_metric(f"phase_ms.{k}", v)

    def ingest_envelope(self, envelope: Mapping[str, Any]) -> None:
        ev_type = str(envelope.get("event_type", "unknown"))
        self._event_types[ev_type] = self._event_types.get(ev_type, 0) + 1
        slot = envelope.get("slot_id")
        payload = envelope.get("payload")
        if ev_type == "step_telemetry" and isinstance(payload, Mapping):
            self.ingest_step_payload(payload)
            return
        self._entry_count += 1
        if slot is not None:
            sk = str(slot)
            self._slots[sk] = self._slots.get(sk, 0) + 1
        if isinstance(payload, Mapping):
            fam = payload.get("family")
            if isinstance(fam, str):
                self._families[fam] = self._families.get(fam, 0) + 1
            bucket = payload.get("fm8_bucket")
            if bucket is not None:
                bk = str(bucket)
                self._fm8_buckets[bk] = self._fm8_buckets.get(bk, 0) + 1
            if ev_type == "circuit_breaker":
                tc = payload.get("trigger_code")
                if isinstance(tc, str):
                    self._triggers[tc] = self._triggers.get(tc, 0) + 1
            for k, v in payload.items():
                if k not in ("step", "fm8_bucket", "slot_id", "max_parallel", "seed"):
                    self._add_metric(f"{ev_type}.{k}", v)

    def build(
        self,
        *,
        ledger_head_hash: str = GENESIS_HASH,
        verified: bool = True,
        total_events_emitted: int | None = None,
        truncated: bool | None = None,
        trigger_counts_override: Mapping[str, int] | None = None,
    ) -> RunTelemetrySummary:
        trig = (
            dict(trigger_counts_override)
            if trigger_counts_override is not None
            else dict(self._triggers)
        )
        eff_total = (
            self._entry_count
            if total_events_emitted is None
            else _require_strict_int(total_events_emitted, "total_events_emitted", min_value=0)
        )
        eff_trunc = (
            eff_total > self._entry_count
            if truncated is None
            else _require_strict_bool(truncated, "truncated")
        )
        body = {
            "schema_version": V15_OBSERVABILITY_SCHEMA_VERSION,
            "entry_count": self._entry_count,
            "total_events_emitted": eff_total,
            "truncated": eff_trunc,
            "step_count": self._step_count,
            "verified": verified,
            "ledger_head_hash": ledger_head_hash,
            "event_type_counts": dict(sorted(self._event_types.items())),
            "family_counts": dict(sorted(self._families.items())),
            "fm8_bucket_counts": dict(sorted(self._fm8_buckets.items())),
            "slot_counts": dict(sorted(self._slots.items())),
            "trigger_counts": dict(sorted(trig.items())),
            "metrics": {k: acc.to_dict() for k, acc in sorted(self._metrics.items())},
            "peak_vram_allocated_mib": self._peak_vram_mib,
            "peak_cpu_rss_mib": self._peak_rss_mib,
        }
        digest = hashlib.sha256(
            canonical_json_dumps(body, nonfinite_mode="tag").encode("utf-8")
        ).hexdigest()
        return RunTelemetrySummary(summary_sha256=digest, **body)

    @classmethod
    def from_jsonl(
        cls,
        path: str | os.PathLike[str],
        *,
        allowed_root: str | os.PathLike[str] | None = None,
        verify: bool = True,
        track_quantiles: bool = True,
    ) -> RunTelemetrySummary:
        """Load, verify (fail-closed), and summarize a JSONL ledger via a SINGLE atomic open."""
        root = (
            validate_safe_path(allowed_root, allow_directory=True)
            if allowed_root is not None
            else None
        )
        checked = validate_safe_path(path, allowed_root=root, allow_directory=False)
        raw_bytes, file_digest = _read_all_regular_nofollow(checked, allowed_root=root)

        agg = cls(track_quantiles=track_quantiles)
        head_hash = GENESIS_HASH
        if verify:
            ver, envelopes = _verify_trace_ledger_bytes(
                raw_bytes,
                file_digest,
                str(checked),
                collect_envelopes=True,
            )
            if not ver.ok:
                raise ValueError(
                    f"Trace ledger verification failed at line {ver.first_bad_line}: "
                    f"{ver.reason} ({ver.detail})"
                )
            head_hash = ver.head_hash
            for env in envelopes:
                agg.ingest_envelope(env)
        else:
            for raw_line in raw_bytes.decode("utf-8").splitlines():
                if not raw_line.strip():
                    continue
                env = canonical_json_loads(raw_line)
                agg.ingest_envelope(env)
                if isinstance(env, dict) and isinstance(env.get("entry_hash"), str):
                    head_hash = env["entry_hash"]
        return agg.build(
            ledger_head_hash=head_hash,
            verified=verify,
            total_events_emitted=agg._entry_count,
            truncated=False,
        )


# ---------------------------------------------------------------------------
# 6. Wave-4 Opt-In Zero-Host-Sync Observability Tracing Hub (#2904 §2.3)
# ---------------------------------------------------------------------------

BIT_NAN_LOSS: int = 0x0001
BIT_NAN_GRAD: int = 0x0002
BIT_GRAD_SPIKE: int = 0x0004
BIT_STEP_REJECTED: int = 0x0008
BIT_NAN_ALPHA: int = 0x0010
BIT_NAN_QUANTILE: int = 0x0020
BIT_FM8_ILLEGAL: int = 0x0040
BIT_FM8_ALL_PAD: int = 0x0080
BIT_ERATAG_INVALID: int = 0x0100
BIT_ERATAG_ALL_ABSENT: int = 0x0200
BIT_MODE_A_SEAL_OR_OVF: int = 0x0400
BIT_FAMO_ROLLBACK: int = 0x0800
BIT_WAVE3_NUMERICAL: int = 0x1000
BIT_QUANTILE_CROSSING: int = 0x2000
BIT_SO2_ORTHO_DRIFT: int = 0x4000
BIT_PRECISION_1934: int = 0x8000

_FAULT_BIT_SPECS: tuple[tuple[int, str, TriggerCode | None], ...] = (
    (BIT_NAN_LOSS, "BIT_NAN_LOSS", TriggerCode.NAN_OR_INF),
    (BIT_NAN_GRAD, "BIT_NAN_GRAD", TriggerCode.NAN_OR_INF),
    (BIT_GRAD_SPIKE, "BIT_GRAD_SPIKE", TriggerCode.GRAD_EXPLOSION),
    (BIT_STEP_REJECTED, "BIT_STEP_REJECTED", None),
    (BIT_NAN_ALPHA, "BIT_NAN_ALPHA", TriggerCode.NAN_OR_INF),
    (BIT_NAN_QUANTILE, "BIT_NAN_QUANTILE", TriggerCode.NAN_OR_INF),
    (BIT_FM8_ILLEGAL, "BIT_FM8_ILLEGAL", TriggerCode.FM8_ISOLATION_BREACH),
    (BIT_FM8_ALL_PAD, "BIT_FM8_ALL_PAD", None),
    (BIT_ERATAG_INVALID, "BIT_ERATAG_INVALID", None),
    (BIT_ERATAG_ALL_ABSENT, "BIT_ERATAG_ALL_ABSENT", None),
    (BIT_MODE_A_SEAL_OR_OVF, "BIT_MODE_A_SEAL_OR_OVF", TriggerCode.MODE_B_LEAK),
    (BIT_FAMO_ROLLBACK, "BIT_FAMO_ROLLBACK", None),
    (BIT_WAVE3_NUMERICAL, "BIT_WAVE3_NUMERICAL", TriggerCode.NAN_OR_INF),
    (BIT_QUANTILE_CROSSING, "BIT_QUANTILE_CROSSING", TriggerCode.QUANTILE_CROSSING),
    (BIT_SO2_ORTHO_DRIFT, "BIT_SO2_ORTHO_DRIFT", TriggerCode.SO2_DRIFT),
    (BIT_PRECISION_1934, "BIT_PRECISION_1934", TriggerCode.PRECISION_BREACH_1934),
)

_TRACE_HUB_PHASE_ALIASES: dict[str, str] = {
    "data": "data",
    "h2d": "data",
    "fwd": "fwd",
    "forward": "fwd",
    "loss": "fwd",
    "bwd": "bwd",
    "backward": "bwd",
    "opt": "opt",
    "step": "opt",
    "optimizer": "opt",
    "telemetry": "telemetry",
}


def decode_v15_trace_fault_bits(bits: int) -> list[str]:
    """Decode a 16-bit ``V15ZeroSyncTraceHub`` fault bitmask into canonical flag names."""
    bits_i = _require_strict_int(bits, "bits", min_value=0)
    return [name for mask, name, _trig in _FAULT_BIT_SPECS if (bits_i & mask) != 0]


@dataclass(frozen=True)
class V15TraceHubConfig:
    """Opt-in configuration for ``V15ZeroSyncTraceHub`` (``enabled=False`` => 0.000e+00 no-op)."""

    enabled: bool = False
    run_id: str = "v15_trace_hub"
    rung: RungId | str = RungId.RUNG1
    ledger_path: Path | str | None = None
    allowed_root: Path | str | None = None
    snapshot_dir: Path | str | None = None
    family: str = "F1"
    mode: TraceMode | DataMode | str = TraceMode.MODE_A_DEV
    slot_id: int = 0
    max_parallel: int = 1
    flush_every: int = 16
    grad_spike_threshold: float = 1e4
    strict_circuit_breaker: bool = False
    check_runtime_1934: bool = True

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        if type(self.run_id) is not str or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty str")
        object.__setattr__(self, "rung", coerce_rung_id(self.rung))
        object.__setattr__(self, "mode", coerce_trace_mode(self.mode))
        assert_canonical_family_id(self.family)
        sid, mp = validate_slot_policy(self.slot_id, self.max_parallel)
        object.__setattr__(self, "slot_id", sid)
        object.__setattr__(self, "max_parallel", mp)
        _require_strict_int(self.flush_every, "flush_every", min_value=1)
        _require_strict_float(self.grad_spike_threshold, "grad_spike_threshold", min_value=0.0)
        _require_strict_bool(self.strict_circuit_breaker, "strict_circuit_breaker")
        _require_strict_bool(self.check_runtime_1934, "check_runtime_1934")


class V15ZeroSyncTraceHub:
    """Zero-host-sync tracing hub bridging trainer, families, and Tier-B into V15 observability.

    Contract (#2904 §2.3):
      - ``enabled=False``: exact bit-for-bit no-op (``0.000e+00`` drift, ``0`` RNG advances,
        ``0`` tensor allocations, ``0`` file opens).
      - ``enabled=True``: accumulates 16-bit on-device ``int64`` fault bitmasks and ``[128]``
        ``FM-8`` / ``[3]`` ``EraTag`` ``scatter_add_`` counters with ``0`` inner-loop host syncs,
        draining at ``flush_every`` / epoch boundaries into ``StepTelemetryCollector``,
        ``HashChainedTraceLedger``, and ``AnomalyCircuitBreaker``.
    """

    def __init__(
        self,
        config: V15TraceHubConfig | None = None,
        *,
        ledger: HashChainedTraceLedger | None = None,
        breaker: AnomalyCircuitBreaker | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config if config is not None else V15TraceHubConfig()
        if not isinstance(self.config, V15TraceHubConfig):
            raise TypeError(
                f"config must be V15TraceHubConfig or None, got {type(self.config).__name__}"
            )
        self.enabled: bool = self.config.enabled
        self.device: torch.device | None = torch.device(device) if device is not None else None
        self.ledger: HashChainedTraceLedger | None = None
        self.breaker: AnomalyCircuitBreaker | None = None
        self.collector: StepTelemetryCollector | None = None
        self._single_zero_monitor: SingleZeroWakeUpMonitor | None = None
        self._buf_dev: torch.device | None = None
        self._step_fault_bits_i64: Tensor | None = None
        self._cum_fault_bits_i64: Tensor | None = None
        self._rejected_steps_i64: Tensor | None = None
        self._fm8_counts_i64: Tensor | None = None
        self._fm8_pad_i64: Tensor | None = None
        self._fm8_illegal_i64: Tensor | None = None
        self._era_counts_i64: Tensor | None = None
        self._era_invalid_i64: Tensor | None = None
        self._legal_fm8_lut_bool: Tensor | None = None
        self._last_step_seen: int = 0
        self._flushed_hub_records: list[dict[str, Any]] = []

        if not self.enabled:
            return

        if ledger is not None:
            self.ledger = ledger
        else:
            self.ledger = HashChainedTraceLedger(
                TraceLedgerConfig(
                    run_id=self.config.run_id,
                    rung=self.config.rung,
                    mode=self.config.mode,
                    slot_id=self.config.slot_id,
                    max_parallel=self.config.max_parallel,
                    path=self.config.ledger_path,
                    allowed_root=self.config.allowed_root,
                )
            )
        if breaker is not None:
            self.breaker = breaker
        else:
            self.breaker = AnomalyCircuitBreaker(
                CircuitBreakerConfig(
                    strict_raise=self.config.strict_circuit_breaker,
                    snapshot_dir=self.config.snapshot_dir,
                    allowed_root=self.config.allowed_root,
                    slot_id=self.config.slot_id,
                    max_parallel=self.config.max_parallel,
                ),
                ledger=self.ledger,
            )
        # StepTelemetryCollector stages device scalars asynchronously; #1934 check runs once at
        # hub init + once per flush() (never walking all parameters every inner step).
        self.collector = StepTelemetryCollector(
            StepTelemetryConfig(
                enabled=True,
                collect_every=1,
                flush_every=self.config.flush_every,
                slot_id=self.config.slot_id,
                max_parallel=self.config.max_parallel,
                default_family=self.config.family,
                check_runtime_1934=False,
                grad_explosion_threshold=1e300,
                include_hardware_on_flush=True,
            ),
            ledger=self.ledger,
            breaker=None,
            device=self.device,
        )
        if self.device is not None:
            self._ensure_device_buffers(self.device)
        if self.config.check_runtime_1934:
            self._check_1934_policy(step=0)

    def _ensure_device_buffers(self, dev: torch.device) -> None:
        if self._buf_dev == dev and self._step_fault_bits_i64 is not None:
            return
        with torch.no_grad():
            lut = torch.zeros((128,), dtype=torch.bool, device=dev)
            for pid in LEGAL_FM8_PARTITION_IDS:
                lut[int(pid)] = True
            if self._buf_dev is None or self._step_fault_bits_i64 is None:
                self._step_fault_bits_i64 = torch.zeros((), dtype=torch.int64, device=dev)
                self._cum_fault_bits_i64 = torch.zeros((), dtype=torch.int64, device=dev)
                self._rejected_steps_i64 = torch.zeros((), dtype=torch.int64, device=dev)
                self._fm8_counts_i64 = torch.zeros((128,), dtype=torch.int64, device=dev)
                self._fm8_pad_i64 = torch.zeros((), dtype=torch.int64, device=dev)
                self._fm8_illegal_i64 = torch.zeros((), dtype=torch.int64, device=dev)
                self._era_counts_i64 = torch.zeros((3,), dtype=torch.int64, device=dev)
                self._era_invalid_i64 = torch.zeros((), dtype=torch.int64, device=dev)
            else:
                if (
                    self._cum_fault_bits_i64 is None
                    or self._rejected_steps_i64 is None
                    or self._fm8_counts_i64 is None
                    or self._fm8_pad_i64 is None
                    or self._fm8_illegal_i64 is None
                    or self._era_counts_i64 is None
                    or self._era_invalid_i64 is None
                ):
                    raise RuntimeError("V15ZeroSyncTraceHub internal buffer invariant violated")
                self._step_fault_bits_i64 = self._step_fault_bits_i64.to(device=dev)
                self._cum_fault_bits_i64 = self._cum_fault_bits_i64.to(device=dev)
                self._rejected_steps_i64 = self._rejected_steps_i64.to(device=dev)
                self._fm8_counts_i64 = self._fm8_counts_i64.to(device=dev)
                self._fm8_pad_i64 = self._fm8_pad_i64.to(device=dev)
                self._fm8_illegal_i64 = self._fm8_illegal_i64.to(device=dev)
                self._era_counts_i64 = self._era_counts_i64.to(device=dev)
                self._era_invalid_i64 = self._era_invalid_i64.to(device=dev)
            self._legal_fm8_lut_bool = lut
            self._buf_dev = dev

    def _check_1934_policy(self, *, step: int, module: nn.Module | None = None) -> bool:
        if not self.enabled or not self.config.check_runtime_1934:
            return True
        rt_dev = self._buf_dev if self._buf_dev is not None else self.device
        try:
            assert_strict_ieee_fp32_runtime(rt_dev)
            if module is not None:
                assert_module_params_fp32(module, check_grads=True, check_floating_buffers=True)
            return True
        except PrecisionBreach1934Error as exc:
            if self._cum_fault_bits_i64 is not None:
                with torch.no_grad():
                    self._cum_fault_bits_i64.bitwise_or_(BIT_PRECISION_1934)
            if self.breaker is not None:
                self.breaker.trip(
                    trigger_code=TriggerCode.PRECISION_BREACH_1934,
                    offending_module=(
                        type(module).__name__
                        if module is not None
                        else f"trace_hub.{self.config.family}"
                    ),
                    step=step,
                    reason=str(exc),
                    family=self.config.family,
                    module=module,
                    device=rt_dev,
                )
                return False
            raise

    def phase(
        self, name: str, *, is_cuda: bool | None = None
    ) -> _NoOpContextManager | _CpuPhaseTimer | _CudaPhaseTimer:
        """Time a step phase when enabled; returns singleton ``_NOOP_CTX`` when disabled."""
        if not self.enabled or self.collector is None:
            return _NOOP_CTX
        if type(name) is not str or name not in _TRACE_HUB_PHASE_ALIASES:
            raise ValueError(
                f"Unknown phase {name!r}; expected one of {tuple(_TRACE_HUB_PHASE_ALIASES)}"
            )
        return self.collector.phase_timer(_TRACE_HUB_PHASE_ALIASES[name], is_cuda=is_cuda)

    def register_single_zero_param(
        self, name: str, param: Tensor, *, family: str | None = None
    ) -> None:
        """Register a ``Single-Zero`` ``W_out = 0`` parameter for epoch wake-up verification."""
        if not self.enabled:
            return
        if self._single_zero_monitor is None:
            self._single_zero_monitor = SingleZeroWakeUpMonitor(
                max_silent_steps=3, breaker=self.breaker
            )
        fam = self.config.family if family is None else family
        self._single_zero_monitor.register(name, param, family=fam)

    @torch.no_grad()
    def record_fault_bit_nosync(self, mask: int, condition_t: Tensor) -> None:
        """Pure on-device fault-bit latch (``0`` ``.item()`` / host syncs)."""
        if not self.enabled:
            return
        mask_i = _require_strict_int(mask, "mask", min_value=1, max_value=0xFFFF)
        if not isinstance(condition_t, Tensor):
            raise TypeError(f"condition_t must be a torch.Tensor, got {type(condition_t).__name__}")
        self._ensure_device_buffers(condition_t.device)
        if self._step_fault_bits_i64 is None or self._cum_fault_bits_i64 is None:
            raise RuntimeError("V15ZeroSyncTraceHub device fault buffers not initialized")
        cond_b = condition_t.any() if condition_t.dtype == torch.bool else (condition_t != 0).any()
        bit_v = cond_b.to(dtype=torch.int64) * mask_i
        self._step_fault_bits_i64.bitwise_or_(bit_v)
        self._cum_fault_bits_i64.bitwise_or_(bit_v)

    @torch.no_grad()
    def record_fm8_and_era_nosync(
        self,
        fm8_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
    ) -> None:
        """Pure on-device ``scatter_add_`` into ``[128]`` ``FM-8`` & ``[3]`` ``EraTag`` counters."""
        if not self.enabled:
            return
        ref_t = fm8_ids if isinstance(fm8_ids, Tensor) else era_tags
        if not isinstance(ref_t, Tensor):
            return
        self._ensure_device_buffers(ref_t.device)
        if (
            self._fm8_counts_i64 is None
            or self._fm8_pad_i64 is None
            or self._fm8_illegal_i64 is None
            or self._era_counts_i64 is None
            or self._era_invalid_i64 is None
            or self._legal_fm8_lut_bool is None
        ):
            raise RuntimeError("V15ZeroSyncTraceHub counter buffers not initialized")

        if fm8_ids is not None:
            if not isinstance(fm8_ids, Tensor):
                raise TypeError(f"fm8_ids must be Tensor or None, got {type(fm8_ids).__name__}")
            if fm8_ids.is_floating_point() or fm8_ids.is_complex() or fm8_ids.dtype == torch.bool:
                raise TypeError(f"fm8_ids must be integer Tensor, got {fm8_ids.dtype}")
            p = fm8_ids.to(device=self._buf_dev, dtype=torch.int64).reshape(-1)
            if p.numel() > 0:
                is_pad = p == -1
                in_128 = (p >= 0) & (p < 128)
                p_clamped = torch.where(in_128, p, torch.zeros_like(p))
                is_legal = in_128 & self._legal_fm8_lut_bool[p_clamped]
                is_illegal = (~is_pad) & (~is_legal)
                self._fm8_counts_i64.scatter_add_(0, p_clamped, is_legal.to(dtype=torch.int64))
                self._fm8_pad_i64.add_(is_pad.sum(dtype=torch.int64))
                self._fm8_illegal_i64.add_(is_illegal.sum(dtype=torch.int64))
                self.record_fault_bit_nosync(BIT_FM8_ILLEGAL, is_illegal)
                self.record_fault_bit_nosync(BIT_FM8_ALL_PAD, ~is_legal.any())

        if era_tags is not None:
            if not isinstance(era_tags, Tensor):
                raise TypeError(f"era_tags must be Tensor or None, got {type(era_tags).__name__}")
            if (
                era_tags.is_floating_point()
                or era_tags.is_complex()
                or era_tags.dtype == torch.bool
            ):
                raise TypeError(f"era_tags must be integer Tensor, got {era_tags.dtype}")
            e = era_tags.to(device=self._buf_dev, dtype=torch.int64).reshape(-1)
            if e.numel() > 0:
                is_valid = (e >= -1) & (e <= 1)
                is_invalid = ~is_valid
                e_idx = torch.where(is_valid, e + 1, torch.zeros_like(e))
                self._era_counts_i64.scatter_add_(0, e_idx, is_valid.to(dtype=torch.int64))
                self._era_invalid_i64.add_(is_invalid.sum(dtype=torch.int64))
                self.record_fault_bit_nosync(BIT_ERATAG_INVALID, is_invalid)
                self.record_fault_bit_nosync(BIT_ERATAG_ALL_ABSENT, ~((e >= 0) & is_valid).any())

    @torch.no_grad()
    def commit_step_nosync(
        self,
        *,
        step: int,
        loss_ok: Tensor,
        gn_f: Tensor,
        ok_step_b: Tensor,
        loss_val: Tensor | None = None,
        extra_device_scalars: Mapping[str, Tensor] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Stage step metrics + 16-bit fault mask into ``StepTelemetryCollector`` (0 syncs)."""
        if not self.enabled or self.collector is None:
            return None
        step_i = _require_strict_int(step, "step", min_value=0)
        for nm, t_arg in (("loss_ok", loss_ok), ("gn_f", gn_f), ("ok_step_b", ok_step_b)):
            if not isinstance(t_arg, Tensor):
                raise TypeError(f"{nm} must be a torch.Tensor, got {type(t_arg).__name__}")
        dev = gn_f.device
        self._ensure_device_buffers(dev)
        if self._step_fault_bits_i64 is None or self._rejected_steps_i64 is None:
            raise RuntimeError("V15ZeroSyncTraceHub step buffers not initialized")

        loss_ok_b = (
            loss_ok.reshape(())
            if loss_ok.dtype == torch.bool
            else (loss_ok.to(device=dev) != 0).reshape(())
        ).to(device=dev)
        ok_b = (
            ok_step_b.reshape(())
            if ok_step_b.dtype == torch.bool
            else (ok_step_b.to(device=dev) != 0).reshape(())
        ).to(device=dev)
        gn_64 = gn_f.detach().reshape(()).to(device=dev, dtype=torch.float64)
        gn_fin = torch.isfinite(gn_64)

        self.record_fault_bit_nosync(BIT_NAN_LOSS, ~loss_ok_b)
        self.record_fault_bit_nosync(BIT_NAN_GRAD, ~gn_fin)
        self.record_fault_bit_nosync(
            BIT_GRAD_SPIKE, gn_fin & (gn_64 > float(self.config.grad_spike_threshold))
        )
        self.record_fault_bit_nosync(BIT_STEP_REJECTED, ~ok_b)

        rej_inc = (~ok_b).to(dtype=torch.int64)
        self._rejected_steps_i64.add_(rej_inc)
        self._last_step_seen = step_i

        staged: dict[str, Tensor] = {
            "fault_bits": self._step_fault_bits_i64.to(dtype=torch.float64),
            "step_rejected": rej_inc.to(dtype=torch.float64),
            "rejected_steps_cum": self._rejected_steps_i64.to(dtype=torch.float64),
            "loss_ok": loss_ok_b.to(dtype=torch.float64),
            "grad_l2_norm": torch.where(gn_fin, gn_64, torch.zeros_like(gn_64)),
        }
        if loss_val is not None:
            if not isinstance(loss_val, Tensor):
                raise TypeError(f"loss_val must be Tensor or None, got {type(loss_val).__name__}")
            lv_64 = loss_val.detach().reshape(()).to(device=dev, dtype=torch.float64)
            lv_fin = torch.isfinite(lv_64)
            self.record_fault_bit_nosync(BIT_NAN_LOSS, ~lv_fin)
            staged["fault_bits"] = self._step_fault_bits_i64.to(dtype=torch.float64)
            staged["loss"] = torch.where(lv_fin, lv_64, torch.zeros_like(lv_64))
        if extra_device_scalars is not None:
            for k, v in extra_device_scalars.items():
                if not isinstance(v, Tensor):
                    raise TypeError(
                        f"extra_device_scalars[{k!r}] must be Tensor, got {type(v).__name__}"
                    )
                v64 = v.detach().reshape(()).to(device=dev, dtype=torch.float64)
                staged[str(k)] = torch.where(torch.isfinite(v64), v64, torch.zeros_like(v64))

        # Stage asynchronously into pinned ring without flushing yet so we reset _step_fault_bits
        # cleanly on-device and dispatch breaker triggers from exact 16-bit fault codes on flush().
        _ = self.collector.record_step(
            step=step_i,
            tensor_scalars=staged,
            family=self.config.family,
            force_collect=True,
            force_flush=False,
        )
        self._step_fault_bits_i64.zero_()

        if self.collector.pending_count >= self.config.flush_every:
            return self.flush()
        return None

    def flush(self, *, fsync_ledger: bool = False) -> list[dict[str, Any]]:
        """Drain pending staged steps, run #1934 check once, and dispatch breaker fault bits."""
        if not self.enabled or self.collector is None:
            return []
        self._check_1934_policy(step=self._last_step_seen)
        flushed = self.collector.flush(fsync_ledger=fsync_ledger)
        for rec in flushed:
            metrics = rec.get("metrics")
            if not isinstance(metrics, dict):
                continue
            bits_i = int(round(float(metrics.get("fault_bits", 0.0))))
            names = decode_v15_trace_fault_bits(max(0, bits_i))
            rec["fault_bits"] = bits_i
            rec["fault_bits_hex"] = f"0x{bits_i:04x}"
            rec["fault_names"] = names
            if self.breaker is not None and bits_i != 0:
                fired_codes: set[TriggerCode] = set()
                for mask, bit_name, trig in _FAULT_BIT_SPECS:
                    if trig is None or (bits_i & mask) == 0 or trig in fired_codes:
                        continue
                    fired_codes.add(trig)
                    self.breaker.trip(
                        trigger_code=trig,
                        offending_module=f"trace_hub.{self.config.family}.{bit_name}",
                        step=int(rec.get("step", self._last_step_seen)),
                        reason=f"On-device fault bit {bit_name} (0x{mask:04x}) latched",
                        family=self.config.family,
                        metrics=metrics,
                    )
        self._flushed_hub_records.extend(flushed)
        return flushed

    def flush_epoch_observers(
        self,
        *,
        epoch: int,
        model: nn.Module | None = None,
        eval_summary: Mapping[str, Any] | None = None,
        rl_metrics: RLStepMetrics | None = None,
        quantiles_19q: Tensor | np.ndarray | None = None,
        so2_matrices: Tensor | np.ndarray | None = None,
        router_probs: Tensor | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Epoch-boundary drain + domain observers + hash-chained ledger summary (off hot path)."""
        epoch_i = _require_strict_int(epoch, "epoch", min_value=0)
        if not self.enabled or self.collector is None:
            return {"enabled": False, "epoch": epoch_i}

        flushed_now = self.flush()
        self._check_1934_policy(step=self._last_step_seen, module=model)

        cum_bits = 0
        rejected_total = 0
        fm8_hist: dict[str, int] = {}
        fm8_pad = 0
        fm8_illegal = 0
        era_counts = {"absent": 0, "stale_pit": 0, "fresh": 0, "invalid": 0}
        if (
            self._cum_fault_bits_i64 is not None
            and self._rejected_steps_i64 is not None
            and self._fm8_counts_i64 is not None
            and self._fm8_pad_i64 is not None
            and self._fm8_illegal_i64 is not None
            and self._era_counts_i64 is not None
            and self._era_invalid_i64 is not None
        ):
            packed_host = (
                torch.cat(
                    [
                        self._cum_fault_bits_i64.reshape(1),
                        self._rejected_steps_i64.reshape(1),
                        self._fm8_pad_i64.reshape(1),
                        self._fm8_illegal_i64.reshape(1),
                        self._era_invalid_i64.reshape(1),
                        self._era_counts_i64.reshape(3),
                        self._fm8_counts_i64.reshape(128),
                    ],
                    dim=0,
                )
                .detach()
                .to(device="cpu")
                .numpy()
            )
            cum_bits = int(packed_host[0])
            rejected_total = int(packed_host[1])
            fm8_pad = int(packed_host[2])
            fm8_illegal = int(packed_host[3])
            era_counts["invalid"] = int(packed_host[4])
            era_counts["absent"] = int(packed_host[5])
            era_counts["stale_pit"] = int(packed_host[6])
            era_counts["fresh"] = int(packed_host[7])
            fm8_arr = packed_host[8:]
            for pid in LEGAL_FM8_PARTITION_IDS:
                cnt_p = int(fm8_arr[int(pid)])
                if cnt_p > 0:
                    fm8_hist[str(int(pid))] = cnt_p

        era_valid_tot = max(era_counts["absent"] + era_counts["stale_pit"] + era_counts["fresh"], 1)
        era_shares = {
            "absent": float(era_counts["absent"]) / float(era_valid_tot),
            "stale_pit": float(era_counts["stale_pit"]) / float(era_valid_tot),
            "fresh": float(era_counts["fresh"]) / float(era_valid_tot),
        }

        phase_ms: dict[str, float] = {}
        for rec in self._flushed_hub_records:
            bd = rec.get("step_ms_breakdown")
            if isinstance(bd, Mapping):
                for pk, pv in bd.items():
                    if isinstance(pv, (int, float)) and math.isfinite(pv):
                        phase_ms[str(pk)] = phase_ms.get(str(pk), 0.0) + float(pv)

        observers_out: dict[str, Any] = {}
        if self._single_zero_monitor is not None:
            observers_out["single_zero_wakeup"] = self._single_zero_monitor.step(epoch_i)
        if model is not None:
            gw_obs = GradientWeightObserver(default_family=self.config.family, breaker=self.breaker)
            observers_out["grad_weight"] = gw_obs.observe(model, step=epoch_i)
        if so2_matrices is not None:
            so2_obs = SymplecticSO2Observer(family=self.config.family, breaker=self.breaker)
            so2_t = (
                so2_matrices
                if isinstance(so2_matrices, Tensor)
                else torch.as_tensor(so2_matrices, dtype=torch.float64)
            )
            observers_out["so2"] = so2_obs.observe_matrices(so2_t, step=epoch_i)
        if router_probs is not None:
            rp_t = (
                router_probs
                if isinstance(router_probs, Tensor)
                else torch.as_tensor(router_probs, dtype=torch.float32)
            )
            if rp_t.ndim >= 1 and int(rp_t.shape[-1]) >= 1:
                moe_obs = MoERouterObserver(
                    num_experts=int(rp_t.shape[-1]),
                    family=self.config.family,
                    breaker=self.breaker,
                )
                observers_out["moe_router"] = moe_obs.observe(step=epoch_i, probs=rp_t)
        if quantiles_19q is not None:
            uc_obs = UncertaintyCalibrationObserver(family=self.config.family, breaker=self.breaker)
            observers_out["uncertainty_19q"] = uc_obs.observe(
                step=epoch_i, quantiles_19=quantiles_19q
            )
        if rl_metrics is not None:
            rl_obs = PostTrainRLObserver(breaker=self.breaker)
            observers_out["posttrain_rl"] = rl_obs.observe(rl_metrics)

        summary: dict[str, Any] = {
            "enabled": True,
            "epoch": epoch_i,
            "family": self.config.family,
            "flushed_in_call": len(flushed_now),
            "collected_steps": self.collector.collected_steps,
            "rejected_steps": rejected_total,
            "fault_bits": cum_bits,
            "fault_bits_hex": f"0x{cum_bits:04x}",
            "fault_names": decode_v15_trace_fault_bits(max(0, cum_bits)),
            "fm8_histogram": fm8_hist,
            "fm8_pad_count": fm8_pad,
            "fm8_illegal_count": fm8_illegal,
            "era_tag_counts": era_counts,
            "era_tag_shares": era_shares,
            "phase_ms": phase_ms,
            "observers": observers_out,
        }
        if eval_summary is not None:
            summary["eval_summary"] = _sanitize_for_canonical_json(
                dict(eval_summary), nonfinite_mode="tag"
            )
        if self.ledger is not None:
            self.ledger.append(event_type="epoch_trace_hub_summary", payload=summary)
            self.ledger.flush(fsync=False)
        return summary


_ACTIVE_V15_TRACE_HUB: ContextVar[V15ZeroSyncTraceHub | None] = ContextVar(
    "_ACTIVE_V15_TRACE_HUB", default=None
)


def get_active_v15_trace_hub() -> V15ZeroSyncTraceHub | None:
    """Return the active enabled ``V15ZeroSyncTraceHub`` in the current context, or ``None``."""
    hub = _ACTIVE_V15_TRACE_HUB.get()
    if hub is not None and hub.enabled:
        return hub
    return None


@contextlib.contextmanager
def v15_trace_hub_context(
    hub: V15ZeroSyncTraceHub | None,
) -> Iterator[V15ZeroSyncTraceHub | None]:
    """Activate ``hub`` via ``ContextVar`` when enabled (exact no-op when ``None``/disabled)."""
    active = hub if (hub is not None and hub.enabled) else None
    token = _ACTIVE_V15_TRACE_HUB.set(active)
    try:
        yield active
    finally:
        _ACTIVE_V15_TRACE_HUB.reset(token)

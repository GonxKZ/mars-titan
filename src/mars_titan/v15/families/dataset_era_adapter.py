"""V15 Typed Dataset Era Adapter (`1926` & `2000`) with Mode A Seal & FM-8 Isolation.

Provides the strict typed tensor ingestion contract and additive-first ``[ERA_ABSENT]=-1``
modality-presence bridge shared across all 5 MARS-TITAN model families (`F1`–`F5`) for both:

- ``dataset_1926``: century US multi-era stream (`1926-01-01` -> `2023-12-31` in Mode A, or `HOY`
  in Mode B) with explicit ``[ERA_ABSENT]=-1`` flags and ``LabelAbsentReason.ERA_ABSENT`` codes
  for pre-1992 intraday and pre-2000 alternative streams (never silently zero-imputed as fresh).
- ``dataset_2000``: modern US + CN + CRYPTO multi-market stream (`2000-01-01` -> `2023-12-31` /
  `HOY`) with hard ``FM-8`` ``(market_id, instrument_type)`` partitioning.

Defense-in-depth guarantees:
1. Entry validation: strict dtypes (IEEE FP32/FP64 features, signed ``int64`` UTC nanosecond
   timestamps, integer ``asset_uid`` / ``market_id`` / ``instrument_type``), rejecting ``float16``
   / ``bfloat16`` and rejecting non-integer timestamps.
2. Mode A seal enforcement: ``DataMode.MODE_A_PRE2024`` raises ``ValueError`` immediately if ANY
   timestamp in ``decision_ts_ns``, ``label_avail_ts_ns``, or ``public_avail_ts_ns`` is
   ``>= 2024-01-01T00:00:00Z`` (``1_704_067_200_000_000_000`` ns).
3. Causal availability & maturity ordering: ``public_avail_ts_ns <= decision_ts_ns`` and active
   ``label_avail_ts_ns >= decision_ts_ns``.
4. Hard ``FM-8`` ``(market_id, instrument_type)`` partitioning & legal pairing validation.
5. Finite numeric invariants: zero silent ``NaN`` / ``Inf`` propagation in forward or backward.
6. Additive-first ``enabled=False => 0.000e+00`` bit-exact identity and Single-Zero ``W_out=0``
   initial residual perturbation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, IntEnum, StrEnum
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from mars_titan.v15.contracts.types import (
    DataMode,
    EraTag,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
)

# ---------------------------------------------------------------------------
# Canonical V15 Timestamps & Schema Constants (aligned with spec §§12.2-12.6)
# ---------------------------------------------------------------------------

V15_FAMILIES_SCHEMA_VERSION: str = "v15.families.1"

# Exact signed int64 UTC nanosecond boundaries (covering 1677..2262)
INT64_MIN: int = -(1 << 63)  # Canonical unknown-maturity / NaT sentinel
EARLIEST_VALID_TS_NS: int = -1_388_534_400_000_000_000  # 1926-01-01T00:00:00Z
CN_EXCHANGE_1990_START_TS_NS: int = 661_570_200_000_000_000  # 1990-12-19T01:30:00Z (XSHG open)
INTRADAY_1992_START_TS_NS: int = 694_224_000_000_000_000  # 1992-01-01T00:00:00Z
MODERN_2000_START_TS_NS: int = 946_684_800_000_000_000  # 2000-01-01T00:00:00Z
CN_INTRADAY_2006_START_TS_NS: int = 1_136_073_600_000_000_000  # 2006-01-01T00:00:00Z
CRYPTO_DAILY_2014_START_TS_NS: int = 1_388_534_400_000_000_000  # 2014-01-01T00:00:00Z (spot daily)
CRYPTO_2017_START_TS_NS: int = 1_483_228_800_000_000_000  # 2017-01-01T00:00:00Z (1m & derivs)
SEAL_CUTOFF_TS_NS: int = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
MAX_VALID_TS_NS: int = (
    1 << 62
)  # Exclusive upper bound preventing int64 subtraction overflow (INV-T1)

PADDING_ASSET_UID: int = -1
MAX_VALID_ASSET_UID: int = (1 << 62) - 1  # 0x3FFFFFFFFFFFFFFF (§12.2 62-bit canonical UID)
DEFAULT_LISTING_EPOCH_ID: int = 1
ERA_ABSENT_FLAG: int = -1
STALE_PIT_FLAG: int = 0
FRESH_FLAG: int = 1

# Canonical 8 modality streams spanning 1926..HOY
CANONICAL_MODALITY_STREAMS: tuple[str, ...] = (
    "prices_daily",  # 0: US 1926+, CN 1990-12-19+, CRYPTO 2014+
    "century_regime",  # 1: US 1926+
    "intraday_1m",  # 2: US 1992+, CN 2006+, CRYPTO 2017+ (ERA_ABSENT pre-1992)
    "macro_pit",  # 3: 1926+ ALFRED/NBER/Shiller PIT
    "fundamentals_pit",  # 4: modern 2000+ (ERA_ABSENT pre-2000)
    "news_events",  # 5: modern 2000+ (ERA_ABSENT pre-2000)
    "options_vol",  # 6: modern 2000+ (ERA_ABSENT pre-2000)
    "crypto_derivs",  # 7: CRYPTO 2017+ (ERA_ABSENT non-CRYPTO or pre-2017)
)

# 6-stream Unified2DatasetTape layout and exact 6 -> 8 index bridge (CE-CARBON-1D)
UNIFIED_6_MODALITY_STREAMS: tuple[str, ...] = (
    "prices_daily",  # 0 -> canonical 0
    "intraday_1m",  # 1 -> canonical 2
    "macro_pit",  # 2 -> canonical 3
    "fundamentals_pit",  # 3 -> canonical 4
    "news_events",  # 4 -> canonical 5
    "cross_market_utc",  # 5 (cross-market context stream; preserved outside US-only stream 1)
)
UNIFIED_6_TO_CANONICAL_8_MAP: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
)

INTRADAY_STREAM_IDX: int = 2
PRE2000_ALT_STREAM_INDICES: tuple[int, ...] = (4, 5, 6, 7)
CRYPTO_STREAM_IDX: int = 7


# ---------------------------------------------------------------------------
# Closed V15 Enums (canonical imports from mars_titan.v15.contracts.types!)
# ---------------------------------------------------------------------------


class DatasetEra(StrEnum):
    """Canonical dataset era identifiers for V15 transversal adapters."""

    DATASET_1926 = "dataset_1926"
    DATASET_2000 = "dataset_2000"


ModalityPresence = EraTag


VALID_MARKET_ID_CODES: frozenset[int] = frozenset(
    {int(MarketId.US), int(MarketId.CN), int(MarketId.CRYPTO)}
)
VALID_INSTRUMENT_TYPE_CODES: frozenset[int] = frozenset(int(it) for it in InstrumentType)
VALID_LABEL_ABSENT_REASON_CODES: frozenset[int] = frozenset(int(r) for r in LabelAbsentReason)

# Legal (market_id, instrument_type) pairings enforcing FM-8 structural integrity.
LEGAL_MARKET_INSTRUMENT_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {
        (int(MarketId.US), int(InstrumentType.SINGLE_STOCK_US)),
        (int(MarketId.US), int(InstrumentType.CRSP_PORTFOLIO_1926)),
        (int(MarketId.US), int(InstrumentType.INDEX_ETF_HEDGE)),
        (int(MarketId.US), int(InstrumentType.INDEX_FUTURE_HEDGE)),
        (int(MarketId.CN), int(InstrumentType.SINGLE_STOCK_CN)),
        (int(MarketId.CN), int(InstrumentType.INDEX_ETF_HEDGE)),
        (int(MarketId.CN), int(InstrumentType.INDEX_FUTURE_HEDGE)),
        (int(MarketId.CRYPTO), int(InstrumentType.CRYPTO_SPOT)),
        (int(MarketId.CRYPTO), int(InstrumentType.CRYPTO_PERP)),
    }
)
# Closed 9-partition canonical FM-8 code set: {17, 18, 22, 23, 35, 38, 39, 52, 53}.
LEGAL_FM8_PARTITION_IDS: frozenset[int] = frozenset(
    m * 16 + i for m, i in LEGAL_MARKET_INSTRUMENT_PAIRS
)

_DATASET_ERA_ALIASES: dict[str, DatasetEra] = {
    "dataset_1926": DatasetEra.DATASET_1926,
    "dataset_1926_unified": DatasetEra.DATASET_1926,
    "1926_unified": DatasetEra.DATASET_1926,
    "1926": DatasetEra.DATASET_1926,
    "v13_continuo_1926": DatasetEra.DATASET_1926,
    "v15_continuo_1926": DatasetEra.DATASET_1926,
    "century_1926": DatasetEra.DATASET_1926,
    "dataset_2000": DatasetEra.DATASET_2000,
    "dataset_2000_unified": DatasetEra.DATASET_2000,
    "2000_unified": DatasetEra.DATASET_2000,
    "2000": DatasetEra.DATASET_2000,
    "v13_moderno_2000": DatasetEra.DATASET_2000,
    "v15_moderno_2000": DatasetEra.DATASET_2000,
    "modern_2000": DatasetEra.DATASET_2000,
}

_DATA_MODE_ALIASES: dict[str, DataMode] = {
    "mode_a_pre2024": DataMode.MODE_A_PRE2024,
    "mode_a": DataMode.MODE_A_PRE2024,
    "research_historical": DataMode.MODE_A_PRE2024,
    "mode_b_live_t0": DataMode.MODE_B_LIVE_T0,
    "mode_b": DataMode.MODE_B_LIVE_T0,
    "live_production": DataMode.MODE_B_LIVE_T0,
}

_MARKET_NAME_ALIASES: dict[str, MarketId] = {
    "us": MarketId.US,
    "us_eq": MarketId.US,
    "cn": MarketId.CN,
    "cn_a": MarketId.CN,
    "crypto": MarketId.CRYPTO,
    "crypto_24x7": MarketId.CRYPTO,
}


def parse_dataset_era(value: DatasetEra | str) -> DatasetEra:
    """Normalize a ``DatasetEra`` enum or string alias fail-closed."""
    if isinstance(value, DatasetEra):
        return value
    raw = str(value.value if isinstance(value, Enum) else value).strip().lower()
    if raw not in _DATASET_ERA_ALIASES:
        raise ValueError(
            f"Unsupported dataset_era {value!r}; expected one of {sorted(_DATASET_ERA_ALIASES)}"
        )
    return _DATASET_ERA_ALIASES[raw]


def parse_data_mode(value: DataMode | Enum | int | str) -> DataMode:
    """Normalize a canonical ``DataMode`` enum, integer wire code (0/1), or alias fail-closed."""
    if isinstance(value, bool):
        raise TypeError("data_mode cannot be bool")
    if isinstance(value, DataMode):
        return value
    if isinstance(value, int):
        try:
            return DataMode(int(value))
        except ValueError as exc:
            raise ValueError(
                f"Unsupported integer data_mode {value!r}; expected 0 (MODE_A_PRE2024) or "
                "1 (MODE_B_LIVE_T0)"
            ) from exc
    if isinstance(value, Enum):
        for candidate in (value.name, str(value.value)):
            norm = candidate.strip().lower()
            if norm in _DATA_MODE_ALIASES:
                return _DATA_MODE_ALIASES[norm]
        raise ValueError(f"Unsupported DataMode enum {value!r}")
    norm = str(value).strip().lower()
    if norm not in _DATA_MODE_ALIASES:
        raise ValueError(
            f"Unsupported data_mode {value!r}; expected MODE_A_PRE2024 or MODE_B_LIVE_T0"
        )
    return _DATA_MODE_ALIASES[norm]


def parse_market_id(value: MarketId | IntEnum | int | str) -> MarketId:
    """Normalize a ``MarketId`` enum, integer code, or string label fail-closed."""
    if isinstance(value, bool):
        raise TypeError("market_id cannot be bool")
    if isinstance(value, MarketId):
        return value
    if isinstance(value, int):
        try:
            return MarketId(int(value))
        except ValueError as exc:
            raise ValueError(f"Invalid integer market_id {value!r}; valid codes: 1, 2, 3") from exc
    raw = str(value).strip().lower()
    if raw not in _MARKET_NAME_ALIASES:
        raise ValueError(f"Invalid market_id {value!r}; expected US/CN/CRYPTO or 1/2/3")
    return _MARKET_NAME_ALIASES[raw]


@dataclass(frozen=True, slots=True)
class EraContractSpec:
    """Static metadata describing legal markets, instruments, and era boundaries."""

    era: DatasetEra
    allowed_markets: tuple[MarketId, ...]
    allowed_instruments: tuple[InstrumentType, ...]
    earliest_ts_ns: int
    intraday_start_ts_ns: int
    alt_streams_start_ts_ns: int
    modality_streams: tuple[str, ...] = CANONICAL_MODALITY_STREAMS


ERA_SPECS: dict[DatasetEra, EraContractSpec] = {
    DatasetEra.DATASET_1926: EraContractSpec(
        era=DatasetEra.DATASET_1926,
        # Unified century tape (CE-CARBON-1B): US 1926+, CN_A 1990-12-19+, CRYPTO 2014+ under FM-8
        allowed_markets=(MarketId.US, MarketId.CN, MarketId.CRYPTO),
        allowed_instruments=(
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.CRSP_PORTFOLIO_1926,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.CRYPTO_PERP,
            InstrumentType.INDEX_ETF_HEDGE,
            InstrumentType.INDEX_FUTURE_HEDGE,
        ),
        earliest_ts_ns=EARLIEST_VALID_TS_NS,
        intraday_start_ts_ns=INTRADAY_1992_START_TS_NS,
        alt_streams_start_ts_ns=MODERN_2000_START_TS_NS,
    ),
    DatasetEra.DATASET_2000: EraContractSpec(
        era=DatasetEra.DATASET_2000,
        allowed_markets=(MarketId.US, MarketId.CN, MarketId.CRYPTO),
        allowed_instruments=(
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.CRYPTO_PERP,
            InstrumentType.INDEX_ETF_HEDGE,
            InstrumentType.INDEX_FUTURE_HEDGE,
        ),
        earliest_ts_ns=MODERN_2000_START_TS_NS,
        intraday_start_ts_ns=MODERN_2000_START_TS_NS,
        alt_streams_start_ts_ns=MODERN_2000_START_TS_NS,
    ),
}


# ---------------------------------------------------------------------------
# Pure Validation Helpers (Defense-in-Depth Layers 1-4)
# ---------------------------------------------------------------------------


_SIGNED_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64}
)


def _assert_int_tensor(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in _SIGNED_INT_DTYPES:
        raise TypeError(
            f"{name} must have signed integer dtype (int8/int16/int32/int64; unsigned dtypes "
            f"such as uint64 are forbidden to prevent int64 wrap), got {tensor.dtype}"
        )
    return tensor.to(dtype=torch.int64)


def _assert_bool_tensor(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.bool Tensor, got {type(tensor).__name__}")
    if tensor.dtype != torch.bool:
        raise TypeError(
            f"{name} must be a torch.bool Tensor (got dtype={tensor.dtype}); refusing silent "
            "float/int coercion (which turns floating NaN into True)"
        )
    return tensor


def _iter_fp32_precision_nodes() -> tuple[tuple[str, Any], ...]:
    """Return all 9 PyTorch 2.14+ ``fp32_precision`` backend nodes without calling ``hasattr``."""
    be = getattr(torch, "backends", None)
    cuda_be = getattr(be, "cuda", None) if be is not None else None
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(be, "cudnn", None) if be is not None else None
    mkldnn_be = getattr(be, "mkldnn", None) if be is not None else None
    return (
        ("backends", be),
        ("cuda.matmul", matmul_be),
        ("cudnn", cudnn_be),
        ("cudnn.conv", getattr(cudnn_be, "conv", None) if cudnn_be is not None else None),
        ("cudnn.rnn", getattr(cudnn_be, "rnn", None) if cudnn_be is not None else None),
        ("mkldnn", mkldnn_be),
        ("mkldnn.matmul", getattr(mkldnn_be, "matmul", None) if mkldnn_be is not None else None),
        ("mkldnn.conv", getattr(mkldnn_be, "conv", None) if mkldnn_be is not None else None),
        ("mkldnn.rnn", getattr(mkldnn_be, "rnn", None) if mkldnn_be is not None else None),
    )


def _init_default_cudnn_ieee() -> None:
    """Clear PyTorch's default cuDNN TF32 flag strictly on a clean untouched FP32 process.

    Never crashes ``import`` under PyTorch 2.14+ mixed-API ``fp32_precision`` presets, never
    writes ``mkldnn.allow_tf32`` (avoids Intel-XPU ``UserWarning`` under ``-W error``), and
    never masks explicit pre-import TF32/BF16 mutations.
    """
    try:
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            return
        if torch.get_default_dtype() not in (torch.float32, torch.float64):
            return
        be = getattr(torch, "backends", None)
        if be is None:
            return
        if str(getattr(be, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        mkldnn_be = getattr(be, "mkldnn", None)
        if mkldnn_be is not None:
            for obj in (
                mkldnn_be,
                getattr(mkldnn_be, "matmul", None),
                getattr(mkldnn_be, "conv", None),
                getattr(mkldnn_be, "rnn", None),
            ):
                if obj is not None and str(getattr(obj, "fp32_precision", "none")).lower() not in (
                    "ieee",
                    "none",
                ):
                    return
            if bool(getattr(mkldnn_be, "allow_tf32", False)):
                return
        cuda_be = getattr(be, "cuda", None)
        matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
        if matmul_be is None:
            return
        if str(getattr(matmul_be, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        if bool(getattr(matmul_be, "allow_tf32", False)):
            return
        if torch.get_float32_matmul_precision() != "highest":
            return
        cudnn_be = getattr(be, "cudnn", None)
        if cudnn_be is None:
            return
        if str(getattr(cudnn_be, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        conv_be = getattr(cudnn_be, "conv", None)
        rnn_be = getattr(cudnn_be, "rnn", None)
        if conv_be is not None and rnn_be is not None:
            conv_p = str(getattr(conv_be, "fp32_precision", "none")).lower()
            rnn_p = str(getattr(rnn_be, "fp32_precision", "none")).lower()
            if conv_p != rnn_p:
                return
        if not bool(getattr(cudnn_be, "allow_tf32", False)):
            return
        cudnn_be.allow_tf32 = False
    except (AttributeError, RuntimeError):
        return


# NOTE (F-08 / S1-P1-01 / P0-5): Never mutate global PyTorch precision knobs at import time!
# Callers configure strict IEEE FP32 explicitly via ``enforce_strict_ieee_fp32_knobs()``.


_CPU_ZERO_SYNC_FLAG_PROBE: Tensor = torch.zeros((1,), dtype=torch.int8)


def _cpu_safe_any(mask: Tensor) -> bool:
    """Return ``bool(mask.any())`` with ``0`` ATen host-sync ops on CPU tensors."""
    if mask.numel() == 0:
        return False
    if mask.device.type == "cpu":
        return bool(mask.detach().numpy().any())
    return bool(mask.any().item())


def _cpu_safe_all(mask: Tensor) -> bool:
    """Return ``bool(mask.all())`` with ``0`` ATen host-sync ops on CPU tensors."""
    if mask.numel() == 0:
        return True
    if mask.device.type == "cpu":
        return bool(mask.detach().numpy().all())
    return bool(mask.all().item())


def _cpu_safe_min_int(t: Tensor) -> int:
    if t.device.type == "cpu":
        return int(t.detach().numpy().min())
    return int(t.min().item())


def _cpu_safe_max_int(t: Tensor) -> int:
    if t.device.type == "cpu":
        return int(t.detach().numpy().max())
    return int(t.max().item())


def _cpu_safe_sum_int(t: Tensor) -> int:
    if t.device.type == "cpu":
        return int(t.detach().numpy().sum())
    return int(t.sum().item())


def _cpu_safe_masked_min_int(t: Tensor, mask: Tensor) -> int:
    if t.device.type == "cpu":
        return int(t.detach().numpy()[mask.detach().numpy()].min())
    return int(t[mask].min().item())


def _cpu_safe_masked_min_max_int(t: Tensor, mask: Tensor) -> tuple[int, int]:
    if t.device.type == "cpu":
        vals = t.detach().numpy()[mask.detach().numpy()]
        return int(vals.min()), int(vals.max())
    sub = t[mask]
    return int(sub.min().item()), int(sub.max().item())


def _cpu_safe_masked_unique_ints(t: Tensor, mask: Tensor | None = None) -> list[int]:
    if t.numel() == 0:
        return []
    if t.device.type == "cpu":
        t_np = t.detach().numpy()
        if mask is not None:
            m_np = mask.detach().numpy()
            if not bool(m_np.any()):
                return []
            t_np = t_np[m_np]
        return [int(v) for v in np.unique(t_np)]
    if mask is not None:
        if not bool(mask.any().item()):
            return []
        return [int(v) for v in torch.unique(t[mask]).tolist()]
    return [int(v) for v in torch.unique(t).tolist()]


def _latch_trace_hub_from_device_flag(
    bad_scalar_bool: Tensor,
    message: str,
    bit: int,
) -> None:
    """Latch canonical Wave-4 fault bits onto any active ``V15ZeroSyncTraceHub`` (0 syncs)."""
    if bad_scalar_bool.device.type == "meta":
        return
    from mars_titan.v15.tier_b.v15_observability_traces import (
        BIT_ERATAG_INVALID,
        BIT_FM8_ILLEGAL,
        BIT_NAN_ALPHA,
        BIT_NAN_LOSS,
        BIT_NAN_QUANTILE,
        get_active_v15_trace_hub,
    )

    hub = get_active_v15_trace_hub()
    if hub is None or not hub.enabled:
        return
    if "ILLEGAL_FM8_PARTITION_ID" in message:
        mask_bit = BIT_FM8_ILLEGAL
    elif "era_tag" in message:
        mask_bit = BIT_ERATAG_INVALID
    elif bit == 2 or "target_" in message:
        mask_bit = BIT_NAN_LOSS
    elif "UnifiedHorizonHead" in message:
        mask_bit = BIT_NAN_QUANTILE
    else:
        mask_bit = BIT_NAN_ALPHA
    hub.record_fault_bit_nosync(mask_bit, bad_scalar_bool)


def _is_cuda_capturing(device: torch.device) -> bool:
    """Return True iff ``device`` is CUDA and the current stream is capturing a CUDA Graph."""
    return bool(
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )


def _record_or_raise_device_flag(
    bad_scalar_bool: Tensor,
    message: str,
    *,
    out_err_flag: Tensor | None = None,
    bit: int = 1,
    check_finite: bool | None = None,
) -> None:
    """Zero-sync deferred CUDA error-flag accumulator (``F-14`` / ``EXP-35EP-BUG-02``)."""
    if out_err_flag is not None:
        if (
            not isinstance(out_err_flag, Tensor)
            or out_err_flag.dtype != torch.int32
            or out_err_flag.numel() != 1
        ):
            raise TypeError("out_err_flag must be a 1-element torch.int32 Tensor")
        _latch_trace_hub_from_device_flag(bad_scalar_bool, message, bit)
        flag_val = bad_scalar_bool.to(device=out_err_flag.device, dtype=torch.int32).reshape_as(
            out_err_flag
        )
        out_err_flag.bitwise_or_(flag_val * int(bit))
        return
    _latch_trace_hub_from_device_flag(bad_scalar_bool, message, bit)
    if check_finite is False:
        return
    if check_finite is None and bad_scalar_bool.device.type != "cpu":
        return
    if bad_scalar_bool.device.type == "cpu":
        idx_cpu = bad_scalar_bool.detach().reshape(-1).any().to(dtype=torch.int64).reshape(1)
        try:
            _ = torch.index_select(_CPU_ZERO_SYNC_FLAG_PROBE, 0, idx_cpu)
        except (IndexError, RuntimeError) as exc:
            raise ValueError(message) from exc
        return
    if bool(bad_scalar_bool.item()):
        raise ValueError(message)


def _check_strict_ieee_fp32_tensor_dtype(tensor: Tensor, label: str, caller: str) -> None:
    """Reject reduced-precision floating (``bf16``/``fp16``/``fp8``/``fp4``) and ``complex*``."""
    if tensor.is_complex() or (
        tensor.is_floating_point() and tensor.dtype not in (torch.float32, torch.float64)
    ):
        raise TypeError(
            f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
            f"[STRICT_FP32_POLICY_VIOLATION]: {label} has forbidden dtype={tensor.dtype}"
        )


def _assert_no_autocast_active(
    caller: str = "V15",
    *,
    tensors: Sequence[Tensor | None] = (),
    module: nn.Module | None = None,
) -> None:
    """Enforce full #1934 pure IEEE FP32/FP64 runtime policy (fail-closed, zero warnings).

    Rejects:
      - Active ``torch.amp.autocast`` on ``cuda``, ``cpu``, or any input tensor device.
      - Any of the 9 PyTorch 2.14+ ``fp32_precision`` knobs not in ``('ieee', 'none')``
        (read via ``getattr`` without ``hasattr`` so mixed-API ``ContextProp`` errors fail
        closed with ``RuntimeError``).
      - Legacy ``get_float32_matmul_precision() != 'highest'``, ``cuda.matmul.allow_tf32``,
        ``cudnn.allow_tf32`` (unless both ``cudnn.conv`` and ``cudnn.rnn`` are ``'ieee'``),
        and read-only ``mkldnn.allow_tf32`` (never writes ``mkldnn.allow_tf32``).
      - ``torch.get_default_dtype()`` outside ``(float32, float64)``.
      - Any ``bf16``/``fp16``/``fp8``/``fp4``/``complex*`` input tensor, module parameter,
        or module buffer (``TypeError``).
    """
    ac_fn = getattr(torch, "is_autocast_enabled", None)
    if callable(ac_fn):
        try:
            if bool(ac_fn("cuda")) or bool(ac_fn("cpu")):
                raise RuntimeError(
                    f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                    "[STRICT_FP32_POLICY_VIOLATION]: active torch.amp.autocast is forbidden"
                )
        except TypeError:
            if bool(ac_fn()):
                raise RuntimeError(
                    f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                    "[STRICT_FP32_POLICY_VIOLATION]: active torch.amp.autocast is forbidden"
                ) from None

    fp32_nodes = _iter_fp32_precision_nodes()
    knob_vals: dict[str, str] = {}
    for nlabel, node in fp32_nodes:
        if node is None:
            continue
        try:
            prec = getattr(node, "fp32_precision", None)
        except RuntimeError as exc:
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                f"[STRICT_FP32_POLICY_VIOLATION]: {nlabel}.fp32_precision mixed-API error: {exc}"
            ) from exc
        if prec is not None:
            prec_l = str(prec).lower()
            knob_vals[nlabel] = prec_l
            if prec_l not in ("ieee", "none"):
                raise RuntimeError(
                    f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                    f"[STRICT_FP32_POLICY_VIOLATION]: {nlabel}.fp32_precision={prec!r} is forbidden"
                )

    node_map = dict(fp32_nodes)
    matmul_be = node_map.get("cuda.matmul")
    cudnn_be = node_map.get("cudnn")
    mkldnn_be = node_map.get("mkldnn")
    try:
        mp_fn = getattr(torch, "get_float32_matmul_precision", None)
        if callable(mp_fn):
            mp_val = mp_fn()
            if mp_val != "highest":
                raise RuntimeError(
                    f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                    f"[STRICT_FP32_POLICY_VIOLATION]: float32_matmul_precision={mp_val!r} "
                    "must be 'highest'"
                )
        if matmul_be is not None and bool(getattr(matmul_be, "allow_tf32", False)):
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                "[STRICT_FP32_POLICY_VIOLATION]: cuda.matmul.allow_tf32=True is forbidden"
            )
        cudnn_new_ieee = (
            knob_vals.get("cudnn.conv") == "ieee" and knob_vals.get("cudnn.rnn") == "ieee"
        )
        if (
            cudnn_be is not None
            and not cudnn_new_ieee
            and bool(getattr(cudnn_be, "allow_tf32", False))
        ):
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                "[STRICT_FP32_POLICY_VIOLATION]: cudnn.allow_tf32=True is forbidden"
            )
        if mkldnn_be is not None and bool(getattr(mkldnn_be, "allow_tf32", False)):
            raise RuntimeError(
                f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                "[STRICT_FP32_POLICY_VIOLATION]: mkldnn.allow_tf32=True is forbidden"
            )
    except RuntimeError as exc:
        if "STRICT_FP32_POLICY_VIOLATION" in str(exc):
            raise
        raise RuntimeError(
            f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
            f"[STRICT_FP32_POLICY_VIOLATION]: legacy/new precision API mismatch: {exc}"
        ) from exc

    default_dt = torch.get_default_dtype()
    if default_dt not in (torch.float32, torch.float64):
        raise RuntimeError(
            f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
            f"[STRICT_FP32_POLICY_VIOLATION]: default dtype={default_dt} "
            "must be float32 or float64"
        )

    seen_devs: set[str] = {"cpu", "cuda", "meta"}
    for idx, t in enumerate(tensors):
        if isinstance(t, Tensor):
            _check_strict_ieee_fp32_tensor_dtype(t, f"input[{idx}]", caller)
            if callable(ac_fn) and t.device.type not in seen_devs:
                seen_devs.add(t.device.type)
                try:
                    if bool(ac_fn(t.device.type)):
                        raise RuntimeError(
                            f"{caller} violates strict IEEE FP32/FP64 policy (#1934) "
                            f"[STRICT_FP32_POLICY_VIOLATION]: active autocast on "
                            f"{t.device.type!r} is forbidden"
                        )
                except TypeError:
                    pass

    if module is not None:
        for pname, p in module.named_parameters():
            _check_strict_ieee_fp32_tensor_dtype(p, f"param '{pname}'", caller)
        for bname, buf in module.named_buffers():
            _check_strict_ieee_fp32_tensor_dtype(buf, f"buffer '{bname}'", caller)


class _StrictFP32BackwardGuardFn(torch.autograd.Function):
    """Identity forward (``0.000e+00``); enforces full ``#1934`` strict FP32 in ``.backward()``."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, caller: str) -> Tensor:
        ctx.caller = caller
        return x

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None]:
        if grad_out is not None and not isinstance(grad_out, Tensor):
            raise TypeError(
                f"{ctx.caller}.backward violates strict IEEE FP32/FP64 policy (#1934) "
                f"[STRICT_FP32_POLICY_VIOLATION]: grad_out must be torch.Tensor or None, "
                f"got {type(grad_out).__name__}"
            )
        _assert_no_autocast_active(f"{ctx.caller}.backward", tensors=(grad_out,))
        return grad_out, None


def attach_strict_fp32_backward_guard(x: Tensor, caller: str = "V15") -> Tensor:
    """Attach ``#1934`` pure IEEE FP32/FP64 backward guard when ``x`` requires gradients."""
    if (
        isinstance(x, Tensor)
        and x.is_floating_point()
        and x.requires_grad
        and torch.is_grad_enabled()
    ):
        out = _StrictFP32BackwardGuardFn.apply(x, caller)
        if not isinstance(out, Tensor):
            raise RuntimeError(
                f"_StrictFP32BackwardGuardFn.apply returned unexpected type {type(out).__name__}"
            )
        return out
    return x


def _assert_float_ieee_tensor(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"{name} violates strict IEEE FP32/FP64 policy (U01) "
            f"[STRICT_FP32_POLICY_VIOLATION]: got dtype={tensor.dtype}"
        )
    return tensor


def _lift_features_to_4d(features: Tensor) -> tuple[Tensor, int]:
    """Lift `(N, F)`, `(T, N, F)`, or `(B, T, N, F)` to canonical `(B, T, N, F)`."""
    if features.ndim == 2:
        return features.unsqueeze(0).unsqueeze(0), 2
    if features.ndim == 3:
        return features.unsqueeze(0), 3
    if features.ndim == 4:
        return features, 4
    raise ValueError(
        "features must have rank 2 (N,F), 3 (T,N,F), or 4 (B,T,N,F); "
        f"got shape={tuple(features.shape)}"
    )


def _broadcast_btn_tensor(
    tensor: Tensor,
    *,
    b: int,
    t: int,
    n: int,
    name: str,
    allow_time_only: bool = False,
    allow_asset_only: bool = False,
) -> Tensor:
    """Broadcast a metadata tensor cleanly to `(B, T, N)` without silent shape corruption."""
    if tensor.ndim == 3:
        if tuple(tensor.shape) == (b, t, n):
            return tensor
        if tensor.shape[0] in (1, b) and tensor.shape[1] in (1, t) and tensor.shape[2] in (1, n):
            return tensor.expand(b, t, n).contiguous()
        raise ValueError(
            f"{name} shape {tuple(tensor.shape)} incompatible with (B={b}, T={t}, N={n})"
        )
    if tensor.ndim == 2:
        if tuple(tensor.shape) == (t, n) and b == 1:
            return tensor.unsqueeze(0)
        if allow_time_only and tuple(tensor.shape) == (b, t):
            return tensor.unsqueeze(-1).expand(b, t, n).contiguous()
        if allow_asset_only and tuple(tensor.shape) == (b, n):
            return tensor.unsqueeze(1).expand(b, t, n).contiguous()
        if tuple(tensor.shape) == (t, n):
            return tensor.unsqueeze(0).expand(b, t, n).contiguous()
        raise ValueError(
            f"{name} shape {tuple(tensor.shape)} incompatible with (B={b}, T={t}, N={n})"
        )
    if tensor.ndim == 1:
        if allow_asset_only and int(tensor.shape[0]) == n:
            return tensor.view(1, 1, n).expand(b, t, n).contiguous()
        if allow_time_only and int(tensor.shape[0]) == t:
            return tensor.view(1, t, 1).expand(b, t, n).contiguous()
        if int(tensor.shape[0]) == 1:
            return tensor.view(1, 1, 1).expand(b, t, n).contiguous()
        raise ValueError(
            f"{name} shape {tuple(tensor.shape)} incompatible with (B={b}, T={t}, N={n})"
        )
    if tensor.ndim == 0:
        return tensor.view(1, 1, 1).expand(b, t, n).contiguous()
    raise ValueError(f"{name} must have rank <= 3, got shape={tuple(tensor.shape)}")


def enforce_mode_a_seal(
    data_mode: DataMode,
    *,
    decision_ts_ns: Tensor,
    label_avail_ts_ns: Tensor | None = None,
    public_avail_ts_ns: Tensor | None = None,
) -> None:
    """Hard Mode A boundary guard (< 2024-01-01Z) and Mode B INV-T1 upper bound (< 2^62)."""
    mode = parse_data_mode(data_mode)
    dec = _assert_int_tensor(decision_ts_ns, "decision_ts_ns")
    lbl = (
        _assert_int_tensor(label_avail_ts_ns, "label_avail_ts_ns")
        if label_avail_ts_ns is not None
        else None
    )
    pub = (
        _assert_int_tensor(public_avail_ts_ns, "public_avail_ts_ns")
        if public_avail_ts_ns is not None
        else None
    )
    if mode != DataMode.MODE_A_PRE2024:
        if dec.numel() > 0 and _cpu_safe_any(dec >= MAX_VALID_TS_NS):
            max_ts = _cpu_safe_max_int(dec)
            raise ValueError(
                f"TIMESTAMP UPPER BOUND VIOLATION: decision_ts_ns contains timestamp {max_ts} "
                f">= MAX_VALID_TS_NS ({MAX_VALID_TS_NS}, 1 << 62)"
            )
        if lbl is not None and lbl.numel() > 0 and _cpu_safe_any(lbl >= MAX_VALID_TS_NS):
            max_lbl = _cpu_safe_max_int(lbl)
            raise ValueError(
                f"TIMESTAMP UPPER BOUND VIOLATION: label_avail_ts_ns contains timestamp {max_lbl} "
                f">= MAX_VALID_TS_NS ({MAX_VALID_TS_NS}, 1 << 62)"
            )
        if pub is not None and pub.numel() > 0 and _cpu_safe_any(pub >= MAX_VALID_TS_NS):
            max_pub = _cpu_safe_max_int(pub)
            raise ValueError(
                f"TIMESTAMP UPPER BOUND VIOLATION: public_avail_ts_ns contains timestamp {max_pub} "
                f">= MAX_VALID_TS_NS ({MAX_VALID_TS_NS}, 1 << 62)"
            )
        return

    if dec.numel() > 0 and _cpu_safe_any(dec >= SEAL_CUTOFF_TS_NS):
        max_ts = _cpu_safe_max_int(dec)
        raise ValueError(
            f"MODE_A_PRE2024 SEAL VIOLATION: decision_ts_ns contains timestamp {max_ts} "
            f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )

    if lbl is not None:
        if lbl.numel() > 0 and _cpu_safe_any(lbl >= SEAL_CUTOFF_TS_NS):
            max_lbl = _cpu_safe_max_int(lbl)
            raise ValueError(
                f"MODE_A_PRE2024 SEAL VIOLATION: label_avail_ts_ns contains timestamp {max_lbl} "
                f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
            )

    if pub is not None:
        if pub.numel() > 0 and _cpu_safe_any(pub >= SEAL_CUTOFF_TS_NS):
            max_pub = _cpu_safe_max_int(pub)
            raise ValueError(
                f"MODE_A_PRE2024 SEAL VIOLATION: public_avail_ts_ns contains timestamp {max_pub} "
                f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
            )


def validate_asset_uid_range(asset_uid: Tensor, valid_mask: Tensor | None = None) -> None:
    """Validate every non-padding ``asset_uid`` lies in ``[0, 2^62 - 1]`` (§12.2)."""
    uid = _assert_int_tensor(asset_uid, "asset_uid")
    active = (
        (uid != PADDING_ASSET_UID)
        if valid_mask is None
        else _assert_bool_tensor(valid_mask, "valid_mask").to(device=uid.device)
    )
    if not _cpu_safe_any(active):
        return
    min_u, max_u = _cpu_safe_masked_min_max_int(uid, active)
    if min_u < 0 or max_u > MAX_VALID_ASSET_UID:
        raise ValueError(
            f"ASSET_UID RANGE VIOLATION: active asset_uid must lie in [0, {MAX_VALID_ASSET_UID}] "
            f"(padding sentinel is {PADDING_ASSET_UID}), got range [{min_u}, {max_u}]"
        )


def validate_original_market_and_instrument(
    market_id: Tensor,
    instrument_type: Tensor,
    valid_mask: Tensor | None = None,
) -> None:
    """Validate original ``market_id`` and ``instrument_type`` codes BEFORE bit/integer packing."""
    mkt = _assert_int_tensor(market_id, "market_id")
    inst = _assert_int_tensor(instrument_type, "instrument_type")
    if mkt.shape != inst.shape:
        raise ValueError(
            f"market_id shape {tuple(mkt.shape)} != instrument_type shape {tuple(inst.shape)}"
        )
    if valid_mask is None:
        uniq_m = _cpu_safe_masked_unique_ints(mkt)
        uniq_i = _cpu_safe_masked_unique_ints(inst)
    else:
        vm = _assert_bool_tensor(valid_mask, "valid_mask").to(device=mkt.device)
        if not _cpu_safe_any(vm):
            return
        uniq_m = _cpu_safe_masked_unique_ints(mkt, vm)
        uniq_i = _cpu_safe_masked_unique_ints(inst, vm)
    for m_val in uniq_m:
        if int(m_val) not in VALID_MARKET_ID_CODES:
            raise ValueError(
                f"FM-8 INVALID MARKET_ID: got market_id={int(m_val)}, "
                f"valid codes={sorted(VALID_MARKET_ID_CODES)}"
            )
    for i_val in uniq_i:
        if int(i_val) not in VALID_INSTRUMENT_TYPE_CODES:
            raise ValueError(
                f"FM-8 INVALID INSTRUMENT_TYPE: got instrument_type={int(i_val)}, "
                f"valid codes={sorted(VALID_INSTRUMENT_TYPE_CODES)}"
            )


def columns_have_invariant_identity(
    asset_uid: Tensor,
    market_id: Tensor,
    instrument_type: Tensor,
    listing_epoch_id: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> bool:
    """Return True iff each panel column ``(b, n)`` keeps one constant unique identity across ``T``.

    Vectorized in NumPy (zero per-column GPU/CPU host-sync loops) while preserving exact
    parity for ``(asset_uid, market_id, instrument_type, listing_epoch_id)`` over all valid
    timesteps, duplicate active columns within the same batch ``b``, ``NaN`` (never equal ->
    ``False`` when active, ignored when masked out), ``±Inf``, empty/single-row inputs,
    non-contiguous strides, and mixed dtypes.
    """
    if asset_uid.ndim != 3:
        raise ValueError(
            f"asset_uid must be a 3-D (B, T, N) tensor, got shape {tuple(asset_uid.shape)}"
        )
    b, t, n = asset_uid.shape
    if valid_mask is not None:
        _assert_bool_tensor(valid_mask, "valid_mask")
        if tuple(valid_mask.shape) != (b, t, n):
            raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != expected {(b, t, n)}")
    if tuple(market_id.shape) != (b, t, n):
        raise ValueError(f"market_id shape {tuple(market_id.shape)} != expected {(b, t, n)}")
    if tuple(instrument_type.shape) != (b, t, n):
        raise ValueError(
            f"instrument_type shape {tuple(instrument_type.shape)} != expected {(b, t, n)}"
        )
    if listing_epoch_id is not None and tuple(listing_epoch_id.shape) != (b, t, n):
        raise ValueError(
            f"listing_epoch_id shape {tuple(listing_epoch_id.shape)} != expected {(b, t, n)}"
        )
    if t <= 1 or b == 0 or n == 0:
        return True

    u_np = asset_uid.detach().cpu().numpy()
    m_np = market_id.detach().cpu().numpy()
    i_np = instrument_type.detach().cpu().numpy()
    e_np = listing_epoch_id.detach().cpu().numpy() if listing_epoch_id is not None else None
    vm_np = (u_np != PADDING_ASSET_UID) if valid_mask is None else valid_mask.detach().cpu().numpy()

    has_valid = vm_np.any(axis=1)  # (B, N)
    if not bool(has_valid.any()):
        return True

    first_t = np.argmax(vm_np, axis=1)[:, None, :]  # (B, 1, N)
    inv_vm = ~vm_np

    ref_u = np.take_along_axis(u_np, first_t, axis=1)
    if not bool(np.all((u_np == ref_u) | inv_vm)):
        return False
    ref_m = np.take_along_axis(m_np, first_t, axis=1)
    if not bool(np.all((m_np == ref_m) | inv_vm)):
        return False
    ref_i = np.take_along_axis(i_np, first_t, axis=1)
    if not bool(np.all((i_np == ref_i) | inv_vm)):
        return False
    ref_e: np.ndarray | None = None
    if e_np is not None:
        ref_e = np.take_along_axis(e_np, first_t, axis=1)
        if not bool(np.all((e_np == ref_e) | inv_vm)):
            return False

    # Cross-column uniqueness within each batch slice b_i.
    ref_u_2d = ref_u[:, 0, :]
    ref_m_2d = ref_m[:, 0, :]
    ref_i_2d = ref_i[:, 0, :]
    ref_e_2d = ref_e[:, 0, :] if ref_e is not None else None
    for b_i in range(b):
        act = has_valid[b_i]
        u_act = ref_u_2d[b_i, act]
        if u_act.size <= 1:
            continue
        su = np.sort(u_act)
        if bool(np.all(su[1:] != su[:-1])):
            continue
        m_act = ref_m_2d[b_i, act]
        i_act = ref_i_2d[b_i, act]
        if ref_e_2d is not None:
            e_act = ref_e_2d[b_i, act]
            order = np.lexsort((e_act, i_act, m_act, u_act))
            dup = (
                (u_act[order[1:]] == u_act[order[:-1]])
                & (m_act[order[1:]] == m_act[order[:-1]])
                & (i_act[order[1:]] == i_act[order[:-1]])
                & (e_act[order[1:]] == e_act[order[:-1]])
            )
        else:
            order = np.lexsort((i_act, m_act, u_act))
            dup = (
                (u_act[order[1:]] == u_act[order[:-1]])
                & (m_act[order[1:]] == m_act[order[:-1]])
                & (i_act[order[1:]] == i_act[order[:-1]])
            )
        if bool(np.any(dup)):
            return False
    return True


def compute_fm8_partition_ids(
    market_id: Tensor,
    instrument_type: Tensor,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Compute exact deterministic ``FM-8`` partition keys ``market_id * 16 + instrument_type``.

    Validates original signed integer ``market_id`` and ``instrument_type`` enum bounds BEFORE
    packing (rejecting ``uint*``, ``bool``, non-integers, and out-of-range enums) AND rejects
    all 12 illegal Chimera ``(MarketId, InstrumentType)`` pairs so ONLY the 9 canonical legal
    FM-8 partitions ``{17, 18, 22, 23, 35, 38, 39, 52, 53}`` are admitted.
    Invalid/padding slots (``valid_mask == False``) receive sentinel ``-1`` without overflow.
    """
    validate_original_market_and_instrument(market_id, instrument_type, valid_mask)
    mkt = _assert_int_tensor(market_id, "market_id")
    inst = _assert_int_tensor(instrument_type, "instrument_type")
    if valid_mask is not None:
        vm_b = _assert_bool_tensor(valid_mask, "valid_mask").to(device=mkt.device)
        if vm_b.shape != mkt.shape:
            raise ValueError(
                f"valid_mask shape {tuple(vm_b.shape)} != market_id shape {tuple(mkt.shape)}"
            )
        mkt_safe = torch.where(vm_b, mkt, torch.zeros_like(mkt))
        inst_safe = torch.where(vm_b, inst, torch.zeros_like(inst))
        part = mkt_safe * 16 + inst_safe
        uniq_codes = _cpu_safe_masked_unique_ints(part, vm_b)
        if uniq_codes:
            illegal = sorted(int(c) for c in uniq_codes if int(c) not in LEGAL_FM8_PARTITION_IDS)
            if illegal:
                pairs = [(c // 16, c % 16) for c in illegal]
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_ID: illegal Chimera (market_id, instrument_type) "
                    f"pair(s) {pairs} -> codes {illegal}; allowed 9 canonical FM-8 partitions = "
                    f"{sorted(LEGAL_FM8_PARTITION_IDS)}"
                )
        return torch.where(vm_b, part, torch.full_like(part, -1))
    part = mkt * 16 + inst
    if part.numel() > 0:
        uniq_codes = _cpu_safe_masked_unique_ints(part)
        illegal = sorted(int(c) for c in uniq_codes if int(c) not in LEGAL_FM8_PARTITION_IDS)
        if illegal:
            pairs = [(c // 16, c % 16) for c in illegal]
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: illegal Chimera (market_id, instrument_type) "
                f"pair(s) {pairs} -> codes {illegal}; allowed 9 canonical FM-8 partitions = "
                f"{sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
    return part


def build_fm8_isolation_mask(
    fm8_partition_id: Tensor,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Build boolean cross-sectional ``FM-8`` isolation mask ``(..., N, N)``.

    Entry ``(..., i, j)`` is ``True`` iff both assets ``i`` and ``j`` are valid and belong to the
    exact same ``(market_id, instrument_type)`` partition.
    """
    if fm8_partition_id.ndim < 1:
        raise ValueError("fm8_partition_id must have at least 1 dimension (..., N)")
    valid = (
        (fm8_partition_id >= 0)
        if valid_mask is None
        else (
            _assert_bool_tensor(valid_mask, "valid_mask").to(device=fm8_partition_id.device)
            & (fm8_partition_id >= 0)
        )
    )
    same_part = fm8_partition_id.unsqueeze(-1) == fm8_partition_id.unsqueeze(-2)
    both_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    return same_part & both_valid


def infer_era_presence_and_reason(
    *,
    dataset_era: DatasetEra,
    decision_ts_ns: Tensor,
    market_id: Tensor,
    instrument_type: Tensor,
    valid_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Infer canonical tri-state ``presence_flags`` (``-1/0/+1``) and ``absent_reason`` tensors.

    Returns:
        ``(presence_i8, absent_reason_u8)`` each of shape ``(B, T, N, 8)`` aligned to
        ``CANONICAL_MODALITY_STREAMS``.
    """
    dev = decision_ts_ns.device
    valid_mask = _assert_bool_tensor(valid_mask, "valid_mask").to(device=dev)
    b, t, n = decision_ts_ns.shape
    m = len(CANONICAL_MODALITY_STREAMS)
    presence = torch.full((b, t, n, m), FRESH_FLAG, device=dev, dtype=torch.int8)
    reason = torch.full((b, t, n, m), int(LabelAbsentReason.OK), device=dev, dtype=torch.int16)

    is_us = market_id == int(MarketId.US)
    is_cn = market_id == int(MarketId.CN)
    is_crypto = market_id == int(MarketId.CRYPTO)
    is_kf_port = instrument_type == int(InstrumentType.CRSP_PORTFOLIO_1926)

    # Stream 0: prices_daily — US 1926+, CN_A 1990-12-19+, CRYPTO 2014-01-01+ (daily spot inception
    # separated from 2017-01-01 1m intraday inception per CE-CARBON-1C!)
    daily_pre_inception = (is_cn & (decision_ts_ns < CN_EXCHANGE_1990_START_TS_NS)) | (
        is_crypto & (decision_ts_ns < CRYPTO_DAILY_2014_START_TS_NS)
    )
    presence[..., 0] = torch.where(
        daily_pre_inception,
        torch.tensor(ERA_ABSENT_FLAG, dtype=torch.int8, device=dev),
        presence[..., 0],
    )
    reason[..., 0] = torch.where(
        daily_pre_inception,
        torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
        reason[..., 0],
    )

    # Stream 1: century_regime is US-only
    non_us = ~is_us
    presence[..., 1] = torch.where(
        non_us, torch.tensor(ERA_ABSENT_FLAG, dtype=torch.int8, device=dev), presence[..., 1]
    )
    reason[..., 1] = torch.where(
        non_us,
        torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
        reason[..., 1],
    )

    # Stream 2: intraday_1m — absent for US < 1992, KF portfolios, CN < 2006, CRYPTO < 2017
    intraday_absent = (
        (is_us & (decision_ts_ns < INTRADAY_1992_START_TS_NS))
        | is_kf_port
        | (is_cn & (decision_ts_ns < CN_INTRADAY_2006_START_TS_NS))
        | (is_crypto & (decision_ts_ns < CRYPTO_2017_START_TS_NS))
    )
    presence[..., INTRADAY_STREAM_IDX] = torch.where(
        intraday_absent,
        torch.tensor(ERA_ABSENT_FLAG, dtype=torch.int8, device=dev),
        presence[..., INTRADAY_STREAM_IDX],
    )
    reason[..., INTRADAY_STREAM_IDX] = torch.where(
        intraday_absent,
        torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
        reason[..., INTRADAY_STREAM_IDX],
    )

    # Streams 4, 5, 6: fundamentals_pit, news_events, options_vol — absent pre-2000 & KF portfolios
    pre2000_or_kf = (decision_ts_ns < MODERN_2000_START_TS_NS) | is_kf_port
    for idx in (4, 5, 6):
        stream_absent = pre2000_or_kf | (is_crypto & (idx in (4, 6)))
        presence[..., idx] = torch.where(
            stream_absent,
            torch.tensor(ERA_ABSENT_FLAG, dtype=torch.int8, device=dev),
            presence[..., idx],
        )
        reason[..., idx] = torch.where(
            stream_absent,
            torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
            reason[..., idx],
        )

    # Stream 7: crypto_derivs — only available for CRYPTO >= 2017
    crypto_absent = (~is_crypto) | (decision_ts_ns < CRYPTO_2017_START_TS_NS)
    presence[..., CRYPTO_STREAM_IDX] = torch.where(
        crypto_absent,
        torch.tensor(ERA_ABSENT_FLAG, dtype=torch.int8, device=dev),
        presence[..., CRYPTO_STREAM_IDX],
    )
    reason[..., CRYPTO_STREAM_IDX] = torch.where(
        crypto_absent,
        torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
        reason[..., CRYPTO_STREAM_IDX],
    )

    # Padding rows (valid_mask == False) carry ERA_ABSENT across every stream
    pad_mask = (~valid_mask).unsqueeze(-1).expand(b, t, n, m)
    presence = torch.where(
        pad_mask, torch.tensor(ERA_ABSENT_FLAG, dtype=torch.int8, device=dev), presence
    )
    reason = torch.where(
        pad_mask,
        torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
        reason,
    )

    # Dataset_1926 explicit reinforcement: pre-1992 intraday & pre-2000 alt streams strictly -1
    if (
        dataset_era == DatasetEra.DATASET_1926
        and dev.type != "meta"
        and not _is_cuda_capturing(dev)
    ):
        bad_pre1992 = (
            valid_mask
            & (decision_ts_ns < INTRADAY_1992_START_TS_NS)
            & (presence[..., INTRADAY_STREAM_IDX] != ERA_ABSENT_FLAG)
        )
        if _cpu_safe_any(bad_pre1992):
            raise RuntimeError(
                "DATASET_1926 invariant violated: pre-1992 intraday stream must be ERA_ABSENT (-1)"
            )
    return presence, reason


def map_unified_6stream_to_canonical_8stream(
    presence_6: Tensor,
    reason_6: Tensor | None = None,
    *,
    dataset_era: DatasetEra | str,
    decision_ts_ns: Tensor,
    market_id: Tensor,
    instrument_type: Tensor,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Bridge 6-stream ``Unified2DatasetTape`` flags onto canonical 8-stream layout (CE-CARBON-1D).

    Maps ``(prices_daily, intraday_1m, macro_pit, fundamentals_pit, news_events)`` at unified
    indices ``(0, 1, 2, 3, 4)`` strictly onto canonical indices ``(0, 2, 3, 4, 5)``, while
    deriving canonical streams ``1 (century_regime)``, ``6 (options_vol)``, and
    ``7 (crypto_derivs)`` from ``infer_era_presence_and_reason`` so ``CN_A`` / ``CRYPTO_24X7``
    intraday flags never collide with US-only ``century_regime``!
    """
    era = parse_dataset_era(dataset_era)
    p6 = _assert_int_tensor(presence_6, "presence_6")
    dev = p6.device
    orig_ndim = p6.ndim
    if p6.ndim == 2:
        p6_4d = p6.unsqueeze(0).unsqueeze(0)
    elif p6.ndim == 3:
        p6_4d = p6.unsqueeze(0)
    elif p6.ndim == 4:
        p6_4d = p6
    else:
        raise ValueError(
            f"presence_6 must have rank 2, 3, or 4 with trailing dim 6, got {tuple(p6.shape)}"
        )
    if int(p6_4d.shape[-1]) != len(UNIFIED_6_MODALITY_STREAMS):
        raise ValueError(
            f"presence_6 trailing stream count must be {len(UNIFIED_6_MODALITY_STREAMS)}, "
            f"got {int(p6_4d.shape[-1])}"
        )
    if not _is_cuda_capturing(dev) and bool(
        ((p6_4d < ERA_ABSENT_FLAG) | (p6_4d > FRESH_FLAG)).any().item()
    ):
        raise ValueError("presence_6 must contain only tri-state values in {-1, 0, +1}")

    b, t, n, _ = p6_4d.shape
    dec_4d = _broadcast_btn_tensor(
        _assert_int_tensor(decision_ts_ns, "decision_ts_ns").to(device=dev),
        b=b,
        t=t,
        n=n,
        name="decision_ts_ns",
        allow_time_only=True,
    )
    mkt_4d = _broadcast_btn_tensor(
        _assert_int_tensor(market_id, "market_id").to(device=dev),
        b=b,
        t=t,
        n=n,
        name="market_id",
        allow_asset_only=True,
    )
    inst_4d = _broadcast_btn_tensor(
        _assert_int_tensor(instrument_type, "instrument_type").to(device=dev),
        b=b,
        t=t,
        n=n,
        name="instrument_type",
        allow_asset_only=True,
    )
    if valid_mask is None:
        vm_4d = torch.ones((b, t, n), dtype=torch.bool, device=dev)
    else:
        vm_4d = _broadcast_btn_tensor(
            _assert_bool_tensor(valid_mask, "valid_mask").to(device=dev),
            b=b,
            t=t,
            n=n,
            name="valid_mask",
            allow_asset_only=True,
        )

    validate_original_market_and_instrument(mkt_4d, inst_4d, vm_4d)
    era_spec = ERA_SPECS[era]
    allowed_mkts = {int(m) for m in era_spec.allowed_markets}
    allowed_insts = {int(i) for i in era_spec.allowed_instruments}
    if bool(vm_4d.any().item()):
        active_mkts = mkt_4d[vm_4d]
        active_insts = inst_4d[vm_4d]
        for pair_key in torch.unique(active_mkts * 16 + active_insts).tolist():
            m_val = int(pair_key) // 16
            i_val = int(pair_key) % 16
            if (m_val, i_val) not in LEGAL_MARKET_INSTRUMENT_PAIRS:
                raise ValueError(
                    f"FM-8 ILLEGAL PAIR: (market_id={m_val}, instrument_type={i_val}) "
                    "is not a legal jurisdiction/instrument combination"
                )
            if m_val not in allowed_mkts:
                raise ValueError(
                    f"FM-8 ERA VIOLATION: market_id={m_val} is not allowed in "
                    f"{era.value} (allowed={sorted(allowed_mkts)})"
                )
            if i_val not in allowed_insts:
                raise ValueError(
                    f"FM-8 INSTRUMENT VIOLATION: instrument_type={i_val} is not allowed in "
                    f"{era.value} (allowed={sorted(allowed_insts)})"
                )
        min_active_ts = int(dec_4d[vm_4d].min().item())
        max_active_ts = int(dec_4d[vm_4d].max().item())
        if min_active_ts < EARLIEST_VALID_TS_NS:
            raise ValueError(
                f"Active decision_ts_ns {min_active_ts} precedes earliest valid era "
                f"1926-01-01Z ({EARLIEST_VALID_TS_NS})"
            )
        if max_active_ts >= MAX_VALID_TS_NS:
            raise ValueError(
                f"TIMESTAMP UPPER BOUND VIOLATION: active decision_ts_ns {max_active_ts} "
                f">= MAX_VALID_TS_NS ({MAX_VALID_TS_NS}, 1 << 62)"
            )
        if era == DatasetEra.DATASET_2000 and min_active_ts < MODERN_2000_START_TS_NS:
            raise ValueError(
                f"dataset_2000 rejects pre-2000 timestamp {min_active_ts} "
                f"(< {MODERN_2000_START_TS_NS}); use dataset_1926 for century data"
            )

    base_pres, base_reas = infer_era_presence_and_reason(
        dataset_era=era,
        decision_ts_ns=dec_4d,
        market_id=mkt_4d,
        instrument_type=inst_4d,
        valid_mask=vm_4d,
    )
    out_pres = base_pres.clone()
    out_reas = base_reas.clone()

    r6_4d: Tensor | None = None
    if reason_6 is not None:
        r6 = _assert_int_tensor(reason_6, "reason_6").to(device=dev)
        if r6.ndim == 2:
            r6_4d = r6.unsqueeze(0).unsqueeze(0)
        elif r6.ndim == 3:
            r6_4d = r6.unsqueeze(0)
        elif r6.ndim == 4:
            r6_4d = r6
        else:
            raise ValueError(f"reason_6 rank {r6.ndim} incompatible with presence_6")
        if r6_4d.shape != p6_4d.shape:
            raise ValueError(
                f"reason_6 shape {tuple(r6_4d.shape)} != presence_6 {tuple(p6_4d.shape)}"
            )
        for code in torch.unique(r6_4d).tolist():
            if int(code) not in VALID_LABEL_ABSENT_REASON_CODES:
                raise ValueError(
                    f"INVALID ABSENT_REASON CODE in reason_6: got {int(code)}; "
                    f"valid codes={sorted(VALID_LABEL_ABSENT_REASON_CODES)}"
                )

    p6_i8 = p6_4d.to(dtype=torch.int8)
    for src_i, dst_i in UNIFIED_6_TO_CANONICAL_8_MAP:
        out_pres[..., dst_i] = torch.where(
            vm_4d,
            p6_i8[..., src_i],
            torch.tensor(ERA_ABSENT_FLAG, dtype=torch.int8, device=dev),
        )
        if r6_4d is not None:
            out_reas[..., dst_i] = torch.where(
                vm_4d,
                r6_4d[..., src_i].to(dtype=torch.int16),
                torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
            )
        else:
            out_reas[..., dst_i] = torch.where(
                out_pres[..., dst_i] == ERA_ABSENT_FLAG,
                torch.tensor(int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16, device=dev),
                torch.tensor(int(LabelAbsentReason.OK), dtype=torch.int16, device=dev),
            )

    # P2-2: Enforce structural era honesty & presence/reason consistency on mapped 8-stream output!
    if bool(vm_4d.any().item()):
        structural_absent = vm_4d.unsqueeze(-1) & (base_pres == ERA_ABSENT_FLAG)
        viol = structural_absent & (out_pres != ERA_ABSENT_FLAG)
        if bool(viol.any().item()):
            bad_s = [s_i for s_i in range(int(out_pres.shape[-1])) if bool(viol[..., s_i].any())]
            raise ValueError(
                f"ERA HONESTY VIOLATION ({era.value}): structurally absent canonical modality "
                f"streams {bad_s} must carry explicit [ERA_ABSENT]=-1 flag"
            )
        r_viol = structural_absent & (out_reas != int(LabelAbsentReason.ERA_ABSENT))
        if bool(r_viol.any().item()):
            bad_rs = [s_i for s_i in range(int(out_reas.shape[-1])) if bool(r_viol[..., s_i].any())]
            raise ValueError(
                f"ERA HONESTY VIOLATION ({era.value}): structurally absent canonical modality "
                f"streams {bad_rs} must carry LabelAbsentReason.ERA_ABSENT"
            )
        active_m = vm_4d.unsqueeze(-1).expand_as(out_pres)
        if bool(
            (active_m & (out_pres == FRESH_FLAG) & (out_reas != int(LabelAbsentReason.OK))).any()
        ):
            raise ValueError(
                f"PRESENCE/REASON CONTRADICTION ({era.value}): FRESH (+1) stream cannot carry "
                "non-OK absent_reason"
            )
        if bool(
            (
                active_m & (out_pres == ERA_ABSENT_FLAG) & (out_reas == int(LabelAbsentReason.OK))
            ).any()
        ):
            raise ValueError(
                f"PRESENCE/REASON CONTRADICTION ({era.value}): ERA_ABSENT (-1) stream cannot "
                "carry LabelAbsentReason.OK"
            )
        if bool(
            (
                active_m
                & (out_pres == STALE_PIT_FLAG)
                & (out_reas == int(LabelAbsentReason.ERA_ABSENT))
            ).any()
        ):
            raise ValueError(
                f"PRESENCE/REASON CONTRADICTION ({era.value}): STALE_PIT (0) stream cannot "
                "carry LabelAbsentReason.ERA_ABSENT"
            )

    if orig_ndim == 2:
        return out_pres.squeeze(0).squeeze(0), out_reas.squeeze(0).squeeze(0)
    if orig_ndim == 3:
        return out_pres.squeeze(0), out_reas.squeeze(0)
    return out_pres, out_reas


# ---------------------------------------------------------------------------
# Typed Ingestion Output Contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TypedEraBatch:
    """Validated, canonical 4D ``(B, T, N, F)`` typed tensor contract for V15 adapters."""

    features: Tensor  # (B, T, N, F), IEEE FP32/FP64, 100% finite
    presence_flags: Tensor  # (B, T, N, M), int8 in {-1, 0, +1}
    absent_reason: Tensor  # (B, T, N, M), int16 LabelAbsentReason codes
    asset_uid: Tensor  # (B, T, N), int64 (-1 for padding)
    market_id: Tensor  # (B, T, N), int64 MarketId
    instrument_type: Tensor  # (B, T, N), int64 InstrumentType
    decision_ts_ns: Tensor  # (B, T, N), int64 UTC ns
    label_avail_ts_ns: Tensor | None  # (B, T, N, H) or (B, T, N) int64 UTC ns
    public_avail_ts_ns: Tensor | None  # (B, T, N), int64 UTC ns
    fm8_partition_id: Tensor  # (B, T, N), int64 (market_id*16 + instrument_type, -1 if pad)
    valid_mask: Tensor  # (B, T, N), bool (asset_uid != -1)
    dataset_era: DatasetEra
    data_mode: DataMode
    original_ndim: int
    listing_epoch_id: Tensor | None = None  # (B, T, N), int64 >= 1 on valid rows (-1 on padding)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_listing_epoch_id(self) -> Tensor:
        """Return ``(B, T, N)`` int64 listing epochs (default ``1`` valid / ``-1`` padding)."""
        if self.listing_epoch_id is not None:
            return self.listing_epoch_id
        return torch.where(
            self.valid_mask,
            torch.full_like(self.asset_uid, DEFAULT_LISTING_EPOCH_ID),
            torch.full_like(self.asset_uid, PADDING_ASSET_UID),
        )

    @property
    def shape_btn(self) -> tuple[int, int, int]:
        return (
            int(self.features.shape[0]),
            int(self.features.shape[1]),
            int(self.features.shape[2]),
        )

    def restore_rank(self, tensor: Tensor) -> Tensor:
        """Restore a `(B, T, N, ...)` tensor back to the caller's original input rank."""
        if self.original_ndim == 2:
            return tensor.squeeze(0).squeeze(0)
        if self.original_ndim == 3:
            return tensor.squeeze(0)
        return tensor

    def fm8_isolation_mask(self) -> Tensor:
        """Return boolean `(B, T, N, N)` cross-sectional FM-8 isolation mask."""
        return build_fm8_isolation_mask(self.fm8_partition_id, self.valid_mask)


# ---------------------------------------------------------------------------
# DatasetEraAdapter Module (Additive-First, Single-Zero W_out=0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetEraAdapterConfig:
    """Configuration for ``DatasetEraAdapter``."""

    dataset_era: DatasetEra = DatasetEra.DATASET_2000
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    hidden_dim: int = 128
    num_modality_streams: int = len(CANONICAL_MODALITY_STREAMS)
    strict_single_market: bool = False
    strict_single_instrument_type: bool = False
    enforce_invariant_columns: bool = False
    reject_any_nonfinite: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        era = parse_dataset_era(self.dataset_era)
        mode = parse_data_mode(self.data_mode)
        object.__setattr__(self, "dataset_era", era)
        object.__setattr__(self, "data_mode", mode)
        if (
            isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim < 1
        ):
            raise ValueError(f"hidden_dim must be int >= 1, got {self.hidden_dim!r}")
        if (
            isinstance(self.num_modality_streams, bool)
            or not isinstance(self.num_modality_streams, int)
            or self.num_modality_streams < 1
        ):
            raise ValueError(
                f"num_modality_streams must be int >= 1, got {self.num_modality_streams!r}"
            )


def _cpu_row_exact_linear(layer: nn.Linear, x: Tensor) -> Tensor:
    """Row-independent CPU linear projection (`0-ULP` across batch `M`; `0` CUDA cost)."""
    if x.device.type != "cpu" or x.numel() == 0:
        return layer(x)
    w = layer.weight
    if int(x.numel()) * int(w.shape[0]) <= 2_097_152:
        y = (x.unsqueeze(-2) * w).sum(dim=-1)
        return y + layer.bias if layer.bias is not None else y
    return layer(x)


class DatasetEraAdapter(nn.Module):
    """Typed ingestion validator & additive-first ``[ERA_ABSENT]=-1`` residual modulator.

    - ``ingest(...)`` performs full defense-in-depth validation (Mode A seal, causal availability,
      legal ``FM-8`` ``(market_id, instrument_type)`` partitioning, ``[ERA_ABSENT]=-1`` structural
      honesty for pre-1992 intraday / pre-2000 alternatives, and finite numeric invariants).
    - ``modulate_hidden(hidden, batch)`` injects learned ``[ERA_ABSENT_m]`` / ``[STALE_PIT_m]``
      modality embeddings via a Single-Zero output projection (``W_out = 0`` at init):
      - ``enabled=False`` returns ``hidden`` unmodified (``0.000e+00`` bit-exact identity).
      - ``enabled=True`` at init produces ``0.000e+00`` initial residual perturbation while keeping
        gradients alive on ``W_out`` at step 0 and all internal embeddings from step 1 onward.
    """

    def __init__(self, config: DatasetEraAdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.dataset_era = config.dataset_era
        self.data_mode = config.data_mode
        self.era_spec = ERA_SPECS[self.dataset_era]
        self.hidden_dim = int(config.hidden_dim)
        self.num_streams = int(config.num_modality_streams)
        self.enabled = bool(config.enabled)

        # Learned tri-state modality embeddings: states {-1, 0, +1} -> indices {0, 1, 2}
        # Shape: (num_streams, 3, hidden_dim)
        self.presence_embeddings = nn.Parameter(
            torch.empty(self.num_streams, 3, self.hidden_dim, dtype=torch.float32)
        )
        # Reason-specific missingness embeddings over canonical LabelAbsentReason codes (0..9)
        # so DATA_MISSING vs PROVIDER_UNCOVERED vs ERA_ABSENT produce distinct learned contexts!
        self.num_reason_codes = max(VALID_LABEL_ABSENT_REASON_CODES) + 1
        self.reason_embeddings = nn.Parameter(
            torch.empty(
                self.num_streams, self.num_reason_codes, self.hidden_dim, dtype=torch.float32
            )
        )
        # Era tag embedding: 0 = dataset_1926, 1 = dataset_2000
        self.era_embedding = nn.Embedding(2, self.hidden_dim, dtype=torch.float32)
        # Pre-projection RMSNorm scale + Single-Zero residual output projection (W_out = 0)
        self.pre_norm_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.w_out = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False, dtype=torch.float32)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize non-zero internal embeddings and exact Single-Zero ``w_out = 0``."""
        with torch.no_grad():
            # Deterministic small-scale non-zero init for internal embeddings
            nn.init.normal_(self.presence_embeddings, mean=0.0, std=0.02)
            nn.init.normal_(self.reason_embeddings, mean=0.0, std=0.02)
            nn.init.normal_(self.era_embedding.weight, mean=0.0, std=0.02)
            nn.init.ones_(self.pre_norm_weight)
            # Single-Zero residual output projection: exact 0.000e+00 initial perturbation
            nn.init.zeros_(self.w_out.weight)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def ingest(
        self,
        *,
        features: Tensor,
        asset_uid: Tensor,
        market_id: Tensor,
        instrument_type: Tensor,
        decision_ts_ns: Tensor,
        label_avail_ts_ns: Tensor | None = None,
        public_avail_ts_ns: Tensor | None = None,
        presence_flags: Tensor | None = None,
        absent_reason: Tensor | None = None,
        presence_layout: str = "canonical_8",
        listing_epoch_id: Tensor | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> TypedEraBatch:
        """Validate and normalize raw batch tensors into a fail-closed ``TypedEraBatch``."""
        _assert_no_autocast_active("DatasetEraAdapter.ingest", tensors=(features,), module=self)
        if presence_layout not in ("canonical_8", "unified_6"):
            raise ValueError(
                f"Unsupported presence_layout={presence_layout!r}; "
                "expected 'canonical_8' or 'unified_6'"
            )
        # Layer 1: Strict IEEE FP32/FP64 & rank lifting
        feat_checked = attach_strict_fp32_backward_guard(
            _assert_float_ieee_tensor(features, "features"), "DatasetEraAdapter.ingest"
        )
        feat_4d, orig_ndim = _lift_features_to_4d(feat_checked)
        b, t, n, _f = feat_4d.shape
        dev = feat_4d.device

        uid_4d = _broadcast_btn_tensor(
            _assert_int_tensor(asset_uid, "asset_uid").to(device=dev),
            b=b,
            t=t,
            n=n,
            name="asset_uid",
            allow_asset_only=True,
        )
        mkt_4d = _broadcast_btn_tensor(
            _assert_int_tensor(market_id, "market_id").to(device=dev),
            b=b,
            t=t,
            n=n,
            name="market_id",
            allow_asset_only=True,
        )
        inst_4d = _broadcast_btn_tensor(
            _assert_int_tensor(instrument_type, "instrument_type").to(device=dev),
            b=b,
            t=t,
            n=n,
            name="instrument_type",
            allow_asset_only=True,
        )
        dec_4d = _broadcast_btn_tensor(
            _assert_int_tensor(decision_ts_ns, "decision_ts_ns").to(device=dev),
            b=b,
            t=t,
            n=n,
            name="decision_ts_ns",
            allow_time_only=True,
        )

        pub_4d: Tensor | None = None
        if public_avail_ts_ns is not None:
            pub_4d = _broadcast_btn_tensor(
                _assert_int_tensor(public_avail_ts_ns, "public_avail_ts_ns").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="public_avail_ts_ns",
                allow_time_only=True,
            )

        lbl_checked: Tensor | None = None
        if label_avail_ts_ns is not None:
            lbl_raw = _assert_int_tensor(label_avail_ts_ns, "label_avail_ts_ns").to(device=dev)
            if lbl_raw.ndim == 4:
                if lbl_raw.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"label_avail_ts_ns shape {tuple(lbl_raw.shape)} incompatible with "
                        f"(B={b}, T={t}, N={n}, H)"
                    )
                lbl_checked = lbl_raw
            else:
                lbl_checked = _broadcast_btn_tensor(
                    lbl_raw, b=b, t=t, n=n, name="label_avail_ts_ns", allow_time_only=True
                )

        valid_mask = uid_4d != PADDING_ASSET_UID
        if listing_epoch_id is None:
            epoch_4d = torch.where(
                valid_mask,
                torch.full_like(uid_4d, DEFAULT_LISTING_EPOCH_ID),
                torch.full_like(uid_4d, PADDING_ASSET_UID),
            )
        else:
            epoch_4d = _broadcast_btn_tensor(
                _assert_int_tensor(listing_epoch_id, "listing_epoch_id").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="listing_epoch_id",
                allow_asset_only=True,
            )

        # Validate Layer 2 & 3 invariants via shared fail-closed validator
        fm8_part = self._validate_core_invariants(
            uid_4d=uid_4d,
            mkt_4d=mkt_4d,
            inst_4d=inst_4d,
            dec_4d=dec_4d,
            lbl_checked=lbl_checked,
            pub_4d=pub_4d,
            epoch_4d=epoch_4d,
            valid_mask=valid_mask,
        )

        # Layer 4: Tri-state presence [ERA_ABSENT]=-1 enforcement & finite numeric invariants
        if presence_flags is None:
            pres_4d, inferred_reason_4d = infer_era_presence_and_reason(
                dataset_era=self.dataset_era,
                decision_ts_ns=dec_4d,
                market_id=mkt_4d,
                instrument_type=inst_4d,
                valid_mask=valid_mask,
            )
            if self.num_streams != pres_4d.shape[-1]:
                if self.num_streams < pres_4d.shape[-1]:
                    pres_4d = pres_4d[..., : self.num_streams]
                    inferred_reason_4d = inferred_reason_4d[..., : self.num_streams]
                else:
                    extra = self.num_streams - pres_4d.shape[-1]
                    pad_p = torch.full(
                        (b, t, n, extra), ERA_ABSENT_FLAG, dtype=torch.int8, device=dev
                    )
                    pad_r = torch.full(
                        (b, t, n, extra),
                        int(LabelAbsentReason.ERA_ABSENT),
                        dtype=torch.int16,
                        device=dev,
                    )
                    pres_4d = torch.cat([pres_4d, pad_p], dim=-1)
                    inferred_reason_4d = torch.cat([inferred_reason_4d, pad_r], dim=-1)
        else:
            if presence_layout == "unified_6":
                p6_chk = _assert_int_tensor(presence_flags, "presence_flags").to(device=dev)
                if p6_chk.ndim == 2:
                    p6_chk = p6_chk.unsqueeze(0).unsqueeze(0)
                elif p6_chk.ndim == 3:
                    p6_chk = p6_chk.unsqueeze(0)
                if p6_chk.ndim != 4 or p6_chk.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"presence_flags shape {tuple(p6_chk.shape)} incompatible with "
                        f"(B={b}, T={t}, N={n}, 6) for presence_layout='unified_6'"
                    )
                r6_chk: Tensor | None = None
                if absent_reason is not None:
                    r6_chk = _assert_int_tensor(absent_reason, "absent_reason").to(device=dev)
                    if r6_chk.ndim == 2:
                        r6_chk = r6_chk.unsqueeze(0).unsqueeze(0)
                    elif r6_chk.ndim == 3:
                        r6_chk = r6_chk.unsqueeze(0)
                    if r6_chk.shape != p6_chk.shape:
                        raise ValueError(
                            f"absent_reason shape {tuple(r6_chk.shape)} != "
                            f"presence_flags shape {tuple(p6_chk.shape)}"
                        )
                mapped_p, mapped_r = map_unified_6stream_to_canonical_8stream(
                    p6_chk,
                    r6_chk,
                    dataset_era=self.dataset_era,
                    decision_ts_ns=dec_4d,
                    market_id=mkt_4d,
                    instrument_type=inst_4d,
                    valid_mask=valid_mask,
                )
                if mapped_p.ndim != 4 or mapped_p.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"Mapped unified_6 presence_flags shape {tuple(mapped_p.shape)} "
                        f"incompatible with (B={b}, T={t}, N={n}, 8)"
                    )
                if self.num_streams != int(mapped_p.shape[-1]):
                    raise ValueError(
                        f"presence_layout='unified_6' maps to 8 canonical streams, incompatible "
                        f"with num_modality_streams={self.num_streams}"
                    )
                pres_4d = mapped_p
                inferred_reason_4d = mapped_r
                absent_reason = mapped_r
            else:
                p_raw = _assert_int_tensor(presence_flags, "presence_flags").to(device=dev)
                if p_raw.ndim == 2:
                    p_raw = p_raw.unsqueeze(0).unsqueeze(0)
                elif p_raw.ndim == 3:
                    p_raw = p_raw.unsqueeze(0)
                if p_raw.ndim != 4 or p_raw.shape[:3] != (b, t, n):
                    raise ValueError(
                        f"presence_flags shape {tuple(p_raw.shape)} incompatible with "
                        f"(B={b}, T={t}, N={n}, M)"
                    )
                if int(p_raw.shape[-1]) != self.num_streams:
                    raise ValueError(
                        f"presence_flags stream count {p_raw.shape[-1]} != "
                        f"num_modality_streams ({self.num_streams})"
                    )
                invalid_p = (p_raw < ERA_ABSENT_FLAG) | (p_raw > FRESH_FLAG)
                if bool(invalid_p.any().item()):
                    raise ValueError(
                        "presence_flags must contain only tri-state values in {-1, 0, +1}"
                    )
                pres_4d = p_raw.to(dtype=torch.int8)
                inferred_reason_4d = torch.where(
                    pres_4d == ERA_ABSENT_FLAG,
                    torch.full_like(pres_4d, int(LabelAbsentReason.ERA_ABSENT), dtype=torch.int16),
                    torch.full_like(pres_4d, int(LabelAbsentReason.OK), dtype=torch.int16),
                )

            # Structural era & instrument honesty check across ALL markets/instruments (US, CN,
            # CRYPTO, CRSP_PORTFOLIO_1926): any structurally absent stream MUST carry -1!
            self._validate_structural_presence_honesty(
                pres_4d=pres_4d,
                dec_4d=dec_4d,
                mkt_4d=mkt_4d,
                inst_4d=inst_4d,
                valid_mask=valid_mask,
            )

        # Validate caller-supplied absent_reason unconditionally (whether flags were inferred
        # or explicit!) BEFORE casting to int16 so 65536 never wraps or gets silently discarded.
        if absent_reason is None:
            reason_4d = inferred_reason_4d
        else:
            r_raw = _assert_int_tensor(absent_reason, "absent_reason").to(device=dev)
            if r_raw.ndim == 2:
                r_raw = r_raw.unsqueeze(0).unsqueeze(0)
            elif r_raw.ndim == 3:
                r_raw = r_raw.unsqueeze(0)
            if r_raw.shape != pres_4d.shape:
                raise ValueError(
                    f"absent_reason shape {tuple(r_raw.shape)} != "
                    f"presence_flags shape {tuple(pres_4d.shape)}"
                )
            for code in torch.unique(r_raw).tolist():
                if int(code) not in VALID_LABEL_ABSENT_REASON_CODES:
                    raise ValueError(
                        f"INVALID ABSENT_REASON CODE: got {int(code)}; valid codes="
                        f"{sorted(VALID_LABEL_ABSENT_REASON_CODES)}"
                    )
            reason_4d = r_raw.to(dtype=torch.int16)
            if presence_flags is None:
                # When presence_flags is inferred from caller-supplied absent_reason, reconcile
                # non-OK reasons (e.g. DATA_MISSING) to CARRY_FORWARD (0) and ERA_ABSENT to -1
                # instead of falsely claiming FRESH (+1) on a missing stream!
                pres_4d = torch.where(
                    valid_mask.unsqueeze(-1) & (reason_4d == int(LabelAbsentReason.ERA_ABSENT)),
                    torch.full_like(pres_4d, ERA_ABSENT_FLAG),
                    torch.where(
                        valid_mask.unsqueeze(-1)
                        & (pres_4d == FRESH_FLAG)
                        & (reason_4d != int(LabelAbsentReason.OK)),
                        torch.full_like(pres_4d, STALE_PIT_FLAG),
                        pres_4d,
                    ),
                )
            self._validate_structural_presence_honesty(
                pres_4d=pres_4d,
                dec_4d=dec_4d,
                mkt_4d=mkt_4d,
                inst_4d=inst_4d,
                valid_mask=valid_mask,
                reason_4d=reason_4d,
            )

        # Finite numeric invariants — ZERO silent NaN/Inf propagation (zero-sync on graph capture!)
        capturing = _is_cuda_capturing(feat_4d.device)
        finite_mask = torch.isfinite(feat_4d)
        if not capturing and not bool(finite_mask.all().item()):
            if self.config.reject_any_nonfinite:
                n_bad = int((~finite_mask).sum().item())
                raise ValueError(
                    f"NON-FINITE FEATURE VIOLATION: {n_bad} NaN/Inf values detected in features"
                )
            active_bad = (~finite_mask) & valid_mask.unsqueeze(-1)
            if bool(active_bad.any().item()):
                n_bad = int(active_bad.sum().item())
                raise ValueError(
                    f"NON-FINITE ACTIVE FEATURE VIOLATION: {n_bad} NaN/Inf values on valid rows"
                )
            # Replace non-finite values on padded slots BEFORE any differentiable op
            feat_4d = torch.where(finite_mask, feat_4d, torch.zeros_like(feat_4d))
        elif capturing and not self.config.reject_any_nonfinite:
            feat_4d = torch.where(finite_mask, feat_4d, torch.zeros_like(feat_4d))

        meta: dict[str, Any] = {
            "v15_schema_version": V15_FAMILIES_SCHEMA_VERSION,
            "dataset_era": self.dataset_era.value,
            "data_mode": self.data_mode.value,
            "num_valid_entries": -1 if capturing else int(valid_mask.sum().item()),
            "num_era_absent_slots": (
                -1 if capturing else int((pres_4d == ERA_ABSENT_FLAG).sum().item())
            ),
        }
        if extra_metadata:
            meta.update(dict(extra_metadata))

        return TypedEraBatch(
            features=feat_4d,
            presence_flags=pres_4d,
            absent_reason=reason_4d,
            asset_uid=uid_4d,
            market_id=mkt_4d,
            instrument_type=inst_4d,
            decision_ts_ns=dec_4d,
            label_avail_ts_ns=lbl_checked,
            public_avail_ts_ns=pub_4d,
            fm8_partition_id=fm8_part,
            valid_mask=valid_mask,
            dataset_era=self.dataset_era,
            data_mode=self.data_mode,
            original_ndim=orig_ndim,
            listing_epoch_id=epoch_4d,
            metadata=meta,
        )

    def _validate_core_invariants(
        self,
        *,
        uid_4d: Tensor,
        mkt_4d: Tensor,
        inst_4d: Tensor,
        dec_4d: Tensor,
        lbl_checked: Tensor | None,
        pub_4d: Tensor | None,
        epoch_4d: Tensor,
        valid_mask: Tensor,
    ) -> Tensor:
        """Enforce Layers 2 & 3: Mode A seal, causal clocks, 62-bit UIDs, and original FM-8."""
        b, t, n = uid_4d.shape

        # Layer 2: Hard Mode A seal (unconditional across all timestamps) & causal ordering
        enforce_mode_a_seal(
            self.data_mode,
            decision_ts_ns=dec_4d,
            label_avail_ts_ns=lbl_checked,
            public_avail_ts_ns=pub_4d,
        )

        # P2-5: Validate 62-bit asset_uid range BEFORE any other indexing
        validate_asset_uid_range(uid_4d, valid_mask)

        has_any_valid = _cpu_safe_any(valid_mask)
        if has_any_valid:
            if _cpu_safe_masked_min_int(epoch_4d, valid_mask) < 1:
                raise ValueError("LISTING_EPOCH VIOLATION: active listing_epoch_id must be >= 1")
            # Fail-closed check: duplicate valid asset_uid within any (b, t) session violates §12.2
            if uid_4d.device.type == "cpu":
                u_np_chk = uid_4d.detach().numpy()
                vm_np_chk = valid_mask.detach().numpy()
                for b_i in range(b):
                    for t_i in range(t):
                        uv_np = u_np_chk[b_i, t_i][vm_np_chk[b_i, t_i]]
                        if uv_np.size > 1:
                            us_np = np.sort(uv_np)
                            if bool(np.any(us_np[1:] == us_np[:-1])):
                                raise ValueError(
                                    f"DUPLICATE ASSET_UID VIOLATION at (b={b_i}, t={t_i}): each "
                                    "active asset in a session must have a unique 64-bit asset_uid"
                                )
            else:
                for b_i in range(b):
                    for t_i in range(t):
                        u_valid = uid_4d[b_i, t_i][valid_mask[b_i, t_i]]
                        if u_valid.numel() > 1:
                            u_sorted, _ = torch.sort(u_valid)
                            if bool((u_sorted[1:] == u_sorted[:-1]).any().item()):
                                raise ValueError(
                                    f"DUPLICATE ASSET_UID VIOLATION at (b={b_i}, t={t_i}): each "
                                    "active asset in a session must have a unique 64-bit asset_uid"
                                )
            min_active_ts, max_active_ts = _cpu_safe_masked_min_max_int(dec_4d, valid_mask)
            if min_active_ts < EARLIEST_VALID_TS_NS:
                raise ValueError(
                    f"Active decision_ts_ns {min_active_ts} precedes earliest valid era "
                    f"1926-01-01Z ({EARLIEST_VALID_TS_NS})"
                )
            if max_active_ts >= MAX_VALID_TS_NS:
                raise ValueError(
                    f"TIMESTAMP UPPER BOUND VIOLATION: active decision_ts_ns {max_active_ts} "
                    f">= MAX_VALID_TS_NS ({MAX_VALID_TS_NS}, 1 << 62)"
                )
            if (
                self.dataset_era == DatasetEra.DATASET_2000
                and min_active_ts < MODERN_2000_START_TS_NS
            ):
                raise ValueError(
                    f"dataset_2000 rejects pre-2000 timestamp {min_active_ts} "
                    f"(< {MODERN_2000_START_TS_NS}); use dataset_1926 for century data"
                )
            # Enforce non-decreasing chronological decision_ts_ns along temporal axis T per entity
            # track and per FM-8 partition (and per column ONLY when enforce_invariant_columns=True
            # so legitimate cross-market column swaps under default 'realign' policy succeed!).
            if t > 1:
                if uid_4d.device.type == "cpu":
                    dec_l: Any = dec_4d.detach().numpy()
                    vm_l: Any = valid_mask.detach().numpy()
                    uid_l: Any = uid_4d.detach().numpy()
                    mkt_l: Any = mkt_4d.detach().numpy()
                    inst_l: Any = inst_4d.detach().numpy()
                    ep_l: Any = epoch_4d.detach().numpy()
                else:
                    dec_l = dec_4d.detach().cpu().tolist()
                    vm_l = valid_mask.detach().cpu().tolist()
                    uid_l = uid_4d.detach().cpu().tolist()
                    mkt_l = mkt_4d.detach().cpu().tolist()
                    inst_l = inst_4d.detach().cpu().tolist()
                    ep_l = epoch_4d.detach().cpu().tolist()
                check_col = bool(self.config.enforce_invariant_columns)
                for b_i in range(b):
                    col_prev: list[int | None] = [None] * n
                    track_prev: dict[tuple[int, int, int, int], int] = {}
                    part_prev_max: dict[tuple[int, int], int] = {}
                    for t_i in range(t):
                        step_part_min: dict[tuple[int, int], int] = {}
                        step_part_max: dict[tuple[int, int], int] = {}
                        for n_i in range(n):
                            if not vm_l[b_i][t_i][n_i]:
                                continue
                            d_val = int(dec_l[b_i][t_i][n_i])
                            if check_col:
                                prev_c = col_prev[n_i]
                                if prev_c is not None and d_val < prev_c:
                                    raise ValueError(
                                        "TEMPORAL ORDER VIOLATION: decision_ts_ns decreased "
                                        f"along T at (b={b_i}, n={n_i}, t={t_i}): "
                                        f"{d_val} < {prev_c}"
                                    )
                                col_prev[n_i] = d_val
                            t_key = (
                                int(mkt_l[b_i][t_i][n_i]),
                                int(inst_l[b_i][t_i][n_i]),
                                int(uid_l[b_i][t_i][n_i]),
                                int(ep_l[b_i][t_i][n_i]),
                            )
                            prev_t = track_prev.get(t_key)
                            if prev_t is not None and d_val < prev_t:
                                raise ValueError(
                                    f"TEMPORAL ORDER VIOLATION: entity track {t_key} decreased "
                                    f"along T at (b={b_i}, t={t_i}): {d_val} < {prev_t}"
                                )
                            track_prev[t_key] = d_val
                            p_key = (int(mkt_l[b_i][t_i][n_i]), int(inst_l[b_i][t_i][n_i]))
                            if p_key not in step_part_min or d_val < step_part_min[p_key]:
                                step_part_min[p_key] = d_val
                            if p_key not in step_part_max or d_val > step_part_max[p_key]:
                                step_part_max[p_key] = d_val
                        for p_key, cur_min in step_part_min.items():
                            prev_max = part_prev_max.get(p_key)
                            if prev_max is not None and cur_min < prev_max:
                                raise ValueError(
                                    f"TEMPORAL ORDER VIOLATION: reversed session clocks along T "
                                    f"for partition {p_key} at (b={b_i}, t={t_i}): "
                                    f"{cur_min} < {prev_max}"
                                )
                            part_prev_max[p_key] = step_part_max[p_key]

        if pub_4d is not None:
            pub_4d = _assert_int_tensor(pub_4d, "public_avail_ts_ns").to(device=uid_4d.device)
        if lbl_checked is not None:
            lbl_checked = _assert_int_tensor(lbl_checked, "label_avail_ts_ns").to(
                device=uid_4d.device
            )

        if pub_4d is not None and has_any_valid:
            min_active_pub = _cpu_safe_masked_min_int(pub_4d, valid_mask)
            if min_active_pub < EARLIEST_VALID_TS_NS:
                raise ValueError(
                    f"INVALID PUBLIC AVAILABILITY TIMESTAMP: active public_avail_ts_ns "
                    f"{min_active_pub} precedes 1926-01-01Z ({EARLIEST_VALID_TS_NS}; "
                    "INT64_MIN/NaT is forbidden on active observations)"
                )
            lookahead = valid_mask & (pub_4d > dec_4d)
            if _cpu_safe_any(lookahead):
                n_bad = _cpu_safe_sum_int(lookahead)
                raise ValueError(
                    f"CAUSAL LOOKAHEAD VIOLATION: {n_bad} active observations have "
                    "public_avail_ts_ns > decision_ts_ns"
                )

        if lbl_checked is not None and has_any_valid:
            if lbl_checked.ndim == 4:
                dec_cmp = dec_4d.unsqueeze(-1).expand_as(lbl_checked)
                active_lbl_mask = valid_mask.unsqueeze(-1).expand_as(lbl_checked)
            else:
                dec_cmp = dec_4d
                active_lbl_mask = valid_mask
            is_unknown_sentinel = lbl_checked == INT64_MIN
            bad_pre_era = (
                active_lbl_mask & (~is_unknown_sentinel) & (lbl_checked < EARLIEST_VALID_TS_NS)
            )
            if _cpu_safe_any(bad_pre_era):
                bad_min = _cpu_safe_masked_min_int(lbl_checked, bad_pre_era)
                raise ValueError(
                    f"INVALID LABEL MATURITY TIMESTAMP: active label_avail_ts_ns {bad_min} "
                    f"precedes 1926-01-01Z ({EARLIEST_VALID_TS_NS}) and is not the canonical "
                    f"INT64_MIN unknown-maturity sentinel ({INT64_MIN})"
                )
            valid_lbl = active_lbl_mask & (~is_unknown_sentinel)
            retro_lbl = valid_lbl & (lbl_checked <= dec_cmp)
            if _cpu_safe_any(retro_lbl):
                raise ValueError(
                    "LABEL CAUSALITY VIOLATION: active label_avail_ts_ns <= decision_ts_ns"
                )

        # Layer 3 (P2-5): Validate original market_id and instrument_type BEFORE packing!
        validate_original_market_and_instrument(mkt_4d, inst_4d, valid_mask)
        allowed_mkts = {int(m) for m in self.era_spec.allowed_markets}
        allowed_insts = {int(i) for i in self.era_spec.allowed_instruments}
        if has_any_valid:
            pair_keys = _cpu_safe_masked_unique_ints(mkt_4d * 16 + inst_4d, valid_mask)
            seen_markets: set[int] = set()
            seen_insts: set[int] = set()
            for key in pair_keys:
                m_val = int(key) // 16
                i_val = int(key) % 16
                if (m_val, i_val) not in LEGAL_MARKET_INSTRUMENT_PAIRS:
                    raise ValueError(
                        f"FM-8 ILLEGAL PAIR: (market_id={m_val}, instrument_type={i_val}) "
                        "is not a legal jurisdiction/instrument combination"
                    )
                if m_val not in allowed_mkts:
                    raise ValueError(
                        f"FM-8 ERA VIOLATION: market_id={m_val} is not allowed in "
                        f"{self.dataset_era.value} (allowed={sorted(allowed_mkts)})"
                    )
                if i_val not in allowed_insts:
                    raise ValueError(
                        f"FM-8 INSTRUMENT VIOLATION: instrument_type={i_val} is not allowed in "
                        f"{self.dataset_era.value} (allowed={sorted(allowed_insts)})"
                    )
                seen_markets.add(m_val)
                seen_insts.add(i_val)

            if self.config.strict_single_market and len(seen_markets) > 1:
                raise ValueError(
                    "FM-8 STRICT SINGLE-MARKET VIOLATION: batch mixes markets "
                    f"{sorted(seen_markets)}"
                )
            if self.config.strict_single_instrument_type and len(seen_insts) > 1:
                raise ValueError(
                    "FM-8 STRICT SINGLE-INSTRUMENT VIOLATION: batch mixes instrument types "
                    f"{sorted(seen_insts)}"
                )

        if self.config.enforce_invariant_columns and not columns_have_invariant_identity(
            uid_4d, mkt_4d, inst_4d, epoch_4d, valid_mask
        ):
            raise ValueError(
                "TEMPORAL TRACK IDENTITY VIOLATION: panel column changed "
                "(asset_uid, market_id, instrument_type, listing_epoch_id) across T"
            )

        return compute_fm8_partition_ids(mkt_4d, inst_4d, valid_mask)

    def _validate_structural_presence_honesty(
        self,
        *,
        pres_4d: Tensor,
        dec_4d: Tensor,
        mkt_4d: Tensor,
        inst_4d: Tensor,
        valid_mask: Tensor,
        reason_4d: Tensor | None = None,
    ) -> None:
        """Enforce structural era & instrument absence (incl. CRSP_PORTFOLIO_1926 intraday)."""
        if not _cpu_safe_any(valid_mask):
            return
        expected_pres, _ = infer_era_presence_and_reason(
            dataset_era=self.dataset_era,
            decision_ts_ns=dec_4d,
            market_id=mkt_4d,
            instrument_type=inst_4d,
            valid_mask=valid_mask,
        )
        m_cmp = min(int(pres_4d.shape[-1]), int(expected_pres.shape[-1]))
        structural_absent = valid_mask.unsqueeze(-1) & (
            expected_pres[..., :m_cmp] == ERA_ABSENT_FLAG
        )
        violated = structural_absent & (pres_4d[..., :m_cmp] != ERA_ABSENT_FLAG)
        if _cpu_safe_any(violated):
            bad_streams = [s_i for s_i in range(m_cmp) if _cpu_safe_any(violated[..., s_i])]
            raise ValueError(
                f"ERA HONESTY VIOLATION ({self.dataset_era.value}): structurally absent "
                f"modality streams {bad_streams} must carry explicit [ERA_ABSENT]=-1 flag"
            )
        if reason_4d is not None:
            r_viol = structural_absent & (
                reason_4d[..., :m_cmp] != int(LabelAbsentReason.ERA_ABSENT)
            )
            if _cpu_safe_any(r_viol):
                bad_r_streams = [s_i for s_i in range(m_cmp) if _cpu_safe_any(r_viol[..., s_i])]
                raise ValueError(
                    f"ERA HONESTY VIOLATION ({self.dataset_era.value}): structurally absent "
                    f"modality streams {bad_r_streams} must carry LabelAbsentReason.ERA_ABSENT"
                )
            active_m = valid_mask.unsqueeze(-1).expand_as(pres_4d)
            fresh_contradiction = (
                active_m & (pres_4d == FRESH_FLAG) & (reason_4d != int(LabelAbsentReason.OK))
            )
            if _cpu_safe_any(fresh_contradiction):
                bad_f_streams = [
                    s_i
                    for s_i in range(int(pres_4d.shape[-1]))
                    if _cpu_safe_any(fresh_contradiction[..., s_i])
                ]
                raise ValueError(
                    f"PRESENCE/REASON CONTRADICTION ({self.dataset_era.value}): FRESH (+1) "
                    f"modality streams {bad_f_streams} cannot carry non-OK absent_reason"
                )
            era_ok_contradiction = (
                active_m & (pres_4d == ERA_ABSENT_FLAG) & (reason_4d == int(LabelAbsentReason.OK))
            )
            if _cpu_safe_any(era_ok_contradiction):
                bad_e_streams = [
                    s_i
                    for s_i in range(int(pres_4d.shape[-1]))
                    if _cpu_safe_any(era_ok_contradiction[..., s_i])
                ]
                raise ValueError(
                    f"PRESENCE/REASON CONTRADICTION ({self.dataset_era.value}): ERA_ABSENT (-1) "
                    f"modality streams {bad_e_streams} cannot carry LabelAbsentReason.OK"
                )
            stale_era_contradiction = (
                active_m
                & (pres_4d == STALE_PIT_FLAG)
                & (reason_4d == int(LabelAbsentReason.ERA_ABSENT))
            )
            if _cpu_safe_any(stale_era_contradiction):
                bad_s_streams = [
                    s_i
                    for s_i in range(int(pres_4d.shape[-1]))
                    if _cpu_safe_any(stale_era_contradiction[..., s_i])
                ]
                raise ValueError(
                    f"PRESENCE/REASON CONTRADICTION ({self.dataset_era.value}): STALE_PIT (0) "
                    f"modality streams {bad_s_streams} cannot carry LabelAbsentReason.ERA_ABSENT"
                )

    def validate_batch(self, batch: TypedEraBatch) -> None:
        """Fail-closed re-validation of any prebuilt ``TypedEraBatch`` (closes P0-13!).

        Ensures a prebuilt Mode B or wrong-era batch CANNOT bypass Mode A seal, era bounds,
        causal clocks, FM-8 partitioning, ``[ERA_ABSENT]=-1`` honesty, or finite invariants.
        """
        if not isinstance(batch, TypedEraBatch):
            raise TypeError(f"Expected TypedEraBatch, got {type(batch).__name__}")
        batch_era = parse_dataset_era(batch.dataset_era)
        batch_mode = parse_data_mode(batch.data_mode)
        if batch_era != self.dataset_era:
            raise ValueError(
                f"DATASET ERA MISMATCH: batch.dataset_era={batch_era.value!r} != "
                f"adapter.dataset_era={self.dataset_era.value!r}"
            )
        if batch_mode != self.data_mode:
            if self.data_mode == DataMode.MODE_A_PRE2024:
                raise ValueError(
                    "MODE_A_PRE2024 SEAL VIOLATION: refusing MODE_B_LIVE_T0 TypedEraBatch "
                    "on a sealed MODE_A_PRE2024 adapter"
                )
            raise ValueError(
                f"DATA MODE MISMATCH: batch.data_mode={batch_mode.value!r} != "
                f"adapter.data_mode={self.data_mode.value!r}"
            )

        feat = _assert_float_ieee_tensor(batch.features, "batch.features")
        if feat.ndim != 4:
            raise ValueError(f"batch.features must be 4D (B,T,N,F), got {tuple(feat.shape)}")
        b, t, n, _f = feat.shape

        uid = _assert_int_tensor(batch.asset_uid, "batch.asset_uid")
        mkt = _assert_int_tensor(batch.market_id, "batch.market_id")
        inst = _assert_int_tensor(batch.instrument_type, "batch.instrument_type")
        dec = _assert_int_tensor(batch.decision_ts_ns, "batch.decision_ts_ns")
        if not (uid.shape == mkt.shape == inst.shape == dec.shape == (b, t, n)):
            raise ValueError("TypedEraBatch metadata shapes do not match (B, T, N)")

        expected_valid = uid != PADDING_ASSET_UID
        if batch.valid_mask.dtype != torch.bool:
            raise TypeError(
                f"TypedEraBatch valid_mask must have torch.bool dtype, got {batch.valid_mask.dtype}"
            )
        if batch.valid_mask.shape != (b, t, n) or not bool(
            torch.equal(batch.valid_mask.to(device=uid.device), expected_valid)
        ):
            raise ValueError("TypedEraBatch valid_mask inconsistent with asset_uid != -1")

        epoch_4d = _assert_int_tensor(batch.effective_listing_epoch_id, "batch.listing_epoch_id")
        if epoch_4d.shape != (b, t, n):
            raise ValueError("TypedEraBatch listing_epoch_id shape mismatch")

        pub_checked: Tensor | None = None
        if batch.public_avail_ts_ns is not None:
            pub_checked = _assert_int_tensor(
                batch.public_avail_ts_ns, "batch.public_avail_ts_ns"
            ).to(device=uid.device)
            if pub_checked.shape != (b, t, n):
                raise ValueError(
                    f"TypedEraBatch public_avail_ts_ns shape {tuple(pub_checked.shape)} != "
                    f"{(b, t, n)}"
                )

        lbl_checked: Tensor | None = None
        if batch.label_avail_ts_ns is not None:
            lbl_checked = _assert_int_tensor(batch.label_avail_ts_ns, "batch.label_avail_ts_ns").to(
                device=uid.device
            )
            if not (
                lbl_checked.shape == (b, t, n)
                or (lbl_checked.ndim == 4 and lbl_checked.shape[:3] == (b, t, n))
            ):
                raise ValueError(
                    f"TypedEraBatch label_avail_ts_ns shape {tuple(lbl_checked.shape)} "
                    f"incompatible with {(b, t, n)}"
                )

        expected_fm8 = self._validate_core_invariants(
            uid_4d=uid,
            mkt_4d=mkt,
            inst_4d=inst,
            dec_4d=dec,
            lbl_checked=lbl_checked,
            pub_4d=pub_checked,
            epoch_4d=epoch_4d,
            valid_mask=expected_valid,
        )
        fm8_checked = _assert_int_tensor(batch.fm8_partition_id, "batch.fm8_partition_id").to(
            device=uid.device
        )
        if fm8_checked.shape != (b, t, n) or not bool(torch.equal(fm8_checked, expected_fm8)):
            raise ValueError(
                "TypedEraBatch fm8_partition_id inconsistent with (market_id, instrument_type)"
            )

        pres = _assert_int_tensor(batch.presence_flags, "batch.presence_flags")
        if pres.shape != (b, t, n, self.num_streams):
            raise ValueError(
                f"TypedEraBatch presence_flags shape {tuple(pres.shape)} != "
                f"(B={b}, T={t}, N={n}, M={self.num_streams})"
            )
        if _cpu_safe_any((pres < ERA_ABSENT_FLAG) | (pres > FRESH_FLAG)):
            raise ValueError("TypedEraBatch presence_flags must lie in {-1, 0, +1}")
        self._validate_structural_presence_honesty(
            pres_4d=pres,
            dec_4d=dec,
            mkt_4d=mkt,
            inst_4d=inst,
            valid_mask=expected_valid,
        )
        reason_checked = _assert_int_tensor(batch.absent_reason, "batch.absent_reason")
        if reason_checked.shape != pres.shape:
            raise ValueError(
                f"TypedEraBatch absent_reason shape {tuple(reason_checked.shape)} != "
                f"presence_flags shape {tuple(pres.shape)}"
            )
        for code in _cpu_safe_masked_unique_ints(reason_checked):
            if int(code) not in VALID_LABEL_ABSENT_REASON_CODES:
                raise ValueError(
                    f"INVALID ABSENT_REASON CODE: got {int(code)}; valid codes="
                    f"{sorted(VALID_LABEL_ABSENT_REASON_CODES)}"
                )
        self._validate_structural_presence_honesty(
            pres_4d=pres,
            dec_4d=dec,
            mkt_4d=mkt,
            inst_4d=inst,
            valid_mask=expected_valid,
            reason_4d=reason_checked,
        )

        finite_mask = torch.isfinite(feat)
        if not _cpu_safe_all(finite_mask):
            if self.config.reject_any_nonfinite or _cpu_safe_any(
                (~finite_mask) & expected_valid.unsqueeze(-1)
            ):
                raise ValueError("NON-FINITE FEATURE VIOLATION in prebuilt TypedEraBatch")

    def modulate_hidden(
        self,
        hidden: Tensor,
        batch: TypedEraBatch,
        *,
        check_finite: bool | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Apply additive-first ``[ERA_ABSENT]=-1`` modulation to hidden state ``(B, T, N, D)``.

        - ``enabled=False`` returns ``hidden`` unmodified (``0.000e+00`` bit-exact identity).
        - ``enabled=True`` ALWAYS re-validates ``batch`` on CPU / explicit ``check_finite=True``
          (while skipping host-device syncs on deferred non-CPU ``check_finite=None`` hot paths)
          and yields ``0.000e+00`` initial perturbation via Single-Zero ``w_out = 0``.
        """
        _assert_no_autocast_active(
            "DatasetEraAdapter.modulate_hidden", tensors=(hidden,), module=self
        )
        h_checked = _assert_float_ieee_tensor(hidden, "hidden")
        if not self.enabled:
            return attach_strict_fp32_backward_guard(h_checked, "DatasetEraAdapter.modulate_hidden")

        defer_sync = (
            out_err_flag is not None
            or check_finite is False
            or (check_finite is None and h_checked.device.type != "cpu")
        )
        if not defer_sync:
            self.validate_batch(batch)

        _record_or_raise_device_flag(
            ~torch.isfinite(h_checked).all(),
            "NON-FINITE HIDDEN STATE passed to DatasetEraAdapter.modulate_hidden",
            out_err_flag=out_err_flag,
            bit=1,
            check_finite=check_finite,
        )

        h_4d, orig_ndim = _lift_features_to_4d(h_checked)
        b, t, n, d = h_4d.shape
        if d != self.hidden_dim:
            raise ValueError(f"hidden last dim {d} != hidden_dim ({self.hidden_dim})")
        if (b, t, n) != batch.shape_btn:
            raise ValueError(
                f"hidden spatial shape {(b, t, n)} != batch.shape_btn {batch.shape_btn}"
            )

        orig_dtype = h_4d.dtype
        dev = h_4d.device

        # Map tri-state {-1, 0, +1} -> {0, 1, 2} and LabelAbsentReason codes -> [0, R-1]
        state_idx = (batch.presence_flags.to(device=dev, dtype=torch.long) + 1).clamp(0, 2)
        reason_idx = batch.absent_reason.to(device=dev, dtype=torch.long).clamp(
            0, self.num_reason_codes - 1
        )
        stream_ids = torch.arange(self.num_streams, device=dev, dtype=torch.long).view(
            1, 1, 1, self.num_streams
        )
        # Gather presence + reason embeddings -> (B, T, N, M, D)
        emb_pres = self.presence_embeddings.to(device=dev, dtype=torch.float32)[
            stream_ids, state_idx
        ]
        emb_reas = self.reason_embeddings.to(device=dev, dtype=torch.float32)[
            stream_ids, reason_idx
        ]
        # FP64 mean across streams prevents accumulation drift while distinguishing every reason
        pres_ctx = (emb_pres + emb_reas).to(dtype=torch.float64).mean(dim=-2)

        era_idx = 0 if batch.dataset_era == DatasetEra.DATASET_1926 else 1
        era_vec = self.era_embedding.weight[era_idx].to(device=dev, dtype=torch.float64)
        ctx_64 = pres_ctx + era_vec.view(1, 1, 1, d)

        # FP64 RMSNorm for extreme-scale stability
        rms = torch.sqrt(ctx_64.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
        ctx_norm = (ctx_64 / rms) * self.pre_norm_weight.to(device=dev, dtype=torch.float64)
        ctx_fp32 = ctx_norm.to(dtype=torch.float32)

        delta = _cpu_row_exact_linear(self.w_out, ctx_fp32).to(dtype=orig_dtype)
        # Strictly zero residual on padding rows (enforce boolean 0/1 mask!)
        valid_f = (
            batch.valid_mask.to(device=dev, dtype=torch.bool).to(dtype=orig_dtype).unsqueeze(-1)
        )
        out_4d = attach_strict_fp32_backward_guard(
            h_4d + delta * valid_f, "DatasetEraAdapter.modulate_hidden"
        )

        if orig_ndim == 2:
            return out_4d.squeeze(0).squeeze(0)
        if orig_ndim == 3:
            return out_4d.squeeze(0)
        return out_4d

    def forward(
        self,
        hidden: Tensor,
        batch: TypedEraBatch,
        *,
        check_finite: bool | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        return self.modulate_hidden(
            hidden, batch, check_finite=check_finite, out_err_flag=out_err_flag
        )


class ObservedSlotEncoder(nn.Module):
    """Mask-pure per-feature tri-state ``EraTag`` encoder (``U-10``, pure IEEE FP32 ``#1934``).

    Supports arbitrary feature counts ``n_features >= 1`` (or explicit packed triplet layouts
    ``packed_triplet_slots`` without hardcoded ``78``/``420`` checks!). Preserves:
      - ``STALE_PIT (0)`` as ACTIVE valid PIT data (``m_val = (era_tag >= 0)``) with learned
        continuous ``exp(-log_age / tau_j)`` decay.
      - Exact ``0.000e+00`` value and gradient sensitivity to ``ERA_ABSENT (-1)`` slots even when
        raw absent entries hold ``±1e6`` or ``NaN`` (masked BEFORE projection).
      - Variance-stabilized ``1 / sqrt(sum(m_val) + 1.0)`` scaling preventing pre-1992 vs 2023
        ``sqrt(F / F_obs)`` LayerNorm gain drift.
      - Opt-in Single-Zero ``FiLM`` residual ``modulate(h, ...)`` with ``w_out = 0`` at init and
        ``enabled=False => 0.000e+00`` bit-exact identity.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int,
        *,
        enabled: bool = True,
        packed_triplet_slots: int | None = None,
        preserve_phase_norm: bool = False,
        era_dropout_prob: float = 0.0,
        init_tau: float = 2.0,
        rms_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if type(n_features) is not int or n_features < 1:
            raise ValueError(f"n_features must be strict int >= 1, got {n_features!r}")
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be strict int >= 1, got {hidden_dim!r}")
        if type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool, got {type(enabled).__name__}")
        if type(preserve_phase_norm) is not bool:
            raise TypeError(
                f"preserve_phase_norm must be strict bool, got {type(preserve_phase_norm).__name__}"
            )
        if packed_triplet_slots is not None:
            if type(packed_triplet_slots) is not int or packed_triplet_slots < 1:
                raise ValueError(
                    "packed_triplet_slots must be strict int >= 1 or None, "
                    f"got {packed_triplet_slots!r}"
                )
            if packed_triplet_slots != n_features:
                raise ValueError(
                    f"packed_triplet_slots ({packed_triplet_slots}) "
                    f"must match n_features ({n_features})"
                )
        if (
            isinstance(era_dropout_prob, bool)
            or not isinstance(era_dropout_prob, (int, float))
            or not math.isfinite(float(era_dropout_prob))
            or not (0.0 <= float(era_dropout_prob) < 1.0)
        ):
            raise ValueError(
                f"era_dropout_prob must be finite float in [0.0, 1.0), got {era_dropout_prob!r}"
            )
        if (
            isinstance(init_tau, bool)
            or not isinstance(init_tau, (int, float))
            or not math.isfinite(float(init_tau))
            or float(init_tau) <= 0.0
        ):
            raise ValueError(f"init_tau must be finite float > 0, got {init_tau!r}")
        if (
            isinstance(rms_eps, bool)
            or not isinstance(rms_eps, (int, float))
            or not math.isfinite(float(rms_eps))
            or float(rms_eps) <= 0.0
        ):
            raise ValueError(f"rms_eps must be finite float > 0, got {rms_eps!r}")

        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)
        self.enabled = bool(enabled)
        self.packed_triplet_slots = packed_triplet_slots
        self.preserve_phase_norm = bool(preserve_phase_norm)
        self.era_dropout_prob = float(era_dropout_prob)
        self.rms_eps = float(rms_eps)

        self.w_val = nn.Linear(self.n_features, self.hidden_dim, bias=False, dtype=torch.float32)
        self.w_abs = nn.Linear(self.n_features, self.hidden_dim, bias=False, dtype=torch.float32)
        self.w_stale = nn.Linear(self.n_features, self.hidden_dim, bias=False, dtype=torch.float32)
        self.w_fresh = nn.Linear(self.n_features, self.hidden_dim, bias=False, dtype=torch.float32)
        self.log_tau = nn.Parameter(
            torch.full((self.n_features,), math.log(float(init_tau)), dtype=torch.float32)
        )
        self.out_norm_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))

        # Single-Zero FiLM residual bridge (w_out = 0 => exact 0.000e+00 initial modulation!)
        self.film_h_norm_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.film_gamma = nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)
        self.film_beta = nn.Linear(self.hidden_dim, self.hidden_dim, dtype=torch.float32)
        self.w_out = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False, dtype=torch.float32)
        self.register_buffer("_dropout_step", torch.zeros((), dtype=torch.int64), persistent=True)
        self.reset_parameters()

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
        step_key = prefix + "_dropout_step"
        had_step = step_key in state_dict
        if not had_step:
            with torch.no_grad():
                self._dropout_step.zero_()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if not had_step and step_key in missing_keys:
            missing_keys.remove(step_key)

    def reset_parameters(self) -> None:
        with torch.no_grad():
            std_f = 1.0 / math.sqrt(float(self.n_features))
            for lin in (self.w_val, self.w_abs, self.w_stale, self.w_fresh):
                nn.init.normal_(lin.weight, mean=0.0, std=std_f)
            nn.init.ones_(self.out_norm_weight)
            nn.init.ones_(self.film_h_norm_weight)
            nn.init.normal_(self.film_gamma.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.film_gamma.bias)
            nn.init.normal_(self.film_beta.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.film_beta.bias)
            nn.init.zeros_(self.w_out.weight)

    @staticmethod
    def unpack_triplets(
        packed: Tensor, *, n_slots: int | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Unpack arbitrary ``(..., 3 * F)`` ``[val, era_tag, log_age]`` triplets."""
        _assert_float_ieee_tensor(packed, "packed")
        last_dim = int(packed.shape[-1])
        if last_dim < 3 or (last_dim % 3) != 0:
            raise ValueError(
                f"packed triplet tensor last dim must be a positive multiple of 3, got {last_dim}"
            )
        slots = last_dim // 3
        if n_slots is not None and slots != int(n_slots):
            raise ValueError(f"Expected {n_slots} packed triplet slots, got {slots}")
        tri = packed.reshape(*packed.shape[:-1], slots, 3)
        vals = tri[..., 0]
        raw_tag = tri[..., 1]
        raw_age = tri[..., 2]
        if not bool(torch.isfinite(raw_tag).all()):
            raise ValueError("unpack_triplets: non-finite era_tag (NaN/Inf) in packed triplet")
        if bool(((raw_tag != torch.trunc(raw_tag)) | (raw_tag < -1.0) | (raw_tag > 1.0)).any()):
            raise ValueError(
                "unpack_triplets: era_tag in packed triplet must be exact {-1.0, 0.0, +1.0}"
            )
        era_tag = raw_tag.to(dtype=torch.int8)
        active = era_tag >= 0
        if bool(((~torch.isfinite(raw_age) | (raw_age < 0.0)) & active).any()):
            raise ValueError(
                "unpack_triplets: active slots require finite non-negative log_age >= 0.0"
            )
        log_age = torch.where(active, raw_age, torch.zeros_like(raw_age))
        return vals, era_tag, log_age

    def encode(
        self,
        values: Tensor,
        era_tag: Tensor,
        *,
        log_age: Tensor | None = None,
        check_finite: bool | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Encode ``values (..., F)`` with tri-state ``era_tag in {-1, 0, +1}`` to ``(..., D)``."""
        _assert_no_autocast_active(
            "ObservedSlotEncoder.encode", tensors=(values, log_age), module=self
        )
        v_t = _assert_float_ieee_tensor(values, "values")
        if v_t.ndim < 1 or int(v_t.shape[-1]) != self.n_features:
            raise ValueError(
                f"values must end with n_features={self.n_features}, got {tuple(v_t.shape)}"
            )
        if not isinstance(era_tag, Tensor) or era_tag.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            got = era_tag.dtype if isinstance(era_tag, Tensor) else type(era_tag).__name__
            raise TypeError(
                f"era_tag must be a signed integer torch.Tensor in {{-1, 0, +1}}, got {got}"
            )
        if tuple(era_tag.shape) != tuple(v_t.shape):
            raise ValueError(
                f"era_tag shape {tuple(era_tag.shape)} != values shape {tuple(v_t.shape)}"
            )
        dev = v_t.device
        orig_dtype = v_t.dtype
        tag_i8 = era_tag.to(device=dev, dtype=torch.int8)
        _record_or_raise_device_flag(
            ((tag_i8 < ERA_ABSENT_FLAG) | (tag_i8 > FRESH_FLAG)).any(),
            "era_tag must contain only tri-state values in {-1, 0, +1}",
            out_err_flag=out_err_flag,
            bit=1,
            check_finite=check_finite,
        )

        # Deterministic isolated era-slot dropout during training (never mutates global RNG)
        if self.training and self.era_dropout_prob > 0.0:
            with torch.no_grad():
                step_i = int(self._dropout_step.item()) if not _is_cuda_capturing(dev) else 0
                if not _is_cuda_capturing(dev):
                    self._dropout_step.add_(1)
                gen = torch.Generator(device="cpu").manual_seed(151001 + step_i)
                keep_f = torch.rand((self.n_features,), generator=gen, dtype=torch.float32).to(dev)
                drop_cols = keep_f < self.era_dropout_prob
                tag_i8 = torch.where(
                    drop_cols.view(*([1] * (tag_i8.ndim - 1)), self.n_features),
                    torch.full_like(tag_i8, ERA_ABSENT_FLAG),
                    tag_i8,
                )

        m_val = tag_i8 >= STALE_PIT_FLAG  # Both FRESH (+1) and STALE_PIT (0) are LIVE active!
        m_fresh = tag_i8 == FRESH_FLAG
        m_stale = tag_i8 == STALE_PIT_FLAG
        m_abs = tag_i8 == ERA_ABSENT_FLAG

        v64 = v_t.to(dtype=torch.float64)
        v_clean64 = torch.where(m_val, v64, torch.zeros_like(v64))
        _record_or_raise_device_flag(
            (m_val & (~torch.isfinite(v_clean64))).any(),
            "NON-FINITE active (era_tag >= 0) feature passed to ObservedSlotEncoder",
            out_err_flag=out_err_flag,
            bit=2,
            check_finite=check_finite,
        )

        if log_age is not None:
            age_t = _assert_float_ieee_tensor(log_age, "log_age").to(
                device=dev, dtype=torch.float64
            )
            if tuple(age_t.shape) != tuple(v_t.shape):
                raise ValueError(
                    f"log_age shape {tuple(age_t.shape)} != values shape {tuple(v_t.shape)}"
                )
            age_clean64 = torch.where(m_stale, age_t.clamp_min(0.0), torch.zeros_like(age_t))
            _record_or_raise_device_flag(
                (m_stale & (~torch.isfinite(age_clean64))).any(),
                "NON-FINITE active log_age passed to ObservedSlotEncoder",
                out_err_flag=out_err_flag,
                bit=4,
                check_finite=check_finite,
            )
            tau64 = torch.exp(self.log_tau.to(device=dev, dtype=torch.float64).clamp(-6.0, 6.0))
            stale_decay64 = torch.exp(-(age_clean64 / tau64).clamp(min=0.0, max=60.0))
        else:
            stale_decay64 = torch.full_like(v_clean64, 0.5)

        d_s64 = torch.where(
            m_fresh,
            torch.ones_like(v_clean64),
            torch.where(m_stale, stale_decay64, torch.zeros_like(v_clean64)),
        )
        weighted_v32 = (d_s64 * v_clean64).to(dtype=torch.float32)
        denom_obs = torch.sqrt(m_val.to(dtype=torch.float64).sum(dim=-1, keepdim=True) + 1.0)
        e_val64 = self.w_val(weighted_v32).to(dtype=torch.float64) / denom_obs

        inv_sqrt_f = 1.0 / math.sqrt(float(self.n_features))
        e_tag64 = (
            self.w_abs(m_abs.to(dtype=torch.float32)).to(dtype=torch.float64)
            + self.w_stale(m_stale.to(dtype=torch.float32)).to(dtype=torch.float64)
            + self.w_fresh(m_fresh.to(dtype=torch.float32)).to(dtype=torch.float64)
        ) * inv_sqrt_f

        raw64 = e_val64 + e_tag64
        rms = torch.sqrt(raw64.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        enc64 = (raw64 / rms) * self.out_norm_weight.to(device=dev, dtype=torch.float64)
        return attach_strict_fp32_backward_guard(
            enc64.to(dtype=orig_dtype), "ObservedSlotEncoder.encode"
        )

    def modulate(
        self,
        hidden: Tensor,
        values: Tensor,
        era_tag: Tensor,
        *,
        log_age: Tensor | None = None,
        enabled: bool | None = None,
        check_finite: bool | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Missing-aware Single-Zero FiLM residual ``h' = h + W_out(RMS(h)*tanh(g) + b)``."""
        _assert_no_autocast_active(
            "ObservedSlotEncoder.modulate", tensors=(hidden, values, log_age), module=self
        )
        h_t = _assert_float_ieee_tensor(hidden, "hidden")
        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        is_on = self.enabled if enabled is None else enabled
        if not is_on:
            return attach_strict_fp32_backward_guard(h_t, "ObservedSlotEncoder.modulate")
        if int(h_t.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden last dim {int(h_t.shape[-1])} != hidden_dim ({self.hidden_dim})"
            )
        if tuple(h_t.shape[:-1]) != tuple(values.shape[:-1]):
            raise ValueError(
                f"hidden prefix {tuple(h_t.shape[:-1])} != values prefix {tuple(values.shape[:-1])}"
            )
        orig_dtype = h_t.dtype
        dev = h_t.device
        _record_or_raise_device_flag(
            ~torch.isfinite(h_t).all(),
            "NON-FINITE hidden passed to ObservedSlotEncoder.modulate",
            out_err_flag=out_err_flag,
            bit=8,
            check_finite=check_finite,
        )
        emb32 = self.encode(
            values, era_tag, log_age=log_age, check_finite=check_finite, out_err_flag=out_err_flag
        ).to(dtype=torch.float32)
        h64 = h_t.to(dtype=torch.float64)
        h_rms = torch.sqrt(h64.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        h_norm32 = ((h64 / h_rms) * self.film_h_norm_weight.to(device=dev, dtype=torch.float64)).to(
            dtype=torch.float32
        )
        gamma = torch.tanh(self.film_gamma(emb32))
        beta = self.film_beta(emb32)
        delta = self.w_out(h_norm32 * gamma + beta).to(dtype=orig_dtype)
        # If every slot in a row is ERA_ABSENT (-1), zero FiLM delta cleanly (0.000e+00 drift)
        any_obs = (era_tag.to(device=dev) >= STALE_PIT_FLAG).any(dim=-1, keepdim=True)
        delta = torch.where(any_obs, delta, torch.zeros_like(delta))
        if self.preserve_phase_norm:
            if orig_dtype == torch.float32:
                from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
                    fused_f2_so2_retract_fp32,
                )

                out = fused_f2_so2_retract_fp32(
                    h_t,
                    delta,
                    preserve_radius=True,
                    check_finite=not (out_err_flag is not None or _is_cuda_capturing(dev)),
                )
            else:
                # Exact overflow-safe pairwise (re, im) SO(2) retraction in FP64 (#2700 #9)
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    pairwise_phase_sphere_retract_fp64,
                )

                out = pairwise_phase_sphere_retract_fp64(h_t, delta, use_fused_kernel=False)
        else:
            out = h_t + delta
        return attach_strict_fp32_backward_guard(out, "ObservedSlotEncoder.modulate")

    def forward(
        self,
        values: Tensor,
        era_tag: Tensor,
        *,
        log_age: Tensor | None = None,
        check_finite: bool | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        return self.encode(
            values,
            era_tag,
            log_age=log_age,
            check_finite=check_finite,
            out_err_flag=out_err_flag,
        )


__all__ = [
    "CANONICAL_MODALITY_STREAMS",
    "CN_EXCHANGE_1990_START_TS_NS",
    "CN_INTRADAY_2006_START_TS_NS",
    "CRYPTO_2017_START_TS_NS",
    "CRYPTO_DAILY_2014_START_TS_NS",
    "CRYPTO_STREAM_IDX",
    "DEFAULT_LISTING_EPOCH_ID",
    "DatasetEra",
    "DatasetEraAdapter",
    "DatasetEraAdapterConfig",
    "DataMode",
    "EARLIEST_VALID_TS_NS",
    "ERA_ABSENT_FLAG",
    "ERA_SPECS",
    "EraContractSpec",
    "FRESH_FLAG",
    "INT64_MIN",
    "INTRADAY_1992_START_TS_NS",
    "INTRADAY_STREAM_IDX",
    "InstrumentType",
    "LEGAL_FM8_PARTITION_IDS",
    "LEGAL_MARKET_INSTRUMENT_PAIRS",
    "LabelAbsentReason",
    "MAX_VALID_ASSET_UID",
    "MAX_VALID_TS_NS",
    "MODERN_2000_START_TS_NS",
    "MarketId",
    "ModalityPresence",
    "ObservedSlotEncoder",
    "PADDING_ASSET_UID",
    "PRE2000_ALT_STREAM_INDICES",
    "SEAL_CUTOFF_TS_NS",
    "STALE_PIT_FLAG",
    "TypedEraBatch",
    "UNIFIED_6_MODALITY_STREAMS",
    "UNIFIED_6_TO_CANONICAL_8_MAP",
    "V15_FAMILIES_SCHEMA_VERSION",
    "VALID_INSTRUMENT_TYPE_CODES",
    "VALID_MARKET_ID_CODES",
    "attach_strict_fp32_backward_guard",
    "build_fm8_isolation_mask",
    "columns_have_invariant_identity",
    "compute_fm8_partition_ids",
    "enforce_mode_a_seal",
    "infer_era_presence_and_reason",
    "map_unified_6stream_to_canonical_8stream",
    "parse_data_mode",
    "parse_dataset_era",
    "parse_market_id",
    "validate_asset_uid_range",
    "validate_original_market_and_instrument",
]

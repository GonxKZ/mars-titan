"""V15 Tier B Mejora B (Muro 1): Multi-Scale Market-Physics JEPA Pre-Training (`F1`–`F5`).

Clean-room IEEE FP32/FP64-safe Joint-Embedding Predictive Architecture (``MarketPhysicsJEPA``)
shared across all 5 MARS-TITAN model families (`F1`–`F5`) and all 12 canonical horizons
(``1m, 5m, 15m, 30m, 1h, 4h, 1d, O2O, 7d, 1mth, 3mth, 1y``):

1. **Latent Market-Physics Prediction (No Raw Candle Reconstruction):**
   - Online ``context_encoder`` predicts future latent states produced by a stop-gradient EMA
     ``target_encoder`` (updated exclusively via ``update_ema_target(momentum)`` in FP64).
   - Conditioned on the canonical 12-horizon embedding table aligned 1-to-1 with
     ``mars_titan.v15.contracts.horizon_labels.CANONICAL_12_HORIZONS``.
2. **Explicit 4-Invariant Physics Target Heads (Pre-1992 ``[ERA_ABSENT] = -1`` Honesty):**
   - ``delta_rmt_top_k``: correlation eigen-spectrum / RMT absorption ratio shift (produced via
     locked Tier A ``rmt_mp_denoise_causal_fp64`` with Wishart ``df_eff = T - 1``).
   - ``rv_jv_vrp_state``: realized volatility / BNS bipower jump / VRP regime shift.
   - ``ofi_vpin_amihud_state``: order-flow toxicity & liquidity pressure (intraday-masked pre-1992).
   - ``tail_shape_state``: distributional tail shape (skew / kurtosis / exact truncated-5% left-tail
     ES / ruin hazard aligned with canonical 19Q quadrature + ``p_ruin``).
   - All 4 heads are supervised with masked FP64 Huber loss (``_masked_huber_fp64``). Strictly
     proper distributional scoring rules (``CRPS_mix`` / ``FZ0``) reside in Tier A
     ``certification_v15`` and remain optional future work for unified distributional heads.
3. **FP64-Compensated VICReg + SIGReg Anti-Collapse Losses:**
   - Anchor-shifted two-pass centered FP64 sample variance hinge + off-diagonal covariance penalty
     preventing trivial representation collapse even under extreme constant shifts (``+2**53``).
   - Sketched Isotropic Gaussian Regularization (``SIGReg`` / Epps-Pulley) with bounded derivatives.
4. **Defense-in-Depth Temporal & Additive Guarantees:**
   - Strict temporal separation ``target_start_ts_ns > context_max_avail_ts_ns`` (fail-closed
     ``ValueError`` on any equality or overlap), explicit ``PADDING_TS_NS`` padding representation,
     and hard ``MODE_A_PRE2024`` (``< 2024-01-01Z``) seal enforcement over full target windows
     BEFORE loss masking (including conservatively derived end clocks when omitted).
   - ``enabled=False => 0.000e+00`` bit-exact identity + isolated init RNG (never perturbs global
     CPU/CUDA RNG state) + Single-Zero ``W_out = 0`` additive bridge into ``F1``–``F5``.
"""

from __future__ import annotations

import array
import datetime as dt
import inspect
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import Tensor, nn

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZON_CODES,
    CANONICAL_12_HORIZONS,
    CANONICAL_19Q_TAUS,
    CANONICAL_19Q_WEIGHTS,
    HORIZON_DEFINITIONS,
    NS_PER_DAY,
    HorizonSlot12,
    resolve_horizon_id,
    resolve_intraday_active_window_ns,
    resolve_weekly_h7d_exit_session_idx,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    INTRADAY_ERA_START_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.zero_noise_purifier import rmt_mp_denoise_causal_fp64

__all__ = [
    "CANONICAL_12_INTRADAY_MASK",
    "CANONICAL_12_MIN_DURATION_NS",
    "INACTIVE_FM8_PARTITION_ID",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "LEGAL_FM8_PARTITION_IDS",
    "MARKET_INCEPTION_TS_NS",
    "MARKET_INTRADAY_START_TS_NS",
    "NUM_JEPA_HORIZONS",
    "PADDING_TS_NS",
    "PHYSICS_HEAD_NAMES",
    "MarketPhysicsJEPAConfig",
    "MarketPhysicsJEPALossOutput",
    "MarketPhysicsJEPA",
    "MarketPhysicsPredictions",
    "MarketPhysicsTargets",
    "VICRegLossComponents",
    "build_physics_presence_flags",
    "decode_fm8_partition_id",
    "derive_market_calendar_target_end_ts_ns",
    "encode_fm8_partition_id",
    "produce_fm8_partitioned_physics_targets",
    "produce_market_physics_targets_from_panel",
    "produce_orderflow_liquidity_target_fp64",
    "produce_rmt_absorption_shift_target_fp64",
    "produce_tail_shape_target_fp64",
    "produce_vol_jump_vrp_target_fp64",
    "recommended_ema_momentum",
    "sigreg_anticollapse_loss_fp64",
    "summarize_tail_shape_from_19q_fp64",
    "validate_temporal_separation",
    "vicreg_anticollapse_loss_fp64",
]

NUM_JEPA_HORIZONS: int = len(CANONICAL_12_HORIZONS)  # 12
PADDING_TS_NS: int = INT64_MIN + 1  # Explicit padding clock distinct from INT64_MIN (NaT)
INACTIVE_FM8_PARTITION_ID: int = -1  # Canonical B1 inactive/padded partition sentinel
_TZ_NY = ZoneInfo("America/New_York")
_TZ_SHANGHAI = ZoneInfo("Asia/Shanghai")
_NS_PER_MINUTE: int = 60 * 1_000_000_000
_MIN_VICREG_EPS: float = 1e-12
_MIN_SIGREG_SIGMA: float = 1e-6
_MAX_SIGREG_SIGMA: float = 1e6
_MAX_SIGREG_T_MAX: float = 1e6
_MAX_SIGREG_T_OVER_SIGMA: float = 1e6
_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

# Canonical market inception and modality intraday availability boundaries (aligned with Tape)
MARKET_INCEPTION_TS_NS: Mapping[MarketId, int] = {
    MarketId.US_EQ: EARLIEST_VALID_TS_NS,  # 1926-01-01T00:00:00Z
    MarketId.CN_A: 661_570_200_000_000_000,  # 1990-12-19T01:30:00Z (B1 CN_EXCHANGE_START_TS_NS)
    MarketId.CRYPTO_24X7: 1_388_534_400_000_000_000,  # 2014-01-01T00:00:00Z
}
MARKET_INTRADAY_START_TS_NS: Mapping[MarketId, int] = {
    MarketId.US_EQ: INTRADAY_ERA_START_TS_NS,  # 1992-01-01T00:00:00Z
    MarketId.CN_A: 1_136_073_600_000_000_000,  # 2006-01-01T00:00:00Z
    MarketId.CRYPTO_24X7: 1_483_228_800_000_000_000,  # 2017-01-01T00:00:00Z
}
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
_FM8_ID_TO_PAIR: Mapping[int, tuple[MarketId, InstrumentType]] = {
    int(m) * 16 + int(i): (m, i) for m, i in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS
}
_BAR_FREQ_MINUTES: Mapping[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
}


def _instrument_supports_intraday(instrument_type: InstrumentType) -> bool:
    """Return True iff the canonical instrument supports intraday/orderflow modalities (P1-B2-1).

    Matches B1 ``unified_2dataset_tape.py``: ``CRSP_PORTFOLIO_1926`` is strictly daily-only in
    EVERY historical era (minute/orderflow modality is ALWAYS ``[ERA_ABSENT] = -1``).
    """
    return instrument_type != InstrumentType.CRSP_PORTFOLIO_1926


def encode_fm8_partition_id(market_id: MarketId, instrument_type: InstrumentType) -> int:
    """Encode and validate a canonical legal FM-8 partition code ``market_id * 16 + inst``."""
    if type(market_id) is not MarketId or type(instrument_type) is not InstrumentType:
        raise TypeError(
            "market_id must be canonical MarketId and instrument_type canonical InstrumentType"
        )
    pair = (market_id, instrument_type)
    if pair not in LEGAL_FM8_MARKET_INSTRUMENT_PAIRS:
        raise ValueError(f"ILLEGAL_FM8_PAIR: {pair} is not a legal MARS-TITAN V15 FM-8 pair")
    return int(market_id) * 16 + int(instrument_type)


def decode_fm8_partition_id(fm8_partition_id: int) -> tuple[MarketId, InstrumentType]:
    """Decode a canonical legal FM-8 partition code into ``(MarketId, InstrumentType)``."""
    if isinstance(fm8_partition_id, (bool, Enum)) or not isinstance(
        fm8_partition_id, (int, np.integer)
    ):
        raise TypeError(
            f"fm8_partition_id must be exact int, got {type(fm8_partition_id).__name__}"
        )
    pair = _FM8_ID_TO_PAIR.get(int(fm8_partition_id))
    if pair is None:
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_ID: {fm8_partition_id} not in canonical legal codes "
            f"{sorted(LEGAL_FM8_PARTITION_IDS)}"
        )
    return pair


@lru_cache(maxsize=4)
def _load_exchange_session_schedule_ns(
    calendar_code: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    tuple[dt.date, ...],
    Mapping[dt.date, int],
    np.ndarray,
]:
    """Load cached UTC ns session opens, closes, breaks, ordered dates, lookup & ordinals.

    Matches B1 ``unified_2dataset_tape.py`` coverage and holiday fidelity:
    - ``XNYS`` covers ``1926-01-04 .. 2026-12-31`` AND filters out pre-1970 regular US holidays
      (such as Thanksgiving ``1969-11-27``) that ``exchange_calendars`` leaves in ``cal.sessions``.
    - ``XSHG`` covers ``1990-12-19 .. 2026-12-31`` with official lunch-break schedules.
    """
    import exchange_calendars as xc

    start_date = "1926-01-04" if calendar_code == "XNYS" else "1990-12-19"
    end_date = "2026-12-31"
    cal = xc.get_calendar(calendar_code, start=start_date, end=end_date)
    raw_dates = [ts.date() for ts in cal.sessions]
    opens_all = cal.opens.astype("int64").to_numpy(dtype=np.int64, copy=True)
    closes_all = cal.closes.astype("int64").to_numpy(dtype=np.int64, copy=True)
    b_starts_all: np.ndarray | None = None
    b_ends_all: np.ndarray | None = None
    if hasattr(cal, "break_starts") and hasattr(cal, "break_ends"):
        bs_ser = cal.break_starts
        be_ser = cal.break_ends
        if bs_ser is not None and be_ser is not None and not bs_ser.isna().all():
            b_starts_all = bs_ser.astype("int64").to_numpy(dtype=np.int64, copy=True)
            b_ends_all = be_ser.astype("int64").to_numpy(dtype=np.int64, copy=True)

    if calendar_code == "XNYS":
        pre1970_holidays = frozenset(
            ts.date() for ts in cal.regular_holidays.holidays(start="1926-01-04", end="1969-12-31")
        )
        keep_mask = np.array([d not in pre1970_holidays for d in raw_dates], dtype=np.bool_)
        opens = opens_all[keep_mask]
        closes = closes_all[keep_mask]
        b_starts = b_starts_all[keep_mask] if b_starts_all is not None else None
        b_ends = b_ends_all[keep_mask] if b_ends_all is not None else None
        sess_dates = tuple(d for d, k in zip(raw_dates, keep_mask, strict=True) if k)
    else:
        opens = opens_all
        closes = closes_all
        b_starts = b_starts_all
        b_ends = b_ends_all
        sess_dates = tuple(raw_dates)

    date_to_idx: dict[dt.date, int] = {d: i for i, d in enumerate(sess_dates)}
    sess_ord_days = np.array([d.toordinal() for d in sess_dates], dtype=np.int64)
    return opens, closes, b_starts, b_ends, sess_dates, date_to_idx, sess_ord_days


def _advance_exchange_active_minutes_ns(
    *,
    ts_start_ns: int,
    active_minutes: int,
    market_id: MarketId,
    opens_ns: np.ndarray,
    closes_ns: np.ndarray,
    break_starts_ns: np.ndarray | None,
    break_ends_ns: np.ndarray | None,
) -> int:
    """Advance ``active_minutes`` of real active exchange trading time (breaks & early closes).

    If ``ts_start_ns`` falls on a weekend, holiday, pre-market, or lunch break (e.g. XNYS Saturday
    ``2023-12-30 12:00Z``!), snaps strictly forward to the next active trading instant (Tuesday
    ``2024-01-02 14:30:00Z``) BEFORE counting active minutes — NEVER accepting weekend clocks!
    """
    rem_ns = int(active_minutes) * _NS_PER_MINUTE
    s_idx = int(np.searchsorted(closes_ns, ts_start_ns, side="left"))
    if s_idx >= closes_ns.size:
        raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")

    # Snap strictly into open trading session (or past closed session close -> next session open!)
    cur = ts_start_ns
    if cur == int(closes_ns[s_idx]):
        s_idx += 1
        if s_idx >= closes_ns.size:
            raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
        cur = int(opens_ns[s_idx])
    elif cur < int(opens_ns[s_idx]):
        cur = int(opens_ns[s_idx])

    # Try exact Tier A single-session active-window resolver first when inside verified session!
    if cur >= 694_224_000_000_000_000:  # >= 1992-01-01Z (Tier A resolve_intraday_active_window_ns)
        # If inside CN lunch break, snap forward to afternoon open first
        if break_starts_ns is not None and break_ends_ns is not None:
            bs = int(break_starts_ns[s_idx])
            be = int(break_ends_ns[s_idx])
            if bs != INT64_MIN and be != INT64_MIN and bs <= cur < be:
                cur = be
        try:
            return resolve_intraday_active_window_ns(market_id, cur, int(active_minutes))
        except ValueError:
            pass  # Spans into next session (e.g. near close or early close) -> roll below!

    # Multi-session exact active-minute walk honoring breaks and early closes
    while rem_ns > 0:
        if s_idx >= closes_ns.size:
            raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
        s_open = int(opens_ns[s_idx])
        s_close = int(closes_ns[s_idx])
        if cur < s_open:
            cur = s_open
        segments: list[tuple[int, int]] = []
        if break_starts_ns is not None and break_ends_ns is not None:
            bs = int(break_starts_ns[s_idx])
            be = int(break_ends_ns[s_idx])
            if bs != INT64_MIN and be != INT64_MIN and s_open < bs < be < s_close:
                segments.append((s_open, bs))
                segments.append((be, s_close))
            else:
                segments.append((s_open, s_close))
        else:
            segments.append((s_open, s_close))

        for seg_lo, seg_hi in segments:
            if cur >= seg_hi:
                continue
            if cur < seg_lo:
                cur = seg_lo
            avail = seg_hi - cur
            if rem_ns <= avail:
                return cur + rem_ns
            rem_ns -= avail
            cur = seg_hi

        s_idx += 1
        if s_idx < closes_ns.size:
            cur = int(opens_ns[s_idx])
    return cur


def derive_market_calendar_target_end_ts_ns(
    target_start_ts_ns: Tensor | int | np.integer,
    *,
    horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
    market_id: MarketId | None = None,
    fm8_partition_ids: Tensor | None = None,
    padding_ts_ns: int = PADDING_TS_NS,
) -> Tensor:
    """Derive exact market-calendar target window end timestamps (NEVER synthetic ``+1d``!).

    Supports homogeneous ``market_id`` OR per-row ``fm8_partition_ids`` (mixed US/CN/Crypto
    batches!). Uses real ``exchange_calendars`` schedules bounded cleanly to verified coverage
    (``XNYS`` 1970–2026, ``XSHG`` 1990-12-19–2026) and canonical active-session intraday
    resolution (honoring weekends, holidays, CN lunch breaks, and NYSE early closes so Saturday
    ``2023-12-30 12:00Z`` ``H_1MIN`` rolls to Tuesday ``2024-01-02 14:31:00Z >= SEAL``!).
    """
    if market_id is None and fm8_partition_ids is None:
        raise ValueError("Require explicit market_id or fm8_partition_ids for calendar derivation")
    if market_id is not None and type(market_id) is not MarketId:
        raise TypeError(f"market_id must be canonical MarketId, got {type(market_id).__name__}")
    dev = (
        target_start_ts_ns.device if isinstance(target_start_ts_ns, Tensor) else torch.device("cpu")
    )
    tgt_ts = _as_signed_int64_tensor(
        target_start_ts_ns,
        name="target_start_ts_ns",
        device=dev,
        allow_padding=True,
        padding_ts_ns=padding_ts_ns,
    )
    h_idx, _ = _resolve_horizon_slots(horizon_slots, dev)
    h_len = int(h_idx.numel())
    h_list = [CANONICAL_12_HORIZONS[int(i)] for i in h_idx.tolist()]

    has_row_pids_d = (
        isinstance(fm8_partition_ids, Tensor)
        and fm8_partition_ids.ndim >= 1
        and tuple(fm8_partition_ids.shape) == tuple(tgt_ts.shape)
    )
    if tgt_ts.ndim == 0:
        tgt_h = tgt_ts.expand(h_len)
        row_prefix: tuple[int, ...] = ()
    elif (h_len == 1 and tgt_ts.ndim == 1) or has_row_pids_d:
        # Pass 6A P2.2: Any 1-D (B,) batch (including B=1!) with a single horizon OR explicit
        # per-row fm8_partition_ids promotes uniformly to (B, H) without conflating axes!
        tgt_h = tgt_ts.unsqueeze(-1).expand(*tgt_ts.shape, h_len)
        row_prefix = tuple(tgt_ts.shape)
    elif int(tgt_ts.shape[-1]) == h_len:
        tgt_h = tgt_ts
        row_prefix = tuple(tgt_ts.shape[:-1])
    else:
        tgt_h = tgt_ts.unsqueeze(-1).expand(*tgt_ts.shape, h_len)
        row_prefix = tuple(tgt_ts.shape)

    flat = tgt_h.reshape(-1, h_len).detach().cpu().numpy()
    n_rows = flat.shape[0]
    out_np = np.full_like(flat, int(padding_ts_ns), dtype=np.int64)

    # Resolve per-row MarketId (supports mixed-market FM-8 batches cleanly!)
    row_markets: list[MarketId | None] = []
    if fm8_partition_ids is not None:
        if (
            not isinstance(fm8_partition_ids, Tensor)
            or fm8_partition_ids.dtype not in _SIGNED_INT_TORCH_DTYPES
        ):
            bad_dt = getattr(fm8_partition_ids, "dtype", type(fm8_partition_ids).__name__)
            raise TypeError(f"fm8_partition_ids must be a signed integer tensor, got {bad_dt}")
        p_t = _align_strict_to_shape(
            fm8_partition_ids.to(device=dev, dtype=torch.int64),
            row_prefix if row_prefix else (1,),
            name="fm8_partition_ids",
            allow_prefix_horizon=False,
        ).reshape(-1)
        for p_val in p_t.detach().cpu().tolist():
            iv = int(p_val)
            if iv == INACTIVE_FM8_PARTITION_ID:
                # P1-B2-Add2: Masked inactive row (-1) inherits explicit homogeneous market_id
                # when provided so pre-seal non-padding start clocks derive & seal cleanly!
                row_markets.append(market_id)
            else:
                mkt_i, _ = decode_fm8_partition_id(iv)
                if market_id is not None and mkt_i != market_id:
                    raise ValueError(
                        f"FM8_MARKET_MISMATCH: partition {iv} market {mkt_i.name} != "
                        f"explicit market_id {market_id.name}"
                    )
                row_markets.append(mkt_i)
    else:
        if market_id is None:
            raise RuntimeError("market_id unexpectedly None")
        row_markets = [market_id] * n_rows

    sched_cache: dict[
        MarketId,
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            tuple[dt.date, ...],
            Mapping[dt.date, int],
            np.ndarray,
        ],
    ] = {}

    def _get_sched(mkt: MarketId):
        s = sched_cache.get(mkt)
        if s is None:
            cal_code = "XNYS" if mkt == MarketId.US_EQ else "XSHG"
            s = _load_exchange_session_schedule_ns(cal_code)
            sched_cache[mkt] = s
        return s

    for row_i in range(n_rows):
        row_mkt = row_markets[row_i]
        for col_j, hid in enumerate(h_list):
            ts_s = int(flat[row_i, col_j])
            if ts_s == int(padding_ts_ns):
                continue
            if row_mkt is None:
                raise ValueError(
                    "ILLEGAL_FM8_PARTITION_ID: inactive partition -1 paired with non-padding clock"
                )
            hdef = HORIZON_DEFINITIONS[hid]
            if row_mkt == MarketId.CRYPTO_24X7:
                if hdef.is_intraday and hdef.active_minutes is not None:
                    dur = int(hdef.active_minutes) * _NS_PER_MINUTE
                else:
                    dur = max(int(hdef.crypto_days), int(hdef.civil_days or 0), 1) * NS_PER_DAY
                if ts_s > INT64_MAX - dur:
                    raise ValueError("TEMPORAL_OVERFLOW: derived target_end_ts_ns > INT64_MAX")
                out_np[row_i, col_j] = ts_s + dur
                continue

            opens_ns, closes_ns, b_starts, b_ends, _, _, sess_ord_days = _get_sched(row_mkt)
            if ts_s < int(opens_ns[0]) or ts_s > int(closes_ns[-1]):
                raise ValueError(
                    f"UNVERIFIED_CALENDAR_DATE: target_start_ts_ns={ts_s} outside verified "
                    f"{row_mkt.name} exchange calendar [{int(opens_ns[0])}, {int(closes_ns[-1])}]"
                    "; supply explicit target_end_ts_ns"
                )
            if hdef.is_intraday and hdef.active_minutes is not None:
                out_np[row_i, col_j] = _advance_exchange_active_minutes_ns(
                    ts_start_ns=ts_s,
                    active_minutes=int(hdef.active_minutes),
                    market_id=row_mkt,
                    opens_ns=opens_ns,
                    closes_ns=closes_ns,
                    break_starts_ns=b_starts,
                    break_ends_ns=b_ends,
                )
            elif hid == HorizonId.H_7D:
                # DST-safe civil-date +7d session resolution (Fri 2023-03-10 -> Fri 2023-03-17)!
                s_idx = int(np.searchsorted(closes_ns, ts_s, side="left"))
                if s_idx >= closes_ns.size:
                    raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
                e_idx_opt = resolve_weekly_h7d_exit_session_idx(sess_ord_days, s_idx, civil_days=7)
                if e_idx_opt is None:
                    raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
                out_np[row_i, col_j] = int(closes_ns[int(e_idx_opt)])
            elif hid == HorizonId.H_O2O:
                # Canonical Open-to-Open: open(d+1) -> open(d+2)!
                s_idx = int(np.searchsorted(closes_ns, ts_s, side="left"))
                if s_idx >= closes_ns.size:
                    raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
                e_idx = s_idx + 2 if ts_s == int(closes_ns[s_idx]) else s_idx + 1
                if e_idx >= opens_ns.size:
                    raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
                out_np[row_i, col_j] = int(opens_ns[e_idx])
            else:
                s_idx = int(np.searchsorted(closes_ns, ts_s, side="left"))
                n_sess = max(int(hdef.equity_sessions), 1)
                e_idx = s_idx + n_sess
                if e_idx >= closes_ns.size:
                    raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
                out_np[row_i, col_j] = int(closes_ns[e_idx])

    return torch.from_numpy(out_np).to(device=dev).view(tgt_h.shape)


PHYSICS_HEAD_NAMES: tuple[str, ...] = (
    "delta_rmt_top_k",
    "rv_jv_vrp_state",
    "ofi_vpin_amihud_state",
    "tail_shape_state",
)
CANONICAL_12_INTRADAY_MASK: tuple[bool, ...] = tuple(
    bool(HORIZON_DEFINITIONS[hid].is_intraday) for hid in CANONICAL_12_HORIZONS
)


def _derive_canonical_12_min_duration_ns() -> tuple[int, ...]:
    durations: list[int] = []
    for hid in CANONICAL_12_HORIZONS:
        hdef = HORIZON_DEFINITIONS[hid]
        if hdef.is_intraday and hdef.active_minutes is not None:
            durations.append(int(hdef.active_minutes) * _NS_PER_MINUTE)
        else:
            days = max(
                int(hdef.crypto_days),
                int(hdef.equity_sessions),
                int(hdef.civil_days or 0),
                1,
            )
            durations.append(days * NS_PER_DAY)
    return tuple(durations)


CANONICAL_12_MIN_DURATION_NS: tuple[int, ...] = _derive_canonical_12_min_duration_ns()

# Canonical 19Q indices aligned to CANONICAL_19Q_TAUS:
# (0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50,
#  0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99)
_IDX_Q01: int = 0
_IDX_Q025: int = 1
_IDX_Q05: int = 2
_IDX_Q10: int = 3
_IDX_Q25: int = 6
_IDX_Q50: int = 9
_IDX_Q75: int = 12
_IDX_Q90: int = 15
_IDX_Q975: int = 17
_IDX_Q99: int = 18


# ---------------------------------------------------------------------------
# Numerically Stable FP64 Primitives & Validation Helpers
# ---------------------------------------------------------------------------


def _assert_ieee_float_tensor(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} violates strict IEEE FP32/FP64 policy: got dtype={tensor.dtype}")
    return tensor


def _as_signed_int64_tensor(
    value: Tensor | int | np.integer,
    *,
    name: str,
    device: torch.device,
    allow_padding: bool = False,
    padding_ts_ns: int = PADDING_TS_NS,
) -> Tensor:
    """Validate and convert signed int64 timestamp scalar/tensor (rejects unsigned wraparound)."""
    if isinstance(value, (bool, Enum)):
        raise TypeError(f"{name} must be signed int64 timestamp, got {type(value).__name__}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv == INT64_MIN:
            raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
        if iv < INT64_MIN or iv > INT64_MAX:
            raise ValueError(f"{name}={iv} out of signed int64 range ({INT64_MIN}, {INT64_MAX}]")
        if not allow_padding and iv == int(padding_ts_ns):
            raise ValueError(f"Unexpected PADDING_TS_NS sentinel ({padding_ts_ns}) in {name}")
        return torch.tensor(iv, dtype=torch.int64, device=device)
    if not isinstance(value, Tensor):
        raise TypeError(
            f"{name} must be a signed integer torch.Tensor or int, got {type(value).__name__}"
        )
    if value.dtype not in _SIGNED_INT_TORCH_DTYPES:
        raise TypeError(
            f"{name} must have signed integer dtype (int8/int16/int32/int64), got {value.dtype}"
        )
    ts = value.to(device=device, dtype=torch.int64)
    if ts.numel() > 0 and bool((ts == INT64_MIN).any().item()):
        raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
    if not allow_padding and ts.numel() > 0 and bool((ts == int(padding_ts_ns)).any().item()):
        raise ValueError(f"Unexpected PADDING_TS_NS sentinel ({padding_ts_ns}) in {name}")
    return ts


def _fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow-safe per-token RMSNorm accumulated strictly in IEEE FP64.

    Rescales by ``max(|x|, 1.0)`` prior to squaring so extreme 1929/2008/2020 hidden magnitudes
    never overflow ``x^2`` or emit non-finite backward gradients.
    """
    x64 = x.to(dtype=torch.float64)
    scale = x64.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    x_scaled = x64 / scale
    rms_scaled = torch.sqrt(x_scaled.pow(2).mean(dim=-1, keepdim=True) + (eps / (scale * scale)))
    normed = x_scaled / rms_scaled
    return normed * weight.to(device=x.device, dtype=torch.float64)


def _normalize_data_mode(mode: DataMode | str) -> DataMode:
    """Strict class-identity DataMode normalizer (P0-B2-Add3: rejects foreign StrEnum/IntEnum!)."""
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
        f"FOREIGN_DATA_MODE_REJECTED: data_mode must be canonical DataMode or plain str, "
        f"got {type(mode).__name__}"
    )


def recommended_ema_momentum(
    step: int,
    total_steps: int,
    *,
    base_momentum: float = 0.996,
    final_momentum: float = 1.0,
) -> float:
    """Cosine EMA momentum schedule from ``base_momentum`` to ``final_momentum`` in FP64."""
    if step < 0 or total_steps < 1:
        raise ValueError(f"Expected step >= 0 and total_steps >= 1, got ({step}, {total_steps})")
    if not (0.0 <= base_momentum <= final_momentum <= 1.0):
        raise ValueError(
            f"Require 0 <= base_momentum ({base_momentum}) <= "
            f"final_momentum ({final_momentum}) <= 1"
        )
    progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(final_momentum - (final_momentum - base_momentum) * cos_factor)


def _align_strict_to_shape(
    tensor: Tensor,
    target_shape: tuple[int, ...],
    *,
    name: str,
    allow_prefix_horizon: bool = True,
) -> Tensor:
    """Align ``tensor`` strictly to ``target_shape`` without empty-dim/rank-changing broadcast."""
    target_numel = math.prod(target_shape) if target_shape else 1
    if tensor.numel() == 0 and target_numel > 0:
        raise ValueError(
            f"EMPTY_TENSOR_BYPASS_REJECTED: {name} has empty shape {tuple(tensor.shape)} "
            f"for non-empty target shape {target_shape}"
        )
    if tensor.ndim == 0:
        return tensor.expand(target_shape)
    if tuple(tensor.shape) == target_shape:
        return tensor
    if (
        allow_prefix_horizon
        and len(target_shape) == tensor.ndim + 1
        and tuple(tensor.shape) == target_shape[:-1]
    ):
        return tensor.unsqueeze(-1).expand(target_shape)
    raise ValueError(
        f"{name} shape {tuple(tensor.shape)} incompatible with exact target shape {target_shape}"
    )


def validate_temporal_separation(
    context_max_avail_ts_ns: Tensor | int | np.integer,
    target_start_ts_ns: Tensor | int | np.integer,
    *,
    target_end_ts_ns: Tensor | int | np.integer | None = None,
    valid_mask: Tensor | None = None,
    market_id: MarketId | None = None,
    fm8_partition_ids: Tensor | None = None,
    horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
    data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
    padding_ts_ns: int = PADDING_TS_NS,
) -> tuple[Tensor, Tensor]:
    """Fail-closed temporal separation & Mode A full-window seal validator.

    Validates unconditionally BEFORE loss masking:
    - Signed ``int64`` dtype & range (rejects unsigned wraparound, floats, bools, foreign enums,
      and ``INT64_MIN`` / ``NaT`` sentinels across ALL elements, including masked rows).
    - Exact non-empty target shape alignment (rejects empty ``(0, 1, 1)`` broadcast bypasses!).
    - Mandatory full-window end evidence: ALWAYS requires explicit ``target_end_ts_ns`` OR exact
      market-calendar derivation via explicit ``market_id`` / ``fm8_partition_ids`` (P0-B2-1).
    - Explicit padding sentinel ``padding_ts_ns`` (``PADDING_TS_NS = INT64_MIN + 1``) is forbidden
      in active (``valid_mask == True``) elements; non-padding clocks are ALWAYS checked against
      ``MODE_A_PRE2024`` (``< 2024-01-01T00:00:00Z``) even when ``valid_mask`` is all-False.
    - Active elements MUST satisfy ``target_start_ts_ns > context_max_avail_ts_ns`` and
      ``target_end_ts_ns >= target_start_ts_ns``.
    """
    if isinstance(padding_ts_ns, (bool, Enum)) or not isinstance(padding_ts_ns, (int, np.integer)):
        raise TypeError("padding_ts_ns must be signed int64")
    pad_ts = int(padding_ts_ns)
    if pad_ts == INT64_MIN or pad_ts < INT64_MIN or pad_ts >= SEAL_CUTOFF_TS_NS:
        raise ValueError(f"padding_ts_ns ({pad_ts}) must lie in ({INT64_MIN}, {SEAL_CUTOFF_TS_NS})")

    dev = (
        context_max_avail_ts_ns.device
        if isinstance(context_max_avail_ts_ns, Tensor)
        else (
            target_start_ts_ns.device
            if isinstance(target_start_ts_ns, Tensor)
            else (
                target_end_ts_ns.device
                if isinstance(target_end_ts_ns, Tensor)
                else torch.device("cpu")
            )
        )
    )
    ctx_ts = _as_signed_int64_tensor(
        context_max_avail_ts_ns,
        name="context_max_avail_ts_ns",
        device=dev,
        allow_padding=True,
        padding_ts_ns=pad_ts,
    )
    tgt_ts = _as_signed_int64_tensor(
        target_start_ts_ns,
        name="target_start_ts_ns",
        device=dev,
        allow_padding=True,
        padding_ts_ns=pad_ts,
    )

    mode = _normalize_data_mode(data_mode)

    # Layer 0 (P0-B2-New2): Seal ALL raw non-padding clocks BEFORE broadcasting so an empty
    # target_start_ts_ns tensor can NEVER collapse a scalar post-seal ctx or target_end to 0 elems!
    end_ts_raw: Tensor | None = None
    if target_end_ts_ns is not None:
        end_ts_raw = _as_signed_int64_tensor(
            target_end_ts_ns,
            name="target_end_ts_ns",
            device=dev,
            allow_padding=True,
            padding_ts_ns=pad_ts,
        )
    if mode == DataMode.MODE_A_PRE2024:
        raw_ctx_nonpad = ctx_ts != pad_ts
        if bool((raw_ctx_nonpad & (ctx_ts >= SEAL_CUTOFF_TS_NS)).any().item()):
            max_ctx = int(ctx_ts[raw_ctx_nonpad].max().item())
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: context_max_avail_ts_ns={max_ctx} "
                f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
            )
        raw_tgt_nonpad = tgt_ts != pad_ts
        if bool((raw_tgt_nonpad & (tgt_ts >= SEAL_CUTOFF_TS_NS)).any().item()):
            max_tgt = int(tgt_ts[raw_tgt_nonpad].max().item())
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: target_start_ts_ns={max_tgt} "
                f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
            )
        if end_ts_raw is not None:
            raw_end_nonpad = end_ts_raw != pad_ts
            if bool((raw_end_nonpad & (end_ts_raw >= SEAL_CUTOFF_TS_NS)).any().item()):
                max_end = int(end_ts_raw[raw_end_nonpad].max().item())
                raise SealViolationError(
                    f"MODE_A_PRE2024 SEAL VIOLATION: target_end_ts_ns={max_end} "
                    f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                )
        elif tgt_ts.numel() > 0 and bool((tgt_ts != pad_ts).any().item()):
            # Pass 7A P0.2: Derive & seal omitted target_end_ts_ns on RAW non-empty start clocks
            # BEFORE empty-batch target_shape expansion can erase scalar/non-empty timestamps!
            raw_fm8_v = (
                fm8_partition_ids
                if (isinstance(fm8_partition_ids, Tensor) and fm8_partition_ids.numel() > 0)
                else None
            )
            if market_id is None and raw_fm8_v is None:
                raise ValueError(
                    "EXPLICIT_TARGET_END_REQUIRED: non-padding raw target_start_ts_ns with "
                    "omitted target_end_ts_ns requires explicit market_id or non-empty "
                    "fm8_partition_ids to seal the full supervised window"
                )
            raw_end_v = derive_market_calendar_target_end_ts_ns(
                tgt_ts,
                horizon_slots=horizon_slots,
                market_id=market_id,
                fm8_partition_ids=raw_fm8_v,
                padding_ts_ns=pad_ts,
            )
            raw_end_np = raw_end_v != pad_ts
            if bool((raw_end_np & (raw_end_v >= SEAL_CUTOFF_TS_NS)).any().item()):
                max_re = int(raw_end_v[raw_end_np].max().item())
                raise SealViolationError(
                    f"MODE_A_PRE2024 SEAL VIOLATION: derived target_end_ts_ns={max_re} "
                    f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                )

    # Establish canonical row + horizon target_shape UP FRONT BEFORE aligning any clock or mask
    # (Pass 6A P2.2 / Pass 7A P2.1: handles (2,) + explicit (2,1), (1,) + omitted end -> (1,1),
    # scalar -> (1,), and horizon_slots=None -> NUM_JEPA_HORIZONS (12) for calendar derivation!)
    if tgt_ts.ndim == 0 and ctx_ts.ndim > 0:
        base_shape = tuple(ctx_ts.shape)
    else:
        base_shape = tuple(tgt_ts.shape)

    h_len_req: int | None = None
    if horizon_slots is not None:
        h_idx_req, _ = _resolve_horizon_slots(horizon_slots, dev)
        h_len_req = int(h_idx_req.numel())
    elif end_ts_raw is None and (market_id is not None or fm8_partition_ids is not None):
        h_len_req = NUM_JEPA_HORIZONS

    if end_ts_raw is not None:
        if (
            end_ts_raw.ndim == len(base_shape) + 1
            and tuple(end_ts_raw.shape[:-1]) == base_shape
            and (h_len_req is None or int(end_ts_raw.shape[-1]) == h_len_req)
        ):
            target_shape = tuple(end_ts_raw.shape)
        else:
            target_shape = base_shape
    elif (market_id is not None or fm8_partition_ids is not None) and h_len_req is not None:
        has_row_pids_v = (
            isinstance(fm8_partition_ids, Tensor)
            and fm8_partition_ids.ndim >= 1
            and tuple(fm8_partition_ids.shape) == base_shape
        )
        has_vm_bh = isinstance(valid_mask, Tensor) and tuple(valid_mask.shape) == (
            *base_shape,
            h_len_req,
        )
        if len(base_shape) == 0:
            target_shape = (h_len_req,)
        elif (h_len_req == 1 and len(base_shape) == 1) or has_row_pids_v or has_vm_bh:
            target_shape = (*base_shape, h_len_req)
        elif base_shape[-1] == h_len_req:
            target_shape = base_shape
        else:
            target_shape = (*base_shape, h_len_req)
    else:
        target_shape = base_shape

    ctx_cmp = _align_strict_to_shape(ctx_ts, target_shape, name="context_max_avail_ts_ns")
    tgt_cmp = _align_strict_to_shape(tgt_ts, target_shape, name="target_start_ts_ns")

    if valid_mask is not None:
        if not isinstance(valid_mask, Tensor):
            raise TypeError(f"valid_mask must be a torch.Tensor, got {type(valid_mask).__name__}")
        vm = valid_mask.to(device=dev, dtype=torch.bool)
        vm_cmp = _align_strict_to_shape(vm, target_shape, name="valid_mask")
    else:
        vm_cmp = torch.ones_like(tgt_cmp, dtype=torch.bool)

    # Unconditionally require, validate & align target_end_ts_ns BEFORE loss masking!
    if end_ts_raw is not None:
        end_cmp = _align_strict_to_shape(end_ts_raw, target_shape, name="target_end_ts_ns")
    elif market_id is not None or fm8_partition_ids is not None:
        end_derived = derive_market_calendar_target_end_ts_ns(
            tgt_ts if len(base_shape) == 0 else tgt_cmp,
            horizon_slots=horizon_slots,
            market_id=market_id,
            fm8_partition_ids=fm8_partition_ids,
            padding_ts_ns=pad_ts,
        )
        if (
            end_derived.ndim == len(target_shape) + 1
            and tuple(end_derived.shape[:-1]) == target_shape
        ):
            target_shape = tuple(end_derived.shape)
            ctx_cmp = _align_strict_to_shape(ctx_cmp, target_shape, name="context_max_avail_ts_ns")
            tgt_cmp = _align_strict_to_shape(tgt_cmp, target_shape, name="target_start_ts_ns")
            vm_cmp = _align_strict_to_shape(vm_cmp, target_shape, name="valid_mask")
            end_cmp = end_derived
        else:
            end_cmp = _align_strict_to_shape(end_derived, target_shape, name="target_end_ts_ns")
    else:
        raise ValueError(
            "EXPLICIT_TARGET_END_REQUIRED: target_end_ts_ns (or explicit market_id / "
            "fm8_partition_ids for exact exchange-calendar derivation) is required to seal "
            "the full supervised window"
        )

    # Explicit padding integrity: active elements MUST NOT contain PADDING_TS_NS!
    if bool((vm_cmp & ((ctx_cmp == pad_ts) | (tgt_cmp == pad_ts))).any().item()):
        raise ValueError(
            "PADDING_TS_NS_IN_ACTIVE_SAMPLE: active sample carries explicit padding timestamp"
        )
    if end_cmp is not None and bool((vm_cmp & (end_cmp == pad_ts)).any().item()):
        raise ValueError(
            "PADDING_TS_NS_IN_ACTIVE_SAMPLE: active target_end_ts_ns carries padding timestamp"
        )

    # Layer 1 (BEFORE loss masking!): hard MODE_A_PRE2024 cutoff on ALL non-padding clocks!
    ctx_nonpad = ctx_cmp != pad_ts
    tgt_nonpad = tgt_cmp != pad_ts
    if mode == DataMode.MODE_A_PRE2024:
        if bool((ctx_nonpad & (ctx_cmp >= SEAL_CUTOFF_TS_NS)).any().item()):
            max_ctx = int(ctx_cmp[ctx_nonpad].max().item())
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: context_max_avail_ts_ns={max_ctx} "
                f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
            )
        if bool((tgt_nonpad & (tgt_cmp >= SEAL_CUTOFF_TS_NS)).any().item()):
            max_tgt = int(tgt_cmp[tgt_nonpad].max().item())
            raise SealViolationError(
                f"MODE_A_PRE2024 SEAL VIOLATION: target_start_ts_ns={max_tgt} "
                f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
            )
        if end_cmp is not None:
            end_nonpad = end_cmp != pad_ts
            if bool((end_nonpad & (end_cmp >= SEAL_CUTOFF_TS_NS)).any().item()):
                max_end = int(end_cmp[end_nonpad].max().item())
                raise SealViolationError(
                    f"MODE_A_PRE2024 SEAL VIOLATION: target_end_ts_ns={max_end} "
                    f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                )

    # Layer 2: Temporal ordering on all non-padding end/start pairs & active separation
    if end_cmp is not None:
        end_order_mask = (end_cmp != pad_ts) & (tgt_cmp != pad_ts)
        if bool((end_order_mask & (end_cmp < tgt_cmp)).any().item()):
            raise ValueError(
                "TEMPORAL_ORDER_VIOLATION: target_end_ts_ns must be >= target_start_ts_ns"
            )

    if bool(vm_cmp.any().item()):
        overlap = vm_cmp & (tgt_cmp <= ctx_cmp)
        if bool(overlap.any().item()):
            min_gap = int((tgt_cmp[overlap] - ctx_cmp[overlap]).min().item())
            raise ValueError(
                "TEMPORAL_SEPARATION_VIOLATION: target_start_ts_ns must be strictly greater "
                f"than context_max_avail_ts_ns (min target_start - context_max = {min_gap} ns)"
            )

    return ctx_cmp, tgt_cmp


def _resolve_horizon_slots(
    horizons: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None,
    device: torch.device,
) -> tuple[Tensor, tuple[bool, ...]]:
    """Resolve horizon selection into 1-D int64 indices in ``0..11`` and intraday flags."""
    if horizons is None:
        idx = torch.arange(NUM_JEPA_HORIZONS, dtype=torch.long, device=device)
        return idx, CANONICAL_12_INTRADAY_MASK

    if isinstance(horizons, Tensor):
        if horizons.ndim != 1 or horizons.numel() == 0:
            raise ValueError(f"horizon_slots tensor must be non-empty 1-D, got {horizons.shape}")
        if horizons.dtype == torch.bool or horizons.is_floating_point():
            raise TypeError(f"horizon_slots tensor must be integer, got {horizons.dtype}")
        vals = [int(v) for v in horizons.detach().cpu().tolist()]
        for v in vals:
            if not (0 <= v < NUM_JEPA_HORIZONS):
                raise ValueError(
                    f"horizon slot index {v} out of bounds [0, {NUM_JEPA_HORIZONS - 1}]"
                )
        return torch.tensor(vals, dtype=torch.long, device=device), tuple(
            CANONICAL_12_INTRADAY_MASK[v] for v in vals
        )

    if len(horizons) == 0:
        raise ValueError("horizons sequence must be non-empty")

    slots: list[int] = []
    for item in horizons:
        if isinstance(item, bool):
            raise TypeError("horizon slot cannot be bool")
        if isinstance(item, HorizonSlot12):
            slots.append(int(item))
        elif isinstance(item, HorizonId):
            slots.append(int(HORIZON_DEFINITIONS[item].slot_index_12))
        elif isinstance(item, int):
            if not (0 <= item < NUM_JEPA_HORIZONS):
                raise ValueError(
                    f"horizon slot index {item} out of bounds [0, {NUM_JEPA_HORIZONS - 1}]"
                )
            slots.append(int(item))
        elif isinstance(item, str):
            hid = resolve_horizon_id(item, vocabulary="12_slot")
            slots.append(int(HORIZON_DEFINITIONS[hid].slot_index_12))
        else:
            raise TypeError(f"Unsupported horizon spec type: {type(item).__name__}")

    return torch.tensor(slots, dtype=torch.long, device=device), tuple(
        CANONICAL_12_INTRADAY_MASK[s] for s in slots
    )


def build_physics_presence_flags(
    context_max_avail_ts_ns: Tensor,
    *,
    horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
    valid_mask: Tensor | None = None,
    explicit_presence_flags: Tensor | None = None,
    market_id: MarketId | None = None,
    instrument_type: InstrumentType | None = None,
    fm8_partition_ids: Tensor | None = None,
    intraday_era_start_ts_ns: int | None = None,
    padding_ts_ns: int = PADDING_TS_NS,
) -> Tensor:
    """Build or validate ``int8`` tri-state ``(prefix..., H)`` presence flags in ``{-1, 0, +1}``.

    Enforces per-row market & instrument structural ``[ERA_ABSENT] = -1`` honesty:
    - Market inceptions: US 1926+, CN 1990-12-19+, Crypto 2014+.
    - Intraday inceptions: US 1992+, CN 2006+, Crypto 2017+.
    - Instrument-level modality rules: ``CRSP_PORTFOLIO_1926`` marks intraday horizons
      ``[ERA_ABSENT] = -1`` in EVERY era (P1-B2-1).
    - When ``fm8_partition_ids`` is provided, derives EACH row's market and instrument rules
      independently from its FM-8 partition key (New P1-B2-1), permitting canonical inactive
      sentinel ``-1`` strictly on masked (``valid_mask == False``) rows (P1-B2-Add2).
    - Requires strict signed integer dtype on ``explicit_presence_flags`` (rejecting bool, float,
      and complex tensors such as ``1+7j``, P2-B2-Add3).
    """
    if market_id is not None and type(market_id) is not MarketId:
        raise TypeError(f"market_id must be canonical MarketId, got {type(market_id).__name__}")
    if instrument_type is not None and type(instrument_type) is not InstrumentType:
        raise TypeError(
            "instrument_type must be canonical InstrumentType, got "
            f"{type(instrument_type).__name__}"
        )
    dev = context_max_avail_ts_ns.device
    ctx_ts = _as_signed_int64_tensor(
        context_max_avail_ts_ns,
        name="context_max_avail_ts_ns",
        device=dev,
        allow_padding=True,
        padding_ts_ns=padding_ts_ns,
    )
    h_idx, intraday_tuple = _resolve_horizon_slots(horizon_slots, dev)
    h_len = int(h_idx.numel())
    intraday_t = torch.tensor(intraday_tuple, dtype=torch.bool, device=dev)

    prefix_shape = tuple(ctx_ts.shape)
    if valid_mask is not None:
        vm = valid_mask.to(device=dev, dtype=torch.bool)
        if tuple(vm.shape) != prefix_shape:
            raise ValueError(
                f"valid_mask shape {tuple(vm.shape)} != context timestamp shape {prefix_shape}"
            )
    else:
        vm = torch.ones(prefix_shape, dtype=torch.bool, device=dev)

    if bool((vm & (ctx_ts == int(padding_ts_ns))).any().item()):
        raise ValueError(
            "PADDING_TS_NS_IN_ACTIVE_SAMPLE: active context_max_avail_ts_ns carries padding clock"
        )

    is_nonpad = ctx_ts != int(padding_ts_ns)
    if fm8_partition_ids is not None:
        part_flat = _validate_fm8_partition_tensor(
            fm8_partition_ids,
            leading_shape=prefix_shape,
            device=dev,
            valid_mask_flat=vm.reshape(-1),
        )
        n_rows = int(part_flat.numel())
        mkt_starts_np = np.empty((n_rows,), dtype=np.int64)
        intra_starts_np = np.empty((n_rows,), dtype=np.int64)
        intra_allowed_np = np.zeros((n_rows,), dtype=np.bool_)
        for idx_i, pid_raw in enumerate(part_flat.detach().cpu().tolist()):
            pid_i = int(pid_raw)
            if pid_i == INACTIVE_FM8_PARTITION_ID:
                mkt_starts_np[idx_i] = INT64_MAX
                intra_starts_np[idx_i] = INT64_MAX
                intra_allowed_np[idx_i] = False
                continue
            row_mkt, row_inst = decode_fm8_partition_id(pid_i)
            if market_id is not None and row_mkt != market_id:
                raise ValueError(
                    f"FM8_MARKET_MISMATCH: row partition {pid_i} ({row_mkt.name}) != "
                    f"explicit market_id {market_id.name}"
                )
            if instrument_type is not None and row_inst != instrument_type:
                raise ValueError(
                    f"FM8_INSTRUMENT_MISMATCH: row partition {pid_i} ({row_inst.name}) != "
                    f"explicit instrument_type {instrument_type.name}"
                )
            mkt_starts_np[idx_i] = MARKET_INCEPTION_TS_NS[row_mkt]
            intra_starts_np[idx_i] = (
                MARKET_INTRADAY_START_TS_NS[row_mkt]
                if intraday_era_start_ts_ns is None
                else int(intraday_era_start_ts_ns)
            )
            intra_allowed_np[idx_i] = _instrument_supports_intraday(row_inst)
        eff_market_start_t = torch.from_numpy(mkt_starts_np).to(device=dev).view(prefix_shape)
        eff_intraday_start_t = torch.from_numpy(intra_starts_np).to(device=dev).view(prefix_shape)
        inst_intra_ok_t = torch.from_numpy(intra_allowed_np).to(device=dev).view(prefix_shape)
    else:
        eff_mkt = MarketId.US_EQ if market_id is None else market_id
        eff_mkt_start = MARKET_INCEPTION_TS_NS[eff_mkt]
        eff_intra_start = (
            MARKET_INTRADAY_START_TS_NS[eff_mkt]
            if intraday_era_start_ts_ns is None
            else int(intraday_era_start_ts_ns)
        )
        inst_ok = (
            True if instrument_type is None else _instrument_supports_intraday(instrument_type)
        )
        eff_market_start_t = torch.full(prefix_shape, eff_mkt_start, dtype=torch.int64, device=dev)
        eff_intraday_start_t = torch.full(
            prefix_shape, eff_intra_start, dtype=torch.int64, device=dev
        )
        inst_intra_ok_t = torch.full(prefix_shape, inst_ok, dtype=torch.bool, device=dev)

    pre_market = (is_nonpad & (ctx_ts < eff_market_start_t)).unsqueeze(-1)
    no_intraday = (is_nonpad & ((ctx_ts < eff_intraday_start_t) | (~inst_intra_ok_t))).unsqueeze(-1)
    is_intraday_b = intraday_t.view(*((1,) * len(prefix_shape)), h_len)  # (1..., H)
    structurally_absent = pre_market | (no_intraday & is_intraday_b)

    if explicit_presence_flags is None:
        flags = torch.full((*prefix_shape, h_len), int(EraTag.FRESH), dtype=torch.int8, device=dev)
        flags = torch.where(
            structurally_absent | (~vm.unsqueeze(-1)),
            torch.tensor(ERA_ABSENT, dtype=torch.int8, device=dev),
            flags,
        )
        return flags

    # P2-B2-Add3: require strict signed-integer dtype (rejects bool, float, unsigned & complex!)
    if (
        not isinstance(explicit_presence_flags, Tensor)
        or explicit_presence_flags.dtype not in _SIGNED_INT_TORCH_DTYPES
    ):
        bad_dt = getattr(explicit_presence_flags, "dtype", type(explicit_presence_flags).__name__)
        raise TypeError(
            f"explicit_presence_flags must be a signed integer tensor in {{-1, 0, +1}}, "
            f"got {bad_dt}"
        )
    raw = explicit_presence_flags.to(device=dev, dtype=torch.int64)
    if tuple(raw.shape) != (*prefix_shape, h_len):
        raise ValueError(
            f"explicit_presence_flags shape {tuple(raw.shape)} != expected {(*prefix_shape, h_len)}"
        )
    if bool(((raw < ERA_ABSENT) | (raw > int(EraTag.FRESH))).any().item()):
        raise ValueError("presence_flags must contain only tri-state values in {-1, 0, +1}")

    bad_absent = vm.unsqueeze(-1) & structurally_absent & (raw != ERA_ABSENT)
    if bool(bad_absent.any().item()):
        raise ValueError(
            "ERA_HONESTY_VIOLATION: pre-inception / pre-intraday / daily-only-instrument horizons "
            "MUST carry explicit [ERA_ABSENT] = -1 presence flag"
        )
    flags = torch.where(
        vm.unsqueeze(-1),
        raw.to(dtype=torch.int8),
        torch.tensor(ERA_ABSENT, dtype=torch.int8, device=dev),
    )
    return flags


def summarize_tail_shape_from_19q_fp64(
    quantiles_log: Tensor,
    p_ruin: Tensor,
    *,
    ruin_recovery_factor: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """Compute canonical 4-D distributional tail-shape summary aligned with 19Q + ``p_ruin``.

    Rescales quantiles and ``eps`` per row by an exact power of two before forming differences and
    ratios so nonconstant extreme curves (e.g. ``q10=-1e308, q50=0, q90=9e307``) never overflow
    ``q90 - q10`` and return exact skewness ``-0.0526315789474`` (P2-B2-Add1).
    """
    _assert_ieee_float_tensor(quantiles_log, "quantiles_log")
    _assert_ieee_float_tensor(p_ruin, "p_ruin")
    if quantiles_log.ndim < 1 or int(quantiles_log.shape[-1]) != len(CANONICAL_19Q_TAUS):
        raise ValueError(
            f"quantiles_log last dim must be {len(CANONICAL_19Q_TAUS)}, "
            f"got shape {tuple(quantiles_log.shape)}"
        )
    if tuple(p_ruin.shape) != tuple(quantiles_log.shape[:-1]):
        raise ValueError(
            f"p_ruin shape {tuple(p_ruin.shape)} != quantiles_log prefix "
            f"{tuple(quantiles_log.shape[:-1])}"
        )
    q64 = quantiles_log.to(dtype=torch.float64)
    p64 = p_ruin.to(device=q64.device, dtype=torch.float64)
    if not bool(torch.isfinite(q64).all().item()) or not bool(torch.isfinite(p64).all().item()):
        raise ValueError("NON-FINITE quantiles_log or p_ruin passed to tail-shape summary")
    if bool(((p64 < 0.0) | (p64 > 1.0)).any().item()):
        raise ValueError("p_ruin must lie in [0, 1]")

    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite > 0, got {eps!r}")

    # Pass 6A P2.1: Retain exact (mantissa, exponent) for both numerator and denominator through
    # division so eps is NEVER subnormally quantized by huge quantile scales (e.g. q=2**1023,
    # eps=3*2**-54 -> exact 1.1984620899e308!), AND compute ruin_logit via log difference!
    eps_m_f, eps_e_i = math.frexp(eps_f)

    def _scale_pow2(x: Tensor, exp: Tensor) -> Tensor:
        """Exact power-of-two scaling bypassing PyTorch's LdexpBackward0 float32-overflow bug."""
        with torch.no_grad():
            e1 = torch.div(exp, 3, rounding_mode="trunc")
            rem = exp - e1
            e2 = torch.div(rem, 2, rounding_mode="trunc")
            e3 = rem - e2
            ones = torch.ones(exp.shape, dtype=x.dtype, device=x.device)
            s1 = torch.ldexp(ones, e1)
            s2 = torch.ldexp(ones, e2)
            s3 = torch.ldexp(ones, e3)
        return ((x * s1) * s2) * s3

    def _prescale_overflow_guard(vals: list[Tensor]) -> tuple[list[Tensor], Tensor]:
        g_max = torch.stack([v.abs() for v in vals], dim=-1).amax(dim=-1)
        shift = torch.where(
            g_max > 1e300,
            torch.ones(g_max.shape, dtype=torch.int32, device=g_max.device),
            torch.zeros(g_max.shape, dtype=torch.int32, device=g_max.device),
        )
        return [_scale_pow2(v, -shift) for v in vals], shift

    class _ExactMantExpRatioFn(torch.autograd.Function):
        """Scale-exact 19Q ratio with smooth symmetric & subnormal backward (Pass 8A P2.3)."""

        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            num_v: Tensor,
            den_v: Tensor,
            shift: Tensor,
        ) -> Tensor:
            with torch.no_grad():
                den_m_det, den_e_raw = torch.frexp(den_v)
                den_pos = den_v > 0.0
                den_e_safe = torch.where(den_pos, den_e_raw, torch.zeros_like(den_e_raw))
                true_de = den_e_safe.to(dtype=torch.int64) + shift.to(dtype=torch.int64)
                use_eps = (
                    (~den_pos)
                    | (true_de < eps_e_i)
                    | ((true_de == eps_e_i) & (den_m_det < eps_m_f))
                )
                eff_dm = torch.where(use_eps, torch.full_like(den_m_det, eps_m_f), den_m_det)
                eff_de = torch.where(use_eps, torch.full_like(true_de, eps_e_i), true_de)
                num_pad = torch.where(
                    num_v.abs() > 1e300,
                    torch.full(num_v.shape, 2, dtype=torch.int32, device=num_v.device),
                    torch.zeros(num_v.shape, dtype=torch.int32, device=num_v.device),
                )
                exp_diff = (
                    shift.to(dtype=torch.int64) + num_pad.to(dtype=torch.int64) - eff_de
                ).to(dtype=torch.int32)
                num_safe = _scale_pow2(num_v, -num_pad)
                out = _scale_pow2(num_safe / eff_dm, exp_diff)
                exp_grad = (shift.to(dtype=torch.int64) - eff_de).to(dtype=torch.int32)
            ctx.save_for_backward(out, eff_dm, exp_grad, use_eps)
            return out

        @staticmethod
        def backward(  # type: ignore[override]
            ctx: Any,
            grad_output: Tensor,
        ) -> tuple[Tensor, Tensor, None]:
            out, eff_dm, exp_grad, use_eps = ctx.saved_tensors
            grad_num = _scale_pow2(grad_output / eff_dm, exp_grad)
            # Analytical d(a/b)/db = -(a/b)/b = -out/b; strictly 0.0 where use_eps or out == 0.0
            # so symmetric subnormal quantiles (eps < den < 2^-1023) never hit 0.0 * inf = NaN!
            active_den = (~use_eps) & (out != 0.0)
            exp_den_safe = torch.where(active_den, exp_grad, torch.zeros_like(exp_grad))
            out_safe = torch.where(active_den, out, torch.zeros_like(out))
            grad_den = torch.where(
                active_den,
                -_scale_pow2((grad_output * out_safe) / eff_dm, exp_den_safe),
                torch.zeros_like(grad_output),
            )
            return grad_num, grad_den, None

    def _exact_mant_exp_ratio(num_v: Tensor, den_v: Tensor, shift: Tensor) -> Tensor:
        res = _ExactMantExpRatioFn.apply(num_v, den_v, shift)
        if not isinstance(res, Tensor):
            raise TypeError(f"Expected Tensor from _ExactMantExpRatioFn, got {type(res).__name__}")
        return res

    (q10_s, q50_s, q90_s), shift_skew = _prescale_overflow_guard(
        [q64[..., _IDX_Q10], q64[..., _IDX_Q50], q64[..., _IDX_Q90]]
    )
    skew = _exact_mant_exp_ratio((q90_s - q50_s) - (q50_s - q10_s), q90_s - q10_s, shift_skew)

    (q025_k, q25_k, q75_k, q975_k), shift_kurt = _prescale_overflow_guard(
        [
            q64[..., _IDX_Q025],
            q64[..., _IDX_Q25],
            q64[..., _IDX_Q75],
            q64[..., _IDX_Q975],
        ]
    )
    kurt = _exact_mant_exp_ratio((q975_k - q75_k) + (q25_k - q025_k), q75_k - q25_k, shift_kurt)

    tail_alpha = 0.05
    rem_mass = tail_alpha
    tail_weights_list: list[float] = []
    for w_j in CANONICAL_19Q_WEIGHTS:
        if rem_mass <= 0.0:
            break
        take = min(float(w_j), rem_mass)
        tail_weights_list.append(take / tail_alpha)
        rem_mass -= take
    n_tail = len(tail_weights_list)
    w_tail = torch.tensor(tail_weights_list, device=q64.device, dtype=torch.float64)
    es_inputs = [q64[..., i] for i in range(n_tail)] + [
        q64[..., _IDX_Q25],
        q64[..., _IDX_Q50],
        q64[..., _IDX_Q75],
    ]
    es_scaled, shift_es = _prescale_overflow_guard(es_inputs)
    q_tail_e = torch.stack(es_scaled[:n_tail], dim=-1)
    q25_e, q50_e, q75_e = es_scaled[n_tail], es_scaled[n_tail + 1], es_scaled[n_tail + 2]
    left_es_ratio = _exact_mant_exp_ratio(
        ((q50_e.unsqueeze(-1) - q_tail_e) * w_tail).sum(dim=-1),
        q75_e - q25_e,
        shift_es,
    )

    if ruin_recovery_factor is not None:
        _assert_ieee_float_tensor(ruin_recovery_factor, "ruin_recovery_factor")
        rec64 = ruin_recovery_factor.to(device=q64.device, dtype=torch.float64).clamp(0.0, 1.0)
        p_eff = (p64 * (1.0 - rec64)).clamp(0.0, 1.0)
    else:
        p_eff = p64
    # Pass 6A P2.1: Difference of logs avoids overflow at p_ruin=1, eps=1e-310 -> +713.80138!
    ruin_logit = torch.log(p_eff + eps_f) - torch.log((1.0 - p_eff) + eps_f)

    out = torch.stack([skew, kurt, left_es_ratio, ruin_logit], dim=-1)
    if not bool(torch.isfinite(out).all().item()):
        raise ValueError("NON-FINITE tail-shape summary produced from extreme quantile range")
    return out


# ---------------------------------------------------------------------------
# FP64-Compensated VICReg Anti-Collapse Loss (Two-Pass Centered, Zero Cancellation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VICRegLossComponents:
    """Breakdown of FP64-compensated VICReg anti-collapse loss terms."""

    variance_loss: Tensor
    covariance_loss: Tensor
    total_anticollapse_loss: Tensor
    mean_feature_std: Tensor
    max_offdiag_cov_abs: Tensor
    n_valid_samples: int
    active: bool


def _validate_fm8_partition_tensor(
    fm8_partition_ids: Tensor,
    *,
    leading_shape: tuple[int, ...],
    device: torch.device,
    valid_mask_flat: Tensor | None = None,
) -> Tensor:
    """Validate FM-8 partition codes; allow B1 inactive ``-1`` ONLY on masked rows (P1-B2-Add2)."""
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError("fm8_partition_ids must be a signed integer torch.Tensor")
    if fm8_partition_ids.dtype not in _SIGNED_INT_TORCH_DTYPES:
        raise TypeError(
            f"fm8_partition_ids must have signed integer dtype, got {fm8_partition_ids.dtype}"
        )
    p = fm8_partition_ids.to(device=device, dtype=torch.int64)
    p_aligned = _align_strict_to_shape(p, leading_shape, name="fm8_partition_ids")
    flat = p_aligned.reshape(-1)
    if valid_mask_flat is None:
        active_vals = flat
        masked_vals = flat[:0]
    else:
        vm = valid_mask_flat.to(device=device, dtype=torch.bool).reshape(-1)
        active_vals = flat[vm]
        masked_vals = flat[~vm]

    for pid in torch.unique(active_vals).detach().cpu().tolist():
        if int(pid) not in LEGAL_FM8_PARTITION_IDS:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: active token has partition {pid} not in legal set "
                f"{sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
    for pid in torch.unique(masked_vals).detach().cpu().tolist():
        iv = int(pid)
        if iv != INACTIVE_FM8_PARTITION_ID and iv not in LEGAL_FM8_PARTITION_IDS:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: masked token has invalid partition {iv} "
                f"(allowed: {INACTIVE_FM8_PARTITION_ID} or legal FM-8 codes)"
            )
    return flat


def _scale_pow2_fp64(x: Tensor, exp: Tensor) -> Tensor:
    """Exact 3-factor power-of-two scaling bypassing PyTorch's LdexpBackward0 float32 overflow."""
    with torch.no_grad():
        e1 = torch.div(exp, 3, rounding_mode="trunc")
        rem = exp - e1
        e2 = torch.div(rem, 2, rounding_mode="trunc")
        e3 = rem - e2
        ones = torch.ones(exp.shape, dtype=x.dtype, device=x.device)
        s1 = torch.ldexp(ones, e1)
        s2 = torch.ldexp(ones, e2)
        s3 = torch.ldexp(ones, e3)
    return ((x * s1) * s2) * s3


class _ScaledHugeStdFn(torch.autograd.Function):
    """Scale-invariant FP64 std for huge features (|z| > 2^500, Pass 7A P1.3).

    Forward computes ``std_j = 2^{e_j} * sqrt(var_s_j)``; backward applies the exact scale-invariant
    identity ``d(std_j)/d(z_ij) = zc_s_ij / ((N - 1) * sqrt(var_s_j))`` so ``2^{+e_j}`` and
    ``2^{-e_j}`` cancel algebraically before any floating-point multiply (zero overflow/NaN even
    when ``z = [[-1e308], [1e308]]`` and ``gamma = 1.5e308``!).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        z_active: Tensor,
        feat_exp: Tensor,
        denom: float,
    ) -> Tensor:
        with torch.no_grad():
            z_s = _scale_pow2_fp64(z_active, -feat_exp)
            dz_s = z_s - z_s[0:1]
            zc_s = dz_s - dz_s.mean(dim=0, keepdim=True)
            var_s = (zc_s * zc_s).sum(dim=0) / float(denom)
            nz = var_s > 0.0
            std_s = torch.sqrt(torch.where(nz, var_s, torch.ones_like(var_s)))
            e_1d = feat_exp.squeeze(0)
            std_out = torch.where(
                nz,
                _scale_pow2_fp64(std_s, torch.where(nz, e_1d, torch.zeros_like(e_1d))),
                torch.zeros_like(std_s),
            )
            grad_factor = torch.where(
                nz.unsqueeze(0),
                zc_s / (float(denom) * std_s.unsqueeze(0)),
                torch.zeros_like(zc_s),
            )
        ctx.save_for_backward(grad_factor)
        return std_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: Tensor,
    ) -> tuple[Tensor, None, None]:
        (grad_factor,) = ctx.saved_tensors
        return grad_output.unsqueeze(0) * grad_factor, None, None


def _vicreg_single_partition_fp64(
    z_active: Tensor,
    *,
    d: int,
    gamma: float,
    eps: float,
    var_weight: float,
    cov_weight: float,
) -> VICRegLossComponents:
    n_valid = int(z_active.shape[0])
    if n_valid > 0 and not bool(torch.isfinite(z_active).all().item()):
        raise ValueError("NON-FINITE active embeddings passed to vicreg_anticollapse_loss_fp64")

    if n_valid < 2:
        zero = (z_active * 0.0).sum()
        return VICRegLossComponents(
            variance_loss=zero,
            covariance_loss=zero,
            total_anticollapse_loss=zero,
            mean_feature_std=zero.detach(),
            max_offdiag_cov_abs=zero.detach(),
            n_valid_samples=n_valid,
            active=False,
        )

    # Pass 6A P1.8 / Pass 7A P1.3: Scale each feature by an exact power of two BEFORE centering so
    # [-1e308, +1e308] never overflows forward OR active-hinge backward!
    with torch.no_grad():
        feat_max = z_active.detach().abs().amax(dim=0, keepdim=True)
        _, feat_exp_raw = torch.frexp(feat_max)
        feat_exp = torch.where(feat_max > 0.0, feat_exp_raw, torch.zeros_like(feat_exp_raw))

    z_s = _scale_pow2_fp64(z_active, -feat_exp)
    z_anchor_s = z_s[0:1].detach()
    dz_s = z_s - z_anchor_s
    zc_s = dz_s - dz_s.mean(dim=0, keepdim=True)
    denom = float(n_valid - 1)

    var_s = (zc_s * zc_s).sum(dim=0) / denom
    e_feat = feat_exp.squeeze(0)
    is_huge = e_feat > 500
    is_huge_nonzero = is_huge & (var_s.detach() > 0.0)
    safe_exp = torch.where(is_huge, torch.zeros_like(e_feat), e_feat)
    zc_safe = _scale_pow2_fp64(zc_s, safe_exp.unsqueeze(0))
    var_safe = (zc_safe * zc_safe).sum(dim=0) / denom
    std_safe = torch.sqrt(var_safe + float(eps))
    std_huge = _ScaledHugeStdFn.apply(z_active, feat_exp, denom)
    if not isinstance(std_huge, Tensor):
        raise TypeError(f"Expected Tensor from _ScaledHugeStdFn, got {type(std_huge).__name__}")
    std64 = torch.where(is_huge_nonzero, std_huge, std_safe)
    zero_loss = (z_active * 0.0).sum()
    if float(var_weight) > 0.0:
        var_loss = (torch.relu(float(gamma) - std64) / float(d)).sum()
    else:
        var_loss = zero_loss

    if d > 1 and float(cov_weight) > 0.0:
        # Compute covariance in power-of-two scaled coordinates first so diagonal squares never
        # overflow at +-1e308, then restore exact per-pair exponents only on off-diagonal entries!
        cov_s = (zc_s.T @ zc_s) / denom
        off_mask = ~torch.eye(d, dtype=torch.bool, device=z_active.device)
        off_s = cov_s[off_mask]
        off_exp = (e_feat.unsqueeze(1) + e_feat.unsqueeze(0))[off_mask]
        off_nz = off_s.detach() != 0.0
        off_exp_safe = torch.where(off_nz, off_exp, torch.zeros_like(off_exp))
        off_vals = torch.where(
            off_nz,
            _scale_pow2_fp64(off_s, off_exp_safe),
            torch.zeros_like(off_s),
        )
        cov_loss = (off_vals * off_vals).sum() / float(d)
        max_off = off_vals.abs().amax().detach()
    else:
        cov_loss = zero_loss
        max_off = zero_loss.detach()

    total = (float(var_weight) * var_loss if float(var_weight) > 0.0 else zero_loss) + (
        float(cov_weight) * cov_loss if float(cov_weight) > 0.0 else zero_loss
    )
    return VICRegLossComponents(
        variance_loss=var_loss,
        covariance_loss=cov_loss,
        total_anticollapse_loss=total,
        mean_feature_std=(std64 / float(d)).sum().detach(),
        max_offdiag_cov_abs=max_off,
        n_valid_samples=n_valid,
        active=True,
    )


def vicreg_anticollapse_loss_fp64(
    embeddings: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    allow_unkeyed_single_partition: bool = False,
    gamma: float = 1.0,
    eps: float = 1e-4,
    var_weight: float = 1.0,
    cov_weight: float = 1.0,
) -> VICRegLossComponents:
    """Compute exact anchor-shifted two-pass centered FP64 VICReg variance + covariance loss.

    Requires explicit ``fm8_partition_ids`` (partition-local isolation, ``0.000e+00`` cross-market
    bleed, accepting canonical ``-1`` strictly on masked rows) OR explicit opt-in
    ``allow_unkeyed_single_partition=True`` for verified homogeneous single-partition tensors
    (New P1-B2-1).
    """
    _assert_ieee_float_tensor(embeddings, "embeddings")
    if embeddings.ndim < 2:
        raise ValueError(f"embeddings must have rank >= 2 (..., D), got {tuple(embeddings.shape)}")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma}")
    if not math.isfinite(eps) or eps < _MIN_VICREG_EPS:
        raise ValueError(f"eps must be finite >= {_MIN_VICREG_EPS}, got {eps}")

    d = int(embeddings.shape[-1])
    leading_shape = tuple(embeddings.shape[:-1])
    z_flat = embeddings.reshape(-1, d).to(dtype=torch.float64)
    n_total = int(z_flat.shape[0])

    if valid_mask is not None:
        vm = valid_mask.to(device=embeddings.device, dtype=torch.bool).reshape(-1)
        if int(vm.shape[0]) != n_total:
            raise ValueError(
                f"valid_mask numel ({vm.shape[0]}) != embeddings leading numel ({n_total})"
            )
    else:
        vm = torch.ones((n_total,), dtype=torch.bool, device=embeddings.device)

    if fm8_partition_ids is None:
        if not allow_unkeyed_single_partition:
            raise ValueError(
                "FM8_PARTITION_IDS_REQUIRED: vicreg_anticollapse_loss_fp64 requires explicit "
                "fm8_partition_ids (or allow_unkeyed_single_partition=True for verified "
                "homogeneous single-partition tensors)"
            )
        return _vicreg_single_partition_fp64(
            z_flat[vm],
            d=d,
            gamma=gamma,
            eps=eps,
            var_weight=var_weight,
            cov_weight=cov_weight,
        )

    part_flat = _validate_fm8_partition_tensor(
        fm8_partition_ids,
        leading_shape=leading_shape,
        device=embeddings.device,
        valid_mask_flat=vm,
    )
    z_active_all = z_flat[vm]
    parts_active = part_flat[vm]
    uniq_parts = torch.unique(parts_active, sorted=True)
    if uniq_parts.numel() == 0:
        zero = (z_active_all * 0.0).sum()
        return VICRegLossComponents(
            variance_loss=zero,
            covariance_loss=zero,
            total_anticollapse_loss=zero,
            mean_feature_std=zero.detach(),
            max_offdiag_cov_abs=zero.detach(),
            n_valid_samples=0,
            active=False,
        )

    # Sum partition-local losses without dividing by cross-market count (0.000e+00 FM-8 bleed!)
    var_parts: list[Tensor] = []
    cov_parts: list[Tensor] = []
    tot_parts: list[Tensor] = []
    stds: list[Tensor] = []
    max_offs: list[Tensor] = []
    total_valid = 0
    any_active = False
    for pid in uniq_parts:
        comp = _vicreg_single_partition_fp64(
            z_active_all[parts_active == pid],
            d=d,
            gamma=gamma,
            eps=eps,
            var_weight=var_weight,
            cov_weight=cov_weight,
        )
        var_parts.append(comp.variance_loss)
        cov_parts.append(comp.covariance_loss)
        tot_parts.append(comp.total_anticollapse_loss)
        total_valid += comp.n_valid_samples
        if comp.active:
            any_active = True
            stds.append(comp.mean_feature_std)
            max_offs.append(comp.max_offdiag_cov_abs)

    zero_d = torch.zeros((), dtype=torch.float64, device=embeddings.device)
    return VICRegLossComponents(
        variance_loss=torch.stack(var_parts).sum(),
        covariance_loss=torch.stack(cov_parts).sum(),
        total_anticollapse_loss=torch.stack(tot_parts).sum(),
        mean_feature_std=torch.stack(stds).mean() if stds else zero_d,
        max_offdiag_cov_abs=torch.stack(max_offs).amax() if max_offs else zero_d,
        n_valid_samples=total_valid,
        active=any_active,
    )


def _sigreg_single_partition_fp64(
    z_active: Tensor,
    *,
    d: int,
    n_slices: int,
    n_knots: int,
    sigma: float,
    t_max: float,
    seed: int,
) -> Tensor:
    n_valid = int(z_active.shape[0])
    if n_valid > 0 and not bool(torch.isfinite(z_active).all().item()):
        raise ValueError("NON-FINITE active embeddings passed to sigreg_anticollapse_loss_fp64")
    if n_valid < 2:
        return (z_active * 0.0).sum()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    dirs = torch.randn((d, int(n_slices)), generator=gen, dtype=torch.float64)
    dirs = dirs / torch.sqrt((dirs * dirs).sum(dim=0, keepdim=True).clamp(min=1e-24))
    dirs = dirs.to(device=z_active.device)

    u = z_active @ dirs  # (N, M)
    if not bool(torch.isfinite(u).all().item()):
        raise ValueError(
            "NON_FINITE_SIGREG_PROJECTION: extreme embedding magnitude overflows "
            "characteristic-function projection u = z @ dirs"
        )
    t_grid = torch.linspace(
        -float(t_max), float(t_max), int(n_knots), dtype=torch.float64, device=z_active.device
    )
    dt = (2.0 * float(t_max)) / float(n_knots - 1)
    trap_w = torch.full((int(n_knots),), dt, dtype=torch.float64, device=z_active.device)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5
    t_scaled = t_grid / float(sigma)
    gauss_w = torch.exp(-(t_scaled * t_scaled))
    quad_w = trap_w * gauss_w  # (K,)

    phi_std_norm = torch.exp(-0.5 * t_grid * t_grid)  # (K,)
    theta = u.unsqueeze(-1) * t_grid.view(1, 1, -1)  # (N, M, K)
    if not bool(torch.isfinite(theta).all().item()):
        raise ValueError(
            "NON_FINITE_SIGREG_PHASE: extreme embedding magnitude overflows "
            "characteristic-function phase theta = u * t_grid"
        )
    ecf_real = torch.cos(theta).mean(dim=0)  # (M, K)
    ecf_imag = torch.sin(theta).mean(dim=0)  # (M, K)

    diff_sq = (ecf_real - phi_std_norm.view(1, -1)).pow(2) + ecf_imag.pow(2)
    per_slice = (diff_sq * quad_w.view(1, -1)).sum(dim=-1)  # (M,)
    out_sigreg = per_slice.mean()
    if not bool(torch.isfinite(out_sigreg).all().item()):
        raise ValueError("NON_FINITE_SIGREG_LOSS: SIGReg loss evaluated to non-finite value")
    return out_sigreg


def sigreg_anticollapse_loss_fp64(
    embeddings: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    allow_unkeyed_single_partition: bool = False,
    n_slices: int = 32,
    n_knots: int = 17,
    sigma: float = 1.0,
    t_max: float = 3.0,
    seed: int = 150211,
) -> Tensor:
    """FP64 Sketched Isotropic Gaussian Regularization (``SIGReg`` / Epps-Pulley, LeJEPA 2025).

    Requires explicit ``fm8_partition_ids`` (partition-local isolation, ``0.000e+00`` FM-8 bleed,
    accepting canonical ``-1`` strictly on masked rows) OR explicit opt-in
    ``allow_unkeyed_single_partition=True`` for verified homogeneous tensors (New P1-B2-1).
    """
    _assert_ieee_float_tensor(embeddings, "embeddings")
    if embeddings.ndim < 2:
        raise ValueError(f"embeddings must have rank >= 2 (..., D), got {tuple(embeddings.shape)}")
    if n_slices < 1 or n_knots < 3 or (n_knots % 2 == 0):
        raise ValueError(f"Require n_slices >= 1 and odd n_knots >= 3, got ({n_slices}, {n_knots})")
    if not math.isfinite(sigma) or not (_MIN_SIGREG_SIGMA <= sigma <= _MAX_SIGREG_SIGMA):
        raise ValueError(
            f"sigma must be finite in [{_MIN_SIGREG_SIGMA}, {_MAX_SIGREG_SIGMA}], got {sigma}"
        )
    if (
        not math.isfinite(t_max)
        or not (0.0 < t_max <= _MAX_SIGREG_T_MAX)
        or not math.isfinite(2.0 * float(t_max))
    ):
        raise ValueError(f"t_max must be finite in (0, {_MAX_SIGREG_T_MAX}], got {t_max}")
    if (float(t_max) / float(sigma)) > _MAX_SIGREG_T_OVER_SIGMA:
        raise ValueError(
            f"t_max / sigma ({float(t_max) / float(sigma)}) exceeds representable limit "
            f"{_MAX_SIGREG_T_OVER_SIGMA}"
        )

    d = int(embeddings.shape[-1])
    leading_shape = tuple(embeddings.shape[:-1])
    z_flat = embeddings.reshape(-1, d).to(dtype=torch.float64)
    n_total = int(z_flat.shape[0])

    if valid_mask is not None:
        vm = valid_mask.to(device=embeddings.device, dtype=torch.bool).reshape(-1)
        if int(vm.shape[0]) != n_total:
            raise ValueError(
                f"valid_mask numel ({vm.shape[0]}) != embeddings leading numel ({n_total})"
            )
    else:
        vm = torch.ones((n_total,), dtype=torch.bool, device=embeddings.device)

    if fm8_partition_ids is None:
        if not allow_unkeyed_single_partition:
            raise ValueError(
                "FM8_PARTITION_IDS_REQUIRED: sigreg_anticollapse_loss_fp64 requires explicit "
                "fm8_partition_ids (or allow_unkeyed_single_partition=True for verified "
                "homogeneous single-partition tensors)"
            )
        return _sigreg_single_partition_fp64(
            z_flat[vm],
            d=d,
            n_slices=n_slices,
            n_knots=n_knots,
            sigma=sigma,
            t_max=t_max,
            seed=seed,
        )

    part_flat = _validate_fm8_partition_tensor(
        fm8_partition_ids,
        leading_shape=leading_shape,
        device=embeddings.device,
        valid_mask_flat=vm,
    )
    z_active_all = z_flat[vm]
    parts_active = part_flat[vm]
    uniq_parts = torch.unique(parts_active, sorted=True)
    if uniq_parts.numel() == 0:
        return (z_active_all * 0.0).sum()

    part_losses = [
        _sigreg_single_partition_fp64(
            z_active_all[parts_active == pid],
            d=d,
            n_slices=n_slices,
            n_knots=n_knots,
            sigma=sigma,
            t_max=t_max,
            seed=seed,
        )
        for pid in uniq_parts
    ]
    return torch.stack(part_losses).sum()


# ---------------------------------------------------------------------------
# Configuration & Typed Input/Output Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketPhysicsJEPAConfig:
    """Immutable configuration for ``MarketPhysicsJEPA`` (Mejora B — Muro 1)."""

    input_dim: int = 128
    hidden_dim: int = 128
    latent_dim: int = 64
    predictor_hidden_dim: int = 128
    rmt_dim: int = 4
    vol_dim: int = 4
    flow_dim: int = 4
    tail_dim: int = 4
    ema_momentum: float = 0.996
    vicreg_gamma: float = 1.0
    vicreg_eps: float = 1e-4
    lambda_invariance: float = 1.0
    lambda_vicreg_var: float = 2.0
    lambda_vicreg_cov: float = 0.5
    lambda_sigreg: float = 0.25
    sigreg_n_slices: int = 32
    sigreg_n_knots: int = 17
    sigreg_sigma: float = 1.0
    sigreg_t_max: float = 3.0
    lambda_physics_rmt: float = 1.0
    lambda_physics_vol: float = 1.0
    lambda_physics_flow: float = 1.0
    lambda_physics_tail: float = 1.0
    huber_beta: float = 1.0
    require_post1992_for_ofi_vpin: bool = True
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    enabled: bool = True
    init_seed: int = 150201
    isolate_init_rng: bool = True

    def __post_init__(self) -> None:
        for _bname in ("require_post1992_for_ofi_vpin", "enabled", "isolate_init_rng"):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"MarketPhysicsJEPAConfig.{_bname} must be strict bool, "
                    f"got {type(_bval).__name__}"
                )
        mode = _normalize_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        for name in (
            "input_dim",
            "hidden_dim",
            "latent_dim",
            "predictor_hidden_dim",
            "rmt_dim",
            "vol_dim",
            "flow_dim",
            "tail_dim",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be positive int, got {val!r}")
        if not math.isfinite(self.ema_momentum) or not (0.0 <= self.ema_momentum <= 1.0):
            raise ValueError(f"ema_momentum must lie in [0, 1], got {self.ema_momentum}")
        if not math.isfinite(self.vicreg_gamma) or self.vicreg_gamma <= 0.0:
            raise ValueError(f"vicreg_gamma must be finite > 0, got {self.vicreg_gamma}")
        if not math.isfinite(self.vicreg_eps) or self.vicreg_eps < _MIN_VICREG_EPS:
            raise ValueError(
                f"vicreg_eps must be finite >= {_MIN_VICREG_EPS}, got {self.vicreg_eps}"
            )
        if self.sigreg_n_slices < 1 or self.sigreg_n_knots < 3 or (self.sigreg_n_knots % 2 == 0):
            raise ValueError(
                "Require sigreg_n_slices >= 1 and odd sigreg_n_knots >= 3, got "
                f"({self.sigreg_n_slices}, {self.sigreg_n_knots})"
            )
        if not math.isfinite(self.sigreg_sigma) or not (
            _MIN_SIGREG_SIGMA <= self.sigreg_sigma <= _MAX_SIGREG_SIGMA
        ):
            raise ValueError(
                f"sigreg_sigma must be finite in [{_MIN_SIGREG_SIGMA}, {_MAX_SIGREG_SIGMA}], "
                f"got {self.sigreg_sigma}"
            )
        if (
            not math.isfinite(self.sigreg_t_max)
            or not (0.0 < self.sigreg_t_max <= _MAX_SIGREG_T_MAX)
            or not math.isfinite(2.0 * float(self.sigreg_t_max))
        ):
            raise ValueError(
                f"sigreg_t_max must be finite in (0, {_MAX_SIGREG_T_MAX}], got {self.sigreg_t_max}"
            )
        if (float(self.sigreg_t_max) / float(self.sigreg_sigma)) > _MAX_SIGREG_T_OVER_SIGMA:
            raise ValueError(
                f"sigreg_t_max / sigreg_sigma exceeds representable limit "
                f"{_MAX_SIGREG_T_OVER_SIGMA}"
            )
        if not math.isfinite(self.huber_beta) or self.huber_beta <= 0.0:
            raise ValueError(f"huber_beta must be finite > 0, got {self.huber_beta}")
        for wname in (
            "lambda_invariance",
            "lambda_vicreg_var",
            "lambda_vicreg_cov",
            "lambda_sigreg",
            "lambda_physics_rmt",
            "lambda_physics_vol",
            "lambda_physics_flow",
            "lambda_physics_tail",
        ):
            wv = float(getattr(self, wname))
            if not math.isfinite(wv) or wv < 0.0:
                raise ValueError(f"{wname} must be finite >= 0, got {wv!r}")


@dataclass(frozen=True)
class MarketPhysicsTargets:
    """Container for the 4 explicit market-physics invariant targets & optional presence flags.

    Each target tensor has shape ``(prefix..., H, head_dim)`` aligned to the requested horizons.
    Each optional presence flag tensor has shape ``(prefix..., H)`` with tri-state ``int8`` values
    in ``{-1 (ERA_ABSENT), 0 (STALE_PIT), +1 (FRESH)}``.
    """

    delta_rmt_top_k: Tensor | None = None
    rv_jv_vrp_state: Tensor | None = None
    ofi_vpin_amihud_state: Tensor | None = None
    tail_shape_state: Tensor | None = None
    rmt_presence_flags: Tensor | None = None
    vol_presence_flags: Tensor | None = None
    flow_presence_flags: Tensor | None = None
    tail_presence_flags: Tensor | None = None
    horizon_presence_flags: Tensor | None = None


@dataclass(frozen=True)
class MarketPhysicsPredictions:
    """Structured predictions from the 4 invariant market-physics heads."""

    delta_rmt_top_k: Tensor  # (..., H, rmt_dim)
    rv_jv_vrp_state: Tensor  # (..., H, vol_dim)
    ofi_vpin_amihud_state: Tensor  # (..., H, flow_dim)
    tail_shape_state: Tensor  # (..., H, tail_dim)


@dataclass(frozen=True)
class MarketPhysicsJEPALossOutput:
    """Full auditable output from ``MarketPhysicsJEPA.compute_pretraining_loss``."""

    total_loss: Tensor
    latent_invariance_loss: Tensor
    vicreg_context: VICRegLossComponents
    vicreg_predicted: VICRegLossComponents
    sigreg_loss: Tensor
    physics_rmt_loss: Tensor
    physics_vol_loss: Tensor
    physics_flow_loss: Tensor
    physics_tail_loss: Tensor
    z_context: Tensor
    z_predicted: Tensor
    z_target_detached: Tensor
    physics_predictions: MarketPhysicsPredictions
    horizon_presence_flags: Tensor  # int8 (..., H) in {-1, 0, +1}
    head_active_counts: dict[str, int]
    horizon_codes: tuple[str, ...]
    enabled: bool


# ---------------------------------------------------------------------------
# Internal Encoder / Predictor Submodules (FP32 Params + FP64 RMSNorm)
# ---------------------------------------------------------------------------


class _PhysicsLatentEncoder(nn.Module):
    """Overflow-safe residual MLP encoder mapping input features -> market-physics latent."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_norm_w = nn.Parameter(torch.ones(input_dim, dtype=torch.float32))
        self.fc1 = nn.Linear(input_dim, hidden_dim, dtype=torch.float32)
        self.mid_norm_w = nn.Parameter(torch.ones(hidden_dim, dtype=torch.float32))
        self.fc2 = nn.Linear(hidden_dim, latent_dim, dtype=torch.float32)
        self.skip = (
            nn.Identity()
            if input_dim == latent_dim
            else nn.Linear(input_dim, latent_dim, bias=False, dtype=torch.float32)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.ones_(self.in_norm_w)
            nn.init.ones_(self.mid_norm_w)
            nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5.0))
            nn.init.zeros_(self.fc1.bias)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
            if isinstance(self.skip, nn.Linear):
                nn.init.xavier_uniform_(self.skip.weight)

    def forward(self, x: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime_policy(device=x.device)
        _assert_ieee_float_tensor(self.fc1.weight, "encoder.fc1.weight")
        _assert_ieee_float_tensor(self.fc2.weight, "encoder.fc2.weight")
        _assert_ieee_float_tensor(self.in_norm_w, "encoder.in_norm_w")
        _assert_ieee_float_tensor(self.mid_norm_w, "encoder.mid_norm_w")
        if isinstance(self.skip, nn.Linear):
            _assert_ieee_float_tensor(self.skip.weight, "encoder.skip.weight")
        orig_dtype = x.dtype
        param_dtype = self.fc1.weight.dtype
        x_norm = _fp64_safe_rmsnorm(x, self.in_norm_w).to(dtype=param_dtype)
        h = nn.functional.silu(self.fc1(x_norm))
        h = _fp64_safe_rmsnorm(h, self.mid_norm_w).to(dtype=param_dtype)
        out = self.fc2(h) + self.skip(x_norm)
        return attach_strict_ieee_fp32_backward_guard(out.to(dtype=orig_dtype))


class _MultiHorizonLatentPredictor(nn.Module):
    """Horizon-conditioned JEPA latent predictor across all 12 canonical horizons."""

    def __init__(self, latent_dim: int, predictor_hidden_dim: int) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.horizon_embeddings = nn.Embedding(
            NUM_JEPA_HORIZONS, self.latent_dim, dtype=torch.float32
        )
        self.in_norm_w = nn.Parameter(torch.ones(self.latent_dim, dtype=torch.float32))
        self.fc1 = nn.Linear(self.latent_dim * 2, predictor_hidden_dim, dtype=torch.float32)
        self.mid_norm_w = nn.Parameter(torch.ones(predictor_hidden_dim, dtype=torch.float32))
        self.fc2 = nn.Linear(predictor_hidden_dim, self.latent_dim, dtype=torch.float32)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.horizon_embeddings.weight, mean=0.0, std=0.05)
            nn.init.ones_(self.in_norm_w)
            nn.init.ones_(self.mid_norm_w)
            nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5.0))
            nn.init.zeros_(self.fc1.bias)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, z_ctx: Tensor, horizon_indices: Tensor) -> Tensor:
        """Predict future latent market-physics states ``(..., H, D_latent)``."""
        assert_strict_ieee_fp32_runtime_policy(device=z_ctx.device)
        _assert_ieee_float_tensor(self.fc1.weight, "predictor.fc1.weight")
        _assert_ieee_float_tensor(self.fc2.weight, "predictor.fc2.weight")
        _assert_ieee_float_tensor(self.horizon_embeddings.weight, "predictor.horizon_embeddings")
        _assert_ieee_float_tensor(self.in_norm_w, "predictor.in_norm_w")
        _assert_ieee_float_tensor(self.mid_norm_w, "predictor.mid_norm_w")
        orig_dtype = z_ctx.dtype
        param_dtype = self.fc1.weight.dtype
        h_len = int(horizon_indices.numel())
        prefix = z_ctx.shape[:-1]
        z_norm = _fp64_safe_rmsnorm(z_ctx, self.in_norm_w).to(dtype=param_dtype)
        z_exp = z_norm.unsqueeze(-2).expand(*prefix, h_len, self.latent_dim)

        h_emb = self.horizon_embeddings(horizon_indices.to(device=z_ctx.device)).to(
            dtype=param_dtype
        )
        h_emb = h_emb.view(*((1,) * len(prefix)), h_len, self.latent_dim).expand_as(z_exp)

        cat = torch.cat([z_exp, h_emb], dim=-1)
        hid = nn.functional.silu(self.fc1(cat))
        hid = _fp64_safe_rmsnorm(hid, self.mid_norm_w).to(dtype=param_dtype)
        delta = self.fc2(hid)
        out = z_exp + delta
        return attach_strict_ieee_fp32_backward_guard(out.to(dtype=orig_dtype))


# ---------------------------------------------------------------------------
# Main Module: MarketPhysicsJEPA
# ---------------------------------------------------------------------------


class MarketPhysicsJEPA(nn.Module):
    """Multi-Scale Market-Physics JEPA shared pre-training & additive bridge for ``F1``–``F5``.

    Guarantees:
    - Predicts future latent physics state (EMA stop-gradient target) + 4 explicit invariant
      market-physics heads across all 12 horizons without reconstructing noisy raw candles.
    - Stop-gradient EMA target encoder: ``0.000e+00`` target encoder gradients; updated solely
      via ``update_ema_target(momentum)``.
    - Pre-1992 ``[ERA_ABSENT] = -1`` intraday physics masking: literal ``0.000e+00`` gradient on
      masked heads and masked intraday horizon embeddings.
    - Strict temporal separation ``target_start_ts_ns > context_max_avail_ts_ns`` (fail-closed).
    - ``enabled=False => 0.000e+00`` bit-exact identity + isolated init RNG + Single-Zero
      ``W_out = 0`` additive bridge into ``F1``–``F5``.
    """

    def __init__(self, config: MarketPhysicsJEPAConfig | None = None) -> None:
        super().__init__()
        self.config = MarketPhysicsJEPAConfig() if config is None else config
        self.input_dim = int(self.config.input_dim)
        self.hidden_dim = int(self.config.hidden_dim)
        self.latent_dim = int(self.config.latent_dim)
        self.enabled = bool(self.config.enabled)

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        if self.config.isolate_init_rng:
            with torch.random.fork_rng(devices=fork_devices):
                torch.default_generator.manual_seed(int(self.config.init_seed))
                self._build_submodules()
        else:
            self._build_submodules()

        self.register_buffer("ema_step_count", torch.tensor(0, dtype=torch.int64))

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
        """Preflight IEEE FP32/FP64 dtypes, layouts & shapes atomically (#1934 / Pass 8A P1.3)."""
        outer_strict = bool(strict)
        outer_assign = bool(local_metadata.get("assign_to_params_buffers", False))
        frame = inspect.currentframe()
        try:
            cur = frame.f_back if frame is not None else None
            while cur is not None:
                if cur.f_code.co_name == "load_state_dict":
                    if "strict" in cur.f_locals:
                        outer_strict = bool(cur.f_locals["strict"])
                    if "assign" in cur.f_locals:
                        outer_assign = bool(cur.f_locals["assign"])
                    break
                cur = cur.f_back
        finally:
            del frame

        expected_tensors: dict[str, Tensor] = {
            k: v for k, v in self.state_dict(prefix=prefix).items() if isinstance(v, Tensor)
        }
        errs: list[str] = []
        missing_t: list[str] = []
        for k, exp_tensor in expected_tensors.items():
            if k not in state_dict:
                missing_t.append(k)
                continue
            val = state_dict[k]
            if not isinstance(val, Tensor):
                errs.append(f'Expected Tensor for "{k}", got {type(val).__name__}.')
            elif val.shape != exp_tensor.shape:
                errs.append(
                    f'size mismatch for "{k}": expected {exp_tensor.shape}, got {val.shape}.'
                )
            elif val.layout != exp_tensor.layout:
                errs.append(
                    f'layout mismatch for "{k}": expected {exp_tensor.layout}, got {val.layout}.'
                )
            elif not outer_assign and (val.is_meta or exp_tensor.is_meta):
                errs.append(f'Cannot copy out of/into meta tensor for "{k}" when assign=False.')
            elif exp_tensor.is_floating_point() and val.dtype not in (
                torch.float32,
                torch.float64,
            ):
                errs.append(
                    f'Non-IEEE dtype for floating param "{k}": expected float32/float64, '
                    f"got {val.dtype}."
                )
            elif outer_assign and val.dtype != exp_tensor.dtype:
                errs.append(
                    f'dtype mismatch for "{k}" under assign=True: expected '
                    f"{exp_tensor.dtype}, got {val.dtype}."
                )
            elif val.is_complex() and not exp_tensor.is_complex():
                errs.append(
                    f'Cannot copy complex tensor of dtype {val.dtype} into real param "{k}".'
                )
        unexpected_t = [k for k in state_dict if k.startswith(prefix) and k not in expected_tensors]
        if errs:
            raise RuntimeError(
                "Error(s) in loading state_dict for MarketPhysicsJEPA:\n\t" + "\n\t".join(errs)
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
                "Error(s) in loading state_dict for MarketPhysicsJEPA:\n\t" + "\n\t".join(parts)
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

    def _build_submodules(self) -> None:
        cfg = self.config
        enc_hidden = max(self.latent_dim, min(cfg.predictor_hidden_dim, self.input_dim * 2))

        self.context_encoder = _PhysicsLatentEncoder(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
            hidden_dim=enc_hidden,
        )
        self.target_encoder = _PhysicsLatentEncoder(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
            hidden_dim=enc_hidden,
        )
        # Initialize EMA target encoder bit-identically to context encoder & freeze grads!
        with torch.no_grad():
            for p_tgt, p_ctx in zip(
                self.target_encoder.parameters(),
                self.context_encoder.parameters(),
                strict=True,
            ):
                p_tgt.copy_(p_ctx)
                p_tgt.requires_grad_(False)

        self.latent_predictor = _MultiHorizonLatentPredictor(
            latent_dim=self.latent_dim,
            predictor_hidden_dim=cfg.predictor_hidden_dim,
        )

        # Explicit 4-invariant physics target heads (FP32 parameters + FP64 RMSNorm pre-cond)
        self.head_norm_w = nn.Parameter(torch.ones(self.latent_dim, dtype=torch.float32))
        self.rmt_head = nn.Linear(self.latent_dim, cfg.rmt_dim, dtype=torch.float32)
        self.vol_head = nn.Linear(self.latent_dim, cfg.vol_dim, dtype=torch.float32)
        self.flow_head = nn.Linear(self.latent_dim, cfg.flow_dim, dtype=torch.float32)
        self.tail_head = nn.Linear(self.latent_dim, cfg.tail_dim, dtype=torch.float32)
        with torch.no_grad():
            for head in (self.rmt_head, self.vol_head, self.flow_head, self.tail_head):
                nn.init.xavier_uniform_(head.weight, gain=0.5)
                nn.init.zeros_(head.bias)

        # Single-Zero W_out=0 additive bridge into F1..F5 backbones (NO double-zero deadlock!)
        self.bridge_norm_w = nn.Parameter(torch.ones(self.latent_dim, dtype=torch.float32))
        self.bridge_w_out = nn.Linear(
            self.latent_dim, self.hidden_dim, bias=False, dtype=torch.float32
        )
        with torch.no_grad():
            nn.init.zeros_(self.bridge_w_out.weight)

    @property
    def w_out(self) -> nn.Linear:
        """Canonical Single-Zero ``W_out = 0`` additive bridge projection."""
        return self.bridge_w_out

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reset_single_zero(self) -> None:
        """Reset additive bridge output projection ``W_out`` to exact ``0.0``."""
        with torch.no_grad():
            nn.init.zeros_(self.bridge_w_out.weight)

    @torch.no_grad()
    def update_ema_target(self, momentum: float | None = None) -> float:
        """Update stop-gradient EMA target encoder in FP64: ``p_t <- m * p_t + (1 - m) * p_c``."""
        m = float(self.config.ema_momentum if momentum is None else momentum)
        if not math.isfinite(m) or not (0.0 <= m <= 1.0):
            raise ValueError(f"EMA momentum must be finite in [0, 1], got {m}")
        one_minus_m = 1.0 - m
        for p_tgt, p_ctx in zip(
            self.target_encoder.parameters(),
            self.context_encoder.parameters(),
            strict=True,
        ):
            p_tgt.requires_grad_(False)
            updated_64 = m * p_tgt.to(dtype=torch.float64) + one_minus_m * p_ctx.detach().to(
                dtype=torch.float64
            )
            p_tgt.copy_(updated_64.to(dtype=p_tgt.dtype))
        self.ema_step_count.add_(1)
        return m

    def encode_context(self, context_x: Tensor) -> Tensor:
        """Encode context observation(s) ``(..., input_dim)`` into latent physics state."""
        assert_strict_ieee_fp32_runtime_policy(device=context_x.device)
        _assert_ieee_float_tensor(context_x, "context_x")
        if int(context_x.shape[-1]) != self.input_dim:
            raise ValueError(
                f"context_x last dim {context_x.shape[-1]} != input_dim ({self.input_dim})"
            )
        if not bool(torch.isfinite(context_x).all().item()):
            raise ValueError("NON-FINITE context_x passed to MarketPhysicsJEPA.encode_context")
        return self.context_encoder(context_x)

    def encode_target_nograd(self, target_x: Tensor) -> Tensor:
        """Encode future observation(s) strictly under ``torch.no_grad()`` + ``.detach()``."""
        assert_strict_ieee_fp32_runtime_policy(device=target_x.device)
        _assert_ieee_float_tensor(target_x, "target_x")
        if int(target_x.shape[-1]) != self.input_dim:
            raise ValueError(
                f"target_x last dim {target_x.shape[-1]} != input_dim ({self.input_dim})"
            )
        if not bool(torch.isfinite(target_x).all().item()):
            raise ValueError("NON-FINITE target_x passed to MarketPhysicsJEPA.encode_target_nograd")
        with torch.no_grad():
            z_tgt = self.target_encoder(target_x)
        return z_tgt.detach()

    def predict_future_latents(
        self,
        z_context: Tensor,
        *,
        horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
    ) -> Tensor:
        """Predict future market-physics latents across selected/all 12 horizons."""
        _assert_ieee_float_tensor(z_context, "z_context")
        if int(z_context.shape[-1]) != self.latent_dim:
            raise ValueError(
                f"z_context last dim {z_context.shape[-1]} != latent_dim ({self.latent_dim})"
            )
        h_idx, _ = _resolve_horizon_slots(horizon_slots, z_context.device)
        return self.latent_predictor(z_context, h_idx)

    def predict_physics_heads(self, z_predicted: Tensor) -> MarketPhysicsPredictions:
        """Project predicted future latents ``(..., H, latent_dim)`` to the 4 physics heads."""
        _assert_ieee_float_tensor(z_predicted, "z_predicted")
        if int(z_predicted.shape[-1]) != self.latent_dim:
            raise ValueError(
                f"z_predicted last dim {z_predicted.shape[-1]} != latent_dim ({self.latent_dim})"
            )
        _assert_ieee_float_tensor(self.head_norm_w, "head_norm_w")
        _assert_ieee_float_tensor(self.rmt_head.weight, "rmt_head.weight")
        _assert_ieee_float_tensor(self.vol_head.weight, "vol_head.weight")
        _assert_ieee_float_tensor(self.flow_head.weight, "flow_head.weight")
        _assert_ieee_float_tensor(self.tail_head.weight, "tail_head.weight")
        orig_dtype = z_predicted.dtype
        param_dtype = self.rmt_head.weight.dtype
        z_norm = _fp64_safe_rmsnorm(z_predicted, self.head_norm_w).to(dtype=param_dtype)
        return MarketPhysicsPredictions(
            delta_rmt_top_k=self.rmt_head(z_norm).to(dtype=orig_dtype),
            rv_jv_vrp_state=self.vol_head(z_norm).to(dtype=orig_dtype),
            ofi_vpin_amihud_state=self.flow_head(z_norm).to(dtype=orig_dtype),
            tail_shape_state=self.tail_head(z_norm).to(dtype=orig_dtype),
        )

    def bridge_hidden(
        self,
        hidden: Tensor,
        *,
        context_x: Tensor | None = None,
        valid_mask: Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Additive Single-Zero ``W_out = 0`` representation bridge into ``F1``–``F5`` hidden state.

        - ``enabled=False``: immediate bypass returning exact ``hidden`` (``0.000e+00`` diff,
          zero RNG consumption).
        - ``enabled=True`` at init: exact ``0.000e+00`` initial residual perturbation with live
          non-zero ``dL/dW_out`` at step 0 and full encoder gradients from step 1 onward.
        """
        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        assert_strict_ieee_fp32_runtime_policy(device=hidden.device)
        is_enabled = self.enabled if enabled is None else enabled
        if not is_enabled:
            return hidden

        _assert_ieee_float_tensor(hidden, "hidden")
        if int(hidden.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden last dim {hidden.shape[-1]} != hidden_dim ({self.hidden_dim})"
            )
        if not bool(torch.isfinite(hidden).all().item()):
            raise ValueError("NON-FINITE hidden passed to MarketPhysicsJEPA.bridge_hidden")

        x_src = hidden if context_x is None else context_x
        if tuple(x_src.shape[:-1]) != tuple(hidden.shape[:-1]):
            raise ValueError(
                f"context_x prefix shape {tuple(x_src.shape[:-1])} != hidden prefix "
                f"{tuple(hidden.shape[:-1])}"
            )

        _assert_ieee_float_tensor(self.bridge_norm_w, "bridge_norm_w")
        _assert_ieee_float_tensor(self.bridge_w_out.weight, "bridge_w_out.weight")
        orig_dtype = hidden.dtype
        param_dtype = self.bridge_w_out.weight.dtype
        z_ctx = self.encode_context(x_src)
        z_norm = _fp64_safe_rmsnorm(z_ctx, self.bridge_norm_w).to(dtype=param_dtype)
        delta = self.bridge_w_out(z_norm).to(dtype=orig_dtype)

        if valid_mask is not None:
            vm = valid_mask.to(device=hidden.device, dtype=torch.bool)
            if tuple(vm.shape) != tuple(hidden.shape[:-1]):
                raise ValueError(
                    f"valid_mask shape {tuple(vm.shape)} != "
                    f"hidden prefix {tuple(hidden.shape[:-1])}"
                )
            delta = torch.where(vm.unsqueeze(-1), delta, torch.zeros_like(delta))
        return attach_strict_ieee_fp32_backward_guard(hidden + delta)

    def forward(
        self,
        hidden: Tensor,
        *,
        context_x: Tensor | None = None,
        valid_mask: Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Default module forward applies the additive Single-Zero ``F1``–``F5`` physics bridge."""
        return self.bridge_hidden(
            hidden,
            context_x=context_x,
            valid_mask=valid_mask,
            enabled=enabled,
        )

    @staticmethod
    def _masked_huber_fp64(
        pred: Tensor,
        target: Tensor | None,
        active_mask: Tensor,
        *,
        beta: float,
        name: str,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, int]:
        """FP64 Smooth-L1/Huber loss returning exact ``0.0`` grad when ``active_mask`` is empty."""
        p64 = pred.to(dtype=torch.float64)
        if target is None:
            return (p64 * 0.0).sum(), 0

        _assert_ieee_float_tensor(target, name)
        if tuple(target.shape) != tuple(p64.shape):
            raise ValueError(
                f"{name} target shape {tuple(target.shape)} != prediction shape {tuple(p64.shape)}"
            )
        t64 = target.to(device=p64.device, dtype=torch.float64)
        m_bool = active_mask.to(device=p64.device, dtype=torch.bool)
        if tuple(m_bool.shape) != tuple(p64.shape[:-1]):
            raise ValueError(
                f"active_mask shape {tuple(m_bool.shape)} != {name} prefix {tuple(p64.shape[:-1])}"
            )

        n_active = int(m_bool.sum().item())
        if n_active == 0:
            # Never touch masked targets (which may carry sentinel NaN/-1) -> exact 0.000e+00 grad!
            return (p64 * 0.0).sum(), 0

        m_exp = m_bool.unsqueeze(-1).expand_as(t64)
        t_safe = torch.where(m_exp, t64, torch.zeros_like(t64))
        if bool((m_exp & ~torch.isfinite(t_safe)).any().item()):
            raise ValueError(f"NON-FINITE active target values in {name}")

        diff = torch.where(m_exp, p64 - t_safe, torch.zeros_like(p64))
        abs_d = diff.abs()
        b = float(beta)
        elem_loss = torch.where(abs_d < b, 0.5 * (diff * diff) / b, abs_d - 0.5 * b)
        per_slot = elem_loss.mean(dim=-1)
        # Pass 6A P1.7: Reduce within each FM-8 partition and sum local means so foreign-market
        # row counts produce literal 0.000e+00 drift on domestic gradients!
        if fm8_partition_ids is not None:
            p_flat = fm8_partition_ids.reshape(-1)
            m_flat = m_bool.reshape(-1)
            slot_flat = per_slot.reshape(-1)
            part_losses: list[Tensor] = []
            for pid in sorted(int(v) for v in torch.unique(p_flat[m_flat]).detach().cpu().tolist()):
                pm = m_flat & (p_flat == pid)
                if bool(pm.any().item()):
                    part_losses.append(slot_flat[pm].mean())
            if not part_losses:
                return (p64 * 0.0).sum(), 0
            return torch.stack(part_losses).sum(), n_active
        mf = m_bool.to(dtype=torch.float64)
        return (per_slot * mf).sum() / float(n_active), n_active

    def _resolve_head_active_mask(
        self,
        *,
        base_horizon_presence: Tensor,
        head_presence_flags: Tensor | None,
        context_ts_prefix: Tensor,
        valid_mask_prefix: Tensor,
        force_pre_intraday_absent: bool,
        intraday_start_ts_prefix: Tensor,
        inst_intraday_ok_prefix: Tensor,
        head_name: str,
    ) -> Tensor:
        """Combine horizon presence with optional per-head presence and per-row era guard."""
        dev = base_horizon_presence.device
        active = base_horizon_presence == int(EraTag.FRESH)
        no_intra = (
            (context_ts_prefix < intraday_start_ts_prefix) | (~inst_intraday_ok_prefix)
        ).unsqueeze(-1)

        if head_presence_flags is not None:
            # P2-B2-Add3: strict signed-integer dtype check (rejects bool, float, unsigned, complex)
            if (
                not isinstance(head_presence_flags, Tensor)
                or head_presence_flags.dtype not in _SIGNED_INT_TORCH_DTYPES
            ):
                bad_hdt = getattr(head_presence_flags, "dtype", type(head_presence_flags).__name__)
                raise TypeError(
                    f"{head_name}_presence_flags must be signed integer tensor in {{-1, 0, +1}}, "
                    f"got {bad_hdt}"
                )
            hf = head_presence_flags.to(device=dev, dtype=torch.int64)
            if tuple(hf.shape) != tuple(base_horizon_presence.shape):
                raise ValueError(
                    f"{head_name}_presence_flags shape {tuple(hf.shape)} != "
                    f"expected {tuple(base_horizon_presence.shape)}"
                )
            if bool(((hf < ERA_ABSENT) | (hf > int(EraTag.FRESH))).any().item()):
                raise ValueError(f"{head_name}_presence_flags must lie in {{-1, 0, +1}}")
            if force_pre_intraday_absent:
                bad = valid_mask_prefix.unsqueeze(-1) & no_intra & (hf != ERA_ABSENT)
                if bool(bad.any().item()):
                    raise ValueError(
                        f"ERA_HONESTY_VIOLATION: pre-intraday / daily-only-instrument {head_name} "
                        "physics target MUST carry explicit [ERA_ABSENT] = -1 presence flag"
                    )
            active = active & (hf == int(EraTag.FRESH))
        elif force_pre_intraday_absent:
            active = active & (~no_intra)

        return active & valid_mask_prefix.unsqueeze(-1)

    def compute_pretraining_loss(
        self,
        *,
        context_x: Tensor,
        target_x: Tensor,
        context_max_avail_ts_ns: Tensor | int,
        target_start_ts_ns: Tensor | int,
        target_end_ts_ns: Tensor | int | None = None,
        horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
        physics_targets: MarketPhysicsTargets | None = None,
        horizon_presence_flags: Tensor | None = None,
        valid_mask: Tensor | None = None,
        market_id: MarketId | None = None,
        instrument_type: InstrumentType | None = None,
        fm8_partition_ids: Tensor | None = None,
        data_mode: DataMode | str | None = None,
        enabled: bool | None = None,
    ) -> MarketPhysicsJEPALossOutput:
        """Compute full Market-Physics JEPA pre-training loss with strict causality & anti-collapse.

        Enforces:
        - Explicit FM-8 partition provenance: requires per-row ``fm8_partition_ids`` OR explicit
          homogeneous ``market_id`` (rejecting unkeyed cross-market pooling, ``New P1-B2-1``).
        - Per-row market & instrument era rules derived from each row's FM-8 partition key
          (supporting canonical ``-1`` on masked rows, ``P1-B2-Add2``).
        - Per-horizon presence resolved BEFORE active-padding checks so panel batches mixing
          daily+ and unavailable intraday slots (e.g. ``[H_1MIN, H_1D]``) work cleanly while
          still sealing EVERY non-padding clock under Mode A (``P1-B2-Add1``).
        """
        _assert_ieee_float_tensor(context_x, "context_x")
        _assert_ieee_float_tensor(target_x, "target_x")
        dev = context_x.device
        prefix_shape = tuple(context_x.shape[:-1])
        h_idx, _ = _resolve_horizon_slots(horizon_slots, dev)
        h_len = int(h_idx.numel())
        h_codes = tuple(CANONICAL_12_HORIZON_CODES[int(i)] for i in h_idx.tolist())
        if market_id is not None and type(market_id) is not MarketId:
            raise TypeError(f"market_id must be canonical MarketId, got {type(market_id).__name__}")
        if instrument_type is not None and type(instrument_type) is not InstrumentType:
            raise TypeError(
                f"instrument_type must be canonical InstrumentType, "
                f"got {type(instrument_type).__name__}"
            )
        if fm8_partition_ids is None and (market_id is None or instrument_type is None):
            raise ValueError(
                "FM8_PARTITION_OR_HOMOGENEOUS_PAIR_REQUIRED: compute_pretraining_loss requires "
                "per-row fm8_partition_ids OR BOTH explicit market_id and instrument_type "
                "(synthesizing SINGLE_STOCK_US from bare market_id=US_EQ is forbidden!)"
            )

        # Normalize target_x to (prefix..., H, input_dim)
        if tuple(target_x.shape) == (*prefix_shape, self.input_dim):
            tgt_x_h = target_x.unsqueeze(-2).expand(*prefix_shape, h_len, self.input_dim)
        elif tuple(target_x.shape) == (*prefix_shape, h_len, self.input_dim):
            tgt_x_h = target_x
        else:
            raise ValueError(
                f"target_x shape {tuple(target_x.shape)} incompatible with context prefix "
                f"{prefix_shape}, H={h_len}, input_dim={self.input_dim}"
            )

        if valid_mask is not None:
            vm_prefix = valid_mask.to(device=dev, dtype=torch.bool)
            if tuple(vm_prefix.shape) != prefix_shape:
                raise ValueError(
                    f"valid_mask shape {tuple(vm_prefix.shape)} != context prefix {prefix_shape}"
                )
        else:
            vm_prefix = torch.ones(prefix_shape, dtype=torch.bool, device=dev)

        # Resolve per-row legal FM-8 partition IDs (NEVER fabricate instrument_type from bare mkt!)
        if fm8_partition_ids is not None:
            eff_part_flat = _validate_fm8_partition_tensor(
                fm8_partition_ids,
                leading_shape=prefix_shape,
                device=dev,
                valid_mask_flat=vm_prefix.reshape(-1),
            )
            eff_part_prefix = eff_part_flat.view(prefix_shape)
        else:
            if market_id is None or instrument_type is None:
                raise ValueError("market_id and instrument_type must both be provided")
            homog_pid = encode_fm8_partition_id(market_id, instrument_type)
            eff_part_prefix = torch.where(
                vm_prefix,
                torch.full(prefix_shape, homog_pid, dtype=torch.int64, device=dev),
                torch.full(prefix_shape, INACTIVE_FM8_PARTITION_ID, dtype=torch.int64, device=dev),
            )

        # Layer 1: Validate & seal RAW clock tensors BEFORE expansion so empty batches
        # (e.g. context_x.shape == (0, D)) can NEVER erase a scalar post-seal clock (P0-B2-New2)!
        eff_mode = self.config.data_mode if data_mode is None else _normalize_data_mode(data_mode)
        ctx_ts_raw = _as_signed_int64_tensor(
            context_max_avail_ts_ns,
            name="context_max_avail_ts_ns",
            device=dev,
            allow_padding=True,
        )
        tgt_ts_raw = _as_signed_int64_tensor(
            target_start_ts_ns,
            name="target_start_ts_ns",
            device=dev,
            allow_padding=True,
        )
        end_ts_raw_in: Tensor | None = None
        if target_end_ts_ns is not None:
            end_ts_raw_in = _as_signed_int64_tensor(
                target_end_ts_ns,
                name="target_end_ts_ns",
                device=dev,
                allow_padding=True,
            )
        if eff_mode == DataMode.MODE_A_PRE2024:
            for _clk_name, _clk_t in (
                ("context_max_avail_ts_ns", ctx_ts_raw),
                ("target_start_ts_ns", tgt_ts_raw),
                *((("target_end_ts_ns", end_ts_raw_in),) if end_ts_raw_in is not None else ()),
            ):
                _npad = _clk_t != PADDING_TS_NS
                if bool((_npad & (_clk_t >= SEAL_CUTOFF_TS_NS)).any().item()):
                    _max_v = int(_clk_t[_npad].max().item())
                    raise SealViolationError(
                        f"MODE_A_PRE2024 SEAL VIOLATION: {_clk_name}={_max_v} "
                        f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                    )
            # Pass 6A P0.7 / Pass 7A P0.2: Derive & seal omitted target_end_ts_ns on RAW non-empty
            # start clocks BEFORE empty-batch expansion can erase them, and fail closed if raw
            # non-padding start clocks lack market provenance!
            if (
                end_ts_raw_in is None
                and tgt_ts_raw.numel() > 0
                and bool((tgt_ts_raw != PADDING_TS_NS).any().item())
            ):
                raw_fm8_for_derive = (
                    fm8_partition_ids
                    if (fm8_partition_ids is not None and fm8_partition_ids.numel() > 0)
                    else None
                )
                if market_id is None and raw_fm8_for_derive is None:
                    raise ValueError(
                        "EXPLICIT_TARGET_END_REQUIRED: non-padding raw target_start_ts_ns with "
                        "omitted target_end_ts_ns requires explicit market_id or non-empty "
                        "fm8_partition_ids to seal the full supervised window"
                    )
                raw_derived_end = derive_market_calendar_target_end_ts_ns(
                    tgt_ts_raw,
                    horizon_slots=h_idx,
                    market_id=market_id,
                    fm8_partition_ids=raw_fm8_for_derive,
                    padding_ts_ns=PADDING_TS_NS,
                )
                _npad_re = raw_derived_end != PADDING_TS_NS
                if bool((_npad_re & (raw_derived_end >= SEAL_CUTOFF_TS_NS)).any().item()):
                    _max_re = int(raw_derived_end[_npad_re].max().item())
                    raise SealViolationError(
                        f"MODE_A_PRE2024 SEAL VIOLATION: derived target_end_ts_ns={_max_re} "
                        f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                    )
        ctx_ts_prefix = _align_strict_to_shape(
            ctx_ts_raw, prefix_shape, name="context_max_avail_ts_ns", allow_prefix_horizon=False
        )
        tgt_ts_h = _align_strict_to_shape(
            tgt_ts_raw, (*prefix_shape, h_len), name="target_start_ts_ns"
        )

        # P1-B2-Add1: Consume explicit horizon_presence_flags OR physics_targets.horizon_presence
        eff_explicit_h_flags = (
            horizon_presence_flags
            if horizon_presence_flags is not None
            else (physics_targets.horizon_presence_flags if physics_targets is not None else None)
        )
        presence_h = build_physics_presence_flags(
            ctx_ts_prefix,
            horizon_slots=h_idx,
            valid_mask=vm_prefix,
            explicit_presence_flags=eff_explicit_h_flags,
            market_id=market_id,
            instrument_type=instrument_type,
            fm8_partition_ids=eff_part_prefix,
        )
        active_h_mask = (presence_h == int(EraTag.FRESH)) & vm_prefix.unsqueeze(-1)

        # Layer 2: ALWAYS enforce temporal separation & Mode A seal on ALL non-padding clocks,
        # checking active-padding strictly against per-horizon active_h_mask!
        validate_temporal_separation(
            ctx_ts_prefix,
            tgt_ts_h,
            target_end_ts_ns=target_end_ts_ns,
            valid_mask=active_h_mask,
            market_id=market_id if target_end_ts_ns is None else None,
            fm8_partition_ids=eff_part_prefix if target_end_ts_ns is None else None,
            horizon_slots=h_idx if target_end_ts_ns is None else None,
            data_mode=eff_mode,
        )

        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        assert_strict_ieee_fp32_runtime_policy(device=dev)
        is_enabled = self.enabled if enabled is None else enabled
        if not is_enabled:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            z_zero_ctx = torch.zeros(
                (*prefix_shape, self.latent_dim), dtype=context_x.dtype, device=dev
            )
            z_zero_h = torch.zeros(
                (*prefix_shape, h_len, self.latent_dim), dtype=context_x.dtype, device=dev
            )
            empty_vic = VICRegLossComponents(
                variance_loss=zero,
                covariance_loss=zero,
                total_anticollapse_loss=zero,
                mean_feature_std=zero,
                max_offdiag_cov_abs=zero,
                n_valid_samples=0,
                active=False,
            )
            empty_preds = MarketPhysicsPredictions(
                delta_rmt_top_k=torch.zeros(
                    (*prefix_shape, h_len, self.config.rmt_dim), dtype=context_x.dtype, device=dev
                ),
                rv_jv_vrp_state=torch.zeros(
                    (*prefix_shape, h_len, self.config.vol_dim), dtype=context_x.dtype, device=dev
                ),
                ofi_vpin_amihud_state=torch.zeros(
                    (*prefix_shape, h_len, self.config.flow_dim), dtype=context_x.dtype, device=dev
                ),
                tail_shape_state=torch.zeros(
                    (*prefix_shape, h_len, self.config.tail_dim), dtype=context_x.dtype, device=dev
                ),
            )
            return MarketPhysicsJEPALossOutput(
                total_loss=zero,
                latent_invariance_loss=zero,
                vicreg_context=empty_vic,
                vicreg_predicted=empty_vic,
                sigreg_loss=zero,
                physics_rmt_loss=zero,
                physics_vol_loss=zero,
                physics_flow_loss=zero,
                physics_tail_loss=zero,
                z_context=z_zero_ctx,
                z_predicted=z_zero_h,
                z_target_detached=z_zero_h,
                physics_predictions=empty_preds,
                horizon_presence_flags=presence_h,
                head_active_counts={k: 0 for k in PHYSICS_HEAD_NAMES},
                horizon_codes=h_codes,
                enabled=False,
            )

        # Safe-zero padding rows before encoding so invalid padding never introduces NaNs
        ctx_in = torch.where(vm_prefix.unsqueeze(-1), context_x, torch.zeros_like(context_x))
        tgt_in = torch.where(active_h_mask.unsqueeze(-1), tgt_x_h, torch.zeros_like(tgt_x_h))

        # Online context encoder + multi-horizon latent predictor + stop-grad EMA target encoder
        z_ctx = self.encode_context(ctx_in)
        z_pred = self.latent_predictor(z_ctx, h_idx)
        z_tgt = self.encode_target_nograd(tgt_in)  # guaranteed no_grad & detached!

        # Latent invariance loss in FP64 (strictly per-FM8-partition reduced! Pass 6A P1.7)
        fm8_pred_parts = _align_strict_to_shape(
            eff_part_prefix, (*prefix_shape, h_len), name="fm8_partition_ids"
        )
        latent_inv_loss, _ = self._masked_huber_fp64(
            z_pred,
            z_tgt,
            active_h_mask,
            beta=self.config.huber_beta,
            name="z_target_detached",
            fm8_partition_ids=fm8_pred_parts,
        )

        # FP64-compensated VICReg & SIGReg strictly partitioned by FM-8 key (0.000e+00 bleed!)
        vic_ctx = vicreg_anticollapse_loss_fp64(
            z_ctx,
            valid_mask=vm_prefix,
            fm8_partition_ids=eff_part_prefix,
            gamma=self.config.vicreg_gamma,
            eps=self.config.vicreg_eps,
            var_weight=self.config.lambda_vicreg_var,
            cov_weight=self.config.lambda_vicreg_cov,
        )
        vic_pred = vicreg_anticollapse_loss_fp64(
            z_pred,
            valid_mask=active_h_mask,
            fm8_partition_ids=fm8_pred_parts,
            gamma=self.config.vicreg_gamma,
            eps=self.config.vicreg_eps,
            var_weight=self.config.lambda_vicreg_var,
            cov_weight=self.config.lambda_vicreg_cov,
        )
        if self.config.lambda_sigreg > 0.0:
            sigreg_ctx = sigreg_anticollapse_loss_fp64(
                z_ctx,
                valid_mask=vm_prefix,
                fm8_partition_ids=eff_part_prefix,
                n_slices=self.config.sigreg_n_slices,
                n_knots=self.config.sigreg_n_knots,
                sigma=self.config.sigreg_sigma,
                t_max=self.config.sigreg_t_max,
                seed=int(self.config.init_seed) + 17,
            )
            sigreg_pred = sigreg_anticollapse_loss_fp64(
                z_pred,
                valid_mask=active_h_mask,
                fm8_partition_ids=fm8_pred_parts,
                n_slices=self.config.sigreg_n_slices,
                n_knots=self.config.sigreg_n_knots,
                sigma=self.config.sigreg_sigma,
                t_max=self.config.sigreg_t_max,
                seed=int(self.config.init_seed) + 31,
            )
            sigreg_loss = 0.5 * (sigreg_ctx + sigreg_pred)
        else:
            sigreg_loss = (z_ctx.to(dtype=torch.float64) * 0.0).sum()

        # Per-row intraday thresholds & instrument capability derived from eff_part_prefix!
        p_flat_list = eff_part_prefix.reshape(-1).detach().cpu().tolist()
        intra_starts_np = np.empty((len(p_flat_list),), dtype=np.int64)
        inst_intra_ok_np = np.zeros((len(p_flat_list),), dtype=np.bool_)
        for i_r, pid_r in enumerate(p_flat_list):
            iv = int(pid_r)
            if iv == INACTIVE_FM8_PARTITION_ID:
                intra_starts_np[i_r] = INT64_MAX
                inst_intra_ok_np[i_r] = False
            else:
                r_mkt, r_inst = decode_fm8_partition_id(iv)
                intra_starts_np[i_r] = MARKET_INTRADAY_START_TS_NS[r_mkt]
                inst_intra_ok_np[i_r] = _instrument_supports_intraday(r_inst)
        intra_start_prefix = torch.from_numpy(intra_starts_np).to(device=dev).view(prefix_shape)
        inst_intra_ok_prefix = torch.from_numpy(inst_intra_ok_np).to(device=dev).view(prefix_shape)

        # Explicit 4-invariant physics target heads
        preds = self.predict_physics_heads(z_pred)
        pt = physics_targets if physics_targets is not None else MarketPhysicsTargets()

        rmt_mask = self._resolve_head_active_mask(
            base_horizon_presence=presence_h,
            head_presence_flags=pt.rmt_presence_flags,
            context_ts_prefix=ctx_ts_prefix,
            valid_mask_prefix=vm_prefix,
            force_pre_intraday_absent=False,
            intraday_start_ts_prefix=intra_start_prefix,
            inst_intraday_ok_prefix=inst_intra_ok_prefix,
            head_name="delta_rmt_top_k",
        )
        vol_mask = self._resolve_head_active_mask(
            base_horizon_presence=presence_h,
            head_presence_flags=pt.vol_presence_flags,
            context_ts_prefix=ctx_ts_prefix,
            valid_mask_prefix=vm_prefix,
            force_pre_intraday_absent=False,
            intraday_start_ts_prefix=intra_start_prefix,
            inst_intraday_ok_prefix=inst_intra_ok_prefix,
            head_name="rv_jv_vrp_state",
        )
        flow_mask = self._resolve_head_active_mask(
            base_horizon_presence=presence_h,
            head_presence_flags=pt.flow_presence_flags,
            context_ts_prefix=ctx_ts_prefix,
            valid_mask_prefix=vm_prefix,
            force_pre_intraday_absent=bool(self.config.require_post1992_for_ofi_vpin),
            intraday_start_ts_prefix=intra_start_prefix,
            inst_intraday_ok_prefix=inst_intra_ok_prefix,
            head_name="ofi_vpin_amihud_state",
        )
        tail_mask = self._resolve_head_active_mask(
            base_horizon_presence=presence_h,
            head_presence_flags=pt.tail_presence_flags,
            context_ts_prefix=ctx_ts_prefix,
            valid_mask_prefix=vm_prefix,
            force_pre_intraday_absent=False,
            intraday_start_ts_prefix=intra_start_prefix,
            inst_intraday_ok_prefix=inst_intra_ok_prefix,
            head_name="tail_shape_state",
        )

        rmt_loss, n_rmt = self._masked_huber_fp64(
            preds.delta_rmt_top_k,
            pt.delta_rmt_top_k,
            rmt_mask,
            beta=self.config.huber_beta,
            name="delta_rmt_top_k",
            fm8_partition_ids=fm8_pred_parts,
        )
        vol_loss, n_vol = self._masked_huber_fp64(
            preds.rv_jv_vrp_state,
            pt.rv_jv_vrp_state,
            vol_mask,
            beta=self.config.huber_beta,
            name="rv_jv_vrp_state",
            fm8_partition_ids=fm8_pred_parts,
        )
        flow_loss, n_flow = self._masked_huber_fp64(
            preds.ofi_vpin_amihud_state,
            pt.ofi_vpin_amihud_state,
            flow_mask,
            beta=self.config.huber_beta,
            name="ofi_vpin_amihud_state",
            fm8_partition_ids=fm8_pred_parts,
        )
        tail_loss, n_tail = self._masked_huber_fp64(
            preds.tail_shape_state,
            pt.tail_shape_state,
            tail_mask,
            beta=self.config.huber_beta,
            name="tail_shape_state",
            fm8_partition_ids=fm8_pred_parts,
        )

        cfg = self.config
        total_loss = (
            float(cfg.lambda_invariance) * latent_inv_loss
            + 0.5 * (vic_ctx.total_anticollapse_loss + vic_pred.total_anticollapse_loss)
            + float(cfg.lambda_sigreg) * sigreg_loss
            + float(cfg.lambda_physics_rmt) * rmt_loss
            + float(cfg.lambda_physics_vol) * vol_loss
            + float(cfg.lambda_physics_flow) * flow_loss
            + float(cfg.lambda_physics_tail) * tail_loss
        )
        if not bool(torch.isfinite(total_loss).item()):
            raise ValueError("NON-FINITE total_loss produced by MarketPhysicsJEPA")

        return MarketPhysicsJEPALossOutput(
            total_loss=total_loss,
            latent_invariance_loss=latent_inv_loss,
            vicreg_context=vic_ctx,
            vicreg_predicted=vic_pred,
            sigreg_loss=sigreg_loss,
            physics_rmt_loss=rmt_loss,
            physics_vol_loss=vol_loss,
            physics_flow_loss=flow_loss,
            physics_tail_loss=tail_loss,
            z_context=z_ctx,
            z_predicted=z_pred,
            z_target_detached=z_tgt,
            physics_predictions=preds,
            horizon_presence_flags=presence_h,
            head_active_counts={
                "delta_rmt_top_k": n_rmt,
                "rv_jv_vrp_state": n_vol,
                "ofi_vpin_amihud_state": n_flow,
                "tail_shape_state": n_tail,
            },
            horizon_codes=h_codes,
            enabled=True,
        )


# ---------------------------------------------------------------------------
# Clocked, Era-Masked Market-Physics Target Producers (All 4 Heads, FP64)
# ---------------------------------------------------------------------------


def _rmt_spectral_summary_fp64(
    returns_2d: np.ndarray,
    *,
    top_k: int,
    method: str,
    eig_floor: float,
) -> tuple[float, float, float, float]:
    """Compute RMT spectral invariants via locked Tier A Wishart ``df_eff = T - 1`` denoiser."""
    res = rmt_mp_denoise_causal_fp64(
        returns_2d,
        method=method,
        eig_floor=eig_floor,
    )
    if res.n_active_assets < 1:
        return 0.0, 0.0, 0.0, 0.0
    eigs = np.asarray(res.denoised_eigenvalues, dtype=np.float64)
    eigs_pos = np.maximum(eigs[: res.n_active_assets], 0.0)
    tr = float(np.sum(eigs_pos))
    if tr <= 0.0 or not math.isfinite(tr):
        return 0.0, 0.0, 0.0, 0.0
    k_eff = min(max(int(top_k), 1), int(eigs_pos.size))
    ar_top_k = float(np.sum(eigs_pos[:k_eff])) / tr
    lam_max_ratio = float(eigs_pos[0]) / tr
    mp_outlier_frac = float(res.n_signal_factors) / float(res.n_active_assets)
    p_eig = eigs_pos / tr
    p_nz = p_eig[p_eig > 0.0]
    ent = float(-np.sum(p_nz * np.log(p_nz))) if p_nz.size > 0 else 0.0
    eff_rank_ratio = math.exp(ent) / float(res.n_active_assets)
    return ar_top_k, lam_max_ratio, mp_outlier_frac, eff_rank_ratio


def produce_rmt_absorption_shift_target_fp64(
    context_returns: np.ndarray,
    target_returns: np.ndarray,
    *,
    top_k: int = 3,
    method: str = "rie",
    eig_floor: float = 1e-10,
) -> np.ndarray:
    """Produce 4-D ``delta_rmt_top_k`` target via locked Tier A ``rmt_mp_denoise_causal_fp64``.

    Uses Tier A's exact centered Wishart aspect ratio ``q_ratio = N_active / (T_w - 1)`` to emit:
      0. ``delta_ar_top_k``: Top-k Absorption Ratio shift (``AR_k(tgt) - AR_k(ctx)``)
      1. ``delta_lambda_max_ratio``: Leading market-mode variance share shift
      2. ``delta_mp_outlier_frac``: Above-Marchenko-Pastur factor fraction shift
      3. ``delta_eff_rank_ratio``: Spectral effective-rank diversification shift
    """
    ctx = np.asarray(context_returns, dtype=np.float64)
    tgt = np.asarray(target_returns, dtype=np.float64)
    if ctx.ndim != 2 or tgt.ndim != 2:
        raise ValueError(
            f"context_returns and target_returns must be 2-D [T, N], got {ctx.shape}, {tgt.shape}"
        )
    if ctx.shape[1] != tgt.shape[1] or ctx.shape[1] < 2:
        raise ValueError(
            f"context_returns and target_returns must share N >= 2 assets, got "
            f"{ctx.shape[1]} vs {tgt.shape[1]}"
        )
    if not np.isfinite(ctx).all() or not np.isfinite(tgt).all():
        raise ValueError("NON-FINITE returns passed to produce_rmt_absorption_shift_target_fp64")

    c_ar, c_lmax, c_mp, c_erank = _rmt_spectral_summary_fp64(
        ctx, top_k=top_k, method=method, eig_floor=eig_floor
    )
    t_ar, t_lmax, t_mp, t_erank = _rmt_spectral_summary_fp64(
        tgt, top_k=top_k, method=method, eig_floor=eig_floor
    )
    return np.array(
        [t_ar - c_ar, t_lmax - c_lmax, t_mp - c_mp, t_erank - c_erank],
        dtype=np.float64,
    )


def produce_vol_jump_vrp_target_fp64(
    context_returns: np.ndarray,
    target_returns: np.ndarray,
    *,
    context_implied_var: np.ndarray | float | None = None,
    target_implied_var: np.ndarray | float | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Produce 4-D ``rv_jv_vrp_state`` target: RV shift, BNS jump share, VRP/BV shift, vol-of-vol.

    Returns FP64 array ``[delta_log_rv, jump_var_share_tgt, delta_vrp_or_bv, vol_of_vol_shift]``.
    """

    def _coerce_strict_fp64_ret(raw: Any, label: str) -> np.ndarray:
        if isinstance(raw, np.ma.MaskedArray):
            raise TypeError(f"{label} must not be a numpy.ma.MaskedArray")
        if isinstance(raw, np.ndarray):
            if type(raw) is not np.ndarray:
                raise TypeError(
                    f"{label} must be exact numpy.ndarray (subclasses rejected), "
                    f"got {type(raw).__name__}"
                )
            if raw.dtype.kind in ("m", "M", "b", "c", "O", "U", "S", "V", "u"):
                raise TypeError(f"{label} has forbidden dtype {raw.dtype}")
            if raw.dtype.kind == "f" and raw.dtype not in (
                np.dtype(np.float32),
                np.dtype(np.float64),
            ):
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} rejects dtype {raw.dtype}"
                )
            return np.asarray(raw, dtype=np.float64)
        if type(raw) in (list, tuple):
            return np.asarray(raw, dtype=np.float64)
        if isinstance(raw, (int, float, np.floating, np.signedinteger)) and not isinstance(
            raw, (bool, np.bool_, np.timedelta64, np.datetime64)
        ):
            if isinstance(raw, np.floating) and raw.dtype not in (
                np.dtype(np.float32),
                np.dtype(np.float64),
            ):
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} rejects dtype {raw.dtype}"
                )
            return np.asarray(raw, dtype=np.float64)
        raise TypeError(f"{label} must be exact numpy.ndarray, got {type(raw).__name__}")

    if (context_implied_var is None) != (target_implied_var is None):
        raise ValueError(
            "context_implied_var and target_implied_var must either both be provided or "
            "both be None"
        )
    ctx = _coerce_strict_fp64_ret(context_returns, "context_returns")
    tgt = _coerce_strict_fp64_ret(target_returns, "target_returns")
    if ctx.ndim not in (1, 2) or tgt.ndim not in (1, 2) or ctx.ndim != tgt.ndim:
        raise ValueError("context_returns and target_returns must both be 1-D or 2-D")
    if ctx.shape[0] < 2 or tgt.shape[0] < 2:
        raise ValueError("context_returns and target_returns require T >= 2 bars for BNS bipower")
    if not np.isfinite(ctx).all() or not np.isfinite(tgt).all():
        raise ValueError("NON-FINITE returns passed to produce_vol_jump_vrp_target_fp64")

    # Dyadic joint prescaling eliminates 1e200 squaring overflow AND 1e-20 eps swamping (P1-8)!
    mx_ctx = float(np.max(np.abs(ctx)))
    mx_tgt = float(np.max(np.abs(tgt)))
    mx_joint = max(mx_ctx, mx_tgt)
    bv_scale = 0.5 * math.pi
    if mx_joint == 0.0:
        rv_ctx_s = rv_tgt_s = bv_ctx_s = bv_tgt_s = 0.0
        sd_abs_ctx_s = sd_abs_tgt_s = 0.0
        j_exp = 0
        eps_var_s = float(eps)
        eps_sd_s = float(eps)
    else:
        _, j_exp = math.frexp(mx_joint)
        ctx_s = np.ldexp(ctx, -j_exp)
        tgt_s = np.ldexp(tgt, -j_exp)
        rv_ctx_s = math.fsum((ctx_s * ctx_s).reshape(-1).tolist()) / float(ctx_s.size)
        rv_tgt_s = math.fsum((tgt_s * tgt_s).reshape(-1).tolist()) / float(tgt_s.size)
        abs_ctx_s = np.abs(ctx_s)
        abs_tgt_s = np.abs(tgt_s)
        bv_ctx_s = (
            bv_scale
            * math.fsum((abs_ctx_s[1:] * abs_ctx_s[:-1]).reshape(-1).tolist())
            / float(abs_ctx_s[1:].size)
        )
        bv_tgt_s = (
            bv_scale
            * math.fsum((abs_tgt_s[1:] * abs_tgt_s[:-1]).reshape(-1).tolist())
            / float(abs_tgt_s[1:].size)
        )
        # Scale-relative stabilization in normalized space (matches `eps` at unit scale; invariant
        # under extreme rescaling across 1e-150..1e300!).
        eps_var_s = float(eps) if mx_joint >= 1e-4 else float(eps) * 1.0
        eps_sd_s = float(eps)
        ac_flat = abs_ctx_s.reshape(-1)
        at_flat = abs_tgt_s.reshape(-1)
        ac_d = ac_flat - math.fsum(ac_flat.tolist()) / float(ac_flat.size)
        at_d = at_flat - math.fsum(at_flat.tolist()) / float(at_flat.size)
        sd_abs_ctx_s = math.sqrt(
            math.fsum((ac_d * ac_d).tolist()) / float(max(ac_flat.size - 1, 1))
        )
        sd_abs_tgt_s = math.sqrt(
            math.fsum((at_d * at_d).tolist()) / float(max(at_flat.size - 1, 1))
        )

    delta_log_rv = 0.5 * (math.log(rv_tgt_s + eps_var_s) - math.log(rv_ctx_s + eps_var_s))
    jump_var_share_tgt = max(0.0, rv_tgt_s - bv_tgt_s) / max(rv_tgt_s, eps_var_s)

    if context_implied_var is not None and target_implied_var is not None:
        iv_ctx_arr = _coerce_strict_fp64_ret(context_implied_var, "context_implied_var")
        iv_tgt_arr = _coerce_strict_fp64_ret(target_implied_var, "target_implied_var")
        if iv_ctx_arr.size < 1 or iv_tgt_arr.size < 1:
            raise ValueError("implied variance arrays must be non-empty")
        if iv_ctx_arr.ndim >= 1 and iv_ctx_arr.shape[0] != ctx.shape[0]:
            raise ValueError(
                f"context_implied_var time length mismatch: {iv_ctx_arr.shape} vs {ctx.shape}"
            )
        if iv_tgt_arr.ndim >= 1 and iv_tgt_arr.shape[0] != tgt.shape[0]:
            raise ValueError(
                f"target_implied_var time length mismatch: {iv_tgt_arr.shape} vs {tgt.shape}"
            )
        if not np.isfinite(iv_ctx_arr).all() or not np.isfinite(iv_tgt_arr).all():
            raise ValueError(
                "NON-FINITE implied variance passed to produce_vol_jump_vrp_target_fp64"
            )
        iv_ctx_m = math.fsum(iv_ctx_arr.reshape(-1).tolist()) / float(iv_ctx_arr.size)
        iv_tgt_m = math.fsum(iv_tgt_arr.reshape(-1).tolist()) / float(iv_tgt_arr.size)
        rv_ctx_u = math.ldexp(rv_ctx_s, 2 * j_exp) if mx_joint > 0.0 else 0.0
        rv_tgt_u = math.ldexp(rv_tgt_s, 2 * j_exp) if mx_joint > 0.0 else 0.0
        delta_vrp = math.fsum([iv_tgt_m, -rv_tgt_u, -iv_ctx_m, rv_ctx_u])
    else:
        delta_vrp = 0.5 * (math.log(bv_tgt_s + eps_var_s) - math.log(bv_ctx_s + eps_var_s))

    vol_of_vol_shift = math.log((sd_abs_tgt_s + eps_sd_s) / (sd_abs_ctx_s + eps_sd_s))
    out = np.array(
        [delta_log_rv, jump_var_share_tgt, delta_vrp, vol_of_vol_shift],
        dtype=np.float64,
    )
    if not np.isfinite(out).all():
        raise ValueError("NON-FINITE output produced in produce_vol_jump_vrp_target_fp64")
    return out


def produce_orderflow_liquidity_target_fp64(
    *,
    context_max_avail_ts_ns: int,
    target_start_ts_ns: int,
    target_end_ts_ns: int,
    buy_volume: np.ndarray | None = None,
    sell_volume: np.ndarray | None = None,
    abs_returns: np.ndarray | None = None,
    dollar_volume: np.ndarray | None = None,
    quoted_spread: np.ndarray | None = None,
    market_id: MarketId = MarketId.US_EQ,
    instrument_type: InstrumentType | None = None,
    data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
    intraday_era_start_ts_ns: int | None = None,
    eps: float = 1e-12,
) -> tuple[np.ndarray, int]:
    """Produce 4-D ``ofi_vpin_amihud_state`` target with market & instrument ``[ERA_ABSENT]``.

    Enforces canonical intraday modality inception (US 1992+, CN 2006+, Crypto 2017+) AND
    instrument-level modality rules (``CRSP_PORTFOLIO_1926`` is strictly ``ERA_ABSENT`` in all
    eras, ``P1-B2-1``).
    """
    if type(market_id) is not MarketId:
        raise TypeError(f"market_id must be canonical MarketId, got {type(market_id).__name__}")
    if instrument_type is not None and type(instrument_type) is not InstrumentType:
        raise TypeError(
            "instrument_type must be canonical InstrumentType, got "
            f"{type(instrument_type).__name__}"
        )
    validate_temporal_separation(
        context_max_avail_ts_ns,
        target_start_ts_ns,
        target_end_ts_ns=target_end_ts_ns,
        data_mode=data_mode,
    )
    if instrument_type is not None and not _instrument_supports_intraday(instrument_type):
        return np.zeros(4, dtype=np.float64), ERA_ABSENT
    eff_intra_start = (
        MARKET_INTRADAY_START_TS_NS[market_id]
        if intraday_era_start_ts_ns is None
        else int(intraday_era_start_ts_ns)
    )
    if int(context_max_avail_ts_ns) < eff_intra_start or int(target_start_ts_ns) < eff_intra_start:
        return np.zeros(4, dtype=np.float64), ERA_ABSENT

    if buy_volume is None or sell_volume is None or abs_returns is None or dollar_volume is None:
        return np.zeros(4, dtype=np.float64), ERA_ABSENT

    bv = np.asarray(buy_volume, dtype=np.float64)
    sv = np.asarray(sell_volume, dtype=np.float64)
    ar = np.asarray(abs_returns, dtype=np.float64)
    dv = np.asarray(dollar_volume, dtype=np.float64)
    if not (bv.shape == sv.shape == ar.shape == dv.shape) or bv.size < 1:
        raise ValueError("Microstructure arrays must be non-empty with identical shapes")
    if (
        not np.isfinite(bv).all()
        or not np.isfinite(sv).all()
        or not np.isfinite(ar).all()
        or not np.isfinite(dv).all()
    ):
        raise ValueError("NON-FINITE microstructure inputs in orderflow target producer")
    if bool(np.any(bv < 0.0) or np.any(sv < 0.0) or np.any(ar < 0.0) or np.any(dv < 0.0)):
        raise ValueError("Volumes and absolute returns must be non-negative")

    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite > 0, got {eps!r}")

    # P2-B2-New2: Prescale volumes globally (OFI) and elementwise (VPIN) so extreme magnitudes
    # like buy=1.5e308, sell=0.5e308 NEVER overflow bv + sv and yield exact OFI=0.5, VPIN=0.5!
    v_glob_max = max(float(np.max(bv)), float(np.max(sv)), 1.0)
    bv_g = bv / v_glob_max
    sv_g = sv / v_glob_max
    num_ofi = math.fsum((bv_g - sv_g).reshape(-1).tolist())
    den_ofi = math.fsum((bv_g + sv_g).reshape(-1).tolist())
    ofi_imbalance = num_ofi / max(den_ofi, eps_f / v_glob_max)

    v_elem_max = np.maximum(np.maximum(bv, sv), 1.0)
    bv_e = bv / v_elem_max
    sv_e = sv / v_elem_max
    vpin_toxicity = float(
        np.mean(np.abs(bv_e - sv_e) / np.maximum(bv_e + sv_e, eps_f / v_elem_max))
    )

    with np.errstate(over="ignore", invalid="ignore"):
        amihud_terms = ar / np.maximum(dv, eps_f)
    if not np.isfinite(amihud_terms).all():
        raise ValueError("NON-FINITE Amihud ratio in produce_orderflow_liquidity_target_fp64")
    a_max = float(np.max(amihud_terms))
    if a_max > 0.0:
        a_mean_s = float(np.mean(amihud_terms / a_max))
        log_amihud = (
            math.log1p(a_max * a_mean_s)
            if a_max < 1e150
            else (math.log(a_max) + math.log(max(a_mean_s, 1e-300)))
        )
    else:
        log_amihud = 0.0

    if quoted_spread is not None:
        qs = np.asarray(quoted_spread, dtype=np.float64)
        if qs.shape != bv.shape or not np.isfinite(qs).all() or bool(np.any(qs < 0.0)):
            raise ValueError("quoted_spread must be finite non-negative with matching shape")
        q_max = float(np.max(qs))
        if q_max > 0.0:
            q_mean_s = float(np.mean(qs / q_max))
            log_spread = (
                math.log1p(q_max * q_mean_s)
                if q_max < 1e150
                else (math.log(q_max) + math.log(max(q_mean_s, 1e-300)))
            )
        else:
            log_spread = 0.0
    else:
        log_spread = 0.0

    out = np.array([ofi_imbalance, vpin_toxicity, log_amihud, log_spread], dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("NON-FINITE output produced in produce_orderflow_liquidity_target_fp64")
    return out, int(EraTag.FRESH)


def produce_tail_shape_target_fp64(
    target_returns: np.ndarray,
    *,
    ruin_threshold: float = -0.20,
    eps: float = 1e-6,
) -> np.ndarray:
    """Produce 4-D ``tail_shape_state`` target from empirical canonical 19Q + ``p_ruin``."""
    arr = np.asarray(target_returns, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"target_returns must have >= 2 elements, got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError("NON-FINITE returns passed to produce_tail_shape_target_fp64")
    q19 = np.quantile(arr, CANONICAL_19Q_TAUS)
    p_ruin = float(np.mean(arr <= float(ruin_threshold)))
    summary_t = summarize_tail_shape_from_19q_fp64(
        torch.from_numpy(q19).unsqueeze(0),
        torch.tensor([p_ruin], dtype=torch.float64),
        eps=eps,
    )
    out = summary_t.squeeze(0).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("NON-FINITE output produced in produce_tail_shape_target_fp64")
    return out


def _canonical_horizon_bar_count(
    horizon_id: HorizonId,
    *,
    market_id: MarketId,
    bar_frequency: str,
) -> int | None:
    """Return exact canonical bar count for ``(horizon_id, market_id, bar_frequency)``.

    Returns ``None`` if the horizon is strictly finer than ``bar_frequency`` (structurally
    unavailable on that panel frequency — e.g. intraday ``H_1M`` on a ``"1d"`` daily panel!).
    """
    hdef = HORIZON_DEFINITIONS[horizon_id]
    if bar_frequency == "1d":
        if hdef.is_intraday:
            return None
        if market_id == MarketId.CRYPTO_24X7:
            return max(int(hdef.crypto_days), int(hdef.civil_days or 0), 1)
        if horizon_id == HorizonId.H_7D:
            return 5
        return max(int(hdef.equity_sessions), 1)

    bar_min = _BAR_FREQ_MINUTES.get(bar_frequency)
    if bar_min is None:
        raise ValueError(
            f"Unsupported bar_frequency={bar_frequency!r}; expected '1d' or "
            f"{sorted(_BAR_FREQ_MINUTES.keys())}"
        )
    if hdef.is_intraday and hdef.active_minutes is not None:
        if hdef.active_minutes < bar_min or (hdef.active_minutes % bar_min) != 0:
            return None
        return int(hdef.active_minutes // bar_min)
    mins_per_day = (
        1440 if market_id == MarketId.CRYPTO_24X7 else (390 if market_id == MarketId.US_EQ else 240)
    )
    if mins_per_day % bar_min != 0:
        raise ValueError(
            f"bar_frequency={bar_frequency!r} does not evenly divide {market_id.name} session "
            f"({mins_per_day} min)"
        )
    bars_per_day = mins_per_day // bar_min
    days = (
        max(int(hdef.crypto_days), int(hdef.civil_days or 0), 1)
        if market_id == MarketId.CRYPTO_24X7
        else (5 if horizon_id == HorizonId.H_7D else max(int(hdef.equity_sessions), 1))
    )
    return int(days * bars_per_day)


def _bar_local_session_date(ts_ns: int, market_id: MarketId) -> dt.date:
    """Map UTC ns bar clock to its canonical exchange session civil date."""
    sec, rem = divmod(int(ts_ns), 1_000_000_000)
    utc_dt = dt.datetime(1970, 1, 1, tzinfo=dt.UTC) + dt.timedelta(
        seconds=sec, microseconds=rem // 1_000
    )
    if market_id == MarketId.US_EQ:
        return utc_dt.astimezone(_TZ_NY).date()
    if market_id == MarketId.CN_A:
        return utc_dt.astimezone(_TZ_SHANGHAI).date()
    return utc_dt.date()


def _validate_daily_panel_sessions_and_epochs(
    ts_arr: np.ndarray,
    *,
    market_id: MarketId,
    contributing_indices: set[int],
    close_required_indices: set[int] | None = None,
) -> tuple[np.ndarray, tuple[dt.date, ...] | None, Mapping[dt.date, int] | None, np.ndarray | None]:
    """Validate daily bar clocks against real exchange calendars (1926+ XNYS / 1990-12-19+ XSHG).

    Rejects weekends, pre-1970 & post-1970 holidays (including Thanksgiving 1969-11-27), dates
    beyond verified calendar coverage, AND premature timestamps before the exchange close on every
    close-return bar (``P1-B2-1``).
    """
    epoch_days = np.empty(ts_arr.size, dtype=np.int64)
    cal_closes: np.ndarray | None = None
    cal_dates: tuple[dt.date, ...] | None = None
    date_to_idx: Mapping[dt.date, int] | None = None
    cal_ord_days: np.ndarray | None = None
    cal_min: dt.date | None = None
    cal_max: dt.date | None = None
    if market_id in (MarketId.US_EQ, MarketId.CN_A):
        cal_code = "XNYS" if market_id == MarketId.US_EQ else "XSHG"
        _, cal_closes, _, _, cal_dates, date_to_idx, cal_ord_days = (
            _load_exchange_session_schedule_ns(cal_code)
        )
        cal_min = cal_dates[0]
        cal_max = cal_dates[-1]

    req_close = contributing_indices if close_required_indices is None else close_required_indices
    for idx in range(int(ts_arr.size)):
        ts_i = int(ts_arr[idx])
        d = _bar_local_session_date(ts_i, market_id)
        epoch_days[idx] = d.toordinal()
        if idx in contributing_indices:
            if (idx - 1) in contributing_indices and epoch_days[idx] <= epoch_days[idx - 1]:
                raise ValueError(
                    f"NON_SESSION_BAR_TIMESTAMP: {market_id.name} daily bars [{idx - 1}, {idx}] "
                    f"share or reverse local session date {d.isoformat()}"
                )
            if market_id in (MarketId.US_EQ, MarketId.CN_A):
                if d.weekday() >= 5:
                    raise ValueError(
                        f"NON_SESSION_BAR_TIMESTAMP: {market_id.name} daily bar[{idx}] falls on "
                        f"weekend {d.isoformat()}"
                    )
                if cal_min is not None and d < cal_min:
                    raise ValueError(
                        f"PRE_INCEPTION_EXCHANGE_BAR_TIMESTAMP: {market_id.name} daily bar[{idx}] "
                        f"date {d.isoformat()} precedes verified exchange inception "
                        f"{cal_min.isoformat()}"
                    )
                if cal_max is not None and d > cal_max:
                    raise ValueError(
                        f"UNVERIFIED_CALENDAR_DATE: {market_id.name} daily bar[{idx}] date "
                        f"{d.isoformat()} exceeds verified calendar coverage {cal_max.isoformat()}"
                    )
                if date_to_idx is not None and cal_closes is not None:
                    s_idx = date_to_idx.get(d)
                    if s_idx is None:
                        raise ValueError(
                            f"NON_SESSION_BAR_TIMESTAMP: {market_id.name} daily bar[{idx}] falls "
                            f"on exchange holiday {d.isoformat()}"
                        )
                    if idx in req_close and ts_i < int(cal_closes[s_idx]):
                        raise ValueError(
                            f"PREMATURE_DAILY_CLOSE_TIMESTAMP: {market_id.name} daily bar[{idx}] "
                            f"ts={ts_i} precedes exchange close {int(cal_closes[s_idx])} for "
                            f"{d.isoformat()}"
                        )
            else:
                # Pass 7A P2.4: Reject pre-inception contributing CRYPTO_24X7 bars (< 2014-01-01Z)!
                crypto_inc_ns = int(MARKET_INCEPTION_TS_NS[MarketId.CRYPTO_24X7])
                if ts_i < crypto_inc_ns:
                    raise ValueError(
                        f"PRE_INCEPTION_EXCHANGE_BAR_TIMESTAMP: CRYPTO_24X7 daily bar[{idx}] "
                        f"ts={ts_i} ({d.isoformat()}) precedes verified market inception "
                        f"{crypto_inc_ns}"
                    )
    return epoch_days, cal_dates, date_to_idx, cal_ord_days


def _check_dtype_finite(vec: np.ndarray, dtype: torch.dtype, name: str) -> None:
    """Validate values are finite IN THE REQUESTED OUTPUT DTYPE before assigning FRESH!"""
    np_dt = np.float32 if dtype == torch.float32 else np.float64
    with np.errstate(over="ignore", invalid="ignore"):
        casted = np.asarray(vec, dtype=np_dt)
    if not np.isfinite(casted).all():
        raise ValueError(
            f"NON-FINITE {name} target in requested output dtype {dtype} "
            f"(overflow or NaN on cast from FP64)"
        )


def _peek_array_meta(arr: Any) -> tuple[tuple[int, ...], np.dtype[Any]]:
    """Inspect array-like shape & dtype without copying data or stripping lazy/subclass wrappers."""
    if hasattr(arr, "shape") and hasattr(arr, "dtype"):
        return tuple(int(s) for s in arr.shape), np.dtype(arr.dtype)
    view = np.asanyarray(arr)
    return tuple(int(s) for s in view.shape), np.dtype(view.dtype)


@dataclass(frozen=True)
class _PreflightedPanelRequest:
    """Validated, Mode-A-sealed panel metadata ready for lazy slice computation (Pass 7A P0.4)."""

    ts_arr: np.ndarray
    panel_returns: Any
    cols_sel: np.ndarray | None
    ctx_idx_list: list[int]
    context_window: int
    market_id: MarketId
    instrument_type: InstrumentType
    inst_intra_ok: bool
    h_len: int
    intraday_tuple: tuple[bool, ...]
    resolved_endpoints: list[list[tuple[int, int, int, int, bool] | None]]
    eff_mode: DataMode
    dtype: torch.dtype
    panel_open_prices: Any | None
    panel_open_to_open_returns: Any | None
    buy_volume: Any | None
    sell_volume: Any | None
    dollar_volume: Any | None
    quoted_spread: Any | None
    iv_raw: Any | None
    iv_avail_arr: np.ndarray | None
    iv_needs_col_slice: bool
    rmt_top_k: int
    rmt_method: str
    ruin_threshold: float


def _is_non_buffer_int_container(obj: Any) -> bool:
    return isinstance(obj, (Sequence, deque)) and not isinstance(
        obj, (str, bytes, bytearray, memoryview, range, array.array)
    )


def _check_signed_int_seq_elems_jepa(obj: Any, name: str, _seen: set[int] | None = None) -> None:
    """Recursively reject bool, timedelta/datetime, unsigned, float, and overflowing int elems."""
    if _is_non_buffer_int_container(obj):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic self-referential sequence")
        seen.add(oid)
        try:
            for item in obj:
                if _is_non_buffer_int_container(item):
                    _check_signed_int_seq_elems_jepa(item, name, seen)
                elif isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64)):
                    raise TypeError(
                        f"{name} must have signed integer dtype (rejecting {type(item).__name__})"
                    )
                elif isinstance(item, np.unsignedinteger):
                    raise TypeError(
                        f"{name} must have signed integer dtype "
                        f"(rejecting unsigned {type(item).__name__} wraparound)"
                    )
                elif isinstance(item, (int, np.signedinteger)):
                    iv = int(item)
                    if iv < -(1 << 63) or iv >= (1 << 63):
                        raise OverflowError(f"{name} value {iv} exceeds signed int64 bounds")
                else:
                    raise TypeError(
                        f"{name} must contain signed integers (not {type(item).__name__}), "
                        f"got {item!r}"
                    )
        finally:
            seen.remove(oid)


def _as_strict_signed_int64_1d(values: Any, name: str) -> np.ndarray:
    """Convert ``values`` to 1-D signed ``int64`` rejecting bool/unsigned/float/object/NaT/mask."""
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(
            f"{name} cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
        )
    if not isinstance(values, np.ndarray):
        _check_signed_int_seq_elems_jepa(values, name)
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind in ("m", "M"):
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting bool/timedelta/datetime {raw.dtype})"
        )
    if np.issubdtype(raw.dtype, np.unsignedinteger):
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting unsigned {raw.dtype} wraparound)"
        )
    if raw.dtype.kind != "i":
        raise TypeError(f"{name} must have signed integer dtype, got {raw.dtype}")
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1-D signed integer array, got shape {raw.shape}")
    return raw.astype(np.int64, copy=False)


def _preflight_panel_request(
    *,
    panel_ts_ns: np.ndarray,
    panel_returns: Any,
    context_indices: Sequence[int],
    context_window: int,
    market_id: MarketId,
    instrument_type: InstrumentType,
    asset_fm8_partition_ids: np.ndarray | Sequence[int] | None = None,
    bar_frequency: Literal["1m", "5m", "15m", "30m", "1h", "4h", "1d"] = "1d",
    panel_open_ts_ns: np.ndarray | None = None,
    panel_open_prices: Any | None = None,
    panel_open_to_open_returns: Any | None = None,
    horizon_bars: Sequence[int] | None = None,
    horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
    buy_volume: Any | None = None,
    sell_volume: Any | None = None,
    dollar_volume: Any | None = None,
    quoted_spread: Any | None = None,
    implied_var: Any | None = None,
    implied_var_avail_ts_ns: np.ndarray | None = None,
    rmt_top_k: int = 3,
    rmt_method: str = "rie",
    ruin_threshold: float = -0.20,
    data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
    dtype: torch.dtype = torch.float64,
    _asset_col_indices: np.ndarray | None = None,
) -> _PreflightedPanelRequest:
    """Validate ALL clocks, exchange calendars & Mode A seals BEFORE reading ANY data slice."""
    if dtype not in (torch.float32, torch.float64):
        raise TypeError(f"dtype must be torch.float32 or torch.float64, got {dtype}")
    expected_part_id = encode_fm8_partition_id(market_id, instrument_type)
    if bar_frequency != "1d" and bar_frequency not in _BAR_FREQ_MINUTES:
        raise ValueError(f"Unsupported bar_frequency={bar_frequency!r}")
    eff_mode = _normalize_data_mode(data_mode)

    ts_arr = _as_strict_signed_int64_1d(panel_ts_ns, "panel_ts_ns")
    if ts_arr.size < 4:
        raise ValueError(f"panel_ts_ns must be 1-D with len >= 4, got shape {ts_arr.shape}")
    if bool(np.any(ts_arr == INT64_MIN)) or bool(np.any(ts_arr == PADDING_TS_NS)):
        raise ValueError("panel_ts_ns contains INT64_MIN or PADDING_TS_NS sentinel")
    if bool(np.any(ts_arr[1:] <= ts_arr[:-1])):
        raise ValueError("panel_ts_ns must be strictly increasing chronological timestamps")

    open_arr: np.ndarray | None = None
    if panel_open_ts_ns is not None:
        open_arr = _as_strict_signed_int64_1d(panel_open_ts_ns, "panel_open_ts_ns")
        if bar_frequency == "1d" and open_arr.size != ts_arr.size:
            raise ValueError(
                f"panel_open_ts_ns must be 1-D of len {ts_arr.size}, got shape {open_arr.shape}"
            )
        if bar_frequency != "1d" and open_arr.size < 2:
            raise ValueError(
                f"panel_open_ts_ns must have len >= 2 for intraday O2O, got shape {open_arr.shape}"
            )
        if bool(np.any(open_arr == INT64_MIN)) or bool(np.any(open_arr == PADDING_TS_NS)):
            raise ValueError("panel_open_ts_ns contains INT64_MIN or PADDING_TS_NS sentinel")
        if bool(np.any(open_arr[1:] <= open_arr[:-1])):
            raise ValueError("panel_open_ts_ns must be strictly increasing")
        if bar_frequency == "1d" and bool(np.any(open_arr >= ts_arr)):
            raise ValueError(
                "panel_open_ts_ns must be strictly increasing and strictly before panel_ts_ns"
            )

    # P0-B2-New2 / Pass 6A P0.7 / Pass 7A P0.4: Inspect metadata ONLY (zero np.asarray copy,
    # zero subclass stripping, zero row gather or FP64 conversion before ALL seals pass!)
    ret_shape, ret_dtype = _peek_array_meta(panel_returns)
    if len(ret_shape) != 2 or ret_shape[0] != ts_arr.size:
        raise ValueError(f"panel_returns must have shape ({ts_arr.size}, N>=2), got {ret_shape}")
    full_n_assets = int(ret_shape[1])
    cols_sel: np.ndarray | None = None
    if _asset_col_indices is not None:
        cols_sel = _as_strict_signed_int64_1d(_asset_col_indices, "_asset_col_indices")
        if cols_sel.size > 0 and (
            bool(np.any(cols_sel < 0)) or bool(np.any(cols_sel >= full_n_assets))
        ):
            raise ValueError(
                f"_asset_col_indices contains out-of-bounds index for {full_n_assets} assets"
            )
        if np.unique(cols_sel).size != cols_sel.size:
            raise ValueError("_asset_col_indices must contain unique column indices")
        n_assets = int(cols_sel.size)
    else:
        n_assets = full_n_assets
    if n_assets < 2:
        raise ValueError(f"panel_returns must have N>=2 assets in partition, got {n_assets}")
    if ret_dtype.kind in ("m", "M", "b") or not (
        np.issubdtype(ret_dtype, np.floating) or np.issubdtype(ret_dtype, np.integer)
    ):
        raise TypeError(f"panel_returns must be real numeric array, got {ret_dtype}")
    t_total = int(ret_shape[0])

    # New P1-B2-1: ALWAYS require explicit per-asset FM-8 partition IDs to verify homogeneity!
    if asset_fm8_partition_ids is None:
        raise ValueError(
            "FM8_ASSET_PARTITIONS_REQUIRED: asset_fm8_partition_ids is required to prove "
            "single-market FM-8 homogeneity (use produce_fm8_partitioned_physics_targets for "
            "multi-market panels)"
        )
    ap = _as_strict_signed_int64_1d(asset_fm8_partition_ids, "asset_fm8_partition_ids")
    if ap.size != n_assets:
        raise ValueError(
            f"asset_fm8_partition_ids must be 1-D signed integer array of len {n_assets}"
        )
    if bool(np.any(ap != expected_part_id)):
        raise ValueError(
            f"FM8_MIXED_PARTITION_REJECTED: panel contains assets outside partition "
            f"{expected_part_id} ({market_id.name}/{instrument_type.name}); use "
            "produce_fm8_partitioned_physics_targets for multi-market panels"
        )

    # Validate ALL optional auxiliary array shapes UP FRONT (zero-copy view — no eager cast!)
    exp_full_cols = full_n_assets if cols_sel is not None else n_assets
    aux_2d = (
        ("buy_volume", buy_volume, t_total),
        ("sell_volume", sell_volume, t_total),
        ("dollar_volume", dollar_volume, t_total),
        ("quoted_spread", quoted_spread, t_total),
        (
            "panel_open_prices",
            panel_open_prices,
            int(open_arr.size) if open_arr is not None else t_total,
        ),
        (
            "panel_open_to_open_returns",
            panel_open_to_open_returns,
            int(open_arr.size) if open_arr is not None else t_total,
        ),
    )
    for aux_name, aux_val, exp_t in aux_2d:
        if aux_val is not None:
            aux_shape, _ = _peek_array_meta(aux_val)
            if aux_shape != (exp_t, exp_full_cols):
                raise ValueError(
                    f"{aux_name} shape {aux_shape} != expected {(exp_t, exp_full_cols)}"
                )

    iv_avail_arr: np.ndarray | None = None
    if implied_var_avail_ts_ns is not None:
        iv_avail_arr = _as_strict_signed_int64_1d(
            implied_var_avail_ts_ns, "implied_var_avail_ts_ns"
        )
        if iv_avail_arr.size < 1:
            raise ValueError(
                f"implied_var_avail_ts_ns must be non-empty 1-D, got shape {iv_avail_arr.shape}"
            )
        if bool(np.any(iv_avail_arr == INT64_MIN)) or bool(np.any(iv_avail_arr == PADDING_TS_NS)):
            raise ValueError("implied_var_avail_ts_ns contains INT64_MIN or PADDING_TS_NS")
        if bool(np.any(iv_avail_arr[1:] <= iv_avail_arr[:-1])):
            raise ValueError("implied_var_avail_ts_ns must be strictly increasing")

    iv_raw: Any | None = None
    iv_needs_col_slice = False
    if implied_var is not None:
        iv_raw = implied_var
        iv_shape, _ = _peek_array_meta(implied_var)
        exp_iv_t = int(iv_avail_arr.size) if iv_avail_arr is not None else t_total
        if len(iv_shape) == 1:
            if iv_shape != (exp_iv_t,):
                raise ValueError(f"implied_var 1-D shape {iv_shape} != ({exp_iv_t},)")
        elif len(iv_shape) == 2:
            if cols_sel is not None and iv_shape == (exp_iv_t, full_n_assets):
                iv_needs_col_slice = True
            elif iv_shape == (exp_iv_t, n_assets):
                iv_needs_col_slice = False
            else:
                raise ValueError(f"implied_var 2-D shape {iv_shape} != {(exp_iv_t, exp_full_cols)}")
        else:
            raise ValueError(f"implied_var must be 1-D or 2-D, got ndim={len(iv_shape)}")

    if context_window < 3:
        raise ValueError(f"context_window must be >= 3 for Wishart RMT, got {context_window}")
    h_idx, intraday_tuple = _resolve_horizon_slots(horizon_slots, torch.device("cpu"))
    h_len = int(h_idx.numel())
    h_ids = [CANONICAL_12_HORIZONS[int(i)] for i in h_idx.tolist()]

    if len(context_indices) < 1:
        raise ValueError("context_indices must be non-empty")

    ctx_idx_list: list[int] = []
    for c_idx in context_indices:
        if isinstance(c_idx, bool) or not isinstance(c_idx, (int, np.integer)):
            raise TypeError(f"context index must be int, got {type(c_idx).__name__}")
        ci = int(c_idx)
        c_lo = ci - int(context_window) + 1
        if c_lo < 0 or ci >= t_total:
            raise ValueError(
                f"context_index {ci} out of bounds for window={context_window}, T={t_total}"
            )
        ctx_idx_list.append(ci)

    # P0-B2-New2: Seal ALL context bars under MODE_A_PRE2024 BEFORE reading/converting returns!
    if eff_mode == DataMode.MODE_A_PRE2024:
        for ci in ctx_idx_list:
            c_lo = ci - int(context_window) + 1
            for k in range(c_lo, ci + 1):
                if int(ts_arr[k]) >= SEAL_CUTOFF_TS_NS:
                    raise SealViolationError(
                        f"MODE_A_PRE2024 SEAL VIOLATION: context bar[{k}] ts={int(ts_arr[k])} "
                        f">= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                    )
                if (
                    bar_frequency == "1d"
                    and open_arr is not None
                    and int(open_arr[k]) >= SEAL_CUTOFF_TS_NS
                ):
                    raise SealViolationError(
                        f"MODE_A_PRE2024 SEAL VIOLATION: context open bar[{k}] "
                        f"ts={int(open_arr[k])} >= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                    )

    # Pre-validate bar frequency & resolve per-(sample, horizon) endpoints from authoritative clocks
    canonical_bars: list[int | None] = [
        _canonical_horizon_bar_count(hid, market_id=market_id, bar_frequency=bar_frequency)
        for hid in h_ids
    ]
    if horizon_bars is not None and len(horizon_bars) != h_len:
        raise ValueError(
            f"horizon_bars length ({len(horizon_bars)}) != resolved horizons ({h_len})"
        )

    bar_dates: list[dt.date] | None = None
    epoch_days: np.ndarray | None = None
    if bar_frequency == "1d":
        bar_dates = [_bar_local_session_date(int(ts_arr[k]), market_id) for k in range(t_total)]
        epoch_days = np.array([d.toordinal() for d in bar_dates], dtype=np.int64)

    # Load authoritative exchange schedule for US_EQ / CN_A (covers both daily & intraday checks!)
    ex_opens: np.ndarray | None = None
    ex_closes: np.ndarray | None = None
    ex_b_starts: np.ndarray | None = None
    ex_b_ends: np.ndarray | None = None
    ex_dates: tuple[dt.date, ...] | None = None
    ex_date_to_idx: Mapping[dt.date, int] | None = None
    ex_ord_days: np.ndarray | None = None
    if market_id in (MarketId.US_EQ, MarketId.CN_A):
        cal_code = "XNYS" if market_id == MarketId.US_EQ else "XSHG"
        (
            ex_opens,
            ex_closes,
            ex_b_starts,
            ex_b_ends,
            ex_dates,
            ex_date_to_idx,
            ex_ord_days,
        ) = _load_exchange_session_schedule_ns(cal_code)

    # Resolve exact (t_lo, t_hi, ts_s, ts_e, is_open_evidence) per (b_i, h_j)
    inst_intra_ok = _instrument_supports_intraday(instrument_type)
    resolved_endpoints: list[list[tuple[int, int, int, int, bool] | None]] = []
    contributing_bar_indices: set[int] = set()
    close_required_indices: set[int] = set()
    for ci in ctx_idx_list:
        for k in range(ci - int(context_window) + 1, ci + 1):
            contributing_bar_indices.add(k)
            close_required_indices.add(k)
        row_eps: list[tuple[int, int, int, int, bool] | None] = []
        for h_j, (hid, cb) in enumerate(zip(h_ids, canonical_bars, strict=True)):
            # Intraday horizon on daily-only instrument or coarser bar_frequency -> unavailable
            if cb is None or (intraday_tuple[h_j] and not inst_intra_ok):
                if horizon_bars is not None:
                    hb_arg = horizon_bars[h_j]
                    if isinstance(hb_arg, bool) or not isinstance(hb_arg, int) or hb_arg != 0:
                        raise ValueError(
                            f"HORIZON_BAR_FREQUENCY_MISMATCH: horizon {hid.name} cannot be "
                            f"supervised on {instrument_type.name}@{bar_frequency} (got {hb_arg!r})"
                        )
                row_eps.append(None)
                continue

            t_lo = ci + 1
            is_open_ev = False
            if bar_frequency == "1d" and hid == HorizonId.H_O2O:
                # P0-B2-1: H_O2O spans open(d+1) -> open(d+2) using ONLY observed open prices or
                # timestamped open-to-open returns (NEVER exit-day close returns!).
                if open_arr is None or (
                    panel_open_prices is None and panel_open_to_open_returns is None
                ):
                    raise ValueError(
                        "H_O2O_REQUIRES_OPEN_EVIDENCE: daily panels cannot supervise H_O2O "
                        "without explicit panel_open_ts_ns AND panel_open_prices (or "
                        "panel_open_to_open_returns) covering [open(d+1), open(d+2)]"
                    )
                eff_bars = 2
                t_hi = ci + 2
                if t_hi >= t_total:
                    raise ValueError(
                        f"target H_O2O window [open({t_lo}), open({t_hi})] exceeds "
                        f"panel T={t_total}"
                    )
                ts_s_val = int(open_arr[t_lo])
                ts_e_val = int(open_arr[t_hi])
                is_open_ev = True
            elif bar_frequency == "1d" and hid == HorizonId.H_7D:
                if epoch_days is None or bar_dates is None:
                    raise RuntimeError("epoch_days and bar_dates unexpectedly None for 1d H_7D")
                if (
                    ex_date_to_idx is not None
                    and ex_ord_days is not None
                    and bar_dates[ci] in ex_date_to_idx
                ):
                    s_ctx = ex_date_to_idx[bar_dates[ci]]
                    s_end_opt = resolve_weekly_h7d_exit_session_idx(
                        ex_ord_days, s_ctx, civil_days=7
                    )
                    if s_end_opt is None:
                        raise ValueError("TARGET_END_EXCEEDS_CALENDAR_HORIZON")
                    eff_bars = int(s_end_opt) - s_ctx
                    t_hi = ci + eff_bars
                    if t_hi >= t_total:
                        raise ValueError(
                            f"target H_7D (+7 civil days) from context_index={ci} "
                            f"exceeds panel T={t_total}"
                        )
                else:
                    t_hi_opt = resolve_weekly_h7d_exit_session_idx(epoch_days, ci, civil_days=7)
                    if t_hi_opt is None:
                        raise ValueError(
                            f"target H_7D (+7 civil days) from context_index={ci} "
                            f"exceeds panel T={t_total}"
                        )
                    t_hi = int(t_hi_opt)
                    eff_bars = t_hi - ci
                ts_s_val = int(ts_arr[t_lo])
                ts_e_val = int(ts_arr[t_hi])
            elif bar_frequency != "1d" and market_id in (MarketId.US_EQ, MarketId.CN_A):
                # P1-B2-1 / Pass 6A P1.6: Resolve contractual exchange endpoint FIRST on intraday
                # equity panels; for H_O2O on right-labelled minute panels (whose first bar is
                # open+1m, NOT exact open!), use supplied open evidence or mark H_O2O absent!
                if ex_opens is None or ex_closes is None:
                    raise RuntimeError("ex_opens and ex_closes unexpectedly None")
                ctx_ts_i = int(ts_arr[ci])
                hdef = HORIZON_DEFINITIONS[hid]
                if hid == HorizonId.H_O2O:
                    s_ctx_i = int(np.searchsorted(ex_closes, ctx_ts_i, side="left"))
                    if (
                        s_ctx_i + 2 >= ex_opens.size
                        or ctx_ts_i < int(ex_opens[s_ctx_i])
                        or ctx_ts_i > int(ex_closes[s_ctx_i])
                    ):
                        raise ValueError(
                            f"NON_SESSION_INTRADAY_BAR_TIMESTAMP: {market_id.name} context "
                            f"bar[{ci}] ts={ctx_ts_i} outside verified exchange schedule"
                        )
                    open_start = int(ex_opens[s_ctx_i + 1])
                    contract_end = int(ex_opens[s_ctx_i + 2])
                    validate_temporal_separation(
                        ctx_ts_i,
                        open_start,
                        target_end_ts_ns=contract_end,
                        data_mode=eff_mode,
                    )
                    if open_arr is not None and (
                        panel_open_prices is not None or panel_open_to_open_returns is not None
                    ):
                        o_lo = int(np.searchsorted(open_arr, open_start, side="left"))
                        o_hi = int(np.searchsorted(open_arr, contract_end, side="left"))
                        if (
                            o_lo < open_arr.size
                            and o_hi < open_arr.size
                            and int(open_arr[o_lo]) == open_start
                            and int(open_arr[o_hi]) == contract_end
                        ):
                            # Pass 7A P2.2: Validate explicit horizon_bars before continuing!
                            if horizon_bars is not None:
                                hb_arg = horizon_bars[h_j]
                                if (
                                    isinstance(hb_arg, bool)
                                    or not isinstance(hb_arg, int)
                                    or hb_arg != 2
                                ):
                                    raise ValueError(
                                        f"HORIZON_BAR_FREQUENCY_MISMATCH: horizon {hid.name} on "
                                        f"{market_id.name}@{bar_frequency} with open evidence "
                                        f"requires horizon_bars=2, got {hb_arg}"
                                    )
                            row_eps.append((o_lo, o_hi, open_start, contract_end, True))
                            continue
                    # Right-labelled intraday panel without explicit open evidence at open(d+2):
                    # validate horizon_bars (0 for ERA_ABSENT) & mark H_O2O honestly ERA_ABSENT!
                    if horizon_bars is not None:
                        hb_arg = horizon_bars[h_j]
                        if isinstance(hb_arg, bool) or not isinstance(hb_arg, int) or hb_arg != 0:
                            raise ValueError(
                                f"HORIZON_BAR_FREQUENCY_MISMATCH: unavailable horizon {hid.name} "
                                f"on {market_id.name}@{bar_frequency} requires horizon_bars=0, "
                                f"got {hb_arg}"
                            )
                    row_eps.append(None)
                    continue

                if hdef.is_intraday and hdef.active_minutes is not None:
                    contract_end = _advance_exchange_active_minutes_ns(
                        ts_start_ns=ctx_ts_i,
                        active_minutes=int(hdef.active_minutes),
                        market_id=market_id,
                        opens_ns=ex_opens,
                        closes_ns=ex_closes,
                        break_starts_ns=ex_b_starts,
                        break_ends_ns=ex_b_ends,
                    )
                else:
                    contract_end = int(
                        derive_market_calendar_target_end_ts_ns(
                            ctx_ts_i, horizon_slots=[hid], market_id=market_id
                        ).item()
                    )
                if t_lo >= t_total:
                    raise ValueError(
                        f"target window [{t_lo}, ...] exceeds panel length T={t_total}"
                    )
                # Validate next bar session BEFORE seal/endpoint check so Sat 12:00Z fails cleanly
                ts_next = int(ts_arr[t_lo])
                s_next = int(np.searchsorted(ex_closes, ts_next, side="left"))
                if (
                    s_next >= ex_closes.size
                    or ts_next < int(ex_opens[s_next])
                    or ts_next > int(ex_closes[s_next])
                ):
                    raise ValueError(
                        f"NON_SESSION_INTRADAY_BAR_TIMESTAMP: {market_id.name} intraday "
                        f"bar[{t_lo}] ts={ts_next} falls outside active trading session"
                    )
                validate_temporal_separation(
                    ctx_ts_i,
                    ts_next,
                    target_end_ts_ns=contract_end,
                    data_mode=eff_mode,
                )
                t_hi = int(np.searchsorted(ts_arr, contract_end, side="left"))
                if t_hi >= t_total or int(ts_arr[t_hi]) != contract_end:
                    got_str = str(int(ts_arr[t_hi])) if t_hi < t_total else "OOB"
                    raise ValueError(
                        f"INTRADAY_CONTRACT_INTERVAL_VIOLATION: {market_id.name} {hid.name} "
                        f"from ctx_ts={ctx_ts_i} requires contractual endpoint {contract_end}, "
                        f"got bar[{t_hi}] ts={got_str}"
                    )
                eff_bars = t_hi - ci
                ts_s_val = ts_next
                ts_e_val = contract_end
            else:
                eff_bars = int(cb)
                t_hi = ci + eff_bars
                if t_hi >= t_total:
                    raise ValueError(
                        f"target window [{t_lo}, {t_hi}] exceeds panel length T={t_total}"
                    )
                ts_s_val = int(ts_arr[t_lo])
                ts_e_val = int(ts_arr[t_hi])

            if horizon_bars is not None:
                hb_arg = horizon_bars[h_j]
                if isinstance(hb_arg, bool) or not isinstance(hb_arg, int) or hb_arg != eff_bars:
                    raise ValueError(
                        f"HORIZON_BAR_FREQUENCY_MISMATCH: horizon {hid.name} on "
                        f"{market_id.name}@{bar_frequency} requires exactly {eff_bars} bars, "
                        f"got {hb_arg}"
                    )
            for k in range(t_lo, t_hi + 1):
                contributing_bar_indices.add(k)
                if not is_open_ev:
                    close_required_indices.add(k)
            row_eps.append((t_lo, t_hi, ts_s_val, ts_e_val, is_open_ev))
        resolved_endpoints.append(row_eps)

    if bar_frequency == "1d":
        epoch_days_v, cal_dates_v, date_to_idx_v, _ = _validate_daily_panel_sessions_and_epochs(
            ts_arr,
            market_id=market_id,
            contributing_indices=contributing_bar_indices,
            close_required_indices=close_required_indices,
        )
        if bar_dates is None:
            raise RuntimeError("bar_dates unexpectedly None")
        # P1-B2-1 / Pass 6A P1.1: Enforce exact consecutive calendar sessions across ALL context &
        # target windows (pre-inception contributing bars are already rejected above!).
        if market_id in (MarketId.US_EQ, MarketId.CN_A):
            if cal_dates_v is None or date_to_idx_v is None or ex_opens is None:
                raise RuntimeError("Calendar lookup arrays unexpectedly None for equity market")
            for b_i, ci in enumerate(ctx_idx_list):
                c_lo = ci - int(context_window) + 1
                s_lo = date_to_idx_v[bar_dates[c_lo]]
                for k in range(c_lo + 1, ci + 1):
                    exp_idx = s_lo + (k - c_lo)
                    if exp_idx >= len(cal_dates_v) or bar_dates[k] != cal_dates_v[exp_idx]:
                        exp_str = (
                            cal_dates_v[exp_idx].isoformat()
                            if exp_idx < len(cal_dates_v)
                            else "OOB"
                        )
                        raise ValueError(
                            f"MISSING_EXCHANGE_SESSION_BAR: {market_id.name} daily context "
                            f"bar[{k}] date {bar_dates[k].isoformat()} != expected consecutive "
                            f"session {exp_str}"
                        )
                s_ctx = date_to_idx_v[bar_dates[ci]]
                for h_j, ep in enumerate(resolved_endpoints[b_i]):
                    if ep is None:
                        continue
                    t_lo, t_hi, ts_s_val, ts_e_val, _is_op = ep
                    for k in range(t_lo, t_hi + 1):
                        exp_idx = s_ctx + (k - ci)
                        if exp_idx >= len(cal_dates_v) or bar_dates[k] != cal_dates_v[exp_idx]:
                            exp_str = (
                                cal_dates_v[exp_idx].isoformat()
                                if exp_idx < len(cal_dates_v)
                                else "OOB"
                            )
                            raise ValueError(
                                f"MISSING_EXCHANGE_SESSION_BAR: {market_id.name} daily target "
                                f"bar[{k}] date {bar_dates[k].isoformat()} != expected "
                                f"consecutive session {exp_str}"
                            )
                    if h_ids[h_j] == HorizonId.H_O2O:
                        if ts_s_val != int(ex_opens[s_ctx + 1]) or ts_e_val != int(
                            ex_opens[s_ctx + 2]
                        ):
                            raise ValueError(
                                f"H_O2O_OPEN_CLOCK_MISMATCH: panel_open_ts_ns must match "
                                f"authoritative {market_id.name} session opens "
                                f"[{int(ex_opens[s_ctx + 1])}, {int(ex_opens[s_ctx + 2])}]"
                            )
        else:
            # Pass 6A P1.5 & P0.6: CRYPTO_24X7 consecutive UTC calendar days per sample `ci` +
            # strict UTC-session binding & contractual 1-day interval check for Crypto H_O2O!
            for b_i, ci in enumerate(ctx_idx_list):
                c_lo = ci - int(context_window) + 1
                for k in range(c_lo, ci + 1):
                    if int(epoch_days_v[k]) != int(epoch_days_v[ci]) - (ci - k):
                        raise ValueError(
                            f"MISSING_EXCHANGE_SESSION_BAR: CRYPTO_24X7 daily context bar[{k}] "
                            "skipped civil day(s)"
                        )
                for h_j, ep in enumerate(resolved_endpoints[b_i]):
                    if ep is None:
                        continue
                    t_lo, t_hi, ts_s_val, ts_e_val, _is_op = ep
                    for k in range(t_lo, t_hi + 1):
                        if int(epoch_days_v[k]) != int(epoch_days_v[ci]) + (k - ci):
                            raise ValueError(
                                f"MISSING_EXCHANGE_SESSION_BAR: CRYPTO_24X7 daily bar[{k}] "
                                "skipped civil day(s)"
                            )
                    if h_ids[h_j] == HorizonId.H_O2O:
                        if open_arr is None:
                            raise RuntimeError("open_arr unexpectedly None for H_O2O")
                        for k_op in (t_lo, t_hi):
                            op_ts_k = int(open_arr[k_op])
                            op_day = _bar_local_session_date(op_ts_k, market_id)
                            if op_day != bar_dates[k_op]:
                                raise ValueError(
                                    f"H_O2O_CRYPTO_OPEN_SESSION_MISMATCH: open_ts[{k_op}] "
                                    f"({op_day.isoformat()}) != row UTC session date "
                                    f"{bar_dates[k_op].isoformat()}"
                                )
                            # Pass 7A P2.3: Require exact UTC session midnight (00:00:00Z)!
                            if (op_ts_k % NS_PER_DAY) != 0:
                                raise ValueError(
                                    f"H_O2O_CRYPTO_OPEN_SESSION_MISMATCH: open_ts[{k_op}]="
                                    f"{op_ts_k} must align to exact UTC midnight (00:00:00Z)"
                                )
                        if (ts_e_val - ts_s_val) != NS_PER_DAY:
                            raise ValueError(
                                f"H_O2O_CRYPTO_INTERVAL_MISMATCH: open-to-open span "
                                f"{ts_e_val - ts_s_val}ns != 1 exact UTC day ({NS_PER_DAY}ns)"
                            )
    else:
        bar_min = _BAR_FREQ_MINUTES[bar_frequency]
        freq_ns = bar_min * _NS_PER_MINUTE
        for k in sorted(contributing_bar_indices):
            if (k - 1) in contributing_bar_indices:
                bar_delta = int(ts_arr[k]) - int(ts_arr[k - 1])
                if bar_delta < freq_ns:
                    raise ValueError(
                        f"INTRADAY_BAR_SPACING_VIOLATION: bars [{k - 1}, {k}] delta "
                        f"{bar_delta}ns < {bar_frequency} ({freq_ns}ns)"
                    )
        # P0-B2-1 / P1-B2-1: Intraday exchange calendar session + break + schedule continuity!
        if market_id in (MarketId.US_EQ, MarketId.CN_A):
            if ex_opens is None or ex_closes is None:
                raise RuntimeError("ex_opens and ex_closes unexpectedly None for equity market")
            cal_lo_ns = int(ex_opens[0])
            cal_hi_ns = int(ex_closes[-1])
            for k in sorted(contributing_bar_indices):
                ts_k = int(ts_arr[k])
                if ts_k < cal_lo_ns or ts_k > cal_hi_ns:
                    raise ValueError(
                        f"UNVERIFIED_CALENDAR_DATE: {market_id.name} intraday bar[{k}] "
                        f"ts={ts_k} outside verified exchange calendar [{cal_lo_ns}, {cal_hi_ns}]"
                    )
                s_k = int(np.searchsorted(ex_closes, ts_k, side="left"))
                if s_k >= ex_closes.size or ts_k < int(ex_opens[s_k]) or ts_k > int(ex_closes[s_k]):
                    raise ValueError(
                        f"NON_SESSION_INTRADAY_BAR_TIMESTAMP: {market_id.name} intraday bar[{k}] "
                        f"ts={ts_k} falls outside active trading session (weekend/holiday/closed)"
                    )
                if ex_b_starts is not None and ex_b_ends is not None:
                    bs = int(ex_b_starts[s_k])
                    be = int(ex_b_ends[s_k])
                    if bs != INT64_MIN and be != INT64_MIN and bs < ts_k < be:
                        raise ValueError(
                            f"NON_SESSION_INTRADAY_BAR_TIMESTAMP: {market_id.name} intraday "
                            f"bar[{k}] ts={ts_k} falls inside exchange lunch break ({bs}, {be})"
                        )
            for b_i, _ci in enumerate(ctx_idx_list):
                for ep in resolved_endpoints[b_i]:
                    if ep is None or ep[4]:
                        continue
                    t_lo, t_hi, _, _, _ = ep
                    for k in range(t_lo, t_hi + 1):
                        exp_k = _advance_exchange_active_minutes_ns(
                            ts_start_ns=int(ts_arr[k - 1]),
                            active_minutes=bar_min,
                            market_id=market_id,
                            opens_ns=ex_opens,
                            closes_ns=ex_closes,
                            break_starts_ns=ex_b_starts,
                            break_ends_ns=ex_b_ends,
                        )
                        if int(ts_arr[k]) != exp_k:
                            raise ValueError(
                                f"INTRADAY_CONTRACT_INTERVAL_VIOLATION: {market_id.name} "
                                f"bar[{k}] ts={int(ts_arr[k])} != scheduled {exp_k}"
                            )
        else:
            # Pass 7A P2.4: Reject pre-inception contributing intraday CRYPTO_24X7 bars too!
            crypto_inc_ns = int(MARKET_INCEPTION_TS_NS[MarketId.CRYPTO_24X7])
            for k in sorted(contributing_bar_indices):
                if int(ts_arr[k]) < crypto_inc_ns:
                    raise ValueError(
                        f"PRE_INCEPTION_EXCHANGE_BAR_TIMESTAMP: CRYPTO_24X7 intraday bar[{k}] "
                        f"ts={int(ts_arr[k])} precedes verified market inception {crypto_inc_ns}"
                    )
            for b_i, ci in enumerate(ctx_idx_list):
                ctx_ts_i = int(ts_arr[ci])
                for h_j, ep in enumerate(resolved_endpoints[b_i]):
                    if ep is None:
                        continue
                    t_lo, t_hi, ts_s_val, ts_e_val, _ = ep
                    eff_bars = t_hi - ci
                    contract_end = ctx_ts_i + eff_bars * freq_ns
                    validate_temporal_separation(
                        ctx_ts_i,
                        ts_s_val,
                        target_end_ts_ns=contract_end,
                        data_mode=eff_mode,
                    )
                    if ts_e_val != contract_end:
                        raise ValueError(
                            f"INTRADAY_CONTRACT_INTERVAL_VIOLATION: CRYPTO_24X7 {h_ids[h_j].name} "
                            f"expected endpoint {contract_end}, got bar[{t_hi}] ts={ts_e_val}"
                        )

    # Pass 6A P0.7 / Pass 7A P0.4: Complete ALL temporal separation & Mode A target-seal checks
    # across EVERY requested (sample, horizon) BEFORE reading or converting ANY data slices!
    for b_i, ci in enumerate(ctx_idx_list):
        ctx_ts_i = int(ts_arr[ci])
        for ep in resolved_endpoints[b_i]:
            if ep is None:
                continue
            _t_lo, _t_hi, ts_s, ts_e, _is_op = ep
            validate_temporal_separation(
                ctx_ts_i,
                ts_s,
                target_end_ts_ns=ts_e,
                data_mode=eff_mode,
            )

    return _PreflightedPanelRequest(
        ts_arr=ts_arr,
        panel_returns=panel_returns,
        cols_sel=cols_sel,
        ctx_idx_list=ctx_idx_list,
        context_window=int(context_window),
        market_id=market_id,
        instrument_type=instrument_type,
        inst_intra_ok=inst_intra_ok,
        h_len=h_len,
        intraday_tuple=intraday_tuple,
        resolved_endpoints=resolved_endpoints,
        eff_mode=eff_mode,
        dtype=dtype,
        panel_open_prices=panel_open_prices,
        panel_open_to_open_returns=panel_open_to_open_returns,
        buy_volume=buy_volume,
        sell_volume=sell_volume,
        dollar_volume=dollar_volume,
        quoted_spread=quoted_spread,
        iv_raw=iv_raw,
        iv_avail_arr=iv_avail_arr,
        iv_needs_col_slice=iv_needs_col_slice,
        rmt_top_k=rmt_top_k,
        rmt_method=rmt_method,
        ruin_threshold=ruin_threshold,
    )


def _compute_panel_targets(
    pf: _PreflightedPanelRequest,
) -> tuple[MarketPhysicsTargets, Tensor, Tensor, Tensor]:
    """Read admitted slices and compute 4-head targets STRICTLY AFTER preflight passes."""
    ts_arr = pf.ts_arr
    panel_returns = pf.panel_returns
    cols_sel = pf.cols_sel
    ctx_idx_list = pf.ctx_idx_list
    context_window = pf.context_window
    market_id = pf.market_id
    instrument_type = pf.instrument_type
    inst_intra_ok = pf.inst_intra_ok
    h_len = pf.h_len
    intraday_tuple = pf.intraday_tuple
    resolved_endpoints = pf.resolved_endpoints
    eff_mode = pf.eff_mode
    dtype = pf.dtype
    panel_open_prices = pf.panel_open_prices
    panel_open_to_open_returns = pf.panel_open_to_open_returns
    buy_volume = pf.buy_volume
    sell_volume = pf.sell_volume
    dollar_volume = pf.dollar_volume
    quoted_spread = pf.quoted_spread
    iv_raw = pf.iv_raw
    iv_avail_arr = pf.iv_avail_arr
    iv_needs_col_slice = pf.iv_needs_col_slice
    rmt_top_k = pf.rmt_top_k
    rmt_method = pf.rmt_method
    ruin_threshold = pf.ruin_threshold

    def _slice_2d_fp64(arr: Any, row_sel: slice | int) -> np.ndarray:
        sub = arr[row_sel]
        if cols_sel is not None:
            sub = sub[:, cols_sel] if isinstance(row_sel, slice) else sub[cols_sel]
        return np.asarray(sub, dtype=np.float64)

    def _slice_iv_fp64(row_lo: int, row_hi_excl: int) -> np.ndarray | None:
        if iv_raw is None:
            return None
        if iv_avail_arr is None:
            sub = iv_raw[row_lo:row_hi_excl]
            if iv_needs_col_slice and cols_sel is not None:
                sub = sub[:, cols_sel]
            return np.asarray(sub, dtype=np.float64)
        # Pass 6A P0.8: Strict point-in-time causal lookup using implied_var_avail_ts_ns!
        bar_clocks = ts_arr[row_lo:row_hi_excl]
        pos = np.searchsorted(iv_avail_arr, bar_clocks, side="right") - 1
        if bool(np.any(pos < 0)):
            raise ValueError(
                "NO_CAUSAL_IMPLIED_VAR_AVAILABLE: no implied_var print with "
                "avail_ts <= bar timestamp"
            )
        if eff_mode == DataMode.MODE_A_PRE2024 and bool(
            np.any(iv_avail_arr[pos] >= SEAL_CUTOFF_TS_NS)
        ):
            raise SealViolationError(
                "MODE_A_PRE2024 SEAL VIOLATION: implied_var_avail_ts_ns >= SEAL_CUTOFF_TS_NS"
            )
        sub = iv_raw[pos]
        if iv_needs_col_slice and cols_sel is not None:
            sub = sub[:, cols_sel]
        return np.asarray(sub, dtype=np.float64)

    b_sz = len(ctx_idx_list)
    ctx_ts_out = np.empty((b_sz,), dtype=np.int64)
    tgt_start_out = np.full((b_sz, h_len), PADDING_TS_NS, dtype=np.int64)
    tgt_end_out = np.full((b_sz, h_len), PADDING_TS_NS, dtype=np.int64)

    rmt_arr = np.zeros((b_sz, h_len, 4), dtype=np.float64)
    vol_arr = np.zeros((b_sz, h_len, 4), dtype=np.float64)
    flow_arr = np.zeros((b_sz, h_len, 4), dtype=np.float64)
    tail_arr = np.zeros((b_sz, h_len, 4), dtype=np.float64)

    horiz_flags = np.full((b_sz, h_len), ERA_ABSENT, dtype=np.int8)
    rmt_flags = np.full((b_sz, h_len), ERA_ABSENT, dtype=np.int8)
    vol_flags = np.full((b_sz, h_len), ERA_ABSENT, dtype=np.int8)
    flow_flags = np.full((b_sz, h_len), ERA_ABSENT, dtype=np.int8)
    tail_flags = np.full((b_sz, h_len), ERA_ABSENT, dtype=np.int8)

    market_start = MARKET_INCEPTION_TS_NS[market_id]
    intraday_start = MARKET_INTRADAY_START_TS_NS[market_id]
    has_micro = buy_volume is not None and sell_volume is not None and dollar_volume is not None

    for b_i, ci in enumerate(ctx_idx_list):
        c_lo = ci - int(context_window) + 1
        # P0-B2-New2 / Pass 6A P0.7 / Pass 7A P0.4: Slice ORIGINAL panel_returns ONLY AFTER
        # ALL partitions pass clock, calendar, & Mode A seal preflight!
        ctx_slice = _slice_2d_fp64(panel_returns, slice(c_lo, ci + 1))
        if not np.isfinite(ctx_slice).all():
            raise ValueError(f"NON-FINITE panel_returns inside context window [{c_lo}, {ci}]")
        ctx_ts_i = int(ts_arr[ci])
        ctx_ts_out[b_i] = ctx_ts_i
        is_pre_market = ctx_ts_i < market_start
        is_pre_intraday = (ctx_ts_i < intraday_start) or (not inst_intra_ok)

        for h_j, ep in enumerate(resolved_endpoints[b_i]):
            if ep is None:
                # Unavailable horizon stays ERA_ABSENT + PADDING_TS_NS cleanly (P1-B2-Add1/P1.6)
                continue
            t_lo, t_hi, ts_s, ts_e, is_open_ev = ep
            tgt_start_out[b_i, h_j] = ts_s
            tgt_end_out[b_i, h_j] = ts_e

            if is_pre_market or (is_pre_intraday and intraday_tuple[h_j]):
                continue

            horiz_flags[b_i, h_j] = int(EraTag.FRESH)

            # P0-B2-1 / Pass 6A P0.6 & P2.3: H_O2O reads STRICTLY open(d+1) -> open(d+2) evidence
            # available AT open(d+2) with range-safe log difference (never exit-day close returns!);
            # unsupported multi-bar heads remain ERA_ABSENT (-1)!
            if is_open_ev:
                if panel_open_prices is not None:
                    op_lo = _slice_2d_fp64(panel_open_prices, t_lo)
                    op_hi = _slice_2d_fp64(panel_open_prices, t_hi)
                    if (
                        not np.isfinite(op_lo).all()
                        or not np.isfinite(op_hi).all()
                        or bool(np.any(op_lo <= 0.0))
                        or bool(np.any(op_hi <= 0.0))
                    ):
                        raise ValueError(
                            f"INVALID_OPEN_PRICES: panel_open_prices at [{t_lo}, {t_hi}] "
                            "must be strictly finite > 0"
                        )
                    with np.errstate(
                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                    ):
                        ratio_op = op_hi / op_lo
                        near_one = np.isfinite(ratio_op) & (ratio_op >= 0.5) & (ratio_op <= 2.0)
                        o2o_1d = np.where(
                            near_one,
                            np.log1p((op_hi - op_lo) / op_lo),
                            np.log(op_hi) - np.log(op_lo),
                        )
                    if not np.isfinite(o2o_1d).all():
                        raise ValueError(f"NON-FINITE open-to-open log return at [{t_lo}, {t_hi}]")
                    o2o_ret = o2o_1d[None, :]
                else:
                    if panel_open_to_open_returns is None:
                        raise RuntimeError("panel_open_to_open_returns unexpectedly None")
                    o2o_ret = _slice_2d_fp64(panel_open_to_open_returns, slice(t_hi, t_hi + 1))
                    if not np.isfinite(o2o_ret).all():
                        raise ValueError(f"NON-FINITE panel_open_to_open_returns at index {t_hi}")
                if o2o_ret.size >= 2:
                    tail_vec = produce_tail_shape_target_fp64(
                        o2o_ret, ruin_threshold=ruin_threshold
                    )
                    _check_dtype_finite(tail_vec, dtype, "tail_shape_state")
                    tail_arr[b_i, h_j] = tail_vec
                    tail_flags[b_i, h_j] = int(EraTag.FRESH)
                continue

            tgt_slice = _slice_2d_fp64(panel_returns, slice(t_lo, t_hi + 1))
            if not np.isfinite(tgt_slice).all():
                raise ValueError(f"NON-FINITE panel_returns inside target window [{t_lo}, {t_hi}]")

            if tgt_slice.shape[0] >= 3:
                rmt_vec = produce_rmt_absorption_shift_target_fp64(
                    ctx_slice,
                    tgt_slice,
                    top_k=rmt_top_k,
                    method=rmt_method,
                )
                _check_dtype_finite(rmt_vec, dtype, "delta_rmt_top_k")
                rmt_arr[b_i, h_j] = rmt_vec
                rmt_flags[b_i, h_j] = int(EraTag.FRESH)

            if tgt_slice.shape[0] >= 2:
                iv_ctx = _slice_iv_fp64(c_lo, ci + 1)
                iv_tgt = _slice_iv_fp64(t_lo, t_hi + 1)
                vol_vec = produce_vol_jump_vrp_target_fp64(
                    ctx_slice,
                    tgt_slice,
                    context_implied_var=iv_ctx,
                    target_implied_var=iv_tgt,
                )
                _check_dtype_finite(vol_vec, dtype, "rv_jv_vrp_state")
                vol_arr[b_i, h_j] = vol_vec
                vol_flags[b_i, h_j] = int(EraTag.FRESH)

            if tgt_slice.size >= 2:
                tail_vec = produce_tail_shape_target_fp64(
                    tgt_slice,
                    ruin_threshold=ruin_threshold,
                )
                _check_dtype_finite(tail_vec, dtype, "tail_shape_state")
                tail_arr[b_i, h_j] = tail_vec
                tail_flags[b_i, h_j] = int(EraTag.FRESH)

            if has_micro and not is_pre_intraday:
                if buy_volume is None or sell_volume is None or dollar_volume is None:
                    raise RuntimeError("Microstructure volume arrays unexpectedly None")
                f_vec, f_flag = produce_orderflow_liquidity_target_fp64(
                    context_max_avail_ts_ns=ctx_ts_i,
                    target_start_ts_ns=ts_s,
                    target_end_ts_ns=ts_e,
                    buy_volume=_slice_2d_fp64(buy_volume, slice(t_lo, t_hi + 1)),
                    sell_volume=_slice_2d_fp64(sell_volume, slice(t_lo, t_hi + 1)),
                    abs_returns=np.abs(tgt_slice),
                    dollar_volume=_slice_2d_fp64(dollar_volume, slice(t_lo, t_hi + 1)),
                    quoted_spread=(
                        _slice_2d_fp64(quoted_spread, slice(t_lo, t_hi + 1))
                        if quoted_spread is not None
                        else None
                    ),
                    market_id=market_id,
                    instrument_type=instrument_type,
                    data_mode=eff_mode,
                )
                if f_flag == int(EraTag.FRESH):
                    _check_dtype_finite(f_vec, dtype, "ofi_vpin_amihud_state")
                flow_arr[b_i, h_j] = f_vec
                flow_flags[b_i, h_j] = f_flag

    targets = MarketPhysicsTargets(
        delta_rmt_top_k=torch.from_numpy(rmt_arr).to(dtype=dtype),
        rv_jv_vrp_state=torch.from_numpy(vol_arr).to(dtype=dtype),
        ofi_vpin_amihud_state=torch.from_numpy(flow_arr).to(dtype=dtype),
        tail_shape_state=torch.from_numpy(tail_arr).to(dtype=dtype),
        rmt_presence_flags=torch.from_numpy(rmt_flags),
        vol_presence_flags=torch.from_numpy(vol_flags),
        flow_presence_flags=torch.from_numpy(flow_flags),
        tail_presence_flags=torch.from_numpy(tail_flags),
        horizon_presence_flags=torch.from_numpy(horiz_flags),
    )
    return (
        targets,
        torch.from_numpy(ctx_ts_out),
        torch.from_numpy(tgt_start_out),
        torch.from_numpy(tgt_end_out),
    )


def produce_market_physics_targets_from_panel(
    *,
    panel_ts_ns: np.ndarray,
    panel_returns: Any,
    context_indices: Sequence[int],
    context_window: int,
    market_id: MarketId,
    instrument_type: InstrumentType,
    asset_fm8_partition_ids: np.ndarray | Sequence[int] | None = None,
    bar_frequency: Literal["1m", "5m", "15m", "30m", "1h", "4h", "1d"] = "1d",
    panel_open_ts_ns: np.ndarray | None = None,
    panel_open_prices: Any | None = None,
    panel_open_to_open_returns: Any | None = None,
    horizon_bars: Sequence[int] | None = None,
    horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
    buy_volume: Any | None = None,
    sell_volume: Any | None = None,
    dollar_volume: Any | None = None,
    quoted_spread: Any | None = None,
    implied_var: Any | None = None,
    implied_var_avail_ts_ns: np.ndarray | None = None,
    rmt_top_k: int = 3,
    rmt_method: str = "rie",
    ruin_threshold: float = -0.20,
    data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
    dtype: torch.dtype = torch.float64,
    _asset_col_indices: np.ndarray | None = None,
) -> tuple[MarketPhysicsTargets, Tensor, Tensor, Tensor]:
    """Produce clocked, FM-8-homogeneous, era-masked 4-head ``MarketPhysicsTargets`` from a panel.

    Enforces:
    - Full clock, calendar, & Mode A seal preflight across ALL requested context and target windows
      BEFORE reading or converting ANY participating data slices (``P0-B2-New2``, ``Pass 7A P0.4``).
    - Mandatory per-asset ``asset_fm8_partition_ids`` homogeneity check (``New P1-B2-1``).
    - Full authoritative exchange calendars (``XNYS`` 1926–2026 minus pre-1970 regular holidays;
      ``XSHG`` 1990-12-19–2026; ``CRYPTO_24X7`` >= 2014-01-01Z): rejects pre-inception contributing
      bars (``Pass 6A P1.1`` / ``Pass 7A P2.4``), daily bars verify ``ts >= exchange_close`` AND
      consecutive sessions; intraday panels resolve the contractual exchange endpoint FIRST
      (honoring early closes, lunch breaks, right-labelled ``H_O2O`` + ``horizon_bars`` checks).
    - Strict Open-to-Open (``H_O2O``) honesty across equity AND crypto: binds crypto opens strictly
      to exact UTC midnight & 1-day interval (``Pass 6A P0.6`` / ``Pass 7A P2.3``), uses range-safe
      log differences (``Pass 6A P2.3``), reads ZERO post-exit-open close returns, and marks
      multi-bar heads unsupported at 1-bar O2O as ``[ERA_ABSENT] = -1``.
    - Output-dtype finiteness validation BEFORE assigning ``EraTag.FRESH`` (``New P1-B2-2``).
    """
    pf = _preflight_panel_request(
        panel_ts_ns=panel_ts_ns,
        panel_returns=panel_returns,
        context_indices=context_indices,
        context_window=context_window,
        market_id=market_id,
        instrument_type=instrument_type,
        asset_fm8_partition_ids=asset_fm8_partition_ids,
        bar_frequency=bar_frequency,
        panel_open_ts_ns=panel_open_ts_ns,
        panel_open_prices=panel_open_prices,
        panel_open_to_open_returns=panel_open_to_open_returns,
        horizon_bars=horizon_bars,
        horizon_slots=horizon_slots,
        buy_volume=buy_volume,
        sell_volume=sell_volume,
        dollar_volume=dollar_volume,
        quoted_spread=quoted_spread,
        implied_var=implied_var,
        implied_var_avail_ts_ns=implied_var_avail_ts_ns,
        rmt_top_k=rmt_top_k,
        rmt_method=rmt_method,
        ruin_threshold=ruin_threshold,
        data_mode=data_mode,
        dtype=dtype,
        _asset_col_indices=_asset_col_indices,
    )
    return _compute_panel_targets(pf)


def produce_fm8_partitioned_physics_targets(
    *,
    panel_ts_ns: np.ndarray | Mapping[int, np.ndarray],
    panel_returns: Any,
    asset_market_ids: Sequence[MarketId],
    asset_instrument_types: Sequence[InstrumentType],
    context_indices: Sequence[int],
    context_window: int,
    bar_frequency: Literal["1m", "5m", "15m", "30m", "1h", "4h", "1d"] = "1d",
    panel_open_ts_ns: np.ndarray | Mapping[int, np.ndarray] | None = None,
    panel_open_prices: Any | None = None,
    panel_open_to_open_returns: Any | None = None,
    horizon_slots: Sequence[HorizonId | HorizonSlot12 | int | str] | Tensor | None = None,
    buy_volume: Any | None = None,
    sell_volume: Any | None = None,
    dollar_volume: Any | None = None,
    quoted_spread: Any | None = None,
    implied_var: Any | Mapping[int, Any] | None = None,
    implied_var_avail_ts_ns: np.ndarray | Mapping[int, np.ndarray] | None = None,
    rmt_top_k: int = 3,
    rmt_method: str = "rie",
    ruin_threshold: float = -0.20,
    data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
    dtype: torch.dtype = torch.float64,
) -> dict[int, tuple[MarketPhysicsTargets, Tensor, Tensor, Tensor]]:
    """Split a multi-market panel strictly by legal FM-8 ``(market_id, instrument_type)``.

    Enforces:
    - Cross-partition preflight across ALL partitions BEFORE reading or converting ANY partition's
      return, price, or IV slices (``Pass 6A P0.7`` / ``Pass 7A P0.4``).
    - Strict ``implied_var`` clock isolation (``Pass 6A P0.8`` / ``Pass 7A P0.3``): when partitions
      have distinct clocks (e.g. XNYS 20:00Z vs XSHG 07:00Z), a shared 1-D ``implied_var`` MUST be
      provided as a per-partition ``Mapping[fm8_partition_id, np.ndarray]`` OR paired with explicit
      non-``None`` causal ``implied_var_avail_ts_ns`` for EVERY partition!
    """
    ret_shape, _ = _peek_array_meta(panel_returns)
    if len(ret_shape) != 2:
        raise ValueError(f"panel_returns must be 2-D [T, N], got shape {ret_shape}")
    n_assets = int(ret_shape[1])
    if len(asset_market_ids) != n_assets or len(asset_instrument_types) != n_assets:
        raise ValueError("asset_market_ids and asset_instrument_types must match panel_returns N")

    groups: dict[int, tuple[MarketId, InstrumentType, list[int]]] = {}
    for col_idx, (mkt, inst) in enumerate(
        zip(asset_market_ids, asset_instrument_types, strict=True)
    ):
        pid = encode_fm8_partition_id(mkt, inst)
        if pid not in groups:
            groups[pid] = (mkt, inst, [])
        groups[pid][2].append(col_idx)

    sorted_pids = sorted(groups.keys())
    part_ts_map: dict[int, np.ndarray] = {}
    for pid in sorted_pids:
        part_ts_map[pid] = np.asarray(
            panel_ts_ns[pid] if isinstance(panel_ts_ns, Mapping) else panel_ts_ns
        )

    # Pass 6A P0.8 / Pass 7A P0.3: Reject shared 1-D implied_var across differing partition clocks
    # unless EVERY partition resolves to a non-None causal availability clock array!
    if implied_var is not None and not isinstance(implied_var, Mapping):
        iv_shared_shape, _ = _peek_array_meta(implied_var)
        if len(iv_shared_shape) == 1 and len(sorted_pids) > 1:
            ref_ts = part_ts_map[sorted_pids[0]]
            clocks_differ = any(not np.array_equal(ref_ts, part_ts_map[p]) for p in sorted_pids[1:])
            if clocks_differ:
                missing_avail = False
                if implied_var_avail_ts_ns is None:
                    missing_avail = True
                elif isinstance(implied_var_avail_ts_ns, Mapping):
                    for p_chk in sorted_pids:
                        if (
                            p_chk not in implied_var_avail_ts_ns
                            or implied_var_avail_ts_ns[p_chk] is None
                        ):
                            missing_avail = True
                            break
                if missing_avail:
                    raise ValueError(
                        "SHARED_IMPLIED_VAR_CLOCK_MISMATCH: shared 1-D implied_var across "
                        "partitions with distinct exchange clocks requires per-partition "
                        "Mapping[int, np.ndarray] or explicit non-None causal "
                        "implied_var_avail_ts_ns for EVERY partition"
                    )

    # Pass 7A P0.4: Stage 1 — Preflight clocks, calendars & Mode A seals across ALL partitions
    # BEFORE reading ANY partition's return/price/IV data!
    preflights: dict[int, _PreflightedPanelRequest] = {}
    for pid in sorted_pids:
        mkt, inst, cols = groups[pid]
        c_idx_arr = np.asarray(cols, dtype=np.int64)
        part_ts = part_ts_map[pid]
        part_open_ts = (
            panel_open_ts_ns.get(pid) if isinstance(panel_open_ts_ns, Mapping) else panel_open_ts_ns
        )
        part_iv = implied_var.get(pid) if isinstance(implied_var, Mapping) else implied_var
        part_iv_avail = (
            implied_var_avail_ts_ns.get(pid)
            if isinstance(implied_var_avail_ts_ns, Mapping)
            else implied_var_avail_ts_ns
        )
        preflights[pid] = _preflight_panel_request(
            panel_ts_ns=part_ts,
            panel_returns=panel_returns,
            context_indices=context_indices,
            context_window=context_window,
            market_id=mkt,
            instrument_type=inst,
            bar_frequency=bar_frequency,
            panel_open_ts_ns=part_open_ts,
            panel_open_prices=panel_open_prices,
            panel_open_to_open_returns=panel_open_to_open_returns,
            horizon_slots=horizon_slots,
            asset_fm8_partition_ids=np.full(c_idx_arr.size, pid, dtype=np.int64),
            buy_volume=buy_volume,
            sell_volume=sell_volume,
            dollar_volume=dollar_volume,
            quoted_spread=quoted_spread,
            implied_var=part_iv,
            implied_var_avail_ts_ns=part_iv_avail,
            rmt_top_k=rmt_top_k,
            rmt_method=rmt_method,
            ruin_threshold=ruin_threshold,
            data_mode=data_mode,
            dtype=dtype,
            _asset_col_indices=c_idx_arr,
        )

    # Stage 2 — Compute targets ONLY after ALL partitions pass preflight!
    out: dict[int, tuple[MarketPhysicsTargets, Tensor, Tensor, Tensor]] = {}
    for pid in sorted_pids:
        out[pid] = _compute_panel_targets(preflights[pid])
    return out

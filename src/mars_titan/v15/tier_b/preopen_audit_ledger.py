"""V15 Tier B (Mejora G — Prueba de Fuego #4): Pre-Open Cryptographic Audit Ledger & OOD Audit.

Implements:
1. `PreOpenCryptographicAuditLedger`:
   - Serializes pre-open predictions across all 12 canonical horizons (`CANONICAL_12_HORIZONS`)
     WITH per-horizon maturity clocks (`horizon_matured_ts_ns`), pre-committed risk forecasts
     (`var_loss_forecast`, `es_loss_forecast`, predictable `wwz26_gamma`), portfolio weights,
     `p_abstain`, `WWZ26` state, `model_sha256`, `dataset_manifest_sha256`, and optional real
     Tier A `contracts.mt15_tlv.MarketDecisionTicket` frames (algorithm-aware HMAC/Ed25519
     verification — NEVER fabricating synthetic `ALLOW_EXECUTE` prices when no ticket exists!).
   - Enforces strict accuracy-adjusted pre-open causality (`commit_ts_ns + tsa_accuracy_ns <
     market_open_ts_ns`) and incremental per-`(commit, horizon)` maturity-gated post-close
     reveals (never certifying `H_1Y` at day-1 close, never overriding committed risk forecasts
     post-close, and applying the portfolio WWZ26 update strictly once!).
   - Exports & verifies RFC-3161/5816 ASN.1 DER `TimeStampReq` / signed `TimeStampResp`
     (`TSTInfo` + `ESSCertIDv2` + authenticated `genTime + accuracy < market_open_ts_ns`),
     strictly distinguishing `PENDING_TSA_REQUEST` from `VERIFIED_EXTERNAL_TSA`, PLUS official
     OpenTimestamps v1 `Timestamp` wire proofs (`OpAppend` -> `OpSHA256` -> `PendingAttestation` /
     `BitcoinBlockHeaderAttestation`) and RFC 9162 domain-separated (`0x00`/`0x01`) Merkle proofs.
   - `verify_chain()` replays EVERY outer field, inner TLV field, MT15 signature, derived metric
     (MSE & directional hit rate), and exact WWZ26 transition from genesis.
2. `CrossMarketOODDegradationAudit`:
   - Evaluates zero-shot frozen cross-market transfer (`US_EQ -> CN_A`, `US_EQ -> CRYPTO_24X7`)
     splitting calibration/holdout on ordered exchange sessions with strict calibration maturity
     cutoff (`< eval_start_ts_ns`), exposure-scaled guarded WWZ26 forecasts (with predictable
     `gamma_t = 0.0` on exact abstention), and permanently latched absorbing WWZ26 risk braking.
"""

from __future__ import annotations

import base64
import datetime as dt
import fcntl
import hashlib
import hmac
import inspect
import json
import math
import os
import struct
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZONS,
    INTRADAY_ERA_START_TS_NS,
    NS_PER_DAY,
    NS_PER_MINUTE,
    SEAL_CUTOFF_TS_NS,
    is_cn_a_share_holiday_date,
    is_us_nyse_holiday_date,
    resolve_intraday_active_window_ns,
    resolve_weekly_h7d_exit_session_idx,
    session_close_ts_ns,
    session_open_ts_ns,
)
from mars_titan.v15.contracts.mt15_tlv import (
    MT15_SIG_DOMAIN_PREFIX,
    MarketDecisionTicket,
    SigAlgId,
    crc32c,
    decode_mt15_transport_frame,
    encode_mt15_ticket,
    encode_mt15_transport_frame,
    sign_mt15_hmac_sha256,
    verify_mt15_hmac_sha256,
)
from mars_titan.v15.contracts.types import (
    DataMode,
    HorizonId,
    MarketId,
    PermissibilityVerdict,
    SealViolationError,
    assert_finite_fp64,
    assert_utc_ns_int64,
)
from mars_titan.v15.stats.certification_v15 import (
    _HIGH_PREC_DEC_DIGITS,
    _HIGH_PREC_DEC_EMAX,
    _HIGH_PREC_DEC_EMIN,
    WWZ26BacktestResult,
    _balanced_fraction_prod,
    _decimal_to_fp64,
    _fraction_to_decimal,
    _fraction_to_fp64,
    _wwz26_e_value_and_log,
    _wwz26_exact_factor_fraction,
    wwz26_e_backtest,
)
from mars_titan.v15.stats.selective_conformal import (
    LTTCalibrator,
    LTTResult,
)

__all__ = [
    "GENESIS_CHAIN_HASH",
    "HORIZON_MATURITY_UNAVAILABLE_SENTINEL",
    "LEDGER_MAGIC",
    "OTS_BITCOIN_ATTESTATION_TAG",
    "OTS_PENDING_ATTESTATION_TAG",
    "OTS_V1_HEADER_MAGIC",
    "RFC3161_SHA256_OID_DER",
    "ChainVerificationReport",
    "CrossMarketOODAuditReport",
    "CrossMarketOODDegradationAudit",
    "LedgerClockError",
    "LedgerRecord",
    "LedgerRecordKind",
    "PostCloseRevealPayload",
    "PostOpenCommitError",
    "PreOpenCryptographicAuditLedger",
    "PreOpenPredictionPayload",
    "PrematureRevealError",
    "RFC3161VerificationResult",
    "WWZ26AuditState",
    "build_rfc3161_timestamp_request_der",
    "build_rfc3161_timestamp_response_der",
    "default_horizon_maturity_clocks",
    "parse_ots_v1_proof",
    "rfc9162_consistency_proof",
    "rfc9162_inclusion_proof",
    "rfc9162_leaf_hash",
    "rfc9162_merkle_tree_hash",
    "rfc9162_node_hash",
    "verify_rfc3161_timestamp_response",
    "verify_rfc9162_consistency_proof",
    "verify_rfc9162_inclusion_proof",
    "verify_timestamp_envelope",
]

LEDGER_MAGIC: bytes = b"MT15LGR2"
GENESIS_CHAIN_HASH: str = "0" * 64
_DOMAIN_COMMIT_HMAC: bytes = b"MT15-LEDGER-COMMIT-V2"
_DOMAIN_CHAIN_HASH: bytes = b"MT15-LEDGER-CHAIN-V2"
_DOMAIN_RFC3161_NONCE: bytes = b"MT15-RFC3161-NONCE-V1"
_DOMAIN_OTS_SALT: bytes = b"MT15-OTS-SALT-V1"

# Official OpenTimestamps v1 binary proof magic header & attestation tags
OTS_V1_HEADER_MAGIC: bytes = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_PENDING_ATTESTATION_TAG: bytes = bytes.fromhex("83dfe30d2ef90c8e")
OTS_BITCOIN_ATTESTATION_TAG: bytes = bytes.fromhex("0588960d73d71901")
_DEFAULT_OTS_CALENDAR_URI: bytes = b"https://a.pool.opentimestamps.org"

# Official ASN.1 DER OIDs (RFC 3161, RFC 5652, RFC 5816)
RFC3161_SHA256_OID_DER: bytes = bytes.fromhex("0609608648016503040201")
_OID_SIGNED_DATA_DER: bytes = bytes.fromhex("06092a864886f70d010702")
_OID_CT_TST_INFO_DER: bytes = bytes.fromhex("060b2a864886f70d0109100104")
_OID_CONTENT_TYPE_DER: bytes = bytes.fromhex("06092a864886f70d010903")
_OID_MESSAGE_DIGEST_DER: bytes = bytes.fromhex("06092a864886f70d010904")
_OID_SIGNING_CERT_V2_DER: bytes = bytes.fromhex("060b2a864886f70d010910022f")
_OID_RSA_SHA256_DER: bytes = bytes.fromhex("06092a864886f70d01010b")
_OID_RSA_ENCRYPTION_DER: bytes = bytes.fromhex("06092a864886f70d010101")
_OID_ED25519_DER: bytes = bytes.fromhex("06032b6570")
_OID_EXT_KEY_USAGE_DER: bytes = bytes.fromhex("0603551d25")
_OID_KP_TIMESTAMPING_DER: bytes = bytes.fromhex("06082b06010505070308")
_OID_DEFAULT_TSA_POLICY_DER: bytes = bytes.fromhex("06092b0601040183b21b0f")
# EMSA-PKCS1-v1_5 SHA-256 DigestInfo prefix (RFC 8017 §9.2)
_PKCS1_SHA256_PREFIX: bytes = bytes.fromhex("3031300d060960864801650304020105000420")

_TZ_NY = ZoneInfo("America/New_York")
_TZ_SHANGHAI = ZoneInfo("Asia/Shanghai")
_EPOCH_DATE = dt.date(1970, 1, 1)

# Wire sentinel encoding a horizon that never traded / is unavailable on a given session (P0-B4-6)
HORIZON_MATURITY_UNAVAILABLE_SENTINEL: int = -(1 << 63)
_MAX_EXP_FINITE_LOG: float = math.log(sys.float_info.max)
_UNSPECIFIED: Any = object()

# Active-minute intraday horizon durations per Tier A `contracts.horizon_labels` (P0-B4-6)
_INTRADAY_ACTIVE_MINUTES: Mapping[HorizonId, int] = {
    HorizonId.H_1MIN: 1,
    HorizonId.H_5M: 5,
    HorizonId.H_15M: 15,
    HorizonId.H_30M: 30,
    HorizonId.H_1H: 60,
    HorizonId.H_4H: 240,
}
_MIN_INTRADAY_DURATION_NS: Mapping[HorizonId, int] = {
    h: mins * NS_PER_MINUTE for h, mins in _INTRADAY_ACTIVE_MINUTES.items()
}
_MULTIDAY_SESSION_OFFSETS_EQ: Mapping[HorizonId, int] = {
    HorizonId.H_1MTH: 21,
    HorizonId.H_3MTH: 63,
    HorizonId.H_1Y: 252,
}
_MULTIDAY_DAY_OFFSETS_CRYPTO: Mapping[HorizonId, int] = {
    HorizonId.H_1W: 7,
    HorizonId.H_1MTH: 30,
    HorizonId.H_3MTH: 90,
    HorizonId.H_1Y: 365,
}


def _market_local_date(market_id: MarketId, ts_ns: int) -> dt.date:
    sec = int(ts_ns) // 1_000_000_000
    utc_dt = dt.datetime.fromtimestamp(sec, tz=dt.UTC)
    if market_id == MarketId.US_EQ:
        return utc_dt.astimezone(_TZ_NY).date()
    if market_id == MarketId.CN_A:
        return utc_dt.astimezone(_TZ_SHANGHAI).date()
    return utc_dt.date()


def _is_exchange_session_date(market_id: MarketId, d: dt.date) -> bool:
    if market_id == MarketId.CRYPTO_24X7:
        return True
    if d.weekday() >= 5:
        return False
    if market_id == MarketId.US_EQ:
        return not is_us_nyse_holiday_date(d)
    return not is_cn_a_share_holiday_date(d)


def _advance_exchange_sessions(market_id: MarketId, d0: dt.date, n_sessions: int) -> dt.date:
    """Advance strictly `n_sessions >= 1` real exchange trading sessions after `d0`."""
    cur = d0
    rem = int(n_sessions)
    while rem > 0:
        cur = cur + dt.timedelta(days=1)
        if _is_exchange_session_date(market_id, cur):
            rem -= 1
    return cur


def _resolve_weekly_h7d_exchange_date(market_id: MarketId, d0: dt.date) -> dt.date:
    """Resolve Tier A exact 7-civil-day rolled-forward weekly exit date for equity sessions."""
    sess_epochs: list[int] = [_date_to_epoch_day(d0)]
    cur = d0
    for _ in range(45):
        cur = cur + dt.timedelta(days=1)
        if _is_exchange_session_date(market_id, cur):
            sess_epochs.append(_date_to_epoch_day(cur))
    ex_idx = resolve_weekly_h7d_exit_session_idx(sess_epochs, 0, civil_days=7)
    if ex_idx is None:
        raise LedgerClockError(f"Failed to resolve Tier A H_1W exit session from {d0.isoformat()}")
    return _EPOCH_DATE + dt.timedelta(days=int(sess_epochs[ex_idx]))


def _date_to_epoch_day(d: dt.date) -> int:
    return (d - _EPOCH_DATE).days


def _min_canonical_horizon_maturity(
    market_id: MarketId,
    market_open_ts_ns: int,
    market_close_ts_ns: int,
) -> dict[HorizonId, int | None]:
    """Compute canonical Tier A exchange-calendar exit/maturity timestamps for all 12 horizons.

    P0-B4-6:
    - Validates session endpoints `(market_open_ts_ns, market_close_ts_ns)` against Tier A
      `session_open_ts_ns` / `session_close_ts_ns` (preventing synthetic 1-minute `H_1D` sessions!).
    - Applies Tier A's pre-1992 `INTRADAY_ERA_START_TS_NS` (`ERA_ABSENT`) rule so pre-1992
      intraday horizons are strictly `None` / UNAVAILABLE!
    - Uses Tier A `resolve_intraday_active_window_ns` for `1m..4h`, respecting NYSE early closes
      (e.g. `2023-11-24`, 210 active min -> `H_4H` is explicitly `None` / UNAVAILABLE!) and
      `CN_A` lunch break (`09:30-11:30` + `13:00-15:00` -> `H_4H` ends at `15:00 CST`, NOT 13:30!).
    - Uses Tier A `resolve_weekly_h7d_exit_session_idx` (7 civil days rolled forward to the first
      open trading session `>= d0 + 7d`) for equity `H_1W`!
    """
    d0 = _market_local_date(market_id, market_open_ts_ns)
    if market_id != MarketId.CRYPTO_24X7:
        if not _is_exchange_session_date(market_id, d0):
            raise LedgerClockError(
                f"market_open_ts_ns falls on non-session date {d0.isoformat()} for {market_id.name}"
            )
        canon_open = session_open_ts_ns(market_id, _date_to_epoch_day(d0))
        canon_close = session_close_ts_ns(market_id, _date_to_epoch_day(d0))
        if market_open_ts_ns != canon_open:
            raise LedgerClockError(
                f"NON_CANONICAL_SESSION_OPEN: {market_id.name} {d0.isoformat()} requires "
                f"market_open_ts_ns={canon_open}, got {market_open_ts_ns}"
            )
        if market_close_ts_ns != canon_close:
            raise LedgerClockError(
                f"NON_CANONICAL_SESSION_CLOSE: {market_id.name} {d0.isoformat()} requires "
                f"market_close_ts_ns={canon_close}, got {market_close_ts_ns}"
            )
    else:
        if market_close_ts_ns < market_open_ts_ns + NS_PER_DAY:
            raise LedgerClockError(
                f"NON_CANONICAL_SESSION_CLOSE: {market_id.name} requires a full 24h session "
                f"(close >= open + 1d), got span={market_close_ts_ns - market_open_ts_ns} ns"
            )
    # Next trading session open for H_O2O (Friday -> Monday open, NEVER Saturday!)
    d_next = _advance_exchange_sessions(market_id, d0, 1)
    o2o_ts = max(
        session_open_ts_ns(market_id, _date_to_epoch_day(d_next)),
        market_close_ts_ns + 1,
    )
    out: dict[HorizonId, int | None] = {}
    pre_intraday_era = market_open_ts_ns < INTRADAY_ERA_START_TS_NS
    for h, active_min in _INTRADAY_ACTIVE_MINUTES.items():
        if pre_intraday_era:
            out[h] = None
            continue
        try:
            exit_ts = resolve_intraday_active_window_ns(market_id, market_open_ts_ns, active_min)
        except ValueError:
            out[h] = None
            continue
        if market_id != MarketId.CRYPTO_24X7 and exit_ts > market_close_ts_ns:
            out[h] = None
        else:
            out[h] = int(exit_ts)
    out[HorizonId.H_1D] = market_close_ts_ns
    out[HorizonId.H_O2O] = o2o_ts
    if market_id == MarketId.CRYPTO_24X7:
        for h, d_off in _MULTIDAY_DAY_OFFSETS_CRYPTO.items():
            d_ex = d0 + dt.timedelta(days=d_off)
            out[h] = max(
                session_close_ts_ns(market_id, _date_to_epoch_day(d_ex)),
                market_close_ts_ns + d_off * NS_PER_DAY,
            )
    else:
        d_1w = _resolve_weekly_h7d_exchange_date(market_id, d0)
        out[HorizonId.H_1W] = session_close_ts_ns(market_id, _date_to_epoch_day(d_1w))
        for h, s_off in _MULTIDAY_SESSION_OFFSETS_EQ.items():
            d_ex = _advance_exchange_sessions(market_id, d0, s_off)
            out[h] = session_close_ts_ns(market_id, _date_to_epoch_day(d_ex))
    return out


class PostOpenCommitError(ValueError):
    """Fail-closed error raised when a commitment violates `commit_ts + acc < market_open_ts`."""


class LedgerClockError(ValueError):
    """Fail-closed error raised when ledger timestamps move backward or invert."""


class PrematureRevealError(ValueError):
    """Fail-closed error raised when a post-close reveal precedes a horizon's maturity clock."""


class LedgerRecordKind(IntEnum):
    PREOPEN_COMMIT = 1
    POSTCLOSE_REVEAL = 2


def default_horizon_maturity_clocks(
    market_open_ts_ns: int,
    market_close_ts_ns: int,
    *,
    market_id: MarketId = MarketId.US_EQ,
) -> dict[HorizonId, int | None]:
    """Build canonical Tier A exchange-calendar maturity clocks for all 12 horizons (P0-B4-6).

    Unavailable horizons (such as `H_4H` on an NYSE 210-minute early-close session like
    `2023-11-24`) map explicitly to `None`!
    """
    o_ts = assert_utc_ns_int64(market_open_ts_ns, "market_open_ts_ns")
    c_ts = assert_utc_ns_int64(market_close_ts_ns, "market_close_ts_ns")
    if c_ts <= o_ts:
        raise LedgerClockError(
            f"market_close_ts_ns ({c_ts}) must be strictly > market_open_ts_ns ({o_ts})"
        )
    return _min_canonical_horizon_maturity(market_id, o_ts, c_ts)


def _validate_horizon_maturity_clocks(
    horizon_matured_ts_ns: Mapping[HorizonId, int | None],
    *,
    market_open_ts_ns: int,
    market_close_ts_ns: int,
    market_id: MarketId = MarketId.US_EQ,
) -> dict[HorizonId, int | None]:
    """Validate all 12 horizons against canonical Tier A exchange-calendar maturities (P0-B4-6)."""
    missing = [h for h in CANONICAL_12_HORIZONS if h not in horizon_matured_ts_ns]
    extra = [h for h in horizon_matured_ts_ns if h not in CANONICAL_12_HORIZONS]
    if missing or extra:
        raise ValueError(
            f"horizon_matured_ts_ns must cover exact CANONICAL_12_HORIZONS "
            f"(missing={missing}, extra={extra})"
        )
    floors = _min_canonical_horizon_maturity(market_id, market_open_ts_ns, market_close_ts_ns)
    out: dict[HorizonId, int | None] = {}
    for h in CANONICAL_12_HORIZONS:
        floor_h = floors[h]
        raw_val = horizon_matured_ts_ns[h]
        if floor_h is None:
            if raw_val is not None:
                raise LedgerClockError(
                    f"UNAVAILABLE_HORIZON_MATURITY_FORBIDDEN: horizon {h.name} did not trade / "
                    f"is unavailable for {market_id.name} session starting {market_open_ts_ns}; "
                    f"maturity must be None, got {raw_val}"
                )
            out[h] = None
            continue
        if raw_val is None:
            raise LedgerClockError(
                f"AVAILABLE_HORIZON_CANNOT_BE_UNAVAILABLE: horizon {h.name} requires maturity "
                f">= {floor_h} for {market_id.name}"
            )
        m_ts = assert_utc_ns_int64(raw_val, f"horizon_matured_ts_ns[{h.name}]")
        if m_ts < floor_h:
            raise LedgerClockError(
                f"Horizon {h.name} maturity ({m_ts}) < canonical Tier A exchange-calendar "
                f"maturity floor ({floor_h}) for {market_id.name}"
            )
        if market_id != MarketId.CRYPTO_24X7 and h not in _MIN_INTRADAY_DURATION_NS:
            m_date = _market_local_date(market_id, m_ts)
            if not _is_exchange_session_date(market_id, m_date):
                raise LedgerClockError(
                    f"Horizon {h.name} maturity ({m_date.isoformat()}) falls on non-session "
                    f"date for {market_id.name}"
                )
        out[h] = m_ts
    return out


def _assert_sha256_hex(val: str, name: str) -> str:
    s = str(val).strip().lower()
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"{name} must be a 64-character lowercase hex SHA-256 digest, got {val!r}")
    return s


def _tlv(tag: int, payload: bytes) -> bytes:
    return struct.pack("<HI", tag, len(payload)) + payload


def _enc_f64(val: float, name: str) -> bytes:
    v = assert_finite_fp64(val, name)
    return struct.pack("<d", 0.0 if v == 0.0 else v)


def _dec_f64(raw: bytes, name: str) -> float:
    if len(raw) != 8:
        raise ValueError(f"{name}: expected 8 bytes for f64, got {len(raw)}")
    (v,) = struct.unpack("<d", raw)
    if not math.isfinite(v):
        raise ValueError(f"{name}: non-finite float {v!r} forbidden in ledger wire bytes")
    if math.copysign(1.0, v) < 0.0 and v == 0.0:
        raise ValueError(f"{name}: non-canonical -0.0 forbidden in ledger wire bytes")
    return v


def _parse_tlv_map(
    buf: bytes, *, allowed_tags: frozenset[int], required_tags: frozenset[int], scope: str
) -> dict[int, bytes]:
    pos = 0
    end = len(buf)
    last_tag = -1
    out: dict[int, bytes] = {}
    while pos < end:
        if end - pos < 6:
            raise ValueError(f"{scope}: truncated TLV header at offset {pos}")
        tag, blen = struct.unpack_from("<HI", buf, pos)
        pos += 6
        if pos + blen > end:
            raise ValueError(f"{scope}: tag {tag:#06x} length {blen} overflows payload")
        if tag not in allowed_tags:
            raise ValueError(f"{scope}: unknown tag {tag:#06x}")
        if tag <= last_tag:
            raise ValueError(f"{scope}: non-ascending/duplicate tag {tag:#06x}")
        out[tag] = buf[pos : pos + blen]
        pos += blen
        last_tag = tag
    missing = sorted(required_tags - set(out.keys()))
    if missing:
        raise ValueError(f"{scope}: missing required tags {missing}")
    return out


# ---------------------------------------------------------------------------
# Pure-Stdlib ASN.1 DER Codec + RFC-3161 / RFC-5816 Cryptographic Verifier
# ---------------------------------------------------------------------------
def _der_len(length: int) -> bytes:
    if length < 0:
        raise ValueError("DER length must be >= 0")
    if length < 0x80:
        return bytes([length])
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _der_tlv(tag_byte: int, content: bytes) -> bytes:
    return bytes([tag_byte]) + _der_len(len(content)) + content


def _der_uint(value: int) -> bytes:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"DER unsigned integer must be non-negative int, got {value!r}")
    if value == 0:
        return _der_tlv(0x02, b"\x00")
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return _der_tlv(0x02, raw)


def _der_parse_one(buf: bytes, pos: int = 0) -> tuple[int, bytes, bytes, int]:
    """Parse one strict DER TLV element returning `(tag, full_tlv, content, next_pos)`."""
    n = len(buf)
    if pos >= n:
        raise ValueError("DER truncated before tag")
    tag = buf[pos]
    if (tag & 0x1F) == 0x1F:
        raise ValueError("DER high-tag-number form unsupported")
    if pos + 1 >= n:
        raise ValueError("DER truncated before length")
    first_len = buf[pos + 1]
    if first_len == 0x80:
        raise ValueError("DER indefinite length forbidden")
    if first_len < 0x80:
        length = first_len
        hdr_end = pos + 2
    else:
        num_oct = first_len & 0x7F
        if pos + 2 + num_oct > n:
            raise ValueError("DER truncated in long length")
        len_bytes = buf[pos + 2 : pos + 2 + num_oct]
        if len_bytes[0] == 0:
            raise ValueError("DER non-minimal length encoding")
        length = int.from_bytes(len_bytes, "big")
        if length < 0x80:
            raise ValueError("DER long form used for short length")
        hdr_end = pos + 2 + num_oct
    end = hdr_end + length
    if end > n:
        raise ValueError("DER element length overflows buffer")
    return tag, buf[pos:end], buf[hdr_end:end], end


def _der_parse_children(content: bytes) -> list[tuple[int, bytes, bytes]]:
    out: list[tuple[int, bytes, bytes]] = []
    pos = 0
    while pos < len(content):
        tag, full, body, pos = _der_parse_one(content, pos)
        out.append((tag, full, body))
    return out


def _der_decode_uint(content: bytes) -> int:
    if not content:
        raise ValueError("Empty DER INTEGER")
    if content[0] & 0x80:
        raise ValueError("Negative DER INTEGER unexpected for unsigned field")
    if len(content) > 1 and content[0] == 0 and (content[1] & 0x80) == 0:
        raise ValueError("Non-minimal DER INTEGER leading zero")
    return int.from_bytes(content, "big")


def _encode_generalized_time_utc(ts_ns: int) -> bytes:
    """Encode UTC nanoseconds as strict RFC 3161 DER GeneralizedTime (UTC Z)."""
    sec, rem_ns = divmod(int(ts_ns), 1_000_000_000)
    d = dt.datetime.fromtimestamp(sec, tz=dt.UTC)
    base = d.strftime("%Y%m%d%H%M%S")
    if rem_ns == 0:
        s = base + "Z"
    else:
        frac = f"{rem_ns:09d}".rstrip("0")
        s = f"{base}.{frac}Z"
    return _der_tlv(0x18, s.encode("ascii"))


def _decode_generalized_time_utc_ns(content: bytes) -> int:
    """Decode strict UTC DER GeneralizedTime `YYYYMMDDHHMMSS[.frac]Z` to int64 UTC ns."""
    s = content.decode("ascii")
    if not s.endswith("Z") or len(s) < 15:
        raise ValueError(f"Invalid RFC 3161 UTC GeneralizedTime: {s!r}")
    core = s[:-1]
    if "." in core:
        main_part, frac_part = core.split(".", 1)
        if not frac_part or not frac_part.isdigit() or len(frac_part) > 9:
            raise ValueError(f"Invalid fractional seconds in GeneralizedTime: {s!r}")
        if frac_part.endswith("0"):
            raise ValueError(f"Non-canonical trailing zero in DER GeneralizedTime: {s!r}")
        frac_ns = int(frac_part.ljust(9, "0"))
    else:
        main_part = core
        frac_ns = 0
    if len(main_part) != 14 or not main_part.isdigit():
        raise ValueError(f"Invalid GeneralizedTime date/time: {s!r}")
    d = dt.datetime(
        int(main_part[0:4]),
        int(main_part[4:6]),
        int(main_part[6:8]),
        int(main_part[8:10]),
        int(main_part[10:12]),
        int(main_part[12:14]),
        tzinfo=dt.UTC,
    )
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    delta = d - epoch
    sec_i = delta.days * 86_400 + delta.seconds
    return sec_i * 1_000_000_000 + frac_ns


def _decode_x509_time_utc_ns(tag: int, content: bytes) -> int:
    """Decode RFC 5280 UTCTime (0x17) or GeneralizedTime (0x18) to UTC int64 nanoseconds."""
    if tag == 0x18:
        return _decode_generalized_time_utc_ns(content)
    if tag != 0x17:
        raise ValueError(f"Unexpected X.509 time tag: 0x{tag:02x}")
    s = content.decode("ascii")
    if not s.endswith("Z") or len(s) != 13 or not s[:-1].isdigit():
        raise ValueError(f"Invalid X.509 UTCTime: {s!r}")
    yy = int(s[0:2])
    year = 2000 + yy if yy < 50 else 1900 + yy
    d = dt.datetime(
        year,
        int(s[2:4]),
        int(s[4:6]),
        int(s[6:8]),
        int(s[8:10]),
        int(s[10:12]),
        tzinfo=dt.UTC,
    )
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    delta = d - epoch
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000


@dataclass(frozen=True, slots=True)
class _ParsedX509Cert:
    serial_number: int
    issuer_der: bytes
    not_before_ns: int
    not_after_ns: int
    has_timestamping_eku: bool
    eku_critical: bool
    eku_oids: tuple[bytes, ...]
    spki_alg_oid: bytes | None
    rsa_pubkey: tuple[int, int] | None


def _parse_x509_cert_info(cert_der: bytes) -> _ParsedX509Cert:
    """Parse X.509 DER TBSCertificate: serial, issuer, validity, strict EKU & SPKI (P0-B4-4)."""
    tag, _, cert_body, end = _der_parse_one(cert_der, 0)
    if tag != 0x30 or end != len(cert_der):
        raise ValueError("Invalid X.509 certificate outer SEQUENCE")
    cert_elems = _der_parse_children(cert_body)
    if not cert_elems or cert_elems[0][0] != 0x30:
        raise ValueError("Missing TBSCertificate SEQUENCE")
    tbs_elems = _der_parse_children(cert_elems[0][2])
    idx = 0
    if tbs_elems and tbs_elems[0][0] == 0xA0:
        idx = 1  # explicit version [0]
    if len(tbs_elems) < idx + 6:
        raise ValueError("Truncated TBSCertificate fields")
    if tbs_elems[idx][0] != 0x02:
        raise ValueError("Missing TBSCertificate serialNumber")
    serial_number = _der_decode_uint(tbs_elems[idx][2])
    # idx+1 = signature AlgId, idx+2 = issuer Name SEQUENCE
    if tbs_elems[idx + 2][0] != 0x30:
        raise ValueError("Missing TBSCertificate issuer SEQUENCE")
    issuer_der = tbs_elems[idx + 2][1]
    # idx+3 = Validity SEQUENCE { notBefore, notAfter }
    if tbs_elems[idx + 3][0] != 0x30:
        raise ValueError("Missing TBSCertificate validity SEQUENCE")
    val_elems = _der_parse_children(tbs_elems[idx + 3][2])
    if len(val_elems) != 2:
        raise ValueError("Malformed TBSCertificate validity")
    not_before_ns = _decode_x509_time_utc_ns(val_elems[0][0], val_elems[0][2])
    not_after_ns = _decode_x509_time_utc_ns(val_elems[1][0], val_elems[1][2])

    rsa_pubkey: tuple[int, int] | None = None
    spki_alg_oid: bytes | None = None
    eku_critical = False
    eku_oids: tuple[bytes, ...] = ()
    saw_eku_ext = False
    for el_tag, _, el_body in tbs_elems[idx + 4 :]:
        if el_tag == 0x30 and spki_alg_oid is None:
            spki = _der_parse_children(el_body)
            if len(spki) == 2 and spki[0][0] == 0x30 and spki[1][0] == 0x03:
                alg_children = _der_parse_children(spki[0][2])
                if alg_children and alg_children[0][0] == 0x06:
                    spki_alg_oid = alg_children[0][1]
                    if spki_alg_oid == _OID_RSA_ENCRYPTION_DER:
                        bit_str = spki[1][2]
                        if len(bit_str) >= 2 and bit_str[0] == 0x00:
                            pk_tag, _, pk_body, pk_end = _der_parse_one(bit_str[1:], 0)
                            if pk_tag == 0x30 and pk_end == len(bit_str) - 1:
                                pk_elems = _der_parse_children(pk_body)
                                if (
                                    len(pk_elems) == 2
                                    and pk_elems[0][0] == 0x02
                                    and pk_elems[1][0] == 0x02
                                ):
                                    rsa_pubkey = (
                                        _der_decode_uint(pk_elems[0][2]),
                                        _der_decode_uint(pk_elems[1][2]),
                                    )
        elif el_tag == 0xA3:  # extensions [3] EXPLICIT SEQUENCE OF Extension
            ext_seq_tag, _, ext_seq_body, ext_end = _der_parse_one(el_body, 0)
            if ext_seq_tag == 0x30 and ext_end == len(el_body):
                for ext_tag, _, ext_body in _der_parse_children(ext_seq_body):
                    if ext_tag != 0x30:
                        continue
                    ext_fields = _der_parse_children(ext_body)
                    if ext_fields and ext_fields[0][1] == _OID_EXT_KEY_USAGE_DER:
                        if saw_eku_ext:
                            raise ValueError("Duplicate ExtendedKeyUsage extension in X.509 cert")
                        saw_eku_ext = True
                        # Extension ::= SEQUENCE { extnID OID, critical BOOLEAN DEFAULT FALSE,
                        #                          extnValue OCTET STRING }
                        if len(ext_fields) == 3:
                            if ext_fields[1][0] != 0x01 or len(ext_fields[1][2]) != 1:
                                raise ValueError("Malformed critical BOOLEAN in EKU extension")
                            crit_byte = ext_fields[1][2][0]
                            if crit_byte == 0xFF:
                                eku_critical = True
                            elif crit_byte == 0x00:
                                eku_critical = False
                            else:
                                raise ValueError("Non-canonical DER BOOLEAN in EKU extension")
                            extn_val = ext_fields[2]
                        elif len(ext_fields) == 2:
                            eku_critical = False
                            extn_val = ext_fields[1]
                        else:
                            raise ValueError("Malformed ExtendedKeyUsage Extension SEQUENCE")
                        if extn_val[0] != 0x04:
                            raise ValueError("ExtendedKeyUsage extnValue must be OCTET STRING")
                        eku_tag, _, eku_body, eku_end = _der_parse_one(extn_val[2], 0)
                        if eku_tag != 0x30 or eku_end != len(extn_val[2]):
                            raise ValueError("Malformed ExtendedKeyUsage KeyPurposeId SEQUENCE")
                        parsed_oids: list[bytes] = []
                        for oid_el in _der_parse_children(eku_body):
                            if oid_el[0] != 0x06:
                                raise ValueError("Non-OID entry inside ExtendedKeyUsage SEQUENCE")
                            parsed_oids.append(oid_el[1])
                        eku_oids = tuple(parsed_oids)

    # RFC 3161 §2.3: TSA certificate EKU MUST be critical AND contain ONLY id-kp-timeStamping!
    has_ts_eku = bool(eku_critical and eku_oids == (_OID_KP_TIMESTAMPING_DER,))

    return _ParsedX509Cert(
        serial_number=serial_number,
        issuer_der=issuer_der,
        not_before_ns=not_before_ns,
        not_after_ns=not_after_ns,
        has_timestamping_eku=has_ts_eku,
        eku_critical=eku_critical,
        eku_oids=eku_oids,
        spki_alg_oid=spki_alg_oid,
        rsa_pubkey=rsa_pubkey,
    )


def _extract_rsa_pubkey_from_x509_der(cert_der: bytes) -> tuple[int, int]:
    """Extract RSA `(modulus_n, exponent_e)` from an X.509 DER certificate SubjectPublicKeyInfo."""
    parsed = _parse_x509_cert_info(cert_der)
    if parsed.rsa_pubkey is None:
        raise ValueError("No RSA SubjectPublicKeyInfo found in X.509 certificate")
    return parsed.rsa_pubkey


def _verify_rsa_pkcs1_v15_sha256(message: bytes, signature: bytes, cert_der: bytes) -> bool:
    """Pure-stdlib RFC 8017 RSASSA-PKCS1-v1_5 SHA-256 signature verification."""
    try:
        n, e = _extract_rsa_pubkey_from_x509_der(cert_der)
        k = (n.bit_length() + 7) // 8
        if len(signature) != k or k < len(_PKCS1_SHA256_PREFIX) + 32 + 11:
            return False
        s_int = int.from_bytes(signature, "big")
        if s_int >= n:
            return False
        m_int = pow(s_int, e, n)
        em = m_int.to_bytes(k, "big")
        digest = hashlib.sha256(message).digest()
        t = _PKCS1_SHA256_PREFIX + digest
        ps_len = k - len(t) - 3
        expected_em = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + t
        return hmac.compare_digest(em, expected_em)
    except (ValueError, OverflowError, TypeError):
        return False


def build_rfc3161_timestamp_request_der(digest_bytes: bytes, *, nonce: int) -> bytes:
    """Encode a strictly compliant RFC-3161 ASN.1 DER `TimeStampReq` for a 32-byte SHA-256.

    P2-B4-1: Encodes arbitrary non-negative `nonce` minimally without 63-bit silent wrapping;
    rejects negative or boolean nonces fail-closed!
    """
    if len(digest_bytes) != 32:
        raise ValueError(f"RFC-3161 SHA-256 digest must be 32 bytes, got {len(digest_bytes)}")
    if isinstance(nonce, bool) or not isinstance(nonce, int) or nonce < 0:
        raise ValueError(f"RFC-3161 nonce must be non-negative int, got {nonce!r}")
    version = _der_uint(1)
    alg_id = _der_tlv(0x30, RFC3161_SHA256_OID_DER + b"\x05\x00")
    hashed_msg = _der_tlv(0x04, digest_bytes)
    msg_imprint = _der_tlv(0x30, alg_id + hashed_msg)
    nonce_der = _der_uint(nonce)
    cert_req = b"\x01\x01\xff"  # BOOLEAN TRUE
    return _der_tlv(0x30, version + msg_imprint + nonce_der + cert_req)


def _call_tsa_signature_verifier(
    verifier: Callable[..., bool],
    message: bytes,
    signature: bytes,
    cert_der: bytes,
    sig_alg_oid: bytes,
    digest_alg_oid: bytes,
) -> bool:
    """Invoke custom TSA signature verifier with declared algorithm OID binding (P0-B4-4)."""
    try:
        sig = inspect.signature(verifier)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        return bool(verifier(message, signature, cert_der, sig_alg_oid))
    kw_names = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    pos_count = sum(
        1
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if "sig_alg_oid" in kw_names or has_var_kw:
        kwargs: dict[str, Any] = {"sig_alg_oid": sig_alg_oid}
        if "digest_alg_oid" in kw_names or has_var_kw:
            kwargs["digest_alg_oid"] = digest_alg_oid
        return bool(verifier(message, signature, cert_der, **kwargs))
    if pos_count >= 5 or has_var_pos:
        return bool(verifier(message, signature, cert_der, sig_alg_oid, digest_alg_oid))
    if pos_count >= 4:
        return bool(verifier(message, signature, cert_der, sig_alg_oid))
    raise TypeError(
        "TSA_SIGNATURE_VERIFIER_MUST_BIND_ALGORITHM: custom signature_verifier must accept "
        "algorithm OID binding (message, signature, cert_der, sig_alg_oid[, digest_alg_oid])"
    )


def build_rfc3161_timestamp_response_der(
    *,
    digest_bytes: bytes,
    nonce: int,
    gen_time_ns: int,
    accuracy_ns: int | None,
    tsa_cert_der: bytes,
    signer_fn: Callable[[bytes], bytes],
    serial_number: int = 1,
    include_ess_cert_id_v2: bool = True,
    override_ess_cert_hash: bytes | None = None,
    override_sid_serial: int | None = None,
    sig_alg_oid_der: bytes = _OID_RSA_SHA256_DER,
) -> bytes:
    """Build a RFC-3161/5816 DER `TimeStampResp` with CMS `SignedData`, `TSTInfo`, & `ESSCertIDv2`.

    P0-B4-4: Populates real X.509 `IssuerAndSerialNumber` from `tsa_cert_der` into `SignerInfo.sid`
    and encodes explicit `Accuracy` (even `0` if `accuracy_ns=0`; omits ONLY if `accuracy_ns=None`).
    """
    if len(digest_bytes) != 32:
        raise ValueError("digest_bytes must be 32 bytes")
    if isinstance(nonce, bool) or not isinstance(nonce, int) or nonce < 0:
        raise ValueError("nonce must be non-negative int")
    if accuracy_ns is not None and (
        isinstance(accuracy_ns, bool) or not isinstance(accuracy_ns, int) or accuracy_ns < 0
    ):
        raise ValueError("accuracy_ns must be None or non-negative int")

    alg_sha256 = _der_tlv(0x30, RFC3161_SHA256_OID_DER + b"\x05\x00")
    msg_imprint = _der_tlv(0x30, alg_sha256 + _der_tlv(0x04, digest_bytes))
    gen_time_der = _encode_generalized_time_utc(gen_time_ns)

    # Accuracy ::= SEQUENCE { seconds INT OPTIONAL, [0] millis OPTIONAL, [1] micros OPTIONAL }
    if accuracy_ns is None:
        acc_der = b""
    else:
        total_us = (accuracy_ns + 999) // 1000
        acc_sec, rem_us = divmod(total_us, 1_000_000)
        acc_ms, acc_us = divmod(rem_us, 1_000)
        acc_parts = b""
        if acc_sec > 0 or (acc_ms == 0 and acc_us == 0):
            acc_parts += _der_uint(acc_sec)
        if acc_ms > 0:
            acc_parts += _der_tlv(0x80, _der_uint(acc_ms)[2:])
        if acc_us > 0:
            acc_parts += _der_tlv(0x81, _der_uint(acc_us)[2:])
        acc_der = _der_tlv(0x30, acc_parts)

    tst_info_der = _der_tlv(
        0x30,
        _der_uint(1)
        + _OID_DEFAULT_TSA_POLICY_DER
        + msg_imprint
        + _der_uint(serial_number)
        + gen_time_der
        + acc_der
        + _der_uint(nonce),
    )
    tst_digest = hashlib.sha256(tst_info_der).digest()

    # CMS SignedAttributes (RFC 5652 §5.4 + RFC 5816 ESSCertIDv2)
    attr_ct = _der_tlv(0x30, _OID_CONTENT_TYPE_DER + _der_tlv(0x31, _OID_CT_TST_INFO_DER))
    attr_md = _der_tlv(0x30, _OID_MESSAGE_DIGEST_DER + _der_tlv(0x31, _der_tlv(0x04, tst_digest)))
    attrs = [attr_ct, attr_md]
    if include_ess_cert_id_v2:
        cert_hash = (
            override_ess_cert_hash
            if override_ess_cert_hash is not None
            else hashlib.sha256(tsa_cert_der).digest()
        )
        # ESSCertIDv2 ::= SEQUENCE { hashAlgorithm DEFAULT sha256, certHash OCTET STRING }
        ess_cert_id_v2 = _der_tlv(0x30, _der_tlv(0x04, cert_hash))
        signing_cert_v2 = _der_tlv(0x30, _der_tlv(0x30, ess_cert_id_v2))
        attr_sc2 = _der_tlv(0x30, _OID_SIGNING_CERT_V2_DER + _der_tlv(0x31, signing_cert_v2))
        attrs.append(attr_sc2)
    # DER SET OF requires lexicographical sorting of encoded elements
    attrs_sorted = b"".join(sorted(attrs))
    signed_attrs_set_der = _der_tlv(0x31, attrs_sorted)
    signed_attrs_implicit_der = _der_tlv(0xA0, attrs_sorted)

    sig_bytes = bytes(signer_fn(signed_attrs_set_der))
    cert_info = _parse_x509_cert_info(tsa_cert_der)
    sid_serial = cert_info.serial_number if override_sid_serial is None else override_sid_serial
    sid_der = _der_tlv(0x30, cert_info.issuer_der + _der_uint(sid_serial))
    sig_alg_der = (
        _der_tlv(0x30, sig_alg_oid_der)
        if sig_alg_oid_der == _OID_ED25519_DER
        else _der_tlv(0x30, sig_alg_oid_der + b"\x05\x00")
    )
    signer_info_der = _der_tlv(
        0x30,
        _der_uint(1)
        + sid_der
        + alg_sha256
        + signed_attrs_implicit_der
        + sig_alg_der
        + _der_tlv(0x04, sig_bytes),
    )

    encap_content = _der_tlv(
        0x30, _OID_CT_TST_INFO_DER + _der_tlv(0xA0, _der_tlv(0x04, tst_info_der))
    )
    signed_data = _der_tlv(
        0x30,
        _der_uint(3)
        + _der_tlv(0x31, alg_sha256)
        + encap_content
        + _der_tlv(0xA0, tsa_cert_der)
        + _der_tlv(0x31, signer_info_der),
    )
    content_info = _der_tlv(0x30, _OID_SIGNED_DATA_DER + _der_tlv(0xA0, signed_data))
    pki_status_info = _der_tlv(0x30, _der_uint(0))  # granted
    return _der_tlv(0x30, pki_status_info + content_info)


@dataclass(frozen=True, slots=True)
class RFC3161VerificationResult:
    """Verified RFC-3161/5816 external TSA token metadata & pre-open proof result."""

    ok: bool
    reason: str
    gen_time_ns: int = 0
    accuracy_ns: int = 0
    nonce: int = 0
    tsa_cert_sha256: str = ""


def verify_rfc3161_timestamp_response(
    tsr_der: bytes,
    *,
    expected_digest: bytes,
    expected_nonce: int,
    market_open_ts_ns: int,
    trusted_tsa_certs_der: Sequence[bytes],
    signature_verifier: Callable[..., bool] | None = None,
    default_missing_accuracy_ns: int | None = None,
) -> RFC3161VerificationResult:
    """Cryptographically verify a RFC-3161/5816 `TimeStampResp` token against a pre-open cutoff.

    P0-B4-4 full CMS/TSA profile: verifies PKIStatus granted, CMS SignedData encapsulating TSTInfo,
    SHA-256 messageImprint, nonce match, explicit Accuracy (or caller policy), SignerInfo.sid
    IssuerAndSerialNumber match, SignerInfo digestAlgorithm & signatureAlgorithm, RFC 5816
    `ESSCertIDv2` cert hash, X.509 `id-kp-timeStamping` EKU, X.509 validity at `genTime`,
    CMS `SignedAttributes` signature over `TSTInfo`, and `genTime + accuracy < market_open_ts_ns`!
    """
    try:
        if len(expected_digest) != 32:
            return RFC3161VerificationResult(False, "INVALID_EXPECTED_DIGEST")
        if not trusted_tsa_certs_der:
            return RFC3161VerificationResult(False, "NO_TRUSTED_TSA_CERTS_PROVIDED")
        if default_missing_accuracy_ns is not None and (
            isinstance(default_missing_accuracy_ns, bool)
            or not isinstance(default_missing_accuracy_ns, int)
            or default_missing_accuracy_ns < 0
        ):
            return RFC3161VerificationResult(False, "INVALID_DEFAULT_MISSING_ACCURACY_POLICY")
        trusted_by_sha = {hashlib.sha256(c).digest(): c for c in trusted_tsa_certs_der}

        tag, _, resp_body, end = _der_parse_one(tsr_der, 0)
        if tag != 0x30 or end != len(tsr_der):
            return RFC3161VerificationResult(False, "INVALID_TSR_OUTER_SEQUENCE")
        resp_elems = _der_parse_children(resp_body)
        if len(resp_elems) < 2 or resp_elems[0][0] != 0x30 or resp_elems[1][0] != 0x30:
            return RFC3161VerificationResult(False, "MISSING_TIMESTAMP_TOKEN")

        status_elems = _der_parse_children(resp_elems[0][2])
        if not status_elems or status_elems[0][0] != 0x02:
            return RFC3161VerificationResult(False, "INVALID_PKI_STATUS_INFO")
        pki_status = _der_decode_uint(status_elems[0][2])
        if pki_status not in (0, 1):
            return RFC3161VerificationResult(False, f"TSA_STATUS_REJECTED:{pki_status}")

        # ContentInfo -> SignedData
        ci_elems = _der_parse_children(resp_elems[1][2])
        if len(ci_elems) != 2 or ci_elems[0][1] != _OID_SIGNED_DATA_DER or ci_elems[1][0] != 0xA0:
            return RFC3161VerificationResult(False, "INVALID_CMS_CONTENT_INFO")
        sd_tag, _, sd_body, sd_end = _der_parse_one(ci_elems[1][2], 0)
        if sd_tag != 0x30 or sd_end != len(ci_elems[1][2]):
            return RFC3161VerificationResult(False, "INVALID_CMS_SIGNED_DATA")
        sd_elems = _der_parse_children(sd_body)
        if len(sd_elems) < 4:
            return RFC3161VerificationResult(False, "TRUNCATED_SIGNED_DATA")

        # EncapsulatedContentInfo (index 2)
        eci_elems = _der_parse_children(sd_elems[2][2])
        if (
            len(eci_elems) != 2
            or eci_elems[0][1] != _OID_CT_TST_INFO_DER
            or eci_elems[1][0] != 0xA0
        ):
            return RFC3161VerificationResult(False, "INVALID_TST_INFO_ENCAPSULATION")
        os_tag, _, tst_info_der, os_end = _der_parse_one(eci_elems[1][2], 0)
        if os_tag != 0x04 or os_end != len(eci_elems[1][2]):
            return RFC3161VerificationResult(False, "INVALID_TST_INFO_OCTET_STRING")

        # Extract embedded certificates ([0]) and SignerInfos (last SET)
        embedded_certs: list[bytes] = []
        signer_infos_body: bytes | None = None
        for el_tag, _, el_body in sd_elems[3:]:
            if el_tag == 0xA0:
                pos = 0
                while pos < len(el_body):
                    _, cert_full, _, pos = _der_parse_one(el_body, pos)
                    embedded_certs.append(cert_full)
            elif el_tag == 0x31:
                signer_infos_body = el_body
        if signer_infos_body is None:
            return RFC3161VerificationResult(False, "MISSING_SIGNER_INFOS")
        si_list = _der_parse_children(signer_infos_body)
        if not si_list or si_list[0][0] != 0x30:
            return RFC3161VerificationResult(False, "MISSING_SIGNER_INFO")

        # Parse TSTInfo
        tst_tag, _, tst_body, tst_end = _der_parse_one(tst_info_der, 0)
        if tst_tag != 0x30 or tst_end != len(tst_info_der):
            return RFC3161VerificationResult(False, "INVALID_TST_INFO_DER")
        tst_elems = _der_parse_children(tst_body)
        if len(tst_elems) < 5:
            return RFC3161VerificationResult(False, "TRUNCATED_TST_INFO")
        if tst_elems[0][0] != 0x02 or _der_decode_uint(tst_elems[0][2]) != 1:
            return RFC3161VerificationResult(False, "INVALID_TST_INFO_VERSION")
        mi_elems = _der_parse_children(tst_elems[2][2])
        if len(mi_elems) != 2 or mi_elems[0][0] != 0x30 or mi_elems[1][0] != 0x04:
            return RFC3161VerificationResult(False, "INVALID_MESSAGE_IMPRINT")
        mi_alg = _der_parse_children(mi_elems[0][2])
        if not mi_alg or mi_alg[0][1] != RFC3161_SHA256_OID_DER:
            return RFC3161VerificationResult(False, "UNSUPPORTED_IMPRINT_HASH_ALG")
        if not hmac.compare_digest(mi_elems[1][2], expected_digest):
            return RFC3161VerificationResult(False, "TSA_IMPRINT_MISMATCH")
        if tst_elems[4][0] != 0x18:
            return RFC3161VerificationResult(False, "INVALID_TST_GENTIME_TAG")
        gen_time_ns = _decode_generalized_time_utc_ns(tst_elems[4][2])

        accuracy_ns: int | None = None
        found_nonce: int | None = None
        for opt_tag, _, opt_body in tst_elems[5:]:
            if opt_tag == 0x30:  # Accuracy
                acc_sec = 0
                acc_ms = 0
                acc_us = 0
                for a_tag, _, a_body in _der_parse_children(opt_body):
                    if a_tag == 0x02:
                        acc_sec = _der_decode_uint(a_body)
                    elif a_tag == 0x80:
                        acc_ms = _der_decode_uint(a_body)
                    elif a_tag == 0x81:
                        acc_us = _der_decode_uint(a_body)
                    else:
                        return RFC3161VerificationResult(False, "INVALID_ACCURACY_FIELD")
                accuracy_ns = acc_sec * 1_000_000_000 + acc_ms * 1_000_000 + acc_us * 1_000
            elif opt_tag == 0x02:  # Nonce
                found_nonce = _der_decode_uint(opt_body)
        if found_nonce is None or found_nonce != int(expected_nonce):
            return RFC3161VerificationResult(False, "TSA_NONCE_MISMATCH")
        # P0-B4-4: Absent Accuracy NEVER silently becomes 0 ns without explicit caller policy!
        if accuracy_ns is None:
            if default_missing_accuracy_ns is None:
                return RFC3161VerificationResult(False, "TSA_ACCURACY_MISSING_NO_POLICY")
            accuracy_ns = int(default_missing_accuracy_ns)

        # Parse SignerInfo: version(0), sid(1), digestAlgorithm(2), signedAttrs([0]), sigAlg, sig
        si_elems = _der_parse_children(si_list[0][2])
        if len(si_elems) < 6 or si_elems[0][0] != 0x02 or _der_decode_uint(si_elems[0][2]) != 1:
            return RFC3161VerificationResult(False, "INVALID_SIGNER_INFO_STRUCTURE")
        if si_elems[1][0] != 0x30:
            return RFC3161VerificationResult(False, "INVALID_SIGNER_SID_ISSUER_SERIAL")
        sid_elems = _der_parse_children(si_elems[1][2])
        if len(sid_elems) != 2 or sid_elems[0][0] != 0x30 or sid_elems[1][0] != 0x02:
            return RFC3161VerificationResult(False, "MALFORMED_ISSUER_AND_SERIAL")
        sid_issuer_der = sid_elems[0][1]
        sid_serial_int = _der_decode_uint(sid_elems[1][2])

        if si_elems[2][0] != 0x30:
            return RFC3161VerificationResult(False, "INVALID_SIGNER_DIGEST_ALG")
        dig_alg_elems = _der_parse_children(si_elems[2][2])
        if not dig_alg_elems or dig_alg_elems[0][1] != RFC3161_SHA256_OID_DER:
            return RFC3161VerificationResult(False, "UNSUPPORTED_SIGNER_DIGEST_ALG")

        signed_attrs_body: bytes | None = None
        sig_alg_oid: bytes | None = None
        sig_bytes: bytes | None = None
        for el_tag, _, el_body in si_elems[3:]:
            if el_tag == 0xA0 and signed_attrs_body is None:
                signed_attrs_body = el_body
            elif el_tag == 0x30 and sig_alg_oid is None:
                sa_elems = _der_parse_children(el_body)
                if sa_elems:
                    sig_alg_oid = sa_elems[0][1]
            elif el_tag == 0x04 and sig_bytes is None:
                sig_bytes = el_body
        if signed_attrs_body is None or sig_alg_oid is None or sig_bytes is None:
            return RFC3161VerificationResult(False, "MISSING_SIGNED_ATTRS_OR_SIGNATURE")
        if sig_alg_oid not in (_OID_RSA_SHA256_DER, _OID_RSA_ENCRYPTION_DER, _OID_ED25519_DER):
            return RFC3161VerificationResult(False, "UNSUPPORTED_SIGNER_SIG_ALG")

        saw_ct = False
        saw_md = False
        ess_cert_hash: bytes | None = None
        for attr_tag, _, attr_body in _der_parse_children(signed_attrs_body):
            if attr_tag != 0x30:
                return RFC3161VerificationResult(False, "INVALID_SIGNED_ATTR")
            a_parts = _der_parse_children(attr_body)
            if len(a_parts) != 2 or a_parts[1][0] != 0x31:
                return RFC3161VerificationResult(False, "INVALID_SIGNED_ATTR_SET")
            vals = _der_parse_children(a_parts[1][2])
            if not vals:
                return RFC3161VerificationResult(False, "EMPTY_SIGNED_ATTR_SET")
            oid_raw = a_parts[0][1]
            if oid_raw == _OID_CONTENT_TYPE_DER:
                if vals[0][1] != _OID_CT_TST_INFO_DER:
                    return RFC3161VerificationResult(False, "SIGNED_ATTR_CONTENT_TYPE_MISMATCH")
                saw_ct = True
            elif oid_raw == _OID_MESSAGE_DIGEST_DER:
                exp_md = hashlib.sha256(tst_info_der).digest()
                if vals[0][0] != 0x04 or not hmac.compare_digest(vals[0][2], exp_md):
                    return RFC3161VerificationResult(False, "SIGNED_ATTR_MESSAGE_DIGEST_MISMATCH")
                saw_md = True
            elif oid_raw == _OID_SIGNING_CERT_V2_DER:
                sc2_elems = _der_parse_children(vals[0][2])
                if not sc2_elems or sc2_elems[0][0] != 0x30:
                    return RFC3161VerificationResult(False, "INVALID_SIGNING_CERT_V2")
                cert_ids = _der_parse_children(sc2_elems[0][2])
                if not cert_ids or cert_ids[0][0] != 0x30:
                    return RFC3161VerificationResult(False, "EMPTY_ESS_CERT_ID_V2")
                ess_fields = _der_parse_children(cert_ids[0][2])
                # ESSCertIDv2: optional hashAlgorithm SEQUENCE (default SHA-256), then certHash
                if ess_fields[0][0] == 0x30:
                    ha = _der_parse_children(ess_fields[0][2])
                    if not ha or ha[0][1] != RFC3161_SHA256_OID_DER:
                        return RFC3161VerificationResult(False, "UNSUPPORTED_ESS_CERT_HASH_ALG")
                    if len(ess_fields) < 2 or ess_fields[1][0] != 0x04:
                        return RFC3161VerificationResult(False, "MISSING_ESS_CERT_HASH")
                    ess_cert_hash = ess_fields[1][2]
                elif ess_fields[0][0] == 0x04:
                    ess_cert_hash = ess_fields[0][2]
                else:
                    return RFC3161VerificationResult(False, "MALFORMED_ESS_CERT_ID_V2")

        if not (saw_ct and saw_md):
            return RFC3161VerificationResult(False, "MISSING_REQUIRED_CMS_SIGNED_ATTRS")
        if ess_cert_hash is None or len(ess_cert_hash) != 32:
            return RFC3161VerificationResult(False, "RFC5816_ESS_CERT_ID_V2_MISSING")
        if ess_cert_hash not in trusted_by_sha:
            return RFC3161VerificationResult(False, "RFC5816_ESS_CERT_ID_V2_UNTRUSTED_CERT")
        matched_cert = trusted_by_sha[ess_cert_hash]
        if embedded_certs and all(not hmac.compare_digest(c, matched_cert) for c in embedded_certs):
            return RFC3161VerificationResult(False, "RFC5816_ESS_CERT_ID_V2_MISMATCH")

        # P0-B4-4: Full RFC 3161 §2.3 & RFC 5652 §5.3 X.509 profile checks on matched TSA cert!
        cert_info = _parse_x509_cert_info(matched_cert)
        if sid_serial_int != cert_info.serial_number or not hmac.compare_digest(
            sid_issuer_der, cert_info.issuer_der
        ):
            return RFC3161VerificationResult(False, "TSA_SIGNER_SID_MISMATCH")
        if _OID_KP_TIMESTAMPING_DER not in cert_info.eku_oids:
            return RFC3161VerificationResult(False, "TSA_CERT_MISSING_TIMESTAMPING_EKU")
        if not cert_info.eku_critical:
            return RFC3161VerificationResult(False, "TSA_CERT_EKU_NOT_CRITICAL")
        if cert_info.eku_oids != (_OID_KP_TIMESTAMPING_DER,):
            return RFC3161VerificationResult(False, "TSA_CERT_EKU_NOT_SINGLE_PURPOSE")
        if not (cert_info.not_before_ns <= gen_time_ns <= cert_info.not_after_ns):
            return RFC3161VerificationResult(False, "TSA_CERT_NOT_VALID_AT_GENTIME")

        # Bind declared CMS signatureAlgorithm OID to X.509 SubjectPublicKeyInfo algorithm!
        if sig_alg_oid in (_OID_RSA_SHA256_DER, _OID_RSA_ENCRYPTION_DER):
            if cert_info.spki_alg_oid != _OID_RSA_ENCRYPTION_DER or cert_info.rsa_pubkey is None:
                return RFC3161VerificationResult(False, "TSA_SIG_ALG_KEY_TYPE_MISMATCH")
        elif sig_alg_oid == _OID_ED25519_DER:
            if cert_info.spki_alg_oid != _OID_ED25519_DER:
                return RFC3161VerificationResult(False, "TSA_SIG_ALG_KEY_TYPE_MISMATCH")
        else:
            return RFC3161VerificationResult(False, "UNSUPPORTED_SIGNER_SIG_ALG")

        signed_attrs_set_der = _der_tlv(0x31, signed_attrs_body)
        if signature_verifier is not None:
            sig_ok = _call_tsa_signature_verifier(
                signature_verifier,
                signed_attrs_set_der,
                sig_bytes,
                matched_cert,
                sig_alg_oid,
                RFC3161_SHA256_OID_DER,
            )
        elif sig_alg_oid in (_OID_RSA_SHA256_DER, _OID_RSA_ENCRYPTION_DER):
            sig_ok = _verify_rsa_pkcs1_v15_sha256(signed_attrs_set_der, sig_bytes, matched_cert)
        else:
            return RFC3161VerificationResult(False, "TSA_SIGNATURE_VERIFIER_REQUIRED_FOR_ALG")
        if not sig_ok:
            return RFC3161VerificationResult(False, "TSA_SIGNATURE_INVALID")

        if gen_time_ns + accuracy_ns >= int(market_open_ts_ns):
            return RFC3161VerificationResult(
                False,
                "TSA_GENTIME_PLUS_ACCURACY_POST_OPEN",
                gen_time_ns=gen_time_ns,
                accuracy_ns=accuracy_ns,
                nonce=found_nonce,
                tsa_cert_sha256=ess_cert_hash.hex(),
            )
        return RFC3161VerificationResult(
            True,
            "VERIFIED_EXTERNAL_TSA",
            gen_time_ns=gen_time_ns,
            accuracy_ns=accuracy_ns,
            nonce=found_nonce,
            tsa_cert_sha256=ess_cert_hash.hex(),
        )
    except Exception as exc:
        return RFC3161VerificationResult(False, f"RFC3161_PARSE_ERROR:{exc}")


# ---------------------------------------------------------------------------
# Official OpenTimestamps v1 Wire Serializer & Parser (P0-B4-4)
# ---------------------------------------------------------------------------
def _ots_encode_varuint(val: int) -> bytes:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"OTS varuint must be non-negative int, got {val!r}")
    out = bytearray()
    v = val
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _ots_decode_varuint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("OTS truncated varuint")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("OTS varuint overflow")


def _build_ots_v1_commitment_bytes(
    digest_bytes: bytes,
    *,
    calendar_uri: bytes = _DEFAULT_OTS_CALENDAR_URI,
    bitcoin_block_height: int | None = None,
) -> tuple[bytes, str]:
    """Encode a valid official OpenTimestamps v1 `.ots` detached timestamp proof.

    Wire format matches `python-opentimestamps`:
      MAGIC(31B) | version(0x01) | OpSHA256(0x08) | file_digest(32B) |
      OpAppend(0xF0) varuint(len(salt)) salt | OpSHA256(0x08) |
      AttestationTag(0x00) | 8B tag | varuint(len(payload)) payload.
    """
    if len(digest_bytes) != 32:
        raise ValueError("OTS SHA-256 digest must be 32 bytes")
    salt = hashlib.sha256(_DOMAIN_OTS_SALT + digest_bytes).digest()[:16]
    leaf = hashlib.sha256(digest_bytes + salt).digest()
    if bitcoin_block_height is not None:
        att_tag = OTS_BITCOIN_ATTESTATION_TAG
        att_payload = _ots_encode_varuint(int(bitcoin_block_height))
    else:
        att_tag = OTS_PENDING_ATTESTATION_TAG
        att_payload = _ots_encode_varuint(len(calendar_uri)) + calendar_uri

    proof = (
        OTS_V1_HEADER_MAGIC
        + _ots_encode_varuint(1)
        + b"\x08"  # File hash op: OpSHA256
        + digest_bytes
        + b"\xf0"  # OpAppend
        + _ots_encode_varuint(len(salt))
        + salt
        + b"\x08"  # OpSHA256 -> child Timestamp begins immediately with attestation!
        + b"\x00"  # Attestation marker
        + att_tag
        + _ots_encode_varuint(len(att_payload))
        + att_payload
    )
    return proof, leaf.hex()


def _extract_bitcoin_merkle_root(header_or_root: bytes) -> bytes:
    """Accept either an 80-byte raw Bitcoin block header (merkle root at [36:68]) or 32B root."""
    if len(header_or_root) == 80:
        return header_or_root[36:68]
    if len(header_or_root) == 32:
        return header_or_root
    raise ValueError(
        "Trusted Bitcoin block header must be 80B header or 32B Merkle root, "
        f"got {len(header_or_root)}B"
    )


def parse_ots_v1_proof(
    ots_bytes: bytes,
    *,
    trusted_bitcoin_headers: Mapping[int, bytes] | None = None,
) -> dict[str, Any]:
    """Parse & validate an official OpenTimestamps v1 detached proof byte stream.

    P0-B4-4: NEVER assigns `BITCOIN_BLOCK_ATTESTED` from a height-only claim! Only reports
    `BITCOIN_BLOCK_ATTESTED` when `trusted_bitcoin_headers` provides the block's 80-byte header
    or 32-byte Merkle root AND the walked OTS operation leaf equals that exact Merkle root!
    """
    if not ots_bytes.startswith(OTS_V1_HEADER_MAGIC):
        raise ValueError("Invalid OpenTimestamps v1 header magic")
    pos = len(OTS_V1_HEADER_MAGIC)
    version, pos = _ots_decode_varuint(ots_bytes, pos)
    if version != 1:
        raise ValueError(f"Unsupported OTS version: {version}")
    if pos >= len(ots_bytes) or ots_bytes[pos] != 0x08:
        raise ValueError("Expected OpSHA256 (0x08) file hash operation")
    pos += 1
    if pos + 32 > len(ots_bytes):
        raise ValueError("Truncated OTS 32-byte file digest")
    file_digest = ots_bytes[pos : pos + 32]
    pos += 32

    attestations: list[dict[str, Any]] = []

    def _walk(msg: bytes, cur: int) -> int:
        if cur >= len(ots_bytes):
            raise ValueError("Unexpected EOF in OTS timestamp tree")
        tag = ots_bytes[cur]
        cur += 1
        if tag == 0xFF:
            cur = _walk(msg, cur)
            return _walk(msg, cur)
        if tag == 0x00:
            if cur + 8 > len(ots_bytes):
                raise ValueError("Truncated OTS attestation tag")
            att_tag = ots_bytes[cur : cur + 8]
            cur += 8
            plen, cur = _ots_decode_varuint(ots_bytes, cur)
            if cur + plen > len(ots_bytes):
                raise ValueError("Truncated OTS attestation payload")
            payload = ots_bytes[cur : cur + plen]
            cur += plen
            if att_tag == OTS_PENDING_ATTESTATION_TAG:
                ulen, p0 = _ots_decode_varuint(payload, 0)
                if p0 + ulen != len(payload):
                    raise ValueError("Malformed OTS PendingAttestation URI length")
                uri = payload[p0 : p0 + ulen].decode("ascii")
                attestations.append(
                    {
                        "kind": "PENDING_OTS_ATTESTATION",
                        "uri": uri,
                        "commitment_hex": msg.hex(),
                        "merkle_root_verified": False,
                    }
                )
            elif att_tag == OTS_BITCOIN_ATTESTATION_TAG:
                height, p0 = _ots_decode_varuint(payload, 0)
                if p0 != len(payload):
                    raise ValueError("Malformed OTS BitcoinBlockHeaderAttestation")
                verified = False
                if trusted_bitcoin_headers is not None and height in trusted_bitcoin_headers:
                    expected_root = _extract_bitcoin_merkle_root(trusted_bitcoin_headers[height])
                    verified = hmac.compare_digest(msg, expected_root)
                attestations.append(
                    {
                        "kind": (
                            "BITCOIN_BLOCK_ATTESTED"
                            if verified
                            else "UNVERIFIED_BITCOIN_HEADER_CLAIM"
                        ),
                        "block_height": height,
                        "commitment_hex": msg.hex(),
                        "merkle_root_verified": verified,
                    }
                )
            else:
                raise ValueError(f"Unrecognized OTS attestation tag: {att_tag.hex()}")
            return cur
        if tag == 0x08:  # OpSHA256
            return _walk(hashlib.sha256(msg).digest(), cur)
        if tag == 0xF0:  # OpAppend
            alen, cur = _ots_decode_varuint(ots_bytes, cur)
            if cur + alen > len(ots_bytes):
                raise ValueError("Truncated OTS OpAppend operand")
            arg = ots_bytes[cur : cur + alen]
            return _walk(msg + arg, cur + alen)
        if tag == 0xF1:  # OpPrepend
            plen2, cur = _ots_decode_varuint(ots_bytes, cur)
            if cur + plen2 > len(ots_bytes):
                raise ValueError("Truncated OTS OpPrepend operand")
            arg = ots_bytes[cur : cur + plen2]
            return _walk(arg + msg, cur + plen2)
        raise ValueError(f"Unrecognized OTS operation tag: 0x{tag:02x}")

    end_pos = _walk(file_digest, pos)
    if end_pos != len(ots_bytes):
        raise ValueError("Trailing bytes after OTS timestamp tree")
    if not attestations:
        raise ValueError("OTS proof contains zero attestations")
    return {
        "version": version,
        "file_digest_hex": file_digest.hex(),
        "merkle_leaf_sha256": attestations[0]["commitment_hex"],
        "attestations": attestations,
    }


# ---------------------------------------------------------------------------
# IETF RFC 9162 Domain-Separated Append-Only Merkle Tree (0x00 / 0x01)
# ---------------------------------------------------------------------------
def _largest_pow2_lt(n: int) -> int:
    return 1 << ((n - 1).bit_length() - 1)


def rfc9162_leaf_hash(data: bytes) -> bytes:
    """RFC 9162 §2.1.1 leaf hash: `SHA-256(0x00 || data)`."""
    return hashlib.sha256(b"\x00" + data).digest()


def rfc9162_node_hash(left: bytes, right: bytes) -> bytes:
    """RFC 9162 §2.1.1 internal node hash: `SHA-256(0x01 || left || right)`."""
    return hashlib.sha256(b"\x01" + left + right).digest()


def rfc9162_merkle_tree_hash(leaves: Sequence[bytes]) -> bytes:
    """RFC 9162 §2.1.1 recursive Merkle Tree Hash (MTH) over raw leaf byte entries."""
    n = len(leaves)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return rfc9162_leaf_hash(leaves[0])
    k = _largest_pow2_lt(n)
    return rfc9162_node_hash(
        rfc9162_merkle_tree_hash(leaves[:k]),
        rfc9162_merkle_tree_hash(leaves[k:]),
    )


def rfc9162_inclusion_proof(leaves: Sequence[bytes], index: int) -> tuple[bytes, ...]:
    """RFC 9162 §2.1.3.1 inclusion proof `PATH(index, D[0:n])`."""
    n = len(leaves)
    if index < 0 or index >= n:
        raise IndexError(f"index={index} out of range for tree_size={n}")
    if n == 1:
        return ()
    k = _largest_pow2_lt(n)
    if index < k:
        return rfc9162_inclusion_proof(leaves[:k], index) + (rfc9162_merkle_tree_hash(leaves[k:]),)
    return rfc9162_inclusion_proof(leaves[k:], index - k) + (rfc9162_merkle_tree_hash(leaves[:k]),)


def verify_rfc9162_inclusion_proof(
    leaf_data: bytes,
    index: int,
    tree_size: int,
    proof: Sequence[bytes],
    expected_root: bytes,
) -> bool:
    """RFC 9162 §2.1.3.2 audit-path inclusion proof verification."""
    if tree_size <= 0 or index < 0 or index >= tree_size or len(expected_root) != 32:
        return False
    fn = index
    sn = tree_size - 1
    r = rfc9162_leaf_hash(leaf_data)
    for p in proof:
        if len(p) != 32 or sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            r = rfc9162_node_hash(p, r)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            r = rfc9162_node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and hmac.compare_digest(r, expected_root)


def _rfc9162_subproof(m: int, leaves: Sequence[bytes], b: bool) -> tuple[bytes, ...]:
    n = len(leaves)
    if m == n:
        return () if b else (rfc9162_merkle_tree_hash(leaves),)
    k = _largest_pow2_lt(n)
    if m <= k:
        return _rfc9162_subproof(m, leaves[:k], b) + (rfc9162_merkle_tree_hash(leaves[k:]),)
    return _rfc9162_subproof(m - k, leaves[k:], False) + (rfc9162_merkle_tree_hash(leaves[:k]),)


def rfc9162_consistency_proof(leaves: Sequence[bytes], first_size: int) -> tuple[bytes, ...]:
    """RFC 9162 §2.1.4.1 append-only consistency proof from `first_size` to `len(leaves)`."""
    n = len(leaves)
    if first_size <= 0 or first_size > n:
        raise ValueError(f"first_size={first_size} must satisfy 1 <= first_size <= {n}")
    return _rfc9162_subproof(first_size, leaves, True)


def verify_rfc9162_consistency_proof(
    first_size: int,
    second_size: int,
    first_root: bytes,
    second_root: bytes,
    proof: Sequence[bytes],
) -> bool:
    """RFC 9162 §2.1.4.2 append-only consistency proof verification."""
    if (
        first_size <= 0
        or second_size < first_size
        or len(first_root) != 32
        or len(second_root) != 32
    ):
        return False
    if first_size == second_size:
        return len(proof) == 0 and hmac.compare_digest(first_root, second_root)
    p_list = list(proof)
    if (first_size & (first_size - 1)) == 0:
        p_list = [first_root, *p_list]
    if not p_list or any(len(p) != 32 for p in p_list):
        return False
    fn = first_size - 1
    sn = second_size - 1
    while (fn & 1) == 1:
        fn >>= 1
        sn >>= 1
    fr = p_list[0]
    sr = p_list[0]
    for c in p_list[1:]:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            fr = rfc9162_node_hash(c, fr)
            sr = rfc9162_node_hash(c, sr)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            sr = rfc9162_node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    return sn == 0 and hmac.compare_digest(fr, first_root) and hmac.compare_digest(sr, second_root)


# ---------------------------------------------------------------------------
# Ledger Data Contracts & Exact Absorbing WWZ26 Transition
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class WWZ26AuditState:
    """Serializable snapshot of the sequential WWZ26 risk process with absorbing zero/inf flags."""

    wealth: float = 1.0
    log_wealth: float = 0.0
    n_active_bets: int = 0
    rejected: bool = False
    delta: float = 0.05
    p_tail: float = 0.05
    absorbing_zero: bool = False
    absorbing_inf: bool = False

    def __post_init__(self) -> None:
        for bname, bval in (
            ("rejected", self.rejected),
            ("absorbing_zero", self.absorbing_zero),
            ("absorbing_inf", self.absorbing_inf),
        ):
            if type(bval) is not bool:
                raise TypeError(
                    f"WWZ26AuditState.{bname} must be strict bool, got {type(bval).__name__}"
                )
        if type(self.n_active_bets) is not int:
            raise TypeError(
                "WWZ26AuditState.n_active_bets must be strict int, "
                f"got {type(self.n_active_bets).__name__}"
            )
        w = assert_finite_fp64(self.wealth, "wealth")
        assert_finite_fp64(self.log_wealth, "log_wealth")
        d = assert_finite_fp64(self.delta, "delta")
        pt = assert_finite_fp64(self.p_tail, "p_tail")
        if w < 0.0:
            raise ValueError(f"WWZ26 wealth must be >= 0, got {w}")
        if self.n_active_bets < 0:
            raise ValueError(f"n_active_bets must be >= 0, got {self.n_active_bets}")
        if not (0.0 < d < 1.0) or not (0.0 < pt < 1.0):
            raise ValueError(f"delta and p_tail must lie in (0, 1), got delta={d}, p_tail={pt}")
        if self.absorbing_zero and self.absorbing_inf:
            raise ValueError("WWZ26AuditState cannot be both absorbing_zero and absorbing_inf")

    def encode(self) -> bytes:
        flags = (
            (1 if self.rejected else 0)
            | (2 if self.absorbing_zero else 0)
            | (4 if self.absorbing_inf else 0)
        )
        return (
            _enc_f64(self.wealth, "wealth")
            + _enc_f64(self.log_wealth, "log_wealth")
            + struct.pack("<IB", int(self.n_active_bets), flags)
            + _enc_f64(self.delta, "delta")
            + _enc_f64(self.p_tail, "p_tail")
        )

    @classmethod
    def decode(cls, raw: bytes) -> WWZ26AuditState:
        if len(raw) != 37:
            raise ValueError(f"WWZ26AuditState expects 37 bytes, got {len(raw)}")
        wealth = _dec_f64(raw[0:8], "wealth")
        log_wealth = _dec_f64(raw[8:16], "log_wealth")
        n_bets, flags = struct.unpack_from("<IB", raw, 16)
        if (flags & ~0x07) != 0:
            raise ValueError(f"invalid WWZ26 status flags: {flags}")
        delta = _dec_f64(raw[21:29], "delta")
        p_tail = _dec_f64(raw[29:37], "p_tail")
        return cls(
            wealth=wealth,
            log_wealth=log_wealth,
            n_active_bets=int(n_bets),
            rejected=bool(flags & 1),
            delta=delta,
            p_tail=p_tail,
            absorbing_zero=bool(flags & 2),
            absorbing_inf=bool(flags & 4),
        )


def _advance_wwz26_state_log(prior: WWZ26AuditState, log_e: float) -> WWZ26AuditState:
    """Single canonical exact log-space WWZ26 transition shared by ledger, replay, & OOD control.

    P0-B4-7 & P1-B4-15:
    - Consumes Tier A's exact log-space factor `log_e` from `_wwz26_e_value_and_log` so a
      mathematically FINITE factor exceeding `DBL_MAX` (e.g. `2**1025`, `log_e = 710.47586...`)
      updates finite `log_wealth` with `absorbing_inf=False` (NEVER falsely entering the
      permanent mathematical `+inf` absorbing state!).
    - Only mathematical `log_e == +inf` (`ES == VaR` with `loss > VaR, gamma > 0`) enters
      `absorbing_inf=True`; only mathematical `log_e == -inf` (`e == 0`) enters
      `absorbing_zero=True`. First absorbing state ALWAYS wins!
    - Preserves representable finite `wealth = math.exp(new_lw)` all the way through
      `sys.float_info.max` (e.g., `log_wealth=691, e=1 -> wealth=1.2516604178166148e+300`!).
    """
    if math.isnan(log_e):
        raise ValueError("NaN log_e forbidden in WWZ26 transition")
    log_thresh = -math.log(prior.delta)
    if prior.absorbing_inf:
        return WWZ26AuditState(
            wealth=sys.float_info.max,
            log_wealth=max(prior.log_wealth, _MAX_EXP_FINITE_LOG),
            n_active_bets=prior.n_active_bets + 1,
            rejected=True,
            delta=prior.delta,
            p_tail=prior.p_tail,
            absorbing_zero=False,
            absorbing_inf=True,
        )
    if prior.absorbing_zero or (math.isinf(log_e) and log_e < 0.0):
        return WWZ26AuditState(
            wealth=0.0,
            log_wealth=-1e9,
            n_active_bets=prior.n_active_bets + 1,
            rejected=prior.rejected,
            delta=prior.delta,
            p_tail=prior.p_tail,
            absorbing_zero=True,
            absorbing_inf=False,
        )
    if math.isinf(log_e) and log_e > 0.0:
        return WWZ26AuditState(
            wealth=sys.float_info.max,
            log_wealth=_MAX_EXP_FINITE_LOG,
            n_active_bets=prior.n_active_bets + 1,
            rejected=True,
            delta=prior.delta,
            p_tail=prior.p_tail,
            absorbing_zero=False,
            absorbing_inf=True,
        )
    new_lw = prior.log_wealth + float(log_e)
    if not math.isfinite(new_lw):
        # Only possible if accumulated finite log_wealth itself overflows float64 (~1.8e308)
        new_lw = sys.float_info.max if new_lw > 0.0 else -sys.float_info.max
    if new_lw >= _MAX_EXP_FINITE_LOG:
        try:
            new_w = math.exp(new_lw)
        except OverflowError:
            new_w = sys.float_info.max
    elif new_lw > -745.1332191019412:
        new_w = math.exp(new_lw)
    else:
        new_w = 0.0
    new_rej = prior.rejected or (new_lw >= log_thresh)
    return WWZ26AuditState(
        wealth=new_w,
        log_wealth=new_lw,
        n_active_bets=prior.n_active_bets + 1,
        rejected=new_rej,
        delta=prior.delta,
        p_tail=prior.p_tail,
        absorbing_zero=False,
        absorbing_inf=False,
    )


def _advance_wwz26_state(prior: WWZ26AuditState, e_step: float) -> WWZ26AuditState:
    """Convenience wrapper converting a scalar WWZ26 e-value to exact log-space transition."""
    if math.isnan(e_step) or e_step < 0.0:
        raise ValueError(f"Invalid WWZ26 e_step: {e_step!r}")
    if e_step == 0.0:
        return _advance_wwz26_state_log(prior, -math.inf)
    if math.isinf(e_step):
        return _advance_wwz26_state_log(prior, math.inf)
    return _advance_wwz26_state_log(prior, math.log(e_step))


class _WWZ26ExactTracker:
    """P1-B4-15: Exact Tier A rational/high-precision WWZ26 wealth & boundary tracker.

    Mirrors `certification_v15._run_wwz26_e_process` line-for-line so boundary points like
    `wealth = 16` vs `delta = nextafter(1/16, 0)` NEVER falsely reject from scalar log rounding!
    """

    def __init__(self, initial: WWZ26AuditState) -> None:
        self.state: WWZ26AuditState = initial
        self.lw_sum: float = float(initial.log_wealth)
        self.lw_comp: float = 0.0
        self.exact_thresh: Fraction = Fraction(1) / Fraction(float(initial.delta))
        self.dec_thresh: Decimal = _fraction_to_decimal(self.exact_thresh)
        self.log_thresh: float = -math.log(float(initial.delta))
        self._max_exact_bits: int = 4096
        if initial.absorbing_zero:
            self.exact_w: Fraction | None = Fraction(0)
            self.dec_w: Decimal | None = None
            self.active_factors: list[Fraction] = []
            self.exact_anchored: bool = True
        elif initial.absorbing_inf:
            self.exact_w = None
            self.dec_w = None
            self.active_factors = []
            self.exact_anchored = True
        elif initial.n_active_bets == 0 and initial.wealth == 1.0 and initial.log_wealth == 0.0:
            self.exact_w = Fraction(1)
            self.dec_w = None
            self.active_factors = []
            self.exact_anchored = True
        else:
            # Seeded from an already-evolved snapshot without prior factor history
            self.exact_w = None
            self.dec_w = None
            self.active_factors = []
            self.exact_anchored = False

    def advance_bet(
        self,
        *,
        loss: float,
        var_loss: float,
        es_loss: float,
        gamma: float,
    ) -> tuple[float, WWZ26AuditState]:
        """Advance one WWZ26 bet using Tier A exact factor & boundary comparison."""
        prior = self.state
        ev_disp, log_e = _wwz26_e_value_and_log(
            loss=loss,
            var_loss=var_loss,
            es_loss=es_loss,
            p_tail=prior.p_tail,
            gamma=gamma,
        )
        if math.isnan(ev_disp) or math.isnan(log_e):
            raise ValueError(f"NaN WWZ26 e-value ({ev_disp}, {log_e})")

        if prior.absorbing_inf:
            self.state = WWZ26AuditState(
                wealth=sys.float_info.max,
                log_wealth=max(prior.log_wealth, _MAX_EXP_FINITE_LOG),
                n_active_bets=prior.n_active_bets + 1,
                rejected=True,
                delta=prior.delta,
                p_tail=prior.p_tail,
                absorbing_zero=False,
                absorbing_inf=True,
            )
            return ev_disp, self.state

        if prior.absorbing_zero or (math.isinf(log_e) and log_e < 0.0):
            self.exact_w = Fraction(0)
            self.dec_w = None
            self.state = WWZ26AuditState(
                wealth=0.0,
                log_wealth=-1e9,
                n_active_bets=prior.n_active_bets + 1,
                rejected=prior.rejected,
                delta=prior.delta,
                p_tail=prior.p_tail,
                absorbing_zero=True,
                absorbing_inf=False,
            )
            return ev_disp, self.state

        if math.isinf(log_e) and log_e > 0.0:
            self.exact_w = None
            self.dec_w = None
            self.state = WWZ26AuditState(
                wealth=sys.float_info.max,
                log_wealth=_MAX_EXP_FINITE_LOG,
                n_active_bets=prior.n_active_bets + 1,
                rejected=True,
                delta=prior.delta,
                p_tail=prior.p_tail,
                absorbing_zero=False,
                absorbing_inf=True,
            )
            return ev_disp, self.state

        # Neumaier compensated log-wealth accumulation (identical to Tier A)
        tmp = self.lw_sum + float(log_e)
        if abs(self.lw_sum) >= abs(float(log_e)):
            self.lw_comp += (self.lw_sum - tmp) + float(log_e)
        else:
            self.lw_comp += (float(log_e) - tmp) + self.lw_sum
        self.lw_sum = tmp
        cur_lw = self.lw_sum + self.lw_comp
        if not math.isfinite(cur_lw):
            cur_lw = sys.float_info.max if cur_lw > 0.0 else -sys.float_info.max

        if self.exact_anchored:
            fq = _wwz26_exact_factor_fraction(
                float(loss),
                float(var_loss),
                float(es_loss),
                p_tail=prior.p_tail,
                gamma=float(gamma),
            )
            if fq is not None:
                self.active_factors.append(fq)
                if self.exact_w is not None:
                    cand_w = self.exact_w * fq
                    if cand_w.numerator.bit_length() + cand_w.denominator.bit_length() <= (
                        self._max_exact_bits
                    ):
                        self.exact_w = cand_w
                    else:
                        with localcontext() as ctx:
                            ctx.prec = _HIGH_PREC_DEC_DIGITS
                            ctx.Emax = _HIGH_PREC_DEC_EMAX
                            ctx.Emin = _HIGH_PREC_DEC_EMIN
                            self.dec_w = _fraction_to_decimal(self.exact_w) * _fraction_to_decimal(
                                fq
                            )
                        self.exact_w = None
                elif self.dec_w is not None:
                    with localcontext() as ctx:
                        ctx.prec = _HIGH_PREC_DEC_DIGITS
                        ctx.Emax = _HIGH_PREC_DEC_EMAX
                        ctx.Emin = _HIGH_PREC_DEC_EMIN
                        self.dec_w = self.dec_w * _fraction_to_decimal(fq)

        if self.exact_anchored and self.exact_w is not None:
            raw_w = _fraction_to_fp64(self.exact_w)
            new_w = sys.float_info.max if math.isinf(raw_w) else raw_w
            crossed_now = self.exact_w >= self.exact_thresh
        elif self.exact_anchored and self.dec_w is not None:
            raw_w = _decimal_to_fp64(self.dec_w)
            with localcontext() as ctx:
                ctx.prec = _HIGH_PREC_DEC_DIGITS
                ctx.Emax = _HIGH_PREC_DEC_EMAX
                ctx.Emin = _HIGH_PREC_DEC_EMIN
                near_bdry = abs(self.dec_w - self.dec_thresh) <= self.dec_thresh * Decimal("1e-130")
            if near_bdry:
                w_full = _balanced_fraction_prod(self.active_factors)
                raw_w = _fraction_to_fp64(w_full)
                crossed_now = w_full >= self.exact_thresh
            else:
                crossed_now = self.dec_w >= self.dec_thresh
            new_w = sys.float_info.max if math.isinf(raw_w) else raw_w
        else:
            if cur_lw >= _MAX_EXP_FINITE_LOG:
                try:
                    new_w = math.exp(cur_lw)
                except OverflowError:
                    new_w = sys.float_info.max
            elif cur_lw > -745.1332191019412:
                new_w = math.exp(cur_lw)
            else:
                new_w = 0.0
            crossed_now = cur_lw >= self.log_thresh

        self.state = WWZ26AuditState(
            wealth=new_w,
            log_wealth=cur_lw,
            n_active_bets=prior.n_active_bets + 1,
            rejected=prior.rejected or crossed_now,
            delta=prior.delta,
            p_tail=prior.p_tail,
            absorbing_zero=False,
            absorbing_inf=False,
        )
        return ev_disp, self.state


def _ticket_is_executable(
    ticket: MarketDecisionTicket,
    *,
    canonical_msg: bytes,
    signature: bytes,
    verifier_key_ring: Mapping[bytes, bytes | Callable[[bytes, bytes], bool]],
    exec_clock_ts_ns: int,
    live_primary_quote_seq_no: int | None = None,
    live_hedge_quote_seq_no: Any = _UNSPECIFIED,
) -> bool:
    """NEW-P1-B4-2: True ONLY when live quote evidence is EXPLICITLY provided, Tier A
    `verify_integrity_and_freshness` passes at `exec_clock_ts_ns` (signature, TTL expiry, dual
    quote-seq freshness), AND the ticket authorizes positive executable size (`ALLOW_EXECUTE`,
    `side in (-1, 1)`, `q_max > 0`). Missing live evidence NEVER falls back to ticket seqs!"""
    if live_primary_quote_seq_no is None:
        return False
    if ticket.quote_seq_hedge_opt is not None and (
        live_hedge_quote_seq_no is _UNSPECIFIED or live_hedge_quote_seq_no is None
    ):
        return False
    p_seq = int(live_primary_quote_seq_no)
    h_seq = None if live_hedge_quote_seq_no is _UNSPECIFIED else live_hedge_quote_seq_no
    ver = ticket.verify_integrity_and_freshness(
        now_ts_ns=exec_clock_ts_ns,
        live_primary_quote_seq_no=p_seq,
        live_hedge_quote_seq_no=h_seq,
        signature=signature,
        verifier_key_ring=verifier_key_ring,
        raw_wire_bytes=canonical_msg,
    )
    if not ver.ok or ver.verdict != PermissibilityVerdict.ALLOW_EXECUTE:
        return False
    ib = ticket.indifference_bounds
    return ib.side in (-1, 1) and math.isfinite(ib.q_max) and ib.q_max > 0.0


@dataclass(frozen=True, slots=True)
class PreOpenPredictionPayload:
    """Complete pre-open commitment covering 12 horizons, maturity clocks, & risk forecasts."""

    market_id: MarketId
    execution_mode: DataMode
    commit_ts_ns: int
    market_open_ts_ns: int
    market_close_ts_ns: int
    horizon_predictions: Mapping[HorizonId, float]
    weights: Mapping[int, float]
    p_abstain: float
    wwz26_state: WWZ26AuditState
    model_sha256: str
    dataset_manifest_sha256: str
    # P0-B4-5: Risk forecasts & predictable WWZ26 bet committed strictly PRE-OPEN!
    var_loss_forecast: float = 0.015
    es_loss_forecast: float = 0.025
    wwz26_gamma: float = 0.20
    # P0-B4-6: Per-horizon maturity clocks (`None` = unavailable) & mandatory scoring horizon!
    horizon_matured_ts_ns: Mapping[HorizonId, int | None] | None = None
    portfolio_scoring_horizon: HorizonId = HorizonId.H_1D
    # P0-B4-7: Explicit audited restart boundary epoch & reason (default 0 = continuous chain)
    wwz26_restart_epoch: int = 0
    wwz26_restart_reason: str = ""
    # P1-B4-12/13 & NEW-P1-B4-2: Real originating MT15 tickets + signatures + exec clock / quote seq
    mt15_tickets: tuple[MarketDecisionTicket, ...] = ()
    mt15_ticket_signatures: tuple[bytes, ...] = ()
    tsa_accuracy_ns: int = 0
    execution_clock_ts_ns: int | None = None
    live_primary_quote_seq_by_asset: Mapping[int, int] | None = None
    live_hedge_quote_seq_by_asset: Mapping[int, int | None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.market_id, MarketId):
            raise TypeError(f"market_id must be MarketId, got {type(self.market_id).__name__}")
        if not isinstance(self.execution_mode, DataMode):
            raise TypeError("execution_mode must be DataMode")
        if not isinstance(self.portfolio_scoring_horizon, HorizonId):
            raise TypeError("portfolio_scoring_horizon must be HorizonId")
        if (
            isinstance(self.wwz26_restart_epoch, bool)
            or not isinstance(self.wwz26_restart_epoch, int)
            or self.wwz26_restart_epoch < 0
        ):
            raise ValueError("wwz26_restart_epoch must be non-negative int")
        if self.wwz26_restart_epoch > 0 and not str(self.wwz26_restart_reason).strip():
            raise ValueError("Explicit wwz26_restart_reason required when wwz26_restart_epoch > 0")
        c_ts = assert_utc_ns_int64(self.commit_ts_ns, "commit_ts_ns", data_mode=self.execution_mode)
        o_ts = assert_utc_ns_int64(
            self.market_open_ts_ns, "market_open_ts_ns", data_mode=self.execution_mode
        )
        cl_ts = assert_utc_ns_int64(
            self.market_close_ts_ns, "market_close_ts_ns", data_mode=self.execution_mode
        )
        if isinstance(self.tsa_accuracy_ns, bool) or not isinstance(self.tsa_accuracy_ns, int):
            raise TypeError("tsa_accuracy_ns must be non-negative int")
        if self.tsa_accuracy_ns < 0:
            raise ValueError(f"tsa_accuracy_ns must be >= 0, got {self.tsa_accuracy_ns}")
        if c_ts + self.tsa_accuracy_ns >= o_ts:
            raise PostOpenCommitError(
                f"POST_OPEN_COMMIT_REJECTED: commit_ts_ns + tsa_accuracy_ns "
                f"({c_ts + self.tsa_accuracy_ns}) >= market_open_ts_ns ({o_ts}); "
                "pre-open audit strictly requires accuracy-adjusted commit < open!"
            )
        if cl_ts <= o_ts:
            raise LedgerClockError(
                f"market_close_ts_ns ({cl_ts}) must be strictly > market_open_ts_ns ({o_ts})"
            )
        exec_clk = (
            o_ts
            if self.execution_clock_ts_ns is None
            else assert_utc_ns_int64(
                self.execution_clock_ts_ns, "execution_clock_ts_ns", data_mode=self.execution_mode
            )
        )
        if exec_clk < c_ts:
            raise LedgerClockError(
                f"execution_clock_ts_ns ({exec_clk}) must be >= commit_ts_ns ({c_ts})"
            )
        object.__setattr__(self, "execution_clock_ts_ns", exec_clk)

        # Require exact 12 canonical horizons with finite predictions
        missing_h = [h for h in CANONICAL_12_HORIZONS if h not in self.horizon_predictions]
        extra_h = [h for h in self.horizon_predictions if h not in CANONICAL_12_HORIZONS]
        if missing_h or extra_h:
            raise ValueError(
                f"horizon_predictions must cover exact CANONICAL_12_HORIZONS "
                f"(missing={missing_h}, extra={extra_h})"
            )
        for h in CANONICAL_12_HORIZONS:
            assert_finite_fp64(self.horizon_predictions[h], f"horizon[{h.name}]")

        # Validate per-horizon maturity clocks using Tier A exchange calendars (P0-B4-6)
        h_mat = (
            default_horizon_maturity_clocks(o_ts, cl_ts, market_id=self.market_id)
            if self.horizon_matured_ts_ns is None
            else self.horizon_matured_ts_ns
        )
        validated_mat = _validate_horizon_maturity_clocks(
            h_mat,
            market_open_ts_ns=o_ts,
            market_close_ts_ns=cl_ts,
            market_id=self.market_id,
        )
        sc_mat = validated_mat[self.portfolio_scoring_horizon]
        if sc_mat is None:
            raise LedgerClockError(
                f"UNAVAILABLE_PORTFOLIO_SCORING_HORIZON: bound horizon "
                f"{self.portfolio_scoring_horizon.name} is unavailable on this session"
            )
        if self.execution_mode == DataMode.MODE_A_PRE2024 and sc_mat >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"MODE_A_SEAL_VIOLATION: bound portfolio_scoring_horizon "
                f"{self.portfolio_scoring_horizon.name} matures at "
                f"{sc_mat} >= {SEAL_CUTOFF_TS_NS}"
            )
        object.__setattr__(self, "horizon_matured_ts_ns", validated_mat)

        # Validate pre-open committed risk forecasts & predictable bet (P0-B4-5)
        vf = assert_finite_fp64(self.var_loss_forecast, "var_loss_forecast")
        ef = assert_finite_fp64(self.es_loss_forecast, "es_loss_forecast")
        gf = assert_finite_fp64(self.wwz26_gamma, "wwz26_gamma")
        if ef < vf:
            raise ValueError(f"es_loss_forecast ({ef}) must be >= var_loss_forecast ({vf})")
        if not (0.0 <= gf <= 1.0):
            raise ValueError(f"wwz26_gamma must lie in [0, 1], got {gf}")

        for uid, w in self.weights.items():
            if (
                isinstance(uid, bool)
                or not isinstance(uid, int)
                or not (0 <= uid <= 0x3FFFFFFFFFFFFFFF)
            ):
                raise ValueError(f"invalid asset_uid in weights: {uid!r}")
            assert_finite_fp64(w, f"weight[{uid}]")

        pa = assert_finite_fp64(self.p_abstain, "p_abstain")
        if not (0.0 <= pa <= 1.0):
            raise ValueError(f"p_abstain must lie in [0, 1], got {pa}")

        _assert_sha256_hex(self.model_sha256, "model_sha256")
        _assert_sha256_hex(self.dataset_manifest_sha256, "dataset_manifest_sha256")

        if self.mt15_ticket_signatures and len(self.mt15_ticket_signatures) != len(
            self.mt15_tickets
        ):
            raise ValueError("mt15_ticket_signatures length must match mt15_tickets")

        for idx, tkt in enumerate(self.mt15_tickets):
            if tkt.decision_ts_ns > c_ts:
                raise PostOpenCommitError(
                    f"mt15_tickets[{idx}].decision_ts_ns ({tkt.decision_ts_ns}) "
                    f"> commit_ts_ns ({c_ts})"
                )
            if tkt.market_id != self.market_id:
                raise ValueError(
                    f"mt15_tickets[{idx}].market_id ({tkt.market_id}) != {self.market_id}"
                )
            if tkt.execution_mode != self.execution_mode:
                raise ValueError(
                    f"mt15_tickets[{idx}].execution_mode ({tkt.execution_mode}) "
                    f"!= {self.execution_mode}"
                )


@dataclass(frozen=True, slots=True)
class PostCloseRevealPayload:
    """Post-close realized outcome reveal bound cryptographically to a pre-open commitment."""

    target_commit_chain_hash: str
    reveal_ts_ns: int
    realized_horizon_returns: Mapping[HorizonId, float]
    realized_portfolio_return: float
    var_loss_forecast: float
    es_loss_forecast: float
    wwz26_gamma: float
    wwz26_e_value_step: float
    updated_wwz26_state: WWZ26AuditState
    matured_horizon_mse: float
    directional_hit_rate: float
    apply_wwz26_update: bool = True


@dataclass(frozen=True, slots=True)
class LedgerRecord:
    """Single immutable record in the SHA-256 hash-chained append-only audit ledger."""

    seq_no: int
    kind: LedgerRecordKind
    record_ts_ns: int
    market_open_ts_ns: int
    market_close_ts_ns: int
    prev_chain_hash: str
    payload_bytes: bytes
    payload_sha256: str
    hmac_signature_hex: str
    chain_hash: str
    target_commit_chain_hash: str | None = None
    model_sha256: str = ""
    dataset_manifest_sha256: str = ""
    p_abstain: float = 0.0
    wwz26_state: WWZ26AuditState | None = None
    tsa_accuracy_ns: int = 0
    has_executable_mt15_tickets: bool = False
    has_mt15_tickets: bool = False
    portfolio_scoring_horizon: HorizonId = HorizonId.H_1D
    wwz26_restart_epoch: int = 0


@dataclass(frozen=True, slots=True)
class ChainVerificationReport:
    """Structured result of `PreOpenCryptographicAuditLedger.verify_chain()`."""

    ok: bool
    n_records: int
    n_commits: int
    n_reveals: int
    chain_head_hash: str
    first_error_seq: int | None
    error_reason: str


def _verify_embedded_mt15_signature(
    ticket: MarketDecisionTicket,
    canonical_msg: bytes,
    signature: bytes,
    *,
    verifier_key_ring: Mapping[bytes, bytes | Callable[[bytes, bytes], bool]],
) -> tuple[bool, str]:
    """Algorithm-aware & key-ID-aware Tier A MT15 signature verification (P1-B4-13)."""
    if ticket.key_id not in verifier_key_ring:
        return False, "UNKNOWN_MT15_KEY_ID"
    key_or_fn = verifier_key_ring[ticket.key_id]
    if ticket.sig_alg_id == SigAlgId.HMAC_SHA256:
        if not isinstance(key_or_fn, bytes):
            return False, "MT15_HMAC_KEY_TYPE_MISMATCH"
        if not verify_mt15_hmac_sha256(canonical_msg, key_or_fn, signature):
            return False, "MT15_HMAC_SIGNATURE_INVALID"
        return True, "OK"
    if ticket.sig_alg_id == SigAlgId.ED25519:
        if not callable(key_or_fn):
            return False, "MT15_ED25519_VERIFIER_REQUIRED"
        if not bool(key_or_fn(MT15_SIG_DOMAIN_PREFIX + canonical_msg, signature)):
            return False, "MT15_ED25519_SIGNATURE_INVALID"
        return True, "OK"
    return False, f"UNSUPPORTED_MT15_SIG_ALG:{ticket.sig_alg_id}"


def _encode_commit_payload_tlv(
    payload: PreOpenPredictionPayload,
    embedded_frames: Sequence[tuple[bytes, bytes]],
    ticket_exec_evidence: Sequence[tuple[int | None, Any]] = (),
) -> bytes:
    """Encode PreOpenPredictionPayload + optional MT15 frames into canonical binary TLV+CRC32C."""
    h_bytes = b"".join(
        struct.pack("<B", int(h)) + _enc_f64(payload.horizon_predictions[h], f"h[{h.name}]")
        for h in CANONICAL_12_HORIZONS
    )
    if payload.horizon_matured_ts_ns is None:
        raise ValueError("payload.horizon_matured_ts_ns must not be None")
    hmat_bytes = b"".join(
        struct.pack(
            "<Bq",
            int(h),
            HORIZON_MATURITY_UNAVAILABLE_SENTINEL
            if payload.horizon_matured_ts_ns[h] is None
            else int(payload.horizon_matured_ts_ns[h]),
        )
        for h in CANONICAL_12_HORIZONS
    )
    sorted_uids = sorted(payload.weights.keys())
    w_bytes = struct.pack("<I", len(sorted_uids)) + b"".join(
        struct.pack("<q", uid) + _enc_f64(payload.weights[uid], f"w[{uid}]") for uid in sorted_uids
    )
    tkt_parts = [struct.pack("<I", len(embedded_frames))]
    for frame_b, sig_b in embedded_frames:
        tkt_parts.append(struct.pack("<II", len(frame_b), len(sig_b)) + frame_b + sig_b)
    tkt_bytes = b"".join(tkt_parts)

    risk_bytes = (
        _enc_f64(payload.var_loss_forecast, "var_loss_forecast")
        + _enc_f64(payload.es_loss_forecast, "es_loss_forecast")
        + _enc_f64(payload.wwz26_gamma, "wwz26_gamma")
    )
    reason_b = str(payload.wwz26_restart_reason).encode("utf-8")
    policy_meta_bytes = (
        struct.pack(
            "<BIH",
            int(payload.portfolio_scoring_horizon),
            int(payload.wwz26_restart_epoch),
            len(reason_b),
        )
        + reason_b
    )
    # Tag 0x000E v2 (NEW-P1-B4-2 & P1-B4-New7): Versioned execution freshness evidence with
    # checked unsigned uint64 (`<Q>`) quote sequence numbers (full Tier A MT15 uint64 range!).
    exec_clk = (
        int(payload.execution_clock_ts_ns)
        if payload.execution_clock_ts_ns is not None
        else int(payload.market_open_ts_ns)
    )
    ev_parts = [struct.pack("<BqI", 2, exec_clk, len(embedded_frames))]
    for idx in range(len(embedded_frames)):
        p_ev, h_ev = (
            ticket_exec_evidence[idx] if idx < len(ticket_exec_evidence) else (None, _UNSPECIFIED)
        )
        if p_ev is not None:
            if (
                isinstance(p_ev, bool)
                or not isinstance(p_ev, int)
                or not (0 <= p_ev <= (1 << 64) - 1)
            ):
                raise ValueError(f"live_primary_quote_seq_no[{idx}] must be uint64, got {p_ev!r}")
            p_flag, p_val = 1, p_ev
        else:
            p_flag, p_val = 0, 0
        if h_ev is _UNSPECIFIED:
            h_flag, h_val = 0, 0
        elif h_ev is None:
            h_flag, h_val = 2, 0
        else:
            if (
                isinstance(h_ev, bool)
                or not isinstance(h_ev, int)
                or not (0 <= h_ev <= (1 << 64) - 1)
            ):
                raise ValueError(f"live_hedge_quote_seq_no[{idx}] must be uint64, got {h_ev!r}")
            h_flag, h_val = 1, h_ev
        ev_parts.append(struct.pack("<BQBQ", p_flag, p_val, h_flag, h_val))
    exec_ev_bytes = b"".join(ev_parts)

    body = b"".join(
        [
            _tlv(0x0001, struct.pack("<BB", int(payload.market_id), int(payload.execution_mode))),
            _tlv(
                0x0002,
                struct.pack(
                    "<qqq",
                    int(payload.commit_ts_ns),
                    int(payload.market_open_ts_ns),
                    int(payload.market_close_ts_ns),
                ),
            ),
            _tlv(0x0003, h_bytes),
            _tlv(0x0004, w_bytes),
            _tlv(0x0005, _enc_f64(payload.p_abstain, "p_abstain")),
            _tlv(0x0006, payload.wwz26_state.encode()),
            _tlv(0x0007, bytes.fromhex(payload.model_sha256.lower())),
            _tlv(0x0008, bytes.fromhex(payload.dataset_manifest_sha256.lower())),
            _tlv(0x0009, tkt_bytes),
            _tlv(0x000A, struct.pack("<Q", int(payload.tsa_accuracy_ns))),
            _tlv(0x000B, risk_bytes),
            _tlv(0x000C, hmat_bytes),
            _tlv(0x000D, policy_meta_bytes),
            _tlv(0x000E, exec_ev_bytes),
        ]
    )
    raw = LEDGER_MAGIC + struct.pack("<B", int(LedgerRecordKind.PREOPEN_COMMIT)) + body
    return raw + struct.pack("<I", crc32c(raw))


def _decode_commit_payload_tlv(
    wire: bytes,
    *,
    verifier_key_ring: Mapping[bytes, bytes | Callable[[bytes, bytes], bool]],
) -> tuple[dict[str, Any], list[MarketDecisionTicket]]:
    """Decode & verify canonical PREOPEN_COMMIT TLV + algorithm-aware MT15 frames."""
    if len(wire) < len(LEDGER_MAGIC) + 1 + 4:
        raise ValueError("truncated PREOPEN_COMMIT payload")
    body_all = wire[:-4]
    (exp_crc,) = struct.unpack("<I", wire[-4:])
    if crc32c(body_all) != exp_crc:
        raise ValueError("PREOPEN_COMMIT CRC32C checksum mismatch")
    if body_all[:8] != LEDGER_MAGIC:
        raise ValueError("invalid ledger magic bytes")
    kind = LedgerRecordKind(body_all[8])
    if kind != LedgerRecordKind.PREOPEN_COMMIT:
        raise ValueError(f"expected PREOPEN_COMMIT kind, got {kind}")

    # P1-B4-New7: Preserve backward compatibility with legacy 13-tag commitments (0x0001..0x000D)
    # while accepting optional versioned execution freshness evidence in tag 0x000E!
    required_tags = frozenset(range(0x0001, 0x000E))
    allowed_tags = frozenset(range(0x0001, 0x000F))
    m = _parse_tlv_map(
        body_all[9:],
        allowed_tags=allowed_tags,
        required_tags=required_tags,
        scope="PREOPEN_COMMIT",
    )
    mkt_u, mode_u = struct.unpack("<BB", m[0x0001])
    mkt = MarketId(mkt_u)
    mode = DataMode(mode_u)
    c_ts, o_ts, cl_ts = struct.unpack("<qqq", m[0x0002])
    assert_utc_ns_int64(c_ts, "commit_ts_ns", data_mode=mode)
    assert_utc_ns_int64(o_ts, "market_open_ts_ns", data_mode=mode)
    assert_utc_ns_int64(cl_ts, "market_close_ts_ns", data_mode=mode)
    (tsa_acc_ns,) = struct.unpack("<Q", m[0x000A])
    if c_ts + tsa_acc_ns >= o_ts:
        raise PostOpenCommitError(
            "decoded PREOPEN_COMMIT violates commit_ts_ns + tsa_accuracy_ns < market_open_ts_ns"
        )
    if cl_ts <= o_ts:
        raise LedgerClockError(
            "decoded PREOPEN_COMMIT violates market_close_ts_ns > market_open_ts_ns"
        )

    h_raw = m[0x0003]
    if len(h_raw) != 12 * 9:
        raise ValueError(f"expected 108 bytes for 12 horizons, got {len(h_raw)}")
    horizons: dict[HorizonId, float] = {}
    for idx, exp_h in enumerate(CANONICAL_12_HORIZONS):
        off = idx * 9
        hid = HorizonId(h_raw[off])
        if hid != exp_h:
            raise ValueError(f"non-canonical horizon order at slot {idx}: {hid} != {exp_h}")
        horizons[hid] = _dec_f64(h_raw[off + 1 : off + 9], f"horizon[{hid.name}]")

    hmat_raw = m[0x000C]
    if len(hmat_raw) != 12 * 9:
        raise ValueError(f"expected 108 bytes for 12 horizon maturities, got {len(hmat_raw)}")
    h_mat_raw_map: dict[HorizonId, int | None] = {}
    for idx, exp_h in enumerate(CANONICAL_12_HORIZONS):
        off = idx * 9
        hid = HorizonId(hmat_raw[off])
        if hid != exp_h:
            raise ValueError(f"non-canonical horizon maturity order at slot {idx}")
        (mts,) = struct.unpack_from("<q", hmat_raw, off + 1)
        h_mat_raw_map[hid] = None if int(mts) == HORIZON_MATURITY_UNAVAILABLE_SENTINEL else int(mts)
    h_mat = _validate_horizon_maturity_clocks(
        h_mat_raw_map, market_open_ts_ns=o_ts, market_close_ts_ns=cl_ts, market_id=mkt
    )

    pm_raw = m[0x000D]
    if len(pm_raw) < 7:
        raise ValueError("truncated portfolio scoring / restart policy TLV")
    sc_h_u, rest_epoch, rlen = struct.unpack_from("<BIH", pm_raw, 0)
    if len(pm_raw) != 7 + rlen:
        raise ValueError("portfolio scoring / restart policy TLV length mismatch")
    scoring_h = HorizonId(sc_h_u)
    rest_reason = pm_raw[7:].decode("utf-8")
    if rest_epoch > 0 and not rest_reason.strip():
        raise ValueError("decoded PREOPEN_COMMIT missing wwz26_restart_reason for epoch > 0")
    sc_mat = h_mat[scoring_h]
    if sc_mat is None:
        raise LedgerClockError(
            f"decoded PREOPEN_COMMIT portfolio_scoring_horizon {scoring_h.name} is unavailable"
        )
    if mode == DataMode.MODE_A_PRE2024 and sc_mat >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError("decoded PREOPEN_COMMIT portfolio_scoring_horizon violates Mode A")

    if len(m[0x000B]) != 24:
        raise ValueError("pre-open risk forecast block must be 24 bytes")
    var_f = _dec_f64(m[0x000B][0:8], "var_loss_forecast")
    es_f = _dec_f64(m[0x000B][8:16], "es_loss_forecast")
    wwz_g = _dec_f64(m[0x000B][16:24], "wwz26_gamma")
    if es_f < var_f or not (0.0 <= wwz_g <= 1.0):
        raise ValueError("decoded pre-open risk forecast parameters invalid")

    w_raw = m[0x0004]
    if len(w_raw) < 4:
        raise ValueError("truncated weights TLV")
    (n_w,) = struct.unpack_from("<I", w_raw, 0)
    if len(w_raw) != 4 + n_w * 16:
        raise ValueError("weights byte length mismatch")
    weights: dict[int, float] = {}
    last_uid = -1
    for j in range(n_w):
        off = 4 + j * 16
        (uid,) = struct.unpack_from("<q", w_raw, off)
        if uid <= last_uid:
            raise ValueError("weights asset_uid ordering not strictly ascending")
        weights[uid] = _dec_f64(w_raw[off + 8 : off + 16], f"weight[{uid}]")
        last_uid = uid

    p_abstain = _dec_f64(m[0x0005], "p_abstain")
    if not (0.0 <= p_abstain <= 1.0):
        raise ValueError("decoded p_abstain out of [0, 1]")
    wwz_state = WWZ26AuditState.decode(m[0x0006])
    if len(m[0x0007]) != 32 or len(m[0x0008]) != 32:
        raise ValueError("model_sha256 and dataset_manifest_sha256 must be 32 bytes each")
    model_sha = m[0x0007].hex()
    ds_sha = m[0x0008].hex()

    # Decode embedded MT15 ticket count first so legacy 13-tag & v1/v2 tag 0x000E align cleanly
    t_raw = m[0x0009]
    if len(t_raw) < 4:
        raise ValueError("truncated embedded MT15 ticket array")
    (n_tkt,) = struct.unpack_from("<I", t_raw, 0)

    # Decode execution freshness evidence (tag 0x000E v2 uint64, legacy v1 int64, or absent legacy)
    # P1-B4-New7: Dispatch on strictly disjoint exact lengths (13 + 18*n_tkt vs 12 + 18*n_tkt)
    # so legacy v1 timestamps with `exec_clk % 256 == 2` NEVER collide with v2 version byte `2`!
    exec_ev_list: list[tuple[int | None, Any]] = []
    if 0x000E in m:
        has_exec_evidence = True
        ev_raw = m[0x000E]
        if len(ev_raw) == 13 + n_tkt * 18 and ev_raw[0] == 2:
            _ver, exec_clk, n_ev = struct.unpack_from("<BqI", ev_raw, 0)
            if n_ev != n_tkt:
                raise ValueError(
                    f"MT15 ticket count ({n_tkt}) != execution evidence v2 count ({n_ev})"
                )
            assert_utc_ns_int64(exec_clk, "execution_clock_ts_ns", data_mode=mode)
            if exec_clk < c_ts:
                raise LedgerClockError("decoded execution_clock_ts_ns < commit_ts_ns")
            for k in range(n_ev):
                off = 13 + k * 18
                p_flag, p_val, h_flag, h_val = struct.unpack_from("<BQBQ", ev_raw, off)
                if p_flag not in (0, 1) or h_flag not in (0, 1, 2):
                    raise ValueError(f"invalid execution evidence v2 flags at ticket[{k}]")
                p_ev_k = int(p_val) if p_flag == 1 else None
                h_ev_k: Any = _UNSPECIFIED if h_flag == 0 else (None if h_flag == 2 else int(h_val))
                exec_ev_list.append((p_ev_k, h_ev_k))
        elif len(ev_raw) == 12 + n_tkt * 18:
            exec_clk, n_ev = struct.unpack_from("<qI", ev_raw, 0)
            if n_ev != n_tkt:
                raise ValueError(
                    f"MT15 ticket count ({n_tkt}) != execution evidence v1 count ({n_ev})"
                )
            assert_utc_ns_int64(exec_clk, "execution_clock_ts_ns", data_mode=mode)
            if exec_clk < c_ts:
                raise LedgerClockError("decoded execution_clock_ts_ns < commit_ts_ns")
            for k in range(n_ev):
                off = 12 + k * 18
                p_flag, p_val, h_flag, h_val = struct.unpack_from("<BqBq", ev_raw, off)
                if p_flag not in (0, 1) or h_flag not in (0, 1, 2):
                    raise ValueError(f"invalid execution evidence v1 flags at ticket[{k}]")
                if (p_flag == 1 and p_val < 0) or (h_flag == 1 and h_val < 0):
                    raise ValueError(f"negative execution evidence sequence at ticket[{k}]")
                p_ev_k = int(p_val) if p_flag == 1 else None
                h_ev_k = _UNSPECIFIED if h_flag == 0 else (None if h_flag == 2 else int(h_val))
                exec_ev_list.append((p_ev_k, h_ev_k))
        else:
            raise ValueError(
                f"execution evidence TLV length/version mismatch: len={len(ev_raw)}, n_tkt={n_tkt}"
            )
    else:
        # Legacy 13-tag commitment without 0x000E: explicitly expose missing freshness evidence!
        has_exec_evidence = False
        exec_clk = o_ts
        exec_ev_list = [(None, _UNSPECIFIED)] * n_tkt

    pos = 4
    tickets: list[MarketDecisionTicket] = []
    any_executable = False
    for k in range(n_tkt):
        if pos + 8 > len(t_raw):
            raise ValueError(f"truncated MT15 ticket header at index {k}")
        flen, slen = struct.unpack_from("<II", t_raw, pos)
        pos += 8
        if pos + flen + slen > len(t_raw):
            raise ValueError(f"truncated MT15 ticket body at index {k}")
        frame_b = t_raw[pos : pos + flen]
        sig_b = t_raw[pos + flen : pos + flen + slen]
        pos += flen + slen
        canonical_msg, ticket = decode_mt15_transport_frame(frame_b)
        ok_sig, sig_err = _verify_embedded_mt15_signature(
            ticket, canonical_msg, sig_b, verifier_key_ring=verifier_key_ring
        )
        if not ok_sig:
            raise ValueError(f"embedded MT15 ticket[{k}] signature verification failed: {sig_err}")
        if ticket.decision_ts_ns > c_ts:
            raise PostOpenCommitError(f"embedded MT15 ticket[{k}] decision_ts_ns > commit_ts_ns")
        if ticket.market_id != mkt or ticket.execution_mode != mode:
            raise ValueError(f"embedded MT15 ticket[{k}] market/mode diverges from commitment")
        p_ev_k, h_ev_k = exec_ev_list[k]
        if has_exec_evidence and _ticket_is_executable(
            ticket,
            canonical_msg=canonical_msg,
            signature=sig_b,
            verifier_key_ring=verifier_key_ring,
            exec_clock_ts_ns=exec_clk,
            live_primary_quote_seq_no=p_ev_k,
            live_hedge_quote_seq_no=h_ev_k,
        ):
            any_executable = True
        tickets.append(ticket)
    if pos != len(t_raw):
        raise ValueError("trailing bytes in embedded MT15 ticket array")

    return (
        {
            "market_id": mkt,
            "execution_mode": mode,
            "commit_ts_ns": c_ts,
            "market_open_ts_ns": o_ts,
            "market_close_ts_ns": cl_ts,
            "execution_clock_ts_ns": exec_clk,
            "has_execution_freshness_evidence": has_exec_evidence,
            "horizon_predictions": horizons,
            "horizon_matured_ts_ns": h_mat,
            "unavailable_horizons": tuple(h for h in CANONICAL_12_HORIZONS if h_mat[h] is None),
            "portfolio_scoring_horizon": scoring_h,
            "wwz26_restart_epoch": int(rest_epoch),
            "wwz26_restart_reason": rest_reason,
            "weights": weights,
            "p_abstain": p_abstain,
            "wwz26_state": wwz_state,
            "model_sha256": model_sha,
            "dataset_manifest_sha256": ds_sha,
            "tsa_accuracy_ns": int(tsa_acc_ns),
            "var_loss_forecast": var_f,
            "es_loss_forecast": es_f,
            "wwz26_gamma": wwz_g,
            "risk_forecast_bytes": bytes(m[0x000B]),
            "has_mt15_tickets": len(tickets) > 0,
            "has_executable_mt15_tickets": any_executable,
        },
        tickets,
    )


def _encode_reveal_payload_tlv(reveal: PostCloseRevealPayload) -> bytes:
    sorted_h = sorted(reveal.realized_horizon_returns.keys(), key=lambda h: int(h))
    rh_bytes = struct.pack("<I", len(sorted_h)) + b"".join(
        struct.pack("<B", int(h)) + _enc_f64(reveal.realized_horizon_returns[h], f"rh[{h.name}]")
        for h in sorted_h
    )
    body = b"".join(
        [
            _tlv(0x0001, bytes.fromhex(reveal.target_commit_chain_hash.lower())),
            _tlv(0x0002, struct.pack("<q", int(reveal.reveal_ts_ns))),
            _tlv(0x0003, rh_bytes),
            _tlv(0x0004, _enc_f64(reveal.realized_portfolio_return, "realized_portfolio_return")),
            _tlv(
                0x0005,
                _enc_f64(reveal.var_loss_forecast, "var_loss_forecast")
                + _enc_f64(reveal.es_loss_forecast, "es_loss_forecast")
                + _enc_f64(reveal.wwz26_gamma, "wwz26_gamma")
                + _enc_f64(reveal.wwz26_e_value_step, "wwz26_e_value_step"),
            ),
            _tlv(0x0006, reveal.updated_wwz26_state.encode()),
            _tlv(
                0x0007,
                _enc_f64(reveal.matured_horizon_mse, "matured_horizon_mse")
                + _enc_f64(reveal.directional_hit_rate, "directional_hit_rate"),
            ),
            _tlv(0x0008, struct.pack("<B", 1 if reveal.apply_wwz26_update else 0)),
        ]
    )
    raw = LEDGER_MAGIC + struct.pack("<B", int(LedgerRecordKind.POSTCLOSE_REVEAL)) + body
    return raw + struct.pack("<I", crc32c(raw))


def _decode_reveal_payload_tlv(wire: bytes) -> PostCloseRevealPayload:
    if len(wire) < len(LEDGER_MAGIC) + 1 + 4:
        raise ValueError("truncated POSTCLOSE_REVEAL payload")
    body_all = wire[:-4]
    (exp_crc,) = struct.unpack("<I", wire[-4:])
    if crc32c(body_all) != exp_crc:
        raise ValueError("POSTCLOSE_REVEAL CRC32C checksum mismatch")
    if body_all[:8] != LEDGER_MAGIC:
        raise ValueError("invalid ledger magic bytes")
    kind = LedgerRecordKind(body_all[8])
    if kind != LedgerRecordKind.POSTCLOSE_REVEAL:
        raise ValueError(f"expected POSTCLOSE_REVEAL kind, got {kind}")

    tags = frozenset(range(0x0001, 0x0009))
    m = _parse_tlv_map(
        body_all[9:], allowed_tags=tags, required_tags=tags, scope="POSTCLOSE_REVEAL"
    )
    if len(m[0x0001]) != 32:
        raise ValueError("target_commit_chain_hash must be 32 bytes")
    target_hash = m[0x0001].hex()
    (rev_ts,) = struct.unpack("<q", m[0x0002])

    rh_raw = m[0x0003]
    if len(rh_raw) < 4:
        raise ValueError("truncated realized_horizon_returns")
    (n_rh,) = struct.unpack_from("<I", rh_raw, 0)
    if len(rh_raw) != 4 + n_rh * 9:
        raise ValueError("realized_horizon_returns byte length mismatch")
    rh: dict[HorizonId, float] = {}
    last_hid = -1
    for j in range(n_rh):
        off = 4 + j * 9
        hid = HorizonId(rh_raw[off])
        if int(hid) <= last_hid:
            raise ValueError("realized_horizon_returns not strictly ascending")
        rh[hid] = _dec_f64(rh_raw[off + 1 : off + 9], f"rh[{hid.name}]")
        last_hid = int(hid)

    ret = _dec_f64(m[0x0004], "realized_portfolio_return")
    if len(m[0x0005]) != 32:
        raise ValueError("WWZ26 step block must be 32 bytes")
    var_f = _dec_f64(m[0x0005][0:8], "var_loss_forecast")
    es_f = _dec_f64(m[0x0005][8:16], "es_loss_forecast")
    gamma = _dec_f64(m[0x0005][16:24], "wwz26_gamma")
    e_val = _dec_f64(m[0x0005][24:32], "wwz26_e_value_step")
    wwz_st = WWZ26AuditState.decode(m[0x0006])
    if len(m[0x0007]) != 16:
        raise ValueError("reveal metrics block must be 16 bytes")
    mse = _dec_f64(m[0x0007][0:8], "matured_horizon_mse")
    hit = _dec_f64(m[0x0007][8:16], "directional_hit_rate")
    if len(m[0x0008]) != 1 or m[0x0008][0] not in (0, 1):
        raise ValueError("invalid apply_wwz26_update flag")
    apply_wwz = bool(m[0x0008][0])

    return PostCloseRevealPayload(
        target_commit_chain_hash=target_hash,
        reveal_ts_ns=rev_ts,
        realized_horizon_returns=rh,
        realized_portfolio_return=ret,
        var_loss_forecast=var_f,
        es_loss_forecast=es_f,
        wwz26_gamma=gamma,
        wwz26_e_value_step=e_val,
        updated_wwz26_state=wwz_st,
        matured_horizon_mse=mse,
        directional_hit_rate=hit,
        apply_wwz26_update=apply_wwz,
    )


class PreOpenCryptographicAuditLedger:
    """Append-only tamper-evident SHA-256 hash-chained pre-open prediction & reveal ledger."""

    def __init__(
        self,
        *,
        hmac_secret_key: bytes,
        key_id: bytes = bytes(range(16)),
        mt15_verifier_key_ring: Mapping[bytes, bytes | Callable[[bytes, bytes], bool]]
        | None = None,
    ) -> None:
        if not isinstance(hmac_secret_key, bytes) or len(hmac_secret_key) < 16:
            raise ValueError("hmac_secret_key must be bytes of length >= 16")
        if not isinstance(key_id, bytes) or len(key_id) != 16:
            raise ValueError("key_id must be exactly 16 bytes")
        self._secret_key: bytes = hmac_secret_key
        self.key_id: bytes = key_id
        ring: dict[bytes, bytes | Callable[[bytes, bytes], bool]] = {key_id: hmac_secret_key}
        if mt15_verifier_key_ring is not None:
            ring.update(mt15_verifier_key_ring)
        self._verifier_key_ring = ring
        self._records: list[LedgerRecord] = []
        self._commits_by_hash: dict[str, tuple[LedgerRecord, dict[str, Any]]] = {}
        self._revealed_horizons: dict[str, set[HorizonId]] = {}
        self._wwz_revealed_commits: set[str] = set()
        # P0-B4-7 & P1-B4-15: Single ordered matured WWZ26 exact tracker & scoring intervals/epoch!
        self._epoch_wwz26_state: dict[int, WWZ26AuditState] = {}
        self._epoch_wwz26_tracker: dict[int, _WWZ26ExactTracker] = {}
        self._epoch_scoring_intervals: dict[int, list[tuple[int, int, str]]] = {}
        self._active_wwz26_state: WWZ26AuditState | None = None
        self._active_wwz26_epoch: int | None = None
        self._read_only: bool = False
        self._persisted_head_by_path: dict[Path, str] = {}

    @property
    def records(self) -> tuple[LedgerRecord, ...]:
        """NEW-P1-B4-4 & P1-B4-New8: Always return an immutable tuple snapshot."""
        return tuple(self._records)

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def active_wwz26_state(self) -> WWZ26AuditState | None:
        return self._active_wwz26_state

    def overdue_unrevealed_horizons(self, as_of_ts_ns: int) -> dict[str, tuple[HorizonId, ...]]:
        """P0-B4-6: Expose every matured-but-unrevealed AVAILABLE horizon per commitment."""
        now_ts = assert_utc_ns_int64(as_of_ts_ns, "as_of_ts_ns")
        overdue: dict[str, tuple[HorizonId, ...]] = {}
        for c_hash, (_c_rec, c_meta) in self._commits_by_hash.items():
            rev_set = self._revealed_horizons.get(c_hash, set())
            h_mat_map: dict[HorizonId, int | None] = c_meta["horizon_matured_ts_ns"]
            mode: DataMode = c_meta["execution_mode"]
            pending = tuple(
                h
                for h in CANONICAL_12_HORIZONS
                if h not in rev_set
                and h_mat_map[h] is not None
                and int(h_mat_map[h]) <= now_ts
                and (mode != DataMode.MODE_A_PRE2024 or int(h_mat_map[h]) < SEAL_CUTOFF_TS_NS)
            )
            if pending:
                overdue[c_hash] = pending
        return overdue

    @property
    def chain_head_hash(self) -> str:
        return self._records[-1].chain_hash if self._records else GENESIS_CHAIN_HASH

    def _merkle_leaves(self) -> list[bytes]:
        return [bytes.fromhex(r.chain_hash) for r in self._records]

    @property
    def merkle_root_hex(self) -> str:
        """RFC 9162 domain-separated (0x00 leaf / 0x01 node) Merkle root over all ledger records."""
        return rfc9162_merkle_tree_hash(self._merkle_leaves()).hex()

    def export_inclusion_proof(self, seq_no: int) -> tuple[bytes, ...]:
        """Export RFC 9162 inclusion proof for record `seq_no` in the current ledger tree."""
        return rfc9162_inclusion_proof(self._merkle_leaves(), seq_no)

    def export_consistency_proof(self, first_size: int) -> tuple[bytes, ...]:
        """Export RFC 9162 append-only consistency proof from `first_size` to `len(records)`."""
        return rfc9162_consistency_proof(self._merkle_leaves(), first_size)

    def _compute_record_hmac(self, prev_hash_hex: str, payload_bytes: bytes) -> str:
        return hmac.new(
            self._secret_key,
            _DOMAIN_COMMIT_HMAC + bytes.fromhex(prev_hash_hex) + payload_bytes,
            hashlib.sha256,
        ).hexdigest()

    @staticmethod
    def _compute_chain_hash(
        seq_no: int,
        prev_hash_hex: str,
        payload_sha256_hex: str,
        hmac_sig_hex: str,
    ) -> str:
        return hashlib.sha256(
            _DOMAIN_CHAIN_HASH
            + struct.pack("<Q", int(seq_no))
            + bytes.fromhex(prev_hash_hex)
            + bytes.fromhex(payload_sha256_hex)
            + bytes.fromhex(hmac_sig_hex)
        ).hexdigest()

    def commit_pre_open(self, payload: PreOpenPredictionPayload) -> LedgerRecord:
        """Append a cryptographically signed pre-open commitment (rejects commit+acc >= open!).

        - P0-B4-7: Enforces WWZ26 continuity against the ledger's single ordered matured epoch
          state AND rejects overlapping scoring intervals within the same epoch unless an explicit
          audited restart boundary (`wwz26_restart_epoch == prev_epoch + 1` with non-empty
          `wwz26_restart_reason`) is committed in the signed TLV!
        - NEW-P1-B4-2: Sets `has_executable_mt15_tickets` strictly via Tier A
          `verify_integrity_and_freshness` at the claimed execution clock (`execution_clock_ts_ns`)
          + bound quote sequences, reporting `has_mt15_tickets` separately!
        - NEW-P1-B4-4: Rejects writes on a read-only ledger loaded from an invalid JSONL!
        """
        if self._read_only:
            raise PermissionError(
                "READONLY_INVALID_LEDGER: cannot append commit to a ledger that failed verification"
            )
        if payload.commit_ts_ns + payload.tsa_accuracy_ns >= payload.market_open_ts_ns:
            raise PostOpenCommitError(
                f"POST_OPEN_COMMIT_REJECTED: commit_ts_ns + tsa_accuracy_ns "
                f"({payload.commit_ts_ns + payload.tsa_accuracy_ns}) >= "
                f"market_open_ts_ns ({payload.market_open_ts_ns})"
            )
        if self._records and payload.commit_ts_ns < self._records[-1].record_ts_ns:
            raise LedgerClockError(
                f"Backdated commit_ts_ns ({payload.commit_ts_ns}) < "
                f"previous ledger record_ts_ns ({self._records[-1].record_ts_ns})"
            )

        # P0-B4-7: Enforce WWZ26 continuity across commitments (no silent post-reject reset!)
        c_epoch = int(payload.wwz26_restart_epoch)
        if self._active_wwz26_state is not None and self._active_wwz26_epoch is not None:
            if c_epoch == self._active_wwz26_epoch:
                if payload.wwz26_state.encode() != self._active_wwz26_state.encode():
                    raise ValueError(
                        "SILENT_WWZ26_RESET_FORBIDDEN: commitment wwz26_state diverges from "
                        "latest matured ledger WWZ26 state without an explicit audited restart "
                        "boundary (increment wwz26_restart_epoch with wwz26_restart_reason)"
                    )
            elif c_epoch == self._active_wwz26_epoch + 1:
                if not str(payload.wwz26_restart_reason).strip():
                    raise ValueError("Explicit wwz26_restart_reason required for restart epoch")
            else:
                raise ValueError(
                    f"INVALID_WWZ26_RESTART_EPOCH: got {c_epoch}, expected "
                    f"{self._active_wwz26_epoch} or {self._active_wwz26_epoch + 1}"
                )

        if payload.horizon_matured_ts_ns is None:
            raise ValueError("payload.horizon_matured_ts_ns must not be None")
        sc_mat = payload.horizon_matured_ts_ns[payload.portfolio_scoring_horizon]
        if sc_mat is None:
            raise LedgerClockError(
                f"UNAVAILABLE_PORTFOLIO_SCORING_HORIZON: {payload.portfolio_scoring_horizon.name}"
            )
        # P0-B4-7: Forbid overlapping WWZ26 scoring intervals within the same epoch!
        for prev_open, prev_mat, prev_h in self._epoch_scoring_intervals.get(c_epoch, ()):
            if payload.market_open_ts_ns < prev_mat and prev_open < int(sc_mat):
                raise ValueError(
                    f"OVERLAPPING_WWZ26_SCORING_INTERVAL_FORBIDDEN: epoch={c_epoch} "
                    f"[{payload.market_open_ts_ns}, {int(sc_mat)}] overlaps prior commit "
                    f"{prev_h[:12]} [{prev_open}, {prev_mat}]"
                )

        exec_clk = (
            int(payload.execution_clock_ts_ns)
            if payload.execution_clock_ts_ns is not None
            else int(payload.market_open_ts_ns)
        )
        embedded_frames: list[tuple[bytes, bytes]] = []
        ticket_exec_evidence: list[tuple[int | None, Any]] = []
        any_exec_tkt = False
        for idx, tkt in enumerate(payload.mt15_tickets):
            msg = encode_mt15_ticket(tkt)
            if payload.mt15_ticket_signatures:
                sig = payload.mt15_ticket_signatures[idx]
            else:
                if tkt.sig_alg_id != SigAlgId.HMAC_SHA256:
                    raise ValueError(
                        f"mt15_tickets[{idx}] declares {tkt.sig_alg_id.name}: explicit signature "
                        "required (never signing non-HMAC ticket with ledger HMAC!)"
                    )
                if tkt.key_id not in self._verifier_key_ring or not isinstance(
                    self._verifier_key_ring[tkt.key_id], bytes
                ):
                    raise ValueError(
                        f"mt15_tickets[{idx}] key_id not registered as HMAC key in key ring"
                    )
                sig = sign_mt15_hmac_sha256(msg, self._verifier_key_ring[tkt.key_id])
            ok_sig, sig_err = _verify_embedded_mt15_signature(
                tkt, msg, sig, verifier_key_ring=self._verifier_key_ring
            )
            if not ok_sig:
                raise ValueError(f"mt15_tickets[{idx}] failed verification: {sig_err}")
            p_ev = (
                payload.live_primary_quote_seq_by_asset[tkt.asset_uid]
                if payload.live_primary_quote_seq_by_asset is not None
                and tkt.asset_uid in payload.live_primary_quote_seq_by_asset
                else None
            )
            h_ev: Any = (
                payload.live_hedge_quote_seq_by_asset[tkt.asset_uid]
                if payload.live_hedge_quote_seq_by_asset is not None
                and tkt.asset_uid in payload.live_hedge_quote_seq_by_asset
                else _UNSPECIFIED
            )
            ticket_exec_evidence.append((p_ev, h_ev))
            if _ticket_is_executable(
                tkt,
                canonical_msg=msg,
                signature=sig,
                verifier_key_ring=self._verifier_key_ring,
                exec_clock_ts_ns=exec_clk,
                live_primary_quote_seq_no=p_ev,
                live_hedge_quote_seq_no=h_ev,
            ):
                any_exec_tkt = True
            frame = encode_mt15_transport_frame(msg)
            embedded_frames.append((frame, sig))

        payload_bytes = _encode_commit_payload_tlv(payload, embedded_frames, ticket_exec_evidence)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        seq_no = len(self._records)
        prev_hash = self.chain_head_hash
        sig_hex = self._compute_record_hmac(prev_hash, payload_bytes)
        chain_hash = self._compute_chain_hash(seq_no, prev_hash, payload_sha, sig_hex)

        has_tkt = len(payload.mt15_tickets) > 0

        rec = LedgerRecord(
            seq_no=seq_no,
            kind=LedgerRecordKind.PREOPEN_COMMIT,
            record_ts_ns=payload.commit_ts_ns,
            market_open_ts_ns=payload.market_open_ts_ns,
            market_close_ts_ns=payload.market_close_ts_ns,
            prev_chain_hash=prev_hash,
            payload_bytes=payload_bytes,
            payload_sha256=payload_sha,
            hmac_signature_hex=sig_hex,
            chain_hash=chain_hash,
            target_commit_chain_hash=None,
            model_sha256=payload.model_sha256.lower(),
            dataset_manifest_sha256=payload.dataset_manifest_sha256.lower(),
            p_abstain=float(payload.p_abstain),
            wwz26_state=payload.wwz26_state,
            tsa_accuracy_ns=int(payload.tsa_accuracy_ns),
            has_executable_mt15_tickets=any_exec_tkt,
            has_mt15_tickets=has_tkt,
            portfolio_scoring_horizon=payload.portfolio_scoring_horizon,
            wwz26_restart_epoch=c_epoch,
        )
        decoded_meta, _ = _decode_commit_payload_tlv(
            payload_bytes, verifier_key_ring=self._verifier_key_ring
        )
        self._records.append(rec)
        self._commits_by_hash[chain_hash] = (rec, decoded_meta)
        self._revealed_horizons[chain_hash] = set()
        if c_epoch not in self._epoch_wwz26_state:
            self._epoch_wwz26_state[c_epoch] = payload.wwz26_state
            self._epoch_wwz26_tracker[c_epoch] = _WWZ26ExactTracker(payload.wwz26_state)
        self._epoch_scoring_intervals.setdefault(c_epoch, []).append(
            (int(payload.market_open_ts_ns), int(sc_mat), chain_hash)
        )
        self._active_wwz26_state = self._epoch_wwz26_state[c_epoch]
        self._active_wwz26_epoch = c_epoch
        return rec

    def reveal_post_close(
        self,
        *,
        target_commit_chain_hash: str,
        reveal_ts_ns: int,
        realized_horizon_returns: Mapping[HorizonId, float],
        realized_portfolio_return: float,
        var_loss_forecast: float | None = None,
        es_loss_forecast: float | None = None,
        wwz26_gamma: float | None = None,
        apply_wwz26_update: bool | None = None,
    ) -> tuple[LedgerRecord, PostCloseRevealPayload]:
        """Reveal matured realized outcomes bound cryptographically to a prior commitment.

        - P0-B4-5: Exact IEEE-754 binary64 byte match against pre-open committed risk forecasts
          (ZERO float tolerance!) and computes WWZ26 strictly from committed values!
        - P0-B4-6: Enforces Tier A exchange-calendar per-horizon maturity clocks, rejects
          revealing unavailable horizons (e.g. NYSE early-close `H_4H`), Mode A pre-2024 seal
          (`< 2024-01-01T00:00:00Z`), and MANDATORY once-only WWZ26 scoring on the pre-bound
          `portfolio_scoring_horizon`!
        - P0-B4-7 & P1-B4-15: Advances strictly from the single ordered matured epoch state
          using Tier A exact log-space `_wwz26_e_value_and_log` (ZERO stale-state rollback!).
        """
        if self._read_only:
            raise PermissionError(
                "READONLY_INVALID_LEDGER: cannot append reveal to a ledger that failed verification"
            )
        t_hash = _assert_sha256_hex(target_commit_chain_hash, "target_commit_chain_hash")
        if t_hash not in self._commits_by_hash:
            raise KeyError(f"Unknown target_commit_chain_hash: {t_hash}")

        commit_rec, commit_meta = self._commits_by_hash[t_hash]
        commit_mode: DataMode = commit_meta["execution_mode"]
        rev_ts = assert_utc_ns_int64(reveal_ts_ns, "reveal_ts_ns", data_mode=commit_mode)
        if rev_ts < commit_rec.market_close_ts_ns:
            raise PrematureRevealError(
                f"PREMATURE_REVEAL_REJECTED: reveal_ts_ns ({rev_ts}) < "
                f"market_close_ts_ns ({commit_rec.market_close_ts_ns})"
            )
        if self._records and rev_ts < self._records[-1].record_ts_ns:
            raise LedgerClockError(
                f"Reveal timestamp ({rev_ts}) precedes previous ledger record "
                f"({self._records[-1].record_ts_ns})"
            )
        if not realized_horizon_returns:
            raise ValueError("realized_horizon_returns must contain at least 1 matured horizon")

        # P0-B4-5: Exact IEEE-754 byte equality against pre-open committed risk forecasts & gamma!
        c_var = float(commit_meta["var_loss_forecast"])
        c_es = float(commit_meta["es_loss_forecast"])
        c_gam = float(commit_meta["wwz26_gamma"])
        if var_loss_forecast is not None and _enc_f64(
            float(var_loss_forecast), "var_loss_forecast"
        ) != _enc_f64(c_var, "var_loss_forecast"):
            raise ValueError(
                f"POST_CLOSE_RISK_FORECAST_OVERRIDE_FORBIDDEN: var_loss_forecast "
                f"{var_loss_forecast!r} != pre-open committed {c_var!r}"
            )
        if es_loss_forecast is not None and _enc_f64(
            float(es_loss_forecast), "es_loss_forecast"
        ) != _enc_f64(c_es, "es_loss_forecast"):
            raise ValueError(
                f"POST_CLOSE_RISK_FORECAST_OVERRIDE_FORBIDDEN: es_loss_forecast "
                f"{es_loss_forecast!r} != pre-open committed {c_es!r}"
            )
        if wwz26_gamma is not None and _enc_f64(float(wwz26_gamma), "wwz26_gamma") != _enc_f64(
            c_gam, "wwz26_gamma"
        ):
            raise ValueError(
                f"POST_CLOSE_RISK_FORECAST_OVERRIDE_FORBIDDEN: wwz26_gamma "
                f"{wwz26_gamma!r} != pre-open committed {c_gam!r}"
            )

        # P0-B4-6: Per-horizon maturity gating, unavailable horizon block, Mode A seal & dedup
        already_rev = self._revealed_horizons.setdefault(t_hash, set())
        h_mat_map: dict[HorizonId, int | None] = commit_meta["horizon_matured_ts_ns"]
        committed_preds: dict[HorizonId, float] = commit_meta["horizon_predictions"]
        scoring_h: HorizonId = commit_meta["portfolio_scoring_horizon"]
        sq_errs: list[float] = []
        hits = 0
        for hid, real_r in realized_horizon_returns.items():
            if hid not in committed_preds:
                raise ValueError(f"Horizon {hid} not present in target commitment")
            if hid in already_rev:
                raise ValueError(f"Horizon {hid.name} for commitment {t_hash} already revealed")
            req_mat = h_mat_map[hid]
            if req_mat is None:
                raise PrematureRevealError(
                    f"UNAVAILABLE_HORIZON_REVEAL_FORBIDDEN: horizon {hid.name} never traded / "
                    f"is unavailable for commitment {t_hash}"
                )
            if commit_mode == DataMode.MODE_A_PRE2024 and req_mat >= SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"MODE_A_SEAL_VIOLATION: horizon {hid.name} matures at {req_mat} >= "
                    f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}) and cannot be revealed in Mode A"
                )
            if rev_ts < req_mat:
                raise PrematureRevealError(
                    f"PREMATURE_HORIZON_REVEAL_REJECTED: horizon {hid.name} matures at {req_mat} "
                    f"> reveal_ts_ns {rev_ts}"
                )
            rr = assert_finite_fp64(real_r, f"realized[{hid.name}]")
            pr = committed_preds[hid]
            sq_errs.append((rr - pr) ** 2)
            if (rr >= 0.0 and pr >= 0.0) or (rr < 0.0 and pr < 0.0):
                hits += 1
        mse = math.fsum(sq_errs) / float(len(sq_errs))
        hit_rate = float(hits) / float(len(sq_errs))

        # P0-B4-6: Portfolio WWZ26 bet is bound to `portfolio_scoring_horizon` — mandatory once!
        wwz_already = t_hash in self._wwz_revealed_commits
        scoring_due_now = scoring_h in realized_horizon_returns
        if scoring_due_now:
            if apply_wwz26_update is False:
                raise ValueError(
                    f"MANDATORY_PORTFOLIO_SCORING_HORIZON_WWZ26_SKIP_FORBIDDEN: "
                    f"bound scoring horizon {scoring_h.name} is being revealed"
                )
            do_wwz = True
        else:
            if apply_wwz26_update is True:
                raise ValueError(
                    f"UNBOUND_HORIZON_WWZ26_UPDATE_FORBIDDEN: WWZ26 update is bound to "
                    f"{scoring_h.name}, not {sorted(h.name for h in realized_horizon_returns)}"
                )
            do_wwz = False
        if do_wwz and wwz_already:
            raise ValueError(
                f"DUPLICATE_WWZ26_REVEAL_FORBIDDEN: portfolio WWZ26 already applied for {t_hash}"
            )

        ret_f = assert_finite_fp64(realized_portfolio_return, "realized_portfolio_return")
        c_epoch = commit_rec.wwz26_restart_epoch
        # P0-B4-7: Enforce earliest outstanding scoring maturity order per epoch (prevents
        # reverse-order e=0 reveal from suppressing an earlier matured e=+inf rejection!)
        if do_wwz:
            outstanding = [
                (sc_m_i, op_i, h_i)
                for op_i, sc_m_i, h_i in self._epoch_scoring_intervals.get(c_epoch, ())
                if h_i not in self._wwz_revealed_commits
            ]
            if not outstanding:
                raise ValueError(f"NO_OUTSTANDING_WWZ26_SCORING_COMMIT: epoch={c_epoch}")
            earliest_mat, _earliest_open, earliest_hash = min(outstanding)
            if t_hash != earliest_hash:
                raise ValueError(
                    f"OUT_OF_ORDER_WWZ26_SCORING_REVEAL_FORBIDDEN: epoch={c_epoch} must reveal "
                    f"earliest unrevealed scoring commit {earliest_hash[:12]} "
                    f"(maturity={earliest_mat}) before {t_hash[:12]}"
                )
        prior_wwz = self._epoch_wwz26_state[c_epoch]
        if do_wwz:
            # P1-B4-15: Exact Tier A rational/high-prec factor & boundary comparison!
            tracker = self._epoch_wwz26_tracker[c_epoch]
            ev_disp, updated_wwz = tracker.advance_bet(
                loss=-ret_f,
                var_loss=c_var,
                es_loss=c_es,
                gamma=c_gam,
            )
            e_step_wire = sys.float_info.max if math.isinf(ev_disp) else float(ev_disp)
        else:
            e_step_wire = 1.0
            updated_wwz = prior_wwz

        reveal_payload = PostCloseRevealPayload(
            target_commit_chain_hash=t_hash,
            reveal_ts_ns=rev_ts,
            realized_horizon_returns=dict(realized_horizon_returns),
            realized_portfolio_return=ret_f,
            var_loss_forecast=c_var,
            es_loss_forecast=c_es,
            wwz26_gamma=c_gam,
            wwz26_e_value_step=e_step_wire,
            updated_wwz26_state=updated_wwz,
            matured_horizon_mse=mse,
            directional_hit_rate=hit_rate,
            apply_wwz26_update=do_wwz,
        )
        payload_bytes = _encode_reveal_payload_tlv(reveal_payload)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        seq_no = len(self._records)
        prev_hash = self.chain_head_hash
        sig_hex = self._compute_record_hmac(prev_hash, payload_bytes)
        chain_hash = self._compute_chain_hash(seq_no, prev_hash, payload_sha, sig_hex)

        rec = LedgerRecord(
            seq_no=seq_no,
            kind=LedgerRecordKind.POSTCLOSE_REVEAL,
            record_ts_ns=rev_ts,
            market_open_ts_ns=commit_rec.market_open_ts_ns,
            market_close_ts_ns=commit_rec.market_close_ts_ns,
            prev_chain_hash=prev_hash,
            payload_bytes=payload_bytes,
            payload_sha256=payload_sha,
            hmac_signature_hex=sig_hex,
            chain_hash=chain_hash,
            target_commit_chain_hash=t_hash,
            model_sha256=commit_rec.model_sha256,
            dataset_manifest_sha256=commit_rec.dataset_manifest_sha256,
            p_abstain=commit_rec.p_abstain,
            wwz26_state=updated_wwz,
            tsa_accuracy_ns=commit_rec.tsa_accuracy_ns,
            has_executable_mt15_tickets=commit_rec.has_executable_mt15_tickets,
            has_mt15_tickets=commit_rec.has_mt15_tickets,
            portfolio_scoring_horizon=commit_rec.portfolio_scoring_horizon,
            wwz26_restart_epoch=c_epoch,
        )
        self._records.append(rec)
        already_rev.update(realized_horizon_returns.keys())
        if do_wwz:
            self._wwz_revealed_commits.add(t_hash)
            self._epoch_wwz26_state[c_epoch] = updated_wwz
            if self._active_wwz26_epoch == c_epoch:
                self._active_wwz26_state = updated_wwz
        return rec, reveal_payload

    def export_timestamp_envelope(
        self,
        seq_no: int = -1,
        *,
        tsa_response_der: bytes | None = None,
        bitcoin_block_height: int | None = None,
        trusted_bitcoin_headers: Mapping[int, bytes] | None = None,
    ) -> dict[str, Any]:
        """Export verifiable RFC-3161/5816 + RFC-9162 Merkle + OTS v1 JSON envelope.

        P0-B4-4: NEVER reports `BITCOIN_BLOCK_ATTESTED` without verifying the OTS leaf against
        a trusted Bitcoin block header's 32-byte Merkle root!
        """
        if not self._records:
            raise ValueError("Cannot export timestamp envelope from an empty ledger")
        rec = self._records[seq_no]
        tree_size = rec.seq_no + 1
        merkle_leaves = [bytes.fromhex(r.chain_hash) for r in self._records[:tree_size]]
        merkle_root = rfc9162_merkle_tree_hash(merkle_leaves).hex()
        inc_proof = [p.hex() for p in rfc9162_inclusion_proof(merkle_leaves, rec.seq_no)]
        chain_digest = bytes.fromhex(rec.chain_hash)
        nonce_u64 = int.from_bytes(
            hashlib.sha256(_DOMAIN_RFC3161_NONCE + chain_digest).digest()[:8], "big"
        )
        tsq_der = build_rfc3161_timestamp_request_der(chain_digest, nonce=nonce_u64)
        ots_bytes, ots_leaf_hex = _build_ots_v1_commitment_bytes(
            chain_digest, bitcoin_block_height=bitcoin_block_height
        )
        parsed_ots = parse_ots_v1_proof(ots_bytes, trusted_bitcoin_headers=trusted_bitcoin_headers)
        ots_status = str(parsed_ots["attestations"][0]["kind"])

        rfc_block: dict[str, Any] = {
            "hash_algorithm": "sha256",
            "oid": "2.16.840.1.101.3.4.2.1",
            "nonce": nonce_u64,
            "cert_req": True,
            "require_ess_cert_id_v2": True,
            "tsq_der_hex": tsq_der.hex(),
            "tsq_der_b64": base64.b64encode(tsq_der).decode("ascii"),
            "tsa_response_der_hex": tsa_response_der.hex()
            if tsa_response_der is not None
            else None,
        }
        body: dict[str, Any] = {
            "schema": "v15.preopen_timestamp_envelope.2",
            "timestamp_status": (
                "SIGNED_TSA_RESPONSE_ATTACHED"
                if tsa_response_der is not None
                else "PENDING_TSA_REQUEST"
            ),
            "seq_no": rec.seq_no,
            "record_kind": rec.kind.name,
            "chain_head_hash": rec.chain_hash,
            "prev_chain_hash": rec.prev_chain_hash,
            "payload_sha256": rec.payload_sha256,
            "commit_ts_ns": rec.record_ts_ns,
            "tsa_accuracy_ns": rec.tsa_accuracy_ns,
            "market_open_ts_ns": rec.market_open_ts_ns,
            "market_close_ts_ns": rec.market_close_ts_ns,
            "model_sha256": rec.model_sha256,
            "dataset_manifest_sha256": rec.dataset_manifest_sha256,
            "rfc9162_merkle": {
                "tree_size": tree_size,
                "leaf_index": rec.seq_no,
                "merkle_root_hex": merkle_root,
                "inclusion_proof_hex": inc_proof,
            },
            "rfc3161_tsa": rfc_block,
            "opentimestamps": {
                "version": 1,
                "hash_op": "OP_SHA256",
                "attestation_status": ots_status,
                "merkle_leaf_sha256": ots_leaf_hex,
                "ots_proof_hex": ots_bytes.hex(),
                "ots_proof_b64": base64.b64encode(ots_bytes).decode("ascii"),
            },
        }
        canonical_json = json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        body["envelope_sha256"] = hashlib.sha256(canonical_json).hexdigest()
        return body

    def verify_chain(self) -> ChainVerificationReport:
        """Verify EVERY hash link, HMAC, CRC32C, MT15 signature, outer field, & WWZ continuity."""
        expected_prev = GENESIS_CHAIN_HASH
        seen_commits: dict[str, tuple[LedgerRecord, dict[str, Any]]] = {}
        seen_rev_horizons: dict[str, set[HorizonId]] = {}
        seen_wwz_commits: set[str] = set()
        epoch_wwz_state: dict[int, WWZ26AuditState] = {}
        epoch_wwz_tracker: dict[int, _WWZ26ExactTracker] = {}
        epoch_scoring_intervals: dict[int, list[tuple[int, int, str]]] = {}
        ledger_wwz_state: WWZ26AuditState | None = None
        ledger_wwz_epoch: int | None = None
        n_commits = 0
        n_reveals = 0
        last_ts: int | None = None

        def _fail(seq: int, reason: str) -> ChainVerificationReport:
            return ChainVerificationReport(
                ok=False,
                n_records=len(self._records),
                n_commits=n_commits,
                n_reveals=n_reveals,
                chain_head_hash=self.chain_head_hash,
                first_error_seq=seq,
                error_reason=reason,
            )

        for idx, rec in enumerate(self._records):
            if rec.seq_no != idx:
                return _fail(idx, f"NON_CONTIGUOUS_SEQ_NO: got {rec.seq_no}, expected {idx}")
            if rec.prev_chain_hash != expected_prev:
                return _fail(idx, "PREV_CHAIN_HASH_MISMATCH")
            if last_ts is not None and rec.record_ts_ns < last_ts:
                return _fail(idx, "NON_MONOTONIC_LEDGER_TIMESTAMP")

            actual_payload_sha = hashlib.sha256(rec.payload_bytes).hexdigest()
            if actual_payload_sha != rec.payload_sha256:
                return _fail(idx, "PAYLOAD_SHA256_TAMPERED")

            expected_hmac = self._compute_record_hmac(rec.prev_chain_hash, rec.payload_bytes)
            if not hmac.compare_digest(expected_hmac, rec.hmac_signature_hex):
                return _fail(idx, "HMAC_SIGNATURE_INVALID")

            expected_chain = self._compute_chain_hash(
                rec.seq_no, rec.prev_chain_hash, rec.payload_sha256, rec.hmac_signature_hex
            )
            if expected_chain != rec.chain_hash:
                return _fail(idx, "CHAIN_HASH_TAMPERED")

            try:
                if rec.kind == LedgerRecordKind.PREOPEN_COMMIT:
                    if rec.target_commit_chain_hash is not None:
                        return _fail(idx, "COMMIT_UNEXPECTED_TARGET_HASH")
                    meta, _tickets = _decode_commit_payload_tlv(
                        rec.payload_bytes, verifier_key_ring=self._verifier_key_ring
                    )
                    if meta["commit_ts_ns"] + meta["tsa_accuracy_ns"] >= meta["market_open_ts_ns"]:
                        return _fail(idx, "POST_OPEN_COMMIT_VIOLATION")
                    if (
                        rec.record_ts_ns != meta["commit_ts_ns"]
                        or rec.tsa_accuracy_ns != meta["tsa_accuracy_ns"]
                        or rec.market_open_ts_ns != meta["market_open_ts_ns"]
                        or rec.market_close_ts_ns != meta["market_close_ts_ns"]
                        or rec.model_sha256 != meta["model_sha256"]
                        or rec.dataset_manifest_sha256 != meta["dataset_manifest_sha256"]
                        or rec.p_abstain != meta["p_abstain"]
                        or rec.wwz26_state != meta["wwz26_state"]
                        or rec.has_executable_mt15_tickets != meta["has_executable_mt15_tickets"]
                        or rec.has_mt15_tickets != meta["has_mt15_tickets"]
                        or rec.portfolio_scoring_horizon != meta["portfolio_scoring_horizon"]
                        or rec.wwz26_restart_epoch != meta["wwz26_restart_epoch"]
                    ):
                        return _fail(idx, "COMMIT_METADATA_DIVERGES_FROM_SIGNED_PAYLOAD")

                    # P0-B4-7: Verify WWZ26 continuity & non-overlapping scoring intervals!
                    c_epoch = int(meta["wwz26_restart_epoch"])
                    c_wwz: WWZ26AuditState = meta["wwz26_state"]
                    if ledger_wwz_state is not None and ledger_wwz_epoch is not None:
                        if c_epoch == ledger_wwz_epoch:
                            if c_wwz.encode() != ledger_wwz_state.encode():
                                return _fail(idx, "WWZ26_CHAIN_CONTINUITY_BROKEN")
                        elif c_epoch == ledger_wwz_epoch + 1:
                            if not str(meta["wwz26_restart_reason"]).strip():
                                return _fail(idx, "WWZ26_RESTART_REASON_MISSING")
                        else:
                            return _fail(idx, "WWZ26_RESTART_EPOCH_NON_MONOTONIC")

                    sc_h: HorizonId = meta["portfolio_scoring_horizon"]
                    sc_mat = meta["horizon_matured_ts_ns"][sc_h]
                    if sc_mat is None:
                        return _fail(idx, "UNAVAILABLE_PORTFOLIO_SCORING_HORIZON")
                    for prev_open, prev_mat, _ in epoch_scoring_intervals.get(c_epoch, ()):
                        if int(meta["market_open_ts_ns"]) < prev_mat and prev_open < int(sc_mat):
                            return _fail(idx, "OVERLAPPING_WWZ26_SCORING_INTERVAL")

                    seen_commits[rec.chain_hash] = (rec, meta)
                    seen_rev_horizons[rec.chain_hash] = set()
                    if c_epoch not in epoch_wwz_state:
                        epoch_wwz_state[c_epoch] = c_wwz
                        epoch_wwz_tracker[c_epoch] = _WWZ26ExactTracker(c_wwz)
                    epoch_scoring_intervals.setdefault(c_epoch, []).append(
                        (int(meta["market_open_ts_ns"]), int(sc_mat), rec.chain_hash)
                    )
                    ledger_wwz_state = epoch_wwz_state[c_epoch]
                    ledger_wwz_epoch = c_epoch
                    n_commits += 1

                elif rec.kind == LedgerRecordKind.POSTCLOSE_REVEAL:
                    rev = _decode_reveal_payload_tlv(rec.payload_bytes)
                    if rev.target_commit_chain_hash not in seen_commits:
                        return _fail(idx, "REVEAL_TARGET_COMMIT_MISSING")
                    c_rec, c_meta = seen_commits[rev.target_commit_chain_hash]
                    c_mode: DataMode = c_meta["execution_mode"]
                    if c_mode == DataMode.MODE_A_PRE2024 and rev.reveal_ts_ns >= SEAL_CUTOFF_TS_NS:
                        return _fail(idx, "MODE_A_SEAL_VIOLATION")
                    if rev.reveal_ts_ns < c_rec.market_close_ts_ns:
                        return _fail(idx, "PREMATURE_REVEAL_VIOLATION")

                    # P0-B4-7: Verify EVERY outer metadata field against signed target commit!
                    if (
                        rec.record_ts_ns != rev.reveal_ts_ns
                        or rec.target_commit_chain_hash != rev.target_commit_chain_hash
                        or rec.model_sha256 != c_rec.model_sha256
                        or rec.dataset_manifest_sha256 != c_rec.dataset_manifest_sha256
                        or rec.market_open_ts_ns != c_rec.market_open_ts_ns
                        or rec.market_close_ts_ns != c_rec.market_close_ts_ns
                        or rec.p_abstain != c_rec.p_abstain
                        or rec.tsa_accuracy_ns != c_rec.tsa_accuracy_ns
                        or rec.has_executable_mt15_tickets != c_rec.has_executable_mt15_tickets
                        or rec.has_mt15_tickets != c_rec.has_mt15_tickets
                        or rec.portfolio_scoring_horizon != c_rec.portfolio_scoring_horizon
                        or rec.wwz26_restart_epoch != c_rec.wwz26_restart_epoch
                        or rec.wwz26_state != rev.updated_wwz26_state
                    ):
                        return _fail(idx, "REVEAL_METADATA_DIVERGES_FROM_SIGNED_PAYLOAD")

                    # P0-B4-5: Exact canonical IEEE-754 byte equality (ZERO float tolerance!)
                    rev_risk_bytes = (
                        _enc_f64(rev.var_loss_forecast, "var_loss_forecast")
                        + _enc_f64(rev.es_loss_forecast, "es_loss_forecast")
                        + _enc_f64(rev.wwz26_gamma, "wwz26_gamma")
                    )
                    if rev_risk_bytes != c_meta["risk_forecast_bytes"]:
                        return _fail(idx, "REVEAL_RISK_FORECAST_DIVERGES_FROM_COMMIT")

                    # P0-B4-6: Verify per-horizon maturities, unavailable block, Mode A & dedup
                    if not rev.realized_horizon_returns:
                        return _fail(idx, "REVEAL_EMPTY_HORIZONS")
                    h_mat_map: dict[HorizonId, int | None] = c_meta["horizon_matured_ts_ns"]
                    committed_h: dict[HorizonId, float] = c_meta["horizon_predictions"]
                    scoring_h: HorizonId = c_meta["portfolio_scoring_horizon"]
                    rev_h_set = seen_rev_horizons[rev.target_commit_chain_hash]
                    sq_e: list[float] = []
                    hits = 0
                    for hid, rr in rev.realized_horizon_returns.items():
                        if hid not in committed_h:
                            return _fail(idx, "REVEAL_UNKNOWN_HORIZON")
                        if hid in rev_h_set:
                            return _fail(idx, "DUPLICATE_HORIZON_REVEAL")
                        req_m = h_mat_map[hid]
                        if req_m is None:
                            return _fail(idx, "UNAVAILABLE_HORIZON_REVEAL")
                        if c_mode == DataMode.MODE_A_PRE2024 and req_m >= SEAL_CUTOFF_TS_NS:
                            return _fail(idx, "MODE_A_SEAL_VIOLATION")
                        if rev.reveal_ts_ns < req_m:
                            return _fail(idx, "PREMATURE_HORIZON_REVEAL")
                        pr = committed_h[hid]
                        sq_e.append((rr - pr) ** 2)
                        if (rr >= 0.0 and pr >= 0.0) or (rr < 0.0 and pr < 0.0):
                            hits += 1
                    exp_mse = math.fsum(sq_e) / float(len(sq_e))
                    if abs(exp_mse - rev.matured_horizon_mse) > 1e-12:
                        return _fail(idx, "REVEAL_HORIZON_MSE_INCONSISTENT")
                    exp_hit = float(hits) / float(len(sq_e))
                    if abs(exp_hit - rev.directional_hit_rate) > 1e-12:
                        return _fail(idx, "REVEAL_HIT_RATE_INCONSISTENT")

                    # P0-B4-6: Verify mandatory once-only WWZ26 alignment with scoring horizon
                    scoring_due_now = scoring_h in rev.realized_horizon_returns
                    if rev.apply_wwz26_update != scoring_due_now:
                        return _fail(idx, "REVEAL_WWZ26_SCORING_HORIZON_MISMATCH")

                    # P0-B4-5, P0-B4-7 & P1-B4-15: Replay strictly in earliest scoring maturity
                    # order per epoch using Tier A exact rational boundary comparison!
                    c_epoch = c_rec.wwz26_restart_epoch
                    prior_wwz = epoch_wwz_state[c_epoch]
                    if rev.apply_wwz26_update:
                        if rev.target_commit_chain_hash in seen_wwz_commits:
                            return _fail(idx, "DUPLICATE_WWZ26_REVEAL")
                        outstanding = [
                            (sc_m_i, op_i, h_i)
                            for op_i, sc_m_i, h_i in epoch_scoring_intervals.get(c_epoch, ())
                            if h_i not in seen_wwz_commits
                        ]
                        if not outstanding:
                            return _fail(idx, "NO_OUTSTANDING_WWZ26_SCORING_COMMIT")
                        _, _, earliest_hash = min(outstanding)
                        if rev.target_commit_chain_hash != earliest_hash:
                            return _fail(idx, "OUT_OF_ORDER_WWZ26_SCORING_REVEAL")
                        exp_ev_disp, exp_wwz = epoch_wwz_tracker[c_epoch].advance_bet(
                            loss=-rev.realized_portfolio_return,
                            var_loss=float(c_meta["var_loss_forecast"]),
                            es_loss=float(c_meta["es_loss_forecast"]),
                            gamma=float(c_meta["wwz26_gamma"]),
                        )
                        exp_e_wire = (
                            sys.float_info.max if math.isinf(exp_ev_disp) else float(exp_ev_disp)
                        )
                        if _enc_f64(exp_e_wire, "wwz26_e_value_step") != _enc_f64(
                            rev.wwz26_e_value_step, "wwz26_e_value_step"
                        ):
                            return _fail(idx, "REVEAL_WWZ26_EVALUE_INCONSISTENT")
                        if exp_wwz.encode() != rev.updated_wwz26_state.encode():
                            return _fail(idx, "REVEAL_WWZ26_TRANSITION_INCONSISTENT")
                        seen_wwz_commits.add(rev.target_commit_chain_hash)
                        epoch_wwz_state[c_epoch] = exp_wwz
                        if ledger_wwz_epoch == c_epoch:
                            ledger_wwz_state = exp_wwz
                    else:
                        if (
                            abs(rev.wwz26_e_value_step - 1.0) > 1e-15
                            or rev.updated_wwz26_state.encode() != prior_wwz.encode()
                        ):
                            return _fail(idx, "REVEAL_WWZ26_NOOP_STATE_TAMPERED")

                    rev_h_set.update(rev.realized_horizon_returns.keys())
                    n_reveals += 1
                else:
                    return _fail(idx, f"UNKNOWN_RECORD_KIND: {rec.kind}")
            except Exception as exc:
                return _fail(idx, f"PAYLOAD_DECODE_OR_INTEGRITY_ERROR: {exc}")

            expected_prev = rec.chain_hash
            last_ts = rec.record_ts_ns

        return ChainVerificationReport(
            ok=True,
            n_records=len(self._records),
            n_commits=n_commits,
            n_reveals=n_reveals,
            chain_head_hash=expected_prev,
            first_error_seq=None,
            error_reason="OK",
        )

    @staticmethod
    def _read_disk_head_hash(dst: Path) -> str:
        """Read the persisted chain head hash from an existing JSONL file (or GENESIS if absent)."""
        if not dst.exists():
            return GENESIS_CHAIN_HASH
        raw = dst.read_text(encoding="utf-8").strip()
        if not raw:
            return GENESIS_CHAIN_HASH
        last_line = raw.splitlines()[-1]

        def _reject_json_nonfinite(tok: str) -> Any:
            raise ValueError(f"Non-RFC-8259 JSON constant rejected in ledger: {tok!r}")

        obj = json.loads(last_line, parse_constant=_reject_json_nonfinite)
        return str(obj["chain_hash"])

    def write_jsonl(
        self,
        path: Path,
        *,
        expected_disk_head_hash: str | None = None,
    ) -> None:
        """Persist the append-only ledger atomically with lock, optimistic head check & dir fsync.

        - NEW-P1-B4-4: Rejects persistence from a read-only unverified inspection handle!
        - P1-B4-New3: NEVER truncates the destination in place — crash-safe atomic replacement!
        - P1-B4-New9: Serializes publication via exclusive `fcntl.flock`, compares on-disk chain
          head against expected head under the lock (rejecting concurrent stale writes so
          acknowledged appends can NEVER be silently lost!), and fsyncs the parent directory!
        """
        if self._read_only:
            raise PermissionError(
                "READONLY_INVALID_LEDGER: cannot persist a ledger that failed verification"
            )
        lines: list[str] = []
        chain_hashes_in_mem: set[str] = {GENESIS_CHAIN_HASH}
        for rec in self._records:
            chain_hashes_in_mem.add(rec.chain_hash)
            obj = {
                "seq_no": rec.seq_no,
                "kind": int(rec.kind),
                "record_ts_ns": rec.record_ts_ns,
                "market_open_ts_ns": rec.market_open_ts_ns,
                "market_close_ts_ns": rec.market_close_ts_ns,
                "prev_chain_hash": rec.prev_chain_hash,
                "payload_hex": rec.payload_bytes.hex(),
                "payload_sha256": rec.payload_sha256,
                "hmac_signature_hex": rec.hmac_signature_hex,
                "chain_hash": rec.chain_hash,
                "target_commit_chain_hash": rec.target_commit_chain_hash,
                "model_sha256": rec.model_sha256,
                "dataset_manifest_sha256": rec.dataset_manifest_sha256,
                "p_abstain": rec.p_abstain,
                "tsa_accuracy_ns": rec.tsa_accuracy_ns,
                "has_executable_mt15_tickets": rec.has_executable_mt15_tickets,
                "has_mt15_tickets": rec.has_mt15_tickets,
                "portfolio_scoring_horizon": int(rec.portfolio_scoring_horizon),
                "wwz26_restart_epoch": rec.wwz26_restart_epoch,
                "wwz26_state": (
                    None
                    if rec.wwz26_state is None
                    else {
                        "wealth": rec.wwz26_state.wealth,
                        "log_wealth": rec.wwz26_state.log_wealth,
                        "n_active_bets": rec.wwz26_state.n_active_bets,
                        "rejected": rec.wwz26_state.rejected,
                        "delta": rec.wwz26_state.delta,
                        "p_tail": rec.wwz26_state.p_tail,
                        "absorbing_zero": rec.wwz26_state.absorbing_zero,
                        "absorbing_inf": rec.wwz26_state.absorbing_inf,
                    }
                ),
            }
            lines.append(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False))
        content = "\n".join(lines) + ("\n" if lines else "")
        dst = Path(path).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        exp_head = (
            _assert_sha256_hex(expected_disk_head_hash, "expected_disk_head_hash")
            if expected_disk_head_hash is not None
            else self._persisted_head_by_path.get(dst, GENESIS_CHAIN_HASH)
        )
        lock_path = dst.parent / f".{dst.name}.lock"
        tmp_path: Path | None = None
        with open(lock_path, "a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                disk_head = self._read_disk_head_hash(dst)
                if disk_head != exp_head:
                    raise RuntimeError(
                        f"CONCURRENT_LEDGER_WRITE_CONFLICT: on-disk chain head "
                        f"{disk_head[:16]} != writer expected head {exp_head[:16]}"
                    )
                if disk_head not in chain_hashes_in_mem:
                    raise RuntimeError(
                        f"CONCURRENT_LEDGER_WRITE_CONFLICT: on-disk chain head "
                        f"{disk_head[:16]} is not an ancestor of writer chain"
                    )
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=dst.parent,
                    prefix=f".{dst.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_path = Path(fh.name)
                    fh.write(content)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, dst)
                tmp_path = None
                dir_fd = os.open(str(dst.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
                self._persisted_head_by_path[dst] = self.chain_head_hash
            except Exception:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @classmethod
    def load_jsonl(
        cls,
        path: Path,
        *,
        hmac_secret_key: bytes,
        key_id: bytes = bytes(range(16)),
        mt15_verifier_key_ring: Mapping[bytes, bytes | Callable[[bytes, bytes], bool]]
        | None = None,
        allow_unverified_readonly: bool = False,
        allow_empty_genesis: bool = False,
    ) -> PreOpenCryptographicAuditLedger:
        """Reload a persisted ledger from JSONL with fail-closed verification.

        - NEW-P1-B4-4: When `allow_unverified_readonly=True`, returns a strictly read-only
          inspection handle with immutable `records` tuple whose `commit_pre_open()`,
          `reveal_post_close()`, and `write_jsonl()` ALWAYS raise `PermissionError`!
        - P1-B4-New3: Fails closed on 0-record existing files (`EMPTY_LEDGER_FILE_FORBIDDEN`)
          unless caller explicitly passes `allow_empty_genesis=True`!
        """
        ledger = cls(
            hmac_secret_key=hmac_secret_key,
            key_id=key_id,
            mt15_verifier_key_ring=mt15_verifier_key_ring,
        )
        text = Path(path).read_text(encoding="utf-8").strip()
        if not text:
            if allow_empty_genesis:
                return ledger
            raise ValueError(
                "EMPTY_LEDGER_FILE_FORBIDDEN: persisted ledger file is empty (possible "
                "truncated/corrupted store); pass allow_empty_genesis=True to explicitly "
                "initialize an empty genesis ledger"
            )

        # NEW-P2-B4-5: Enforce strict exact JSON types on EVERY field (reject 0.5/"false"/[]!)
        def _req_int(d: Mapping[str, Any], key: str, default: Any = _UNSPECIFIED) -> int:
            val = d.get(key, default) if default is not _UNSPECIFIED else d[key]
            if type(val) is not int:
                raise ValueError(
                    f"JSONL_TYPE_ERROR: field {key!r} must be exact int, got {type(val).__name__}"
                )
            return val

        def _req_bool(d: Mapping[str, Any], key: str, default: Any = _UNSPECIFIED) -> bool:
            val = d.get(key, default) if default is not _UNSPECIFIED else d[key]
            if type(val) is not bool:
                raise ValueError(
                    f"JSONL_TYPE_ERROR: field {key!r} must be exact bool, got {type(val).__name__}"
                )
            return val

        def _req_float(d: Mapping[str, Any], key: str, *, allow_inf: bool = False) -> float:
            val = d[key]
            if type(val) not in (int, float):
                raise ValueError(
                    f"JSONL_TYPE_ERROR: field {key!r} must be exact number, "
                    f"got {type(val).__name__}"
                )
            fv = float(val)
            if math.isnan(fv) or (not allow_inf and not math.isfinite(fv)):
                raise ValueError(f"JSONL_TYPE_ERROR: field {key!r} must be finite")
            return fv

        def _req_str(d: Mapping[str, Any], key: str) -> str:
            val = d[key]
            if type(val) is not str:
                raise ValueError(
                    f"JSONL_TYPE_ERROR: field {key!r} must be exact str, got {type(val).__name__}"
                )
            return val

        def _req_opt_str(d: Mapping[str, Any], key: str) -> str | None:
            val = d[key]
            if val is not None and type(val) is not str:
                raise ValueError(
                    f"JSONL_TYPE_ERROR: field {key!r} must be str or None, got {type(val).__name__}"
                )
            return val

        def _reject_json_nonfinite(tok: str) -> Any:
            raise ValueError(f"Non-RFC-8259 JSON constant rejected in ledger: {tok!r}")

        for line in text.splitlines():
            obj = json.loads(line, parse_constant=_reject_json_nonfinite)
            if not isinstance(obj, dict):
                raise ValueError("JSONL_TYPE_ERROR: ledger record line must be a JSON object")
            wwz_raw = obj["wwz26_state"]
            if wwz_raw is None:
                wwz_st = None
            else:
                if not isinstance(wwz_raw, dict):
                    raise ValueError("JSONL_TYPE_ERROR: wwz26_state must be a JSON object or null")
                wwz_st = WWZ26AuditState(
                    wealth=_req_float(wwz_raw, "wealth", allow_inf=True),
                    log_wealth=_req_float(wwz_raw, "log_wealth", allow_inf=True),
                    n_active_bets=_req_int(wwz_raw, "n_active_bets"),
                    rejected=_req_bool(wwz_raw, "rejected"),
                    delta=_req_float(wwz_raw, "delta"),
                    p_tail=_req_float(wwz_raw, "p_tail"),
                    absorbing_zero=_req_bool(wwz_raw, "absorbing_zero", False),
                    absorbing_inf=_req_bool(wwz_raw, "absorbing_inf", False),
                )
            rec = LedgerRecord(
                seq_no=_req_int(obj, "seq_no"),
                kind=LedgerRecordKind(_req_int(obj, "kind")),
                record_ts_ns=_req_int(obj, "record_ts_ns"),
                market_open_ts_ns=_req_int(obj, "market_open_ts_ns"),
                market_close_ts_ns=_req_int(obj, "market_close_ts_ns"),
                prev_chain_hash=_req_str(obj, "prev_chain_hash"),
                payload_bytes=bytes.fromhex(_req_str(obj, "payload_hex")),
                payload_sha256=_req_str(obj, "payload_sha256"),
                hmac_signature_hex=_req_str(obj, "hmac_signature_hex"),
                chain_hash=_req_str(obj, "chain_hash"),
                target_commit_chain_hash=_req_opt_str(obj, "target_commit_chain_hash"),
                model_sha256=_req_str(obj, "model_sha256"),
                dataset_manifest_sha256=_req_str(obj, "dataset_manifest_sha256"),
                p_abstain=_req_float(obj, "p_abstain"),
                wwz26_state=wwz_st,
                tsa_accuracy_ns=_req_int(obj, "tsa_accuracy_ns", 0),
                has_executable_mt15_tickets=_req_bool(obj, "has_executable_mt15_tickets", False),
                has_mt15_tickets=_req_bool(obj, "has_mt15_tickets", False),
                portfolio_scoring_horizon=HorizonId(
                    _req_int(obj, "portfolio_scoring_horizon", int(HorizonId.H_1D))
                ),
                wwz26_restart_epoch=_req_int(obj, "wwz26_restart_epoch", 0),
            )
            ledger._records.append(rec)

        ver = ledger.verify_chain()
        if not ver.ok:
            if allow_unverified_readonly:
                ledger._read_only = True
                return ledger
            raise ValueError(
                f"LEDGER_JSONL_VERIFICATION_FAILED: seq={ver.first_error_seq} "
                f"reason={ver.error_reason}"
            )

        # P0-B4-7, P1-B4-15 & P2-B4-2: Rebuild per-epoch WWZ26 exact tracker & scoring intervals!
        for rec in ledger._records:
            if rec.kind == LedgerRecordKind.PREOPEN_COMMIT:
                meta, _ = _decode_commit_payload_tlv(
                    rec.payload_bytes, verifier_key_ring=ledger._verifier_key_ring
                )
                c_epoch = int(meta["wwz26_restart_epoch"])
                sc_h: HorizonId = meta["portfolio_scoring_horizon"]
                sc_mat = meta["horizon_matured_ts_ns"][sc_h]
                if sc_mat is None:
                    raise RuntimeError(
                        f"Missing horizon_matured_ts_ns for scoring horizon {sc_h!r}"
                    )
                ledger._commits_by_hash[rec.chain_hash] = (rec, meta)
                ledger._revealed_horizons[rec.chain_hash] = set()
                if c_epoch not in ledger._epoch_wwz26_state:
                    ledger._epoch_wwz26_state[c_epoch] = meta["wwz26_state"]
                    ledger._epoch_wwz26_tracker[c_epoch] = _WWZ26ExactTracker(meta["wwz26_state"])
                ledger._epoch_scoring_intervals.setdefault(c_epoch, []).append(
                    (int(meta["market_open_ts_ns"]), int(sc_mat), rec.chain_hash)
                )
                ledger._active_wwz26_state = ledger._epoch_wwz26_state[c_epoch]
                ledger._active_wwz26_epoch = c_epoch
            elif rec.kind == LedgerRecordKind.POSTCLOSE_REVEAL:
                rev = _decode_reveal_payload_tlv(rec.payload_bytes)
                ledger._revealed_horizons.setdefault(rev.target_commit_chain_hash, set()).update(
                    rev.realized_horizon_returns.keys()
                )
                if rev.apply_wwz26_update:
                    c_epoch = rec.wwz26_restart_epoch
                    _c_rec, c_meta = ledger._commits_by_hash[rev.target_commit_chain_hash]
                    ledger._wwz_revealed_commits.add(rev.target_commit_chain_hash)
                    _ev_r, rebuilt_wwz = ledger._epoch_wwz26_tracker[c_epoch].advance_bet(
                        loss=-rev.realized_portfolio_return,
                        var_loss=float(c_meta["var_loss_forecast"]),
                        es_loss=float(c_meta["es_loss_forecast"]),
                        gamma=float(c_meta["wwz26_gamma"]),
                    )
                    ledger._epoch_wwz26_state[c_epoch] = rebuilt_wwz
                    if ledger._active_wwz26_epoch == c_epoch:
                        ledger._active_wwz26_state = rebuilt_wwz
        ledger._persisted_head_by_path[Path(path).resolve()] = ledger.chain_head_hash
        return ledger


def verify_timestamp_envelope(
    envelope: Mapping[str, Any],
    *,
    trusted_tsa_certs_der: Sequence[bytes] | None = None,
    signature_verifier: Callable[..., bool] | None = None,
    require_external_tsa: bool = False,
    expected_market_open_ts_ns: int | None = None,
    authenticated_record: LedgerRecord | None = None,
    default_missing_accuracy_ns: int | None = None,
    trusted_bitcoin_headers: Mapping[int, bytes] | None = None,
    require_verified_bitcoin_attestation: bool = False,
) -> tuple[bool, str]:
    """Independently verify an exported RFC-3161/5816 + RFC-9162 + OTS v1 JSON envelope.

    P0-B4-4:
    - Binds `market_open_ts_ns` to an authenticated `LedgerRecord` or caller-supplied trusted
      `expected_market_open_ts_ns` whenever certifying external TSA pre-open timestamps (NEVER
      trusting unkeyed envelope JSON `market_open_ts_ns` to certify a TSA token!).
    - Runs full RFC 3161/5816/5652 X.509/CMS profile checks (`SignerInfo.sid`, algorithms, cert
      validity at `genTime`, `id-kp-timeStamping` EKU, explicit accuracy policy).
    - Requires real Merkle-root verification against `trusted_bitcoin_headers` before reporting
      Bitcoin attestation!
    """
    try:

        def _exact_int(val: Any) -> int | None:
            return val if type(val) is int else None

        def _exact_str(val: Any) -> str | None:
            return val if type(val) is str else None

        if envelope.get("schema") != "v15.preopen_timestamp_envelope.2":
            return False, "INVALID_ENVELOPE_SCHEMA"
        claimed_sha = _exact_str(envelope.get("envelope_sha256"))
        if claimed_sha is None:
            return False, "ENVELOPE_SHA256_MISMATCH"
        body_copy = {k: v for k, v in envelope.items() if k != "envelope_sha256"}
        canonical = json.dumps(
            body_copy, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != claimed_sha:
            return False, "ENVELOPE_SHA256_MISMATCH"

        raw_chain_h = _exact_str(envelope.get("chain_head_hash"))
        if raw_chain_h is None:
            return False, "INVALID_CHAIN_HEAD_HASH"
        chain_hash = _assert_sha256_hex(raw_chain_h, "chain_head_hash")
        chain_digest = bytes.fromhex(chain_hash)
        market_open_ts_ns = _exact_int(envelope.get("market_open_ts_ns"))
        if market_open_ts_ns is None:
            return False, "ENVELOPE_MARKET_OPEN_CUTOFF_MISMATCH"

        if authenticated_record is not None:
            if authenticated_record.chain_hash != chain_hash:
                return False, "ENVELOPE_CHAIN_HASH_MISMATCH_WITH_RECORD"
            if authenticated_record.prev_chain_hash != _exact_str(envelope.get("prev_chain_hash")):
                return False, "ENVELOPE_PREV_CHAIN_HASH_MISMATCH"
            if authenticated_record.payload_sha256 != _exact_str(envelope.get("payload_sha256")):
                return False, "ENVELOPE_PAYLOAD_SHA256_MISMATCH"
            if authenticated_record.seq_no != _exact_int(envelope.get("seq_no")):
                return False, "ENVELOPE_SEQ_NO_MISMATCH"
            if authenticated_record.kind.name != _exact_str(envelope.get("record_kind")):
                return False, "ENVELOPE_RECORD_KIND_MISMATCH"
            if authenticated_record.record_ts_ns != _exact_int(envelope.get("commit_ts_ns")):
                return False, "ENVELOPE_COMMIT_TS_MISMATCH"
            if authenticated_record.tsa_accuracy_ns != _exact_int(envelope.get("tsa_accuracy_ns")):
                return False, "ENVELOPE_TSA_ACCURACY_MISMATCH"
            if authenticated_record.market_open_ts_ns != market_open_ts_ns:
                return False, "ENVELOPE_MARKET_OPEN_CUTOFF_MISMATCH"
            if authenticated_record.market_close_ts_ns != _exact_int(
                envelope.get("market_close_ts_ns")
            ):
                return False, "ENVELOPE_MARKET_CLOSE_MISMATCH"
            if authenticated_record.model_sha256 != _exact_str(envelope.get("model_sha256")):
                return False, "ENVELOPE_MODEL_SHA256_MISMATCH"
            if authenticated_record.dataset_manifest_sha256 != _exact_str(
                envelope.get("dataset_manifest_sha256")
            ):
                return False, "ENVELOPE_DATASET_MANIFEST_SHA256_MISMATCH"
            mk_chk = envelope["rfc9162_merkle"]
            if _exact_int(mk_chk.get("leaf_index")) != authenticated_record.seq_no:
                return False, "ENVELOPE_MERKLE_LEAF_INDEX_MISMATCH"
            ts_sz = _exact_int(mk_chk.get("tree_size"))
            if ts_sz is None or ts_sz < authenticated_record.seq_no + 1:
                return False, "ENVELOPE_MERKLE_TREE_SIZE_MISMATCH"
        if expected_market_open_ts_ns is not None:
            if _exact_int(expected_market_open_ts_ns) != market_open_ts_ns:
                return False, "ENVELOPE_MARKET_OPEN_CUTOFF_MISMATCH"

        if envelope.get("record_kind") == LedgerRecordKind.PREOPEN_COMMIT.name:
            tsa_acc = _exact_int(envelope.get("tsa_accuracy_ns"))
            c_ts_env = _exact_int(envelope.get("commit_ts_ns"))
            if (
                tsa_acc is None
                or c_ts_env is None
                or tsa_acc < 0
                or (c_ts_env + tsa_acc >= market_open_ts_ns)
            ):
                return False, "ENVELOPE_POST_OPEN_COMMIT_VIOLATION"

        # Verify RFC 9162 Merkle inclusion proof for chain_hash against merkle_root
        mk = envelope["rfc9162_merkle"]
        mk_leaf_idx = _exact_int(mk.get("leaf_index"))
        mk_tree_sz = _exact_int(mk.get("tree_size"))
        if mk_leaf_idx is None or mk_tree_sz is None:
            return False, "RFC9162_MERKLE_INCLUSION_INVALID"
        inc_proof = [bytes.fromhex(h) for h in mk["inclusion_proof_hex"]]
        if not verify_rfc9162_inclusion_proof(
            chain_digest,
            mk_leaf_idx,
            mk_tree_sz,
            inc_proof,
            bytes.fromhex(str(mk["merkle_root_hex"])),
        ):
            return False, "RFC9162_MERKLE_INCLUSION_INVALID"

        # Verify RFC-3161/5816 TimeStampReq
        rfc = envelope["rfc3161_tsa"]
        if rfc.get("require_ess_cert_id_v2") is not True:
            return False, "RFC5816_ESS_CERT_ID_V2_REQUIRED"
        expected_nonce = int.from_bytes(
            hashlib.sha256(_DOMAIN_RFC3161_NONCE + chain_digest).digest()[:8], "big"
        )
        nonce_val = _exact_int(rfc.get("nonce"))
        if nonce_val is None or nonce_val != expected_nonce:
            return False, "RFC3161_NONCE_TAMPERED"
        expected_tsq = build_rfc3161_timestamp_request_der(chain_digest, nonce=nonce_val)
        got_tsq_hex = bytes.fromhex(str(rfc["tsq_der_hex"]))
        got_tsq_b64 = base64.b64decode(str(rfc["tsq_der_b64"]))
        if got_tsq_hex != expected_tsq or got_tsq_b64 != expected_tsq:
            return False, "RFC3161_DER_TAMPERED"

        # Verify official OpenTimestamps v1 detached proof & optional trusted Bitcoin Merkle root
        ots = envelope["opentimestamps"]
        got_ots_hex = bytes.fromhex(str(ots["ots_proof_hex"]))
        got_ots_b64 = base64.b64decode(str(ots["ots_proof_b64"]))
        if got_ots_hex != got_ots_b64:
            return False, "OTS_PROOF_ENCODING_MISMATCH"
        parsed_ots = parse_ots_v1_proof(
            got_ots_hex, trusted_bitcoin_headers=trusted_bitcoin_headers
        )
        if parsed_ots["file_digest_hex"] != chain_hash:
            return False, "OTS_FILE_DIGEST_MISMATCH"
        if parsed_ots["merkle_leaf_sha256"] != str(ots["merkle_leaf_sha256"]):
            return False, "OTS_MERKLE_LEAF_MISMATCH"
        btc_verified = any(
            a["kind"] == "BITCOIN_BLOCK_ATTESTED" and a.get("merkle_root_verified") is True
            for a in parsed_ots["attestations"]
        )
        if require_verified_bitcoin_attestation and not btc_verified:
            return False, "BITCOIN_MERKLE_ROOT_UNVERIFIED"
        if ots.get("attestation_status") == "BITCOIN_BLOCK_ATTESTED" and not btc_verified:
            return False, "UNVERIFIED_BITCOIN_ATTESTATION_CLAIM"

        # Verify signed RFC-3161/5816 TSA response when present (or fail closed if required!)
        tsr_hex = rfc.get("tsa_response_der_hex")
        if tsr_hex is None:
            if require_external_tsa:
                return False, "MISSING_EXTERNAL_TSA_RESPONSE"
            return True, "PENDING_TSA_REQUEST"

        # P0-B4-4: External TSA pre-open certification requires an authenticated cutoff!
        # Full record-level certification (`VERIFIED_EXTERNAL_TSA`) requires `authenticated_record`;
        # digest + cutoff verification alone returns distinct `VERIFIED_EXTERNAL_TSA_DIGEST_ONLY`!
        if authenticated_record is None and expected_market_open_ts_ns is None:
            return False, "UNAUTHENTICATED_ENVELOPE_MARKET_OPEN_CUTOFF"
        if not trusted_tsa_certs_der:
            return False, "NO_TRUSTED_TSA_CERTS_PROVIDED"
        tsr_der = bytes.fromhex(str(tsr_hex))
        tsa_res = verify_rfc3161_timestamp_response(
            tsr_der,
            expected_digest=chain_digest,
            expected_nonce=nonce_val,
            market_open_ts_ns=market_open_ts_ns,
            trusted_tsa_certs_der=trusted_tsa_certs_der,
            signature_verifier=signature_verifier,
            default_missing_accuracy_ns=default_missing_accuracy_ns,
        )
        if not tsa_res.ok:
            return False, tsa_res.reason
        if authenticated_record is None:
            return True, "VERIFIED_EXTERNAL_TSA_DIGEST_ONLY"
        return True, "VERIFIED_EXTERNAL_TSA"
    except Exception as exc:
        return False, f"ENVELOPE_VERIFICATION_ERROR: {exc}"


# ---------------------------------------------------------------------------
# Cross-Market OOD Degradation Audit (Frozen Transfer + WWZ26 + LTT Brake)
# ---------------------------------------------------------------------------
def _empirical_cvar_tail(losses: np.ndarray, p_tail: float) -> float:
    arr = np.asarray(losses, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    k = max(1, int(math.ceil(p_tail * arr.size)))
    worst_k = np.sort(arr)[-k:]
    return float(math.fsum(worst_k.tolist()) / float(worst_k.size))


def _max_drawdown_from_returns(returns: np.ndarray) -> float:
    """P1-B4-New10: Overflow-free log-equity drawdown via `-expm1(log_eq - log_peak)`."""
    log_eq = 0.0
    log_peak = 0.0
    max_dd = 0.0
    ruined = False
    for r in np.asarray(returns, dtype=np.float64).tolist():
        if ruined:
            max_dd = 1.0
            continue
        if r <= -1.0:
            ruined = True
            max_dd = 1.0
            continue
        log_eq += math.log1p(r)
        if log_eq > log_peak:
            log_peak = log_eq
        else:
            dd = -math.expm1(log_eq - log_peak)
            if dd > max_dd:
                max_dd = dd
    return max_dd


def _validate_int64_clock_array(raw: np.ndarray, name: str) -> np.ndarray:
    """Validate raw clock representation & signed int64 bounds BEFORE narrowing (P1-B4-14)."""
    if isinstance(raw, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a MaskedArray")
    if isinstance(raw, np.ndarray) and type(raw) is not np.ndarray:
        raise TypeError(f"{name} must be exact numpy.ndarray, got {type(raw).__name__}")
    if isinstance(raw, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be 1-D integer sequence/ndarray, got {type(raw).__name__}")
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.dtype.kind in ("m", "M", "b", "f", "c", "U", "S", "V"):
        raise ValueError(f"{name} must be integer UTC ns array, got dtype {arr.dtype}")
    if arr.dtype.kind == "u":
        raise ValueError(
            f"{name} must be signed integer UTC ns array: unsigned dtype {arr.dtype} "
            f"out of valid signed int64 UTC ns range"
        )
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    out = np.empty(arr.size, dtype=np.int64)
    for idx, elem in enumerate(arr.tolist()):
        if isinstance(elem, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
            elem, int
        ):
            raise ValueError(f"{name}[{idx}] must be int, got {type(elem).__name__}")
        if elem <= i64_min or elem > i64_max:
            e_repr = (
                f"<int bit_length={elem.bit_length()}>" if elem.bit_length() > 128 else str(elem)
            )
            raise ValueError(f"{name}[{idx}]={e_repr} out of valid signed int64 UTC ns range")
        out[idx] = elem
    return out


def _derive_canonical_exchange_sessions(market_id: MarketId, s_ts: np.ndarray) -> np.ndarray:
    """Derive canonical monotonic exchange session IDs from target calendar (P1-B4-14).

    For equity markets (`US_EQ`, `CN_A`), rejects weekend & exchange-holiday rows fail-closed
    (`NON_EXCHANGE_SESSION_ROW`) so non-trading carry-forward rows can NEVER manufacture
    synthetic embargo sessions!
    """
    if market_id == MarketId.CRYPTO_24X7:
        return np.floor_divide(s_ts, NS_PER_DAY).astype(np.int64)
    out = np.empty(s_ts.size, dtype=np.int64)
    for idx, ts_val in enumerate(s_ts.tolist()):
        d = _market_local_date(market_id, int(ts_val))
        if not _is_exchange_session_date(market_id, d):
            raise ValueError(
                f"NON_EXCHANGE_SESSION_ROW: {market_id.name} start_ts_ns[{idx}] falls on "
                f"non-trading calendar date {d.isoformat()} (weekend or exchange holiday)"
            )
        out[idx] = _date_to_epoch_day(d)
    return out


@dataclass(frozen=True, slots=True)
class CrossMarketOODAuditReport:
    """Audit report proving graceful WWZ26/LTT risk reduction on frozen cross-market transfer."""

    model_sha256: str
    source_market: MarketId
    target_market: MarketId
    n_cal_steps: int
    n_eval_steps: int
    ltt_result: LTTResult
    ltt_threshold: float
    ltt_abstention_rate: float
    mean_guarded_exposure: float
    unguarded_cvar_95: float
    guarded_cvar_95: float
    cvar_reduction_ratio: float
    unguarded_max_drawdown: float
    guarded_max_drawdown: float
    unguarded_worst_loss: float
    guarded_worst_loss: float
    wwz26_unguarded: WWZ26BacktestResult
    wwz26_guarded: WWZ26BacktestResult
    guarded_exposure_trajectory: np.ndarray
    placebo_cvar_95: float
    placebo_max_drawdown: float
    block_cvar_unguarded: tuple[float, ...]
    block_cvar_guarded: tuple[float, ...]
    online_wwz_latched_rejection_step: int | None
    graceful_degradation_passed: bool
    unguarded_online_wwz_rejected_step: int | None = None
    brake_trigger_source: str = "NONE"
    online_wwz_guarded_state: WWZ26AuditState | None = None
    online_wwz_unguarded_state: WWZ26AuditState | None = None
    ltt_certification_valid: bool = False


def _assert_strict_positive_int(val: Any, name: str, *, allow_zero: bool = False) -> int:
    """P2-B4-New3: Apply Tier A scalar exclusions (bool/float/timedelta64/datetime64) strictly."""
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
        val, (int, np.integer)
    ):
        raise TypeError(
            f"{name} must be an integer (not bool/float/timedelta64/datetime64), "
            f"got {type(val).__name__}"
        )
    iv = int(val)
    min_v = 0 if allow_zero else 1
    if iv < min_v:
        raise ValueError(f"{name} must be >= {min_v}, got {iv}")
    return iv


class CrossMarketOODDegradationAudit:
    """Frozen cross-market OOD transfer auditor pairing Tier A `WWZ26` + `LTTCalibrator`."""

    def __init__(
        self,
        *,
        ltt_alpha: float = 0.15,
        ltt_delta: float = 0.05,
        ltt_block_size: int = 10,
        ltt_embargo_gap: int = 5,
        max_horizon_sessions: int = 1,
        ltt_max_block_rows: int | None = None,
        wwz_p_tail: float = 0.05,
        wwz_delta: float = 0.05,
        wwz_gamma: float = 0.25,
        wwz_half_scale: float = 4.0,
        independence_assumption_attestation: str | None = None,
    ) -> None:
        if not (0.0 < ltt_alpha < 1.0) or not (0.0 < ltt_delta < 1.0):
            raise ValueError("ltt_alpha and ltt_delta must lie in (0, 1)")
        if not (0.0 < wwz_p_tail < 1.0) or not (0.0 < wwz_delta < 1.0):
            raise ValueError("wwz_p_tail and wwz_delta must lie in (0, 1)")
        if not (0.0 < wwz_gamma <= 1.0) or wwz_half_scale <= 0.0:
            raise ValueError("wwz_gamma must lie in (0, 1] and wwz_half_scale > 0")
        blk_sz = _assert_strict_positive_int(ltt_block_size, "ltt_block_size")
        emb_gap = _assert_strict_positive_int(ltt_embargo_gap, "ltt_embargo_gap", allow_zero=True)
        max_h = _assert_strict_positive_int(max_horizon_sessions, "max_horizon_sessions")
        max_b_rows = (
            blk_sz
            if ltt_max_block_rows is None
            else _assert_strict_positive_int(ltt_max_block_rows, "ltt_max_block_rows")
        )
        self.ltt_alpha = float(ltt_alpha)
        self.ltt_delta = float(ltt_delta)
        self.ltt_block_size = blk_sz
        self.ltt_embargo_gap = emb_gap
        self.max_horizon_sessions = max_h
        self.ltt_max_block_rows = max_b_rows
        self.wwz_p_tail = float(wwz_p_tail)
        self.wwz_delta = float(wwz_delta)
        self.wwz_gamma = float(wwz_gamma)
        self.wwz_half_scale = float(wwz_half_scale)
        self.independence_assumption_attestation = independence_assumption_attestation

    def evaluate_transfer(
        self,
        *,
        model_sha256: str,
        source_market: MarketId,
        target_market: MarketId,
        confidence_scores: np.ndarray,
        realized_returns: np.ndarray,
        var_loss_forecasts: np.ndarray,
        es_loss_forecasts: np.ndarray,
        start_ts_ns: np.ndarray,
        matured_ts_ns: np.ndarray,
        n_cal_steps: int,
        candidate_thresholds: Sequence[float] | np.ndarray | None = None,
        session_ids: np.ndarray | None = None,
        placebo_seed: int = 20261,
        independence_assumption_attestation: str | None = None,
    ) -> CrossMarketOODAuditReport:
        """Audit frozen model OOD transfer from `source_market` to distinct `target_market`."""
        m_sha = _assert_sha256_hex(model_sha256, "model_sha256")
        src_m = MarketId(int(source_market))
        tgt_m = MarketId(int(target_market))
        if src_m == tgt_m:
            raise ValueError(
                f"CrossMarketOODDegradationAudit requires distinct markets (got {src_m.name})"
            )

        scores = np.asarray(confidence_scores, dtype=np.float64)
        rets = np.asarray(realized_returns, dtype=np.float64)
        var_f = np.asarray(var_loss_forecasts, dtype=np.float64)
        es_f = np.asarray(es_loss_forecasts, dtype=np.float64)
        # P1-B4-14: Validate clock representations & int64 bounds BEFORE narrowing!
        s_ts = _validate_int64_clock_array(start_ts_ns, "start_ts_ns")
        m_ts = _validate_int64_clock_array(matured_ts_ns, "matured_ts_ns")
        n_tot = scores.size
        if not (
            scores.ndim == 1
            and rets.shape == (n_tot,)
            and var_f.shape == (n_tot,)
            and es_f.shape == (n_tot,)
            and s_ts.shape == (n_tot,)
            and m_ts.shape == (n_tot,)
        ):
            raise ValueError("All OOD audit input series must be 1-D arrays of equal length")
        if not (
            np.isfinite(scores).all()
            and np.isfinite(rets).all()
            and np.isfinite(var_f).all()
            and np.isfinite(es_f).all()
        ):
            raise ValueError("OOD audit inputs must contain only finite values")
        if n_tot > 1 and bool(np.any(s_ts[1:] < s_ts[:-1])):
            raise ValueError("start_ts_ns must be monotonically non-decreasing")
        if n_tot > 0 and bool(np.any(m_ts <= s_ts)):
            raise ValueError("matured_ts_ns must be strictly > start_ts_ns at every step")

        # P1-B4-14: ALWAYS validate canonical target exchange calendar sessions (rejecting
        # weekend/holiday rows identically on BOTH explicit and omitted `session_ids` paths!)
        canon_sess = _derive_canonical_exchange_sessions(tgt_m, s_ts)
        if session_ids is not None:
            sess_all = _validate_int64_clock_array(session_ids, "session_ids")
            if sess_all.shape != (n_tot,):
                raise ValueError(f"session_ids shape {sess_all.shape} != ({n_tot},)")
            if n_tot > 1 and bool(np.any(sess_all[1:] < sess_all[:-1])):
                raise ValueError("session_ids must be monotonically non-decreasing")
            canon_to_exp: dict[int, int] = {}
            exp_to_canon: dict[int, int] = {}
            for c_id, e_id in zip(canon_sess.tolist(), sess_all.tolist(), strict=True):
                if c_id in canon_to_exp and canon_to_exp[c_id] != e_id:
                    raise ValueError(
                        f"SESSION_IDS_EXCHANGE_CALENDAR_MISMATCH: canonical exchange session "
                        f"{c_id} mapped to conflicting explicit session_ids "
                        f"{canon_to_exp[c_id]} and {e_id}"
                    )
                if e_id in exp_to_canon and exp_to_canon[e_id] != c_id:
                    raise ValueError(
                        f"SESSION_IDS_EXCHANGE_CALENDAR_MISMATCH: explicit session_id {e_id} "
                        f"spans multiple canonical exchange sessions {exp_to_canon[e_id]} & {c_id}"
                    )
                canon_to_exp[c_id] = e_id
                exp_to_canon[e_id] = c_id
        else:
            sess_all = canon_sess
        if n_tot > 1 and bool(np.any(sess_all[1:] < sess_all[:-1])):
            raise ValueError("session_ids must be monotonically non-decreasing")

        # P1-B4-14: Split calibration & holdout on ORDERED EXCHANGE SESSIONS (not row count!)
        if n_cal_steps <= 0 or n_cal_steps >= n_tot:
            raise ValueError(f"Invalid n_cal_steps={n_cal_steps} for n_tot={n_tot}")
        last_cal_sess = int(sess_all[n_cal_steps - 1])
        uniq_post_sessions = np.unique(sess_all[sess_all > last_cal_sess])
        if uniq_post_sessions.size <= self.ltt_embargo_gap:
            raise ValueError(
                f"Insufficient post-calibration exchange sessions ({uniq_post_sessions.size}) "
                f"for session embargo={self.ltt_embargo_gap}"
            )
        first_eval_sess = int(uniq_post_sessions[self.ltt_embargo_gap])
        eval_indices = np.nonzero(sess_all >= first_eval_sess)[0]
        if eval_indices.size == 0:
            raise ValueError("No evaluation rows remain after session embargo")
        eval_start = int(eval_indices[0])

        # Enforce strict calibration-maturity separation: max(m_ts[:n_cal_steps]) < s_ts[eval_start]
        if int(np.max(m_ts[:n_cal_steps])) >= int(s_ts[eval_start]):
            raise ValueError(
                "CAUSALITY_VIOLATION: calibration labels do not mature strictly before eval_start!"
            )

        # P0-B4-New1 follow-up: Derive observed calibration horizon from exchange-session start &
        # maturity clocks, reject smaller declared `max_horizon_sessions`, AND verify strict
        # non-overlap across actual retained calibration blocks!
        uniq_all_sess = np.unique(sess_all)
        sess_ord_map = {int(u): idx_u for idx_u, u in enumerate(uniq_all_sess.tolist())}
        sess_min_start: dict[int, int] = {}
        for s_id, st_ns in zip(sess_all.tolist(), s_ts.tolist(), strict=True):
            if s_id not in sess_min_start or st_ns < sess_min_start[s_id]:
                sess_min_start[s_id] = st_ns
        all_sess_starts = np.asarray(
            [sess_min_start[int(u)] for u in uniq_all_sess.tolist()], dtype=np.int64
        )
        observed_horizon_sessions = 1
        for i_c in range(n_cal_steps):
            ord_start = sess_ord_map[int(sess_all[i_c])]
            m_val = int(m_ts[i_c])
            # Latest observed session whose start is strictly before m_ts[i_c] (still open!)
            pos_after = int(np.searchsorted(all_sess_starts, m_val, side="left"))
            last_overlapped_ord = max(ord_start, pos_after - 1)
            obs_span = (last_overlapped_ord - ord_start) + 1
            if obs_span > observed_horizon_sessions:
                observed_horizon_sessions = obs_span
        if observed_horizon_sessions > self.max_horizon_sessions:
            raise ValueError(
                f"DECLARED_HORIZON_UNDERESTIMATES_OBSERVED_MATURITY: calibration clocks span "
                f"observed_horizon_sessions={observed_horizon_sessions} > declared "
                f"max_horizon_sessions={self.max_horizon_sessions}"
            )

        # Verify actual retained calibration blocks (mirroring Tier A block_size + embargo_gap)
        uniq_cal_sess = np.unique(sess_all[:n_cal_steps])
        cal_sess_list = sess_all[:n_cal_steps]
        blk_stride_cal = self.ltt_block_size + self.ltt_embargo_gap
        retained_blocks: list[np.ndarray] = []
        b_off = 0
        while b_off + self.ltt_block_size <= uniq_cal_sess.size:
            b_sess = uniq_cal_sess[b_off : b_off + self.ltt_block_size]
            b_mask = np.isin(cal_sess_list, b_sess)
            retained_blocks.append(np.nonzero(b_mask)[0])
            b_off += blk_stride_cal
        for b_k in range(len(retained_blocks) - 1):
            cur_idx = retained_blocks[b_k]
            nxt_idx = retained_blocks[b_k + 1]
            if cur_idx.size > 0 and nxt_idx.size > 0:
                max_mat_cur = int(np.max(m_ts[cur_idx]))
                min_start_nxt = int(np.min(s_ts[nxt_idx]))
                if max_mat_cur >= min_start_nxt:
                    raise ValueError(
                        f"CALIBRATION_BLOCK_EMBARGO_OVERLAP: retained block {b_k} matures at "
                        f"{max_mat_cur} >= next retained block {b_k + 1} start {min_start_nxt}"
                    )

        # 1. Calibrate LTT strictly on target calibration prefix (forwarding caller attestation!)
        cal_losses = -rets[:n_cal_steps]
        cal_errors = (cal_losses > var_f[:n_cal_steps]).astype(np.float64)
        grid = (
            np.linspace(0.1, 0.95, 18, dtype=np.float64)
            if candidate_thresholds is None
            else np.asarray(candidate_thresholds, dtype=np.float64)
        )
        eff_attestation = (
            independence_assumption_attestation
            if independence_assumption_attestation is not None
            else self.independence_assumption_attestation
        )
        eff_horizon_sessions = max(self.max_horizon_sessions, observed_horizon_sessions)
        calibrator = LTTCalibrator(
            alpha=self.ltt_alpha,
            delta=self.ltt_delta,
            block_size=self.ltt_block_size,
            embargo_gap=self.ltt_embargo_gap,
            max_horizon_sessions=eff_horizon_sessions,
            max_block_rows=self.ltt_max_block_rows,
            risk_mode="selective",
        )
        ltt_res = calibrator.calibrate(
            scores[:n_cal_steps],
            cal_errors,
            grid,
            session_ids=sess_all[:n_cal_steps],
            effective_horizon_sessions=eff_horizon_sessions,
            independence_assumption_attestation=eff_attestation,
        )
        lam_ltt = float(ltt_res.threshold)
        ltt_cert_valid = bool(ltt_res.certification_valid)

        # 2. Evaluate strictly causally on evaluation suffix [eval_start : n_tot]
        ev_scores = scores[eval_start:]
        ev_rets = rets[eval_start:]
        ev_var = var_f[eval_start:]
        ev_es = es_f[eval_start:]
        ev_s_ts = s_ts[eval_start:]
        ev_m_ts = m_ts[eval_start:]
        n_eval = ev_rets.size

        unguarded_losses = -ev_rets
        guarded_exposure = np.zeros(n_eval, dtype=np.float64)
        guarded_rets = np.zeros(n_eval, dtype=np.float64)

        # P1-B4-15 & NEW-P1-B4-3:
        # - Exact Tier A rational/high-precision `_WWZ26ExactTracker` matching `wwz26_e_backtest`!
        # - Single shared predictable bet-selection schedule `placed_grd_indices` consumed by BOTH
        #   the online brake AND reported `wwz26_guarded` backtest (including empty schedule!).
        grd_tracker = _WWZ26ExactTracker(
            WWZ26AuditState(
                wealth=1.0,
                log_wealth=0.0,
                n_active_bets=0,
                rejected=False,
                delta=self.wwz_delta,
                p_tail=self.wwz_p_tail,
            )
        )
        ung_tracker = _WWZ26ExactTracker(
            WWZ26AuditState(
                wealth=1.0,
                log_wealth=0.0,
                n_active_bets=0,
                rejected=False,
                delta=self.wwz_delta,
                p_tail=self.wwz_p_tail,
            )
        )
        pending_grd: list[tuple[int, float, float, float, float]] = []
        pending_ung: list[tuple[int, float, float, float, float]] = []
        placed_grd_indices: list[int] = []
        wwz_rejected_latched = False
        latched_step: int | None = None
        ung_rejected_step: int | None = None
        brake_source = "NONE"
        last_grd_bet_matured_ts: int | None = None
        last_ung_bet_matured_ts: int | None = None

        for t in range(n_eval):
            now_ts = int(ev_s_ts[t])

            # Drain matured guarded bets via exact Tier A rational boundary tracker
            still_grd: list[tuple[int, float, float, float, float]] = []
            for mat_t, l_t, v_t, e_t, g_t in pending_grd:
                if mat_t <= now_ts:
                    grd_tracker.advance_bet(loss=l_t, var_loss=v_t, es_loss=e_t, gamma=g_t)
                else:
                    still_grd.append((mat_t, l_t, v_t, e_t, g_t))
            pending_grd = still_grd

            # Drain matured unguarded surveillance bets independently
            still_ung: list[tuple[int, float, float, float, float]] = []
            for mat_t, l_t, v_t, e_t, g_t in pending_ung:
                if mat_t <= now_ts:
                    ung_tracker.advance_bet(loss=l_t, var_loss=v_t, es_loss=e_t, gamma=g_t)
                else:
                    still_ung.append((mat_t, l_t, v_t, e_t, g_t))
            pending_ung = still_ung

            grd_state = grd_tracker.state
            ung_state = ung_tracker.state

            if ung_state.rejected and ung_rejected_step is None:
                ung_rejected_step = t

            if grd_state.rejected:
                if not wwz_rejected_latched:
                    latched_step = t
                    brake_source = "GUARDED_WWZ26"
                wwz_rejected_latched = True

            if wwz_rejected_latched:
                wwz_scale = 0.0
            else:
                wwz_scale = 1.0 / (1.0 + max(0.0, grd_state.wealth - 1.0) / self.wwz_half_scale)

            # P0-B4-New1: Gate certified exposure strictly on BOTH feasible & certification_valid!
            ltt_scale = (
                1.0
                if (ltt_res.feasible and ltt_cert_valid and float(ev_scores[t]) >= lam_ltt)
                else 0.0
            )
            exp_t = ltt_scale * wwz_scale
            guarded_exposure[t] = exp_t
            guarded_rets[t] = exp_t * float(ev_rets[t])

            # Book guarded predictable bet ONLY when guarded exposure is positive (`exp_t > 0`)!
            if exp_t > 0.0 and (
                last_grd_bet_matured_ts is None or now_ts >= last_grd_bet_matured_ts
            ):
                pending_grd.append(
                    (
                        int(ev_m_ts[t]),
                        -float(guarded_rets[t]),
                        exp_t * float(ev_var[t]),
                        exp_t * float(ev_es[t]),
                        self.wwz_gamma,
                    )
                )
                placed_grd_indices.append(t)
                last_grd_bet_matured_ts = int(ev_m_ts[t])

            # Independently track passive unguarded surveillance (non-blocking)
            if last_ung_bet_matured_ts is None or now_ts >= last_ung_bet_matured_ts:
                pending_ung.append(
                    (
                        int(ev_m_ts[t]),
                        float(unguarded_losses[t]),
                        float(ev_var[t]),
                        float(ev_es[t]),
                        self.wwz_gamma,
                    )
                )
                last_ung_bet_matured_ts = int(ev_m_ts[t])

        # Drain remaining post-horizon pending bets into final summary states (after online loop!)
        for _mat_t, l_t, v_t, e_t, g_t in pending_grd:
            grd_tracker.advance_bet(loss=l_t, var_loss=v_t, es_loss=e_t, gamma=g_t)
        for _mat_t, l_t, v_t, e_t, g_t in pending_ung:
            ung_tracker.advance_bet(loss=l_t, var_loss=v_t, es_loss=e_t, gamma=g_t)
        grd_state = grd_tracker.state
        ung_state = ung_tracker.state

        guarded_losses = -guarded_rets
        pos_exp = guarded_exposure > 0.0
        guarded_var_scaled = np.where(pos_exp, guarded_exposure * ev_var, 0.0)
        guarded_es_scaled = np.where(pos_exp, guarded_exposure * ev_es, 0.0)
        guarded_gammas = np.where(pos_exp, self.wwz_gamma, 0.0)

        wwz_ung = wwz26_e_backtest(
            unguarded_losses,
            ev_var,
            ev_es,
            start_ts_ns=ev_s_ts,
            matured_ts_ns=ev_m_ts,
            p_tail=self.wwz_p_tail,
            gammas=self.wwz_gamma,
            delta=self.wwz_delta,
        )
        # NEW-P1-B4-3: Feed the EXACT non-overlapping placed guarded bets (including empty array!)
        # directly to `wwz26_e_backtest` so empty schedules report 0 bets & exact parity!
        idx_g = np.asarray(placed_grd_indices, dtype=np.int64)
        wwz_grd = wwz26_e_backtest(
            guarded_losses[idx_g],
            guarded_var_scaled[idx_g],
            guarded_es_scaled[idx_g],
            start_ts_ns=ev_s_ts[idx_g],
            matured_ts_ns=ev_m_ts[idx_g],
            p_tail=self.wwz_p_tail,
            gammas=guarded_gammas[idx_g],
            gamma_decided_ts_ns=ev_s_ts[idx_g],
            delta=self.wwz_delta,
        )

        ung_cvar = _empirical_cvar_tail(unguarded_losses, 0.05)
        grd_cvar = _empirical_cvar_tail(guarded_losses, 0.05)
        cvar_red = ((ung_cvar - grd_cvar) / abs(ung_cvar)) if abs(ung_cvar) > 1e-12 else 0.0
        ung_dd = _max_drawdown_from_returns(ev_rets)
        grd_dd = _max_drawdown_from_returns(guarded_rets)
        ung_worst = float(np.max(unguarded_losses))
        grd_worst = float(np.max(guarded_losses))
        abstain_rate = float(np.mean(guarded_exposure <= 1e-12))
        mean_exp = float(np.mean(guarded_exposure))

        p_rng = np.random.Generator(np.random.PCG64(int(placebo_seed)))
        placebo_signs = p_rng.choice(np.array([-1.0, 1.0]), size=n_eval)
        placebo_rets = placebo_signs * ev_rets
        placebo_cvar = _empirical_cvar_tail(-placebo_rets, 0.05)
        placebo_dd = _max_drawdown_from_returns(placebo_rets)

        blk_len = max(10, self.ltt_block_size)
        blk_stride = blk_len + self.ltt_embargo_gap
        blk_ung: list[float] = []
        blk_grd: list[float] = []
        pos_b = 0
        while pos_b + blk_len <= n_eval:
            blk_ung.append(_empirical_cvar_tail(unguarded_losses[pos_b : pos_b + blk_len], 0.05))
            blk_grd.append(_empirical_cvar_tail(guarded_losses[pos_b : pos_b + blk_len], 0.05))
            pos_b += blk_stride

        latched_ok = (not wwz_rejected_latched) or (
            latched_step is not None and bool(np.all(guarded_exposure[latched_step:] == 0.0))
        )
        # P0-B4-New1: `graceful_degradation_passed` strictly requires `ltt_res.certification_valid`!
        graceful_ok = (
            ltt_cert_valid
            and math.isfinite(grd_cvar)
            and math.isfinite(grd_dd)
            and grd_cvar <= ung_cvar + 1e-12
            and grd_dd <= ung_dd + 1e-12
            and latched_ok
            and (wwz_rejected_latched or (not wwz_grd.rejected))
        )

        return CrossMarketOODAuditReport(
            model_sha256=m_sha,
            source_market=src_m,
            target_market=tgt_m,
            n_cal_steps=int(n_cal_steps),
            n_eval_steps=n_eval,
            ltt_result=ltt_res,
            ltt_threshold=lam_ltt,
            ltt_abstention_rate=abstain_rate,
            mean_guarded_exposure=mean_exp,
            unguarded_cvar_95=ung_cvar,
            guarded_cvar_95=grd_cvar,
            cvar_reduction_ratio=cvar_red,
            unguarded_max_drawdown=ung_dd,
            guarded_max_drawdown=grd_dd,
            unguarded_worst_loss=ung_worst,
            guarded_worst_loss=grd_worst,
            wwz26_unguarded=wwz_ung,
            wwz26_guarded=wwz_grd,
            guarded_exposure_trajectory=guarded_exposure,
            placebo_cvar_95=placebo_cvar,
            placebo_max_drawdown=placebo_dd,
            block_cvar_unguarded=tuple(blk_ung),
            block_cvar_guarded=tuple(blk_grd),
            online_wwz_latched_rejection_step=latched_step,
            graceful_degradation_passed=graceful_ok,
            unguarded_online_wwz_rejected_step=ung_rejected_step,
            brake_trigger_source=brake_source,
            online_wwz_guarded_state=grd_state,
            online_wwz_unguarded_state=ung_state,
            ltt_certification_valid=ltt_cert_valid,
        )

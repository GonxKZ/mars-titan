"""V15 Canonical `MT15` Binary TLV Wire Format (26 B Header, Sub-Schemas, 605 B Golden).

Implements §12.7 #3 (L652-663, Astra Pass #5 P0-1 closure) byte-for-byte:
  - Fixed 26-byte little-endian (`<`) header:
      magic (4 B) = b"MT15"
      schema_version (<u2) = 1
      sig_alg_id (<u1) = 1 (HMAC_SHA256) | 2 (ED25519)
      execution_mode (<u1) = 0 (MODE_A_PRE2024) | 1 (MODE_B_LIVE_T0)
      key_id (16 B)
      num_top_tags (<u2) = 16
  - Strictly ascending TLV records `(tag_id: <u2, byte_len: <u4, value: [u8; byte_len])`:
      0x0001..0x0010 including full inner schemas 0x000B..0x000F (with 13-tag TypedScalarField).
  - Fail-closed decoder rejecting unknown tags (`UNKNOWN_TAG_REJECTED`), duplicate tags,
    out-of-order tags, missing required tags, trailing bytes, non-finite floats, non-monotonic
    quantiles, and invalid option flags.
  - Golden verified 605 B fixture:
      header_26B          = 4d54313501000100000102030405060708090a0b0c0d0e0f1000
      payload_sha256      = 14bfbcf2a0f5c91942e459ca2d7d46db4cad6656f9747ef44b43e777c7cbd100
      hmac_sha256_sig     = 99ee7c1729b8df87a856469dd6c5790ccbda721b22338de0052b6e0077e3ee50
      quote_seq_43_sha256 = d0dfd39f264e8f9de62bccc5775d1eb5c8083a7ec85a9bba1c6ed75c4895f21a
  - Plus Castagnoli CRC32C (`0x82F63B78`) transport envelope wrapper and dual `quote_seq_no` +
    `expires_at_ts_ns` + `MaturityBoundaryAudit` freshness/integrity verifier.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from mars_titan.v15.contracts.asset_uid import GOLDEN_UID_A
from mars_titan.v15.contracts.types import (
    CapKind,
    DataMode,
    EraTag,
    ExecutionClock,
    FxMode,
    HorizonId,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    PermissibilityVerdict,
    ReturnKind,
    ScalarUnit,
    SealViolationError,
    SemanticMismatchError,
    ToolProvenance,
    TypedScalarField,
    assert_finite_fp64,
    assert_utc_ns_int64,
)

__all__ = [
    "GOLDEN_V1_HEADER_HEX",
    "GOLDEN_V1_HMAC_HEX",
    "GOLDEN_V1_MSG_LEN",
    "GOLDEN_V1_QUOTE_SEQ_43_SHA256_HEX",
    "GOLDEN_V1_SECRET_KEY",
    "GOLDEN_V1_SHA256_HEX",
    "MT15_HEADER_BYTES",
    "MT15_MAGIC",
    "MT15_SCHEMA_VERSION_1",
    "MT15_SIG_DOMAIN_PREFIX",
    "FxAndCurrencyPayload",
    "IndifferenceWirePayload",
    "MT15DecodeError",
    "MT15UnknownTagError",
    "MarketDecisionTicket",
    "MaturityBoundaryAudit",
    "Quantiles19Payload",
    "SigAlgId",
    "TicketVerificationResult",
    "build_golden_v1_ticket",
    "crc32c",
    "decode_mt15_ticket",
    "decode_mt15_transport_frame",
    "encode_mt15_ticket",
    "encode_mt15_transport_frame",
    "mt15_payload_sha256",
    "sign_mt15_hmac_sha256",
    "verify_mt15_hmac_sha256",
]

MT15_MAGIC: bytes = b"MT15"
MT15_SCHEMA_VERSION_1: int = 1
MT15_HEADER_BYTES: int = 26
MT15_SIG_DOMAIN_PREFIX: bytes = b"MT15-SIG-V1"

GOLDEN_V1_MSG_LEN: int = 605
GOLDEN_V1_HEADER_HEX: str = "4d54313501000100000102030405060708090a0b0c0d0e0f1000"
GOLDEN_V1_SHA256_HEX: str = "14bfbcf2a0f5c91942e459ca2d7d46db4cad6656f9747ef44b43e777c7cbd100"
GOLDEN_V1_HMAC_HEX: str = "99ee7c1729b8df87a856469dd6c5790ccbda721b22338de0052b6e0077e3ee50"
GOLDEN_V1_QUOTE_SEQ_43_SHA256_HEX: str = (
    "d0dfd39f264e8f9de62bccc5775d1eb5c8083a7ec85a9bba1c6ed75c4895f21a"
)
GOLDEN_V1_SECRET_KEY: bytes = b"V15_TEST_KEY_32_BYTES_0123456789"


class SigAlgId(IntEnum):
    """MT15 signature algorithm identifier (<u1)."""

    HMAC_SHA256 = 1
    ED25519 = 2


class MT15DecodeError(ValueError):
    """Fail-closed wire decoding error for malformed MT15 TLV frames."""


class MT15UnknownTagError(MT15DecodeError):
    """Raised immediately on any unknown TLV tag in schema_version=1 (`UNKNOWN_TAG_REJECTED`)."""


# ---------------------------------------------------------------------------
# Pure Table-Driven CRC32C (Castagnoli, poly 0x82F63B78)
# ---------------------------------------------------------------------------


def _build_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78
    tbl: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ poly if (crc & 1) else (crc >> 1)
        tbl.append(crc)
    return tuple(tbl)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def crc32c(data: bytes, init: int = 0) -> int:
    """Compute IEEE/Castagnoli CRC32C checksum (32-bit unsigned integer)."""
    crc = (~int(init)) & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Canonical Little-Endian Primitives & TLV Codec
# ---------------------------------------------------------------------------


def _tlv(tag: int, payload: bytes) -> bytes:
    return struct.pack("<HI", tag, len(payload)) + payload


def _enc_f64(val: float, name: str = "float") -> bytes:
    v = assert_finite_fp64(val, name)
    # Normalize -0.0 -> +0.0 deterministically (§12.7 L656; NaN/±Inf strictly forbidden!)
    return struct.pack("<d", 0.0 if v == 0.0 else v)


def _dec_f64(raw: bytes, name: str = "float") -> float:
    if len(raw) != 8:
        raise MT15DecodeError(f"{name}: expected 8 bytes for <f8, got {len(raw)}")
    (v,) = struct.unpack("<d", raw)
    if not math.isfinite(v):
        raise MT15DecodeError(f"{name}: non-finite float {v!r} forbidden on wire")
    if math.copysign(1.0, v) < 0.0 and v == 0.0:
        raise MT15DecodeError(f"{name}: non-canonical -0.0 forbidden on wire")
    return v


def _enc_opt(payload: bytes | None) -> bytes:
    return b"\x00" if payload is None else (b"\x01" + payload)


def _dec_opt(raw: bytes, expected_len: int, name: str) -> bytes | None:
    if len(raw) < 1:
        raise MT15DecodeError(f"{name}: empty optional field")
    flag = raw[0]
    if flag == 0:
        if len(raw) != 1:
            raise MT15DecodeError(f"{name}: None optional must be exactly 1 byte, got {len(raw)}")
        return None
    if flag == 1:
        if len(raw) != 1 + expected_len:
            raise MT15DecodeError(
                f"{name}: Some optional must be {1 + expected_len} bytes, got {len(raw)}"
            )
        return raw[1:]
    raise MT15DecodeError(f"{name}: invalid optional flag {flag:#x} (must be 0x00 or 0x01)")


def _enc_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _dec_str(raw: bytes, name: str) -> str:
    if len(raw) < 4:
        raise MT15DecodeError(f"{name}: truncated length-prefixed UTF-8 string")
    (slen,) = struct.unpack("<I", raw[:4])
    if len(raw) != 4 + slen:
        raise MT15DecodeError(f"{name}: string length {slen} != payload {len(raw) - 4}")
    try:
        return raw[4:].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MT15DecodeError(f"{name}: invalid UTF-8 string") from exc


def _parse_tlv_sequence(
    buf: bytes,
    *,
    allowed_tags: frozenset[int],
    required_tags: frozenset[int],
    scope: str,
) -> dict[int, bytes]:
    """Fail-closed parser enforcing ascending unique known tags and zero trailing bytes."""
    pos = 0
    end = len(buf)
    last_tag = -1
    out: dict[int, bytes] = {}
    while pos < end:
        if end - pos < 6:
            raise MT15DecodeError(f"{scope}: truncated TLV header at offset {pos}")
        tag, blen = struct.unpack_from("<HI", buf, pos)
        pos += 6
        if pos + blen > end:
            raise MT15DecodeError(
                f"{scope}: tag {tag:#06x} byte_len={blen} exceeds remaining {end - pos} bytes"
            )
        if tag not in allowed_tags:
            raise MT15UnknownTagError(f"UNKNOWN_TAG_REJECTED: {scope} tag={tag:#06x}")
        if tag in out:
            raise MT15DecodeError(f"{scope}: duplicate tag {tag:#06x}")
        if tag <= last_tag:
            raise MT15DecodeError(
                f"{scope}: out-of-order tag {tag:#06x} after {last_tag:#06x} "
                "(must be strictly ascending)"
            )
        out[tag] = buf[pos : pos + blen]
        pos += blen
        last_tag = tag
    missing = sorted(required_tags - set(out.keys()))
    if missing:
        raise MT15DecodeError(f"{scope}: missing required tags {[f'{t:#06x}' for t in missing]}")
    return out


# ---------------------------------------------------------------------------
# Sub-Schema Dataclasses (0x000B .. 0x000F) & MarketDecisionTicket
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FxAndCurrencyPayload:
    """Sub-schema 0x000B (`fx_and_currency_tlv`)."""

    base_ccy: int
    prim_ccy: int
    hedge_ccy_opt: int | None
    fx_mode: FxMode
    fx_in_prim: float
    fx_out_scen_prim: float
    fx_in_hedge_opt: float | None
    fx_out_scen_hedge_opt: float | None
    mult_prim_micro: int
    mult_hedge_micro_opt: int | None

    def __post_init__(self) -> None:
        # 11A-P2-1: Reject bool / non-uint16 int on ISO currency IDs!
        for cname in ("base_ccy", "prim_ccy"):
            cv = getattr(self, cname)
            if isinstance(cv, bool) or not isinstance(cv, int) or not (0 <= cv <= 65535):
                raise TypeError(
                    f"{cname} must be non-bool uint16 int, got "
                    f"{type(cv).__name__} ({cv!r}) (11A-P2-1)"
                )
        if self.hedge_ccy_opt is not None and (
            isinstance(self.hedge_ccy_opt, bool)
            or not isinstance(self.hedge_ccy_opt, int)
            or not (0 <= self.hedge_ccy_opt <= 65535)
        ):
            raise TypeError(
                f"hedge_ccy_opt must be non-bool uint16 int or None, got "
                f"{type(self.hedge_ccy_opt).__name__} ({self.hedge_ccy_opt!r}) (11A-P2-1)"
            )
        # 9A-P0-6: Enforce strictly positive finite FX rates and contract multipliers on wire!
        if assert_finite_fp64(self.fx_in_prim, "fx_in_prim") <= 0.0:
            raise ValueError(f"fx_in_prim must be > 0, got {self.fx_in_prim} (9A-P0-6)")
        if assert_finite_fp64(self.fx_out_scen_prim, "fx_out_scen_prim") <= 0.0:
            raise ValueError(f"fx_out_scen_prim must be > 0, got {self.fx_out_scen_prim} (9A-P0-6)")
        if self.fx_in_hedge_opt is not None:
            if assert_finite_fp64(self.fx_in_hedge_opt, "fx_in_hedge_opt") <= 0.0:
                raise ValueError(
                    f"fx_in_hedge_opt must be > 0, got {self.fx_in_hedge_opt} (9A-P0-6)"
                )
        if self.fx_out_scen_hedge_opt is not None:
            if assert_finite_fp64(self.fx_out_scen_hedge_opt, "fx_out_scen_hedge_opt") <= 0.0:
                raise ValueError(
                    f"fx_out_scen_hedge_opt must be > 0, got {self.fx_out_scen_hedge_opt} (9A-P0-6)"
                )
        if (
            isinstance(self.mult_prim_micro, bool)
            or not isinstance(self.mult_prim_micro, int)
            or self.mult_prim_micro <= 0
        ):
            raise ValueError(
                f"mult_prim_micro must be int > 0, got {self.mult_prim_micro!r} (9A-P0-6)"
            )
        if self.mult_hedge_micro_opt is not None and (
            isinstance(self.mult_hedge_micro_opt, bool)
            or not isinstance(self.mult_hedge_micro_opt, int)
            or self.mult_hedge_micro_opt <= 0
        ):
            raise ValueError(
                f"mult_hedge_micro_opt must be int > 0, got {self.mult_hedge_micro_opt!r} (9A-P0-6)"
            )

    def encode(self) -> bytes:
        return b"".join(
            [
                _tlv(0x0001, struct.pack("<H", int(self.base_ccy))),
                _tlv(0x0002, struct.pack("<H", int(self.prim_ccy))),
                _tlv(
                    0x0003,
                    _enc_opt(
                        None
                        if self.hedge_ccy_opt is None
                        else struct.pack("<H", int(self.hedge_ccy_opt))
                    ),
                ),
                _tlv(0x0004, struct.pack("<B", int(FxMode(self.fx_mode)))),
                _tlv(0x0005, _enc_f64(self.fx_in_prim, "fx_in_prim")),
                _tlv(0x0006, _enc_f64(self.fx_out_scen_prim, "fx_out_scen_prim")),
                _tlv(
                    0x0007,
                    _enc_opt(
                        None
                        if self.fx_in_hedge_opt is None
                        else _enc_f64(self.fx_in_hedge_opt, "fx_in_hedge_opt")
                    ),
                ),
                _tlv(
                    0x0008,
                    _enc_opt(
                        None
                        if self.fx_out_scen_hedge_opt is None
                        else _enc_f64(self.fx_out_scen_hedge_opt, "fx_out_scen_hedge_opt")
                    ),
                ),
                _tlv(0x0009, struct.pack("<q", int(self.mult_prim_micro))),
                _tlv(
                    0x000A,
                    _enc_opt(
                        None
                        if self.mult_hedge_micro_opt is None
                        else struct.pack("<q", int(self.mult_hedge_micro_opt))
                    ),
                ),
            ]
        )

    @classmethod
    def decode(cls, buf: bytes) -> FxAndCurrencyPayload:
        tags = frozenset(range(0x0001, 0x000B))
        m = _parse_tlv_sequence(buf, allowed_tags=tags, required_tags=tags, scope="0x000B")
        hc_raw = _dec_opt(m[0x0003], 2, "0x000B.hedge_ccy_opt")
        fih_raw = _dec_opt(m[0x0007], 8, "0x000B.fx_in_hedge_opt")
        foh_raw = _dec_opt(m[0x0008], 8, "0x000B.fx_out_scen_hedge_opt")
        mh_raw = _dec_opt(m[0x000A], 8, "0x000B.mult_hedge_micro_opt")
        return cls(
            base_ccy=struct.unpack("<H", m[0x0001])[0],
            prim_ccy=struct.unpack("<H", m[0x0002])[0],
            hedge_ccy_opt=None if hc_raw is None else struct.unpack("<H", hc_raw)[0],
            fx_mode=FxMode(struct.unpack("<B", m[0x0004])[0]),
            fx_in_prim=_dec_f64(m[0x0005], "fx_in_prim"),
            fx_out_scen_prim=_dec_f64(m[0x0006], "fx_out_scen_prim"),
            fx_in_hedge_opt=None if fih_raw is None else _dec_f64(fih_raw, "fx_in_hedge_opt"),
            fx_out_scen_hedge_opt=(
                None if foh_raw is None else _dec_f64(foh_raw, "fx_out_scen_hedge_opt")
            ),
            mult_prim_micro=struct.unpack("<q", m[0x0009])[0],
            mult_hedge_micro_opt=None if mh_raw is None else struct.unpack("<q", mh_raw)[0],
        )


@dataclass(frozen=True, slots=True)
class IndifferenceWirePayload:
    """Sub-schema 0x000C (`indifference_bounds_tlv`).

    Schema V1 finite-only wire convention (§12.7 L656, P1-2):
      - EVERY `<f8` field on the signed MT15 V1 wire is strictly finite (ZERO `NaN`/`±Inf`/`-0.0`).
      - An unavailable / inactive side encodes as canonical finite `+0.0` (consistent with
        `side: <i1` and `CapKind.UNBOUNDED_ZERO_IMPACT -> 0.0`), while the active traded side
        (`side == +1` long or `side == -1` short) MUST carry strictly positive finite price `> 0.0`.
    """

    side: int  # -1, 0, +1
    p_indiff_long: float
    p_indiff_short: float
    cap_kind_be: CapKind
    q_breakeven: float
    cap_kind_marg: CapKind
    q_marg: float
    q_max: float
    q_star_rec: float

    def __post_init__(self) -> None:
        if isinstance(self.side, bool) or self.side not in (-1, 0, 1):
            raise ValueError(f"side must be int in {{-1, 0, +1}}, got {self.side!r}")
        # P1-2: Strict finite-only binary64 on wire (NEVER NaN or ±Inf!); +0.0 = inactive side.
        p_lo = assert_finite_fp64(self.p_indiff_long, "p_indiff_long")
        p_sh = assert_finite_fp64(self.p_indiff_short, "p_indiff_short")
        if p_lo < 0.0 or p_sh < 0.0:
            raise ValueError(
                f"indifference wire prices must be >= 0.0: p_long={p_lo}, p_short={p_sh}"
            )
        if self.side == 1 and p_lo <= 0.0:
            raise ValueError(f"active side=+1 requires finite p_indiff_long > 0.0, got {p_lo}")
        if self.side == -1 and p_sh <= 0.0:
            raise ValueError(f"active side=-1 requires finite p_indiff_short > 0.0, got {p_sh}")
        q_be = assert_finite_fp64(self.q_breakeven, "q_breakeven")
        q_mg = assert_finite_fp64(self.q_marg, "q_marg")
        q_mx = assert_finite_fp64(self.q_max, "q_max")
        q_st = assert_finite_fp64(self.q_star_rec, "q_star_rec")
        if q_be < 0.0 or q_mg < 0.0 or q_mx < 0.0 or q_st < 0.0:
            raise ValueError(
                f"capacity sizes must be >= 0: q_be={q_be}, q_mg={q_mg}, q_max={q_mx}, q_rec={q_st}"
            )
        if self.cap_kind_be == CapKind.UNBOUNDED_ZERO_IMPACT and q_be != 0.0:
            raise ValueError(
                "CapKind.UNBOUNDED_ZERO_IMPACT requires q_breakeven == 0.0 on wire (never +Inf!)"
            )
        if self.cap_kind_marg == CapKind.UNBOUNDED_ZERO_IMPACT and q_mg != 0.0:
            raise ValueError(
                "CapKind.UNBOUNDED_ZERO_IMPACT requires q_marg == 0.0 on wire (never +Inf!)"
            )
        # Strict hard economic bound monotonicity with ZERO positive slack (P1-2!)
        if q_st > q_mx:
            raise ValueError(f"q_star_rec ({q_st}) exceeds q_max ({q_mx})")
        if self.cap_kind_be == CapKind.FINITE and q_mx > q_be:
            raise ValueError(f"q_max ({q_mx}) exceeds finite q_breakeven ({q_be})")
        if self.cap_kind_marg == CapKind.FINITE and q_st > q_mg:
            raise ValueError(f"q_star_rec ({q_st}) exceeds finite q_marg ({q_mg})")

    @classmethod
    def from_bounds_result(cls, result: Any, *, side: int) -> IndifferenceWirePayload:
        """Construct finite-only MT15 wire payload from a side-specific `IndifferenceBoundsResult`.

        Inactive/non-viable sides (`NaN` or `<= 0.0`, e.g. total-loss/hedged stress scenarios,
        8A-P1-5) map cleanly to canonical finite `+0.0` on the V1 wire (§12.7 L656); active sides
        MUST strictly satisfy finite `p_indiff > 0.0`.
        """
        if isinstance(side, bool) or not isinstance(side, int):
            raise TypeError(f"side must be int in {{-1, 0, +1}}, got {type(side).__name__}")
        raw_lo = float(result.p_indiff_long)
        raw_sh = float(result.p_indiff_short)
        inactive_lo = 0.0 if (not math.isfinite(raw_lo) or raw_lo <= 0.0) else raw_lo
        inactive_sh = 0.0 if (not math.isfinite(raw_sh) or raw_sh <= 0.0) else raw_sh
        if side == 1:
            if not (math.isfinite(raw_lo) and raw_lo > 0.0):
                raise ValueError(f"side=+1 requires finite p_indiff_long > 0, got {raw_lo!r}")
            p_lo = raw_lo
            p_sh = inactive_sh
            sz = result.long_sizes
        elif side == -1:
            if not (math.isfinite(raw_sh) and raw_sh > 0.0):
                raise ValueError(f"side=-1 requires finite p_indiff_short > 0, got {raw_sh!r}")
            p_lo = inactive_lo
            p_sh = raw_sh
            sz = result.short_sizes
        elif side == 0:
            p_lo = inactive_lo
            p_sh = inactive_sh
            return cls(
                side=0,
                p_indiff_long=p_lo,
                p_indiff_short=p_sh,
                cap_kind_be=CapKind.FINITE,
                q_breakeven=0.0,
                cap_kind_marg=CapKind.FINITE,
                q_marg=0.0,
                q_max=0.0,
                q_star_rec=0.0,
            )
        else:
            raise ValueError(f"side must be in {{-1, 0, +1}}, got {side}")
        return cls(
            side=side,
            p_indiff_long=p_lo,
            p_indiff_short=p_sh,
            cap_kind_be=sz.cap_kind_breakeven,
            q_breakeven=float(sz.q_breakeven_wire),
            cap_kind_marg=sz.cap_kind_marg,
            q_marg=float(sz.q_marg_wire),
            q_max=float(sz.q_max),
            q_star_rec=float(sz.q_star_rec),
        )

    def encode(self) -> bytes:
        return b"".join(
            [
                _tlv(0x0001, struct.pack("<b", int(self.side))),
                _tlv(0x0002, _enc_f64(self.p_indiff_long, "p_indiff_long")),
                _tlv(0x0003, _enc_f64(self.p_indiff_short, "p_indiff_short")),
                _tlv(0x0004, struct.pack("<B", int(CapKind(self.cap_kind_be)))),
                _tlv(0x0005, _enc_f64(self.q_breakeven, "q_breakeven")),
                _tlv(0x0006, struct.pack("<B", int(CapKind(self.cap_kind_marg)))),
                _tlv(0x0007, _enc_f64(self.q_marg, "q_marg")),
                _tlv(0x0008, _enc_f64(self.q_max, "q_max")),
                _tlv(0x0009, _enc_f64(self.q_star_rec, "q_star_rec")),
            ]
        )

    @classmethod
    def decode(cls, buf: bytes) -> IndifferenceWirePayload:
        tags = frozenset(range(0x0001, 0x000A))
        m = _parse_tlv_sequence(buf, allowed_tags=tags, required_tags=tags, scope="0x000C")
        return cls(
            side=struct.unpack("<b", m[0x0001])[0],
            p_indiff_long=_dec_f64(m[0x0002], "p_indiff_long"),
            p_indiff_short=_dec_f64(m[0x0003], "p_indiff_short"),
            cap_kind_be=CapKind(struct.unpack("<B", m[0x0004])[0]),
            q_breakeven=_dec_f64(m[0x0005], "q_breakeven"),
            cap_kind_marg=CapKind(struct.unpack("<B", m[0x0006])[0]),
            q_marg=_dec_f64(m[0x0007], "q_marg"),
            q_max=_dec_f64(m[0x0008], "q_max"),
            q_star_rec=_dec_f64(m[0x0009], "q_star_rec"),
        )


@dataclass(frozen=True, slots=True)
class Quantiles19Payload:
    """Sub-schema 0x000D (`quantiles_19_tlv`)."""

    p_ruin: float
    quantiles_19: tuple[float, ...]

    def __post_init__(self) -> None:
        pr = assert_finite_fp64(self.p_ruin, "p_ruin")
        if not (0.0 <= pr <= 1.0):
            raise ValueError(f"p_ruin must lie in [0, 1], got {pr}")
        if len(self.quantiles_19) != 19:
            raise ValueError(f"expected 19 quantiles, got {len(self.quantiles_19)}")
        qs = [assert_finite_fp64(x, f"quantiles_19[{i}]") for i, x in enumerate(self.quantiles_19)]
        for j in range(18):
            if qs[j] > qs[j + 1]:
                raise ValueError(
                    f"quantiles_19 must be non-decreasing: q[{j}]={qs[j]} > q[{j + 1}]={qs[j + 1]}"
                )

    def encode(self) -> bytes:
        return b"".join(
            [
                _tlv(0x0001, struct.pack("<H", 19)),
                _tlv(0x0002, _enc_f64(self.p_ruin, "p_ruin")),
                _tlv(
                    0x0003,
                    b"".join(
                        _enc_f64(q, f"quantiles_19[{i}]") for i, q in enumerate(self.quantiles_19)
                    ),
                ),
            ]
        )

    @classmethod
    def decode(cls, buf: bytes) -> Quantiles19Payload:
        tags = frozenset((0x0001, 0x0002, 0x0003))
        m = _parse_tlv_sequence(buf, allowed_tags=tags, required_tags=tags, scope="0x000D")
        (cnt,) = struct.unpack("<H", m[0x0001])
        if cnt != 19:
            raise MT15DecodeError(f"0x000D: expected count=19, got {cnt}")
        p_ruin = _dec_f64(m[0x0002], "p_ruin")
        q_raw = m[0x0003]
        if len(q_raw) != 19 * 8:
            raise MT15DecodeError(f"0x000D: expected 152 bytes for 19 quantiles, got {len(q_raw)}")
        qs = tuple(_dec_f64(q_raw[i * 8 : (i + 1) * 8], f"q[{i}]") for i in range(19))
        return cls(p_ruin=p_ruin, quantiles_19=qs)


@dataclass(frozen=True, slots=True)
class MaturityBoundaryAudit:
    """Sub-schema 0x000E (`maturity_audit_tlv`) separating expected vs realized maturity."""

    max_input_pub_ns: int
    max_input_arr_opt_ns: int | None
    max_mem_mat_ns: int
    exp_forecast_mat_ns: int
    realized_forecast_mat_opt_ns: int | None = None

    def validate_against_decision(self, decision_ts_ns: int) -> None:
        dec = assert_utc_ns_int64(decision_ts_ns, "decision_ts_ns")
        pub = assert_utc_ns_int64(self.max_input_pub_ns, "max_input_pub_ns")
        mem = assert_utc_ns_int64(self.max_mem_mat_ns, "max_mem_mat_ns")
        exp_m = assert_utc_ns_int64(self.exp_forecast_mat_ns, "exp_forecast_mat_ns")
        if pub > dec:
            raise ValueError(f"max_input_pub_ns ({pub}) > decision_ts_ns ({dec})")
        if self.max_input_arr_opt_ns is not None:
            arr = assert_utc_ns_int64(self.max_input_arr_opt_ns, "max_input_arr_opt_ns")
            if arr < pub or arr > dec:
                raise ValueError(
                    f"max_input_arr_opt_ns ({arr}) must satisfy "
                    f"pub ({pub}) <= arr <= decision ({dec})"
                )
        if mem > dec:
            raise ValueError(f"max_mem_mat_ns ({mem}) > decision_ts_ns ({dec})")
        if exp_m <= dec:
            raise ValueError(f"exp_forecast_mat_ns ({exp_m}) must be > decision_ts_ns ({dec})")
        if self.realized_forecast_mat_opt_ns is not None:
            r_mat = assert_utc_ns_int64(
                self.realized_forecast_mat_opt_ns, "realized_forecast_mat_opt_ns"
            )
            if r_mat <= dec:
                raise ValueError(
                    f"realized_forecast_mat_opt_ns ({r_mat}) must be > decision_ts_ns ({dec})"
                )

    def encode(self) -> bytes:
        return b"".join(
            [
                _tlv(0x0001, struct.pack("<q", int(self.max_input_pub_ns))),
                _tlv(
                    0x0002,
                    _enc_opt(
                        None
                        if self.max_input_arr_opt_ns is None
                        else struct.pack("<q", int(self.max_input_arr_opt_ns))
                    ),
                ),
                _tlv(0x0003, struct.pack("<q", int(self.max_mem_mat_ns))),
                _tlv(0x0004, struct.pack("<q", int(self.exp_forecast_mat_ns))),
                _tlv(
                    0x0005,
                    _enc_opt(
                        None
                        if self.realized_forecast_mat_opt_ns is None
                        else struct.pack("<q", int(self.realized_forecast_mat_opt_ns))
                    ),
                ),
            ]
        )

    @classmethod
    def decode(cls, buf: bytes) -> MaturityBoundaryAudit:
        tags = frozenset(range(0x0001, 0x0006))
        m = _parse_tlv_sequence(buf, allowed_tags=tags, required_tags=tags, scope="0x000E")
        arr_raw = _dec_opt(m[0x0002], 8, "0x000E.max_input_arr_opt_ns")
        real_raw = _dec_opt(m[0x0005], 8, "0x000E.realized_forecast_mat_opt_ns")
        return cls(
            max_input_pub_ns=struct.unpack("<q", m[0x0001])[0],
            max_input_arr_opt_ns=None if arr_raw is None else struct.unpack("<q", arr_raw)[0],
            max_mem_mat_ns=struct.unpack("<q", m[0x0003])[0],
            exp_forecast_mat_ns=struct.unpack("<q", m[0x0004])[0],
            realized_forecast_mat_opt_ns=(
                None if real_raw is None else struct.unpack("<q", real_raw)[0]
            ),
        )


def _encode_typed_scalar_tlv(field: TypedScalarField) -> bytes:
    """Encode 13-attribute TypedScalarField as sub-tags 0x0001..0x000D (+ 0x000E value_fp64)."""
    pub_ns, arr_ns = field.vintage_and_arrival_ts_ns
    l_start, l_end, l_mat = field.label_window_ns
    prov = field.tool_provenance
    pres, reason = field.presence_and_absence_state
    prov_bytes = (
        _enc_str(prov.tool_impl_id)
        + _enc_str(prov.tool_version)
        + _enc_str(prov.code_sha256_prefix)
    )
    # Encode value_fp64 as optional (None when absent/NaN so wire NEVER contains NaN!)
    val_opt = None if math.isnan(field.value_fp64) else _enc_f64(field.value_fp64, "value_fp64")
    return b"".join(
        [
            _tlv(0x0001, struct.pack("<q", field.asset_uid)),
            _tlv(0x0002, struct.pack("<B", int(field.market_id))),
            _tlv(0x0003, struct.pack("<B", int(field.horizon_id))),
            _tlv(0x0004, struct.pack("<B", int(field.scalar_unit))),
            _tlv(0x0005, struct.pack("<B", int(field.return_kind))),
            _tlv(0x0006, struct.pack("<B", int(field.execution_clock))),
            _tlv(0x0007, struct.pack("<i", int(field.quantile_level_ppm))),
            _tlv(0x0008, struct.pack("<q", int(field.decision_ts_ns))),
            _tlv(
                0x0009,
                struct.pack("<q", int(pub_ns))
                + _enc_opt(None if arr_ns is None else struct.pack("<q", int(arr_ns))),
            ),
            _tlv(0x000A, struct.pack("<qqq", int(l_start), int(l_end), int(l_mat))),
            _tlv(0x000B, struct.pack("<q", int(field.expires_at_ts_ns))),
            _tlv(0x000C, prov_bytes),
            _tlv(0x000D, struct.pack("<bB", int(pres), int(reason)) + _enc_opt(val_opt)),
        ]
    )


def _decode_typed_scalar_tlv(buf: bytes, *, data_mode: DataMode) -> TypedScalarField:
    tags = frozenset(range(0x0001, 0x000E))
    m = _parse_tlv_sequence(buf, allowed_tags=tags, required_tags=tags, scope="TypedScalarField")

    v_raw = m[0x0009]
    if len(v_raw) < 9:
        raise MT15DecodeError("TypedScalarField.0x0009 truncated")
    (pub_ns,) = struct.unpack_from("<q", v_raw, 0)
    arr_bytes = _dec_opt(v_raw[8:], 8, "TypedScalarField.arrival_ts_ns")
    arr_ns = None if arr_bytes is None else struct.unpack("<q", arr_bytes)[0]

    # Parse 3 concatenated length-prefixed UTF-8 strings in 0x000C
    p_raw = m[0x000C]
    off = 0
    parts: list[str] = []
    for pname in ("tool_impl_id", "tool_version", "code_sha256_prefix"):
        if len(p_raw) - off < 4:
            raise MT15DecodeError(f"TypedScalarField.0x000C truncated at {pname}")
        (slen,) = struct.unpack_from("<I", p_raw, off)
        if off + 4 + slen > len(p_raw):
            raise MT15DecodeError(f"TypedScalarField.0x000C length overflow at {pname}")
        parts.append(_dec_str(p_raw[off : off + 4 + slen], pname))
        off += 4 + slen
    if off != len(p_raw):
        raise MT15DecodeError("TypedScalarField.0x000C trailing bytes")

    st_raw = m[0x000D]
    if len(st_raw) < 3:
        raise MT15DecodeError("TypedScalarField.0x000D truncated")
    pres_i, reason_u = struct.unpack_from("<bB", st_raw, 0)
    val_bytes = _dec_opt(st_raw[2:], 8, "TypedScalarField.value_fp64")
    val_fp64 = float("nan") if val_bytes is None else _dec_f64(val_bytes, "value_fp64")

    l_start, l_end, l_mat = struct.unpack("<qqq", m[0x000A])
    return TypedScalarField(
        asset_uid=struct.unpack("<q", m[0x0001])[0],
        market_id=MarketId(struct.unpack("<B", m[0x0002])[0]),
        horizon_id=HorizonId(struct.unpack("<B", m[0x0003])[0]),
        scalar_unit=ScalarUnit(struct.unpack("<B", m[0x0004])[0]),
        return_kind=ReturnKind(struct.unpack("<B", m[0x0005])[0]),
        execution_clock=ExecutionClock(struct.unpack("<B", m[0x0006])[0]),
        quantile_level_ppm=struct.unpack("<i", m[0x0007])[0],
        decision_ts_ns=struct.unpack("<q", m[0x0008])[0],
        vintage_and_arrival_ts_ns=(pub_ns, arr_ns),
        label_window_ns=(l_start, l_end, l_mat),
        expires_at_ts_ns=struct.unpack("<q", m[0x000B])[0],
        tool_provenance=ToolProvenance(parts[0], parts[1], parts[2]),
        presence_and_absence_state=(EraTag(pres_i), LabelAbsentReason(reason_u)),
        value_fp64=val_fp64,
        data_mode=data_mode,
    )


@dataclass(frozen=True, slots=True)
class TicketVerificationResult:
    """Result of `MarketDecisionTicket.verify_integrity_and_freshness`."""

    ok: bool
    verdict: PermissibilityVerdict
    reason: str
    payload_sha256: str


@dataclass(frozen=True, slots=True)
class MarketDecisionTicket:
    """Canonical V15 signed `MT15` TLV MarketDecisionTicket (§12.7 #3)."""

    schema_version: int
    sig_alg_id: SigAlgId
    execution_mode: DataMode
    key_id: bytes  # exact 16 bytes
    decision_ts_ns: int
    expires_at_ts_ns: int
    asset_uid: int
    market_id: MarketId
    instrument_type: InstrumentType
    horizon_id: HorizonId
    return_kind: ReturnKind
    execution_clock: ExecutionClock
    quote_seq_primary: int
    quote_seq_hedge_opt: int | None
    fx_and_currency: FxAndCurrencyPayload
    indifference_bounds: IndifferenceWirePayload
    quantiles_19: Quantiles19Payload
    maturity_audit: MaturityBoundaryAudit
    typed_scalars: tuple[TypedScalarField, ...]
    verdict: PermissibilityVerdict

    def __post_init__(self) -> None:
        # 10A-P2-2: Reject bool for integer wire fields (bool is a subclass of int in Python!)
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise TypeError(
                f"schema_version must be int (not bool), got {type(self.schema_version).__name__}"
            )
        if self.schema_version != MT15_SCHEMA_VERSION_1:
            raise ValueError(f"unsupported schema_version={self.schema_version}")
        if not isinstance(self.sig_alg_id, SigAlgId):
            raise TypeError("sig_alg_id must be SigAlgId")
        if not isinstance(self.execution_mode, DataMode):
            raise TypeError("execution_mode must be DataMode")
        if not isinstance(self.key_id, bytes) or len(self.key_id) != 16:
            got_desc = len(self.key_id) if isinstance(self.key_id, bytes) else type(self.key_id)
            raise ValueError(f"key_id must be exactly 16 bytes, got {got_desc}")
        dec = assert_utc_ns_int64(
            self.decision_ts_ns, "decision_ts_ns", data_mode=self.execution_mode
        )
        exp = assert_utc_ns_int64(self.expires_at_ts_ns, "expires_at_ts_ns")
        if exp < dec:
            raise ValueError(f"expires_at_ts_ns ({exp}) < decision_ts_ns ({dec})")
        if isinstance(self.asset_uid, bool) or not isinstance(self.asset_uid, int):
            raise TypeError(
                f"asset_uid must be int (not bool), got {type(self.asset_uid).__name__}"
            )
        if not (0 <= self.asset_uid <= 0x3FFFFFFFFFFFFFFF):
            raise ValueError(f"asset_uid={self.asset_uid} out of [0, 2^62-1]")
        if isinstance(self.quote_seq_primary, bool) or not isinstance(self.quote_seq_primary, int):
            raise TypeError(
                f"quote_seq_primary must be int (not bool), got "
                f"{type(self.quote_seq_primary).__name__}"
            )
        if self.quote_seq_primary < 0 or self.quote_seq_primary > 0xFFFFFFFFFFFFFFFF:
            raise ValueError("quote_seq_primary out of uint64 range")
        if self.quote_seq_hedge_opt is not None:
            if isinstance(self.quote_seq_hedge_opt, bool) or not isinstance(
                self.quote_seq_hedge_opt, int
            ):
                raise TypeError(
                    f"quote_seq_hedge_opt must be int | None (not bool), got "
                    f"{type(self.quote_seq_hedge_opt).__name__}"
                )
            if not (0 <= self.quote_seq_hedge_opt <= 0xFFFFFFFFFFFFFFFF):
                raise ValueError("quote_seq_hedge_opt out of uint64 range")
        # Hedge completeness (P1-2): hedged ticket MUST bind quote_seq_hedge_opt & all hedge FX!
        fx = self.fx_and_currency
        hedge_fx_fields = (
            fx.hedge_ccy_opt,
            fx.fx_in_hedge_opt,
            fx.fx_out_scen_hedge_opt,
            fx.mult_hedge_micro_opt,
        )
        has_any_hedge = (
            self.return_kind == ReturnKind.BETA_HEDGED_SIMPLE
            or self.quote_seq_hedge_opt is not None
            or any(v is not None for v in hedge_fx_fields)
        )
        if has_any_hedge:
            if self.quote_seq_hedge_opt is None:
                raise ValueError(
                    "hedged MarketDecisionTicket MUST bind quote_seq_hedge_opt (cannot be None)"
                )
            if any(v is None for v in hedge_fx_fields):
                raise ValueError(
                    "hedged MarketDecisionTicket MUST provide all hedge FX/multiplier fields "
                    "(hedge_ccy_opt, fx_in_hedge_opt, fx_out_scen_hedge_opt, mult_hedge_micro_opt)"
                )
        self.maturity_audit.validate_against_decision(dec)
        # 8A-P0-5 + 9A-P1-4: Every embedded TypedScalarField MUST satisfy PIT causality
        # (`pub <= max_input_pub <= dec`, `arr <= max_input_arr <= dec`, `sc.dec <= dec`)
        # AND match the enclosing ticket's `execution_mode` so wire decode round-trips identically!
        for idx_sc, sc in enumerate(self.typed_scalars):
            pub_ns, arr_ns = sc.vintage_and_arrival_ts_ns
            if pub_ns > dec:
                raise ValueError(
                    f"typed_scalars[{idx_sc}] public_available_ts_ns={pub_ns} "
                    f"> ticket decision_ts_ns={dec} (8A-P0-5 future leakage)"
                )
            if arr_ns is not None and arr_ns > dec:
                raise ValueError(
                    f"typed_scalars[{idx_sc}] historical_arrival_ts_ns={arr_ns} "
                    f"> ticket decision_ts_ns={dec} (8A-P0-5 future leakage)"
                )
            if sc.decision_ts_ns > dec:
                raise ValueError(
                    f"typed_scalars[{idx_sc}] decision_ts_ns={sc.decision_ts_ns} "
                    f"> ticket decision_ts_ns={dec} (8A-P0-5)"
                )
            if pub_ns > self.maturity_audit.max_input_pub_ns:
                raise ValueError(
                    f"typed_scalars[{idx_sc}] public_available_ts_ns={pub_ns} "
                    f"> maturity_audit.max_input_pub_ns={self.maturity_audit.max_input_pub_ns} "
                    "(8A-P0-5)"
                )
            if arr_ns is not None and (
                self.maturity_audit.max_input_arr_opt_ns is None
                or arr_ns > self.maturity_audit.max_input_arr_opt_ns
            ):
                raise ValueError(
                    f"typed_scalars[{idx_sc}] historical_arrival_ts_ns={arr_ns} exceeds "
                    f"maturity_audit.max_input_arr_opt_ns="
                    f"{self.maturity_audit.max_input_arr_opt_ns} (8A-P0-5)"
                )
            if sc.data_mode != self.execution_mode:
                if self.execution_mode == DataMode.MODE_A_PRE2024:
                    raise SealViolationError(
                        f"typed_scalars[{idx_sc}] data_mode={sc.data_mode!r} "
                        "incompatible with MODE_A_PRE2024 ticket (8A-P0-5)"
                    )
                raise ValueError(
                    f"typed_scalars[{idx_sc}] data_mode={sc.data_mode!r} != "
                    f"ticket execution_mode={self.execution_mode!r} (9A-P1-4)"
                )
            if self.execution_mode == DataMode.MODE_A_PRE2024:
                assert_utc_ns_int64(
                    pub_ns,
                    f"typed_scalars[{idx_sc}].public_available_ts_ns",
                    data_mode=DataMode.MODE_A_PRE2024,
                )
                if arr_ns is not None:
                    assert_utc_ns_int64(
                        arr_ns,
                        f"typed_scalars[{idx_sc}].historical_arrival_ts_ns",
                        data_mode=DataMode.MODE_A_PRE2024,
                    )
                assert_utc_ns_int64(
                    sc.decision_ts_ns,
                    f"typed_scalars[{idx_sc}].decision_ts_ns",
                    data_mode=DataMode.MODE_A_PRE2024,
                )

    @property
    def is_hedged(self) -> bool:
        return self.quote_seq_hedge_opt is not None or (
            self.return_kind == ReturnKind.BETA_HEDGED_SIMPLE
        )

    def encode(self) -> bytes:
        return encode_mt15_ticket(self)

    def payload_sha256(self) -> str:
        return mt15_payload_sha256(self.encode())

    def sign_hmac(self, secret_key: bytes) -> bytes:
        return sign_mt15_hmac_sha256(self.encode(), secret_key)

    def verify_integrity_and_freshness(
        self,
        *,
        now_ts_ns: int,
        live_primary_quote_seq_no: int,
        live_hedge_quote_seq_no: int | None,
        signature: bytes,
        verifier_key_ring: Mapping[bytes, bytes | Callable[[bytes, bytes], bool]],
        raw_wire_bytes: bytes | None = None,
    ) -> TicketVerificationResult:
        """Fail-closed ticket verification (§12.7 L659-663).

        Checks simultaneously:
          1. Canonical MT15 TLV encoding, monotonicity, and signature under `key_id`.
          2. `now_ts_ns <= expires_at_ts_ns` (otherwise `ABSTAIN_TICKET_EXPIRED`).
          3. `live_primary_quote_seq_no == quote_seq_primary` AND (if hedged)
             `live_hedge_quote_seq_no == quote_seq_hedge_opt` (otherwise `ABSTAIN_TICKET_EXPIRED`).
        """
        msg = self.encode() if raw_wire_bytes is None else raw_wire_bytes
        digest = mt15_payload_sha256(msg)

        # 1. Verify wire bytes round-trip cleanly & match this ticket
        try:
            decoded = decode_mt15_ticket(msg)
        except (
            MT15DecodeError,
            ValueError,
            TypeError,
            struct.error,
            UnicodeDecodeError,
            OverflowError,
        ) as exc:
            return TicketVerificationResult(
                ok=False,
                verdict=PermissibilityVerdict.REJECT_INVARIANT_VIOLATION,
                reason=f"WIRE_DECODE_FAILED: {exc}",
                payload_sha256=digest,
            )
        if decoded != self or decoded.encode() != msg:
            return TicketVerificationResult(
                ok=False,
                verdict=PermissibilityVerdict.REJECT_INVARIANT_VIOLATION,
                reason="WIRE_CANONICAL_MISMATCH",
                payload_sha256=digest,
            )

        # 2. Verify cryptographic signature BEFORE trusting ticket fields
        if self.key_id not in verifier_key_ring:
            return TicketVerificationResult(
                ok=False,
                verdict=PermissibilityVerdict.REJECT_INVARIANT_VIOLATION,
                reason="UNKNOWN_KEY_ID",
                payload_sha256=digest,
            )
        key_or_fn = verifier_key_ring[self.key_id]
        if self.sig_alg_id == SigAlgId.HMAC_SHA256:
            if not isinstance(key_or_fn, bytes) or not verify_mt15_hmac_sha256(
                msg, key_or_fn, signature
            ):
                return TicketVerificationResult(
                    ok=False,
                    verdict=PermissibilityVerdict.REJECT_INVARIANT_VIOLATION,
                    reason="INVALID_HMAC_SIGNATURE",
                    payload_sha256=digest,
                )
        elif self.sig_alg_id == SigAlgId.ED25519:
            if not callable(key_or_fn) or not bool(
                key_or_fn(MT15_SIG_DOMAIN_PREFIX + msg, signature)
            ):
                return TicketVerificationResult(
                    ok=False,
                    verdict=PermissibilityVerdict.REJECT_INVARIANT_VIOLATION,
                    reason="INVALID_ED25519_SIGNATURE",
                    payload_sha256=digest,
                )

        # 3. Check temporal causal window (decision_ts_ns <= now_ts_ns <= expires_at_ts_ns)
        now_i = assert_utc_ns_int64(now_ts_ns, "now_ts_ns")
        if now_i < self.decision_ts_ns:
            return TicketVerificationResult(
                ok=False,
                verdict=PermissibilityVerdict.REJECT_INVARIANT_VIOLATION,
                reason="VERIFICATION_PRECEDES_DECISION",
                payload_sha256=digest,
            )
        if now_i > self.expires_at_ts_ns:
            return TicketVerificationResult(
                ok=False,
                verdict=PermissibilityVerdict.ABSTAIN_TICKET_EXPIRED,
                reason="TICKET_TTL_EXPIRED",
                payload_sha256=digest,
            )
        # 8A-P0-5: Every active embedded scalar must also be unexpired at verification clock now_i!
        for idx_sc, sc in enumerate(self.typed_scalars):
            if (
                sc.presence_and_absence_state[0] != EraTag.ERA_ABSENT
                and now_i > sc.expires_at_ts_ns
            ):
                return TicketVerificationResult(
                    ok=False,
                    verdict=PermissibilityVerdict.ABSTAIN_TICKET_EXPIRED,
                    reason=f"SCALAR_TTL_EXPIRED[{idx_sc}]",
                    payload_sha256=digest,
                )

        # 4. Check dual quote_seq_no freshness (BOTH primary and hedge when bound!)
        if int(live_primary_quote_seq_no) != self.quote_seq_primary:
            return TicketVerificationResult(
                ok=False,
                verdict=PermissibilityVerdict.ABSTAIN_TICKET_EXPIRED,
                reason="PRIMARY_QUOTE_SEQ_STALE",
                payload_sha256=digest,
            )
        if self.is_hedged:
            if (
                self.quote_seq_hedge_opt is None
                or live_hedge_quote_seq_no is None
                or int(live_hedge_quote_seq_no) != self.quote_seq_hedge_opt
            ):
                return TicketVerificationResult(
                    ok=False,
                    verdict=PermissibilityVerdict.ABSTAIN_TICKET_EXPIRED,
                    reason="HEDGE_QUOTE_SEQ_STALE",
                    payload_sha256=digest,
                )

        return TicketVerificationResult(
            ok=True,
            verdict=self.verdict,
            reason="OK",
            payload_sha256=digest,
        )


# ---------------------------------------------------------------------------
# Top-Level MT15 Encode / Decode / Sign / Transport Framing
# ---------------------------------------------------------------------------


def encode_mt15_ticket(ticket: MarketDecisionTicket) -> bytes:
    """Encode a `MarketDecisionTicket` into canonical little-endian `MT15` binary TLV bytes."""
    scalars_parts = [_tlv(0x0001, struct.pack("<I", len(ticket.typed_scalars)))]
    for idx, sc in enumerate(ticket.typed_scalars):
        scalars_parts.append(_tlv(0x0002 + idx, _encode_typed_scalar_tlv(sc)))
    scalars_tlv = b"".join(scalars_parts)

    body = b"".join(
        [
            _tlv(0x0001, struct.pack("<q", int(ticket.decision_ts_ns))),
            _tlv(0x0002, struct.pack("<q", int(ticket.expires_at_ts_ns))),
            _tlv(0x0003, struct.pack("<q", int(ticket.asset_uid))),
            _tlv(0x0004, struct.pack("<B", int(ticket.market_id))),
            _tlv(0x0005, struct.pack("<B", int(ticket.instrument_type))),
            _tlv(0x0006, struct.pack("<B", int(ticket.horizon_id))),
            _tlv(0x0007, struct.pack("<B", int(ticket.return_kind))),
            _tlv(0x0008, struct.pack("<B", int(ticket.execution_clock))),
            _tlv(0x0009, struct.pack("<Q", int(ticket.quote_seq_primary))),
            _tlv(
                0x000A,
                _enc_opt(
                    None
                    if ticket.quote_seq_hedge_opt is None
                    else struct.pack("<Q", int(ticket.quote_seq_hedge_opt))
                ),
            ),
            _tlv(0x000B, ticket.fx_and_currency.encode()),
            _tlv(0x000C, ticket.indifference_bounds.encode()),
            _tlv(0x000D, ticket.quantiles_19.encode()),
            _tlv(0x000E, ticket.maturity_audit.encode()),
            _tlv(0x000F, scalars_tlv),
            _tlv(0x0010, struct.pack("<B", int(ticket.verdict))),
        ]
    )
    header = struct.pack(
        "<4sHBB16sH",
        MT15_MAGIC,
        ticket.schema_version,
        int(ticket.sig_alg_id),
        int(ticket.execution_mode),
        ticket.key_id,
        16,
    )
    if len(header) != MT15_HEADER_BYTES:
        raise RuntimeError(
            f"encoded MT15 header length {len(header)} != expected {MT15_HEADER_BYTES}"
        )
    return header + body


def decode_mt15_ticket(raw: bytes) -> MarketDecisionTicket:
    """Fail-closed decoder for canonical `MT15` binary TLV frames."""
    if len(raw) < MT15_HEADER_BYTES:
        raise MT15DecodeError(f"truncated MT15 header: {len(raw)} < {MT15_HEADER_BYTES}")
    magic, schema_ver, sig_alg_u, mode_u, key_id, num_top_tags = struct.unpack_from(
        "<4sHBB16sH", raw, 0
    )
    if magic != MT15_MAGIC:
        raise MT15DecodeError(f"invalid MT15 magic: {magic!r}")
    if schema_ver != MT15_SCHEMA_VERSION_1:
        raise MT15DecodeError(f"unsupported MT15 schema_version={schema_ver}")
    try:
        sig_alg = SigAlgId(sig_alg_u)
        exec_mode = DataMode(mode_u)
    except ValueError as exc:
        raise MT15DecodeError(f"invalid header enum value: {exc}") from exc

    top_tags = frozenset(range(0x0001, 0x0011))
    m = _parse_tlv_sequence(
        raw[MT15_HEADER_BYTES:],
        allowed_tags=top_tags,
        required_tags=top_tags,
        scope="MT15_TOP",
    )
    if num_top_tags != len(m):
        raise MT15DecodeError(f"header num_top_tags={num_top_tags} != parsed tag count {len(m)}")

    # Decode 0x000F typed_scalars_array_tlv
    f_raw = m[0x000F]
    if len(f_raw) < 10:
        raise MT15DecodeError("0x000F: truncated typed_scalars_array_tlv")
    cnt_tag, cnt_len = struct.unpack_from("<HI", f_raw, 0)
    if cnt_tag != 0x0001 or cnt_len != 4:
        raise MT15DecodeError("0x000F: first tag must be 0x0001 (<u4 count)")
    (n_scalars,) = struct.unpack_from("<I", f_raw, 6)
    # 8A-P1-8: Bound n_scalars against remaining wire capacity & 16-bit tag space BEFORE allocation!
    max_possible_scalars = min(0xFFFE, (len(f_raw) - 10) // 6)
    if n_scalars > max_possible_scalars:
        raise MT15DecodeError(
            f"0x000F: declared n_scalars={n_scalars} exceeds wire capacity "
            f"{max_possible_scalars} for {len(f_raw)} bytes (8A-P1-8)"
        )
    expected_f_tags = frozenset(range(0x0001, 0x0002 + n_scalars))
    f_map = _parse_tlv_sequence(
        f_raw,
        allowed_tags=expected_f_tags,
        required_tags=expected_f_tags,
        scope="0x000F",
    )
    qh_raw = _dec_opt(m[0x000A], 8, "0x000A.quote_seq_hedge_opt")
    try:
        # 10A-P1-1: Decode embedded typed scalars INSIDE try so malformed scalar bytes always
        # map cleanly to MT15DecodeError (never leaking raw ValueError/SemanticMismatchError!).
        typed_scalars = tuple(
            _decode_typed_scalar_tlv(f_map[0x0002 + i], data_mode=exec_mode)
            for i in range(n_scalars)
        )
        return MarketDecisionTicket(
            schema_version=schema_ver,
            sig_alg_id=sig_alg,
            execution_mode=exec_mode,
            key_id=key_id,
            decision_ts_ns=struct.unpack("<q", m[0x0001])[0],
            expires_at_ts_ns=struct.unpack("<q", m[0x0002])[0],
            asset_uid=struct.unpack("<q", m[0x0003])[0],
            market_id=MarketId(struct.unpack("<B", m[0x0004])[0]),
            instrument_type=InstrumentType(struct.unpack("<B", m[0x0005])[0]),
            horizon_id=HorizonId(struct.unpack("<B", m[0x0006])[0]),
            return_kind=ReturnKind(struct.unpack("<B", m[0x0007])[0]),
            execution_clock=ExecutionClock(struct.unpack("<B", m[0x0008])[0]),
            quote_seq_primary=struct.unpack("<Q", m[0x0009])[0],
            quote_seq_hedge_opt=None if qh_raw is None else struct.unpack("<Q", qh_raw)[0],
            fx_and_currency=FxAndCurrencyPayload.decode(m[0x000B]),
            indifference_bounds=IndifferenceWirePayload.decode(m[0x000C]),
            quantiles_19=Quantiles19Payload.decode(m[0x000D]),
            maturity_audit=MaturityBoundaryAudit.decode(m[0x000E]),
            typed_scalars=typed_scalars,
            verdict=PermissibilityVerdict(struct.unpack("<B", m[0x0010])[0]),
        )
    except MT15DecodeError:
        raise
    except (ValueError, TypeError, struct.error, SealViolationError, SemanticMismatchError) as exc:
        raise MT15DecodeError(f"MT15 semantic validation failed: {exc}") from exc


def mt15_payload_sha256(canonical_msg: bytes) -> str:
    """Compute hex SHA-256 over `header_26B || body_tlv_bytes`."""
    return hashlib.sha256(canonical_msg).hexdigest()


def sign_mt15_hmac_sha256(canonical_msg: bytes, secret_key: bytes) -> bytes:
    """Compute domain-separated HMAC-SHA256 over `b'MT15-SIG-V1' || canonical_msg`."""
    return hmac.new(secret_key, MT15_SIG_DOMAIN_PREFIX + canonical_msg, hashlib.sha256).digest()


def verify_mt15_hmac_sha256(canonical_msg: bytes, secret_key: bytes, signature: bytes) -> bool:
    """Constant-time verification of domain-separated HMAC-SHA256 signature."""
    expected = sign_mt15_hmac_sha256(canonical_msg, secret_key)
    return hmac.compare_digest(expected, bytes(signature))


def encode_mt15_transport_frame(canonical_msg: bytes) -> bytes:
    """Wrap canonical `MT15` bytes with a trailing little-endian `<I` CRC32C checksum."""
    return canonical_msg + struct.pack("<I", crc32c(canonical_msg))


def decode_mt15_transport_frame(wire_frame: bytes) -> tuple[bytes, MarketDecisionTicket]:
    """Verify CRC32C transport checksum and decode canonical `MT15` ticket."""
    if len(wire_frame) < MT15_HEADER_BYTES + 4:
        raise MT15DecodeError("truncated MT15 transport frame")
    body = wire_frame[:-4]
    (expected_crc,) = struct.unpack("<I", wire_frame[-4:])
    actual_crc = crc32c(body)
    if actual_crc != expected_crc:
        raise MT15DecodeError(
            f"MT15 CRC32C checksum mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )
    return body, decode_mt15_ticket(body)


def build_golden_v1_ticket(*, quote_seq_primary: int = 42) -> MarketDecisionTicket:
    """Construct the exact §12.7 L657 golden 605 B verification fixture."""
    return MarketDecisionTicket(
        schema_version=MT15_SCHEMA_VERSION_1,
        sig_alg_id=SigAlgId.HMAC_SHA256,
        execution_mode=DataMode.MODE_A_PRE2024,
        key_id=bytes(range(16)),
        decision_ts_ns=1_700_000_000_000_000_000,
        expires_at_ts_ns=1_700_000_060_000_000_000,
        asset_uid=GOLDEN_UID_A,
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        horizon_id=HorizonId.H_1D,
        return_kind=ReturnKind.RAW_SIMPLE,
        execution_clock=ExecutionClock.NEXT_OPEN,
        quote_seq_primary=quote_seq_primary,
        quote_seq_hedge_opt=None,
        fx_and_currency=FxAndCurrencyPayload(
            base_ccy=840,
            prim_ccy=840,
            hedge_ccy_opt=None,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            fx_in_prim=1.0,
            fx_out_scen_prim=1.0,
            fx_in_hedge_opt=None,
            fx_out_scen_hedge_opt=None,
            mult_prim_micro=1_000_000,
            mult_hedge_micro_opt=None,
        ),
        indifference_bounds=IndifferenceWirePayload(
            side=1,
            p_indiff_long=101.0,
            p_indiff_short=99.0,
            cap_kind_be=CapKind.UNBOUNDED_ZERO_IMPACT,
            q_breakeven=-0.0,  # Normalized to +0.0 on wire!
            cap_kind_marg=CapKind.UNBOUNDED_ZERO_IMPACT,
            q_marg=0.0,
            q_max=0.0,
            q_star_rec=0.0,
        ),
        quantiles_19=Quantiles19Payload(
            p_ruin=0.0,
            quantiles_19=tuple(0.0 for _ in range(19)),
        ),
        maturity_audit=MaturityBoundaryAudit(
            max_input_pub_ns=1_700_000_000_000_000_000,
            max_input_arr_opt_ns=None,
            max_mem_mat_ns=1_700_000_000_000_000_000,
            exp_forecast_mat_ns=1_700_086_400_000_000_000,
            realized_forecast_mat_opt_ns=None,
        ),
        typed_scalars=(),
        verdict=PermissibilityVerdict.ABSTAIN_NO_EDGE,
    )

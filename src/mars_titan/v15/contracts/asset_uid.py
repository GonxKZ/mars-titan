"""V15 Canonical 64-bit `asset_uid` (BLAKE2b digest_size=8) and Collision Resolver.

Implements §12.2 L550 (Astra Pass #5 P0-1 closure) byte-for-byte:
  preimage = (
      schema_v1: u8 = 1
      || market_id: u8
      || instrument_type: u8
      || len_key: <u2
      || permanent_sec_key_utf8
      || listing_epoch_id: <u4
  )
  digest_8  = BLAKE2b(digest_size=8, key=b"", salt=b"", person=b"")(preimage)
  asset_uid = uint64_le(digest_8) & 0x3FFFFFFFFFFFFFFF  in [0, 2^62 - 1]

Golden verified vectors (§12.2 L550):
  - ("US_EQ", "SINGLE_STOCK_US", "A", ep=1)
      preimage = 01010101004101000000
      digest_8 = 0e1fc92fa3922646
      asset_uid = 0x062692a32fc91f0e (443202842921606926)
  - ("US_EQ", "CRSP_PORTFOLIO_1926", "KF_PORT_1540", ep=1) -> 0x21038f169b17844f
  - ("CRYPTO_24X7", "CRYPTO_PERP", "COMBOUSDT", ep=1)      -> 0x3f0e9d856d9bd15c

Also resolves the real V14 collision of 331 integer `asset_id`s between
US/century (e.g., `15400` Kenneth French portfolio on 1926-07-01) and modern
crypto (`15400 = COMBOUSDT` in 2023).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import struct
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mars_titan.v15.contracts.types import PADDING_ASSET_UID, InstrumentType, MarketId


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def _fsync_dir_best_effort(dir_path: Path) -> None:
    """Best-effort POSIX directory fsync after atomic ``os.replace``."""
    try:
        dir_fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


__all__ = [
    "ASSET_UID_MASK_62",
    "ASSET_UID_SCHEMA_V1",
    "GOLDEN_UID_A",
    "GOLDEN_UID_COMBOUSDT_PERP",
    "GOLDEN_UID_KF_PORT_1540",
    "UNKNOWN_LISTING_DATE_TOKEN",
    "AssetDescriptor",
    "AssetIdentityRecord",
    "AssetRegistryV15",
    "AssetUidCollisionError",
    "CollisionAuditReport",
    "audit_v14_century_crypto_collisions",
    "build_asset_uid_preimage",
    "build_canonical_asset_descriptor",
    "build_crypto_asset_descriptor",
    "build_equity_asset_descriptor",
    "compute_asset_uid",
    "compute_asset_uid_from_descriptor",
    "discover_binance_um_perp_only_symbols",
    "extract_canonical_crypto_listing_dates_from_store",
    "normalize_permanent_sec_key",
    "resolve_v14_asset_id_collisions",
]

ASSET_UID_SCHEMA_V1: int = 1
ASSET_UID_MASK_62: int = 0x3FFFFFFFFFFFFFFF
UNKNOWN_LISTING_DATE_TOKEN: str = "UNKNOWN"

# Golden verified 62-bit UIDs from §12.2 L550
GOLDEN_UID_A: int = 0x062692A32FC91F0E
GOLDEN_UID_KF_PORT_1540: int = 0x21038F169B17844F
GOLDEN_UID_COMBOUSDT_PERP: int = 0x3F0E9D856D9BD15C


class AssetUidCollisionError(RuntimeError):
    """Raised if two distinct canonical asset preimages hash to the same 62-bit asset_uid."""


def _validate_component(value: str, field_name: str) -> str:
    """Validate a single positional key component: non-empty, uppercase, NO ':' or control chars."""
    raw = str(value).strip().upper()
    if not raw:
        raise ValueError(f"{field_name} must be non-empty")
    if ":" in raw:
        raise ValueError(
            f"{field_name}={value!r} contains forbidden delimiter ':' (breaks positional grammar!)"
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in raw):
        raise ValueError(
            f"{field_name}={value!r} contains forbidden whitespace or control characters"
        )
    return raw


_STRICT_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_iso_date(date_iso: str, *, allow_unknown: bool = True) -> str:
    """Validate `listing_date_iso` as strict `YYYY-MM-DD` or explicit positional `UNKNOWN`."""
    s = str(date_iso).strip().upper()
    if ":" in s:
        raise ValueError(f"listing_date_iso={date_iso!r} contains forbidden delimiter ':'")
    if not s or s == UNKNOWN_LISTING_DATE_TOKEN:
        if allow_unknown:
            return UNKNOWN_LISTING_DATE_TOKEN
        raise ValueError("listing_date_iso must be a valid YYYY-MM-DD date")
    if _STRICT_ISO_DATE_RE.fullmatch(s) is None:
        raise ValueError(
            f"listing_date_iso must match strict YYYY-MM-DD or 'UNKNOWN', got {date_iso!r}"
        )
    parsed = dt.date.fromisoformat(s)
    return parsed.isoformat()


def normalize_permanent_sec_key(
    canonical_symbol: str,
    *,
    exchange_code: str = "",
    listing_date_iso: str = "",
    allow_bare_fixture: bool = False,
) -> str:
    """Normalize `(exchange, symbol, listing_date_iso)` with strict 3-field positional grammar.

    Positional 3-field grammar (P2-4 bijective preimage guarantee):
      `f"{EXCHANGE}:{SYMBOL}:{YYYY-MM-DD | UNKNOWN}"`
      - No component may contain `:`, whitespace, or ASCII control characters.
      - Empty components are NEVER dropped: `exchange_code` and `canonical_symbol` must be
        non-empty, and missing `listing_date_iso` encodes as explicit `"UNKNOWN"`.
      - Distinct `(exchange_code, canonical_symbol, listing_date_iso)` tuples therefore map
        injectively to distinct UTF-8 preimage keys.
      - Bare-symbol golden vectors (`"A"`, `"KF_PORT_1540"`, `"COMBOUSDT"`) remain preserved via
        `allow_bare_fixture=True` or direct `compute_asset_uid(..., permanent_sec_key=...)`.
    """
    sym = _validate_component(canonical_symbol, "canonical_symbol")
    ex_raw = str(exchange_code).strip()
    d_raw = str(listing_date_iso).strip()
    if allow_bare_fixture and not ex_raw and not d_raw:
        return sym
    exch = _validate_component(ex_raw, "exchange_code")
    d_iso = _validate_iso_date(d_raw, allow_unknown=True)
    return f"{exch}:{sym}:{d_iso}"


def build_asset_uid_preimage(
    market_id: MarketId | int,
    instrument_type: InstrumentType | int,
    permanent_sec_key: str,
    listing_epoch_id: int = 1,
) -> bytes:
    """Construct the exact §12.2 little-endian binary preimage for BLAKE2b(digest_size=8)."""
    mkt = MarketId(int(market_id))
    itype = InstrumentType(int(instrument_type))
    key_str = str(permanent_sec_key).strip()
    if not key_str:
        raise ValueError("permanent_sec_key must be non-empty")
    key_bytes = key_str.encode("utf-8")
    if len(key_bytes) > 0xFFFF:
        raise ValueError(f"permanent_sec_key UTF-8 length {len(key_bytes)} exceeds uint16")
    if (
        isinstance(listing_epoch_id, bool)
        or not isinstance(listing_epoch_id, int)
        or not (1 <= listing_epoch_id <= 0xFFFFFFFF)
    ):
        raise ValueError(f"listing_epoch_id must be int in [1, 2^32-1], got {listing_epoch_id!r}")
    return (
        struct.pack("<BBBH", ASSET_UID_SCHEMA_V1, int(mkt), int(itype), len(key_bytes))
        + key_bytes
        + struct.pack("<I", listing_epoch_id)
    )


def compute_asset_uid(
    market_id: MarketId | int,
    instrument_type: InstrumentType | int,
    permanent_sec_key: str,
    listing_epoch_id: int = 1,
) -> int:
    """Compute exact 62-bit `asset_uid` using native `BLAKE2b(digest_size=8)` (§12.2 L550).

    Explicitly uses `digest_size=8` (NOT truncated BLAKE2b-512), little-endian `<Q`,
    masked to 62 bits so the result lies in `[0, 2^62 - 1]` and never equals `-1`.
    """
    preimage = build_asset_uid_preimage(
        market_id=market_id,
        instrument_type=instrument_type,
        permanent_sec_key=permanent_sec_key,
        listing_epoch_id=listing_epoch_id,
    )
    digest_8 = hashlib.blake2b(preimage, digest_size=8, key=b"", salt=b"", person=b"").digest()
    uid = struct.unpack("<Q", digest_8)[0] & ASSET_UID_MASK_62
    if uid == PADDING_ASSET_UID:
        raise RuntimeError(
            "compute_asset_uid invariant violated: uid collided with PADDING_ASSET_UID"
        )
    return int(uid)


@dataclass(frozen=True, slots=True)
class AssetDescriptor:
    """Normalized identity descriptor for an instrument."""

    market_id: MarketId
    exchange_code: str
    canonical_symbol: str
    listing_date_iso: str
    instrument_type: InstrumentType
    listing_epoch_id: int = 1
    legacy_asset_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.market_id, MarketId):
            raise TypeError(f"market_id must be MarketId, got {type(self.market_id).__name__}")
        if not isinstance(self.instrument_type, InstrumentType):
            raise TypeError(
                f"instrument_type must be InstrumentType, got {type(self.instrument_type).__name__}"
            )
        exch = _validate_component(self.exchange_code, "exchange_code")
        sym = _validate_component(self.canonical_symbol, "canonical_symbol")
        d_iso = _validate_iso_date(self.listing_date_iso, allow_unknown=True)
        object.__setattr__(self, "exchange_code", exch)
        object.__setattr__(self, "canonical_symbol", sym)
        object.__setattr__(self, "listing_date_iso", d_iso)
        if (
            isinstance(self.listing_epoch_id, bool)
            or not isinstance(self.listing_epoch_id, int)
            or not (1 <= self.listing_epoch_id <= 0xFFFFFFFF)
        ):
            raise ValueError(
                f"listing_epoch_id must be in [1, 2^32-1], got {self.listing_epoch_id}"
            )

    @property
    def permanent_sec_key(self) -> str:
        return normalize_permanent_sec_key(
            self.canonical_symbol,
            exchange_code=self.exchange_code,
            listing_date_iso=self.listing_date_iso,
        )

    @property
    def preimage(self) -> bytes:
        return build_asset_uid_preimage(
            market_id=self.market_id,
            instrument_type=self.instrument_type,
            permanent_sec_key=self.permanent_sec_key,
            listing_epoch_id=self.listing_epoch_id,
        )

    @property
    def asset_uid(self) -> int:
        return compute_asset_uid(
            market_id=self.market_id,
            instrument_type=self.instrument_type,
            permanent_sec_key=self.permanent_sec_key,
            listing_epoch_id=self.listing_epoch_id,
        )


def build_canonical_asset_descriptor(
    market_id: MarketId | int,
    instrument_type: InstrumentType | int,
    canonical_symbol: str,
    *,
    exchange_code: str,
    listing_date_iso: str = UNKNOWN_LISTING_DATE_TOKEN,
    listing_epoch_id: int = 1,
    legacy_asset_id: int | None = None,
) -> AssetDescriptor:
    """Single canonical factory for `AssetDescriptor` shared across merge, auditor, and runtime."""
    exch = _validate_component(exchange_code, "exchange_code")
    sym = _validate_component(canonical_symbol, "canonical_symbol")
    d_iso = _validate_iso_date(listing_date_iso, allow_unknown=True)
    return AssetDescriptor(
        market_id=MarketId(int(market_id)),
        exchange_code=exch,
        canonical_symbol=sym,
        listing_date_iso=d_iso,
        instrument_type=InstrumentType(int(instrument_type)),
        listing_epoch_id=int(listing_epoch_id),
        legacy_asset_id=None if legacy_asset_id is None else int(legacy_asset_id),
    )


def build_crypto_asset_descriptor(
    canonical_symbol: str,
    *,
    listing_date_iso: str = UNKNOWN_LISTING_DATE_TOKEN,
    is_perp_only: bool = False,
    exchange_code: str = "BINANCE",
    listing_epoch_id: int = 1,
    legacy_asset_id: int | None = None,
) -> AssetDescriptor:
    """Canonical crypto descriptor factory (identical across merge & full-dataset auditor)."""
    itype = InstrumentType.CRYPTO_PERP if is_perp_only else InstrumentType.CRYPTO_SPOT
    return build_canonical_asset_descriptor(
        market_id=MarketId.CRYPTO_24X7,
        instrument_type=itype,
        canonical_symbol=canonical_symbol,
        exchange_code=exchange_code,
        listing_date_iso=listing_date_iso,
        listing_epoch_id=listing_epoch_id,
        legacy_asset_id=legacy_asset_id,
    )


def build_equity_asset_descriptor(
    market: str | MarketId,
    canonical_symbol: str,
    *,
    listing_date_iso: str = UNKNOWN_LISTING_DATE_TOKEN,
    exchange_code: str | None = None,
    is_crsp_portfolio_1926: bool = False,
    listing_epoch_id: int = 1,
    legacy_asset_id: int | None = None,
) -> AssetDescriptor:
    """Canonical equity descriptor factory (identical across merge & full-dataset auditor)."""
    if isinstance(market, MarketId):
        mkt = market
    else:
        m_s = str(market).strip().upper()
        if m_s in ("US", "US_EQ"):
            mkt = MarketId.US_EQ
        elif m_s in ("CN", "CN_A"):
            mkt = MarketId.CN_A
        else:
            raise ValueError(f"unsupported equity market {market!r}")
    sym = _validate_component(canonical_symbol, "canonical_symbol")
    if mkt == MarketId.US_EQ:
        itype = (
            InstrumentType.CRSP_PORTFOLIO_1926
            if is_crsp_portfolio_1926
            else InstrumentType.SINGLE_STOCK_US
        )
        exch = exchange_code or ("KF" if is_crsp_portfolio_1926 else "US_MODERN")
    else:
        itype = InstrumentType.SINGLE_STOCK_CN
        if exchange_code is not None:
            exch = exchange_code
        elif sym.endswith(".SH"):
            exch = "SSE"
        elif sym.endswith(".SZ"):
            exch = "SZSE"
        elif sym.endswith(".BJ"):
            exch = "BSE"
        else:
            exch = "CN_MODERN"
    return build_canonical_asset_descriptor(
        market_id=mkt,
        instrument_type=itype,
        canonical_symbol=sym,
        exchange_code=exch,
        listing_date_iso=listing_date_iso,
        listing_epoch_id=listing_epoch_id,
        legacy_asset_id=legacy_asset_id,
    )


def resolve_v11_spot_symbols(
    *,
    v11_crypto_daily_path: Path | str | None = None,
    v11_manifest_path: Path | str | None = None,
) -> tuple[frozenset[str], Path | None]:
    """Single canonical V11 spot symbol resolver shared by loader & collision audit (5A-P0-2).

    Prefers the real V11 daily parquet (explicit or sibling next to `CRYPTO_MANIFEST.json`);
    falls back to `CRYPTO_MANIFEST.json["symbol_coverage"]` ONLY when no V11 parquet exists.
    Returns `(spot_symbols, resolved_parquet_path)`.
    """
    v11_candidates: list[Path] = []
    if v11_crypto_daily_path is not None:
        v11_candidates.append(Path(v11_crypto_daily_path))
    if v11_manifest_path is not None:
        mp = Path(v11_manifest_path)
        v11_candidates.append(
            mp.parent / "CRYPTO" / "precios_multiresolucion" / "1d" / "all_days.parquet"
        )
        v11_candidates.append(mp.parent / "v11_crypto_daily_pre2024.parquet")
    for vp in v11_candidates:
        if vp.is_file():
            import pyarrow.parquet as pq

            col_s = pq.read_table(vp, columns=["symbol"])["symbol"]
            syms = frozenset(str(s).strip().upper() for s in col_s.to_pylist() if s)
            return syms, vp
    if v11_manifest_path is not None:
        mp = Path(v11_manifest_path)
        if mp.is_file():
            v11_man = json.loads(
                mp.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
            )
            syms = frozenset(
                str(s).strip().upper() for s in (v11_man.get("symbol_coverage") or {}).keys() if s
            )
            return syms, None
    return frozenset(), None


def discover_binance_um_perp_only_symbols(
    crypto_symbols: Iterable[str],
    *,
    binance_vision_dir: Path | str | None = None,
    v11_manifest_path: Path | str | None = None,
    v11_crypto_daily_path: Path | str | None = None,
    fail_if_no_sources: bool = False,
) -> frozenset[str]:
    """Identify UM-perpetual-only crypto symbols canonically across hourly/daily/V11 sources.

    Shared single source of truth for `asset_uid.audit_v14_century_crypto_collisions` and
    `crypto_unified_v14.load_unified_crypto_panel` (5A-P0-2):
      - Scans BOTH `spot_klines_1h_pre2024.parquet` AND `spot_klines_1d_pre2024.parquet`
        (plus `v11_crypto_daily_path` parquet & `v11_manifest_path` JSON) for spot history.
      - Scans BOTH `um_klines_1h_pre2024.parquet` AND `um_klines_1d_pre2024.parquet` for UM perp.
      - Resolves `1000*` UM-perp aliases (`1000PEPEUSDT -> PEPEUSDT`) against discovered spot so
        spot-backed `1000*` aliases are NEVER misclassified as UM-perp-only.
      - Fails closed with `FileNotFoundError` when `fail_if_no_sources=True` and no Binance
        spot/UM parquet exists under `binance_vision_dir`.
    """
    cand = {str(s).strip().upper() for s in crypto_symbols if str(s).strip()}
    if not cand:
        return frozenset()
    if binance_vision_dir is None:
        if fail_if_no_sources:
            raise FileNotFoundError(
                "binance_vision_dir is None; cannot classify CRYPTO_PERP vs CRYPTO_SPOT (5A-P0-2)"
            )
        return frozenset()
    bv = Path(binance_vision_dir)
    if not bv.is_dir():
        if fail_if_no_sources:
            raise FileNotFoundError(
                f"binance_vision_dir does not exist: {bv}; "
                "refusing silent CRYPTO_SPOT fallback (5A-P0-2)"
            )
        return frozenset()
    derived = bv / "derived" if (bv / "derived").is_dir() else bv
    spot_files = [
        p
        for p in (
            derived / "spot_klines_1h_pre2024.parquet",
            derived / "spot_klines_1d_pre2024.parquet",
        )
        if p.is_file()
    ]
    um_files = [
        p
        for p in (
            derived / "um_klines_1h_pre2024.parquet",
            derived / "um_klines_1d_pre2024.parquet",
        )
        if p.is_file()
    ]
    if not spot_files or not um_files:
        if fail_if_no_sources:
            raise FileNotFoundError(
                f"incomplete Binance spot/UM kline parquets under {derived} "
                f"(spot_files={len(spot_files)}, um_files={len(um_files)}); "
                "refusing silent CRYPTO_SPOT fallback (5A-P0-2)"
            )
        return frozenset()

    import pyarrow.parquet as pq

    spot_syms: set[str] = set()
    for sp in spot_files:
        spot_syms.update(
            str(s).strip().upper()
            for s in pq.read_table(sp, columns=["symbol"])["symbol"].to_pylist()
            if s
        )
    um_syms: set[str] = set()
    for up in um_files:
        um_syms.update(
            str(s).strip().upper()
            for s in pq.read_table(up, columns=["symbol"])["symbol"].to_pylist()
            if s
        )
    # 5A-P0-2: Authoritative V11 spot discovery shared identically by loader & collision audit!
    v11_syms, _ = resolve_v11_spot_symbols(
        v11_crypto_daily_path=v11_crypto_daily_path,
        v11_manifest_path=v11_manifest_path,
    )
    all_spot = spot_syms | v11_syms
    perp_only: set[str] = set()
    for s in cand & um_syms:
        if s in all_spot:
            continue
        if s.startswith("1000") and s[4:] in all_spot:
            continue
        perp_only.add(s)
    return frozenset(perp_only)


def compute_asset_uid_from_descriptor(
    market_id: MarketId | int,
    exchange_code: str,
    canonical_symbol: str,
    listing_date_iso: str,
    instrument_type: InstrumentType | int,
    *,
    listing_epoch_id: int = 1,
) -> int:
    """Compute canonical `asset_uid` from normalized 5-tuple + listing_epoch_id."""
    desc = build_canonical_asset_descriptor(
        market_id=market_id,
        instrument_type=instrument_type,
        canonical_symbol=canonical_symbol,
        exchange_code=exchange_code,
        listing_date_iso=listing_date_iso,
        listing_epoch_id=listing_epoch_id,
    )
    return desc.asset_uid


@dataclass(frozen=True, slots=True)
class AssetIdentityRecord:
    """Registered immutable identity entry inside AssetRegistryV15."""

    asset_uid: int
    preimage: bytes
    descriptor: AssetDescriptor


class AssetRegistryV15:
    """Global anti-collision registry mapping canonical descriptors <-> 62-bit asset_uid.

    Detects and rejects any hash collision between distinct preimages, supports
    ticker reuse (new issuer increments `listing_epoch_id` -> new `asset_uid` ->
    cold-start `0.0` memory) vs corporate relisting (same issuer preserves `asset_uid`).
    """

    def __init__(self) -> None:
        self._by_uid: dict[int, AssetIdentityRecord] = {}
        self._by_preimage: dict[bytes, AssetIdentityRecord] = {}

    def __len__(self) -> int:
        return len(self._by_uid)

    def register(self, descriptor: AssetDescriptor) -> AssetIdentityRecord:
        pre = descriptor.preimage
        existing_pre = self._by_preimage.get(pre)
        if existing_pre is not None:
            return existing_pre
        uid = descriptor.asset_uid
        existing_uid = self._by_uid.get(uid)
        if existing_uid is not None and existing_uid.preimage != pre:
            raise AssetUidCollisionError(
                f"62-bit asset_uid collision at {uid:#018x}: "
                f"{existing_uid.descriptor} vs {descriptor}"
            )
        rec = AssetIdentityRecord(asset_uid=uid, preimage=pre, descriptor=descriptor)
        self._by_uid[uid] = rec
        self._by_preimage[pre] = rec
        return rec

    def register_ticker_reuse_new_issuer(
        self,
        previous: AssetDescriptor,
        *,
        new_listing_date_iso: str,
        new_exchange_code: str | None = None,
    ) -> AssetIdentityRecord:
        """Mint a fresh `asset_uid` with incremented `listing_epoch_id` for a recycled ticker."""
        next_desc = AssetDescriptor(
            market_id=previous.market_id,
            exchange_code=(
                previous.exchange_code if new_exchange_code is None else new_exchange_code
            ),
            canonical_symbol=previous.canonical_symbol,
            listing_date_iso=new_listing_date_iso,
            instrument_type=previous.instrument_type,
            listing_epoch_id=previous.listing_epoch_id + 1,
        )
        return self.register(next_desc)

    def get(self, asset_uid: int) -> AssetIdentityRecord:
        return self._by_uid[asset_uid]

    def has_uid(self, asset_uid: int) -> bool:
        return asset_uid in self._by_uid

    def all_uids(self) -> set[int]:
        return set(self._by_uid.keys())

    def all_records(self) -> tuple[AssetIdentityRecord, ...]:
        return tuple(self._by_uid[k] for k in sorted(self._by_uid))

    def to_records_payload(self) -> list[dict[str, Any]]:
        """Serialize all registered descriptors, preimages, and UIDs deterministically."""
        rows: list[dict[str, Any]] = []
        for rec in self.all_records():
            d = rec.descriptor
            rows.append(
                {
                    "asset_uid": int(rec.asset_uid),
                    "asset_uid_hex": f"{rec.asset_uid:#018x}",
                    "preimage_hex": rec.preimage.hex(),
                    "permanent_sec_key": d.permanent_sec_key,
                    "market_id": int(d.market_id),
                    "instrument_type": int(d.instrument_type),
                    "exchange_code": d.exchange_code,
                    "canonical_symbol": d.canonical_symbol,
                    "listing_date_iso": d.listing_date_iso,
                    "listing_epoch_id": int(d.listing_epoch_id),
                    "legacy_asset_id": d.legacy_asset_id,
                }
            )
        return rows

    def save_json(self, path: Path | str) -> Path:
        """Persist canonical descriptor registry to JSON atomically (O_EXCL|O_NOFOLLOW)."""
        out_p = Path(path)
        if out_p.is_symlink():
            raise PermissionError(f"Refusing to overwrite symlink destination: {out_p}")
        payload = {
            "schema_version": "v15.asset_descriptor_registry.1",
            "n_records": len(self._by_uid),
            "records": self.to_records_payload(),
        }
        data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
        expected_sha = hashlib.sha256(data).hexdigest()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(f".{out_p.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(tmp, flags, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if _sha256_path(tmp) != expected_sha:
                raise OSError(f"Pre-replace SHA-256 verification failed for {tmp}")
            if out_p.is_symlink():
                raise PermissionError(f"Refusing to overwrite symlink destination: {out_p}")
            os.replace(tmp, out_p)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        _fsync_dir_best_effort(out_p.parent)
        return out_p

    @classmethod
    def load_json(cls, path: Path | str) -> AssetRegistryV15:
        """Load persisted descriptor registry and re-verify every preimage & UID byte-for-byte."""
        raw = json.loads(
            Path(path).read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        reg = cls()
        for row in raw.get("records", []):
            desc = build_canonical_asset_descriptor(
                market_id=int(row["market_id"]),
                instrument_type=int(row["instrument_type"]),
                canonical_symbol=str(row["canonical_symbol"]),
                exchange_code=str(row["exchange_code"]),
                listing_date_iso=str(row["listing_date_iso"]),
                listing_epoch_id=int(row["listing_epoch_id"]),
                legacy_asset_id=row.get("legacy_asset_id"),
            )
            rec = reg.register(desc)
            if rec.asset_uid != int(row["asset_uid"]) or rec.preimage.hex() != row["preimage_hex"]:
                raise AssetUidCollisionError(
                    f"persisted registry mismatch for {desc.permanent_sec_key}: "
                    f"stored uid={row['asset_uid_hex']} != recomputed {rec.asset_uid:#018x}"
                )
        return reg

    def assert_shared_identity_match(self, other: AssetRegistryV15) -> int:
        """Assert byte-for-byte preimage & UID identity across all shared instruments (9A-P1-3).

        Keys by 4-tuple `(market_id, instrument_type, canonical_symbol, listing_epoch_id)` so
        recycled tickers across epochs AND coexisting `CRYPTO_SPOT` + `CRYPTO_PERP` instruments
        never collide, mask each other, or depend on registration order.
        """
        mine_by_key: dict[tuple[int, int, str, int], AssetIdentityRecord] = {
            (
                int(r.descriptor.market_id),
                int(r.descriptor.instrument_type),
                r.descriptor.canonical_symbol,
                int(r.descriptor.listing_epoch_id),
            ): r
            for r in self._by_uid.values()
        }
        other_by_key: dict[tuple[int, int, str, int], AssetIdentityRecord] = {
            (
                int(r.descriptor.market_id),
                int(r.descriptor.instrument_type),
                r.descriptor.canonical_symbol,
                int(r.descriptor.listing_epoch_id),
            ): r
            for r in other._by_uid.values()
        }
        shared_keys = sorted(set(mine_by_key) & set(other_by_key))
        for key in shared_keys:
            r1 = mine_by_key[key]
            r2 = other_by_key[key]
            if r1.preimage != r2.preimage or r1.asset_uid != r2.asset_uid:
                raise AssetUidCollisionError(
                    f"cross-producer identity split for {key}: "
                    f"({r1.descriptor.permanent_sec_key}, {r1.asset_uid:#018x}) != "
                    f"({r2.descriptor.permanent_sec_key}, {r2.asset_uid:#018x})"
                )
        return len(shared_keys)


@dataclass(frozen=True, slots=True)
class CollisionAuditReport:
    """Summary of legacy integer asset_id collisions resolved into canonical asset_uids."""

    n_century_assets: int
    n_crypto_assets: int
    n_legacy_id_collisions: int
    collided_legacy_ids: tuple[int, ...]
    n_v15_uid_collisions: int
    century_uid_map: Mapping[int, int]
    crypto_uid_map: Mapping[int, int]
    sample_resolutions: Mapping[int, tuple[int, int]]


def resolve_v14_asset_id_collisions(
    century_assets: Iterable[tuple[int, str, str, InstrumentType]],
    crypto_assets: Iterable[tuple[int, str, str, InstrumentType]],
    *,
    market_century: MarketId = MarketId.US_EQ,
    market_crypto: MarketId = MarketId.CRYPTO_24X7,
) -> CollisionAuditReport:
    """Resolve legacy integer asset_id overlaps into collision-free 62-bit V15 asset_uids.

    Each element of `century_assets` and `crypto_assets` is a 4-tuple:
        `(legacy_asset_id, canonical_symbol, listing_date_iso, instrument_type)`.
    """
    reg = AssetRegistryV15()
    cen_map: dict[int, int] = {}
    cry_map: dict[int, int] = {}

    for legacy_id, sym, list_date, itype in century_assets:
        exch = "KF" if itype == InstrumentType.CRSP_PORTFOLIO_1926 else "US_HIST"
        desc = AssetDescriptor(
            market_id=market_century,
            exchange_code=exch,
            canonical_symbol=sym,
            listing_date_iso=list_date,
            instrument_type=itype,
            listing_epoch_id=1,
            legacy_asset_id=int(legacy_id),
        )
        rec = reg.register(desc)
        cen_map[int(legacy_id)] = rec.asset_uid

    for legacy_id, sym, list_date, itype in crypto_assets:
        desc = AssetDescriptor(
            market_id=market_crypto,
            exchange_code="BINANCE",
            canonical_symbol=sym,
            listing_date_iso=list_date,
            instrument_type=itype,
            listing_epoch_id=1,
            legacy_asset_id=int(legacy_id),
        )
        rec = reg.register(desc)
        cry_map[int(legacy_id)] = rec.asset_uid

    collided_legacy = tuple(sorted(set(cen_map) & set(cry_map)))
    uid_overlap = set(cen_map.values()) & set(cry_map.values())
    samples = {lid: (cen_map[lid], cry_map[lid]) for lid in collided_legacy[:10]}
    if 15400 in cen_map and 15400 in cry_map:
        samples[15400] = (cen_map[15400], cry_map[15400])

    return CollisionAuditReport(
        n_century_assets=len(cen_map),
        n_crypto_assets=len(cry_map),
        n_legacy_id_collisions=len(collided_legacy),
        collided_legacy_ids=collided_legacy,
        n_v15_uid_collisions=len(uid_overlap),
        century_uid_map=cen_map,
        crypto_uid_map=cry_map,
        sample_resolutions=samples,
    )


def extract_canonical_crypto_listing_dates_from_store(
    data_root: Path | str,
    *,
    crypto_store_dir: Path | str | None = None,
    crypto_tickers_path: Path | str | None = None,
) -> dict[str, str]:
    """Read-only scan of canonical 24x7 `store/CRYPTO/modern` for market-independent UTC dates.

    Returns `{SYMBOL_UPPER: "YYYY-MM-DD"}` from the 24x7 UTC crypto calendar (NEVER influenced
    by US or CN equity holidays like Thanksgiving or National Day — P0-1). Returns `{}` if no
    canonical 24x7 crypto store is present under `data_root`.
    """
    root = Path(data_root)
    c_store = (
        Path(crypto_store_dir)
        if crypto_store_dir is not None
        else root / "store" / "CRYPTO" / "modern"
    )
    c_tks_p = (
        Path(crypto_tickers_path)
        if crypto_tickers_path is not None
        else root / "grid" / "CRYPTO" / "tickers.json"
    )
    man_p = c_store / "manifest.json"
    if not (man_p.is_file() and c_tks_p.is_file()):
        return {}
    cry_tickers: list[str] = json.loads(
        c_tks_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    man = json.loads(man_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    sessions = np.asarray(man.get("sessions") or [], dtype=np.int64).reshape(-1, 4)
    if sessions.size == 0 or not cry_tickers:
        return {}
    first_day: dict[int, int] = {}
    n_c = len(cry_tickers)
    for cid, cmeta in enumerate(man.get("chunks") or []):
        aid_p = c_store / cmeta["dir"] / "asset_ids.npy"
        if not aid_p.is_file():
            continue
        raw_aids = np.load(aid_p, mmap_mode="r")
        if raw_aids.ndim == 2 and raw_aids.shape[1] == 0:
            # SessionStore zero-column support=[] compression: all rows have asset_id == 0
            aids = np.zeros(int(raw_aids.shape[0]), dtype=np.int64)
        else:
            aids = raw_aids.reshape(-1)
        s_idx = np.flatnonzero(sessions[:, 0] == cid)
        if s_idx.size == 0 or aids.size == 0:
            continue
        s_ends = sessions[s_idx, 2]
        s_days = sessions[s_idx, 3]
        uniq_a, first_pos = np.unique(aids, return_index=True)
        sess_pos = np.searchsorted(s_ends, first_pos, side="right")
        for aid_v, sp in zip(uniq_a.tolist(), sess_pos.tolist(), strict=True):
            if 0 <= aid_v < n_c and aid_v not in first_day:
                first_day[aid_v] = int(s_days[sp])
    epoch0 = dt.date(1970, 1, 1)
    return {
        str(cry_tickers[idx]).strip().upper(): (epoch0 + dt.timedelta(days=day_i)).isoformat()
        for idx, day_i in first_day.items()
    }


def _reconstruct_audit_chunk_col_1d(
    cdir: Path,
    cmeta: Mapping[str, Any],
    chunk_sessions: np.ndarray,
    key: str,
    dtype: Any,
) -> np.ndarray | None:
    """Reconstruct 1D per-row chunk column supporting `dedup_broadcast` & zero-support layouts.

    6A-P0-1 fail-closed: raises `ValueError` / `FileNotFoundError` whenever a declared key's
    data file or `__bcast.npy` sidecar is missing or shorter than `chunk_sessions`!
    """
    keys = cmeta.get("keys") or {}
    if key not in keys:
        return None
    km = keys[key] or {}
    n_rows = int(cmeta.get("n_rows", 0))
    if n_rows == 0:
        return np.zeros(0, dtype=dtype)
    sup = km.get("support")
    if isinstance(sup, list) and len(sup) == 0:
        return np.zeros(n_rows, dtype=dtype)
    bcast_cols = km.get("broadcast_cols") or []
    if len(bcast_cols) > 0:
        bc_p = cdir / f"{key}__bcast.npy"
        if not bc_p.is_file():
            raise FileNotFoundError(
                f"missing declared broadcast sidecar {bc_p} (6A-P0-1 fail-closed)"
            )
        bc_raw = np.load(bc_p, mmap_mode="r")
        if bc_raw.ndim not in (1, 2) or (bc_raw.ndim == 2 and int(bc_raw.shape[1]) != 1):
            raise ValueError(
                f"broadcast sidecar {bc_p} shape={bc_raw.shape} must be (n_sessions,) or "
                "(n_sessions, 1) (6A-P0-1 fail-closed)"
            )
        if int(bc_raw.shape[0]) != int(chunk_sessions.shape[0]):
            raise ValueError(
                f"broadcast sidecar {bc_p} len={bc_raw.shape[0]} != chunk sessions "
                f"{chunk_sessions.shape[0]} (6A-P0-1 fail-closed)"
            )
        bc = np.asarray(bc_raw).reshape(-1)
        out = np.zeros(n_rows, dtype=dtype)
        for si in range(int(chunk_sessions.shape[0])):
            lo_s = int(chunk_sessions[si, 1])
            hi_s = int(chunk_sessions[si, 2])
            out[lo_s:hi_s] = bc[si]
        return out
    arr_p = cdir / f"{key}.npy"
    if not arr_p.is_file():
        raise FileNotFoundError(f"missing declared chunk column {arr_p} (6A-P0-1 fail-closed)")
    raw = np.load(arr_p, mmap_mode="r")
    if raw.ndim == 2 and raw.shape[1] == 0:
        return np.zeros(n_rows, dtype=dtype)
    return np.asarray(raw, dtype=dtype).reshape(n_rows)


def audit_v14_century_crypto_collisions(
    dataset_root: Path | str,
    *,
    market: str = "US",
    binance_vision_dir: Path | str | None = None,
    v11_manifest_path: Path | str | None = None,
    v11_crypto_daily_path: Path | str | None = None,
    allow_missing_binance_sources: bool = False,
    allow_uncertified_legacy_layout: bool = False,
) -> CollisionAuditReport:
    """Read-only audit resolving ALL real US/century vs US/modern crypto asset_id collisions.

    NEVER mutates `dataset_root`. Reads manifests, `grid/{market}/tickers.json`,
    and memory-mapped `asset_ids.npy`/`is_crypto.npy` (including `dedup_broadcast`
    `__bcast.npy` layouts and shifted `crypto_id_offset` remaps) to verify exact
    331 -> 0 collision resolution on disk. Fails closed (`ValueError`) if crypto rows
    exist without certified `dense_grid_slots_aligned` or `crypto_id_offset` metadata
    unless `allow_uncertified_legacy_layout=True` is explicitly requested.
    """
    if not isinstance(allow_missing_binance_sources, bool):
        raise TypeError(
            f"allow_missing_binance_sources must be bool, got "
            f"{type(allow_missing_binance_sources).__name__} "
            f"({allow_missing_binance_sources!r}) (10A-P1-5)"
        )
    if not isinstance(allow_uncertified_legacy_layout, bool):
        raise TypeError(
            f"allow_uncertified_legacy_layout must be bool, got "
            f"{type(allow_uncertified_legacy_layout).__name__} "
            f"({allow_uncertified_legacy_layout!r})"
        )
    root = Path(dataset_root)
    mkt = str(market).strip().upper()
    cen_dir = root / "store" / mkt / "century"
    mod_dir = root / "store" / mkt / "modern"
    tickers: list[str] = json.loads(
        (root / "grid" / mkt / "tickers.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    man_cen: dict[str, Any] = json.loads(
        (cen_dir / "manifest.json").read_text("utf-8"), parse_constant=_reject_json_constant
    )
    man_mod: dict[str, Any] = json.loads(
        (mod_dir / "manifest.json").read_text("utf-8"), parse_constant=_reject_json_constant
    )

    # Auto-discover sibling binance_vision & v11 manifest read-only for exact CRYPTO_PERP typing
    bv_dir = (
        Path(binance_vision_dir)
        if binance_vision_dir is not None
        else root.parent / "external_v13" / "binance_vision"
    )
    v11_mp = (
        Path(v11_manifest_path)
        if v11_manifest_path is not None
        else root.parent / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO_MANIFEST.json"
    )

    # 6A-P0-1: Require certified dense alignment WITH explicit non-bool counts (so
    # `dense_crypto_floor` is ALWAYS enforced on non-CRYPTO markets!) OR valid shifted remap
    # BEFORE indexing `tickers`. Explicit `dense_grid_slots_aligned=False` is NEVER overridden!
    mod_sm = (man_mod.get("meta") or {}).get("splits_meta") or {}
    shifted_remap: tuple[int, int, int] | None = None
    dense_crypto_floor: int | None = None
    dense_raw = mod_sm.get("dense_grid_slots_aligned")
    # 11A P1-1: Reject ANY present dense_grid_slots_aligned that is not literal True
    # (e.g. False, "false", 0, None) so corrupt non-bool flags NEVER certify dense layout!
    dense_explicit_false = "dense_grid_slots_aligned" in mod_sm and dense_raw is not True
    layout_certified = (mkt == "CRYPTO") and (not dense_explicit_false)
    if (
        "n_equity_tickers" in mod_sm
        and "n_crypto_tickers" in mod_sm
        and "crypto_id_offset" in mod_sm
    ):
        raw_eq = mod_sm["n_equity_tickers"]
        raw_cry = mod_sm["n_crypto_tickers"]
        raw_off = mod_sm["crypto_id_offset"]
        valid_int_counts = (
            isinstance(raw_eq, int)
            and not isinstance(raw_eq, bool)
            and isinstance(raw_cry, int)
            and not isinstance(raw_cry, bool)
            and isinstance(raw_off, int)
            and not isinstance(raw_off, bool)
        )
        if not valid_int_counts:
            layout_certified = False
        else:
            n_eq_m, n_cry_m, off_m = int(raw_eq), int(raw_cry), int(raw_off)
            if (
                n_eq_m >= 0
                and n_cry_m > 0
                and off_m > n_eq_m
                and (n_eq_m + n_cry_m) == len(tickers)
            ):
                shifted_remap = (n_eq_m, n_cry_m, off_m)
                layout_certified = True
            elif (
                (not dense_explicit_false)
                and n_eq_m >= 0
                and n_cry_m >= 0
                and off_m == n_eq_m
                and (n_eq_m + n_cry_m) == len(tickers)
            ):
                dense_crypto_floor = off_m
                layout_certified = True
            else:
                layout_certified = False

    def _resolve_crypto_ticker(aid: int) -> str:
        if shifted_remap is not None:
            n_eq_r, n_cry_r, off_r = shifted_remap
            if off_r <= aid < off_r + n_cry_r:
                return str(tickers[n_eq_r + (aid - off_r)])
            raise ValueError(
                f"audit_v14_century_crypto_collisions: shifted crypto asset_id={aid} outside "
                f"declared [{off_r}, {off_r + n_cry_r}) (6A-P0-1)"
            )
        if not layout_certified and allow_uncertified_legacy_layout is not True:
            raise ValueError(
                f"audit_v14_century_crypto_collisions({mkt}): modern store contains crypto rows "
                "without certified `dense_grid_slots_aligned=True` or `crypto_id_offset` remap "
                "metadata; refusing ambiguous raw asset_id -> ticker lookup (6A-P0-1)"
            )
        if dense_crypto_floor is not None and aid < dense_crypto_floor:
            raise ValueError(
                f"audit_v14_century_crypto_collisions({mkt}): crypto asset_id={aid} lies inside "
                f"equity prefix [0, {dense_crypto_floor}) under dense certificate (6A-P0-1)"
            )
        if 0 <= aid < len(tickers):
            return str(tickers[aid])
        raise ValueError(
            f"audit_v14_century_crypto_collisions({mkt}): crypto asset_id={aid} out of bounds "
            f"for {len(tickers)} grid tickers; refusing synthetic CRYPTO_{aid} fallback (6A-P0-1)"
        )

    epoch0 = dt.date(1970, 1, 1)
    # Track first appearance day_int per unique asset_id in century store (vectorized)
    cen_first_day: dict[int, int] = {}
    cen_sessions = np.asarray(man_cen["sessions"], dtype=np.int64).reshape(-1, 4)
    for cid, cmeta in enumerate(man_cen["chunks"]):
        s_idx = np.flatnonzero(cen_sessions[:, 0] == cid)
        if s_idx.size == 0:
            continue
        ch_sess = cen_sessions[s_idx]
        n_rows_cen = int(cmeta.get("n_rows", 0))
        if n_rows_cen == 0:
            continue
        aids = _reconstruct_audit_chunk_col_1d(
            cen_dir / cmeta["dir"], cmeta, ch_sess, "asset_ids", np.int64
        )
        if aids is None or aids.size != n_rows_cen:
            raise ValueError(
                f"audit_v14_century_crypto_collisions({mkt}): non-empty century chunk "
                f"{cen_dir / cmeta['dir']} (n_rows={n_rows_cen}) missing/mismatched asset_ids "
                "(6A-P0-1)"
            )
        s_ends = ch_sess[:, 2]
        s_days = ch_sess[:, 3]
        uniq_a, first_pos = np.unique(aids, return_index=True)
        sess_pos = np.searchsorted(s_ends, first_pos, side="right")
        for aid_v, sp in zip(uniq_a.tolist(), sess_pos.tolist(), strict=True):
            if aid_v not in cen_first_day:
                cen_first_day[aid_v] = int(s_days[sp])

    # Track first appearance day_int per crypto asset_id in modern store (vectorized, bcast-aware!)
    cry_first_day: dict[int, int] = {}
    mod_sessions = np.asarray(man_mod["sessions"], dtype=np.int64).reshape(-1, 4)
    for cid, cmeta in enumerate(man_mod["chunks"]):
        s_idx = np.flatnonzero(mod_sessions[:, 0] == cid)
        if s_idx.size == 0:
            continue
        ch_sess = mod_sessions[s_idx]
        cdir = mod_dir / cmeta["dir"]
        ic_flat = _reconstruct_audit_chunk_col_1d(cdir, cmeta, ch_sess, "is_crypto", np.bool_)
        if ic_flat is None or ic_flat.size == 0 or not bool(ic_flat.any()):
            continue
        aids = _reconstruct_audit_chunk_col_1d(cdir, cmeta, ch_sess, "asset_ids", np.int64)
        if aids is None or aids.size != ic_flat.size:
            raise ValueError(
                f"audit_v14_century_crypto_collisions({mkt}): chunk {cdir} contains crypto rows "
                f"({int(ic_flat.sum())}) but asset_ids is missing or mismatched "
                f"(size={None if aids is None else aids.size} != {ic_flat.size}) (6A-P0-1)"
            )
        s_ends = ch_sess[:, 2]
        s_days = ch_sess[:, 3]
        c_rows = np.flatnonzero(ic_flat)
        uniq_a, first_in_c = np.unique(aids[c_rows], return_index=True)
        first_pos = c_rows[first_in_c]
        sess_pos = np.searchsorted(s_ends, first_pos, side="right")
        for aid_v, sp in zip(uniq_a.tolist(), sess_pos.tolist(), strict=True):
            if aid_v not in cry_first_day:
                cry_first_day[aid_v] = int(s_days[sp])

    # 1962-01-01 marks individual stock inclusion in century_tape_v13.py; earlier IDs are KF stratum
    day_1962 = (dt.date(1962, 1, 1) - epoch0).days
    cen_tuples: list[tuple[int, str, str, InstrumentType]] = []
    for aid, first_d in sorted(cen_first_day.items()):
        d_iso = (epoch0 + dt.timedelta(days=first_d)).isoformat()
        if first_d < day_1962:
            sym = f"KF_PORT_{aid}"
            itype = InstrumentType.CRSP_PORTFOLIO_1926
        else:
            sym = f"HIST_{aid}"
            itype = (
                InstrumentType.SINGLE_STOCK_US if mkt == "US" else InstrumentType.SINGLE_STOCK_CN
            )
        cen_tuples.append((aid, sym, d_iso, itype))

    cry_syms = [_resolve_crypto_ticker(aid) for aid in sorted(cry_first_day)]
    v11_daily_p: Path | None = (
        Path(v11_crypto_daily_path) if v11_crypto_daily_path is not None else None
    )
    # 5A-P0-2: Forward v11_manifest_path & v11_crypto_daily_path unconditionally to shared
    # resolve_v11_spot_symbols so sibling v11_crypto_daily_pre2024.parquet is discovered even
    # when explicit daily parquet AND manifest JSON are both absent (100% merger parity!).
    perp_only = discover_binance_um_perp_only_symbols(
        cry_syms,
        binance_vision_dir=bv_dir,
        v11_manifest_path=v11_mp,
        v11_crypto_daily_path=v11_daily_p,
        fail_if_no_sources=bool(cry_syms and not allow_missing_binance_sources),
    )
    canonical_cry_dates = extract_canonical_crypto_listing_dates_from_store(root)
    cry_tuples: list[tuple[int, str, str, InstrumentType]] = []
    for aid, first_d in sorted(cry_first_day.items()):
        sym = _resolve_crypto_ticker(aid)
        sym_u = str(sym).strip().upper()
        # P0-1: Prefer canonical 24x7 CRYPTO store date (market-independent UTC calendar!)
        d_iso = canonical_cry_dates.get(
            sym_u,
            (epoch0 + dt.timedelta(days=first_d)).isoformat()
            if mkt == "CRYPTO"
            else UNKNOWN_LISTING_DATE_TOKEN,
        )
        itype = InstrumentType.CRYPTO_PERP if sym_u in perp_only else InstrumentType.CRYPTO_SPOT
        cry_tuples.append((aid, sym, d_iso, itype))

    return resolve_v14_asset_id_collisions(
        cen_tuples,
        cry_tuples,
        market_century=MarketId.US_EQ if mkt == "US" else MarketId.CN_A,
        market_crypto=MarketId.CRYPTO_24X7,
    )

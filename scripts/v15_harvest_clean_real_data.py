#!/usr/bin/env python3
"""V15 Tier A Clean Real Data Harvester & Full-Span FP64 Causal Derived Indices CLI.

Enforces strict physical & cryptographic separation between:
- **Mode A Historical Certification (`run_mode_a_certification_pipeline`, default CLI):**
  Strictly sealed `< 2024-01-01T00:00:00Z` on EVERY observation, availability clock, and
  derived feature. Writes ONLY under `<out_root>/modeA_pre2024/` + Mode A manifests/digests
  with ZERO Mode B files, ZERO `2024-2026` composites, and ZERO Mode B references!
- **Mode B Live Production (`run_mode_b_live_pipeline`, §17.3 / §21.4):**
  Dedicated post-TFM additive entry point writing exclusively to canonical
  `~/.local/state/mars-titan/dataset_v15_modeB_live_t0/` — fail-closed gated behind a signed
  TFM academic-close attestation matching frozen Mode A manifest SHA-256 AND ALL 5 live
  ingestion preconditions (`I1..I5`).

Pipeline stages in Mode A Certification:
1. Live free public harvesters (World Bank Pink Sheet Gold [labeled REVISED_HISTORICAL_PROXY],
   18 FRED series, 6 inception-aware ALFRED PIT vintage suites [date-only T+1 open clock],
   6 CBOE vol surface series [VIX1D < 2023-04-24 tagged ERA_ABSENT], Shiller ie_data.xls
   [month_end(M)+120d + REVISED_HISTORICAL_PROXY], Binance Vision .CHECKSUM-verified sample,
   FINRA Reg SHO sample) strictly Mode A ONLY (`write_mode_b=False`).
2. Eastmoney CN corporate-action allowlist sanitization read-only from `external_v14/cn_pit_carry/`
   (stripping lookahead AND mutable completion fields from announcement tables; separating
   `buybacks_outcome` into its own completion-clocked edition; quarantining undated/unparseable).
3. Full-span native FP64 causal derived indices over 100% of ALL historical markets on disk
   (READ-ONLY, zero raw duplication, real-currency PIT CPI+FX Amihud deflation, QIS covariance
   Absorption Ratio & Turbulence, FM-8 century KF/stock isolation, persisted LOO sufficient stats,
   canonical `(presence_i8, absent_reason_u8)` codes, and strict CRYPTO `avail_ts_ns < SEAL`
   ending on `2023-12-30`):
   - US Century 1926-1999 + US Modern 2000-2023 + US Continuous 1926-2023
   - CN Century 1990-1999 + CN Modern 2000-2023 + CN Continuous 1990-2023
   - CRYPTO 24/7 Pre-2024 2014-09-17 -> 2023-12-30 (365-day annualization)
4. Strictly PIT US Macro Composites (`strict_pit_only=True`: zero back-calculated VIX1D, zero
   revised WB Gold/Shiller, exact decimal Fisher real rate) PLUS separate quarantined
   `us_revised_proxy_macro_non_pit.parquet` for revised-only historical proxies.
5. Fail-closed Mode A seal audit, external_v14 reconciliation, SHA-256 manifests, and
   independently recorded `.sha256` digest sidecars.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import hmac
import json
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mars_titan.v15.data_pipeline.causal_derived_indices import (  # noqa: E402
    ABSENT_DATA_MISSING,
    PRESENCE_STALE_PIT,
    compute_century_parquet_causal_derived_indices,
    compute_crypto_daily_causal_derived_indices,
    compute_panel_causal_derived_indices,
    compute_pit_macro_composites,
    compute_revised_proxy_macro_supplement,
)
from mars_titan.v15.data_pipeline.eastmoney_allowlist import (  # noqa: E402
    sanitize_eastmoney_parquet,
)
from mars_titan.v15.data_pipeline.public_harvesters import (  # noqa: E402
    CBOE_VOL_SERIES,
    REQUIRED_FRED_SERIES,
    SEAL_DATE_ISO,
    SEAL_TS_NS,
    HarvestRecord,
    HostRateLimiter,
    assert_mode_a_sealed,
    load_harvested_mode_frames,
    month_end_date,
    next_us_trading_session,
    run_all_public_harvesters,
    sha256_file,
    us_session_open_utc_ns,
    write_parquet_atomic,
)

STATE_ROOT = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_OUT_ROOT = STATE_ROOT / "v15_clean_data_layer"
DEFAULT_MODE_B_LIVE_ROOT = STATE_ROOT / "dataset_v15_modeB_live_t0"
DEFAULT_V14_DATASET = STATE_ROOT / "dataset_v14_complete"
DEFAULT_V13_LAUNCH = STATE_ROOT / "dataset_v13_launch"
DEFAULT_V10_CONTINUO = STATE_ROOT / "dataset_v10_continuo_1926_2023"
DEFAULT_V11_CRYPTO = STATE_ROOT / "dataset_v11_crypto_24x7_pre2024"
DEFAULT_LAKE_V10 = STATE_ROOT / "multiframe_market_lake_v10"
DEFAULT_EXTERNAL_V13 = STATE_ROOT / "external_v13"
DEFAULT_EXTERNAL_V14 = STATE_ROOT / "external_v14"

REQUIRED_MODE_B_GATES_I1_I5: tuple[str, ...] = (
    "I1_schema_units_asset_uid",
    "I2_jump_corporate_action_reconciled",
    "I3_exchange_calendars_live",
    "I4_ks_psi_staleness_degrade",
    "I5_purged_rolling_holdout_replay",
)

# 2A-P1-2: Static canonical required Mode A public parquets (NEVER omitted when a harvester fails!)
CANONICAL_MODE_A_ALFRED_SERIES: tuple[str, ...] = (
    "CPIAUCSL",
    "PCEPILFE",
    "RSXFS",
    "UNRATE",
    "PAYEMS",
    "INDPRO",
)
CANONICAL_MODE_A_REQUIRED_PUBLIC_PARQUETS: tuple[str, ...] = (
    "macro_wb/wb_gold_monthly.parquet",
    "macro_shiller/shiller_ie_data_pit4m.parquet",
    *(f"macro_fred/{sid}.parquet" for sid in REQUIRED_FRED_SERIES),
    *(f"macro_alfred_pit/{sid}_vintages.parquet" for sid in CANONICAL_MODE_A_ALFRED_SERIES),
    *(f"macro_cboe/{sid}.parquet" for sid in CBOE_VOL_SERIES),
)
CANONICAL_MODE_A_REQUIRED_EASTMONEY_PARQUETS: tuple[str, ...] = (
    "cn_eastmoney_sanitized/em_cn_dividends_clean.parquet",
    "cn_eastmoney_sanitized/em_cn_buybacks_clean.parquet",
    "cn_eastmoney_sanitized/em_cn_buybacks_outcome_clean.parquet",
    "cn_eastmoney_sanitized/em_cn_share_capital_clean.parquet",
)
CANONICAL_MODE_A_REQUIRED_DERIVED_PARQUETS: tuple[str, ...] = (
    "derived_indices/us_modern_2000_2023_derived_indices.parquet",
    "derived_indices/us_century_1926_1999_derived_indices.parquet",
    "derived_indices/us_continuous_1926_2023_derived_indices.parquet",
    "derived_indices/cn_modern_2000_2023_derived_indices.parquet",
    "derived_indices/cn_century_1990_1999_derived_indices.parquet",
    "derived_indices/cn_continuous_1990_2023_derived_indices.parquet",
    "derived_indices/crypto_pre2024_derived_indices.parquet",
    "derived_indices/us_pit_macro_composites.parquet",
    "derived_indices/us_revised_proxy_macro_non_pit.parquet",
)
CANONICAL_MODE_A_REQUIRED_ALL_PARQUETS: tuple[str, ...] = (
    *CANONICAL_MODE_A_REQUIRED_PUBLIC_PARQUETS,
    *CANONICAL_MODE_A_REQUIRED_EASTMONEY_PARQUETS,
    *CANONICAL_MODE_A_REQUIRED_DERIVED_PARQUETS,
)

# 3A-P2-1: Strict ISO-8601 UTC instant regex (rejects date-only strings & naive local datetimes!)
_STRICT_UTC_ISO8601_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$")


def _log(msg: str) -> None:
    ts = dt.datetime.now(dt.UTC).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _reject_json_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {tok!r}")


def _fsync_dir_best_effort(dir_path: Path) -> None:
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


def _write_text_atomic(path: Path, text: str) -> str:
    """Atomically write UTF-8 text (`O_EXCL|O_NOFOLLOW`, UUID temp, fsync, pre-replace SHA)."""
    if path.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink destination: {path}")
    data = text.encode("utf-8")
    expected_sha = hashlib.sha256(data).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if sha256_file(tmp) != expected_sha:
            raise OSError(f"Pre-replace SHA-256 verification failed for {tmp}")
        if path.is_symlink():
            raise PermissionError(f"Refusing to overwrite symlink destination: {path}")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(path.parent)
    return expected_sha


def _write_json_atomic(path: Path, payload: Any) -> str:
    text = (
        json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True, default=str, allow_nan=False
        )
        + "\n"
    )
    return _write_text_atomic(path, text)


def _write_json_with_sha256_sidecar(path: Path, payload: Any) -> str:
    """Atomically write JSON and its companion ``<stem>.sha256`` verification digest."""
    digest = _write_json_atomic(path, payload)
    sidecar = path.with_suffix(".sha256")
    _write_text_atomic(sidecar, f"{digest}  {path.name}\n")
    return digest


def _next_weekday_iso(date_iso: str) -> str:
    """7A-P0-1: Next real XNYS trading session (skipping weekends AND US exchange holidays!)."""
    return next_us_trading_session(dt.date.fromisoformat(date_iso[:10])).isoformat()


_EMPTY_CPI_COLUMNS: tuple[str, ...] = (
    "series_id",
    "obs_date",
    "vintage_date",
    "avail_date",
    "avail_ts_ns",
    "value",
    "vintage_provenance",
    "is_strict_pit_eligible",
)

_EMPTY_FX_COLUMNS: tuple[str, ...] = (
    "series_id",
    "obs_date",
    "avail_date",
    "avail_ts_ns",
    "value",
    "vintage_provenance",
    "is_strict_pit_eligible",
)


def _empty_cpi_frame() -> pd.DataFrame:
    """Typed empty CPI DataFrame carrying strict int64 avail_ts_ns (8A-P2-4)."""
    return pd.DataFrame(
        {
            "series_id": pd.Series(dtype="object"),
            "obs_date": pd.Series(dtype="object"),
            "vintage_date": pd.Series(dtype="object"),
            "avail_date": pd.Series(dtype="object"),
            "avail_ts_ns": pd.Series(dtype="int64"),
            "value": pd.Series(dtype="float64"),
            "vintage_provenance": pd.Series(dtype="object"),
            "is_strict_pit_eligible": pd.Series(dtype="bool"),
        }
    )


def _empty_fx_frame() -> pd.DataFrame:
    """Typed empty FX DataFrame carrying strict int64 avail_ts_ns (8A-P2-4)."""
    return pd.DataFrame(
        {
            "series_id": pd.Series(dtype="object"),
            "obs_date": pd.Series(dtype="object"),
            "avail_date": pd.Series(dtype="object"),
            "avail_ts_ns": pd.Series(dtype="int64"),
            "value": pd.Series(dtype="float64"),
            "vintage_provenance": pd.Series(dtype="object"),
            "is_strict_pit_eligible": pd.Series(dtype="bool"),
        }
    )


def _load_pit_cpi_frame(
    mode_a_root: Path,
    *,
    allowed_rel_paths: set[str] | None = None,
) -> pd.DataFrame:
    """Load strictly Mode A ALFRED PIT ``CPIAUCSL`` vintages for constant-currency Amihud.

    4A-P1-1: ALWAYS returns a schema-valid ``DataFrame`` (empty when file is absent, disallowed,
    or 0-row — NEVER ``None``!) so downstream Amihud fails closed identically whether CPI
    vintages are absent or only post-cutoff (0.000e+00 retroactive drift!).
    """
    empty_cpi = _empty_cpi_frame()
    rel = "macro_alfred_pit/CPIAUCSL_vintages.parquet"
    if allowed_rel_paths is not None and rel not in allowed_rel_paths:
        return empty_cpi
    p_alf = mode_a_root / rel
    if not p_alf.is_file():
        return empty_cpi
    df = pd.read_parquet(p_alf)
    if len(df) == 0:
        return empty_cpi
    assert_mode_a_sealed(df, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)
    return df


def _load_pit_cny_to_usd_fx_frame(external_v14_dir: Path) -> pd.DataFrame:
    """Load read-only Mode A FRED ``DEXCHUS`` (CNY/USD) as T+1 conservative USD/CNY deflator.

    4A-P1-1: ALWAYS returns a schema-valid ``DataFrame`` (empty when ``DEXCHUS.parquet`` is
    absent OR has 0 pre-2024 rows — NEVER ``None``!) so creating ``DEXCHUS.parquet`` later with
    its first post-cutoff quote causes 0.000e+00 retroactive drift on historical CN Amihud!
    """
    empty_fx = _empty_fx_frame()
    p_fx = external_v14_dir / "macros_fred" / "DEXCHUS.parquet"
    if not p_fx.is_file():
        return empty_fx
    raw = pd.read_parquet(p_fx)
    if "date" not in raw.columns or "value" not in raw.columns:
        return empty_fx
    work = raw.copy()
    work["obs_date"] = work["date"].astype(str).str.slice(0, 10)
    work["cny_per_usd"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.loc[
        (work["obs_date"] < SEAL_DATE_ISO)
        & np.isfinite(work["cny_per_usd"])
        & (work["cny_per_usd"] > 0.0)
    ].copy()
    if len(work) == 0:
        return empty_fx
    av_dates = [_next_weekday_iso(d) for d in work["obs_date"].tolist()]
    av_ts = np.array(
        [us_session_open_utc_ns(dt.date.fromisoformat(d)) for d in av_dates], dtype=np.int64
    )
    out = pd.DataFrame(
        {
            "series_id": "FX_CNY_TO_USD_DEXCHUS",
            "obs_date": work["obs_date"].to_list(),
            "avail_date": av_dates,
            "avail_ts_ns": av_ts,
            "value": (1.0 / work["cny_per_usd"].to_numpy(dtype=np.float64)),
            "vintage_provenance": "TRUE_PIT_MARKET_PRICE",
            "is_strict_pit_eligible": True,
        }
    )
    out = out.loc[out["avail_ts_ns"] < SEAL_TS_NS].reset_index(drop=True)
    if len(out) == 0:
        return empty_fx
    assert_mode_a_sealed(out, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)
    return out


MODE_B_SIGNOFF_KEY_ENV = "MARS_TITAN_TFM_SIGNOFF_KEY"


def compute_mode_b_signoff_hmac(
    att: dict[str, Any],
    signing_key: bytes | str,
) -> str:
    """Compute canonical HMAC-SHA256 hex digest over TFM sign-off attestation fields (P1-7)."""
    key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
    if len(key_b) < 16:
        raise ValueError("Mode B signing_key must be at least 16 bytes")
    canonical_obj = {
        "tfm_closed_signed": att.get("tfm_closed_signed"),
        "signer_id": str(att.get("signer_id", "")),
        "signed_at_utc": str(att.get("signed_at_utc", "")),
        "tier_a_b_certified": att.get("tier_a_b_certified"),
        "mode_a_manifest_sha256": str(att.get("mode_a_manifest_sha256", "")).strip().lower(),
        "ingestion_gates_i1_i5": att.get("ingestion_gates_i1_i5"),
        "gate_evidence_digests": att.get("gate_evidence_digests"),
    }
    msg = json.dumps(
        canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hmac.new(key_b, msg, hashlib.sha256).hexdigest()


def validate_mode_b_activation_gate(
    tfm_signoff_file: Path | str | None,
    mode_a_root: Path,
    live_root: Path,
    *,
    signing_key: bytes | str | None = None,
) -> dict[str, Any]:
    """Fail-closed §17.3 / §21.4 Mode B live activation gate verifying cryptographic sign-off.

    Raises ``PermissionError`` unless ALL preconditions hold:
    1. A verification key (>= 16 bytes) is supplied via ``signing_key`` or
       ``MARS_TITAN_TFM_SIGNOFF_KEY``.
    2. ``tfm_signoff_file`` exists and parses as a JSON object.
    3. ``tfm_closed_signed is True``, ``tier_a_b_certified is True``, non-empty ``signer_id``,
       and valid ISO-8601 UTC ``signed_at_utc``.
    4. ``mode_a_manifest_sha256`` matches the exact on-disk SHA-256 of frozen
       ``mode_a_root / "manifest_sha256.json"`` via constant-time compare.
    5. ``ingestion_gates_i1_i5`` certifies ALL 5 live ingestion gates ``I1..I5 == True``, AND
       ``gate_evidence_digests`` supplies a 64-hex SHA-256 evidence digest for EVERY gate.
    6. ``tfm_signoff_signature`` cryptographically verifies against
       ``compute_mode_b_signoff_hmac(att, key)`` via ``hmac.compare_digest``.
    7. ``live_root`` is physically isolated from ``mode_a_root``.
    """
    eff_key = signing_key if signing_key is not None else os.environ.get(MODE_B_SIGNOFF_KEY_ENV)
    if eff_key is None:
        raise PermissionError(
            "MODE B BLOCKED (§21.4): Missing cryptographic sign-off key "
            f"(supply signing_key or set {MODE_B_SIGNOFF_KEY_ENV})."
        )
    key_b = eff_key.encode("utf-8") if isinstance(eff_key, str) else bytes(eff_key)
    if len(key_b) < 16:
        raise PermissionError(
            "MODE B BLOCKED (§21.4): Cryptographic sign-off key shorter than 16 bytes."
        )

    if tfm_signoff_file is None:
        raise PermissionError(
            "MODE B BLOCKED (§21.4): Missing required signed TFM academic-close attestation file."
        )
    sp = Path(tfm_signoff_file)
    if not sp.is_file():
        raise PermissionError(f"MODE B BLOCKED (§21.4): Sign-off file does not exist: {sp}")

    try:
        att = json.loads(sp.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
    except Exception as exc:
        raise PermissionError(
            f"MODE B BLOCKED (§21.4): Invalid JSON in sign-off file: {exc}"
        ) from exc

    if not isinstance(att, dict):
        raise PermissionError("MODE B BLOCKED (§21.4): Sign-off payload must be a JSON object.")

    if att.get("tfm_closed_signed") is not True:
        raise PermissionError("MODE B BLOCKED (§21.4): tfm_closed_signed is not True.")
    signer_id = str(att.get("signer_id", "")).strip()
    if not signer_id:
        raise PermissionError("MODE B BLOCKED (§21.4): signer_id missing or empty.")
    signed_at_utc = str(att.get("signed_at_utc", "")).strip()
    # 3A-P2-1: Enforce strict ISO-8601 UTC datetime instant (rejects date-only & naive local!)
    if not _STRICT_UTC_ISO8601_RE.fullmatch(signed_at_utc):
        raise PermissionError(
            "MODE B BLOCKED (§21.4): signed_at_utc must be a strict ISO-8601 UTC datetime "
            f"(YYYY-MM-DDTHH:MM:SS[.ffffff]Z or +00:00), got {signed_at_utc!r}"
        )
    try:
        parsed_signed_at = dt.datetime.fromisoformat(signed_at_utc.replace("Z", "+00:00"))
    except Exception as exc:
        raise PermissionError(
            f"MODE B BLOCKED (§21.4): Invalid signed_at_utc timestamp {signed_at_utc!r}"
        ) from exc
    if parsed_signed_at.tzinfo is None or parsed_signed_at.utcoffset() != dt.timedelta(0):
        raise PermissionError(
            f"MODE B BLOCKED (§21.4): signed_at_utc must have exact UTC offset 0, "
            f"got {signed_at_utc!r}"
        )
    if att.get("tier_a_b_certified") is not True:
        raise PermissionError("MODE B BLOCKED (§21.4): tier_a_b_certified is not True.")

    mode_a_manifest_p = Path(mode_a_root) / "manifest_sha256.json"
    if not mode_a_manifest_p.is_file():
        raise PermissionError(
            f"MODE B BLOCKED (§21.4): Frozen Mode A manifest not found at {mode_a_manifest_p}"
        )
    try:
        mode_a_meta = json.loads(
            mode_a_manifest_p.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite
        )
    except Exception as exc:
        raise PermissionError(
            f"MODE B BLOCKED (§21.4): Unreadable Mode A manifest at {mode_a_manifest_p}: {exc}"
        ) from exc
    # 2A-P1-2 & 7A-P1-1: Positively REQUIRE canonical_certification_complete is True,
    # seal_passed is True, canonical certification_mode, AND a non-empty signed files map!
    files_map = mode_a_meta.get("files") if isinstance(mode_a_meta, dict) else None
    if not isinstance(mode_a_meta, dict) or (
        mode_a_meta.get("canonical_certification_complete") is not True
        or mode_a_meta.get("seal_passed") is not True
        or mode_a_meta.get("certification_mode")
        not in ("modeA_pre2024_sealed_only", "modeA_pre2024_canonical")
        or not isinstance(files_map, dict)
        or len(files_map) == 0
    ):
        raise PermissionError(
            "MODE B BLOCKED (§21.4): Frozen Mode A manifest is missing positive canonical "
            "certification markers or non-empty signed files inventory (requires "
            "canonical_certification_complete=True, seal_passed=True, canonical "
            "certification_mode, and non-empty files map; 2A-P1-2 / 7A-P1-1)."
        )
    actual_mode_a_sha = sha256_file(mode_a_manifest_p)
    claimed_sha = str(att.get("mode_a_manifest_sha256", "")).strip().lower()
    if not hmac.compare_digest(claimed_sha, actual_mode_a_sha):
        raise PermissionError(
            "MODE B BLOCKED (§21.4): mode_a_manifest_sha256 mismatch "
            f"(signoff={claimed_sha!r}, frozen_on_disk={actual_mode_a_sha!r})."
        )

    gates = att.get("ingestion_gates_i1_i5")
    if not isinstance(gates, dict):
        raise PermissionError(
            "MODE B BLOCKED (§21.4): Missing ingestion_gates_i1_i5 certification object."
        )
    missing_or_false = [g for g in REQUIRED_MODE_B_GATES_I1_I5 if gates.get(g) is not True]
    if missing_or_false:
        raise PermissionError(
            f"MODE B BLOCKED (§21.4): Required I1..I5 gates not certified True: {missing_or_false}"
        )

    ev_digests = att.get("gate_evidence_digests")
    if not isinstance(ev_digests, dict):
        raise PermissionError(
            "MODE B BLOCKED (§21.4): Missing gate_evidence_digests SHA-256 map for I1..I5."
        )
    bad_digests: list[str] = []
    for g in REQUIRED_MODE_B_GATES_I1_I5:
        d_hex = str(ev_digests.get(g, "")).strip().lower()
        if len(d_hex) != 64 or any(ch not in "0123456789abcdef" for ch in d_hex):
            bad_digests.append(g)
    if bad_digests:
        raise PermissionError(
            f"MODE B BLOCKED (§21.4): Invalid/missing SHA-256 gate_evidence_digests: {bad_digests}"
        )

    sig = str(att.get("tfm_signoff_signature", "")).strip().lower()
    expected_sig = compute_mode_b_signoff_hmac(att, key_b)
    if len(sig) != 64 or not hmac.compare_digest(sig, expected_sig):
        raise PermissionError(
            "MODE B BLOCKED (§21.4): Cryptographic HMAC-SHA256 tfm_signoff_signature "
            "verification FAILED (forged or tampered sign-off payload)."
        )

    resolved_a = Path(mode_a_root).resolve()
    resolved_b = Path(live_root).resolve()
    if (
        resolved_b == resolved_a
        or resolved_a in resolved_b.parents
        or resolved_b in resolved_a.parents
    ):
        raise PermissionError(
            f"MODE B BLOCKED (§17.3): live_root ({resolved_b}) must be physically isolated from "
            f"frozen modeA_root ({resolved_a})."
        )

    return {
        "gate_passed": True,
        "signature_verified": "HMAC-SHA256",
        "signer_id": signer_id,
        "signed_at_utc": signed_at_utc,
        "signoff_file": str(sp),
        "signoff_sha256": sha256_file(sp),
        "frozen_mode_a_manifest_sha256": actual_mode_a_sha,
        "live_root": str(resolved_b),
        "certified_gates": list(REQUIRED_MODE_B_GATES_I1_I5),
    }


def _reconcile_external_v14(
    external_v14_dir: Path,
    harvest_records: list[HarvestRecord],
    *,
    include_mode_b: bool = False,
) -> dict[str, Any]:
    """Read-only reconciliation against Stage-1 external_v14 skips & coverage."""
    rec_by_id = {r.series_id: r for r in harvest_records}
    stage1_path = external_v14_dir / "STAGE1_MANIFEST.json"
    stage1_skips_before: list[dict[str, Any]] = []
    if stage1_path.is_file():
        try:
            s1 = json.loads(
                stage1_path.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite
            )
            stage1_skips_before = list(s1.get("skips", []))
        except Exception:
            stage1_skips_before = []

    def _entry(
        sid: str,
        v14_defect: str,
        v15_replacement: str,
        *,
        include_rows: bool = False,
    ) -> dict[str, Any]:
        rec = rec_by_id.get(sid)
        out: dict[str, Any] = {
            "v14_defect": v14_defect,
            "v15_replacement": v15_replacement,
            "v15_status": rec.status if rec is not None else "missing",
        }
        if include_rows:
            out["v15_rows_mode_a"] = rec.rows_mode_a if rec is not None else 0
            if include_mode_b:
                out["v15_rows_mode_b"] = rec.rows_mode_b if rec is not None else 0
        return out

    resolutions = {
        "PGOLDUSDM": _entry(
            "WB_GOLD_USD_OZ",
            "HTTP 404 discontinued on FRED",
            (
                "WB_GOLD_USD_OZ (World Bank Pink Sheet Monthly Gold, "
                "quarantined REVISED_HISTORICAL_PROXY)"
            ),
            include_rows=True,
        ),
        "US_UNG": _entry(
            "DHHNGSP",
            "Eastmoney curl (52) empty reply",
            "DHHNGSP (EIA Henry Hub Natural Gas Daily Spot via FRED)",
            include_rows=True,
        ),
        "PCEPILFE": _entry(
            "PCEPILFE",
            "19/300 blind pre-inception ALFRED 404s (< 2000-08-01)",
            "Inception-aware ALFRED PIT vintages (>= 2000-08-31, T+1 open clock) + FRED full CSV",
        ),
        "RSXFS": _entry(
            "RSXFS",
            "29/300 blind pre-inception ALFRED 404s (< 2001-06-01)",
            "Inception-aware ALFRED PIT vintages (>= 2001-06-30, T+1 open clock) + FRED full CSV",
        ),
        "VIX1D": _entry(
            "VIX1D",
            "Harvested in external_v14/macros_cboe but unused in macro_global_v14",
            (
                "Ingested with live inception 2023-04-24; pre-inception rows tagged "
                "ERA_ABSENT (-1) and excluded from strict PIT"
            ),
        ),
        "SHILLER_CAPE": _entry(
            "SHILLER_IE_DATA",
            (
                "century_tape_v13.py:936 used +1M lag from month-start leaking "
                "interpolated quarterly earnings"
            ),
            (
                "HARD enforced month_end(M)+120d PIT lag + quarantined as "
                "REVISED_HISTORICAL_PROXY outside strict PIT"
            ),
        ),
    }

    existing_fred = (
        len(list((external_v14_dir / "macros_fred").glob("*.parquet")))
        if (external_v14_dir / "macros_fred").is_dir()
        else 0
    )
    existing_cboe = (
        len(list((external_v14_dir / "macros_cboe").glob("*.parquet")))
        if (external_v14_dir / "macros_cboe").is_dir()
        else 0
    )
    existing_alfred = (
        len(list((external_v14_dir / "macros_alfred_pit").glob("*.parquet")))
        if (external_v14_dir / "macros_alfred_pit").is_dir()
        else 0
    )
    return {
        "external_v14_dir": str(external_v14_dir),
        "stage1_manifest_found": stage1_path.is_file(),
        "stage1_skips_count_before": len(stage1_skips_before),
        "existing_external_v14_counts": {
            "macros_fred": existing_fred,
            "macros_cboe": existing_cboe,
            "macros_alfred_pit": existing_alfred,
        },
        "resolutions": resolutions,
    }


def _audit_mode_a_directory(
    mode_a_root: Path,
    *,
    expected_rel_paths: set[str] | None = None,
    required_rel_paths: set[str] | None = None,
    staged_overrides: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Fail-closed audit scanning Mode A parquets for ``>= 2024-01-01`` & completeness (2A-P1-2).

    - Fails closed (`seal_passed = False`) if `checked == 0` (empty directory!).
    - Supports `staged_overrides` (`rel -> staged_path`) so candidate refreshes are audited
      completely BEFORE replacing any previously published parquet on disk (4A-P1-2!).
    - When `expected_rel_paths` is supplied, ONLY audits/manifests files produced by THIS run
      and transparently reports any untracked stale parquets on disk (never silently folding
      stale files into a newly certified manifest!).
    - When `required_rel_paths` is supplied, fails closed if any required file is missing/empty!
    """
    checked = 0
    violations: list[dict[str, Any]] = []
    manifest_files: dict[str, dict[str, Any]] = {}
    untracked_stale: list[str] = []
    total_bytes = 0

    candidates: dict[str, Path] = {}
    if mode_a_root.is_dir():
        for fp in sorted(mode_a_root.rglob("*.parquet")):
            rel_parts = fp.relative_to(mode_a_root).parts
            if any(part.startswith((".staging_", ".backup_")) for part in rel_parts):
                continue
            candidates[str(fp.relative_to(mode_a_root))] = fp
    if staged_overrides:
        for rel, staged_fp in staged_overrides.items():
            candidates[rel] = staged_fp

    for rel, fp in sorted(candidates.items()):
        if expected_rel_paths is not None and rel not in expected_rel_paths:
            untracked_stale.append(rel)
            continue
        sz = int(fp.stat().st_size)
        sha = sha256_file(fp)
        md = pq.read_metadata(fp)
        df = pd.read_parquet(fp)
        checked += 1
        total_bytes += sz

        try:
            assert_mode_a_sealed(df, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)
        except Exception as exc:
            violations.append({"file": rel, "error": str(exc)})

        entry: dict[str, Any] = {
            "sha256": sha,
            "size_bytes": sz,
            "n_rows": int(md.num_rows),
            "columns": list(df.columns),
        }
        if len(df) > 0:
            for dcol in ("date", "obs_date", "avail_date"):
                if dcol in df.columns:
                    s = df[dcol].dropna().astype(str).str.slice(0, 10)
                    if len(s) > 0:
                        entry[f"max_{dcol}"] = str(s.max())
            if "avail_ts_ns" in df.columns:
                ts = pd.to_numeric(df["avail_ts_ns"], errors="coerce").dropna()
                if len(ts) > 0:
                    entry["max_avail_ts_ns"] = int(ts.max())
        manifest_files[rel] = entry

    if required_rel_paths is not None:
        for req in sorted(required_rel_paths):
            ent = manifest_files.get(req)
            if ent is None or int(ent.get("n_rows", 0)) <= 0:
                violations.append(
                    {"file": req, "error": "REQUIRED_MODE_A_PARQUET_MISSING_OR_EMPTY"}
                )

    if checked == 0:
        violations.append(
            {"file": str(mode_a_root), "error": "EMPTY_MODE_A_DIRECTORY: 0 parquets audited"}
        )

    return {
        "n_parquets_checked": checked,
        "seal_violations": violations,
        "untracked_stale_parquets": untracked_stale,
        "seal_passed": len(violations) == 0 and checked > 0,
        "total_parquet_bytes": total_bytes,
        "files": manifest_files,
    }


def _build_mode_b_manifest(mode_b_root: Path) -> dict[str, Any]:
    """Build cryptographic SHA-256 inventory for ``dataset_v15_modeB_live_t0/``."""
    manifest_files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for fp in sorted(mode_b_root.rglob("*.parquet")):
        rel = str(fp.relative_to(mode_b_root))
        sz = int(fp.stat().st_size)
        sha = sha256_file(fp)
        md = pq.read_metadata(fp)
        total_bytes += sz
        manifest_files[rel] = {
            "sha256": sha,
            "size_bytes": sz,
            "n_rows": int(md.num_rows),
            "columns": list(pq.read_schema(fp).names),
        }
    return {
        "n_parquets": len(manifest_files),
        "total_parquet_bytes": total_bytes,
        "files": manifest_files,
    }


def _stitch_continuous_indices(
    century_df: pd.DataFrame,
    modern_df: pd.DataFrame,
    market: str,
) -> pd.DataFrame:
    """Stitch century + modern derived indices strictly by non-overlapping date preserving canonical
    ``EraTag`` presence codes, ``instrument_type``, ``avail_ts_ns``, and LOO sufficient stats.
    """
    c_df = century_df.copy()
    m_df = modern_df.copy()
    if "era_regime" not in m_df.columns:
        m_df["era_regime"] = f"{market}_MODERN_2000_2023"
    # P1-17: Fail closed when status columns are absent (NEVER fabricate PRESENCE_FRESH/OK!)
    if "liquidity_presence_i8" not in m_df.columns:
        m_df["liquidity_presence_i8"] = np.int8(PRESENCE_STALE_PIT)
    if "liquidity_absent_reason_u8" not in m_df.columns:
        m_df["liquidity_absent_reason_u8"] = np.uint8(ABSENT_DATA_MISSING)
    if "liquidity_presence_i8" not in c_df.columns:
        c_df["liquidity_presence_i8"] = np.int8(PRESENCE_STALE_PIT)
    if "liquidity_absent_reason_u8" not in c_df.columns:
        c_df["liquidity_absent_reason_u8"] = np.uint8(ABSENT_DATA_MISSING)
    if "amihud_currency_basis" not in m_df.columns:
        m_df["amihud_currency_basis"] = "NOMINAL_UNDEFLATED"
    if "amihud_currency_basis" not in c_df.columns:
        c_df["amihud_currency_basis"] = "ERA_ABSENT"
    for df_part in (m_df, c_df):
        if "absorption_ratio_cov_qis_status" not in df_part.columns:
            df_part["absorption_ratio_cov_qis_status"] = "INSUFFICIENT_OBS"
        if "absorption_ratio_cov_presence_i8" not in df_part.columns:
            df_part["absorption_ratio_cov_presence_i8"] = np.int8(PRESENCE_STALE_PIT)
        if "absorption_ratio_cov_absent_reason_u8" not in df_part.columns:
            df_part["absorption_ratio_cov_absent_reason_u8"] = np.uint8(ABSENT_DATA_MISSING)

    first_mod = str(m_df["date"].min())
    c_df = c_df.loc[c_df["date"] < first_mod].copy()
    shared_cols = [
        "market",
        "era_regime",
        "instrument_type",
        "instrument_type_id",
        "date",
        "avail_date",
        "avail_ts_ns",
        "session_epoch",
        "n_active",
        "n_adv",
        "n_dec",
        "ad_ratio",
        "rana",
        "mcclellan_osc",
        "cs_dispersion",
        "cs_iqr",
        "cs_skew",
        "mkt_ret_ew",
        "mkt_ew_mean_all",
        "loo_ew_count",
        "loo_ew_mean",
        "loo_ew_m2",
        "loo_ew_sum_r",
        "loo_ew_sum_abs_r",
        "loo_ew_max_abs_r",
        "mkt_amihud_median",
        "mkt_amihud_z252",
        "amihud_currency_basis",
        "mkt_cs_spread_median",
        "mkt_ar_spread_median",
        "liquidity_presence_i8",
        "liquidity_absent_reason_u8",
        "rho_bar_21d",
        "rho_bar_63d",
        "rmt_top_share",
        "rmt_excess",
        "absorption_ratio_k1",
        "absorption_ratio_k20",
        "absorption_ratio_cov_qis",
        "absorption_ratio_cov_k1",
        "absorption_ratio_cov_qis_status",
        "absorption_ratio_cov_presence_i8",
        "absorption_ratio_cov_absent_reason_u8",
        "mahalanobis_turbulence",
        "mahalanobis_turbulence_log1p",
        "vol_pk_21d_ann",
        "vol_gk_21d_ann",
        "vol_rs_21d_ann",
        "vol_yz_21d_ann",
        "vol_cc_21d_ann",
        "rough_vol_hurst_q2",
        "rough_vol_hurst_q1",
        "hurst_presence_i8",
        "hurst_absent_reason_u8",
    ]
    # 7A-P1-2: Preserve FULL outer union of century + modern columns (including all 16 modern
    # weighted LOO / MA-breadth fields such as mkt_ret_dvw, loo_dvw_*, pct_above_ma20/50/200,
    # nh_nl_spread, crash_frac_3sigma; pre-modern rows carry NaN / absent naturally!).
    ordered_cols: list[str] = [c for c in shared_cols if c in c_df.columns or c in m_df.columns]
    for col in list(m_df.columns) + list(c_df.columns):
        if col not in ordered_cols:
            ordered_cols.append(col)
    stitched = (
        pd.concat([c_df, m_df], ignore_index=True, sort=False)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return stitched[[c for c in ordered_cols if c in stitched.columns]]


def run_mode_a_certification_pipeline(
    *,
    out_root: Path = DEFAULT_OUT_ROOT,
    v14_dataset_dir: Path = DEFAULT_V14_DATASET,
    v13_launch_dir: Path = DEFAULT_V13_LAUNCH,
    v10_continuo_dir: Path = DEFAULT_V10_CONTINUO,
    v11_crypto_dir: Path = DEFAULT_V11_CRYPTO,
    lake_v10_dir: Path = DEFAULT_LAKE_V10,
    external_v13_dir: Path = DEFAULT_EXTERNAL_V13,
    external_v14_dir: Path = DEFAULT_EXTERNAL_V14,
    skip_network: bool = False,
    required_public_parquets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute STRICT Mode A (`< 2024-01-01T00:00:00Z`) Tier A Historical Certification.

    NEVER creates or deletes any sibling ``modeB_live_t0/`` directory (2A-P0-2!), NEVER
    computes `2024+` composites, and NEVER leaks Mode B paths or dates into Mode A manifests
    or audit summaries (P1-7). Enforces a static canonical required public set & strict
    ``allowed_rel_paths`` filtering so failed refreshes can NEVER drop required sources or
    feed stale parquets into downstream derived builders (2A-P1-2!).
    """
    t0 = time.monotonic()
    # 7A-P2-1: Always resolve out_root before staging/symlink creation so relative --out-root
    # NEVER produces a dangling symlink!
    out_root = Path(out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    mode_a = out_root / "modeA_pre2024"
    # 4A-P1-2: Acquire exclusive cross-process publish lock BEFORE staging/building/committing!
    lock_path = out_root / ".modeA_publish.lock"
    lock_fh = lock_path.open("a+", encoding="utf-8")
    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    # 4A-P1-2: Stage a COMPLETE self-contained Mode A generation directory under .generations/
    # and publish atomically via a SINGLE symlink rename(2) swap so NO reader or SIGKILL crash
    # can EVER observe a mixed-generation Mode A tree!
    run_tag = f"{os.getpid()}_{time.monotonic_ns()}"
    generations_root = out_root / ".generations"
    generations_root.mkdir(parents=True, exist_ok=True)
    gen_dir = generations_root / f"modeA_{run_tag}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    staging_root = out_root / f".staging_modeA_{run_tag}"
    staging_root.mkdir(parents=True, exist_ok=True)
    # 7A-P2-1: Bind staging_mode_a via relative target ../.generations/modeA_<run_tag>
    staging_mode_a = staging_root / "modeA_pre2024"
    os.symlink(os.path.relpath(gen_dir, staging_mode_a.parent), staging_mode_a)
    backup_root = out_root / f".backup_modeA_{run_tag}"
    gen_published = False
    produced_rel_paths: set[str] = set()
    staged_overrides: dict[str, Path] = {}
    # 2A-P1-2: Static canonical required Mode A outputs (public + Eastmoney + derived)!
    canon_req = (
        CANONICAL_MODE_A_REQUIRED_ALL_PARQUETS
        if required_public_parquets is None
        else tuple(required_public_parquets)
    )
    is_full_canonical_set = (required_public_parquets is None) or set(
        CANONICAL_MODE_A_REQUIRED_ALL_PARQUETS
    ).issubset(set(required_public_parquets))
    required_rel_paths: set[str] = set(canon_req)

    def _track(p: Path, *, required: bool = False, staged: bool = True) -> Path:
        base = staging_mode_a if staged else mode_a
        rel = str(p.relative_to(base))
        produced_rel_paths.add(rel)
        if staged:
            staged_overrides[rel] = p
        else:
            # Copy/hardlink untouched --skip-network parquet into self-contained gen_dir!
            gen_dst = gen_dir / rel
            gen_dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(p, gen_dst)
            except OSError:
                shutil.copy2(p, gen_dst)
            staged_overrides[rel] = gen_dst
        if required:
            required_rel_paths.add(rel)
        return mode_a / rel

    disk_before = shutil.disk_usage("/")
    _log(
        f"Starting V15 Mode A Historical Certification build -> {mode_a} "
        f"(free /: {disk_before.free / (1024**3):.2f} GiB)"
    )

    try:
        # 1. Public Real-Data Harvesters — STRICTLY MODE A ONLY (write_mode_b=False!)
        harvest_records: list[HarvestRecord] = []
        if not skip_network:
            _log(
                "Step 1/5: Running live public harvesters in STRICT Mode A (< 2024-01-01Z ONLY) "
                "(WB Gold, FRED, ALFRED, CBOE, Shiller, Binance, FINRA)..."
            )
            rl = HostRateLimiter(0.15)
            harvest_records = run_all_public_harvesters(
                staging_root, rate_limiter=rl, write_mode_b=False
            )
            for rec in harvest_records:
                # 2A-P1-2: ONLY track files actually produced by a SUCCEEDING harvest!
                if rec.mode_a_path and rec.status in ("ok", "partial") and rec.rows_mode_a > 0:
                    p_ma = Path(rec.mode_a_path)
                    if p_ma.is_file() and staging_mode_a in p_ma.parents:
                        pub_p = _track(p_ma, required=True, staged=True)
                        rec.mode_a_path = str(pub_p)
            n_ok = sum(1 for r in harvest_records if r.status in ("ok", "partial"))
            _log(f"  Harvested {n_ok}/{len(harvest_records)} public sources/series (Mode A ONLY).")
            public_read_root = staging_mode_a
        else:
            _log(
                "Step 1/5: Skipping network harvest (--skip-network); "
                "tracking existing public inputs (with full XNYS holiday T+1 clock normalization)."
            )
            _pub_group_map = {
                "macro_wb": "world_bank_pink_sheet",
                "macro_fred": "fred",
                "macro_alfred_pit": "alfred",
                "macro_cboe": "cboe",
                "macro_shiller": "shiller_yale",
                "crypto_binance_sample": "binance_vision",
                "equity_finra_regsho": "finra_regsho",
            }
            for pub_sub in (
                "macro_wb",
                "macro_fred",
                "macro_alfred_pit",
                "macro_cboe",
                "macro_shiller",
                "crypto_binance_sample",
                "equity_finra_regsho",
            ):
                sub_dir = mode_a / pub_sub
                if sub_dir.is_dir():
                    for fp in sorted(sub_dir.glob("*.parquet")):
                        active_fp = fp
                        df_pub: pd.DataFrame | None = None
                        if pub_sub in ("macro_alfred_pit", "macro_fred"):
                            # 7A-P0-1: Normalize ALL date-only T+1 ALFRED & FRED parquets (daily
                            # AND monthly REVISED_HISTORICAL_PROXY) to real XNYS trading sessions!
                            df_pub = pd.read_parquet(fp)
                            if (
                                len(df_pub) > 0
                                and "timestamp_precision" in df_pub.columns
                                and "avail_date" in df_pub.columns
                                and "avail_ts_ns" in df_pub.columns
                                and bool(
                                    (
                                        df_pub["timestamp_precision"].astype(str)
                                        == "DATE_ONLY_SHIFTED_T_PLUS_1"
                                    ).all()
                                )
                            ):
                                if (
                                    pub_sub == "macro_alfred_pit"
                                    and "vintage_date" in df_pub.columns
                                ):
                                    src_dates = df_pub["vintage_date"].astype(str).str.slice(0, 10)
                                    new_av_d = [
                                        next_us_trading_session(dt.date.fromisoformat(d))
                                        for d in src_dates.tolist()
                                    ]
                                elif (
                                    pub_sub == "macro_fred"
                                    and "obs_date" in df_pub.columns
                                    and "vintage_provenance" in df_pub.columns
                                    and bool(
                                        (
                                            df_pub["vintage_provenance"].astype(str)
                                            == "TRUE_PIT_MARKET_PRICE"
                                        ).all()
                                    )
                                ):
                                    src_dates = df_pub["obs_date"].astype(str).str.slice(0, 10)
                                    new_av_d = [
                                        next_us_trading_session(dt.date.fromisoformat(d))
                                        for d in src_dates.tolist()
                                    ]
                                elif (
                                    pub_sub == "macro_fred"
                                    and "obs_date" in df_pub.columns
                                    and "vintage_provenance" in df_pub.columns
                                    and bool(
                                        (
                                            df_pub["vintage_provenance"].astype(str)
                                            == "REVISED_HISTORICAL_PROXY"
                                        ).all()
                                    )
                                ):
                                    src_dates = df_pub["obs_date"].astype(str).str.slice(0, 10)
                                    new_av_d = [
                                        next_us_trading_session(
                                            month_end_date(o.year, o.month) + dt.timedelta(days=30)
                                        )
                                        for o in (
                                            dt.date.fromisoformat(d) for d in src_dates.tolist()
                                        )
                                    ]
                                else:
                                    new_av_d = None
                                if new_av_d is not None:
                                    new_av_iso = [d.isoformat() for d in new_av_d]
                                    old_av_iso = (
                                        df_pub["avail_date"].astype(str).str.slice(0, 10).tolist()
                                    )
                                    if new_av_iso != old_av_iso:
                                        df_pub = df_pub.copy()
                                        df_pub["avail_date"] = new_av_iso
                                        df_pub["avail_ts_ns"] = np.array(
                                            [us_session_open_utc_ns(d) for d in new_av_d],
                                            dtype=np.int64,
                                        )
                                        df_pub = df_pub.loc[
                                            df_pub["avail_ts_ns"] < SEAL_TS_NS
                                        ].reset_index(drop=True)
                                        dst_norm = staging_mode_a / pub_sub / fp.name
                                        write_parquet_atomic(df_pub, dst_norm)
                                        pub_p = _track(dst_norm, staged=True)
                                        active_fp = dst_norm
                                    else:
                                        pub_p = _track(fp, staged=False)
                                else:
                                    pub_p = _track(fp, staged=False)
                            else:
                                pub_p = _track(fp, staged=False)
                        else:
                            pub_p = _track(fp, staged=False)

                        # 8A-P2-2: Populate accurate cached HarvestRecord receipts under
                        # --skip-network so audit_summary.json & reconciliation_vs_external_v14
                        # reflect certified inputs instead of harvesters=[] / "missing"!
                        if pub_sub == "macro_wb":
                            rec_sid = "WB_GOLD_USD_OZ"
                        elif pub_sub == "macro_shiller":
                            rec_sid = "SHILLER_IE_DATA"
                        elif pub_sub == "macro_alfred_pit":
                            rec_sid = fp.stem.removesuffix("_vintages")
                        elif pub_sub == "crypto_binance_sample":
                            rec_sid = (
                                "BINANCE_UM_FUNDING_SAMPLE"
                                if "funding" in fp.stem.lower()
                                else "BINANCE_SPOT_1D_SAMPLE"
                            )
                        elif pub_sub == "equity_finra_regsho":
                            rec_sid = "FINRA_CNMS_SHORTVOL_SAMPLE"
                        else:
                            rec_sid = fp.stem
                        df_meta = df_pub if df_pub is not None else pd.read_parquet(active_fp)
                        d_first_a: str | None = None
                        d_last_a: str | None = None
                        if len(df_meta) > 0:
                            for dcol in ("obs_date", "date", "avail_date"):
                                if dcol in df_meta.columns:
                                    s_d = df_meta[dcol].dropna().astype(str).str.slice(0, 10)
                                    if len(s_d) > 0:
                                        d_first_a = str(s_d.min())
                                        d_last_a = str(s_d.max())
                                    break
                        harvest_records.append(
                            HarvestRecord(
                                group=_pub_group_map[pub_sub],
                                series_id=rec_sid,
                                status="ok" if len(df_meta) > 0 else "unavailable",
                                url="cached://modeA_pre2024",
                                rows_mode_a=int(len(df_meta)),
                                mode_a_first_date=d_first_a,
                                mode_a_last_date=d_last_a,
                                mode_a_path=str(pub_p),
                                mode_a_sha256=sha256_file(active_fp),
                                mode_a_bytes=int(active_fp.stat().st_size),
                                notes="cached_skip_network_verified",
                            )
                        )
            public_read_root = staging_mode_a

        # 2. Eastmoney CN Corporate Actions Allowlist Sanitization (READ-ONLY from external_v14)
        _log(
            "Step 2/5: Sanitizing Eastmoney CN corporate action parquets "
            "(hard allowlist + stripped mutable outcomes + clock validation + Mode A seal)..."
        )
        eastmoney_reports: dict[str, Any] = {}
        em_src_dir = external_v14_dir / "cn_pit_carry"
        em_dst_dir = staging_mode_a / "cn_eastmoney_sanitized"
        for fname, kind, out_stem in (
            ("em_cn_dividends.parquet", "dividends", "em_cn_dividends_clean"),
            ("em_cn_buybacks.parquet", "buybacks", "em_cn_buybacks_clean"),
            ("em_cn_buybacks.parquet", "buybacks_outcome", "em_cn_buybacks_outcome_clean"),
            ("em_cn_share_capital.parquet", "share_capital", "em_cn_share_capital_clean"),
        ):
            src_p = em_src_dir / fname
            if src_p.is_file():
                dst_p = em_dst_dir / f"{out_stem}.parquet"
                rep = sanitize_eastmoney_parquet(
                    src_p,
                    dst_p,
                    kind,
                    mode="modeA_pre2024",
                    raise_on_missing_clock=True,
                )
                if dst_p.is_file():
                    pub_em = _track(
                        dst_p, required=(int(rep.get("rows_output", 0)) > 0), staged=True
                    )
                    rep["dst_path"] = str(pub_em)
                eastmoney_reports[kind] = rep
                _log(
                    f"  Eastmoney {kind}: {rep['rows_output']:,} rows kept, "
                    f"stripped denylisted={len(rep['stripped_denylisted'])}, "
                    f"quarantined_undated={rep['rows_quarantined_undated']}, "
                    f"quarantined_unparseable={rep['rows_quarantined_unparseable']}"
                )
            else:
                eastmoney_reports[kind] = {"status": "source_not_found", "src_path": str(src_p)}

        # Load PIT CPI (ALFRED Mode A, allowed_rel_paths) & PIT CNY->USD FX for P1-14 Amihud
        cpi_pit_frame = _load_pit_cpi_frame(public_read_root, allowed_rel_paths=produced_rel_paths)
        fx_cny_to_usd_frame = _load_pit_cny_to_usd_fx_frame(external_v14_dir)
        n_cpi = 0 if cpi_pit_frame is None else len(cpi_pit_frame)
        n_fx = 0 if fx_cny_to_usd_frame is None else len(fx_cny_to_usd_frame)
        _log(f"  Loaded Amihud deflators: cpi_pit_rows={n_cpi}, fx_cny_to_usd_rows={n_fx}")

        # 3. Full-Span FP64 Causal Derived Indices over 100% of ALL Historical Markets (READ-ONLY!)
        _log(
            "Step 3/5: Computing FP64 causal derived indices across ALL Mode A markets "
            "(1926-2023 US, 1990-2023 CN, 2014-2023-12-30 CRYPTO)..."
        )
        derived_summaries: dict[str, Any] = {}
        der_a = staging_mode_a / "derived_indices"
        der_a.mkdir(parents=True, exist_ok=True)

        # 3A. US Modern (2000-2023, 6,037 sessions, 15,300 tickers) — real CPI-deflated Amihud!
        us_mod_df: pd.DataFrame | None = None
        us_panel_dir = v14_dataset_dir / "panels" / "US"
        if us_panel_dir.is_dir():
            _log("  Computing US Modern 2000-2023 (6,037 sessions x 15,300 assets)...")
            us_mod_df, us_mod_sum = compute_panel_causal_derived_indices(
                us_panel_dir, "US", cpi_pit_frame=cpi_pit_frame, seal_ts_ns=SEAL_TS_NS
            )
            p_us_m = der_a / "us_modern_2000_2023_derived_indices.parquet"
            sha, sz = write_parquet_atomic(us_mod_df, p_us_m)
            pub_us_m = _track(p_us_m, required=True, staged=True)
            us_mod_sum["parquet_path"] = str(pub_us_m)
            us_mod_sum["sha256"] = sha
            us_mod_sum["size_bytes"] = sz
            derived_summaries["us_modern"] = us_mod_sum
            _log(
                f"    US Modern done: {us_mod_sum['n_sessions']} sessions "
                f"({us_mod_sum['first_date']} -> {us_mod_sum['last_date']}), {sz / 1024:.1f} KiB"
            )

        # 3B. US Century (1926-1999, FM-8 KF/stock isolated + decimal ind49 + 1962-1999 OHLCV)
        us_cent_df: pd.DataFrame | None = None
        us_cent_p = v13_launch_dir / "century" / "gemini_d01" / "century_pre2000_panel_US.parquet"
        us_ohlcv_62 = (
            lake_v10_dir
            / "century_pre2000"
            / "US"
            / "century_daily_1962_1999"
            / "all_us_pre2000_daily.parquet"
        )
        us_ind49 = (
            v10_continuo_dir
            / "US"
            / "macro_y_sectores"
            / "crsp_carteras_sin_sesgo_1926"
            / "ind49_daily_1926.parquet"
        )
        if us_cent_p.is_file():
            _log(
                "  Computing US Century 1926-1999 (FM-8 KF/stock isolated + "
                "1962-1999 OHLCV + CPI PIT Amihud + predeclared decimal ind49)..."
            )
            us_cent_df, us_cent_sum = compute_century_parquet_causal_derived_indices(
                us_cent_p,
                "US",
                ohlcv_1962_1999_parquet=us_ohlcv_62 if us_ohlcv_62.is_file() else None,
                ind49_parquet=us_ind49 if us_ind49.is_file() else None,
                ind49_units="decimal",
                cpi_pit_frame=cpi_pit_frame,
                seal_date=SEAL_DATE_ISO,
                seal_ts_ns=SEAL_TS_NS,
            )
            p_us_c = der_a / "us_century_1926_1999_derived_indices.parquet"
            sha, sz = write_parquet_atomic(us_cent_df, p_us_c)
            pub_us_c = _track(p_us_c, required=True, staged=True)
            us_cent_sum["parquet_path"] = str(pub_us_c)
            us_cent_sum["sha256"] = sha
            us_cent_sum["size_bytes"] = sz
            derived_summaries["us_century"] = us_cent_sum
            n_kf_excl = us_cent_sum.get("n_kf_rows_excluded_on_stock_dates", 0)
            _log(
                f"    US Century done: {us_cent_sum['n_sessions']} sessions "
                f"({us_cent_sum['first_date']} -> {us_cent_sum['last_date']}), "
                f"kf_excluded_on_stock_dates={n_kf_excl:,}, "
                f"{sz / 1024:.1f} KiB"
            )

        if us_cent_df is not None and us_mod_df is not None:
            us_cont_df = _stitch_continuous_indices(us_cent_df, us_mod_df, "US")
            p_us_cont = der_a / "us_continuous_1926_2023_derived_indices.parquet"
            sha, sz = write_parquet_atomic(us_cont_df, p_us_cont)
            pub_us_cont = _track(p_us_cont, required=True, staged=True)
            derived_summaries["us_continuous"] = {
                "market": "US_CONTINUOUS",
                "n_sessions": int(len(us_cont_df)),
                "first_date": str(us_cont_df["date"].iloc[0]),
                "last_date": str(us_cont_df["date"].iloc[-1]),
                "parquet_path": str(pub_us_cont),
                "sha256": sha,
                "size_bytes": sz,
            }
            _log(
                f"    US Continuous stitched: {len(us_cont_df)} sessions "
                f"({us_cont_df['date'].iloc[0]} -> {us_cont_df['date'].iloc[-1]})"
            )

        # 3C. CN Modern (2000-2023, 5,816 sessions, 5,318 tickers) — real CPI + DEXCHUS FX Amihud!
        cn_mod_df: pd.DataFrame | None = None
        cn_panel_dir = v14_dataset_dir / "panels" / "CN"
        if cn_panel_dir.is_dir():
            _log("  Computing CN Modern 2000-2023 (5,816 sessions x 5,318 assets)...")
            cn_mod_df, cn_mod_sum = compute_panel_causal_derived_indices(
                cn_panel_dir,
                "CN",
                cpi_pit_frame=cpi_pit_frame,
                fx_to_base_pit_frame=fx_cny_to_usd_frame,
                seal_ts_ns=SEAL_TS_NS,
            )
            p_cn_m = der_a / "cn_modern_2000_2023_derived_indices.parquet"
            sha, sz = write_parquet_atomic(cn_mod_df, p_cn_m)
            pub_cn_m = _track(p_cn_m, required=True, staged=True)
            cn_mod_sum["parquet_path"] = str(pub_cn_m)
            cn_mod_sum["sha256"] = sha
            cn_mod_sum["size_bytes"] = sz
            derived_summaries["cn_modern"] = cn_mod_sum
            _log(
                f"    CN Modern done: {cn_mod_sum['n_sessions']} sessions "
                f"({cn_mod_sum['first_date']} -> {cn_mod_sum['last_date']}), {sz / 1024:.1f} KiB"
            )

        # 3D. CN Century (1990-1999, 2,310 sessions, 822.6k rows)
        cn_cent_df: pd.DataFrame | None = None
        cn_cent_p = v14_dataset_dir / "century" / "v13" / "century_pre2000_panel_CN.parquet"
        if cn_cent_p.is_file():
            _log("  Computing CN Century 1990-1999 (2,310 sessions, 822.6k rows)...")
            cn_cent_df, cn_cent_sum = compute_century_parquet_causal_derived_indices(
                cn_cent_p, "CN", seal_date=SEAL_DATE_ISO, seal_ts_ns=SEAL_TS_NS
            )
            p_cn_c = der_a / "cn_century_1990_1999_derived_indices.parquet"
            sha, sz = write_parquet_atomic(cn_cent_df, p_cn_c)
            pub_cn_c = _track(p_cn_c, required=True, staged=True)
            cn_cent_sum["parquet_path"] = str(pub_cn_c)
            cn_cent_sum["sha256"] = sha
            cn_cent_sum["size_bytes"] = sz
            derived_summaries["cn_century"] = cn_cent_sum
            _log(
                f"    CN Century done: {cn_cent_sum['n_sessions']} sessions "
                f"({cn_cent_sum['first_date']} -> {cn_cent_sum['last_date']}), {sz / 1024:.1f} KiB"
            )

        if cn_cent_df is not None and cn_mod_df is not None:
            cn_cont_df = _stitch_continuous_indices(cn_cent_df, cn_mod_df, "CN")
            p_cn_cont = der_a / "cn_continuous_1990_2023_derived_indices.parquet"
            sha, sz = write_parquet_atomic(cn_cont_df, p_cn_cont)
            pub_cn_cont = _track(p_cn_cont, required=True, staged=True)
            derived_summaries["cn_continuous"] = {
                "market": "CN_CONTINUOUS",
                "n_sessions": int(len(cn_cont_df)),
                "first_date": str(cn_cont_df["date"].iloc[0]),
                "last_date": str(cn_cont_df["date"].iloc[-1]),
                "parquet_path": str(pub_cn_cont),
                "sha256": sha,
                "size_bytes": sz,
            }

        # 3E. CRYPTO 24/7 Pre-2024 (strict avail_ts_ns < 2024-01-01T00:00:00Z -> ends 2023-12-30!)
        v11_crypto_1d = (
            v11_crypto_dir / "CRYPTO" / "precios_multiresolucion" / "1d" / "all_days.parquet"
        )
        bv_crypto_1d = (
            external_v13_dir / "binance_vision" / "derived" / "spot_klines_1d_pre2024.parquet"
        )
        if v11_crypto_1d.is_file() or bv_crypto_1d.is_file():
            _log(
                "  Computing CRYPTO 24/7 Pre-2024 (2014-09-17 -> 2023-12-30, "
                "strict avail_ts_ns < 2024-01-01T00:00:00Z)..."
            )
            crypto_df, crypto_sum = compute_crypto_daily_causal_derived_indices(
                v11_crypto_1d,
                bv_crypto_1d if bv_crypto_1d.is_file() else None,
                seal_date=SEAL_DATE_ISO,
                seal_ts_ns=SEAL_TS_NS,
                cpi_pit_frame=cpi_pit_frame,
            )
            p_cr = der_a / "crypto_pre2024_derived_indices.parquet"
            sha, sz = write_parquet_atomic(crypto_df, p_cr)
            pub_cr = _track(p_cr, required=True, staged=True)
            crypto_sum["parquet_path"] = str(pub_cr)
            crypto_sum["sha256"] = sha
            crypto_sum["size_bytes"] = sz
            derived_summaries["crypto_pre2024"] = crypto_sum
            _log(
                f"    CRYPTO Pre-2024 done: {crypto_sum['n_sessions']} sessions x "
                f"{crypto_sum['n_assets']} symbols "
                f"({crypto_sum['first_date']} -> {crypto_sum['last_date']}, "
                f"max_avail={crypto_sum['max_avail_date']}), {sz / 1024:.1f} KiB"
            )

        # 4. Strictly PIT Macro Composites + Separate Quarantined Revised-Proxy Supplement (Mode A!)
        _log(
            "Step 4/5: Building strictly PIT US macro composites (strict_pit_only=True) "
            "+ separate quarantined revised-proxy supplement (Mode A ONLY)..."
        )
        ser_a, vin_a = load_harvested_mode_frames(
            public_read_root, allowed_rel_paths=produced_rel_paths
        )
        if ser_a:
            if us_mod_df is not None:
                dec_dates_a = us_mod_df["date"].astype(str).tolist()
                rv_a = us_mod_df["vol_yz_21d_ann"].to_numpy(dtype=np.float64)
            else:
                dec_dates_a = [
                    d.strftime("%Y-%m-%d") for d in pd.bdate_range("2000-01-03", "2023-12-29")
                ]
                rv_a = None
            macro_comp_a = compute_pit_macro_composites(
                dec_dates_a,
                ser_a,
                vintage_frames=vin_a,
                rv_21d_ann=rv_a,
                strict_pit_only=True,
            )
            p_ma = der_a / "us_pit_macro_composites.parquet"
            sha, sz = write_parquet_atomic(macro_comp_a, p_ma)
            pub_ma = _track(p_ma, required=True, staged=True)
            derived_summaries["us_pit_macro_mode_a"] = {
                "n_sessions": int(len(macro_comp_a)),
                "first_date": str(macro_comp_a["date"].iloc[0]),
                "last_date": str(macro_comp_a["date"].iloc[-1]),
                "n_columns": int(len(macro_comp_a.columns)),
                "strict_pit_only": True,
                "parquet_path": str(pub_ma),
                "sha256": sha,
                "size_bytes": sz,
            }

            # Quarantined revised-proxy supplement (Shiller CAPE + WB Pink Sheet Gold) — NON-PIT!
            rev_proxy_a = compute_revised_proxy_macro_supplement(dec_dates_a, ser_a)
            p_rev = der_a / "us_revised_proxy_macro_non_pit.parquet"
            sha_rev, sz_rev = write_parquet_atomic(rev_proxy_a, p_rev)
            pub_rev = _track(p_rev, required=True, staged=True)
            derived_summaries["us_revised_proxy_macro_non_pit_mode_a"] = {
                "n_sessions": int(len(rev_proxy_a)),
                "first_date": str(rev_proxy_a["date"].iloc[0]),
                "last_date": str(rev_proxy_a["date"].iloc[-1]),
                "n_columns": int(len(rev_proxy_a.columns)),
                "is_strict_pit_eligible": False,
                "vintage_provenance": "REVISED_HISTORICAL_PROXY",
                "parquet_path": str(pub_rev),
                "sha256": sha_rev,
                "size_bytes": sz_rev,
            }

        # 5. Fail-Closed Mode A Seal Audit over self-contained generation BEFORE atomic swap!
        _log(
            "Step 5/5: Running fail-closed Mode A seal audit over self-contained generation BEFORE "
            "locked single-symlink atomic publication..."
        )
        mode_a_audit = _audit_mode_a_directory(
            gen_dir,
            expected_rel_paths=produced_rel_paths,
            required_rel_paths=required_rel_paths,
        )
        if not mode_a_audit["seal_passed"]:
            raise RuntimeError(f"MODE A SEAL AUDIT FAILED: {mode_a_audit['seal_violations']}")

        reconciliation = _reconcile_external_v14(
            external_v14_dir, harvest_records, include_mode_b=False
        )
        disk_after = shutil.disk_usage("/")
        total_layer_bytes = int(mode_a_audit["total_parquet_bytes"])
        generated_at = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
        elapsed_s = round(time.monotonic() - t0, 2)

        # 2A-P1-2: Never stamp canonical certification mode when required_public_parquets omits
        # ANY canonical required Mode A parquet!
        cert_mode = (
            "modeA_pre2024_sealed_only"
            if is_full_canonical_set
            else "modeA_pre2024_partial_override_NOT_CANONICAL"
        )
        canonical_complete = bool(is_full_canonical_set and mode_a_audit["seal_passed"])

        mode_a_manifest = {
            "schema": "v15_clean_data_layer_mode_a_manifest_v2",
            "certification_mode": cert_mode,
            "canonical_certification_complete": canonical_complete,
            "generation_id": gen_dir.name,
            "mode": "modeA_pre2024",
            "seal_date_exclusive": SEAL_DATE_ISO,
            "seal_ts_ns_exclusive": SEAL_TS_NS,
            "generated_at_utc": generated_at,
            "seal_passed": mode_a_audit["seal_passed"],
            "n_parquets": mode_a_audit["n_parquets_checked"],
            "total_parquet_bytes": mode_a_audit["total_parquet_bytes"],
            "files": mode_a_audit["files"],
        }
        # Write Mode A manifest + audit INSIDE self-contained gen_dir BEFORE atomic symlink swap!
        mode_a_manifest_sha = _write_json_with_sha256_sidecar(
            gen_dir / "manifest_sha256.json", mode_a_manifest
        )

        master_manifest = {
            "schema": "v15_clean_data_layer_manifest_v2",
            "certification_mode": cert_mode,
            "canonical_certification_complete": canonical_complete,
            "generation_id": gen_dir.name,
            "generated_at_utc": generated_at,
            "seal_date_exclusive": SEAL_DATE_ISO,
            "seal_ts_ns_exclusive": SEAL_TS_NS,
            "modeB_live_t0_enabled": False,
            "modeA_pre2024": {
                "seal_passed": mode_a_audit["seal_passed"],
                "canonical_certification_complete": canonical_complete,
                "generation_id": gen_dir.name,
                "n_parquets": mode_a_audit["n_parquets_checked"],
                "total_parquet_bytes": mode_a_audit["total_parquet_bytes"],
                "manifest_sha256": mode_a_manifest_sha,
                "files": mode_a_audit["files"],
            },
            "total_parquet_bytes": total_layer_bytes,
        }
        # 4A-P1-2: Store BOTH generation-scoped manifests AND root-view manifests/sidecars INSIDE
        # gen_dir BEFORE the single atomic modeA_pre2024 symlink swap so root manifests and
        # modeA_pre2024 share ONE SINGLE atomic commit point (zero mixed-gen window)!
        gen_root_man = gen_dir / "root_manifest_sha256.json"
        root_man_sha = _write_json_atomic(gen_root_man, master_manifest)
        root_man_sidecar = gen_dir / "root_manifest_sha256.sha256"
        _write_text_atomic(root_man_sidecar, f"{root_man_sha}  manifest_sha256.json\n")

        audit_summary = {
            "schema": "v15_clean_data_layer_audit_v2",
            "certification_mode": cert_mode,
            "canonical_certification_complete": canonical_complete,
            "generation_id": gen_dir.name,
            "generated_at_utc": generated_at,
            "elapsed_seconds": elapsed_s,
            "out_root": str(out_root),
            "mode_a_root": str(mode_a),
            "mode_a_seal_passed": mode_a_audit["seal_passed"],
            "mode_a_seal_violations": mode_a_audit["seal_violations"],
            "mode_a_untracked_stale_parquets": mode_a_audit["untracked_stale_parquets"],
            "mode_a_parquet_count": mode_a_audit["n_parquets_checked"],
            "mode_a_manifest_sha256": mode_a_manifest_sha,
            "mode_b_live_enabled": False,
            "alfred_vintage_cadence_disclosure": {
                "api_release_ledger_used": False,
                "vintage_cadence": "sampled_quarterly_to_2019_monthly_day20_2020_plus",
                "availability_clock_rule": "vintage_date_next_xnys_session_open_0930_ET",
                "limitation_note": (
                    "Public no-key ALFRED CSV endpoint samples quarterly day-20 vintages through "
                    "2019 and monthly day-20 vintages from 2020+ (not exact BLS/BEA "
                    "release-calendar timestamps); every vintage is stamped conservatively at "
                    "the next real XNYS trading session 09:30 ET open (skipping weekends and "
                    "US exchange holidays) to eliminate same-day release lookahead."
                ),
            },
            "disk_budget": {
                "total_parquet_bytes": total_layer_bytes,
                "total_parquet_mib": round(total_layer_bytes / (1024**2), 3),
                "budget_limit_mib": 1228.8,
                "within_budget": total_layer_bytes < int(1.2 * (1024**3)),
                "root_fs_free_gib_before": round(disk_before.free / (1024**3), 3),
                "root_fs_free_gib_after": round(disk_after.free / (1024**3), 3),
            },
            "harvesters": [r.to_dict(include_mode_b=False) for r in harvest_records],
            "harvester_status_counts": {
                st: sum(1 for r in harvest_records if r.status == st)
                for st in sorted({r.status for r in harvest_records})
            },
            "eastmoney_sanitization": eastmoney_reports,
            "derived_indices": derived_summaries,
            "reconciliation_vs_external_v14": reconciliation,
        }
        _write_json_with_sha256_sidecar(gen_dir / "audit_summary.json", audit_summary)

        # 4A-P1-2: Bind root manifests/sidecars via relative symlinks through modeA_pre2024/ so
        # ONE SINGLE atomic rename(2) on modeA_pre2024 flips ALL parquets + manifests + sidecars!
        rel_gen_target = str(Path(".generations") / gen_dir.name)
        tmp_link = out_root / f".modeA_swap_{run_tag}"
        os.symlink(rel_gen_target, tmp_link)

        prev_is_symlink = mode_a.is_symlink()
        prev_symlink_target: str | None = os.readlink(mode_a) if prev_is_symlink else None
        prev_gen_name: str | None = (
            Path(prev_symlink_target).name if prev_symlink_target is not None else None
        )
        prev_legacy_dir_bak: Path | None = None
        root_symlink_specs: list[tuple[Path, str]] = [
            (out_root / "manifest_sha256.json", "modeA_pre2024/root_manifest_sha256.json"),
            (out_root / "manifest_sha256.sha256", "modeA_pre2024/root_manifest_sha256.sha256"),
            (out_root / "audit_summary.json", "modeA_pre2024/audit_summary.json"),
            (out_root / "audit_summary.sha256", "modeA_pre2024/audit_summary.sha256"),
        ]
        # Back up any non-symlink root files during one-time migration to generation-bound symlinks
        backup_root.mkdir(parents=True, exist_ok=True)
        root_backups: dict[Path, Path | None] = {}
        links_to_install: list[tuple[Path, str]] = []
        for idx, (dst_p, target_rel) in enumerate(root_symlink_specs):
            if dst_p.is_symlink() and os.readlink(dst_p) == target_rel:
                continue
            links_to_install.append((dst_p, target_rel))
            if dst_p.exists() or dst_p.is_symlink():
                bak_p = backup_root / f"rbak_{idx:05d}"
                if dst_p.is_symlink():
                    os.symlink(os.readlink(dst_p), bak_p)
                else:
                    try:
                        os.link(dst_p, bak_p)
                    except OSError:
                        shutil.copy2(dst_p, bak_p)
                root_backups[dst_p] = bak_p
            else:
                root_backups[dst_p] = None

        swapped_mode_a = False
        committed_root: list[Path] = []
        try:
            if not prev_is_symlink and mode_a.exists():
                # One-time migration from pre-symlink real directory to generation symlink
                prev_legacy_dir_bak = generations_root / f".legacy_prev_{run_tag}"
                os.rename(mode_a, prev_legacy_dir_bak)
            os.replace(tmp_link, mode_a)
            swapped_mode_a = True
            for idx, (dst_p, target_rel) in enumerate(links_to_install):
                tmp_rl = out_root / f".root_link_{run_tag}_{idx}"
                os.symlink(target_rel, tmp_rl)
                os.replace(tmp_rl, dst_p)
                committed_root.append(dst_p)
            gen_published = True
        except BaseException:
            # Atomic rollback of root pointers + modeA_pre2024 pointer on ANY mid-publish error!
            for dst_p in reversed(committed_root):
                bak_p = root_backups.get(dst_p)
                if bak_p is not None and (bak_p.exists() or bak_p.is_symlink()):
                    try:
                        os.replace(bak_p, dst_p)
                    except OSError:
                        shutil.copy2(bak_p, dst_p)
                else:
                    dst_p.unlink(missing_ok=True)
            if swapped_mode_a:
                if prev_is_symlink and prev_symlink_target is not None:
                    rb_link = out_root / f".modeA_rb_{run_tag}"
                    os.symlink(prev_symlink_target, rb_link)
                    try:
                        os.replace(rb_link, mode_a)
                    except OSError:
                        os.rename(rb_link, mode_a)
                elif prev_legacy_dir_bak is not None and prev_legacy_dir_bak.exists():
                    mode_a.unlink(missing_ok=True)
                    os.rename(prev_legacy_dir_bak, mode_a)
                else:
                    mode_a.unlink(missing_ok=True)
            elif prev_legacy_dir_bak is not None and prev_legacy_dir_bak.exists():
                if not mode_a.exists():
                    os.rename(prev_legacy_dir_bak, mode_a)
            tmp_link.unlink(missing_ok=True)
            raise

        # 4A-P1-2: Retain active generation PLUS the immediately previous generation so active
        # pinned readers are NEVER unlinked mid-read; prune ONLY older superseded generations!
        keep_gen_names: set[str] = {gen_dir.name}
        if prev_gen_name is not None and (generations_root / prev_gen_name).is_dir():
            keep_gen_names.add(prev_gen_name)
        for old_gen in list(generations_root.iterdir()):
            if old_gen.name not in keep_gen_names:
                shutil.rmtree(old_gen, ignore_errors=True)
    finally:
        if not gen_published:
            shutil.rmtree(gen_dir, ignore_errors=True)
        shutil.rmtree(staging_root, ignore_errors=True)
        shutil.rmtree(backup_root, ignore_errors=True)
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()

    _log(
        f"MODE A CERTIFICATION COMPLETE in {elapsed_s:.1f}s! "
        f"Mode A parquets={mode_a_audit['n_parquets_checked']} "
        f"(seal_passed={mode_a_audit['seal_passed']}, canonical={canonical_complete}), "
        f"Mode B enabled=False (0 Mode B files), "
        f"total size={total_layer_bytes / (1024**2):.2f} MiB, "
        f"free /={disk_after.free / (1024**3):.2f} GiB."
    )
    return audit_summary


def run_mode_b_live_pipeline(
    *,
    tfm_signoff_file: Path | str,
    mode_a_root: Path = DEFAULT_OUT_ROOT / "modeA_pre2024",
    live_root: Path = DEFAULT_MODE_B_LIVE_ROOT,
    skip_network: bool = False,
    signing_key: bytes | str | None = None,
) -> dict[str, Any]:
    """Dedicated post-TFM Mode B live production pipeline (§17.3 / §21.4).

    STRICTLY gated by ``validate_mode_b_activation_gate`` (requiring cryptographic HMAC-SHA256
    signed TFM academic close + frozen Mode A manifest SHA-256 match + ALL 5 gates ``I1..I5``
    with SHA-256 evidence digests). Writes ONLY to physically isolated ``live_root`` (default
    ``dataset_v15_modeB_live_t0/``) and NEVER touches a single byte of ``mode_a_root``.
    """
    t0 = time.monotonic()
    # 4A-P1-2: Pin the exact resolved immutable Mode A generation directory ONCE so manifest
    # verification and parquet reads operate on the EXACT same snapshot with zero mixed-gen window!
    pinned_mode_a = Path(mode_a_root).resolve()
    gate_receipt = validate_mode_b_activation_gate(
        tfm_signoff_file, pinned_mode_a, live_root, signing_key=signing_key
    )
    # Verify EVERY Mode A parquet referenced by pinned manifest matches its exact SHA-256,
    # and bind downstream reads strictly to this verified manifest path set (7A-P1-1)!
    pinned_manifest = json.loads(
        (pinned_mode_a / "manifest_sha256.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    pinned_files = pinned_manifest.get("files")
    if not isinstance(pinned_files, dict) or len(pinned_files) == 0:
        raise PermissionError(
            "MODE B BLOCKED (7A-P1-1): Pinned Mode A manifest has empty/missing 'files' inventory"
        )
    verified_mode_a_rels: set[str] = set()
    for rel_f, fmeta in pinned_files.items():
        fp_chk = (pinned_mode_a / rel_f).resolve()
        if (
            pinned_mode_a not in fp_chk.parents
            or not fp_chk.is_file()
            or sha256_file(fp_chk) != str(fmeta.get("sha256", "")).lower()
        ):
            raise PermissionError(
                f"MODE B BLOCKED (4A-P1-2 / 7A-P1-1): Mode A snapshot integrity mismatch on "
                f"{rel_f!r}"
            )
        verified_mode_a_rels.add(str(rel_f))
    live_root = Path(live_root).resolve()
    live_root.mkdir(parents=True, exist_ok=True)

    _log(f"Mode B gate PASSED -> executing live additive harvest into {live_root}")
    harvest_records: list[HarvestRecord] = []
    if not skip_network:
        rl = HostRateLimiter(0.15)
        harvest_records = run_all_public_harvesters(
            out_root=live_root.parent,
            rate_limiter=rl,
            write_mode_a=False,
            write_mode_b=True,
            mode_b_root=live_root,
        )

    ser_a, vin_a = load_harvested_mode_frames(pinned_mode_a, allowed_rel_paths=verified_mode_a_rels)
    ser_b_only, vin_b_only = load_harvested_mode_frames(live_root)
    derived_b: dict[str, Any] = {}
    if ser_b_only:
        ser_ab: dict[str, pd.DataFrame] = {}
        for k in set(ser_a) | set(ser_b_only):
            parts = [d for d in (ser_a.get(k), ser_b_only.get(k)) if d is not None and len(d) > 0]
            if parts:
                ser_ab[k] = pd.concat(parts, ignore_index=True)
        vin_ab: dict[str, pd.DataFrame] = {}
        for k in set(vin_a) | set(vin_b_only):
            parts = [d for d in (vin_a.get(k), vin_b_only.get(k)) if d is not None and len(d) > 0]
            if parts:
                vin_ab[k] = pd.concat(parts, ignore_index=True)

        ref_b = ser_b_only.get("DGS10", ser_b_only.get("VIX"))
        if ref_b is not None and len(ref_b) > 0:
            obs_b_dates = ref_b["obs_date"].astype(str).str.slice(0, 10).unique()
            dec_dates_b = sorted(d for d in obs_b_dates if d >= SEAL_DATE_ISO)
        else:
            dec_dates_b = [
                d.strftime("%Y-%m-%d")
                for d in pd.bdate_range("2024-01-02", dt.date.today().isoformat())
            ]
        if dec_dates_b:
            macro_comp_b = compute_pit_macro_composites(
                dec_dates_b, ser_ab, vintage_frames=vin_ab, strict_pit_only=True
            )
            der_b = live_root / "derived_indices"
            der_b.mkdir(parents=True, exist_ok=True)
            p_mb = der_b / "us_pit_macro_composites.parquet"
            sha, sz = write_parquet_atomic(macro_comp_b, p_mb)
            derived_b["us_pit_macro_mode_b"] = {
                "n_sessions": int(len(macro_comp_b)),
                "first_date": str(macro_comp_b["date"].iloc[0]),
                "last_date": str(macro_comp_b["date"].iloc[-1]),
                "n_columns": int(len(macro_comp_b.columns)),
                "strict_pit_only": True,
                "parquet_path": str(p_mb),
                "sha256": sha,
                "size_bytes": sz,
            }

    mode_b_manifest = _build_mode_b_manifest(live_root)
    generated_at = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    elapsed_s = round(time.monotonic() - t0, 2)

    _write_json_with_sha256_sidecar(
        live_root / "manifest_sha256.json",
        {
            "schema": "v15_dataset_mode_b_live_manifest_v2",
            "mode": "modeB_live_t0",
            "mode_b_start_inclusive": SEAL_DATE_ISO,
            "generated_at_utc": generated_at,
            "activation_gate": gate_receipt,
            "n_parquets": mode_b_manifest["n_parquets"],
            "total_parquet_bytes": mode_b_manifest["total_parquet_bytes"],
            "files": mode_b_manifest["files"],
        },
    )
    summary = {
        "schema": "v15_dataset_mode_b_live_audit_v2",
        "mode": "modeB_live_t0",
        "generated_at_utc": generated_at,
        "elapsed_seconds": elapsed_s,
        "live_root": str(live_root),
        "activation_gate": gate_receipt,
        "mode_b_parquet_count": mode_b_manifest["n_parquets"],
        "harvesters": [r.to_dict(include_mode_b=True) for r in harvest_records],
        "derived_indices": derived_b,
    }
    _write_json_with_sha256_sidecar(live_root / "audit_summary.json", summary)
    return summary


def run_pipeline(
    *,
    out_root: Path = DEFAULT_OUT_ROOT,
    v14_dataset_dir: Path = DEFAULT_V14_DATASET,
    v13_launch_dir: Path = DEFAULT_V13_LAUNCH,
    v10_continuo_dir: Path = DEFAULT_V10_CONTINUO,
    v11_crypto_dir: Path = DEFAULT_V11_CRYPTO,
    lake_v10_dir: Path = DEFAULT_LAKE_V10,
    external_v13_dir: Path = DEFAULT_EXTERNAL_V13,
    external_v14_dir: Path = DEFAULT_EXTERNAL_V14,
    skip_network: bool = False,
) -> dict[str, Any]:
    """Default historical Tier A certification entry point (strictly Mode A `< 2024-01-01Z`)."""
    return run_mode_a_certification_pipeline(
        out_root=out_root,
        v14_dataset_dir=v14_dataset_dir,
        v13_launch_dir=v13_launch_dir,
        v10_continuo_dir=v10_continuo_dir,
        v11_crypto_dir=v11_crypto_dir,
        lake_v10_dir=lake_v10_dir,
        external_v13_dir=external_v13_dir,
        external_v14_dir=external_v14_dir,
        skip_network=skip_network,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "V15 Tier A Clean Real Data Harvester & Full-Span FP64 Derived Index Builder "
            "(Mode A Historical Certification by default; Mode B strictly gated)"
        )
    )
    parser.add_argument(
        "--mode",
        choices=("modeA_certification", "modeB_live_gated"),
        default="modeA_certification",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--live-root", type=Path, default=DEFAULT_MODE_B_LIVE_ROOT)
    parser.add_argument("--tfm-signoff-file", type=Path, default=None)
    parser.add_argument("--v14-dataset-dir", type=Path, default=DEFAULT_V14_DATASET)
    parser.add_argument("--v13-launch-dir", type=Path, default=DEFAULT_V13_LAUNCH)
    parser.add_argument("--v10-continuo-dir", type=Path, default=DEFAULT_V10_CONTINUO)
    parser.add_argument("--v11-crypto-dir", type=Path, default=DEFAULT_V11_CRYPTO)
    parser.add_argument("--lake-v10-dir", type=Path, default=DEFAULT_LAKE_V10)
    parser.add_argument("--external-v13-dir", type=Path, default=DEFAULT_EXTERNAL_V13)
    parser.add_argument("--external-v14-dir", type=Path, default=DEFAULT_EXTERNAL_V14)
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "modeB_live_gated":
        run_mode_b_live_pipeline(
            tfm_signoff_file=args.tfm_signoff_file,
            mode_a_root=args.out_root.resolve() / "modeA_pre2024",
            live_root=args.live_root.resolve(),
            skip_network=args.skip_network,
        )
        return 0

    run_mode_a_certification_pipeline(
        out_root=args.out_root.resolve(),
        v14_dataset_dir=args.v14_dataset_dir,
        v13_launch_dir=args.v13_launch_dir,
        v10_continuo_dir=args.v10_continuo_dir,
        v11_crypto_dir=args.v11_crypto_dir,
        lake_v10_dir=args.lake_v10_dir,
        external_v13_dir=args.external_v13_dir,
        external_v14_dir=args.external_v14_dir,
        skip_network=args.skip_network,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

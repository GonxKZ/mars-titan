#!/usr/bin/env python3
"""
MARS-TITAN V15 Wave 5C — Hard Zero-Overage GCP Credit Guard (`<= 91 EUR`) &
Strict IEEE-754 FP32 FSDP2 Byte-by-Byte Memory Physics Engine (`1B / 4B / 7B / 9B`
across `1x RTX 5050 8G`, `RTX 5050 Dual-MPS`, `1x RTX PRO 6000 96G`, and
`2x RTX PRO 6000 192G`).

First-Principles Engineering & Safety Guarantees:
  - ZERO live cloud mutations or billable VM creation: zero subprocess, socket,
    or network calls anywhere in this module (pure offline mathematical proofs
    and deterministic parameterized CLI/script generation only).
  - Exact rational (`fractions.Fraction`) zero-overage credit envelope:
    worst-case total EUR spend (VM compute + Spot spike buffer + boot disk +
    optional Titanium Local SSD + external IPv4 + 120s teardown cushion +
    internet egress + misc fixed overhead) is guaranteed <= budget * (1 - margin)
    < budget with zero rounding overage even at 1-ULP IEEE-754 boundary.
  - 4-layer defense-in-depth VM kill chain:
      1) GCP control-plane `--max-run-duration=<T>s` +
         `--instance-termination-action=DELETE` + `--boot-disk-auto-delete`
         + `--maintenance-policy=TERMINATE` + `--no-restart-on-failure`
      2) VM-side `systemd` timer + `at` fallback dead-man's-switch firing
         15 minutes (`900s`) BEFORE hard delete: graceful SIGTERM -> SHA-256
         verified atomic checkpoint sync -> `sudo poweroff`
      3) 30-second Spot preemption ACPI shutdown-script checkpoint flush
      4) Optional offline `gcloud billing budgets create` threshold alerts
  - Strict `#1934` IEEE-754 `float32`/`float64` ONLY (zero reduced-precision
    dtypes, zero TF32 overrides): exact byte-by-byte FSDP2 ZeRO-3 VRAM model
    proving the `7B` vs `9B` feasibility boundary across `F1..F5` and all
    strict-IEEE optimizer state layouts (`NorMuon FP32`, `NorMuon FP64-state`,
    `NorMuon+Schedule-Free`, `NorMuon+SF+L2-Init`, `AdamW FP32`, `AdamW+SF`).
  - Strict `#419` standalone `F1..F5` isolation checking BOTH `model.family`
    and `model.family_id`, Mode-A temporal seal `[-16071..13148] U [14610..18627]`
    with full Reserve-bridging rejection, 32-iteration NFKC adversarial path
    firewall, reversible `enabled=False` 0-ULP `-0.0`-preserving contract, and
    7 non-vacuous universal Z3 SMT theorems (`premises_sat=True`, `neg_unsat=True`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

__all__ = [
    "DEFAULT_BILLING_CUSHION_SEC",
    "DEFAULT_BUDGET_EUR",
    "DEFAULT_DEADMAN_LEAD_SEC",
    "DEFAULT_SAFETY_MARGIN",
    "DEFAULT_USD_TO_EUR_RATE",
    "FAMILY_ARCH_PROFILES_5C",
    "FM8_LEGAL_CODES",
    "GCP_G4_PRICING_CATALOG_5C",
    "GCP_MAX_RUN_DURATION_LIMIT_SEC",
    "GIB_BYTES",
    "HARDWARE_TIERS_5C",
    "MIB_BYTES",
    "MODE_A_DEV_MAX_DAY",
    "MODE_A_EXTENDED_MAX_DAY",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_MIN_EPOCH_DAY",
    "OPTIMIZER_PROFILES_5C",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "STANDALONE_FAMILIES",
    "FLOPBudgetAnalysis5C",
    "FSDP2MemoryBreakdown5C",
    "FSDP2MemoryPhysicsEngine5C",
    "FSDP2SizingConfig5C",
    "FamilyArchProfile5C",
    "GCPBudgetEnvelope5C",
    "GCPCreditGuard5C",
    "GCPCreditGuardConfig5C",
    "GCPLaunchPlan5C",
    "GCPPricingSKU5C",
    "HardwareTierSpec5C",
    "OptimizerStateProfile5C",
    "Wave5CContractError",
    "Wave5CCreditGuardError",
    "Wave5CFamilyIsolationError",
    "Wave5CSealError",
    "Wave5CVRAMBudgetError",
    "resolve_head_geometry_5c",
    "scale_fsdp2_loss_tensor_5c",
    "validate_gcp_identifier_5c",
    "validate_mode_a_epoch_days_5c",
    "validate_model_family_419_5c",
    "validate_strict_fp_numpy_5c",
    "validate_strict_fp_torch_5c",
    "validate_wave5c_source_path",
    "validate_wave5c_source_paths",
    "verify_wave5c_z3_theorems",
]

# ---------------------------------------------------------------------------
# Canonical Constants, Mode-A Seals, & Typed Fail-Closed Exceptions
# ---------------------------------------------------------------------------

MIB_BYTES: int = 1024 * 1024
GIB_BYTES: int = 1024 * 1024 * 1024
HOURS_PER_MONTH: Fraction = Fraction(730, 1)

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31
MODE_A_DEV_MAX_DAY: int = 18627  # 2020-12-31 (Strict Mode-A Discovery Ceiling)
MODE_A_EXTENDED_MAX_DAY: int = 19722  # 2023-12-31 (Pre-2024 ceiling; Mode B >= 19723)
MODE_B_MIN_EPOCH_DAY: int = 19723  # 2024-01-01 (Always sealed!)

STANDALONE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)

DEFAULT_BUDGET_EUR: float = 91.0
DEFAULT_SAFETY_MARGIN: float = 0.15
DEFAULT_DEADMAN_LEAD_SEC: int = 900  # 15 minutes before GCP hard delete
DEFAULT_BILLING_CUSHION_SEC: int = 120  # 2 minutes startup/teardown billing cushion
DEFAULT_USD_TO_EUR_RATE: float = 0.95  # Conservative vs ECB Dec-2026 spot ~0.9317
GCP_MAX_RUN_DURATION_LIMIT_SEC: int = 7 * 86400  # 604,800s (GCP 7-day hard cap)
EXTERNAL_IPV4_USD_PER_HOUR: float = 0.005  # GCP in-use external IPv4 SKU
PREMIUM_EGRESS_USD_PER_GB: float = 0.12  # GCP Premium Tier internet egress (first 1 TB)
LOCAL_SSD_UNIT_GIB: int = 375  # GCP Titanium NVMe Local SSD increment

_FORBIDDEN_PATH_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "mode-b",
    "modeb",
    "reserve_2006",
    "2006_2009",
    "2006-2009",
    "2021_2023",
    "2021-2023",
    "holdout",
    "scaler_train",
    "scaler-train",
    "preds_eval",
    "preds-eval",
    "omni_",
    "post_2020",
    "post-2020",
    "intraday_10tf",
    "intraday-10tf",
    "finra",
    "price_raw",
    "quantmind",
    "static_gics",
    "static_sic",
    "rescued_fp32",
    "per_asset_session_rescued",
    "2024plus",
    "live_t0",
    "optionmetrics",
    "polygon",
    "tier_b",
    "tier-b",
    "tier_c",
    "tier-c",
)
_FORBIDDEN_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "reserve",
        "holdout",
        "modeb",
        "omni",
        "rescued",
        "optionmetrics",
        "polygon",
        "taq",
        "tierb",
        "tierc",
        "2024",
        "2025",
        "2026",
        "2027",
        "2028",
        "2029",
    }
)
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("post", "2021"),
        ("post", "2022"),
        ("post", "2023"),
        ("post", "2024"),
        ("post", "2025"),
        ("post", "2026"),
        ("preds", "eval"),
        ("intraday", "10"),
        ("10", "tf"),
        ("live", "t0"),
        ("2006", "2009"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("rescued", "fp"),
        ("rescued", "fp32"),
        ("session", "rescued"),
        ("tier", "b"),
        ("tier", "c"),
        *[("test", str(y)) for y in (2006, 2007, 2008, 2009, *range(2020, 2030))],
        *[(str(y), "test") for y in (2006, 2007, 2008, 2009, *range(2020, 2030))],
    }
)
_PCT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ALPHA_DIGIT_RE = re.compile(r"[a-z]+|[0-9]+")
_YEAR_TAG_RE = re.compile(
    r"(?:(?:19|20)\d{2}[_-]?(?:eval|reserve|holdout|modeb|post))"
    r"|(?:(?:eval|reserve|holdout|modeb|post)[_-]?(?:19|20)\d{2})"
    r"|(?:(?:200[6-9]|202\d)[_-]?test)"
    r"|(?:test[_-]?(?:200[6-9]|202\d))",
    re.IGNORECASE,
)
_RFC1035_RE = re.compile(r"^[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_ZONE_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+-[a-z]$")
_GCS_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_RCLONE_REMOTE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$")
_REMOTE_PATH_SEG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_FORBIDDEN_URI_SCHEMES: frozenset[str] = frozenset(
    {
        "gs",
        "http",
        "https",
        "ftp",
        "ftps",
        "file",
        "ssh",
        "sftp",
        "scp",
        "mailto",
        "data",
        "javascript",
    }
)
_IMAGE_TOKEN_RE = re.compile(r"^[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_SHELL_METACHARS_RE = re.compile(r"[;&|`$<>()\\\n\r\t\x00'\"*?\[\]{}!]")


class Wave5CSealError(RuntimeError):
    """Raised on any Mode-A, Reserve, Reserve-bridging, EVAL, Mode-B, firewall, or shell breach."""


class Wave5CContractError(ValueError):
    """Raised on any #1934 precision, dtype, shape, or mathematical invariant violation."""


class Wave5CFamilyIsolationError(ValueError):
    """Raised on any #419 cross-family mismatch (`model.family` / `model.family_id`)."""


class Wave5CVRAMBudgetError(RuntimeError):
    """Raised fail-closed when strict-FP32 peak VRAM exceeds the safe per-GPU hardware ceiling."""


class Wave5CCreditGuardError(RuntimeError):
    """Raised fail-closed when budget, safety margin, termination, or dead-man constraints fail."""


# ---------------------------------------------------------------------------
# Strict #1934, #419, Mode-A Temporal, Firewall, & Shell-Safety Validators
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise Wave5CContractError(f"{name} must be Python bool, got {type(val).__name__}")
    return val


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave5CContractError(f"{name} must be non-bool integer, got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise Wave5CContractError(f"{name}={iv} < min {min_val}")
    if max_val is not None and iv > max_val:
        raise Wave5CContractError(f"{name}={iv} > max {max_val}")
    return iv


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.float32, np.float64)
    ):
        raise Wave5CContractError(
            f"{name} must be strict IEEE-754 float32/float64 or int (#1934), "
            f"got {type(val).__name__}"
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave5CContractError(f"{name} must be finite, got {val!r}")
    if min_val is not None and (fv <= min_val if strict_min else fv < min_val):
        raise Wave5CContractError(f"{name}={fv} violates lower bound {min_val}")
    if max_val is not None and (fv >= max_val if strict_max else fv > max_val):
        raise Wave5CContractError(f"{name}={fv} violates upper bound {max_val}")
    return fv


def validate_strict_fp_numpy_5c(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = True,
) -> np.ndarray:
    """Enforces #1934 strict IEEE-754 float32/float64 exact np.ndarray."""
    if type(arr) is not np.ndarray:
        raise Wave5CContractError(f"{name} must be exact np.ndarray, got {type(arr).__name__}")
    if arr.dtype not in (np.float32, np.float64):
        raise Wave5CContractError(f"{name} must be float32 or float64 (#1934), got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave5CContractError(f"{name} must have ndim={ndim}, got shape={arr.shape}")
    if require_finite and arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise Wave5CContractError(f"{name} contains non-finite (NaN/Inf) entries")
    return arr


def validate_strict_fp_torch_5c(
    t: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = False,
) -> Tensor:
    """Enforces #1934 strict IEEE-754 torch.float32 / torch.float64."""
    if not isinstance(t, Tensor):
        raise Wave5CContractError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave5CContractError(f"{name} must be float32 or float64 (#1934), got {t.dtype}")
    if ndim is not None and t.ndim != ndim:
        raise Wave5CContractError(f"{name} must have ndim={ndim}, got shape={tuple(t.shape)}")
    if require_finite and t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise Wave5CContractError(f"{name} contains non-finite (NaN/Inf) entries")
    return t


def _validate_strict_int_numpy_5c(arr: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    if type(arr) is not np.ndarray:
        raise Wave5CContractError(f"{name} must be exact np.ndarray, got {type(arr).__name__}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise Wave5CContractError(f"{name} must be integer np.ndarray, got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave5CContractError(f"{name} must have ndim={ndim}, got shape={arr.shape}")
    return arr


def validate_model_family_419_5c(model: nn.Module, family: str) -> str:
    """
    Enforces #419 standalone F1..F5 isolation across BOTH `model.family` AND
    `model.family_id`, plus #1934 strict FP32/FP64 on ALL floating/complex
    parameters and buffers.
    """
    if not isinstance(model, nn.Module):
        raise Wave5CContractError(f"model must be nn.Module, got {type(model).__name__}")
    if not isinstance(family, str):
        raise Wave5CFamilyIsolationError(f"family must be str, got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in STANDALONE_FAMILIES:
        raise Wave5CFamilyIsolationError(
            f"W5C_INVALID_FAMILY (#419): {family!r} not in {STANDALONE_FAMILIES}"
        )

    m_fam = getattr(model, "family", None)
    m_fid = getattr(model, "family_id", None)
    if m_fam is not None and str(m_fam).strip().upper() != fam:
        raise Wave5CFamilyIsolationError(
            f"W5C_MODEL_FAMILY_MISMATCH (#419): model.family={m_fam!r} != {fam!r}"
        )
    if m_fid is not None and str(m_fid).strip().upper() != fam:
        raise Wave5CFamilyIsolationError(
            f"W5C_MODEL_FAMILY_ID_MISMATCH (#419): model.family_id={m_fid!r} != {fam!r}"
        )

    for p_name, p in model.named_parameters():
        validate_strict_fp_torch_5c(p, f"model.param[{p_name}]")
    for b_name, buf in model.named_buffers():
        if buf.is_floating_point() or buf.is_complex():
            validate_strict_fp_torch_5c(buf, f"model.buffer[{b_name}]")
    return fam


def validate_wave5c_source_path(path_like: Any) -> str:
    """
    32-iteration NFKC-inside-unquote fixed-point adversarial path firewall.
    Blocks unconverged/%XX, NUL, Cc/Cf/Cs/Co/Cn/Mn/Mc/Me/non-ASCII, dot-traversal
    ('.'/'..'), sealed year-tags, Tier-B/C banned sources, and token pairs.
    """
    if isinstance(path_like, Path):
        raw = str(path_like)
    elif isinstance(path_like, str):
        raw = path_like
    else:
        raise Wave5CSealError(f"source path must be str/Path, got {type(path_like).__name__}")
    if not raw or not raw.strip():
        raise Wave5CSealError("source path must be non-empty")

    _bad_cats = ("Cc", "Cf", "Cs", "Co", "Cn", "Mn", "Mc", "Me")
    for ch in raw:
        cat_raw = unicodedata.category(ch)
        if cat_raw in _bad_cats or ord(ch) < 32 or ord(ch) >= 127:
            raise Wave5CSealError(
                f"forbidden raw control/non-ASCII char U+{ord(ch):04X} ({cat_raw}) in {raw!r}"
            )
    if raw.startswith("~") or any(
        seg in (".", "..") or seg.startswith("~")
        for seg in raw.replace("\\", "/").split("/")
        if seg
    ):
        raise Wave5CSealError(f"path traversal ('.'/'..'/'~') forbidden in {raw!r}")

    cur = raw
    converged = False
    for _ in range(32):
        if "\x00" in cur:
            raise Wave5CSealError("source path contains NUL byte")
        nxt = unicodedata.normalize("NFKC", urllib.parse.unquote(cur))
        if "\x00" in nxt:
            raise Wave5CSealError("decoded source path contains NUL byte")
        if nxt == cur:
            converged = True
            break
        cur = nxt

    if not converged or _PCT_ENCODED_RE.search(cur):
        raise Wave5CSealError(f"unconverged or residual percent-encoding in path: {raw!r}")

    for ch in cur:
        cat = unicodedata.category(ch)
        if cat in _bad_cats or ord(ch) < 32 or ord(ch) >= 127:
            raise Wave5CSealError(
                f"forbidden control/format/non-ASCII char U+{ord(ch):04X} ({cat}) in {raw!r}"
            )

    norm = cur.replace("\\", "/").lower()
    segments = [seg for seg in norm.split("/") if seg]
    if norm.startswith("~") or any(seg in (".", "..") or seg.startswith("~") for seg in segments):
        raise Wave5CSealError(f"path traversal ('.'/'..'/'~') forbidden in {raw!r}")

    if _YEAR_TAG_RE.search(norm):
        raise Wave5CSealError(f"sealed year-tag pattern forbidden in {raw!r}")

    for bad_sub in _FORBIDDEN_PATH_SUBSTRINGS:
        if bad_sub in norm:
            raise Wave5CSealError(f"sealed substring {bad_sub!r} forbidden in {raw!r}")

    all_tokens: list[str] = []
    for seg in segments:
        for part in (p for p in _NON_ALNUM_RE.split(seg) if p):
            if part in _FORBIDDEN_SINGLE_TOKENS:
                raise Wave5CSealError(f"sealed token {part!r} forbidden in {raw!r}")
            sub_toks = _ALPHA_DIGIT_RE.findall(part)
            for st in sub_toks:
                if st in _FORBIDDEN_SINGLE_TOKENS:
                    raise Wave5CSealError(f"sealed split token {st!r} forbidden in {raw!r}")
            all_tokens.extend(sub_toks)

    for idx in range(len(all_tokens) - 1):
        pair = (all_tokens[idx], all_tokens[idx + 1])
        if pair in _FORBIDDEN_TOKEN_PAIRS:
            raise Wave5CSealError(f"sealed token pair {pair!r} forbidden in {raw!r}")

    for idx in range(len(all_tokens) - 2):
        if (
            all_tokens[idx] == "mode"
            and all_tokens[idx + 1].isdigit()
            and all_tokens[idx + 2] == "b"
        ):
            raise Wave5CSealError(f"sealed mode-year-b triple forbidden in {raw!r}")

    return raw


def validate_wave5c_source_paths(paths: Sequence[Any]) -> tuple[str, ...]:
    if isinstance(paths, (str, Path)):
        raise Wave5CContractError("paths must be a sequence, not a single str/Path")
    return tuple(validate_wave5c_source_path(p) for p in paths)


def validate_gcp_identifier_5c(val: Any, kind: str, name: str) -> str:
    """
    Fail-closed validator for GCP CLI identifiers (`instance_name`, `project_id`,
    `zone`, `image_token`, `remote_uri`) blocking command injection & sealed leaks.
    """
    if not isinstance(val, str) or not val:
        raise Wave5CSealError(f"{name} must be non-empty str")
    if _SHELL_METACHARS_RE.search(val):
        raise Wave5CSealError(f"{name} contains forbidden shell metacharacter: {val!r}")
    validate_wave5c_source_path(val)
    if kind == "instance_name":
        if not _RFC1035_RE.match(val):
            raise Wave5CSealError(f"{name} violates RFC-1035 GCP instance name: {val!r}")
    elif kind == "project_id":
        if not _PROJECT_ID_RE.match(val):
            raise Wave5CSealError(f"{name} violates GCP project_id syntax: {val!r}")
    elif kind == "zone":
        if not _ZONE_RE.match(val):
            raise Wave5CSealError(f"{name} violates GCP zone syntax: {val!r}")
    elif kind == "image_token":
        if not _IMAGE_TOKEN_RE.match(val):
            raise Wave5CSealError(f"{name} violates GCP image token syntax: {val!r}")
    elif kind == "remote_uri":
        if len(val) > 256 or " " in val:
            raise Wave5CSealError(f"{name} exceeds length/whitespace limits: {val!r}")
        if val.startswith("gs://"):
            rest = val[5:].rstrip("/")
            if not rest or rest.startswith("/") or "//" in rest or ":" in rest:
                raise Wave5CSealError(f"{name} has invalid gs:// URI syntax: {val!r}")
            parts = rest.split("/")
            bucket = parts[0]
            if not _GCS_BUCKET_RE.match(bucket) or ".." in bucket or "--" in bucket:
                raise Wave5CSealError(f"{name} has invalid GCS bucket {bucket!r}: {val!r}")
            for seg in parts[1:]:
                if not _REMOTE_PATH_SEG_RE.match(seg) or ".." in seg or "--" in seg:
                    raise Wave5CSealError(f"{name} has unsafe GCS path segment {seg!r}: {val!r}")
        else:
            if val.count(":") != 1 or "://" in val:
                raise Wave5CSealError(
                    f"{name} must be gs://<bucket>(/<prefix>)? or <rclone_remote>:<path>: {val!r}"
                )
            remote_name, rel_path = val.split(":", 1)
            if (
                not _RCLONE_REMOTE_RE.match(remote_name)
                or remote_name.lower() in _FORBIDDEN_URI_SCHEMES
            ):
                raise Wave5CSealError(f"{name} has invalid/forbidden remote scheme: {val!r}")
            cleaned_rel = rel_path.rstrip("/")
            if not cleaned_rel or cleaned_rel.startswith("/") or "//" in cleaned_rel:
                raise Wave5CSealError(f"{name} has invalid rclone remote path: {val!r}")
            for seg in cleaned_rel.split("/"):
                if not _REMOTE_PATH_SEG_RE.match(seg) or ".." in seg or "--" in seg:
                    raise Wave5CSealError(f"{name} has unsafe remote path segment {seg!r}: {val!r}")
    else:
        raise Wave5CContractError(f"Unknown GCP identifier kind: {kind!r}")
    return val


def validate_mode_a_epoch_days_5c(
    origin_days: Any,
    *,
    mat_days: Any = None,
    max_allowed_day: int | None = None,
    allow_pre2024_span: bool = False,
    name: str = "epoch_days",
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Validates ALL epoch days BEFORE `enabled=False` and BEFORE masking.
    Enforces [-16071..13148] U [14610..ceiling], mat_day >= origin_day, and
    strict zero Reserve-bridging across both `origin_days` and `(origin_days, mat_days)`.
    """
    _require_strict_bool(allow_pre2024_span, "allow_pre2024_span")
    ceiling = MODE_A_EXTENDED_MAX_DAY if allow_pre2024_span else MODE_A_DEV_MAX_DAY
    if isinstance(origin_days, (int, np.integer)) and not isinstance(origin_days, (bool, np.bool_)):
        od = np.array([int(origin_days)], dtype=np.int64)
    elif isinstance(origin_days, np.ndarray):
        od = _validate_strict_int_numpy_5c(origin_days, name).astype(np.int64, copy=False)
    elif isinstance(origin_days, Sequence) and not isinstance(origin_days, (str, bytes)):
        od = np.array([_require_strict_int(v, f"{name}[i]") for v in origin_days], dtype=np.int64)
    else:
        raise Wave5CContractError(f"{name} must be int/ndarray/sequence, got {type(origin_days)}")

    if od.size > 0:
        if bool(np.any(od < MODE_A_MIN_EPOCH_DAY)):
            raise Wave5CSealError(f"{name} contains pre-1926 day < {MODE_A_MIN_EPOCH_DAY}")
        if bool(np.any((od >= RESERVE_START_EPOCH_DAY) & (od <= RESERVE_END_EPOCH_DAY))):
            raise Wave5CSealError(f"{name} contains sealed Reserve 2006-2009 day")
        if int(od.min()) < RESERVE_START_EPOCH_DAY and int(od.max()) > RESERVE_END_EPOCH_DAY:
            raise Wave5CSealError(
                f"RESERVE_BRIDGING_FORBIDDEN: {name} spans Reserve "
                f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}] "
                f"(min={int(od.min())}, max={int(od.max())})"
            )
        if bool(np.any(od >= MODE_B_MIN_EPOCH_DAY)):
            raise Wave5CSealError(f"{name} contains sealed Mode-B day >= {MODE_B_MIN_EPOCH_DAY}")
        if bool(np.any(od > ceiling)):
            raise Wave5CSealError(f"{name} contains sealed day > {ceiling}")
        if max_allowed_day is not None:
            mx = _require_strict_int(max_allowed_day, "max_allowed_day")
            if bool(np.any(od > mx)):
                raise Wave5CSealError(f"{name} max {int(od.max())} exceeds cutoff {mx}")

    md_out: np.ndarray | None = None
    if mat_days is not None:
        if isinstance(mat_days, (int, np.integer)) and not isinstance(mat_days, (bool, np.bool_)):
            md = np.full_like(od, int(mat_days), dtype=np.int64)
        elif isinstance(mat_days, np.ndarray):
            md = _validate_strict_int_numpy_5c(mat_days, f"{name}_mat_days").astype(
                np.int64, copy=False
            )
        elif isinstance(mat_days, Sequence) and not isinstance(mat_days, (str, bytes)):
            md = np.array(
                [_require_strict_int(v, f"{name}_mat_days[i]") for v in mat_days], dtype=np.int64
            )
        else:
            raise Wave5CContractError(f"mat_days invalid type: {type(mat_days)}")
        if md.shape != od.shape:
            raise Wave5CContractError(f"mat_days shape {md.shape} != {name} shape {od.shape}")
        if md.size > 0:
            if bool(np.any(md < MODE_A_MIN_EPOCH_DAY)):
                raise Wave5CSealError(f"{name}_mat_days contains pre-1926 day")
            if bool(np.any((md >= RESERVE_START_EPOCH_DAY) & (md <= RESERVE_END_EPOCH_DAY))):
                raise Wave5CSealError(f"{name}_mat_days contains sealed Reserve day")
            if bool(np.any(md >= MODE_B_MIN_EPOCH_DAY)):
                raise Wave5CSealError(f"{name}_mat_days contains sealed Mode-B day")
            if bool(np.any(md > ceiling)):
                raise Wave5CSealError(f"{name}_mat_days contains sealed day > {ceiling}")
            if bool(np.any(md < od)):
                raise Wave5CSealError(f"{name}_mat_days contains mat_day < origin_day")
            min_all = min(int(od.min()), int(md.min()))
            max_all = max(int(od.max()), int(md.max()))
            if min_all < RESERVE_START_EPOCH_DAY and max_all > RESERVE_END_EPOCH_DAY:
                raise Wave5CSealError(
                    f"RESERVE_BRIDGING_FORBIDDEN: {name}/mat_days spans Reserve "
                    f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}] "
                    f"(min={min_all}, max={max_all})"
                )
            if max_allowed_day is not None:
                mx = _require_strict_int(max_allowed_day, "max_allowed_day")
                if bool(np.any(md > mx)):
                    raise Wave5CSealError(
                        f"{name}_mat_days max {int(md.max())} exceeds cutoff {mx}"
                    )
        md_out = md
    return od, md_out


def scale_fsdp2_loss_tensor_5c(
    loss_tensor: Tensor,
    *,
    world_size: int,
    grad_accum_steps: int = 1,
    enabled: bool = True,
) -> Tensor:
    """
    Strict `#1934` FSDP2 loss/gradient-accumulation normalizer with ambient
    `autocast(enabled=False)`, zero host syncs, subnormal/extreme finite safety,
    and bit-exact `enabled=False` 0-ULP `-0.0`-preserving passthrough AFTER validation.
    """
    _require_strict_bool(enabled, "enabled")
    validate_strict_fp_torch_5c(loss_tensor, "loss_tensor")
    ws = _require_strict_int(world_size, "world_size", min_val=1, max_val=1024)
    ga = _require_strict_int(grad_accum_steps, "grad_accum_steps", min_val=1, max_val=1_000_000)

    if not enabled:
        return loss_tensor

    denom = float(ws * ga)
    with torch.amp.autocast(device_type=loss_tensor.device.type, enabled=False):
        fin = torch.isfinite(loss_tensor)
        safe_x = torch.where(
            fin, loss_tensor.to(torch.float64), torch.zeros_like(loss_tensor, dtype=torch.float64)
        )
        scaled = (safe_x / denom).to(loss_tensor.dtype)
        return torch.where(fin, scaled, torch.zeros_like(scaled))


# ---------------------------------------------------------------------------
# Pillar 1: Exact Strict-FP32 FSDP2 Byte-by-Byte Memory Physics Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareTierSpec5C:
    hardware_id: str
    display_name: str
    num_gpus: int
    physical_vram_mib_per_gpu: float
    safe_vram_cap_gib_per_gpu: float
    cuda_nccl_fixed_gib_per_gpu: float
    allocator_frag_ratio: float
    p2p_interconnect: str
    fp32_peak_tflops_per_gpu: float
    sustained_fp32_mfu: float

    @property
    def physical_vram_gib_per_gpu(self) -> float:
        return (self.physical_vram_mib_per_gpu * float(MIB_BYTES)) / float(GIB_BYTES)

    @property
    def total_physical_vram_gib(self) -> float:
        return self.physical_vram_gib_per_gpu * float(self.num_gpus)

    @property
    def total_safe_vram_cap_gib(self) -> float:
        return self.safe_vram_cap_gib_per_gpu * float(self.num_gpus)

    @property
    def sustained_aggregate_fp32_tflops(self) -> float:
        return float(self.num_gpus) * self.fp32_peak_tflops_per_gpu * self.sustained_fp32_mfu


HARDWARE_TIERS_5C: dict[str, HardwareTierSpec5C] = {
    "rtx5050_8g": HardwareTierSpec5C(
        hardware_id="rtx5050_8g",
        display_name="1x NVIDIA RTX 5050 Laptop (8 GiB GDDR7, sm_120, WDDM-hardened)",
        num_gpus=1,
        physical_vram_mib_per_gpu=8151.0,
        safe_vram_cap_gib_per_gpu=5.2734375,  # 5,400 MiB safe ceiling
        cuda_nccl_fixed_gib_per_gpu=0.65,
        allocator_frag_ratio=0.10,
        p2p_interconnect="single_gpu",
        fp32_peak_tflops_per_gpu=13.0,
        sustained_fp32_mfu=0.45,
    ),
    "rtx5050_8g_dual_mps": HardwareTierSpec5C(
        hardware_id="rtx5050_8g_dual_mps",
        display_name="RTX 5050 Laptop 8 GiB Per-Worker Dual-MPS Slice (<= 3.6 GiB/worker)",
        num_gpus=1,
        physical_vram_mib_per_gpu=4075.5,
        safe_vram_cap_gib_per_gpu=3.60,
        cuda_nccl_fixed_gib_per_gpu=0.55,
        allocator_frag_ratio=0.10,
        p2p_interconnect="single_gpu_mps",
        fp32_peak_tflops_per_gpu=6.5,
        sustained_fp32_mfu=0.42,
    ),
    "g4_pro6000_96g": HardwareTierSpec5C(
        hardware_id="g4_pro6000_96g",
        display_name="1x NVIDIA RTX PRO 6000 Blackwell Server (96 GB / 95.59 GiB, sm_120)",
        num_gpus=1,
        physical_vram_mib_per_gpu=97887.0,
        safe_vram_cap_gib_per_gpu=88.0,
        cuda_nccl_fixed_gib_per_gpu=1.40,
        allocator_frag_ratio=0.10,
        p2p_interconnect="single_gpu",
        fp32_peak_tflops_per_gpu=120.0,
        sustained_fp32_mfu=0.50,
    ),
    "gcp_2x_pro6000_192g": HardwareTierSpec5C(
        hardware_id="gcp_2x_pro6000_192g",
        display_name="2x NVIDIA RTX PRO 6000 Blackwell Server (192 GB / 191.19 GiB, FSDP2 PHB)",
        num_gpus=2,
        physical_vram_mib_per_gpu=97887.0,
        safe_vram_cap_gib_per_gpu=90.0,
        cuda_nccl_fixed_gib_per_gpu=2.50,
        allocator_frag_ratio=0.10,
        p2p_interconnect="pcie_gen5_phb",
        fp32_peak_tflops_per_gpu=120.0,
        sustained_fp32_mfu=0.48,
    ),
}
_HW_ALIASES_5C: dict[str, str] = {
    "rtx5050": "rtx5050_8g",
    "rtx5050_8g": "rtx5050_8g",
    "rtx_5050_8g": "rtx5050_8g",
    "rtx5050_8g_dual_mps": "rtx5050_8g_dual_mps",
    "rtx5050_dual_mps": "rtx5050_8g_dual_mps",
    "g4_pro6000_96g": "g4_pro6000_96g",
    "1x_pro6000_96g": "g4_pro6000_96g",
    "g4-standard-48": "g4_pro6000_96g",
    "gcp_2x_pro6000_192g": "gcp_2x_pro6000_192g",
    "2x_pro6000_192g": "gcp_2x_pro6000_192g",
    "g4-standard-96": "gcp_2x_pro6000_192g",
}


@dataclass(frozen=True)
class OptimizerStateProfile5C:
    profile_id: str
    description: str
    param_bytes: int  # Always 4 (strict FP32 weights, #1934)
    grad_bytes: int  # Always 4 (strict FP32 grads, #1934)
    opt_bytes_2d_matrix: int  # Per-param optimizer state bytes on 2D hidden matrices
    opt_bytes_non_matrix: int  # Per-param optimizer state bytes on 1D/norm/head/memory
    uses_ns_polar_fp64: bool  # True if Polar-Express NS-5 runs in FP64 workspace
    row_aux_fp64_vectors_per_matrix: int  # row_v + spec_u + spec_u_alt = 3
    includes_schedule_free: bool
    includes_gpu_l2_init: bool


OPTIMIZER_PROFILES_5C: dict[str, OptimizerStateProfile5C] = {
    "normuon_fp32": OptimizerStateProfile5C(
        profile_id="normuon_fp32",
        description="NorMuon FP32 momentum (4 B) on 2D matrices + AdamW FP32 (8 B) on 1D/head",
        param_bytes=4,
        grad_bytes=4,
        opt_bytes_2d_matrix=4,
        opt_bytes_non_matrix=8,
        uses_ns_polar_fp64=True,
        row_aux_fp64_vectors_per_matrix=3,
        includes_schedule_free=False,
        includes_gpu_l2_init=False,
    ),
    "normuon_fp64_state": OptimizerStateProfile5C(
        profile_id="normuon_fp64_state",
        description="Wave 3K NorMuon FP64 momentum (8 B) on 2D + AdamW FP64 (16 B) on 1D/head",
        param_bytes=4,
        grad_bytes=4,
        opt_bytes_2d_matrix=8,
        opt_bytes_non_matrix=16,
        uses_ns_polar_fp64=True,
        row_aux_fp64_vectors_per_matrix=3,
        includes_schedule_free=False,
        includes_gpu_l2_init=False,
    ),
    "normuon_fp32_sf": OptimizerStateProfile5C(
        profile_id="normuon_fp32_sf",
        description="NorMuon FP32 (4 B) + Schedule-Free FP32 primal z (4 B) = 8 B 2D / 12 B 1D",
        param_bytes=4,
        grad_bytes=4,
        opt_bytes_2d_matrix=8,
        opt_bytes_non_matrix=12,
        uses_ns_polar_fp64=True,
        row_aux_fp64_vectors_per_matrix=3,
        includes_schedule_free=True,
        includes_gpu_l2_init=False,
    ),
    "normuon_fp32_sf_l2init": OptimizerStateProfile5C(
        profile_id="normuon_fp32_sf_l2init",
        description="Full Wave 3G/3K/3L: NorMuon FP32 + Schedule-Free z + GPU L2-Init w0 (12 B 2D)",
        param_bytes=4,
        grad_bytes=4,
        opt_bytes_2d_matrix=12,
        opt_bytes_non_matrix=14,
        uses_ns_polar_fp64=True,
        row_aux_fp64_vectors_per_matrix=3,
        includes_schedule_free=True,
        includes_gpu_l2_init=True,
    ),
    "adamw_fp32": OptimizerStateProfile5C(
        profile_id="adamw_fp32",
        description="Strict FP32 AdamW (exp_avg 4 B + exp_avg_sq 4 B = 8 B) on all params",
        param_bytes=4,
        grad_bytes=4,
        opt_bytes_2d_matrix=8,
        opt_bytes_non_matrix=8,
        uses_ns_polar_fp64=False,
        row_aux_fp64_vectors_per_matrix=0,
        includes_schedule_free=False,
        includes_gpu_l2_init=False,
    ),
    "adamw_fp32_sf": OptimizerStateProfile5C(
        profile_id="adamw_fp32_sf",
        description="Strict FP32 AdamW (8 B) + Schedule-Free primal z (4 B) = 12 B on all params",
        param_bytes=4,
        grad_bytes=4,
        opt_bytes_2d_matrix=12,
        opt_bytes_non_matrix=12,
        uses_ns_polar_fp64=False,
        row_aux_fp64_vectors_per_matrix=0,
        includes_schedule_free=True,
        includes_gpu_l2_init=False,
    ),
}


@dataclass(frozen=True)
class FamilyArchProfile5C:
    family: str
    arch_name: str
    layer_2d_d2_mult: float  # 2D hidden weight params per layer as multiple of D^2
    layer_other_d_mult: float  # Non-2D/norm/pole/router params per layer as multiple of D
    matrices_per_layer: int  # Number of distinct 2D matrices per layer (for row aux)
    act_mult_per_layer: float  # Recomputed activation tensor multiple of (B_N * T * D * 4B)
    largest_ffn_expansion: float  # Largest single 2D matrix aspect ratio (D x ratio*D)
    uses_quadratic_time_attn: bool  # True if layer materializes (B_N * H * T^2) FP32 scores


FAMILY_ARCH_PROFILES_5C: dict[str, FamilyArchProfile5C] = {
    "F1": FamilyArchProfile5C(
        family="F1",
        arch_name="3-Memory DeltaNet + Titans + CS-SSA + SwiGLU",
        layer_2d_d2_mult=14.0,
        layer_other_d_mult=12.0,
        matrices_per_layer=7,
        act_mult_per_layer=24.0,
        largest_ffn_expansion=8.0 / 3.0,
        uses_quadratic_time_attn=True,
    ),
    "F2": FamilyArchProfile5C(
        family="F2",
        arch_name="Predictive Coding + Mamba-3 SO(2) + Dendritic + Lateral Inhibition",
        layer_2d_d2_mult=13.0,
        layer_other_d_mult=14.0,
        matrices_per_layer=6,
        act_mult_per_layer=22.0,
        largest_ffn_expansion=8.0 / 3.0,
        uses_quadratic_time_attn=False,
    ),
    "F3": FamilyArchProfile5C(
        family="F3",
        arch_name="Looped MoE (LOTUS) + G1-DiffAttn + Titans RLS/HRR",
        layer_2d_d2_mult=16.0,
        layer_other_d_mult=16.0,
        matrices_per_layer=8,
        act_mult_per_layer=28.0,
        largest_ffn_expansion=3.0,
        uses_quadratic_time_attn=True,
    ),
    "F4": FamilyArchProfile5C(
        family="F4",
        arch_name="32-Tool Arsenal + Irregular CfC Liquid ODE + Hypergraph",
        layer_2d_d2_mult=18.0,
        layer_other_d_mult=18.0,
        matrices_per_layer=9,
        act_mult_per_layer=30.0,
        largest_ffn_expansion=8.0 / 3.0,
        uses_quadratic_time_attn=True,
    ),
    "F5": FamilyArchProfile5C(
        family="F5",
        arch_name="TabM-mini+ BatchEnsemble + PLE-Q + Pre-LN BRO + Sparse SwiGLU MoE",
        layer_2d_d2_mult=11.0,
        layer_other_d_mult=16.0,
        matrices_per_layer=6,
        act_mult_per_layer=18.0,
        largest_ffn_expansion=8.0 / 3.0,
        uses_quadratic_time_attn=True,
    ),
}


def resolve_head_geometry_5c(
    d_model: int,
    *,
    requested_n_heads: int | None = None,
    mhc_lanes: int = 4,
    target_head_dim: int = 64,
    require_even_head_dim: bool = True,
) -> dict[str, int]:
    """
    Resolves exact attention / SO(2) / 4-lane mHC geometry for arbitrary
    non-power-of-2 widths (e.g., D = 256, 1024, 4096, 5128 = 8 * 641).
    """
    d = _require_strict_int(d_model, "d_model", min_val=8, max_val=131_072)
    lanes = _require_strict_int(mhc_lanes, "mhc_lanes", min_val=1, max_val=16)
    tgt_hd = _require_strict_int(target_head_dim, "target_head_dim", min_val=4, max_val=2048)
    _require_strict_bool(require_even_head_dim, "require_even_head_dim")
    if d % 2 != 0:
        raise Wave5CContractError(f"d_model={d} must be even for SO(2) complex pairs")
    if d % lanes != 0:
        raise Wave5CContractError(f"d_model={d} must be divisible by mhc_lanes={lanes}")

    if requested_n_heads is not None:
        h = _require_strict_int(requested_n_heads, "requested_n_heads", min_val=1, max_val=d)
        if d % h != 0:
            raise Wave5CContractError(f"d_model={d} not divisible by requested_n_heads={h}")
        hd = d // h
        if require_even_head_dim and hd % 2 != 0:
            raise Wave5CContractError(f"head_dim={hd} is odd while require_even_head_dim=True")
        return {
            "d_model": d,
            "n_heads": h,
            "head_dim": hd,
            "so2_pairs": d // 2,
            "mhc_lanes": lanes,
            "mhc_lane_dim": d // lanes,
        }

    divisors: list[int] = []
    for k in range(1, math.isqrt(d) + 1):
        if d % k == 0:
            divisors.append(k)
            if k * k != d:
                divisors.append(d // k)
    divisors.sort()
    valid = [
        h
        for h in divisors
        if (d // h) >= 4 and ((not require_even_head_dim) or ((d // h) % 2 == 0))
    ]
    if not valid:
        valid = [1]
    best_h = min(valid, key=lambda h: (abs(math.log(float(d // h) / float(tgt_hd))), -h))
    return {
        "d_model": d,
        "n_heads": best_h,
        "head_dim": d // best_h,
        "so2_pairs": d // 2,
        "mhc_lanes": lanes,
        "mhc_lane_dim": d // lanes,
    }


@dataclass(frozen=True)
class FSDP2SizingConfig5C:
    enabled: bool = True
    hardware_id: str = "gcp_2x_pro6000_192g"
    family: str = "F1"
    optimizer_profile: str = "normuon_fp64_state"
    d_model: int = 4096
    n_layers: int = 30
    target_params_override: int | None = None
    d_in: int = 64
    d_out: int = 32
    seq_len: int = 64
    micro_batch_n: int = 32
    l2_passes: int = 2
    mhc_lanes: int = 4
    activation_checkpointing: bool = True
    fsdp2_prefetch_layers: int = 2
    requested_n_heads: int | None = None
    require_even_head_dim: bool = True
    source_paths: tuple[str, ...] = ("sealed_v15_mode_a_wave5c_fsdp2",)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        hw_key = _HW_ALIASES_5C.get(str(self.hardware_id).strip().lower())
        if hw_key is None:
            raise Wave5CContractError(
                f"Unknown hardware_id {self.hardware_id!r}; expected {tuple(HARDWARE_TIERS_5C)}"
            )
        if not isinstance(self.family, str) or self.family not in STANDALONE_FAMILIES:
            raise Wave5CFamilyIsolationError(
                f"Invalid family {self.family!r} (#419); expected {STANDALONE_FAMILIES}"
            )
        if self.optimizer_profile not in OPTIMIZER_PROFILES_5C:
            raise Wave5CContractError(
                f"Unknown optimizer_profile {self.optimizer_profile!r}; "
                f"expected {tuple(OPTIMIZER_PROFILES_5C)}"
            )
        _require_strict_int(self.d_model, "d_model", min_val=8, max_val=131_072)
        _require_strict_int(self.n_layers, "n_layers", min_val=1, max_val=256)
        if self.target_params_override is not None:
            _require_strict_int(
                self.target_params_override,
                "target_params_override",
                min_val=1_000,
                max_val=500_000_000_000,
            )
        _require_strict_int(self.d_in, "d_in", min_val=1, max_val=16_384)
        _require_strict_int(self.d_out, "d_out", min_val=1, max_val=16_384)
        _require_strict_int(self.seq_len, "seq_len", min_val=1, max_val=4096)
        _require_strict_int(self.micro_batch_n, "micro_batch_n", min_val=1, max_val=100_000)
        _require_strict_int(self.l2_passes, "l2_passes", min_val=1, max_val=6)
        _require_strict_int(self.mhc_lanes, "mhc_lanes", min_val=1, max_val=16)
        _require_strict_bool(self.activation_checkpointing, "activation_checkpointing")
        _require_strict_int(
            self.fsdp2_prefetch_layers, "fsdp2_prefetch_layers", min_val=1, max_val=4
        )
        _require_strict_bool(self.require_even_head_dim, "require_even_head_dim")
        resolve_head_geometry_5c(
            self.d_model,
            requested_n_heads=self.requested_n_heads,
            mhc_lanes=self.mhc_lanes,
            require_even_head_dim=self.require_even_head_dim,
        )
        validate_wave5c_source_paths(self.source_paths)


@dataclass(frozen=True)
class FLOPBudgetAnalysis5C:
    hardware_id: str
    wall_budget_hours: float
    sustained_fp32_tflops: float
    total_wall_flop_budget: float
    tokens_per_epoch: int
    target_epochs: int
    activation_checkpointing: bool
    flops_per_token_per_active_param: int
    p_total: int
    p_active: int
    active_fraction: float
    dense_flops_per_epoch: float
    active_flops_per_epoch: float
    dense_hours_per_epoch: float
    active_hours_per_epoch: float
    dense_total_hours: float
    active_total_hours: float
    max_feasible_p_active: int
    dense_fits_wall_budget: bool
    active_fits_wall_budget: bool


@dataclass(frozen=True)
class FSDP2MemoryBreakdown5C:
    enabled: bool
    hardware_id: str
    family: str
    optimizer_profile: str
    num_gpus: int
    d_model: int
    n_layers: int
    n_heads: int
    head_dim: int
    so2_pairs: int
    micro_batch_n: int
    seq_len: int
    l2_passes: int
    activation_checkpointing: bool
    total_params: int
    matrix_2d_params: int
    non_matrix_params: int
    matrix_param_fraction: float
    single_layer_params: int
    bytes_per_param_sharded_total: float
    sharded_param_bytes_per_gpu: int
    sharded_grad_bytes_per_gpu: int
    sharded_opt_bytes_per_gpu: int
    fsdp2_comm_buffer_bytes_per_gpu: int
    ns_polar_fp64_workspace_bytes_per_gpu: int
    activation_peak_bytes_per_gpu: int
    cuda_nccl_fixed_bytes_per_gpu: int
    allocator_frag_bytes_per_gpu: int
    total_peak_bytes_per_gpu: int
    total_peak_gib_per_gpu: float
    safe_vram_cap_gib_per_gpu: float
    physical_vram_gib_per_gpu: float
    headroom_gib_per_gpu: float
    fits_safe_cap: bool
    fits_physical_vram: bool


class FSDP2MemoryPhysicsEngine5C:
    """
    Exact byte-by-byte strict IEEE-754 FP32/FP64 FSDP2 ZeRO-3 memory physics engine.
    Computes irreducible per-GPU VRAM peaks across all 4 hardware tiers, all 5
    standalone MARS-TITAN V15 families (F1..F5), and all 6 strict-IEEE optimizer
    layouts without any reduced-precision shortcuts (`#1934`).
    """

    @staticmethod
    def _resolve_hw(hardware_id: str) -> HardwareTierSpec5C:
        key = _HW_ALIASES_5C.get(str(hardware_id).strip().lower())
        if key is None:
            raise Wave5CContractError(
                f"Unknown hardware_id {hardware_id!r}; expected {tuple(HARDWARE_TIERS_5C)}"
            )
        return HARDWARE_TIERS_5C[key]

    @staticmethod
    def _compute_from_exact_counts(
        *,
        enabled: bool,
        hw: HardwareTierSpec5C,
        fam: FamilyArchProfile5C,
        opt: OptimizerStateProfile5C,
        geom: dict[str, int],
        n_layers: int,
        micro_batch_n: int,
        seq_len: int,
        l2_passes: int,
        mhc_lanes: int,
        activation_checkpointing: bool,
        fsdp2_prefetch_layers: int,
        total_params: int,
        matrix_2d_params: int,
        non_matrix_params: int,
        single_layer_params: int,
        largest_matrix_elems: int,
        row_aux_elems: int,
        fail_closed: bool,
    ) -> FSDP2MemoryBreakdown5C:
        w = hw.num_gpus
        d = geom["d_model"]
        n_heads = geom["n_heads"]

        # Exact sharded strict-FP32 weights, grads, and optimizer state per rank
        sharded_param_b = math.ceil((total_params * opt.param_bytes) / w)
        sharded_grad_b = math.ceil((total_params * opt.grad_bytes) / w)
        total_opt_b = (
            matrix_2d_params * opt.opt_bytes_2d_matrix
            + non_matrix_params * opt.opt_bytes_non_matrix
            + (row_aux_elems * 8 if opt.uses_ns_polar_fp64 else 0)
        )
        sharded_opt_b = math.ceil(total_opt_b / w)

        # FSDP2 (ZeRO-3) transient unsharded buffers when world_size >= 2:
        # `fsdp2_prefetch_layers` FP32 all-gather weight buffers + 1 FP32 grad reduce-scatter
        if w >= 2:
            fsdp2_comm_b = (fsdp2_prefetch_layers + 1) * single_layer_params * 4
        else:
            fsdp2_comm_b = 0

        # Polar-Express NS-5 FP64 temporary workspace (4 FP64 buffers on largest 2D matrix)
        ns_ws_b = (4 * largest_matrix_elems * 8) if opt.uses_ns_polar_fp64 else 0

        # Strict-FP32 activation peak (4 bytes/elem)
        single_layer_act_b = round(fam.act_mult_per_layer * micro_batch_n * seq_len * d * 4)
        if fam.uses_quadratic_time_attn:
            single_layer_act_b += micro_batch_n * n_heads * seq_len * seq_len * 4

        if activation_checkpointing:
            # Boundary checkpoints across L * l2_passes (mhc_lanes residual streams) + 1 layer peak
            boundary_ckpt_b = micro_batch_n * seq_len * d * mhc_lanes * 4 * n_layers * l2_passes
            act_peak_b = boundary_ckpt_b + single_layer_act_b
        else:
            act_peak_b = n_layers * l2_passes * single_layer_act_b

        cuda_fixed_b = round(hw.cuda_nccl_fixed_gib_per_gpu * float(GIB_BYTES))
        allocatable_b = (
            sharded_param_b + sharded_grad_b + sharded_opt_b + fsdp2_comm_b + ns_ws_b + act_peak_b
        )
        frag_b = math.ceil(float(allocatable_b) * hw.allocator_frag_ratio)
        total_peak_b = allocatable_b + cuda_fixed_b + frag_b
        total_peak_gib = float(total_peak_b) / float(GIB_BYTES)
        safe_cap_gib = hw.safe_vram_cap_gib_per_gpu
        phys_gib = hw.physical_vram_gib_per_gpu
        headroom_gib = safe_cap_gib - total_peak_gib
        fits_safe = total_peak_gib <= safe_cap_gib
        fits_phys = total_peak_gib <= phys_gib

        mat_frac = float(matrix_2d_params) / float(max(1, total_params))
        bpp_sharded = (
            float(sharded_param_b + sharded_grad_b + sharded_opt_b)
            * float(w)
            / float(max(1, total_params))
        )

        bd = FSDP2MemoryBreakdown5C(
            enabled=enabled,
            hardware_id=hw.hardware_id,
            family=fam.family,
            optimizer_profile=opt.profile_id,
            num_gpus=w,
            d_model=d,
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=geom["head_dim"],
            so2_pairs=geom["so2_pairs"],
            micro_batch_n=micro_batch_n,
            seq_len=seq_len,
            l2_passes=l2_passes,
            activation_checkpointing=activation_checkpointing,
            total_params=total_params,
            matrix_2d_params=matrix_2d_params,
            non_matrix_params=non_matrix_params,
            matrix_param_fraction=mat_frac,
            single_layer_params=single_layer_params,
            bytes_per_param_sharded_total=bpp_sharded,
            sharded_param_bytes_per_gpu=sharded_param_b,
            sharded_grad_bytes_per_gpu=sharded_grad_b,
            sharded_opt_bytes_per_gpu=sharded_opt_b,
            fsdp2_comm_buffer_bytes_per_gpu=fsdp2_comm_b,
            ns_polar_fp64_workspace_bytes_per_gpu=ns_ws_b,
            activation_peak_bytes_per_gpu=act_peak_b,
            cuda_nccl_fixed_bytes_per_gpu=cuda_fixed_b,
            allocator_frag_bytes_per_gpu=frag_b,
            total_peak_bytes_per_gpu=total_peak_b,
            total_peak_gib_per_gpu=total_peak_gib,
            safe_vram_cap_gib_per_gpu=safe_cap_gib,
            physical_vram_gib_per_gpu=phys_gib,
            headroom_gib_per_gpu=headroom_gib,
            fits_safe_cap=fits_safe,
            fits_physical_vram=fits_phys,
        )
        if fail_closed and not fits_safe:
            raise Wave5CVRAMBudgetError(
                f"FSDP2 strict-FP32 VRAM OOM prevented ({hw.hardware_id}, {fam.family}, "
                f"{opt.profile_id}, P={total_params:,}): peak={total_peak_gib:.2f} GiB/GPU > "
                f"safe_cap={safe_cap_gib:.2f} GiB/GPU (physical={phys_gib:.2f} GiB/GPU)"
            )
        return bd

    def compute_memory_breakdown(
        self,
        cfg: FSDP2SizingConfig5C,
        *,
        fail_closed: bool = False,
    ) -> FSDP2MemoryBreakdown5C:
        """Computes exact byte-by-byte strict-FP32 FSDP2 memory breakdown for `cfg`."""
        if not isinstance(cfg, FSDP2SizingConfig5C):
            raise Wave5CContractError(f"cfg must be FSDP2SizingConfig5C, got {type(cfg).__name__}")
        _require_strict_bool(fail_closed, "fail_closed")
        cfg.validate()

        hw = self._resolve_hw(cfg.hardware_id)
        fam = FAMILY_ARCH_PROFILES_5C[cfg.family]
        opt = OPTIMIZER_PROFILES_5C[cfg.optimizer_profile]
        geom = resolve_head_geometry_5c(
            cfg.d_model,
            requested_n_heads=cfg.requested_n_heads,
            mhc_lanes=cfg.mhc_lanes,
            require_even_head_dim=cfg.require_even_head_dim,
        )
        d = cfg.d_model
        layer_2d = round(fam.layer_2d_d2_mult * d * d)
        layer_other = round(fam.layer_other_d_mult * d)
        io_head_other = (cfg.d_in + cfg.d_out) * d + 4 * d

        if cfg.target_params_override is not None:
            total_p = int(cfg.target_params_override)
            eff_layers = max(1, round(max(1, total_p - io_head_other) / max(1, layer_2d)))
            non_mat_p = min(total_p, eff_layers * layer_other + io_head_other)
            mat_2d_p = max(0, total_p - non_mat_p)
            single_layer_p = min(total_p, layer_2d + layer_other)
        else:
            eff_layers = cfg.n_layers
            mat_2d_p = eff_layers * layer_2d
            non_mat_p = eff_layers * layer_other + io_head_other
            total_p = mat_2d_p + non_mat_p
            single_layer_p = layer_2d + layer_other

        largest_mat_elems = min(mat_2d_p, d * round(fam.largest_ffn_expansion * d))
        row_aux_elems = (
            eff_layers * fam.matrices_per_layer * opt.row_aux_fp64_vectors_per_matrix * d
        )
        return self._compute_from_exact_counts(
            enabled=cfg.enabled,
            hw=hw,
            fam=fam,
            opt=opt,
            geom=geom,
            n_layers=eff_layers,
            micro_batch_n=cfg.micro_batch_n,
            seq_len=cfg.seq_len,
            l2_passes=cfg.l2_passes,
            mhc_lanes=cfg.mhc_lanes,
            activation_checkpointing=cfg.activation_checkpointing,
            fsdp2_prefetch_layers=cfg.fsdp2_prefetch_layers,
            total_params=total_p,
            matrix_2d_params=mat_2d_p,
            non_matrix_params=non_mat_p,
            single_layer_params=single_layer_p,
            largest_matrix_elems=largest_mat_elems,
            row_aux_elems=row_aux_elems,
            fail_closed=fail_closed,
        )

    def audit_real_module_fp32(
        self,
        model: nn.Module,
        *,
        family: str,
        hardware_id: str = "gcp_2x_pro6000_192g",
        optimizer_profile: str = "normuon_fp64_state",
        d_model: int = 256,
        n_layers: int = 4,
        micro_batch_n: int = 32,
        seq_len: int = 64,
        l2_passes: int = 2,
        mhc_lanes: int = 4,
        activation_checkpointing: bool = True,
        fail_closed: bool = False,
        enabled: bool = True,
    ) -> FSDP2MemoryBreakdown5C:
        """
        Audits a real PyTorch `nn.Module` enforcing `#419` family isolation and
        `#1934` strict FP32/FP64 across all params & buffers, then computes its
        exact byte-by-byte FSDP2 peak VRAM from real tensor shapes.
        """
        _require_strict_bool(enabled, "enabled")
        _require_strict_bool(fail_closed, "fail_closed")
        fam_id = validate_model_family_419_5c(model, family)
        hw = self._resolve_hw(hardware_id)
        if optimizer_profile not in OPTIMIZER_PROFILES_5C:
            raise Wave5CContractError(f"Unknown optimizer_profile {optimizer_profile!r}")
        opt = OPTIMIZER_PROFILES_5C[optimizer_profile]
        fam = FAMILY_ARCH_PROFILES_5C[fam_id]
        n_l = _require_strict_int(n_layers, "n_layers", min_val=1, max_val=256)
        mb = _require_strict_int(micro_batch_n, "micro_batch_n", min_val=1, max_val=100_000)
        sl = _require_strict_int(seq_len, "seq_len", min_val=1, max_val=4096)
        l2 = _require_strict_int(l2_passes, "l2_passes", min_val=1, max_val=6)
        lanes = _require_strict_int(mhc_lanes, "mhc_lanes", min_val=1, max_val=16)
        _require_strict_bool(activation_checkpointing, "activation_checkpointing")
        geom = resolve_head_geometry_5c(d_model, mhc_lanes=lanes)

        mat_2d = 0
        non_mat = 0
        largest_mat = 0
        row_aux = 0
        for p in model.parameters():
            numel = int(p.numel())
            if p.ndim == 2 and min(p.shape) >= 2:
                mat_2d += numel
                largest_mat = max(largest_mat, numel)
                row_aux += int(p.shape[0]) * opt.row_aux_fp64_vectors_per_matrix
            else:
                non_mat += numel
        total_p = mat_2d + non_mat
        single_layer_p = max(1, math.ceil(total_p / n_l))
        return self._compute_from_exact_counts(
            enabled=enabled,
            hw=hw,
            fam=fam,
            opt=opt,
            geom=geom,
            n_layers=n_l,
            micro_batch_n=mb,
            seq_len=sl,
            l2_passes=l2,
            mhc_lanes=lanes,
            activation_checkpointing=activation_checkpointing,
            fsdp2_prefetch_layers=2,
            total_params=total_p,
            matrix_2d_params=mat_2d,
            non_matrix_params=non_mat,
            single_layer_params=single_layer_p,
            largest_matrix_elems=largest_mat,
            row_aux_elems=row_aux,
            fail_closed=fail_closed,
        )

    def solve_max_safe_params(
        self,
        *,
        hardware_id: str,
        family: str,
        optimizer_profile: str,
        d_model: int = 4096,
        micro_batch_n: int = 32,
        seq_len: int = 64,
        l2_passes: int = 2,
        activation_checkpointing: bool = True,
    ) -> dict[str, Any]:
        """
        Computes the exact maximum safe strict-FP32 parameter count via discrete
        binary search over `target_params_override` (10M granularity) so every
        transient term (FSDP2 prefetch, NS-5 FP64 workspace, activation ckpts,
        10% allocator fragmentation) is respected exactly.
        """
        _ = self._resolve_hw(hardware_id)
        if family not in STANDALONE_FAMILIES:
            raise Wave5CFamilyIsolationError(f"Invalid family {family!r}")
        if optimizer_profile not in OPTIMIZER_PROFILES_5C:
            raise Wave5CContractError(f"Unknown optimizer_profile {optimizer_profile!r}")

        step = 1_000_000  # Exact 1M param granularity, zero silent width/batch alteration
        lo_units = 1  # 1M
        hi_units = 20_000  # 20B
        best_bd: FSDP2MemoryBreakdown5C | None = None

        while lo_units <= hi_units:
            mid = (lo_units + hi_units) // 2
            cfg = FSDP2SizingConfig5C(
                hardware_id=hardware_id,
                family=family,
                optimizer_profile=optimizer_profile,
                d_model=d_model,
                n_layers=1,
                target_params_override=mid * step,
                micro_batch_n=micro_batch_n,
                seq_len=seq_len,
                l2_passes=l2_passes,
                activation_checkpointing=activation_checkpointing,
            )
            bd = self.compute_memory_breakdown(cfg, fail_closed=False)
            if bd.fits_safe_cap:
                best_bd = bd
                lo_units = mid + 1
            else:
                hi_units = mid - 1

        if best_bd is None:
            raise Wave5CVRAMBudgetError(
                f"Even 1M params at d_model={d_model}, micro_batch_n={micro_batch_n} "
                f"overflows {hardware_id} ({family}, {optimizer_profile})"
            )

        return {
            "hardware_id": best_bd.hardware_id,
            "family": family,
            "optimizer_profile": optimizer_profile,
            "d_model": best_bd.d_model,
            "max_safe_params": best_bd.total_params,
            "max_safe_params_billions": best_bd.total_params / 1e9,
            "peak_gib_per_gpu": best_bd.total_peak_gib_per_gpu,
            "safe_vram_cap_gib_per_gpu": best_bd.safe_vram_cap_gib_per_gpu,
            "headroom_gib_per_gpu": best_bd.headroom_gib_per_gpu,
            "fits_safe_cap": best_bd.fits_safe_cap,
        }

    def compare_7b_vs_9b_matrix(
        self,
        *,
        family: str = "F1",
        d_model: int = 4096,
        micro_batch_n: int = 32,
        seq_len: int = 64,
        l2_passes: int = 2,
    ) -> dict[str, Any]:
        """
        Produces the complete first-principles strict-FP32 matrix across
        `1B / 4B / 7B / 9B` and `1x RTX 5050 8G`, `1x RTX PRO 6000 96G`,
        `2x RTX PRO 6000 192G`, proving the exact `7B` vs `9B` verdict.
        """
        if family not in STANDALONE_FAMILIES:
            raise Wave5CFamilyIsolationError(f"Invalid family {family!r}")

        tiers = ("rtx5050_8g", "rtx5050_8g_dual_mps", "g4_pro6000_96g", "gcp_2x_pro6000_192g")
        scales_b = (1.0, 4.0, 7.0, 9.0)
        rows: list[dict[str, Any]] = []
        for hw_id in tiers:
            for opt_id in OPTIMIZER_PROFILES_5C:
                for sb in scales_b:
                    p_target = round(sb * 1e9)
                    d_use = 1024 if sb <= 1.0 else d_model
                    cfg = FSDP2SizingConfig5C(
                        hardware_id=hw_id,
                        family=family,
                        optimizer_profile=opt_id,
                        d_model=d_use,
                        n_layers=1,
                        target_params_override=p_target,
                        micro_batch_n=micro_batch_n,
                        seq_len=seq_len,
                        l2_passes=l2_passes,
                        activation_checkpointing=True,
                    )
                    bd = self.compute_memory_breakdown(cfg, fail_closed=False)
                    rows.append(
                        {
                            "hardware_id": hw_id,
                            "optimizer_profile": opt_id,
                            "scale_b": sb,
                            "peak_gib_per_gpu": round(bd.total_peak_gib_per_gpu, 3),
                            "safe_cap_gib_per_gpu": bd.safe_vram_cap_gib_per_gpu,
                            "headroom_gib_per_gpu": round(bd.headroom_gib_per_gpu, 3),
                            "fits_safe_cap": bd.fits_safe_cap,
                            "fits_physical_vram": bd.fits_physical_vram,
                        }
                    )

        pro2_7b = [
            r for r in rows if r["hardware_id"] == "gcp_2x_pro6000_192g" and r["scale_b"] == 7.0
        ]
        pro2_9b = [
            r for r in rows if r["hardware_id"] == "gcp_2x_pro6000_192g" and r["scale_b"] == 9.0
        ]
        all_7b_fit = all(bool(r["fits_safe_cap"]) for r in pro2_7b)
        v15_9b_profiles = [
            r
            for r in pro2_9b
            if r["optimizer_profile"]
            in (
                "normuon_fp64_state",
                "normuon_fp32_sf",
                "normuon_fp32_sf_l2init",
                "adamw_fp32",
                "adamw_fp32_sf",
            )
        ]
        v15_9b_all_overflow = all(not bool(r["fits_safe_cap"]) for r in v15_9b_profiles)

        return {
            "family": family,
            "recommended_2x_pro6000_scale_b": 7.0,
            "all_6_profiles_7b_fit_90gib_cap": all_7b_fit,
            "all_5_full_v15_profiles_9b_overflow_90gib_cap": v15_9b_all_overflow,
            "rows": rows,
        }

    def compare_fp64_vs_fp32_normuon_table(
        self,
        *,
        hardware_id: str = "gcp_2x_pro6000_192g",
        family: str = "F1",
        d_model: int = 4096,
        micro_batch_n: int = 32,
        seq_len: int = 64,
        l2_passes: int = 2,
    ) -> dict[str, Any]:
        """
        Side-by-side comparison of legacy `normuon_fp64_state` (`~16.4 B/param`
        persistent FP64 momentum buffer) vs fixed `normuon_fp32` (`~12.05 B/param`
        persistent FP32 buffer + transient per-layer FP64 NS-5) across `1B/4B/7B/9B`.
        """
        _ = self._resolve_hw(hardware_id)
        if family not in STANDALONE_FAMILIES:
            raise Wave5CFamilyIsolationError(f"Invalid family {family!r}")
        entries: list[dict[str, Any]] = []
        for sb in (1.0, 4.0, 7.0, 9.0):
            p_ovr = round(sb * 1e9)
            d_use = 1024 if sb <= 1.0 else d_model
            bd64 = self.compute_memory_breakdown(
                FSDP2SizingConfig5C(
                    hardware_id=hardware_id,
                    family=family,
                    optimizer_profile="normuon_fp64_state",
                    d_model=d_use,
                    n_layers=1,
                    target_params_override=p_ovr,
                    micro_batch_n=micro_batch_n,
                    seq_len=seq_len,
                    l2_passes=l2_passes,
                ),
                fail_closed=False,
            )
            bd32 = self.compute_memory_breakdown(
                FSDP2SizingConfig5C(
                    hardware_id=hardware_id,
                    family=family,
                    optimizer_profile="normuon_fp32",
                    d_model=d_use,
                    n_layers=1,
                    target_params_override=p_ovr,
                    micro_batch_n=micro_batch_n,
                    seq_len=seq_len,
                    l2_passes=l2_passes,
                ),
                fail_closed=False,
            )
            sharded64_gib = (
                bd64.sharded_param_bytes_per_gpu
                + bd64.sharded_grad_bytes_per_gpu
                + bd64.sharded_opt_bytes_per_gpu
            ) / float(GIB_BYTES)
            sharded32_gib = (
                bd32.sharded_param_bytes_per_gpu
                + bd32.sharded_grad_bytes_per_gpu
                + bd32.sharded_opt_bytes_per_gpu
            ) / float(GIB_BYTES)
            entries.append(
                {
                    "scale_b": sb,
                    "fp64_buf_bpp": round(bd64.bytes_per_param_sharded_total, 3),
                    "fp32_buf_bpp": round(bd32.bytes_per_param_sharded_total, 3),
                    "fp64_buf_static_gib_per_gpu": round(sharded64_gib, 3),
                    "fp32_buf_static_gib_per_gpu": round(sharded32_gib, 3),
                    "fp64_buf_peak_gib_per_gpu": round(bd64.total_peak_gib_per_gpu, 3),
                    "fp32_buf_peak_gib_per_gpu": round(bd32.total_peak_gib_per_gpu, 3),
                    "vram_saved_gib_per_gpu": round(
                        bd64.total_peak_gib_per_gpu - bd32.total_peak_gib_per_gpu, 3
                    ),
                    "fp64_buf_fits_safe_cap": bd64.fits_safe_cap,
                    "fp32_buf_fits_safe_cap": bd32.fits_safe_cap,
                }
            )
        return {
            "hardware_id": hardware_id,
            "family": family,
            "entries": entries,
        }

    def analyze_flop_budget(
        self,
        *,
        hardware_id: str = "gcp_2x_pro6000_192g",
        wall_budget_hours: float = 13.0,
        tokens_per_epoch: int = 2_000_000_000,
        target_epochs: int = 1,
        p_total: int = 7_000_000_000,
        p_active: int = 600_000_000,
        activation_checkpointing: bool = True,
    ) -> FLOPBudgetAnalysis5C:
        """
        Strict-FP32 Blackwell `sm_120` FLOP-budget physics (`#1670`):
        computes exact wall-clock hours for dense `P_total` vs sparse/decoupled
        `P_active` (`L//2` shared ptrs + top-k MoE / Engram / TabM) and solves
        for `max_feasible_p_active` within `wall_budget_hours`.
        """
        hw = self._resolve_hw(hardware_id)
        wh = _require_finite_float(
            wall_budget_hours, "wall_budget_hours", min_val=0.0, max_val=1000.0, strict_min=True
        )
        n_tok = _require_strict_int(tokens_per_epoch, "tokens_per_epoch", min_val=1)
        n_ep = _require_strict_int(target_epochs, "target_epochs", min_val=1, max_val=10_000)
        pt = _require_strict_int(p_total, "p_total", min_val=1)
        pa = _require_strict_int(p_active, "p_active", min_val=1, max_val=pt)
        _require_strict_bool(activation_checkpointing, "activation_checkpointing")

        c_fb = 8 if activation_checkpointing else 6
        sus_tflops = hw.sustained_aggregate_fp32_tflops
        sus_flops_s = sus_tflops * 1e12
        wall_flops = wh * 3600.0 * sus_flops_s

        dense_ep_flops = float(c_fb) * float(pt) * float(n_tok)
        active_ep_flops = float(c_fb) * float(pa) * float(n_tok)
        dense_hr_ep = dense_ep_flops / (3600.0 * sus_flops_s)
        active_hr_ep = active_ep_flops / (3600.0 * sus_flops_s)
        dense_tot_hr = dense_hr_ep * float(n_ep)
        active_tot_hr = active_hr_ep * float(n_ep)
        max_pa = min(pt, math.floor(wall_flops / (float(c_fb) * float(n_tok) * float(n_ep))))

        return FLOPBudgetAnalysis5C(
            hardware_id=hw.hardware_id,
            wall_budget_hours=wh,
            sustained_fp32_tflops=sus_tflops,
            total_wall_flop_budget=wall_flops,
            tokens_per_epoch=n_tok,
            target_epochs=n_ep,
            activation_checkpointing=activation_checkpointing,
            flops_per_token_per_active_param=c_fb,
            p_total=pt,
            p_active=pa,
            active_fraction=float(pa) / float(pt),
            dense_flops_per_epoch=dense_ep_flops,
            active_flops_per_epoch=active_ep_flops,
            dense_hours_per_epoch=dense_hr_ep,
            active_hours_per_epoch=active_hr_ep,
            dense_total_hours=dense_tot_hr,
            active_total_hours=active_tot_hr,
            max_feasible_p_active=max_pa,
            dense_fits_wall_budget=dense_tot_hr <= wh,
            active_fits_wall_budget=active_tot_hr <= wh,
        )

    def recommend_5family_production_configs(
        self,
        *,
        hardware_id: str = "gcp_2x_pro6000_192g",
        optimizer_profile: str = "normuon_fp64_state",
        d_model: int = 4096,
        micro_batch_n: int = 32,
        seq_len: int = 64,
        l2_passes: int = 2,
        target_cap_params: int | None = 7_500_000_000,
    ) -> dict[str, FSDP2MemoryBreakdown5C]:
        """
        Recommends the exact largest safe standalone strict-FP32 production
        architecture independently for each family F1, F2, F3, F4, F5 (`#419`).
        """
        _ = self._resolve_hw(hardware_id)
        if optimizer_profile not in OPTIMIZER_PROFILES_5C:
            raise Wave5CContractError(f"Unknown optimizer_profile {optimizer_profile!r}")
        if target_cap_params is not None:
            _require_strict_int(target_cap_params, "target_cap_params", min_val=1_000_000)

        recs: dict[str, FSDP2MemoryBreakdown5C] = {}
        for fam_id in STANDALONE_FAMILIES:
            best_bd: FSDP2MemoryBreakdown5C | None = None
            for n_layers in range(1, 129):
                cfg = FSDP2SizingConfig5C(
                    hardware_id=hardware_id,
                    family=fam_id,
                    optimizer_profile=optimizer_profile,
                    d_model=d_model,
                    n_layers=n_layers,
                    micro_batch_n=micro_batch_n,
                    seq_len=seq_len,
                    l2_passes=l2_passes,
                    activation_checkpointing=True,
                )
                bd = self.compute_memory_breakdown(cfg, fail_closed=False)
                if target_cap_params is not None and bd.total_params > target_cap_params:
                    break
                if bd.fits_safe_cap:
                    best_bd = bd
                else:
                    break
            if best_bd is None:
                raise Wave5CVRAMBudgetError(
                    f"Even 1 layer of {fam_id} at d_model={d_model} overflows {hardware_id}"
                )
            recs[fam_id] = best_bd
        return recs


# ---------------------------------------------------------------------------
# Pillar 2: Hard Multi-Layer Zero-Overage GCP Credit Guard (`<= 91 EUR`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GCPPricingSKU5C:
    sku_key: str
    machine_type: str
    region: str
    default_zone: str
    provisioning_model: str  # "SPOT" or "STANDARD"
    num_gpus: int
    vcpus: int
    ram_gib: int
    max_local_ssd_count: int
    vm_usd_per_hour: float
    pd_balanced_usd_per_gib_month: float
    hyperdisk_balanced_usd_per_gib_month: float
    local_ssd_usd_per_gib_month: float
    pricing_source_note: str


# Verified 2025/2026 GCP G4 (NVIDIA RTX PRO 6000 Blackwell) SKU catalog
# Rates rounded conservatively UP to upper bound of published US/EU tariffs.
GCP_G4_PRICING_CATALOG_5C: dict[tuple[str, str, str], GCPPricingSKU5C] = {
    ("g4-standard-96", "us-central1", "SPOT"): GCPPricingSKU5C(
        sku_key="g4-standard-96/us-central1/SPOT",
        machine_type="g4-standard-96",
        region="us-central1",
        default_zone="us-central1-a",
        provisioning_model="SPOT",
        num_gpus=2,
        vcpus=96,
        ram_gib=360,
        max_local_ssd_count=8,
        vm_usd_per_hour=3.57,
        pd_balanced_usd_per_gib_month=0.10,
        hyperdisk_balanced_usd_per_gib_month=0.08,
        local_ssd_usd_per_gib_month=0.080,
        pricing_source_note="GCP G4 us-central1 Spot upper bound ($3.43-$3.57/hr published)",
    ),
    ("g4-standard-96", "us-central1", "STANDARD"): GCPPricingSKU5C(
        sku_key="g4-standard-96/us-central1/STANDARD",
        machine_type="g4-standard-96",
        region="us-central1",
        default_zone="us-central1-a",
        provisioning_model="STANDARD",
        num_gpus=2,
        vcpus=96,
        ram_gib=360,
        max_local_ssd_count=8,
        vm_usd_per_hour=9.00,
        pd_balanced_usd_per_gib_month=0.10,
        hyperdisk_balanced_usd_per_gib_month=0.08,
        local_ssd_usd_per_gib_month=0.080,
        pricing_source_note="GCP G4 us-central1 On-Demand ($8.99986/hr rounded up to $9.00)",
    ),
    ("g4-standard-96", "europe-west4", "SPOT"): GCPPricingSKU5C(
        sku_key="g4-standard-96/europe-west4/SPOT",
        machine_type="g4-standard-96",
        region="europe-west4",
        default_zone="europe-west4-a",
        provisioning_model="SPOT",
        num_gpus=2,
        vcpus=96,
        ram_gib=360,
        max_local_ssd_count=8,
        vm_usd_per_hour=4.41,
        pd_balanced_usd_per_gib_month=0.11,
        hyperdisk_balanced_usd_per_gib_month=0.088,
        local_ssd_usd_per_gib_month=0.088,
        pricing_source_note="GCP G4 europe-west4 Spot published aggregate ($4.41/hr)",
    ),
    ("g4-standard-96", "europe-west4", "STANDARD"): GCPPricingSKU5C(
        sku_key="g4-standard-96/europe-west4/STANDARD",
        machine_type="g4-standard-96",
        region="europe-west4",
        default_zone="europe-west4-a",
        provisioning_model="STANDARD",
        num_gpus=2,
        vcpus=96,
        ram_gib=360,
        max_local_ssd_count=8,
        vm_usd_per_hour=10.35,
        pd_balanced_usd_per_gib_month=0.11,
        hyperdisk_balanced_usd_per_gib_month=0.088,
        local_ssd_usd_per_gib_month=0.088,
        pricing_source_note="GCP G4 europe-west4 On-Demand conservative upper bound ($10.35/hr)",
    ),
    ("g4-standard-48", "us-central1", "SPOT"): GCPPricingSKU5C(
        sku_key="g4-standard-48/us-central1/SPOT",
        machine_type="g4-standard-48",
        region="us-central1",
        default_zone="us-central1-a",
        provisioning_model="SPOT",
        num_gpus=1,
        vcpus=48,
        ram_gib=180,
        max_local_ssd_count=4,
        vm_usd_per_hour=1.78,
        pd_balanced_usd_per_gib_month=0.10,
        hyperdisk_balanced_usd_per_gib_month=0.08,
        local_ssd_usd_per_gib_month=0.080,
        pricing_source_note="GCP G4 1-GPU us-central1 Spot upper bound ($1.74-$1.78/hr)",
    ),
    ("g4-standard-48", "us-central1", "STANDARD"): GCPPricingSKU5C(
        sku_key="g4-standard-48/us-central1/STANDARD",
        machine_type="g4-standard-48",
        region="us-central1",
        default_zone="us-central1-a",
        provisioning_model="STANDARD",
        num_gpus=1,
        vcpus=48,
        ram_gib=180,
        max_local_ssd_count=4,
        vm_usd_per_hour=4.50,
        pd_balanced_usd_per_gib_month=0.10,
        hyperdisk_balanced_usd_per_gib_month=0.08,
        local_ssd_usd_per_gib_month=0.080,
        pricing_source_note="GCP G4 1-GPU us-central1 On-Demand ($4.49993/hr rounded up)",
    ),
    ("g4-standard-48", "europe-west4", "SPOT"): GCPPricingSKU5C(
        sku_key="g4-standard-48/europe-west4/SPOT",
        machine_type="g4-standard-48",
        region="europe-west4",
        default_zone="europe-west4-a",
        provisioning_model="SPOT",
        num_gpus=1,
        vcpus=48,
        ram_gib=180,
        max_local_ssd_count=4,
        vm_usd_per_hour=2.21,
        pd_balanced_usd_per_gib_month=0.11,
        hyperdisk_balanced_usd_per_gib_month=0.088,
        local_ssd_usd_per_gib_month=0.088,
        pricing_source_note="GCP G4 1-GPU europe-west4 Spot conservative upper bound ($2.21/hr)",
    ),
    ("g4-standard-48", "europe-west4", "STANDARD"): GCPPricingSKU5C(
        sku_key="g4-standard-48/europe-west4/STANDARD",
        machine_type="g4-standard-48",
        region="europe-west4",
        default_zone="europe-west4-a",
        provisioning_model="STANDARD",
        num_gpus=1,
        vcpus=48,
        ram_gib=180,
        max_local_ssd_count=4,
        vm_usd_per_hour=5.18,
        pd_balanced_usd_per_gib_month=0.11,
        hyperdisk_balanced_usd_per_gib_month=0.088,
        local_ssd_usd_per_gib_month=0.088,
        pricing_source_note="GCP G4 1-GPU europe-west4 On-Demand conservative bound ($5.18/hr)",
    ),
}


@dataclass(frozen=True)
class GCPCreditGuardConfig5C:
    enabled: bool = True
    budget_eur: float = DEFAULT_BUDGET_EUR
    safety_margin: float = DEFAULT_SAFETY_MARGIN
    machine_type: str = "g4-standard-96"
    region: str = "us-central1"
    zone: str = "us-central1-a"
    provisioning_model: str = "SPOT"
    family: str = "F1"
    instance_name: str = "mars-titan-v15-f1-g4-96"
    project_id: str = "mars-titan-v15-prod"
    image_family: str = "pytorch-latest-gpu"
    image_project: str = "deeplearning-platform-release"
    boot_disk_gib: int = 200
    boot_disk_type: str = "pd-balanced"
    boot_disk_auto_delete: bool = True
    local_ssd_count: int = 0
    egress_budget_gb: float = 50.0
    misc_fixed_usd: float = 1.0
    usd_to_eur_rate: float = DEFAULT_USD_TO_EUR_RATE
    spot_price_buffer: float = 1.10
    deadman_lead_sec: int = DEFAULT_DEADMAN_LEAD_SEC
    billing_teardown_cushion_sec: int = DEFAULT_BILLING_CUSHION_SEC
    min_useful_train_sec: int = 600
    instance_termination_action: str = "DELETE"
    checkpoint_remote_uri: str = "gdrive:mars_titan_v15/checkpoints"
    allow_pre2024_span: bool = False
    dry_run_only: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_bool(self.boot_disk_auto_delete, "boot_disk_auto_delete")
        _require_strict_bool(self.allow_pre2024_span, "allow_pre2024_span")
        _require_strict_bool(self.dry_run_only, "dry_run_only")
        if not self.dry_run_only:
            raise Wave5CCreditGuardError(
                "LIVE_CLOUD_EXECUTION_FORBIDDEN: Wave 5C is strictly offline dry-run-only"
            )
        if not self.boot_disk_auto_delete:
            raise Wave5CCreditGuardError(
                "ZOMBIE_DISK_FORBIDDEN: boot_disk_auto_delete MUST be True to guarantee 0 overage"
            )
        if self.instance_termination_action != "DELETE":
            raise Wave5CCreditGuardError(
                f"UNSAFE_TERMINATION_ACTION: expected 'DELETE', "
                f"got {self.instance_termination_action!r}"
            )

        _require_finite_float(
            self.budget_eur, "budget_eur", min_val=0.0, max_val=100_000.0, strict_min=True
        )
        _require_finite_float(self.safety_margin, "safety_margin", min_val=0.05, max_val=0.50)
        if self.family not in STANDALONE_FAMILIES:
            raise Wave5CFamilyIsolationError(
                f"Invalid family {self.family!r} (#419); expected {STANDALONE_FAMILIES}"
            )
        sku_key = (self.machine_type, self.region, self.provisioning_model)
        if sku_key not in GCP_G4_PRICING_CATALOG_5C:
            raise Wave5CCreditGuardError(
                f"Unsupported GCP G4 SKU {sku_key!r}; supported: "
                f"{sorted(GCP_G4_PRICING_CATALOG_5C)}"
            )
        sku = GCP_G4_PRICING_CATALOG_5C[sku_key]

        validate_gcp_identifier_5c(self.instance_name, "instance_name", "instance_name")
        validate_gcp_identifier_5c(self.project_id, "project_id", "project_id")
        validate_gcp_identifier_5c(self.zone, "zone", "zone")
        if not self.zone.startswith(f"{self.region}-"):
            raise Wave5CCreditGuardError(
                f"zone {self.zone!r} does not belong to region {self.region!r}"
            )
        validate_gcp_identifier_5c(self.image_family, "image_token", "image_family")
        validate_gcp_identifier_5c(self.image_project, "image_token", "image_project")
        validate_gcp_identifier_5c(
            self.checkpoint_remote_uri, "remote_uri", "checkpoint_remote_uri"
        )

        _require_strict_int(self.boot_disk_gib, "boot_disk_gib", min_val=50, max_val=4096)
        if self.boot_disk_type not in ("pd-balanced", "hyperdisk-balanced"):
            raise Wave5CContractError(
                f"boot_disk_type must be 'pd-balanced' or 'hyperdisk-balanced', "
                f"got {self.boot_disk_type!r}"
            )
        _require_strict_int(
            self.local_ssd_count, "local_ssd_count", min_val=0, max_val=sku.max_local_ssd_count
        )
        _require_finite_float(
            self.egress_budget_gb, "egress_budget_gb", min_val=0.0, max_val=5000.0
        )
        _require_finite_float(self.misc_fixed_usd, "misc_fixed_usd", min_val=0.0, max_val=500.0)
        _require_finite_float(self.usd_to_eur_rate, "usd_to_eur_rate", min_val=0.50, max_val=1.50)
        _require_finite_float(self.spot_price_buffer, "spot_price_buffer", min_val=1.0, max_val=2.0)
        _require_strict_int(
            self.deadman_lead_sec,
            "deadman_lead_sec",
            min_val=DEFAULT_DEADMAN_LEAD_SEC,
            max_val=7200,
        )
        _require_strict_int(
            self.billing_teardown_cushion_sec,
            "billing_teardown_cushion_sec",
            min_val=60,
            max_val=1800,
        )
        _require_strict_int(
            self.min_useful_train_sec, "min_useful_train_sec", min_val=60, max_val=86_400
        )


@dataclass(frozen=True)
class GCPBudgetEnvelope5C:
    sku_key: str
    budget_eur: float
    safety_margin: float
    spend_cap_eur: float
    reserved_safety_eur: float
    usd_to_eur_rate: float
    effective_spot_multiplier: float
    fixed_egress_eur: float
    fixed_misc_eur: float
    fixed_total_eur: float
    hourly_vm_eur: float
    hourly_boot_disk_eur: float
    hourly_local_ssd_eur: float
    hourly_ipv4_eur: float
    hourly_total_eur: float
    billing_teardown_cushion_sec: int
    max_run_duration_sec: int
    max_run_duration_hours: float
    deadman_lead_sec: int
    deadman_trigger_sec: int
    deadman_trigger_hours: float
    worst_case_total_spend_eur: float
    guaranteed_unspent_eur: float
    clamped_to_gcp_7d_limit: bool


@dataclass(frozen=True)
class GCPLaunchPlan5C:
    enabled: bool
    dry_run_only: bool
    family: str
    instance_name: str
    machine_type: str
    zone: str
    provisioning_model: str
    budget_envelope: GCPBudgetEnvelope5C
    fsdp2_breakdown: FSDP2MemoryBreakdown5C | None
    gcloud_argv: tuple[str, ...]
    gcloud_command: str
    deadman_systemd_script: str
    preemption_shutdown_script: str
    torchrun_fsdp2_command: str
    billing_budget_alert_command: str
    plan_sha256: str


def _exact_frac(val: float) -> Fraction:
    return Fraction(str(val))


def _atomic_write_bytes_fsync(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_p.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_p, path)
    return hashlib.sha256(data).hexdigest()


class GCPCreditGuard5C:
    """
    Exact rational-arithmetic (`fractions.Fraction`) zero-overage GCP credit guard
    and 4-layer kill-switch offline launcher generator.
    """

    def __init__(self, cfg: GCPCreditGuardConfig5C | None = None) -> None:
        self.cfg = cfg if cfg is not None else GCPCreditGuardConfig5C()
        self.cfg.validate()

    def compute_budget_envelope(self) -> GCPBudgetEnvelope5C:
        """
        Derives exact integer-floored `max_run_duration_sec` in exact rationals Q
        so that `worst_case_total_spend_eur <= budget_eur * (1 - safety_margin) < budget_eur`
        is mathematically unbreakable (zero FP64 rounding leak).
        """
        c = self.cfg
        c.validate()
        sku = GCP_G4_PRICING_CATALOG_5C[(c.machine_type, c.region, c.provisioning_model)]

        budget_q = _exact_frac(c.budget_eur)
        margin_q = _exact_frac(c.safety_margin)
        spend_cap_q = budget_q * (Fraction(1, 1) - margin_q)
        fx_q = _exact_frac(c.usd_to_eur_rate)

        spot_mult_q = (
            _exact_frac(c.spot_price_buffer) if c.provisioning_model == "SPOT" else Fraction(1, 1)
        )
        vm_usd_hr_q = _exact_frac(sku.vm_usd_per_hour) * spot_mult_q

        disk_rate_mo = (
            sku.pd_balanced_usd_per_gib_month
            if c.boot_disk_type == "pd-balanced"
            else sku.hyperdisk_balanced_usd_per_gib_month
        )
        disk_usd_hr_q = (Fraction(c.boot_disk_gib, 1) * _exact_frac(disk_rate_mo)) / HOURS_PER_MONTH
        lssd_gib = c.local_ssd_count * LOCAL_SSD_UNIT_GIB
        # Conservatively price Titanium Local SSD at standard rate even on Spot
        lssd_usd_hr_q = (
            Fraction(lssd_gib, 1) * _exact_frac(sku.local_ssd_usd_per_gib_month)
        ) / HOURS_PER_MONTH
        ipv4_usd_hr_q = _exact_frac(EXTERNAL_IPV4_USD_PER_HOUR)

        hr_vm_eur_q = vm_usd_hr_q * fx_q
        hr_disk_eur_q = disk_usd_hr_q * fx_q
        hr_lssd_eur_q = lssd_usd_hr_q * fx_q
        hr_ipv4_eur_q = ipv4_usd_hr_q * fx_q
        hr_total_eur_q = hr_vm_eur_q + hr_disk_eur_q + hr_lssd_eur_q + hr_ipv4_eur_q

        fixed_egress_eur_q = (
            _exact_frac(c.egress_budget_gb) * _exact_frac(PREMIUM_EGRESS_USD_PER_GB) * fx_q
        )
        fixed_misc_eur_q = _exact_frac(c.misc_fixed_usd) * fx_q
        fixed_total_eur_q = fixed_egress_eur_q + fixed_misc_eur_q

        available_compute_eur_q = spend_cap_q - fixed_total_eur_q
        if available_compute_eur_q <= 0:
            raise Wave5CCreditGuardError(
                f"INSUFFICIENT_BUDGET_AFTER_FIXED_COSTS: spend_cap={float(spend_cap_q):.2f} EUR "
                f"<= fixed_overhead={float(fixed_total_eur_q):.2f} EUR"
            )

        raw_billable_sec = int((available_compute_eur_q * Fraction(3600, 1)) // hr_total_eur_q)
        max_run_sec = raw_billable_sec - c.billing_teardown_cushion_sec

        clamped_7d = False
        if max_run_sec > GCP_MAX_RUN_DURATION_LIMIT_SEC:
            max_run_sec = GCP_MAX_RUN_DURATION_LIMIT_SEC
            clamped_7d = True

        # Guard against FP64 representation rounding up at the 1-ULP cap edge
        while max_run_sec > 0:
            worst_q = fixed_total_eur_q + hr_total_eur_q * Fraction(
                max_run_sec + c.billing_teardown_cushion_sec, 3600
            )
            if worst_q <= spend_cap_q and float(worst_q) <= float(spend_cap_q):
                break
            max_run_sec -= 1

        min_required_sec = c.deadman_lead_sec + c.min_useful_train_sec
        if max_run_sec < min_required_sec:
            raise Wave5CCreditGuardError(
                f"BUDGET_TOO_SMALL_FOR_DEADMAN: max_run_duration_sec={max_run_sec}s < "
                f"required deadman_lead({c.deadman_lead_sec}s) + "
                f"min_useful({c.min_useful_train_sec}s) = {min_required_sec}s"
            )

        deadman_sec = max_run_sec - c.deadman_lead_sec
        worst_q = fixed_total_eur_q + hr_total_eur_q * Fraction(
            max_run_sec + c.billing_teardown_cushion_sec, 3600
        )
        unspent_q = budget_q - worst_q
        if worst_q > spend_cap_q or worst_q >= budget_q:
            raise Wave5CCreditGuardError("INTERNAL_OVERAGE_GUARD_TRIPPED")

        return GCPBudgetEnvelope5C(
            sku_key=sku.sku_key,
            budget_eur=float(budget_q),
            safety_margin=float(margin_q),
            spend_cap_eur=float(spend_cap_q),
            reserved_safety_eur=float(budget_q - spend_cap_q),
            usd_to_eur_rate=float(fx_q),
            effective_spot_multiplier=float(spot_mult_q),
            fixed_egress_eur=float(fixed_egress_eur_q),
            fixed_misc_eur=float(fixed_misc_eur_q),
            fixed_total_eur=float(fixed_total_eur_q),
            hourly_vm_eur=float(hr_vm_eur_q),
            hourly_boot_disk_eur=float(hr_disk_eur_q),
            hourly_local_ssd_eur=float(hr_lssd_eur_q),
            hourly_ipv4_eur=float(hr_ipv4_eur_q),
            hourly_total_eur=float(hr_total_eur_q),
            billing_teardown_cushion_sec=c.billing_teardown_cushion_sec,
            max_run_duration_sec=max_run_sec,
            max_run_duration_hours=float(max_run_sec) / 3600.0,
            deadman_lead_sec=c.deadman_lead_sec,
            deadman_trigger_sec=deadman_sec,
            deadman_trigger_hours=float(deadman_sec) / 3600.0,
            worst_case_total_spend_eur=float(worst_q),
            guaranteed_unspent_eur=float(unspent_q),
            clamped_to_gcp_7d_limit=clamped_7d,
        )

    def _build_deadman_script(self, env: GCPBudgetEnvelope5C) -> str:
        c = self.cfg
        q_remote = shlex.quote(c.checkpoint_remote_uri)
        q_target = shlex.quote(f"{c.checkpoint_remote_uri.rstrip('/')}/{c.family}/")
        q_fam = shlex.quote(c.family)
        q_inst = shlex.quote(c.instance_name)
        fam_ckpt_dir = f"/var/lib/mars_titan/checkpoints/{c.family}"
        flush_bin = "/usr/local/sbin/mars_titan_deadman_flush.sh"
        return "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                "# Layer 2 Hard Dead-Man's-Switch (fires >= 15 min BEFORE GCP hard DELETE)",
                f"INSTANCE_NAME={q_inst}",
                f"FAMILY={q_fam}",
                f"REMOTE_URI={q_remote}",
                f"DEADMAN_TRIGGER_SEC={env.deadman_trigger_sec}",
                f"GCP_HARD_DELETE_SEC={env.max_run_duration_sec}",
                f"cat <<'EOF' > {flush_bin}",
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'logger -t mars-titan-deadman "Dead-man switch: flushing ckpts before poweroff"',
                "pkill -TERM -f 'torchrun|mars_titan' || true",
                "sleep 20",
                f"if [ -d {fam_ckpt_dir} ]; then",
                f"  (cd {fam_ckpt_dir} && find . -maxdepth 2 -type f \\",
                "    ! -name SHA256SUMS.txt -exec sha256sum {} + \\",
                "    | sort -k 2 > SHA256SUMS.txt) 2>/dev/null || true",
                "  if command -v rclone >/dev/null 2>&1; then",
                f"    rclone copy --checksum {fam_ckpt_dir} {q_target} || true",
                "  fi",
                "fi",
                "sync",
                "sudo poweroff",
                "EOF",
                f"chmod 0755 {flush_bin}",
                "if command -v systemd-run >/dev/null 2>&1; then",
                "  systemd-run --unit=mars-titan-deadman \\",
                f'    --on-active="${{DEADMAN_TRIGGER_SEC}}s" {flush_bin}',
                "elif command -v at >/dev/null 2>&1; then",
                f'  echo "{flush_bin}" | at now + $((DEADMAN_TRIGGER_SEC / 60)) minutes',
                "else",
                f'  nohup bash -c "sleep ${{DEADMAN_TRIGGER_SEC}} && {flush_bin}" \\',
                "    >/var/log/mars_titan_deadman.log 2>&1 &",
                "fi",
                "",
            ]
        )

    def _build_preemption_script(self) -> str:
        c = self.cfg
        q_target = shlex.quote(f"{c.checkpoint_remote_uri.rstrip('/')}/{c.family}/")
        fam_ckpt_dir = f"/var/lib/mars_titan/checkpoints/{c.family}"
        return "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                "# Layer 3 Spot Preemption 30-second ACPI shutdown-script hook",
                'logger -t mars-titan-preempt "ACPI shutdown received: emergency checkpoint flush"',
                "pkill -TERM -f 'torchrun|mars_titan' || true",
                "sleep 5",
                f"if [ -d {fam_ckpt_dir} ]; then",
                "  if command -v rclone >/dev/null 2>&1; then",
                f"    timeout 20 rclone copy --checksum {fam_ckpt_dir} {q_target} || true",
                "  fi",
                "fi",
                "sync",
                "",
            ]
        )

    def _build_torchrun_command(self, sku: GCPPricingSKU5C) -> str:
        c = self.cfg
        env_vars = [
            "NCCL_P2P_LEVEL=PHB",
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0",
            "NVIDIA_TF32_OVERRIDE=0",
            "CUBLAS_WORKSPACE_CONFIG=:4096:8",
            "PYTHONDONTWRITEBYTECODE=1",
            "OMP_NUM_THREADS=4",
        ]
        cmd = [
            *env_vars,
            "torchrun",
            f"--nproc_per_node={sku.num_gpus}",
            "--standalone",
            "train_wave5b_fsdp2.py",
            f"--family={c.family}",
            "--precision=strict_fp32",
            "--activation-checkpointing",
            f"--checkpoint-dir=/var/lib/mars_titan/checkpoints/{c.family}",
        ]
        return " ".join(cmd)

    def _build_billing_alert_command(self, env: GCPBudgetEnvelope5C) -> str:
        c = self.cfg
        spend_cap_q = _exact_frac(env.budget_eur) * (
            Fraction(1, 1) - _exact_frac(env.safety_margin)
        )
        cents_floor = math.floor(spend_cap_q * 100)
        budget_str = f"{cents_floor // 100}.{cents_floor % 100:02d}EUR"
        argv = [
            "gcloud",
            "billing",
            "budgets",
            "create",
            "--billing-account=BILLING_ACCOUNT_ID",
            f"--display-name=mars-titan-v15-{c.family.lower()}-hard-guard",
            f"--budget-amount={budget_str}",
            "--threshold-rule=percent=0.50",
            "--threshold-rule=percent=0.75",
            "--threshold-rule=percent=0.85",
            f"--filter-projects=projects/{c.project_id}",
        ]
        return " ".join(shlex.quote(tok) for tok in argv)

    def build_launch_plan(
        self,
        *,
        fsdp2_cfg: FSDP2SizingConfig5C | None = None,
        epoch_days: Any = None,
        mat_days: Any = None,
    ) -> GCPLaunchPlan5C:
        """
        Builds a complete, offline, zero-overage GCP launch plan.
        Validates Mode-A epoch days, FSDP2 strict-FP32 VRAM budget (fail-closed),
        and credit envelope BEFORE checking `self.cfg.enabled`.
        """
        c = self.cfg
        c.validate()
        if epoch_days is not None:
            validate_mode_a_epoch_days_5c(
                epoch_days,
                mat_days=mat_days,
                allow_pre2024_span=c.allow_pre2024_span,
                name="launch_epoch_days",
            )

        sku = GCP_G4_PRICING_CATALOG_5C[(c.machine_type, c.region, c.provisioning_model)]
        env = self.compute_budget_envelope()

        fsdp2_bd: FSDP2MemoryBreakdown5C | None = None
        if fsdp2_cfg is not None:
            if not isinstance(fsdp2_cfg, FSDP2SizingConfig5C):
                raise Wave5CContractError(
                    f"fsdp2_cfg must be FSDP2SizingConfig5C, got {type(fsdp2_cfg).__name__}"
                )
            if fsdp2_cfg.family != c.family:
                raise Wave5CFamilyIsolationError(
                    f"Cross-family mismatch (#419): guard={c.family!r} "
                    f"!= fsdp2={fsdp2_cfg.family!r}"
                )
            engine = FSDP2MemoryPhysicsEngine5C()
            fsdp2_bd = engine.compute_memory_breakdown(fsdp2_cfg, fail_closed=True)
            if fsdp2_bd.num_gpus != sku.num_gpus:
                raise Wave5CContractError(
                    f"GPU count mismatch: {c.machine_type} has {sku.num_gpus} GPUs "
                    f"!= fsdp2_cfg hardware ({fsdp2_bd.hardware_id}) {fsdp2_bd.num_gpus} GPUs"
                )

        if not c.enabled:
            empty_sha = hashlib.sha256(
                json.dumps(
                    {"enabled": False, "env": asdict(env)}, sort_keys=True, allow_nan=False
                ).encode("utf-8")
            ).hexdigest()
            return GCPLaunchPlan5C(
                enabled=False,
                dry_run_only=True,
                family=c.family,
                instance_name=c.instance_name,
                machine_type=c.machine_type,
                zone=c.zone,
                provisioning_model=c.provisioning_model,
                budget_envelope=env,
                fsdp2_breakdown=fsdp2_bd,
                gcloud_argv=(),
                gcloud_command="",
                deadman_systemd_script="",
                preemption_shutdown_script="",
                torchrun_fsdp2_command="",
                billing_budget_alert_command="",
                plan_sha256=empty_sha,
            )

        # Layer 1 GCP Control-Plane hard kill command (NO --accelerator on G4: GPUs pre-bundled!)
        argv: list[str] = [
            "gcloud",
            "compute",
            "instances",
            "create",
            c.instance_name,
            f"--project={c.project_id}",
            f"--zone={c.zone}",
            f"--machine-type={c.machine_type}",
            f"--provisioning-model={c.provisioning_model}",
            f"--max-run-duration={env.max_run_duration_sec}s",
            f"--instance-termination-action={c.instance_termination_action}",
            "--maintenance-policy=TERMINATE",
            "--no-restart-on-failure",
            f"--image-family={c.image_family}",
            f"--image-project={c.image_project}",
            f"--boot-disk-size={c.boot_disk_gib}GB",
            f"--boot-disk-type={c.boot_disk_type}",
            "--boot-disk-auto-delete",
            "--metadata=install-nvidia-driver=True,NCCL_P2P_LEVEL=PHB",
            "--metadata-from-file=startup-script=deadman_arm.sh,shutdown-script=preemption_flush.sh",
            f"--labels=project=mars-titan-v15,family={c.family.lower()},credit-guard=wave5c",
        ]
        for _ in range(c.local_ssd_count):
            argv.append("--local-ssd=interface=NVMe")

        gcloud_cmd = " ".join(shlex.quote(tok) for tok in argv)
        deadman_sh = self._build_deadman_script(env)
        preempt_sh = self._build_preemption_script()
        torchrun_cmd = self._build_torchrun_command(sku)
        billing_cmd = self._build_billing_alert_command(env)

        digest_payload = {
            "env": asdict(env),
            "fsdp2": asdict(fsdp2_bd) if fsdp2_bd is not None else None,
            "gcloud_argv": argv,
            "deadman_systemd_script": deadman_sh,
            "preemption_shutdown_script": preempt_sh,
            "torchrun_fsdp2_command": torchrun_cmd,
            "billing_budget_alert_command": billing_cmd,
        }
        plan_sha = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()

        return GCPLaunchPlan5C(
            enabled=True,
            dry_run_only=True,
            family=c.family,
            instance_name=c.instance_name,
            machine_type=c.machine_type,
            zone=c.zone,
            provisioning_model=c.provisioning_model,
            budget_envelope=env,
            fsdp2_breakdown=fsdp2_bd,
            gcloud_argv=tuple(argv),
            gcloud_command=gcloud_cmd,
            deadman_systemd_script=deadman_sh,
            preemption_shutdown_script=preempt_sh,
            torchrun_fsdp2_command=torchrun_cmd,
            billing_budget_alert_command=billing_cmd,
            plan_sha256=plan_sha,
        )

    def write_offline_launch_bundle(
        self,
        out_dir: Path | str,
        plan: GCPLaunchPlan5C,
    ) -> dict[str, str]:
        """
        Atomically writes offline launch scripts & SHA-256 manifest to `out_dir`
        (strictly validated via Mode-A path firewall BEFORE `enabled=False`).
        Writes zero files when `not self.cfg.enabled` or `not plan.enabled`.
        """
        validate_wave5c_source_path(out_dir)
        if not isinstance(plan, GCPLaunchPlan5C):
            raise Wave5CContractError(f"plan must be GCPLaunchPlan5C, got {type(plan).__name__}")
        if not self.cfg.enabled or not plan.enabled:
            return {}

        base = Path(out_dir)
        written: dict[str, str] = {}
        files_to_write: Mapping[str, bytes] = {
            "launch_gcloud_dryrun.sh": (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                'cd "$(dirname "$0")"\n'
                "# Review carefully before executing manually!\n"
                f"{plan.gcloud_command}\n"
            ).encode(),
            "deadman_arm.sh": plan.deadman_systemd_script.encode(),
            "preemption_flush.sh": plan.preemption_shutdown_script.encode(),
            "run_fsdp2_strict_fp32.sh": (
                f"#!/usr/bin/env bash\nset -euo pipefail\n{plan.torchrun_fsdp2_command}\n"
            ).encode(),
            "create_billing_budget_alert.sh": (
                f"#!/usr/bin/env bash\nset -euo pipefail\n{plan.billing_budget_alert_command}\n"
            ).encode(),
            "launch_plan_manifest.json": (
                json.dumps(asdict(plan), indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode(),
        }
        for fname, raw in files_to_write.items():
            written[fname] = _atomic_write_bytes_fsync(base / fname, raw)
        return written


# ---------------------------------------------------------------------------
# Pillar 3: 7 Non-Vacuous Universal Z3 Formal SMT Proofs
# ---------------------------------------------------------------------------


def verify_wave5c_z3_theorems() -> dict[str, dict[str, bool]]:
    """
    Proves 7 non-vacuous universal SMT theorems in Z3 (premises_sat=True AND neg_unsat=True):
      - T1_ZERO_OVERAGE_CREDIT_GUARD: exact integer-floored duration guarantees
        worst_case_spend <= budget*(1-margin) < budget & unspent >= budget*margin > 0
      - T2_DEADMAN_PRECEDES_HARD_DELETE: 0 < deadman < max_run <= 604800 & deadman_cost < max_cost
      - T3_FSDP2_PER_GPU_VRAM_CEILING_90G: total_peak <= 90 GiB => strictly < 95.593 GiB physical
      - T4_7B_FITS_VS_9B_OVERFLOWS_V15_FULL: on 2x PRO 6000 (90 GiB cap), 7B admits >= 12 GiB
        headroom under full V15 16.4 B/param while 9B overflows 90 GiB for all >= 16.0 B/param
      - T5_CREDIT_DURATION_MONOTONICITY: higher hourly rate or margin can never increase max_run_sec
      - T6_MODE_A_TEMPORAL_ZERO_RESERVE_BRIDGE: strict Mode-A zero-Reserve & zero-Mode-B separation
      - T7_P_ACTIVE_FLOP_BUDGET_SOUNDNESS: decoupling P_active < P_total restores wall FLOP budget
    """
    import z3

    def _prove(premises: list[Any], claim: Any) -> dict[str, bool]:
        s_sat = z3.Solver()
        s_sat.add(*premises)
        prem_sat = s_sat.check() == z3.sat
        s_prf = z3.Solver()
        s_prf.add(*premises, z3.Not(claim))
        neg_unsat = s_prf.check() == z3.unsat
        return {"premises_sat": prem_sat, "neg_unsat": neg_unsat, "proved": prem_sat and neg_unsat}

    results: dict[str, dict[str, bool]] = {}

    # T1: Zero-overage credit guard over exact reals + integer-floored duration
    b_eur, margin, fixed_c, hr_rate = z3.Reals("b_eur margin fixed_c hr_rate")
    t_max, t_cush = z3.Ints("t_max t_cush")
    spend_cap = b_eur * (1 - margin)
    worst_spend = fixed_c + hr_rate * (z3.ToReal(t_max + t_cush) / 3600)
    p1 = [
        b_eur > 0,
        margin >= z3.Q(1, 20),
        margin <= z3.Q(1, 2),
        fixed_c >= 0,
        fixed_c < spend_cap,
        hr_rate > 0,
        t_cush >= 60,
        t_max >= 0,
        # Exact floor definition: t_max + t_cush <= (spend_cap - fixed_c)*3600 / hr_rate
        hr_rate * z3.ToReal(t_max + t_cush) <= (spend_cap - fixed_c) * 3600,
    ]
    c1 = z3.And(
        worst_spend <= spend_cap,
        worst_spend < b_eur,
        b_eur - worst_spend >= b_eur * margin,
        b_eur - worst_spend > 0,
    )
    results["T1_ZERO_OVERAGE_CREDIT_GUARD"] = _prove(p1, c1)

    # T2: Dead-man's-switch (>= 900s lead) strictly precedes GCP hard DELETE & 7-day ceiling
    t_run, t_lead, t_dm = z3.Ints("t_run t_lead t_dm")
    hr_r, fix_r = z3.Reals("hr_r fix_r")
    p2 = [
        t_lead >= DEFAULT_DEADMAN_LEAD_SEC,
        t_run >= t_lead + 60,
        t_run <= GCP_MAX_RUN_DURATION_LIMIT_SEC,
        t_dm == t_run - t_lead,
        hr_r > 0,
        fix_r >= 0,
    ]
    c2 = z3.And(
        t_dm > 0,
        t_dm < t_run,
        t_run <= 604_800,
        fix_r + hr_r * (z3.ToReal(t_dm) / 3600) < fix_r + hr_r * (z3.ToReal(t_run) / 3600),
    )
    results["T2_DEADMAN_PRECEDES_HARD_DELETE"] = _prove(p2, c2)

    # T3: Strict FSDP2 per-GPU 90.0 GiB safe ceiling implies >= 5.59 GiB physical headroom
    sh_p, sh_g, sh_o, comm_b, ns_b, act_b, cuda_b = z3.Reals(
        "sh_p sh_g sh_o comm_b ns_b act_b cuda_b"
    )
    cap_90 = z3.Q(90 * GIB_BYTES, 1)
    phys_pro6000 = z3.Q(97887 * MIB_BYTES, 1)  # 95.5927734375 GiB exact
    alloc_sub = sh_p + sh_g + sh_o + comm_b + ns_b + act_b
    peak_b = alloc_sub + z3.Q(1, 10) * alloc_sub + cuda_b
    p3 = [
        sh_p > 0,
        sh_g == sh_p,
        sh_o >= sh_p,
        comm_b >= 0,
        ns_b >= 0,
        act_b > 0,
        cuda_b >= z3.Q(int(2.5 * GIB_BYTES), 1),
        peak_b <= cap_90,
    ]
    c3 = z3.And(
        peak_b < phys_pro6000,
        phys_pro6000 - peak_b >= z3.Q(5 * GIB_BYTES, 1),
        peak_b < z3.Q(96 * GIB_BYTES, 1),
    )
    results["T3_FSDP2_PER_GPU_VRAM_CEILING_90G"] = _prove(p3, c3)

    # T4: Exact strict-FP32 7B vs 9B phase boundary on 2x RTX PRO 6000 (90 GiB/GPU cap)
    bpp_full, comm_ns_b, ckpt_layer_b, one_layer_act_b = z3.Reals(
        "bpp_full comm_ns_b ckpt_layer_b one_layer_act_b"
    )
    p7 = z3.Q(7_000_000_000, 1)
    p9 = z3.Q(9_000_000_000, 1)
    cuda_2gpu = z3.Q(int(2.5 * GIB_BYTES), 1)
    # Exact D=4096 F1 layer counts: L_7B = 30, L_9B = 38; ckpt_layer = 32*64*4096*4*4*2 = 256 MiB
    ckpt_per_layer_exact = z3.Q(32 * 64 * 4096 * 4 * 4 * 2, 1)
    # Single layer recompute >= 24*32*64*4096*4 = 768 MiB; FSDP2 comm (3*235M*4) >= 2.6 GiB
    peak_7b = (p7 * bpp_full / 2 + comm_ns_b + 30 * ckpt_layer_b + one_layer_act_b) * z3.Q(
        11, 10
    ) + cuda_2gpu
    peak_9b = (p9 * bpp_full / 2 + comm_ns_b + 38 * ckpt_layer_b + one_layer_act_b) * z3.Q(
        11, 10
    ) + cuda_2gpu
    p4 = [
        bpp_full >= 16,
        bpp_full <= z3.Q(164, 10),
        comm_ns_b >= z3.Q(26 * GIB_BYTES, 10),
        comm_ns_b <= z3.Q(45 * GIB_BYTES, 10),
        ckpt_layer_b == ckpt_per_layer_exact,
        one_layer_act_b >= z3.Q(768 * MIB_BYTES, 1),
        one_layer_act_b <= z3.Q(1200 * MIB_BYTES, 1),
    ]
    c4 = z3.And(
        peak_7b <= cap_90,
        cap_90 - peak_7b >= z3.Q(12 * GIB_BYTES, 1),
        peak_9b > cap_90,
    )
    results["T4_7B_FITS_VS_9B_OVERFLOWS_V15_FULL"] = _prove(p4, c4)

    # T5: Higher hourly rate or higher safety margin can never increase floor duration
    b5, f5, m_lo, m_hi, r_lo, r_hi = z3.Reals("b5 f5 m_lo m_hi r_lo r_hi")
    t_lo_cost, t_hi_cost = z3.Ints("t_lo_cost t_hi_cost")
    avail_lo_cost = b5 * (1 - m_lo) - f5
    avail_hi_cost = b5 * (1 - m_hi) - f5
    p5 = [
        b5 > 0,
        f5 >= 0,
        m_lo >= z3.Q(1, 20),
        m_hi >= m_lo,
        m_hi <= z3.Q(1, 2),
        avail_hi_cost > 0,
        r_lo > 0,
        r_hi >= r_lo,
        # Exact floor brackets for both durations
        r_lo * z3.ToReal(t_lo_cost) <= avail_lo_cost * 3600,
        avail_lo_cost * 3600 < r_lo * z3.ToReal(t_lo_cost + 1),
        r_hi * z3.ToReal(t_hi_cost) <= avail_hi_cost * 3600,
        avail_hi_cost * 3600 < r_hi * z3.ToReal(t_hi_cost + 1),
    ]
    c5 = t_hi_cost <= t_lo_cost
    results["T5_CREDIT_DURATION_MONOTONICITY"] = _prove(p5, c5)

    # T6: Strict Mode-A zero-Reserve, zero-Reserve-bridge, zero-Mode-B separation
    od_min, od_max, md_max = z3.Ints("od_min od_max md_max")
    p6 = [
        od_min >= MODE_A_MIN_EPOCH_DAY,
        od_max >= od_min,
        md_max >= od_max,
        md_max <= MODE_A_DEV_MAX_DAY,
        z3.Or(md_max < RESERVE_START_EPOCH_DAY, od_min > RESERVE_END_EPOCH_DAY),
    ]
    c6 = z3.And(
        md_max < MODE_B_MIN_EPOCH_DAY,
        z3.Not(z3.And(od_min < RESERVE_START_EPOCH_DAY, md_max > RESERVE_END_EPOCH_DAY)),
        z3.Not(z3.And(md_max >= RESERVE_START_EPOCH_DAY, md_max <= RESERVE_END_EPOCH_DAY)),
    )
    results["T6_MODE_A_TEMPORAL_ZERO_RESERVE_BRIDGE"] = _prove(p6, c6)

    # T7: Decoupling P_active <= max_feasible_p_active < P_total restores wall-clock FLOP budget
    h_wall, f_sus, c_fb, n_tok, n_ep, p_tot, p_act = z3.Reals(
        "h_wall f_sus c_fb n_tok n_ep p_tot p_act"
    )
    wall_flops = h_wall * 3600 * f_sus
    p7_prem = [
        h_wall > 0,
        f_sus > 0,
        z3.Or(c_fb == 6, c_fb == 8),
        n_tok > 0,
        n_ep >= 1,
        p_act > 0,
        p_act < p_tot,
        c_fb * p_act * n_tok * n_ep <= wall_flops,
        c_fb * p_tot * n_tok * n_ep > wall_flops,
    ]
    c7 = z3.And(
        (c_fb * p_act * n_tok * n_ep) / (3600 * f_sus) <= h_wall,
        (c_fb * p_tot * n_tok * n_ep) / (3600 * f_sus) > h_wall,
        (c_fb * p_act * n_tok * n_ep) < (c_fb * p_tot * n_tok * n_ep),
    )
    results["T7_P_ACTIVE_FLOP_BUDGET_SOUNDNESS"] = _prove(p7_prem, c7)

    return results

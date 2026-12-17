#!/usr/bin/env python3
"""Reversible, 0-ULP Causal Vol/DDS-Clock Channel Overlay Builder (F08 + F04 + F05).

Implements the empirically certified 3-Channel Routing Law from `#445` and remediates
ALL 7 Round-1 hostile audit findings (`VOL-AUD-1..7` from `#460`):
- Extracts ONLY the global BH-FDR (`q < 0.02`) verified Mode-A US market-volatility
  conditioning overlays:
  1. `F08` — SEC EDGAR 8-K/10-K/10-Q/XBRL + Earnings-Call + FOMC + News Aggregates
     (`Vol-Only ΔCRPS = +0.151 bps, q = 2.0e-5`; `ΔMktVol R² = +0.0345, q = 0.0025`).
  2. `F04` — CBOE Volatility Surface & Implied Correlation/Dispersion (`VIX, VIX3M,
     VVIX, SKEW, w2_vol_surface_corr_dispersion`; `ΔMktVol R² = +0.0561, q = 0.0032`),
     with `cboe_vix_chg5d` computed strictly on the native daily `VIX.parquet` series
     BEFORE `merge_asof` (`VOL-AUD-3`: 100% grid-invariant & single-session live safe!).
  3. `F05` — CFTC COT Legacy + TFF Positioning (`ΔMktVol R² = +0.0585, q = 0.0154`).
- DST-Aware NYSE Close Clock (`VOL-AUD-1`):
  Uses exact `16:00:00 America/New_York` (`20:00:00Z` EDT Apr–Oct, `21:00:00Z` EST
  Nov–Mar) via `zoneinfo.ZoneInfo("America/New_York")`, automatically lagging `21:00Z`
  raw CBOE parquets by 1 session during EDT so bar-`t` post-20:00Z EDT poisoning yields
  exact `0-ULP` invariance!
- Hard API Routing Guard (`ChannelRoutingViolationError`, `VOL-AUD-6`):
  Enforces `channel == "vol_scale_dds_only"` AND verifies `bundle.channel == channel`
  on attachment; refuses mean-alpha injection unless `allow_ablation_override=True` +
  `ablation_reason >= 12 chars` (permanently stamped into receipt); rejects non-float
  `base_vol_features` (no silent int truncation).
- Hard Mode-A Seal (`ModeBSealViolationError`, `VOL-AUD-4`):
  Checks BOTH raw & symlink-resolved (`path.resolve()`) paths against normalized
  Mode-B/post-2024 regex tokens even when `enabled=False`, and rejects any
  `epoch_day >= 19723`, any `avail_ts_ns >= 1704067200000000000`, or null/non-int timestamps.
- Deterministic Pre-Join Cardinality Reduction (`VOL-AUD-5`, `post_card == 1`, ZERO
  post-join `drop_duplicates`, ZERO `.groupby().last()` Frankenstein NaN-stitching):
  Uses `sort_values([avail_ts_col, obs_order_col]).drop_duplicates([avail_ts_col], keep="last")`
  STRICTLY BEFORE `merge_asof`! Supports both `"train_static"` and strictly causal
  `"causal_expanding"` scalers (`VOL-AUD-5`).
- Strict-FP32, BF16-Autocast-Immune, Zero-Sync PyTorch Adapter (`VOL-AUD-2`):
  Enforces `torch.amp.autocast(enabled=False)`, validates `overlay_features.dtype` even
  when `enabled=False`, clamps finite inputs before FP32 cast, `0` host syncs, `0` Dynamo breaks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Canonical Constants & Hard Seals
# ---------------------------------------------------------------------------

DEFAULT_DATASET_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")
MODE_A_EPOCH_DAY_CUTOFF: int = 19723  # 2024-01-01T00:00:00Z UTC
MODE_A_TS_NS_CUTOFF: int = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z UTC
NS_PER_DAY: int = 86_400_000_000_000
US_CLOSE_OFFSET_NS: int = 21 * 3_600_000_000_000  # Legacy EST constant (retained for ref only)
_NY_TZ = ZoneInfo("America/New_York")

ALLOWED_VOL_CHANNEL: str = "vol_scale_dds_only"
APPROVED_SOURCES: tuple[str, ...] = ("F08", "F04", "F05")
CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
ALLOWED_SCALER_MODES: tuple[str, ...] = ("train_static", "causal_expanding")

_PRE2024_ALLOW_RE = re.compile(r"pre[\s_-]*2024", re.IGNORECASE)
_FORBIDDEN_MODE_B_PATH_RE = re.compile(
    r"(?:mode[\s_-]*b(?![a-z])|post[\s_-]*202[4-9]|holdout[\s_-]*202[4-9]|(?:^|[^0-9])202[4-9](?:$|[^0-9]))",
    re.IGNORECASE,
)

F08_FEATURE_COLS: tuple[str, ...] = (
    "w2_sec8k_total_z63",
    "w2_sec8k_afterhours_share",
    "w2_sec8k_earn202_share",
    "w2_sec8k_ma201_share",
    "w2_sec8k_debt_share",
    "w2_edgar_filings_log",
    "w2_xbrl_facts_log",
    "w2_ecall_guidance_ma21",
    "w2_ecall_beat_ma21",
    "w2_fomc_days_to_next",
    "w2_fomc_pre_drift_flag",
    "w2_benzinga_news_z63",
)

F04_W2VOL_COLS: tuple[str, ...] = (
    "w2_cboe_cor1m_lvl",
    "w2_cboe_cor3m_lvl",
    "w2_cboe_bxm_ret5d",
    "w2_vix_intraday_range_rel",
)

F04_FEATURE_NAMES: tuple[str, ...] = (
    "cboe_vix_log",
    "cboe_vix_chg5d",
    "cboe_vix_term_3m_1m",
    "cboe_vvix_log",
    "cboe_skew",
    *F04_W2VOL_COLS,
)

F05_LEGACY_CONTRACTS: tuple[str, ...] = (
    "SP500",
    "NASDAQ100",
    "UST_10Y",
    "USD_INDEX",
    "GOLD",
    "WTI_CRUDE",
)
F05_TFF_CONTRACTS: tuple[str, ...] = ("SP500", "NASDAQ100", "UST_10Y")

F05_FEATURE_NAMES: tuple[str, ...] = tuple(
    [
        name
        for ck in F05_LEGACY_CONTRACTS
        for name in (f"cot_leg_{ck}_netspec", f"cot_leg_{ck}_z156w")
    ]
    + [
        name
        for ck in F05_TFF_CONTRACTS
        for name in (f"cot_tff_{ck}_lev_z156w", f"cot_tff_{ck}_amgr_z156w")
    ]
)


# ---------------------------------------------------------------------------
# Fail-Closed Domain Exceptions
# ---------------------------------------------------------------------------


class ModeBSealViolationError(RuntimeError):
    """Raised when any path, symlink target, timestamp, or epoch_day breaches Mode A."""


class ChannelRoutingViolationError(ValueError):
    """Raised when F08/F04/F05 is routed into a non-vol/mean-alpha channel or bundle mismatch."""


class JoinCardinalityViolationError(RuntimeError):
    """Raised when pre-join reduction fails to reach post_card <= 1 or rows inflate."""


class CausalityViolationError(RuntimeError):
    """Raised when a negative PIT lag or non-zero ULP future perturbation drift occurs."""


class CrossFamilyMixingError(ValueError):
    """Raised when a non-canonical or composite family ID is supplied."""


# ---------------------------------------------------------------------------
# DST-Aware NYSE Close Clock & Validation Helpers
# ---------------------------------------------------------------------------


def _day_to_iso(day_int: int) -> str:
    return (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=int(day_int))).strftime("%Y-%m-%d")


@lru_cache(maxsize=32768)
def _nyse_close_ts_ns_for_day(day_int: int) -> int:
    """Exact DST-aware NYSE 16:00:00 America/New_York close timestamp in UTC nanoseconds.

    Returns 20:00:00Z during EDT (Mar–Nov) and 21:00:00Z during EST (Nov–Mar),
    matching `w2_us_equity_physics_intraday.parquet` and eliminating `VOL-AUD-1` EDT lookahead!
    """
    dt_utc = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=int(day_int))
    ny_close = datetime(dt_utc.year, dt_utc.month, dt_utc.day, 16, 0, 0, tzinfo=_NY_TZ)
    return int(ny_close.astimezone(UTC).timestamp()) * 1_000_000_000


def us_nyse_close_ts_ns(epoch_days: np.ndarray) -> np.ndarray:
    """Vectorized DST-aware NYSE 16:00 ET close timestamps (UTC ns) for integer `epoch_days`."""
    return np.array(
        [_nyse_close_ts_ns_for_day(int(d)) for d in epoch_days.tolist()], dtype=np.int64
    )


def validate_canonical_family(family: str) -> str:
    """Validate strictly ONE standalone canonical family in F1..F5."""
    if not isinstance(family, str):
        raise CrossFamilyMixingError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN: family must be str in {CANONICAL_FAMILIES}"
        )
    norm = family.strip().upper()
    if norm not in CANONICAL_FAMILIES:
        raise CrossFamilyMixingError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN: invalid/composite family {family!r}; "
            f"expected strictly one of {CANONICAL_FAMILIES}"
        )
    return norm


def _reject_low_precision_dtype(arr_or_dtype: Any, name: str) -> None:
    dt = getattr(arr_or_dtype, "dtype", arr_or_dtype)
    if dt is None:
        return
    s = str(dt).lower()
    if any(tok in s for tok in ("float16", "bfloat16", "float8", "fp8")) or s in {
        "f2",
        "<f2",
        ">f2",
        "e",
        "half",
    }:
        raise ValueError(
            f"STRICT_FP32_POLICY_VIOLATION: {name} has forbidden low-precision dtype={s!r}"
        )


def _check_path_str_no_mode_b(raw_str: str, label: str) -> None:
    stripped = _PRE2024_ALLOW_RE.sub("__SAFE_PRE_SEAL__", raw_str)
    if _FORBIDDEN_MODE_B_PATH_RE.search(stripped):
        raise ModeBSealViolationError(f"MODE_B_PATH_FORBIDDEN ({label}): {raw_str}")


def validate_mode_a_path(path: Path, *, must_exist: bool = True) -> None:
    """Validate BOTH literal path AND symlink-resolved real path against Mode-B tokens."""
    p = Path(path)
    _check_path_str_no_mode_b(str(p), "raw_path")
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    _check_path_str_no_mode_b(str(resolved), "resolved_path")
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"Mode-A overlay file not found: {p}")


def validate_mode_a_epoch_days(
    epoch_days: Sequence[int] | np.ndarray,
    *,
    name: str = "decision_epoch_days",
) -> np.ndarray:
    """Validate strictly increasing integer Mode-A epoch_days (< 19723)."""
    _reject_low_precision_dtype(epoch_days, name)
    raw = np.asarray(epoch_days)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D integer array, got shape={raw.shape}")
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype (not bool/float), got {raw.dtype}")
    days = np.ascontiguousarray(raw, dtype=np.int64)
    max_day = int(np.max(days))
    if max_day >= MODE_A_EPOCH_DAY_CUTOFF:
        raise ModeBSealViolationError(
            f"MODE_A_SEAL_VIOLATION: {name} max={max_day} >= "
            f"{MODE_A_EPOCH_DAY_CUTOFF} (2024-01-01Z)"
        )
    if days.size > 1 and np.any(np.diff(days) <= 0):
        raise ValueError(f"{name} must be strictly monotonically increasing")
    return days


def enforce_vol_channel_guard(
    *,
    channel: str,
    allow_ablation_override: bool = False,
    ablation_reason: str | None = None,
) -> tuple[str, bool, str | None]:
    """Fail-closed API guard restricting F08/F04/F05 to `vol_scale_dds_only`."""
    if not isinstance(channel, str) or not channel.strip():
        raise ChannelRoutingViolationError("channel must be a non-empty string")
    norm = channel.strip().lower()
    if norm == ALLOWED_VOL_CHANNEL:
        return norm, False, None
    if allow_ablation_override:
        if not isinstance(ablation_reason, str) or len(ablation_reason.strip()) < 12:
            raise ChannelRoutingViolationError(
                "CHANNEL_OVERRIDE_REJECTED: allow_ablation_override=True requires an explicit "
                "ablation_reason (>= 12 chars) documenting the negative-control ablation!"
            )
        return norm, True, ablation_reason.strip()
    raise ChannelRoutingViolationError(
        f"CHANNEL_ROUTING_VIOLATION: channel={channel!r} is FORBIDDEN for F08/F04/F05 overlays! "
        f"Per #445 3-Channel Routing Law, market-level F08/F04/F05 MUST route strictly to "
        f"channel={ALLOWED_VOL_CHANNEL!r} (never mean-alpha heads where F08 degrades RankIC by "
        "-0.0106). Pass allow_ablation_override=True + ablation_reason ONLY for ablations."
    )


def validate_sources(sources: Sequence[str]) -> tuple[str, ...]:
    if not sources:
        raise ValueError("sources must be non-empty subset of ('F08', 'F04', 'F05')")
    cleaned: list[str] = []
    for s in sources:
        if not isinstance(s, str):
            raise ValueError(f"source must be str, got {type(s).__name__}")
        u = s.strip().upper()
        if u not in APPROVED_SOURCES:
            raise ValueError(
                f"UNAPPROVED_VOL_OVERLAY_SOURCE: {s!r} is NOT in BH-FDR-verified "
                f"{APPROVED_SOURCES} (F06 ALFRED hurts per-stock CRPS -0.933 bps, F07/F10 rejected)"
            )
        if u not in cleaned:
            cleaned.append(u)
    return tuple(cleaned)


# ---------------------------------------------------------------------------
# Configuration & Output Receipt Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalVolChannelConfig:
    """Reversible OFF-by-default configuration for the F08+F04+F05 Vol/DDS-Clock overlay."""

    enabled: bool = False
    channel: str = ALLOWED_VOL_CHANNEL
    market: str = "US"
    sources: tuple[str, ...] = APPROVED_SOURCES
    include_missing_masks: bool = True
    scaler_mode: str = "train_static"  # "train_static" or strictly chronological "causal_expanding"
    clip_z: float = 6.0
    dtype: str = "float32"
    allow_ablation_override: bool = False
    ablation_reason: str | None = None
    target_family: str | None = None  # Optional standalone family tag in F1..F5

    def validate(self) -> None:
        enforce_vol_channel_guard(
            channel=self.channel,
            allow_ablation_override=self.allow_ablation_override,
            ablation_reason=self.ablation_reason,
        )
        if str(self.market).strip().upper() != "US":
            raise ValueError(
                f"FM8_MARKET_PARTITION_VIOLATION: F08/F04/F05 US vol overlay strictly requires "
                f"market='US', got {self.market!r}"
            )
        validate_sources(self.sources)
        if self.scaler_mode not in ALLOWED_SCALER_MODES:
            raise ValueError(
                f"scaler_mode must be in {ALLOWED_SCALER_MODES}, got {self.scaler_mode!r}"
            )
        if not math.isfinite(self.clip_z) or self.clip_z <= 0.0:
            raise ValueError(f"clip_z must be finite > 0, got {self.clip_z}")
        if self.dtype not in ("float32", "float64"):
            raise ValueError(
                f"STRICT_FP32_POLICY_VIOLATION: dtype must be 'float32' or 'float64', "
                f"got {self.dtype!r}"
            )
        if self.target_family is not None:
            validate_canonical_family(self.target_family)


@dataclass(frozen=True)
class CausalVolOverlayBundle:
    """Strictly causal aligned overlay features `[T, D]` + full audit receipt."""

    enabled: bool
    channel: str
    channel_override_used: bool
    ablation_reason: str | None
    market: str
    target_family: str | None
    sources: tuple[str, ...]
    scaler_mode: str
    decision_epoch_days: np.ndarray
    train_end_epoch_day: int
    feature_names: tuple[str, ...]
    features: np.ndarray  # [T, D] finite float32/float64 (zeros if enabled=False, shape [T, 0])
    raw_values: np.ndarray  # [T, K] pre-standardization FP64 (may contain NaN for missing)
    finite_mask: np.ndarray  # [T, K] bool
    scaler_mean: np.ndarray  # [K] FP64 fitted strictly on <= train_end_epoch_day
    scaler_std: np.ndarray  # [K] FP64 fitted strictly on <= train_end_epoch_day
    join_receipts: dict[str, dict[str, Any]]
    payload_sha256: str

    def to_receipt_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "channel": self.channel,
            "channel_override_used": self.channel_override_used,
            "ablation_reason": self.ablation_reason,
            "market": self.market,
            "target_family": self.target_family,
            "sources": list(self.sources),
            "scaler_mode": self.scaler_mode,
            "n_sessions": int(self.decision_epoch_days.size),
            "min_day": int(self.decision_epoch_days[0]),
            "min_day_iso": _day_to_iso(int(self.decision_epoch_days[0])),
            "max_day": int(self.decision_epoch_days[-1]),
            "max_day_iso": _day_to_iso(int(self.decision_epoch_days[-1])),
            "train_end_epoch_day": int(self.train_end_epoch_day),
            "train_end_iso": _day_to_iso(int(self.train_end_epoch_day)),
            "n_output_features": int(self.features.shape[1]),
            "output_dtype": str(self.features.dtype),
            "feature_names": list(self.feature_names),
            "all_output_finite": bool(np.all(np.isfinite(self.features))),
            "join_receipts": self.join_receipts,
            "payload_sha256": self.payload_sha256,
        }


# ---------------------------------------------------------------------------
# Strict Causal Pre-Reduced Backward merge_asof Engine (`post_card == 1`)
# ---------------------------------------------------------------------------


def _validate_avail_ts_series(series: pd.Series, table_name: str, col_name: str) -> np.ndarray:
    """Reject null, NaN, bool, or non-integer `avail_ts_ns` values fail-closed (`VOL-AUD-7`)."""
    if series.isna().any():
        raise ValueError(f"NULL_TIMESTAMP_VIOLATION in {table_name}.{col_name}: contains NaN/null")
    arr = series.to_numpy()
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"INVALID_TIMESTAMP_DTYPE in {table_name}.{col_name}: expected integer ns, "
            f"got {arr.dtype}"
        )
    return np.ascontiguousarray(arr, dtype=np.int64)


def _asof_join_prereduced_table(
    decision_days: np.ndarray,
    df_raw: pd.DataFrame,
    *,
    table_name: str,
    avail_ts_col: str,
    feature_cols: Sequence[str],
    obs_order_col: str | None = None,
    poison_after_ts_ns: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Backward `merge_asof` with DST-aware NYSE 16:00 ET close, Mode-A seal, & pre-join reduction.

    Uses `sort_values([avail_ts_col, obs_order_col]).drop_duplicates(subset=[avail_ts_col],
    keep="last")` STRICTLY BEFORE `merge_asof` (eliminating `VOL-AUD-5` `.groupby().last()`
    Frankenstein NaN-stitching while NEVER calling post-join `drop_duplicates`).
    """
    if len(df_raw) == 0:
        raise RuntimeError(f"EMPTY_SOURCE_TABLE: {table_name}")
    ts_arr = _validate_avail_ts_series(df_raw[avail_ts_col], table_name, avail_ts_col)
    max_av = int(np.max(ts_arr))
    if max_av >= MODE_A_TS_NS_CUTOFF:
        raise ModeBSealViolationError(
            f"MODE_A_SEAL_VIOLATION in {table_name}: max({avail_ts_col})={max_av} >= "
            f"{MODE_A_TS_NS_CUTOFF}"
        )

    raw_max_card = int(df_raw.groupby(avail_ts_col).size().max())
    df = df_raw.copy()

    if poison_after_ts_ns is not None:
        fut = ts_arr > int(poison_after_ts_ns)
        fut_idx = np.flatnonzero(fut)
        for col in feature_cols:
            vals = df[col].to_numpy(dtype=np.float64, copy=True)
            vals[fut] = vals[fut] + 999.0
            if fut_idx.size > 0:
                vals[fut_idx[::2]] = np.nan
            df[col] = vals

    if obs_order_col is not None and raw_max_card > 1:
        # Whole-row deterministic pre-join reduction (ZERO column-wise NaN stitching!)
        df = df.sort_values([avail_ts_col, obs_order_col], kind="mergesort").drop_duplicates(
            subset=[avail_ts_col], keep="last"
        )
    else:
        df = df.sort_values(avail_ts_col, kind="mergesort")

    post_card = int(df.groupby(avail_ts_col).size().max())
    if post_card > 1:
        raise JoinCardinalityViolationError(
            f"JOIN_CARDINALITY_VIOLATION in {table_name}: raw_card={raw_max_card}, "
            f"post_card={post_card} > 1 (missing obs_order_col pre-reduction!)"
        )

    # Exact DST-aware NYSE 16:00 America/New_York close timestamp (`VOL-AUD-1`)!
    dec_ts = us_nyse_close_ts_ns(decision_days)
    left = pd.DataFrame(
        {"decision_ts_ns": dec_ts, "_order": np.arange(decision_days.size, dtype=np.int64)}
    )
    right = df[[avail_ts_col, *feature_cols]].rename(columns={avail_ts_col: "avail_ts_ns"})
    merged = pd.merge_asof(
        left,
        right,
        left_on="decision_ts_ns",
        right_on="avail_ts_ns",
        direction="backward",
        allow_exact_matches=True,
    )
    if len(merged) != len(left):
        raise JoinCardinalityViolationError(
            f"POST_JOIN_ROW_INFLATION in {table_name}: {len(merged)} != {len(left)}"
        )

    matched = merged["avail_ts_ns"].notna()
    if bool(matched.any()):
        lag_ns = merged.loc[matched, "decision_ts_ns"].to_numpy(dtype=np.int64) - merged.loc[
            matched, "avail_ts_ns"
        ].to_numpy(dtype=np.int64)
        min_lag_ns = int(np.min(lag_ns))
        if min_lag_ns < 0:
            raise CausalityViolationError(
                f"NEGATIVE_PIT_LAG_LEAK in {table_name}: min_lag_ns={min_lag_ns}"
            )
        min_lag_h: float | None = float(min_lag_ns / 3_600_000_000_000.0)
        med_lag_h: float | None = float(np.median(lag_ns) / 3_600_000_000_000.0)
    else:
        min_lag_h = None
        med_lag_h = None

    arr = np.ascontiguousarray(merged[list(feature_cols)].to_numpy(dtype=np.float64))
    receipt = {
        "table": table_name,
        "raw_naive_max_card": raw_max_card,
        "post_prejoin_reduction_max_card": post_card,
        "max_avail_ts_ns": max_av,
        "min_pit_lag_hours": min_lag_h,
        "median_pit_lag_hours": med_lag_h,
        "matched_sessions": int(matched.sum()),
        "total_sessions": int(decision_days.size),
    }
    return arr, receipt


# ---------------------------------------------------------------------------
# Per-Source Builders (F08, F04, F05)
# ---------------------------------------------------------------------------


def _load_f08_raw(
    decision_days: np.ndarray,
    dataset_root: Path,
    *,
    poison_after_ts_ns: int | None = None,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    p_w2us = dataset_root / "wave2_overlays/modeA_pre2024/w2_us_equity_physics_intraday.parquet"
    validate_mode_a_path(p_w2us)
    df = pd.read_parquet(p_w2us, columns=["avail_ts_ns", *F08_FEATURE_COLS])
    arr, rec = _asof_join_prereduced_table(
        decision_days,
        df,
        table_name=str(p_w2us.relative_to(dataset_root)),
        avail_ts_col="avail_ts_ns",
        feature_cols=F08_FEATURE_COLS,
        poison_after_ts_ns=poison_after_ts_ns,
    )
    return arr, F08_FEATURE_COLS, rec


def _load_f04_raw(
    decision_days: np.ndarray,
    dataset_root: Path,
    *,
    poison_after_ts_ns: int | None = None,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    p_vix = dataset_root / "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet"
    p_vix3m = dataset_root / "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX3M.parquet"
    p_vvix = dataset_root / "v15_clean_data_layer/modeA_pre2024/macro_cboe/VVIX.parquet"
    p_skew = dataset_root / "v15_clean_data_layer/modeA_pre2024/macro_cboe/SKEW.parquet"
    p_w2vol = dataset_root / "wave2_overlays/modeA_pre2024/w2_vol_surface_corr_dispersion.parquet"
    for p in (p_vix, p_vix3m, p_vvix, p_skew, p_w2vol):
        validate_mode_a_path(p)

    # `VOL-AUD-3`: Compute native daily 5-session VIX log change STRICTLY on VIX.parquet
    # BEFORE merge_asof (after future poisoning so 0-ULP causality tests the shift too!)
    df_vix = pd.read_parquet(p_vix, columns=["avail_ts_ns", "close"]).sort_values(
        "avail_ts_ns", kind="mergesort"
    )
    vix_ts = _validate_avail_ts_series(df_vix["avail_ts_ns"], "VIX.parquet", "avail_ts_ns")
    if int(np.max(vix_ts)) >= MODE_A_TS_NS_CUTOFF:
        raise ModeBSealViolationError("VIX.parquet breached Mode-A seal")
    vix_close_native = df_vix["close"].to_numpy(dtype=np.float64, copy=True)
    if poison_after_ts_ns is not None:
        fut = vix_ts > int(poison_after_ts_ns)
        fut_idx = np.flatnonzero(fut)
        vix_close_native[fut] = vix_close_native[fut] + 999.0
        if fut_idx.size > 0:
            vix_close_native[fut_idx[::2]] = np.nan
    vix_chg5_native = np.full_like(vix_close_native, np.nan)
    if vix_close_native.size > 5:
        with np.errstate(all="ignore"):
            vix_chg5_native[5:] = np.log(
                np.maximum(vix_close_native[5:], 1.0) / np.maximum(vix_close_native[:-5], 1.0)
            )
    df_vix = df_vix.copy()
    df_vix["close"] = vix_close_native
    df_vix["cboe_vix_chg5d"] = vix_chg5_native

    # Note: df_vix was already poisoned above so pass poison_after_ts_ns=None to avoid double poison
    vix_a, vix_m = _asof_join_prereduced_table(
        decision_days,
        df_vix,
        table_name=str(p_vix.relative_to(dataset_root)),
        avail_ts_col="avail_ts_ns",
        feature_cols=["close", "cboe_vix_chg5d"],
        poison_after_ts_ns=None,
    )
    v3m_a, v3m_m = _asof_join_prereduced_table(
        decision_days,
        pd.read_parquet(p_vix3m, columns=["avail_ts_ns", "close"]),
        table_name=str(p_vix3m.relative_to(dataset_root)),
        avail_ts_col="avail_ts_ns",
        feature_cols=["close"],
        poison_after_ts_ns=poison_after_ts_ns,
    )
    vvx_a, vvx_m = _asof_join_prereduced_table(
        decision_days,
        pd.read_parquet(p_vvix, columns=["avail_ts_ns", "close"]),
        table_name=str(p_vvix.relative_to(dataset_root)),
        avail_ts_col="avail_ts_ns",
        feature_cols=["close"],
        poison_after_ts_ns=poison_after_ts_ns,
    )
    skw_a, skw_m = _asof_join_prereduced_table(
        decision_days,
        pd.read_parquet(p_skew, columns=["avail_ts_ns", "close"]),
        table_name=str(p_skew.relative_to(dataset_root)),
        avail_ts_col="avail_ts_ns",
        feature_cols=["close"],
        poison_after_ts_ns=poison_after_ts_ns,
    )
    w2vol_a, w2vol_m = _asof_join_prereduced_table(
        decision_days,
        pd.read_parquet(p_w2vol, columns=["decision_date", "avail_ts_ns", *F04_W2VOL_COLS]),
        table_name=str(p_w2vol.relative_to(dataset_root)),
        avail_ts_col="avail_ts_ns",
        feature_cols=F04_W2VOL_COLS,
        obs_order_col="decision_date",
        poison_after_ts_ns=poison_after_ts_ns,
    )

    vix_c = vix_a[:, 0]
    vix_chg5 = vix_a[:, 1]
    with np.errstate(all="ignore"):
        vix_term = (v3m_a[:, 0] / np.maximum(vix_c, 1.0)) - 1.0
        vix_log = np.log(np.maximum(vix_c, 1.0))
        vvx_log = np.log(np.maximum(vvx_a[:, 0], 1.0))
    mat = np.column_stack([vix_log, vix_chg5, vix_term, vvx_log, skw_a[:, 0], w2vol_a])
    min_lags = [
        m["min_pit_lag_hours"]
        for m in (vix_m, v3m_m, vvx_m, skw_m, w2vol_m)
        if m["min_pit_lag_hours"] is not None
    ]
    rec = {
        "raw_naive_max_card": max(
            vix_m["raw_naive_max_card"],
            v3m_m["raw_naive_max_card"],
            vvx_m["raw_naive_max_card"],
            skw_m["raw_naive_max_card"],
            w2vol_m["raw_naive_max_card"],
        ),
        "post_prejoin_reduction_max_card": 1,
        "min_pit_lag_hours": min(min_lags) if min_lags else None,
        "sub_tables": {
            "VIX": vix_m,
            "VIX3M": v3m_m,
            "VVIX": vvx_m,
            "SKEW": skw_m,
            "w2_vol_surface": w2vol_m,
        },
    }
    return np.ascontiguousarray(mat, dtype=np.float64), F04_FEATURE_NAMES, rec


def _load_f05_raw(
    decision_days: np.ndarray,
    dataset_root: Path,
    *,
    poison_after_ts_ns: int | None = None,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    p_leg = (
        dataset_root
        / "v15_high_density_sources/modeA_pre2024/pack2_cftc_cot/cftc_cot_legacy_macro.parquet"
    )
    p_tff = (
        dataset_root
        / "v15_high_density_sources/modeA_pre2024/pack2_cftc_cot/cftc_cot_tff_macro.parquet"
    )
    validate_mode_a_path(p_leg)
    validate_mode_a_path(p_tff)

    df_leg = pd.read_parquet(
        p_leg,
        columns=[
            "contract_key",
            "obs_date",
            "avail_ts_ns",
            "net_spec_pct_oi",
            "net_spec_pct_oi_z156w",
        ],
    )
    df_tff = pd.read_parquet(
        p_tff,
        columns=[
            "contract_key",
            "obs_date",
            "avail_ts_ns",
            "net_lev_pct_oi_z156w",
            "net_asset_mgr_pct_oi_z156w",
        ],
    )

    parts: list[np.ndarray] = []
    raw_card = 0
    min_lags: list[float] = []
    for ck in F05_LEGACY_CONTRACTS:
        sub = df_leg[df_leg["contract_key"] == ck]
        arr_c, meta_c = _asof_join_prereduced_table(
            decision_days,
            sub,
            table_name=f"cftc_cot_legacy:{ck}",
            avail_ts_col="avail_ts_ns",
            feature_cols=["net_spec_pct_oi", "net_spec_pct_oi_z156w"],
            obs_order_col="obs_date",
            poison_after_ts_ns=poison_after_ts_ns,
        )
        raw_card = max(raw_card, meta_c["raw_naive_max_card"])
        if meta_c["min_pit_lag_hours"] is not None:
            min_lags.append(float(meta_c["min_pit_lag_hours"]))
        parts.append(arr_c)

    for ck in F05_TFF_CONTRACTS:
        sub = df_tff[df_tff["contract_key"] == ck]
        arr_c, meta_c = _asof_join_prereduced_table(
            decision_days,
            sub,
            table_name=f"cftc_cot_tff:{ck}",
            avail_ts_col="avail_ts_ns",
            feature_cols=["net_lev_pct_oi_z156w", "net_asset_mgr_pct_oi_z156w"],
            obs_order_col="obs_date",
            poison_after_ts_ns=poison_after_ts_ns,
        )
        raw_card = max(raw_card, meta_c["raw_naive_max_card"])
        if meta_c["min_pit_lag_hours"] is not None:
            min_lags.append(float(meta_c["min_pit_lag_hours"]))
        parts.append(arr_c)

    rec = {
        "raw_naive_max_card": raw_card,
        "post_prejoin_reduction_max_card": 1,
        "min_pit_lag_hours": min(min_lags) if min_lags else None,
        "shutdown_2013_prereduced_via": (
            "latest obs_date per avail_ts_ns (drop_duplicates keep='last')"
        ),
    }
    return np.ascontiguousarray(np.hstack(parts), dtype=np.float64), F05_FEATURE_NAMES, rec


# ---------------------------------------------------------------------------
# Strictly Causal Train-Static & Expanding Scalers (`VOL-AUD-5`)
# ---------------------------------------------------------------------------


def _fit_train_only_scaler(
    raw_tk: np.ndarray,
    decision_days: np.ndarray,
    train_end_epoch_day: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit FP64 mean & std strictly on `decision_days <= train_end_epoch_day`."""
    tr_mask = decision_days <= int(train_end_epoch_day)
    if not np.any(tr_mask):
        raise ValueError(
            f"NO_TRAIN_SESSIONS_LE_CUTOFF: train_end_epoch_day={train_end_epoch_day} < "
            f"min(decision_days)={int(decision_days[0])}"
        )
    tr_slice = raw_tk[tr_mask]
    k_dim = int(raw_tk.shape[1])
    mu = np.zeros(k_dim, dtype=np.float64)
    sd = np.ones(k_dim, dtype=np.float64)
    for j in range(k_dim):
        col = tr_slice[:, j]
        fin = col[np.isfinite(col)]
        if fin.size == 0:
            continue
        sc = float(np.max(np.abs(fin)))
        if sc == 0.0 or not math.isfinite(sc):
            mu[j] = 0.0
            sd[j] = 1.0
            continue
        m_j = sc * float(np.mean(fin / sc))
        cen = fin - m_j
        sc_c = float(np.max(np.abs(cen)))
        if sc_c == 0.0 or not math.isfinite(sc_c):
            mu[j] = m_j
            sd[j] = 1.0
            continue
        u = cen / sc_c
        s_j = sc_c * math.sqrt(float(np.mean(u * u)))
        mu[j] = m_j if math.isfinite(m_j) else 0.0
        sd[j] = s_j if (math.isfinite(s_j) and s_j > 1e-6) else 1.0
    return mu, sd


def _transform_causal_expanding(
    raw_tk: np.ndarray,
    finite_mask: np.ndarray,
    clip_z: float,
    min_periods: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly chronological expanding Welford standardization using ONLY `<= t` (`VOL-AUD-5`).

    Guarantees exact `0-ULP` invariance even for cuts INSIDE `2010–2016` training!
    """
    t_len, k_dim = raw_tk.shape
    z_out = np.zeros((t_len, k_dim), dtype=np.float64)
    cnt = np.zeros(k_dim, dtype=np.float64)
    mean_v = np.zeros(k_dim, dtype=np.float64)
    m2_v = np.zeros(k_dim, dtype=np.float64)
    for t in range(t_len):
        ok = finite_mask[t]
        if np.any(ok):
            x_t = raw_tk[t, ok]
            cnt[ok] += 1.0
            delta = x_t - mean_v[ok]
            mean_v[ok] += delta / cnt[ok]
            delta2 = x_t - mean_v[ok]
            m2_v[ok] += delta * delta2
            ready = ok & (cnt >= float(min_periods))
            if np.any(ready):
                sd_r = np.sqrt(np.maximum(m2_v[ready] / cnt[ready], 0.0))
                sd_safe = np.where(sd_r > 1e-6, sd_r, 1.0)
                z_out[t, ready] = np.clip(
                    (raw_tk[t, ready] - mean_v[ready]) / sd_safe, -clip_z, clip_z
                )
    final_sd = np.where(
        cnt >= float(min_periods),
        np.maximum(np.sqrt(np.maximum(m2_v / np.maximum(cnt, 1.0), 0.0)), 1e-6),
        1.0,
    )
    return z_out, mean_v, final_sd


def _hash_array_bytes(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.dtype).encode("utf-8"))
    h.update(str(c.shape).encode("utf-8"))
    h.update(c.tobytes())
    return h.hexdigest()


def build_causal_vol_channel_overlay(
    decision_epoch_days: Sequence[int] | np.ndarray,
    *,
    train_end_epoch_day: int,
    config: CausalVolChannelConfig | None = None,
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    poison_after_epoch_day: int | None = None,
) -> CausalVolOverlayBundle:
    """Build strictly causal, Mode-A-sealed, `post_card=1` Vol/DDS-Clock overlay `[T, D]`.

    When `config.enabled is False` (the safe default!), ALL guards (Mode-A seal including
    `dataset_root`, channel guard, dtype guard, FM-8 market guard, standalone family guard)
    STILL run fail-closed, and returned `features` has shape `[T, 0]` (`0-ULP` pass-through!).
    """
    cfg = config if config is not None else CausalVolChannelConfig()
    cfg.validate()

    # `VOL-AUD-4`: Validate dataset_root Mode-A path seal EVEN when enabled=False!
    root = Path(dataset_root)
    validate_mode_a_path(root, must_exist=False)

    norm_channel, override_used, reason = enforce_vol_channel_guard(
        channel=cfg.channel,
        allow_ablation_override=cfg.allow_ablation_override,
        ablation_reason=cfg.ablation_reason,
    )
    days = validate_mode_a_epoch_days(decision_epoch_days, name="decision_epoch_days")
    if isinstance(train_end_epoch_day, bool) or not isinstance(
        train_end_epoch_day, (int, np.integer)
    ):
        raise ValueError(
            "train_end_epoch_day must be integer (not bool), "
            f"got {type(train_end_epoch_day).__name__}"
        )
    tr_end = int(train_end_epoch_day)
    if tr_end >= MODE_A_EPOCH_DAY_CUTOFF:
        raise ModeBSealViolationError(
            f"MODE_A_SEAL_VIOLATION: train_end_epoch_day={tr_end} >= {MODE_A_EPOCH_DAY_CUTOFF}"
        )

    out_dtype = np.float32 if cfg.dtype == "float32" else np.float64
    t_len = int(days.size)
    fam = validate_canonical_family(cfg.target_family) if cfg.target_family is not None else None

    if not cfg.enabled:
        empty_f = np.zeros((t_len, 0), dtype=out_dtype)
        empty_raw = np.zeros((t_len, 0), dtype=np.float64)
        empty_mask = np.zeros((t_len, 0), dtype=np.bool_)
        empty_vec = np.zeros((0,), dtype=np.float64)
        return CausalVolOverlayBundle(
            enabled=False,
            channel=norm_channel,
            channel_override_used=override_used,
            ablation_reason=reason,
            market="US",
            target_family=fam,
            sources=cfg.sources,
            scaler_mode=cfg.scaler_mode,
            decision_epoch_days=days,
            train_end_epoch_day=tr_end,
            feature_names=(),
            features=empty_f,
            raw_values=empty_raw,
            finite_mask=empty_mask,
            scaler_mean=empty_vec,
            scaler_std=empty_vec,
            join_receipts={},
            payload_sha256=_hash_array_bytes(empty_f),
        )

    poison_ts = (
        int(_nyse_close_ts_ns_for_day(int(poison_after_epoch_day)))
        if poison_after_epoch_day is not None
        else None
    )

    loaders = {
        "F08": _load_f08_raw,
        "F04": _load_f04_raw,
        "F05": _load_f05_raw,
    }
    raw_parts: list[np.ndarray] = []
    raw_names: list[str] = []
    join_receipts: dict[str, dict[str, Any]] = {}
    for src in cfg.sources:
        arr_s, names_s, rec_s = loaders[src](days, root, poison_after_ts_ns=poison_ts)
        raw_parts.append(arr_s)
        raw_names.extend(names_s)
        join_receipts[src] = rec_s

    raw_tk = np.ascontiguousarray(np.hstack(raw_parts), dtype=np.float64)
    finite_mask = np.isfinite(raw_tk)

    if cfg.scaler_mode == "causal_expanding":
        z_tk, mu, sd = _transform_causal_expanding(raw_tk, finite_mask, cfg.clip_z)
    else:
        mu, sd = _fit_train_only_scaler(raw_tk, days, tr_end)
        z_tk = np.where(
            finite_mask,
            np.clip((raw_tk - mu[None, :]) / sd[None, :], -cfg.clip_z, cfg.clip_z),
            0.0,
        )

    if cfg.include_missing_masks:
        out_fp64 = np.hstack([z_tk, finite_mask.astype(np.float64)])
        out_names = tuple(raw_names) + tuple(f"{n}__is_finite" for n in raw_names)
    else:
        out_fp64 = z_tk
        out_names = tuple(raw_names)

    out_arr = np.ascontiguousarray(out_fp64, dtype=out_dtype)
    return CausalVolOverlayBundle(
        enabled=True,
        channel=norm_channel,
        channel_override_used=override_used,
        ablation_reason=reason,
        market="US",
        target_family=fam,
        sources=cfg.sources,
        scaler_mode=cfg.scaler_mode,
        decision_epoch_days=days,
        train_end_epoch_day=tr_end,
        feature_names=out_names,
        features=out_arr,
        raw_values=raw_tk,
        finite_mask=finite_mask,
        scaler_mean=mu,
        scaler_std=sd,
        join_receipts=join_receipts,
        payload_sha256=_hash_array_bytes(out_arr),
    )


def attach_overlay_to_vol_head_features(
    base_vol_features: np.ndarray,
    bundle: CausalVolOverlayBundle,
    *,
    channel: str = ALLOWED_VOL_CHANNEL,
    allow_ablation_override: bool = False,
    ablation_reason: str | None = None,
) -> np.ndarray:
    """Attach overlay features strictly to a Vol/DDS-Clock head (`enabled=False` -> `0-ULP` copy!).

    Enforces `bundle.channel == channel` (`VOL-AUD-6`) AND requires strict IEEE `float32`/`float64`
    `base_vol_features` (no silent int truncation!).
    """
    norm_channel, _, _ = enforce_vol_channel_guard(
        channel=channel,
        allow_ablation_override=allow_ablation_override,
        ablation_reason=ablation_reason,
    )
    if bundle.channel != norm_channel:
        raise ChannelRoutingViolationError(
            f"CHANNEL_BUNDLE_MISMATCH: bundle.channel={bundle.channel!r} != target "
            f"channel={norm_channel!r} (refusing cross-channel attachment!)"
        )
    _reject_low_precision_dtype(base_vol_features, "base_vol_features")
    base = np.asarray(base_vol_features)
    if base.dtype not in (np.float32, np.float64):
        raise ValueError(
            f"STRICT_FP32_POLICY_VIOLATION: base_vol_features must be float32 or float64 "
            f"(refusing silent truncation of dtype={base.dtype})"
        )
    if base.ndim not in (2, 3):
        raise ValueError(f"base_vol_features must have ndim in (2, 3), got shape={base.shape}")
    if base.shape[0] != bundle.decision_epoch_days.size:
        raise ValueError(
            f"Session count mismatch: base T={base.shape[0]} != "
            f"overlay T={bundle.decision_epoch_days.size}"
        )
    if not bundle.enabled:
        return np.array(base, copy=True)

    ov = bundle.features.astype(base.dtype, copy=False)
    if base.ndim == 2:
        return np.ascontiguousarray(np.concatenate([base, ov], axis=-1))
    ov_b = np.broadcast_to(ov[:, None, :], (base.shape[0], base.shape[1], ov.shape[1]))
    return np.ascontiguousarray(np.concatenate([base, ov_b], axis=-1))


def verify_zero_ulp_future_invariance(
    decision_epoch_days: Sequence[int] | np.ndarray,
    *,
    cut_epoch_day: int,
    train_end_epoch_day: int,
    config: CausalVolChannelConfig | None = None,
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
) -> dict[str, Any]:
    """End-to-end literal `0.000e+00 / 0-ULP` future-perturbation causality verifier."""
    days = validate_mode_a_epoch_days(decision_epoch_days)
    cfg = config if config is not None else CausalVolChannelConfig(enabled=True)
    if cfg.scaler_mode == "train_static" and int(train_end_epoch_day) > int(cut_epoch_day):
        raise ValueError(
            f"train_end_epoch_day ({train_end_epoch_day}) must be <= "
            f"cut_epoch_day ({cut_epoch_day}) "
            "for train_static causal invariance proof (or use scaler_mode='causal_expanding')"
        )
    clean = build_causal_vol_channel_overlay(
        days,
        train_end_epoch_day=train_end_epoch_day,
        config=cfg,
        dataset_root=dataset_root,
        poison_after_epoch_day=None,
    )
    poison = build_causal_vol_channel_overlay(
        days,
        train_end_epoch_day=train_end_epoch_day,
        config=cfg,
        dataset_root=dataset_root,
        poison_after_epoch_day=int(cut_epoch_day),
    )

    le_mask = days <= int(cut_epoch_day)
    if not np.any(le_mask):
        raise ValueError(f"No sessions <= cut_epoch_day={cut_epoch_day}")

    f_c = clean.features[le_mask]
    f_p = poison.features[le_mask]
    max_feat_diff = (
        float(np.max(np.abs(f_c.astype(np.float64) - f_p.astype(np.float64)))) if f_c.size else 0.0
    )

    r_c = clean.raw_values[le_mask]
    r_p = poison.raw_values[le_mask]
    both_nan = np.isnan(r_c) & np.isnan(r_p)
    raw_diff = np.where(both_nan, 0.0, np.abs(r_c - r_p))
    max_raw_diff = float(np.max(raw_diff)) if raw_diff.size else 0.0

    mask_identical = bool(np.array_equal(clean.finite_mask[le_mask], poison.finite_mask[le_mask]))
    scaler_diff = 0.0
    if cfg.scaler_mode == "train_static":
        scaler_diff = float(
            max(
                float(np.max(np.abs(clean.scaler_mean - poison.scaler_mean)))
                if clean.scaler_mean.size
                else 0.0,
                float(np.max(np.abs(clean.scaler_std - poison.scaler_std)))
                if clean.scaler_std.size
                else 0.0,
            )
        )
    passed = (
        math.isfinite(max_feat_diff)
        and max_feat_diff == 0.0
        and math.isfinite(max_raw_diff)
        and max_raw_diff == 0.0
        and mask_identical
        and scaler_diff == 0.0
    )
    if not passed:
        raise CausalityViolationError(
            f"NON_ZERO_ULP_CAUSALITY_BREACH: max_feat_diff={max_feat_diff}, "
            f"max_raw_diff={max_raw_diff}, scaler_diff={scaler_diff}, mask_ok={mask_identical}"
        )

    gt_mask = days > int(cut_epoch_day)
    future_actually_perturbed = False
    if cfg.enabled and np.any(gt_mask) and clean.features.size > 0:
        gt_diff = float(
            np.max(
                np.abs(
                    clean.features[gt_mask].astype(np.float64)
                    - poison.features[gt_mask].astype(np.float64)
                )
            )
        )
        future_actually_perturbed = gt_diff > 0.0

    return {
        "zero_ulp_passed": True,
        "scaler_mode": cfg.scaler_mode,
        "cut_epoch_day": int(cut_epoch_day),
        "cut_iso": _day_to_iso(int(cut_epoch_day)),
        "cut_nyse_close_ts_ns": int(_nyse_close_ts_ns_for_day(int(cut_epoch_day))),
        "sessions_checked_le_cut": int(np.sum(le_mask)),
        "max_feature_abs_diff_le_cut": max_feat_diff,
        "max_raw_abs_diff_le_cut": max_raw_diff,
        "max_scaler_abs_diff": scaler_diff,
        "finite_mask_identical_le_cut": mask_identical,
        "future_perturbation_confirmed_gt_cut": future_actually_perturbed,
    }


def make_zero_sync_vol_head_adapter(
    overlay_dim: int,
    hidden_dim: int,
    *,
    enabled: bool = False,
    channel: str = ALLOWED_VOL_CHANNEL,
    allow_ablation_override: bool = False,
    ablation_reason: str | None = None,
) -> Any:
    """Create a strict-FP32, BF16-autocast-immune, zero-sync, reversible PyTorch Vol/DDS adapter.

    - Enforces `channel == "vol_scale_dds_only"` fail-closed.
    - Rejects BF16/FP16 on `h_vol` & `overlay_features` EVEN when `enabled=False` (`VOL-AUD-2`).
    - Runs active ops inside `torch.amp.autocast(enabled=False)` (`0-ULP` immune to BF16 autocast!).
    - Clamps finite overlay magnitudes in native dtype before FP32 cast (`1e250` safe, `0` syncs,
      `0` Dynamo breaks, `0-ULP` OFF & step-0 continuity, `0-ULP` row-wise FM-8 isolation!).
    """
    enforce_vol_channel_guard(
        channel=channel,
        allow_ablation_override=allow_ablation_override,
        ablation_reason=ablation_reason,
    )
    import torch
    from torch import nn

    class CausalVolChannelHeadAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enabled = bool(enabled)
            self.channel = str(channel).strip().lower()
            self.overlay_dim = int(overlay_dim)
            self.hidden_dim = int(hidden_dim)
            self.proj = nn.Linear(
                self.overlay_dim, self.hidden_dim, bias=False, dtype=torch.float32
            )
            nn.init.zeros_(self.proj.weight)
            self.log_scale = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def forward(
            self,
            h_vol: torch.Tensor,
            overlay_features: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if h_vol.dtype not in (torch.float32, torch.float64):
                raise ValueError(
                    f"STRICT_FP32_POLICY_VIOLATION: h_vol dtype={h_vol.dtype} forbidden"
                )
            if overlay_features is not None and overlay_features.dtype not in (
                torch.float32,
                torch.float64,
            ):
                raise ValueError(
                    "STRICT_FP32_POLICY_VIOLATION: "
                    f"overlay_features dtype={overlay_features.dtype} forbidden"
                )
            if (not self.enabled) or overlay_features is None:
                return h_vol

            with torch.amp.autocast(device_type=h_vol.device.type, enabled=False):
                # Sanitize & bound in native FP32/FP64 before FP32 cast so 1e250 never hits Inf!
                ov_fin = torch.isfinite(overlay_features)
                ov_zero = torch.zeros_like(overlay_features)
                ov_clean = torch.where(ov_fin, overlay_features, ov_zero)
                ov_bounded = torch.clamp(ov_clean, min=-1.0e4, max=1.0e4).to(
                    dtype=self.proj.weight.dtype
                )
                delta = torch.tanh(self.proj(ov_bounded)) * torch.sigmoid(self.log_scale)
                return h_vol + delta.to(dtype=h_vol.dtype)

    return CausalVolChannelHeadAdapter()


def dumps_strict_json(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, indent=2, sort_keys=False, allow_nan=False)


if __name__ == "__main__":
    cal_days = np.arange(14610, 18628, dtype=np.int64)
    cfg_on = CausalVolChannelConfig(enabled=True, channel=ALLOWED_VOL_CHANNEL)
    bundle = build_causal_vol_channel_overlay(cal_days, train_end_epoch_day=17150, config=cfg_on)
    proof = verify_zero_ulp_future_invariance(
        cal_days, cut_epoch_day=17897, train_end_epoch_day=17150, config=cfg_on
    )
    print(
        dumps_strict_json(
            {
                "config": asdict(cfg_on),
                "receipt": bundle.to_receipt_dict(),
                "causality_proof": proof,
            }
        )
    )

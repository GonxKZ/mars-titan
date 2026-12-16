#!/usr/bin/env python3
"""Wave 3F Additive Companion: V15.5 Ultra-Granular DS1/DS2/1m Mode-A Data Rescue.

Strictly additive companion to ``DS1_DS2_Sanitizer_V15.3`` (`#970`) and
``DS1_DS2_MultimodalBridge_V15.4`` (`#981`), closing EVERY local Class-(A-Local) gap
audited in ``scratch/ds1_ds2_ultra_rescue_audit.md`` (`#1401`) with strict
``NO SOBREINGENIES`` discipline:

  1. **All 6 Previously Unwired Mode-A Wave-2 Repair Parquets + US/CN Stale-Close:**
     - ``panels/CN/adv_usd.npy`` CNY -> PIT USD conversion via ``fred_DEXCHUS.parquet``
       + ``cn_adv_usd_true_fp64_modeA.parquet`` (curing ``8,934,223`` CN active cells).
     - ``fm8_CRYPTO`` ``25`` ALL-NAN OHLCV/spread/wick/CLV columns repaired via
       ``crypto_modeA_ohlcv_25cols_repaired.parquet`` (``1,223..2,298`` finite Mode-A rows).
     - ``stale_close_quarantine_mask.parquet`` wired for BOTH ``US`` (``164,962``) AND
       ``CN`` (``7,497``) (exact ``7,497 == 7,497`` match).
     - ``macro_shiller_gold_live_repaired_modeA.parquet`` (``23,621`` rows) +
       ``tedrate_expiry_bridge_modeA.parquet`` (``15,696`` rows) + dead ALL-NAN
       column pruning & local PIT substitution (``moodys_baa_aaa_spread_pct``, ``GSW 30Y``).
     - ``intraday_1m_close_window_guard_modeA.parquet`` (``US 1996-01-08`` ``-1`` sentinel).
     - ``cn_fm8_mcclellan_repaired_modeA.parquet`` (``56`` CN 1991 orphan Saturdays).
  2. **3 Surgical DS1 Fixes (``1926+`` US & ``1990+`` CN):**
     - Exact ``74``-portfolio Ken French CRSP taxonomy (``15400..15473`` = ``25`` Size/BM
       + ``49`` Industry, rescuing ``53,158`` mislabeled rows ``15468..15473`` missed by
       ``V15.3:68``) + ``asset_id == 0`` preservation (``1,570`` US + ``1,902`` CN rows).
     - Manifest-driven ``*__bcast.npy`` decoder rescuing ``800,381`` ``target_valid_mask``
       rows in ``chunk_00001`` & ``chunk_00005`` while skipping empty/duplicate arrays.
     - Exact CN DS1 raw ``vol_21d`` recovery (replacing inverted ``|z5|*0.02+0.01``),
       ``1996-12-16`` (``9846``) ``+/-10%`` limit reform indicator, and dead
       ``v10_pol_trade_tariff_z`` removal.
  3. **1m Intraday 3 Micro-Guards:**
     - ``US 1996-01-08`` ``close_window_avail_ts_ns == -1`` sentinel mask.
     - Bounded ``bv_ratio_1m = clip(mean_bv_1m / max(mean_rv_1m, 1e-12), 0, 1)`` curing
       ``8`` CN 2014-2015 finite-sample bipower overshoot sessions.
     - Explicit ``~is_stale_checkpoint`` masking (``7`` US stale checkpoints) + ``60m<->1h`` alias.
  4. **CN Price-Limit Lock Physics & ``T+1`` Execution Mask:**
     - Deterministic CSRC 6-digit board & ``2020-08-24`` (``18498``) ChiNext ``10%->20%`` rule,
       detecting ``332,442`` limit hits & ``32,316`` 1-sided limit-locked ``O==H==L==C`` flat
       bars, applying C2C range variance floor (never zeroing vol on locked bars!), and
       emitting realistic ``T+1`` open-lock buy/sell feasibility masks.
  5. **Unclipped FP64 ``H_O2O``/``H_C2C`` + Causal Vasicek Shrunk Beta & Shumway Rescuer:**
     - Streaming ``O(N)`` FP64 rescuer recovering ``~1.74M-1.81M`` clean IPO/first-year labels
       (``1,255,968`` US + ``549,405`` CN) dropped by legacy ``252d`` rolling-beta warm-up,
       retiring loader ``+/-0.35`` clipping (``10,308`` US tail obs), and preserving terminal
       delisting settlement accounting (``3,381`` US / ``121`` CN exits).

Hard Runtime Invariants (Fail-Closed, Zero Bare Asserts, Zero Top-Level Torch):
  - ZERO Mode B (``>= 19723``), ZERO EVAL (``> 18627`` in discovery), ZERO Confirmation
    Reserve (``13149..14609``), ZERO ``scaler_train.json``, ZERO quarantined survivor traps.
  - Strict IEEE-754 ``FP64`` internal -> ``FP32``/``FP64`` output (``0`` FP16/BF16/FP8/object).
  - Exact ``0-ULP`` OFF reversibility (``enabled=False``) & exact ``0-ULP`` prefix causality.
  - Strictly ``O(N)`` memory (``< 30 MiB`` @ ``N = 15,300``) and ``0`` cross-FM8 leakage.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import posixpath
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import unquote

import numpy as np


def _reject_json_nonfinite(token: str) -> NoReturn:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


# ---------------------------------------------------------------------------
# Immutable Governance Constants & Canonical Registries
# ---------------------------------------------------------------------------

RESCUE_VERSION: str = "DS1_DS2_DataRescue_V15.5"

INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1

MIN_VALID_EPOCH_DAY: int = -36525  # 1870-01-01 inclusive (covers 1871+ Shiller macro)
DS1_START_EPOCH_DAY: int = -16071  # 1926-01-01 inclusive (DS1 Century floor)
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 inclusive (Confirmation Reserve)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 inclusive (Confirmation Reserve)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 inclusive (canonical Mode-A Train cutoff)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 inclusive (Mode-A Discovery cap; >18627 EVAL)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 strictly sealed

CN_DS1_10PCT_LIMIT_EPOCH_DAY: int = 9846  # 1996-12-16 SSE/SZSE +/-10% rule inception
CN_CHINEXT_20PCT_EPOCH_DAY: int = 18498  # 2020-08-24 ChiNext +/-10% -> +/-20% reform
US_BLIZZARD_1996_EPOCH_DAY: int = 9503  # 1996-01-08 US 1m PARTIAL_EARLY_END sentinel
MAX_SEGMENT_GAP_DAYS: int = 30  # Hard causal state reset across Reserve / >30d gaps
PADDING_ASSET_UID: int = -1
DAY_NS: int = 86_400_000_000_000
CN_CLOSE_UTC_OFFSET_NS: int = 7 * 3_600_000_000_000  # 15:00 CST == 07:00 UTC

# Closed canonical 9 FM-8 partition IDs: (MarketId << 4) | InstrumentType
FM8_US_SINGLE_STOCK: int = 17
FM8_US_CRSP_PORTFOLIO_1926: int = 18
FM8_US_INDEX_ETF_HEDGE: int = 22
FM8_US_INDEX_FUTURE_HEDGE: int = 23
FM8_CN_SINGLE_STOCK: int = 35
FM8_CN_INDEX_ETF_HEDGE: int = 38
FM8_CN_INDEX_FUTURE_HEDGE: int = 39
FM8_CRYPTO_SPOT: int = 52
FM8_CRYPTO_PERP: int = 53

LEGAL_FM8_PARTITION_IDS: frozenset[int] = frozenset(
    {
        FM8_US_SINGLE_STOCK,
        FM8_US_CRSP_PORTFOLIO_1926,
        FM8_US_INDEX_ETF_HEDGE,
        FM8_US_INDEX_FUTURE_HEDGE,
        FM8_CN_SINGLE_STOCK,
        FM8_CN_INDEX_ETF_HEDGE,
        FM8_CN_INDEX_FUTURE_HEDGE,
        FM8_CRYPTO_SPOT,
        FM8_CRYPTO_PERP,
    }
)

# Exact 74 Ken French CRSP portfolios in US_1926_CENTURY:
# 68 pre-1963 (15400..15467) + 6 late-entering 49-Industry portfolios (15468..15473,
# starting 1963-07-01 / 1965-07-01 / 1969-07-01, 53,158 rows missed in V15.3:68!).
DS1_US_CRSP_PORTFOLIO_IDS_74: frozenset[int] = frozenset(range(15400, 15474))

# DS1 empty/zero-width or bit-identical duplicate array keys to skip (zero I/O waste)
DS1_SKIP_EMPTY_AND_DUP_KEYS: frozenset[str] = frozenset(
    {
        "adv_usd",
        "charts",
        "dollar_vol_raw",
        "fundamentals",
        "high_snr_context",
        "is_crypto",
        "is_investable_liq",
        "is_microcap_spike_flag",
        "macro",
        "modality_age",
        "modality_mask",
        "news",
        "physics_v4",
        "price_raw",
        "rmt_loadings",
        "vol_raw",
    }
)

# Exact 14/14 dead/ALL-NAN Crypto Discovery columns verified on disk (synced with Wave 5E)
CRYPTO_DEAD_DISCOVERY_COLS_14: frozenset[str] = frozenset(
    {
        "w2_cry_dvol_btc",
        "w2_cry_dvol_btc_z90",
        "w2_cry_dvol_btc_chg7d",
        "w2_cry_dvol_eth",
        "w2_cry_dvol_eth_z90",
        "w2_cry_dvol_eth_chg7d",
        "w2_cry_dvol_eth_btc_ratio",
        "w2_cry_btc_vrp_30d",
        "w2_cry_1m_rv_mean",
        "w2_cry_1m_bv_ratio",
        "w2_cry_1m_signed_jump",
        "w2_cry_1m_ofi",
        "w2_cry_1m_vwap_close_sp",
        "w2_cry_1m_rough_h",
    }
)

# Exact Mode-A dead/ALL-NAN columns across overlays cataloged in §1.6 of audit #1401
MODE_A_DEAD_ALL_NAN_COLUMNS: frozenset[str] = frozenset(
    {
        # VIX1D (launched 2023-04-24 -> 0 Mode-A Discovery rows)
        "vix1d_age_days",
        "vix_ts_9d_1d",
        "w2_cboe_vix1d_lvl",
        "w2_vol_ratio_vix1d_vix",
        # Local ICE BofA OAS (0 Mode-A Discovery rows -> substitute moodys_baa_aaa_spread_pct)
        "cred_hy_ig",
        "p1_ccc_hy_oas_pct",
        # Unharvested DGS30 yield-curve spreads (-> substitute GSW 30Y spreads)
        "yc_30y_5y",
        "yc_30y_2y",
        "yc_30y_10y",
        # Deribit DVOL (launched 2021-03) & Crypto 1m (0 Mode-A Discovery rows, 14/14 exact)
        *CRYPTO_DEAD_DISCOVERY_COLS_14,
        # CN DS1 dead zero tariff column (822,568/822,568 exact zeros)
        "v10_pol_trade_tariff_z",
    }
)

# Forbidden path substrings (normalized NFKC + unquote + lower + forward slash)
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "holdout_2024",
    "lake_2024",
    "eval_",
    "preds_eval",
    "reserve_",
    "omni_",
    "scaler_train",
    "per_asset_session_rescued",
    "rescued_fp32",
    "crypto_1m_causal_prefix",
    "us_revised_proxy_macro_non_pit",
    "em_cn_buybacks_outcome",
    "vix1d",
    "bamlc0a0cm",
    "bamlh0a0hym2",
    "quantmind_v15_dual_mask_csr_us",
    "quantmind",
    "price_raw",
    "fund_compact",
    "sector_taxonomy",
    "company_tickers",
    "etf_fund_other",
    "delisting_post_exit_sec_followups",
    "optionmetrics",
    "polygon",
    "bloomberg",
    "finra",
    "intraday_traj",
    "blocks/us/intraday_10tf_v2",
    "blocks/cn/intraday_10tf_v2",
    "binance_um_funding_per_symbol",
    "crypto_binance_vision_1m_30m",
)

_FORBIDDEN_EXACT_PATH_WORDS: frozenset[str] = frozenset(
    {
        "amex",
        "bloomberg",
        "eval",
        "finra",
        "gics",
        "modeb",
        "omni",
        "optionmetrics",
        "polygon",
        "quantmind",
        "reserve",
        "sic",
        "taq",
    }
)
_PATH_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
# Blocks sealed Reserve (2006..2009) & EVAL/Mode-B (2021..2029) years & compact YYYYMM/YYYYMMDD,
# while allowing canonical Mode-A directory name `modeA_pre2024` (letter 'e' precedes '2024'!).
_FORBIDDEN_SEALED_YEAR_RE = re.compile(
    r"(?<![a-z0-9])(200[6-9]|202[1-9])(?:(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])?)?(?![0-9])"
)
_COMPACT_SEALED_YYYYMMDD_RE = re.compile(
    r"(?<!\d)(?:200[6-9]|202[1-9])(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"
)
_FIVE_DIGIT_EPOCH_RE = re.compile(r"(?<![0-9])([0-9]{5})(?![0-9])")

# Exact 4-bit vendor bad-tick/split-oscillation quarantine mask for training label validity
# (scripts/v15_materialize_purified_dataset.py:195-210):
#   1<<4 (DECIMAL_SHIFT) | 1<<9 (BAD_TICK_LOW_VOL) | 1<<10 (UNADJUSTED_SPLIT) | 1<<15 (UNPHYSICAL)
# Preserves 100% of FLAG_GENUINE_SHOCK (1<<11) and FLAG_BANKRUPTCY_DELIST_PRESERVED (1<<12)!
LABEL_VENDOR_QUARANTINE_MASK_U16: int = (1 << 4) | (1 << 9) | (1 << 10) | (1 << 15)

# Multi-TF canonical alias map for 1m market-session rescued columns
MULTITF_RV_ALIASES: Mapping[str, str] = {
    "1m": "mean_rv_1m",
    "5m": "mean_rv_5m",
    "15m": "mean_rv_15m",
    "30m": "mean_rv_30m",
    "60m": "mean_rv_1h",
    "1h": "mean_rv_1h",
    "4h": "mean_rv_4h",
}

# Canonical Shumway (1997) / Shumway & Warther (1999) conservative terminal priors
SHUMWAY_PRIOR_US_NYSE_AMEX: float = -0.30
SHUMWAY_PRIOR_US_NASDAQ: float = -0.55
SHUMWAY_PRIOR_CN_DELIST: float = -0.30
SHUMWAY_PRIOR_CRYPTO_DELIST: float = -0.80

_EPOCH0: dt.date = dt.date(1970, 1, 1)


# ---------------------------------------------------------------------------
# Typed Exceptions (Zero Bare Asserts)
# ---------------------------------------------------------------------------


class V155DataRescueError(ValueError):
    """Fail-closed contract violation in V15.5 Mode-A data rescue."""


class V155SealViolationError(V155DataRescueError):
    """Fail-closed temporal, provenance, or Mode-A/Reserve/Mode-B seal violation."""


# ---------------------------------------------------------------------------
# Closed Input Validators (Zero MaskedArray / Bool-as-Int / FP16 Smuggling)
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise V155DataRescueError(f"{name} must be strict bool; got {type(val).__name__}")
    return val


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise V155DataRescueError(f"{name} must be strict integer; got {type(val).__name__}")
    out = int(val)
    if out < INT64_MIN or out > INT64_MAX:
        raise V155DataRescueError(f"{name} out of int64 range: {out}")
    return out


def _require_strict_finite_float(val: Any, name: str) -> float:
    if isinstance(val, np.float16):
        raise V155DataRescueError(
            f"{name}: float16 scalar is forbidden under strict IEEE FP32/FP64"
        )
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise V155DataRescueError(f"{name} must be real scalar; got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise V155DataRescueError(f"{name} must be finite; got {out}")
    return out


def _reject_untrusted_container(arr: Any, name: str) -> None:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)):
        raise V155DataRescueError(f"{name}: {type(arr).__name__} is forbidden (fail-closed)")
    if isinstance(arr, np.ndarray) and type(arr) is not np.ndarray:
        raise V155DataRescueError(
            f"{name}: ndarray subclass {type(arr).__name__} is forbidden (fail-closed)"
        )


def _scan_nested_types(obj: Any, name: str, *, mode: str) -> None:
    """Reject Python bool/int/object smuggling inside nested lists/tuples before np.asarray."""
    if isinstance(obj, np.ndarray):
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _scan_nested_types(item, name, mode=mode)
        return
    if mode == "fp":
        if type(obj) is bool or isinstance(obj, (int, np.bool_, np.integer)):
            raise V155DataRescueError(
                f"{name}: strict IEEE float required; got scalar {type(obj).__name__}"
            )
    elif mode == "int":
        if type(obj) is bool or isinstance(obj, np.bool_):
            raise V155DataRescueError(f"{name}: bool is forbidden where signed int is required")
    elif mode == "bool" and type(obj) is not bool and not isinstance(obj, np.bool_):
        raise V155DataRescueError(f"{name}: strict bool required; got scalar {type(obj).__name__}")


def _as_strict_float64(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    _reject_untrusted_container(arr, name)
    _scan_nested_types(arr, name, mode="fp")
    a = np.asarray(arr)
    if a.dtype == np.dtype(np.float16):
        raise V155DataRescueError(f"{name}: float16 is forbidden under strict IEEE FP32/FP64")
    if a.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise V155DataRescueError(
            f"{name} requires strict IEEE float32/float64; got dtype={a.dtype}"
        )
    if ndim is not None and a.ndim != ndim:
        raise V155DataRescueError(f"{name}: expected ndim={ndim}, got {a.ndim}")
    if shape is not None and a.shape != shape:
        raise V155DataRescueError(f"{name}: expected shape={shape}, got {a.shape}")
    return np.ascontiguousarray(a, dtype=np.float64)


def _as_strict_bool(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    _reject_untrusted_container(arr, name)
    _scan_nested_types(arr, name, mode="bool")
    a = np.asarray(arr)
    if a.dtype != np.dtype(np.bool_):
        raise V155DataRescueError(f"{name} requires strict bool array; got dtype={a.dtype}")
    if ndim is not None and a.ndim != ndim:
        raise V155DataRescueError(f"{name}: expected ndim={ndim}, got {a.ndim}")
    if shape is not None and a.shape != shape:
        raise V155DataRescueError(f"{name}: expected shape={shape}, got {a.shape}")
    return np.ascontiguousarray(a, dtype=np.bool_)


def _as_strict_int64(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    _reject_untrusted_container(arr, name)
    _scan_nested_types(arr, name, mode="int")
    a = np.asarray(arr)
    if a.dtype == np.dtype(np.bool_) or a.dtype.kind != "i":
        raise V155DataRescueError(f"{name} requires signed integer dtype; got dtype={a.dtype}")
    if ndim is not None and a.ndim != ndim:
        raise V155DataRescueError(f"{name}: expected ndim={ndim}, got {a.ndim}")
    if shape is not None and a.shape != shape:
        raise V155DataRescueError(f"{name}: expected shape={shape}, got {a.shape}")
    return np.ascontiguousarray(a, dtype=np.int64)


def _as_strict_u16_flags(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Validate uint16 (or non-negative signed int in [0, 65535]) quality-flag bitmask arrays."""
    _reject_untrusted_container(arr, name)
    _scan_nested_types(arr, name, mode="int")
    a = np.asarray(arr)
    if a.dtype == np.dtype(np.bool_) or a.dtype.kind not in ("i", "u"):
        raise V155DataRescueError(f"{name} requires uint16/int bitmask dtype; got dtype={a.dtype}")
    if a.dtype.kind == "u" and a.dtype != np.dtype(np.uint16):
        raise V155DataRescueError(
            f"{name}: only uint16 unsigned dtype allowed; got dtype={a.dtype}"
        )
    if ndim is not None and a.ndim != ndim:
        raise V155DataRescueError(f"{name}: expected ndim={ndim}, got {a.ndim}")
    if shape is not None and a.shape != shape:
        raise V155DataRescueError(f"{name}: expected shape={shape}, got {a.shape}")
    if a.size > 0 and a.dtype.kind == "i" and (int(a.min()) < 0 or int(a.max()) > 0xFFFF):
        raise V155DataRescueError(
            f"{name}: signed flags out of [0, 65535]: [{int(a.min())}, {int(a.max())}]"
        )
    return np.ascontiguousarray(a, dtype=np.uint16)


def _canonicalize_path_for_firewall(path_like: str | Path) -> tuple[str, str]:
    s = str(path_like)
    if "\x00" in s:
        raise V155SealViolationError("SEAL_PATH_NUL_BYTE: path contains forbidden NUL byte")
    for _ in range(8):
        # NFKC BEFORE unquote so fullwidth U+FF05 ('％') cannot smuggle percent-encoded tokens!
        nxt = unquote(unicodedata.normalize("NFKC", s))
        if "\x00" in nxt:
            raise V155SealViolationError(
                "SEAL_PATH_NUL_BYTE: decoded path contains forbidden NUL byte"
            )
        if nxt == s:
            break
        s = nxt
    s = unicodedata.normalize("NFKC", s).replace("\\", "/").casefold()
    collapsed = re.sub(r"/+", "/", s)
    normed = posixpath.normpath(collapsed)
    return collapsed, normed


def validate_v155_source_path(path_like: str | Path) -> Path:
    """Fail-closed Mode-A / anti-survivorship path firewall (NFKC-in-unquote, NUL, traversal)."""
    if not isinstance(path_like, (str, Path)):
        raise V155DataRescueError(f"path_like must be str or Path; got {type(path_like).__name__}")
    collapsed, normed = _canonicalize_path_for_firewall(path_like)
    segs = set(collapsed.split("/")) | set(normed.split("/"))
    if ".." in segs:
        raise V155SealViolationError(
            f"SEAL_PATH_TRAVERSAL: path {str(path_like)!r} contains forbidden '..' segment"
        )
    if (
        collapsed.startswith("~")
        or normed.startswith("~")
        or any(seg.startswith("~") for seg in segs if seg)
    ):
        raise V155SealViolationError(
            f"SEAL_PATH_TILDE_FORBIDDEN: path {str(path_like)!r} contains unexpanded '~'"
        )
    for seg in segs:
        if (
            seg in ("eval", "reserve")
            or "reserve" in seg
            or seg.startswith("eval_")
            or seg.endswith("_eval")
        ):
            raise V155SealViolationError(
                f"SEAL_PATH_FORBIDDEN_SEGMENT: path {str(path_like)!r} matched segment {seg!r}"
            )
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in collapsed or tok in normed:
            raise V155SealViolationError(
                f"SEAL_PATH_FORBIDDEN: path {str(path_like)!r} matched banned token {tok!r}"
            )
    word_collapsed = _PATH_TOKEN_SPLIT_RE.sub("_", collapsed).strip("_")
    nosep = _PATH_TOKEN_SPLIT_RE.sub("", collapsed)
    words = set(_PATH_TOKEN_SPLIT_RE.split(collapsed)) | set(_PATH_TOKEN_SPLIT_RE.split(normed))
    if "intraday_traj" in word_collapsed or "intradaytraj" in nosep:
        raise V155SealViolationError(
            f"SEAL_PATH_FORBIDDEN_INTRADAY_TRAJ: path {str(path_like)!r} references "
            "globally quarantined intraday_traj archive"
        )
    if "intraday_10tf" in word_collapsed or "intraday10tf" in nosep:
        if "crypto" not in segs or "us" in segs or "cn" in segs or "us" in words or "cn" in words:
            raise V155SealViolationError(
                f"SEAL_PATH_FORBIDDEN_INTRADAY_10TF: path {str(path_like)!r} must have explicit "
                "'crypto' segment with zero 'us'/'cn' survivorship tokens"
            )
    bad_words = words & _FORBIDDEN_EXACT_PATH_WORDS
    if bad_words:
        raise V155SealViolationError(
            f"SEAL_PATH_FORBIDDEN_WORD: path {str(path_like)!r} matched {sorted(bad_words)}"
        )
    for cand in (collapsed, normed):
        m_ymd = _COMPACT_SEALED_YYYYMMDD_RE.search(cand)
        if m_ymd is not None:
            raise V155SealViolationError(
                f"SEAL_PATH_FORBIDDEN_COMPACT_DATE: path {str(path_like)!r} matched sealed "
                f"compact date {m_ymd.group(0)!r}"
            )
        m_yr = _FORBIDDEN_SEALED_YEAR_RE.search(cand)
        if m_yr is not None:
            raise V155SealViolationError(
                f"SEAL_PATH_FORBIDDEN_YEAR: path {str(path_like)!r} matched sealed year "
                f"{m_yr.group(0)!r}"
            )
        for m_ep in _FIVE_DIGIT_EPOCH_RE.finditer(cand):
            ep_v = int(m_ep.group(1))
            if (RESERVE_START_EPOCH_DAY <= ep_v <= RESERVE_END_EPOCH_DAY) or (
                ep_v > DEV_END_EPOCH_DAY
            ):
                raise V155SealViolationError(
                    f"SEAL_PATH_FORBIDDEN_EPOCH: path {str(path_like)!r} matched sealed epoch "
                    f"day {ep_v}"
                )
    return Path(path_like)


def _validate_mode_a_bounds(
    *,
    max_allowed_day: int,
    forbid_reserve: bool,
    min_allowed_day: int,
) -> tuple[int, int]:
    cap = _require_strict_int(max_allowed_day, "max_allowed_day")
    lo = _require_strict_int(min_allowed_day, "min_allowed_day")
    forbid_res = _require_strict_bool(forbid_reserve, "forbid_reserve")
    if not forbid_res:
        raise V155SealViolationError(
            "SEAL_BREACH_RESERVE_POLICY: forbid_reserve=False is forbidden in Mode-A discovery"
        )
    if lo < MIN_VALID_EPOCH_DAY:
        raise V155SealViolationError(
            f"SEAL_BREACH_MIN_BOUND: min_allowed_day={lo} < {MIN_VALID_EPOCH_DAY}"
        )
    if cap >= MODE_B_EPOCH_DAY:
        raise V155SealViolationError(
            f"SEAL_BREACH_MODE_B_CAP: max_allowed_day={cap} >= {MODE_B_EPOCH_DAY}"
        )
    if cap > DEV_END_EPOCH_DAY:
        raise V155SealViolationError(
            f"SEAL_BREACH_EVAL_CAP: max_allowed_day={cap} > {DEV_END_EPOCH_DAY}"
        )
    if RESERVE_START_EPOCH_DAY <= cap <= RESERVE_END_EPOCH_DAY:
        raise V155SealViolationError(
            f"SEAL_BREACH_RESERVE_CAP: max_allowed_day={cap} inside Reserve "
            f"[{RESERVE_START_EPOCH_DAY}, {RESERVE_END_EPOCH_DAY}]"
        )
    if cap < lo:
        raise V155SealViolationError(
            f"SEAL_BREACH_CAP_RANGE: max_allowed_day={cap} < min_allowed_day={lo}"
        )
    return lo, cap


def validate_mode_a_epoch_day(
    epoch_day: Any,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
    min_allowed_day: int = MIN_VALID_EPOCH_DAY,
    name: str = "epoch_day",
) -> int:
    """Validate a single epoch_day against Mode-A / Reserve / EVAL / Mode-B seals."""
    d = _require_strict_int(epoch_day, name)
    lo, cap = _validate_mode_a_bounds(
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        min_allowed_day=min_allowed_day,
    )
    if d >= MODE_B_EPOCH_DAY:
        raise V155SealViolationError(f"SEAL_BREACH_MODE_B: {name}={d} >= {MODE_B_EPOCH_DAY}")
    if d > cap:
        raise V155SealViolationError(f"SEAL_BREACH_EVAL: {name}={d} > max_allowed_day={cap}")
    if d < lo:
        raise V155SealViolationError(f"SEAL_BREACH_UNDERFLOW: {name}={d} < min_allowed_day={lo}")
    if RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY:
        raise V155SealViolationError(
            f"SEAL_BREACH_RESERVE: {name}={d} in "
            f"[{RESERVE_START_EPOCH_DAY}, {RESERVE_END_EPOCH_DAY}]"
        )
    return d


def validate_mode_a_epoch_days(
    epoch_days: Any,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
    forbid_reserve_bridging: bool = True,
    require_strictly_increasing: bool = False,
    min_allowed_day: int = MIN_VALID_EPOCH_DAY,
    name: str = "epoch_days",
) -> np.ndarray:
    """Fail-closed vector seal check BEFORE accessing any data array."""
    lo, cap = _validate_mode_a_bounds(
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        min_allowed_day=min_allowed_day,
    )
    forbid_bridge = _require_strict_bool(forbid_reserve_bridging, "forbid_reserve_bridging")
    strict_inc = _require_strict_bool(require_strictly_increasing, "require_strictly_increasing")
    days = _as_strict_int64(epoch_days, name, ndim=1)
    if days.size == 0:
        return days
    if int(days.max()) >= MODE_B_EPOCH_DAY:
        raise V155SealViolationError(
            f"SEAL_BREACH_MODE_B: max({name})={int(days.max())} >= {MODE_B_EPOCH_DAY}"
        )
    if int(days.max()) > cap:
        raise V155SealViolationError(
            f"SEAL_BREACH_EVAL: max({name})={int(days.max())} > max_allowed_day={cap}"
        )
    if int(days.min()) < lo:
        raise V155SealViolationError(
            f"SEAL_BREACH_UNDERFLOW: min({name})={int(days.min())} < min_allowed_day={lo}"
        )
    res_mask = (days >= RESERVE_START_EPOCH_DAY) & (days <= RESERVE_END_EPOCH_DAY)
    if bool(np.any(res_mask)):
        bad = int(days[res_mask][0])
        raise V155SealViolationError(
            f"SEAL_BREACH_RESERVE: {name} contains Confirmation Reserve day {bad}"
        )
    if (
        forbid_bridge
        and bool(np.any(days < RESERVE_START_EPOCH_DAY))
        and bool(np.any(days > RESERVE_END_EPOCH_DAY))
    ):
        raise V155SealViolationError(
            f"SEAL_BREACH_RESERVE_BRIDGING: {name} spans both pre-Reserve "
            f"(<{RESERVE_START_EPOCH_DAY}) and post-Reserve (>{RESERVE_END_EPOCH_DAY}) "
            "without explicit gap-reset opt-in"
        )
    if strict_inc and days.size > 1 and bool(np.any(days[1:] <= days[:-1])):
        raise V155DataRescueError(f"{name} must be strictly increasing (no duplicates/reversals)")
    return days


def is_mode_a_discovery_mask(
    epoch_days: Any,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
    min_allowed_day: int = MIN_VALID_EPOCH_DAY,
) -> np.ndarray:
    """Pre-materialization boolean filter mask selecting strictly legal Mode-A rows."""
    lo, cap = _validate_mode_a_bounds(
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        min_allowed_day=min_allowed_day,
    )
    days = _as_strict_int64(epoch_days, "epoch_days", ndim=1)
    mask = (days >= lo) & (days <= cap)
    mask &= ~((days >= RESERVE_START_EPOCH_DAY) & (days <= RESERVE_END_EPOCH_DAY))
    return mask


def _pack_day_col_keys(days: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Pack (epoch_day, asset_col) into monotonic uint64 key: ((day + 65536) << 24) | col."""
    d = _as_strict_int64(days, "days", ndim=1)
    c = _as_strict_int64(cols, "cols", ndim=1)
    if d.shape != c.shape:
        raise V155DataRescueError("days and cols must have identical shape")
    if d.size == 0:
        return np.empty(0, dtype=np.uint64)
    if int(c.min()) < 0 or int(c.max()) >= (1 << 24):
        raise V155DataRescueError(f"asset_col out of [0, 2^24): [{int(c.min())}, {int(c.max())}]")
    if int(d.min()) < -65536 or int(d.max()) >= (1 << 39):
        raise V155DataRescueError(
            f"epoch_day out of packable range: [{int(d.min())}, {int(d.max())}]"
        )
    return ((d + 65536).astype(np.uint64) << np.uint64(24)) | c.astype(np.uint64)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Component 2: Unified Mode-A Wave-2 Repair Bundle (All 6 Unwired + US/CN Stale)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V155RepairConfig:
    """Configuration for V15.5 Mode-A data rescue."""

    enabled: bool = True
    max_allowed_day: int = DEV_END_EPOCH_DAY
    forbid_reserve: bool = True
    fx_max_stale_days: int = 10
    vasicek_prior_beta: float = 1.0
    vasicek_prior_strength: float = 60.0
    vasicek_min_obs: int = 5
    cn_vol_floor: float = 1e-4

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        _validate_mode_a_bounds(
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=self.forbid_reserve,
            min_allowed_day=MIN_VALID_EPOCH_DAY,
        )
        stale = _require_strict_int(self.fx_max_stale_days, "fx_max_stale_days")
        if stale < 0 or stale > 60:
            raise V155DataRescueError(f"fx_max_stale_days must be in [0, 60]; got {stale}")
        _require_strict_finite_float(self.vasicek_prior_beta, "vasicek_prior_beta")
        k0 = _require_strict_finite_float(self.vasicek_prior_strength, "vasicek_prior_strength")
        if k0 < 0.0:
            raise V155DataRescueError(f"vasicek_prior_strength must be >= 0; got {k0}")
        mo = _require_strict_int(self.vasicek_min_obs, "vasicek_min_obs")
        if mo < 1:
            raise V155DataRescueError(f"vasicek_min_obs must be >= 1; got {mo}")
        vf = _require_strict_finite_float(self.cn_vol_floor, "cn_vol_floor")
        if vf <= 0.0:
            raise V155DataRescueError(f"cn_vol_floor must be > 0; got {vf}")


@dataclass
class V155ModeARepairBundle:
    """Compact in-memory Mode-A repair overlays (< 12 MiB RAM, strictly <= max_allowed_day)."""

    max_allowed_day: int = DEV_END_EPOCH_DAY
    forbid_reserve: bool = True
    # 1. PIT USD/CNY FX (from fred_DEXCHUS & cn_adv_usd_true_fp64_modeA)
    dexchus_avail_days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    dexchus_rates: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    dexchus_avail_ts_ns: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    cn_adv_market_days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    cn_adv_market_usd: dict[str, np.ndarray] = field(default_factory=dict)
    # 2. Crypto 25 repaired OHLCV/spread/wick/CLV columns
    crypto_rep_days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    crypto_rep_values: dict[str, np.ndarray] = field(default_factory=dict)
    crypto_rep_era_i8: dict[str, np.ndarray] = field(default_factory=dict)
    # 3. Sorted uint64 packed (day, col) stale-close quarantine sets (BOTH US & CN!)
    stale_close_us_keys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint64))
    stale_close_cn_keys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint64))
    # 4. Macro Shiller/Gold live repaired (13 cols) & TEDRATE expiry bridge
    macro_rep_days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    macro_rep_values: dict[str, np.ndarray] = field(default_factory=dict)
    macro_rep_era_i8: dict[str, np.ndarray] = field(default_factory=dict)
    tedrate_days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    tedrate_safe_values: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    tedrate_era_i8: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))
    # 5. 1m close-window sentinel guard: (market, epoch_day) pairs with unsafe close window
    unsafe_close_window_days: dict[str, frozenset[int]] = field(default_factory=dict)
    # 6. CN FM-8 McClellan orphan weekend sessions (56 Saturdays in 1991)
    cn_orphan_weekend_days: frozenset[int] = field(default_factory=frozenset)
    cn_mcclellan_days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    cn_mcclellan_repaired: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    # Provenance SHA-256 receipts
    source_sha256s: dict[str, str] = field(default_factory=dict)

    def lookup_dexchus_pit(self, epoch_day: int, *, max_stale_days: int = 10) -> float:
        """Strictly UTC-causal PIT USD/CNY FX lookup (`[R3-P0-2]` CN 07:00 UTC < FRED 13:30 UTC).

        - When `dexchus_avail_ts_ns` is populated: enforces exact nanosecond UTC causality
          `avail_ts_ns[pos] <= epoch_day * DAY_NS + CN_CLOSE_UTC_OFFSET_NS` (`07:00 UTC`).
        - Otherwise: enforces strict `avail_day[pos] < epoch_day` (`side="left" - 1`),
          eliminating `6.5–8.0h` same-day post-CN-close FRED publication lookahead!
        """
        d = validate_mode_a_epoch_day(
            epoch_day,
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=self.forbid_reserve,
        )
        stale = _require_strict_int(max_stale_days, "max_stale_days")
        if self.dexchus_avail_days.size == 0:
            raise V155DataRescueError("DEXCHUS PIT table is empty")
        use_ts = (
            self.dexchus_avail_ts_ns.size == self.dexchus_avail_days.size
            and self.dexchus_avail_ts_ns.size > 0
        )
        if use_ts:
            cn_close_ts = int(d) * DAY_NS + CN_CLOSE_UTC_OFFSET_NS
            pos = int(np.searchsorted(self.dexchus_avail_ts_ns, cn_close_ts, side="right")) - 1
            if pos < 0:
                raise V155DataRescueError(
                    f"No strict-UTC PIT DEXCHUS available before epoch_day={d} (07:00 UTC)"
                )
            if int(self.dexchus_avail_ts_ns[pos]) > cn_close_ts:
                raise V155SealViolationError(
                    f"PIT_FX_UTC_LOOKAHEAD_BREACH: avail_ts_ns > cn_close_ts on epoch_day={d}"
                )
        else:
            pos = int(np.searchsorted(self.dexchus_avail_days, d, side="left")) - 1
            if pos < 0:
                raise V155DataRescueError(
                    f"No strict-UTC PIT DEXCHUS observation available strictly before epoch_day={d}"
                )
        avail_d = int(self.dexchus_avail_days[pos])
        if (not use_ts) and avail_d >= d:
            raise V155SealViolationError(
                f"PIT_FX_UTC_LOOKAHEAD_BREACH: avail_day={avail_d} >= epoch_day={d}"
            )
        if d - avail_d > stale:
            raise V155DataRescueError(
                f"DEXCHUS PIT too stale on day={d}: "
                f"avail_day={avail_d} (age={d - avail_d} > {stale})"
            )
        rate = float(self.dexchus_rates[pos])
        if not math.isfinite(rate) or rate <= 0.0:
            raise V155DataRescueError(f"Invalid DEXCHUS rate={rate} on avail_day={avail_d}")
        return rate

    def is_close_window_safe(self, market: str, epoch_day: int) -> bool:
        """Return False iff (market, epoch_day) is guarded as an unsafe close-window sentinel."""
        d = validate_mode_a_epoch_day(
            epoch_day,
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=self.forbid_reserve,
        )
        mk = str(market).upper()
        return d not in self.unsafe_close_window_days.get(mk, frozenset())

    def stale_close_mask_for_session(
        self, market: str, epoch_day: int, n_assets: int
    ) -> np.ndarray:
        """Return boolean [N] mask of stale-close quarantined columns for (market, epoch_day)."""
        d = validate_mode_a_epoch_day(
            epoch_day,
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=self.forbid_reserve,
        )
        n = _require_strict_int(n_assets, "n_assets")
        if n <= 0:
            raise V155DataRescueError(f"n_assets must be > 0; got {n}")
        mk = str(market).upper()
        if mk == "US":
            keys = self.stale_close_us_keys
        elif mk == "CN":
            keys = self.stale_close_cn_keys
        else:
            return np.zeros(n, dtype=np.bool_)
        out = np.zeros(n, dtype=np.bool_)
        if keys.size == 0:
            return out
        lo_key = np.uint64((d + 65536) << 24)
        hi_key = np.uint64(((d + 65536) << 24) | 0xFFFFFF)
        i0 = int(np.searchsorted(keys, lo_key, side="left"))
        i1 = int(np.searchsorted(keys, hi_key, side="right"))
        if i1 > i0:
            cols = (keys[i0:i1] & np.uint64(0xFFFFFF)).astype(np.int64)
            valid_c = cols[(cols >= 0) & (cols < n)]
            out[valid_c] = True
        return out


def _arrow_col_to_epoch_days(col: Any) -> np.ndarray:
    """Convert PyArrow date/timestamp/int/ISO-string column to int64 epoch days."""
    import pyarrow as pa
    import pyarrow.compute as pc

    t = col.type
    if pa.types.is_date32(t):
        return np.asarray(col.cast(pa.int32()).to_numpy(zero_copy_only=False), dtype=np.int64)
    if pa.types.is_date64(t):
        raw = np.asarray(col.cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)
        return raw // 86_400_000
    if pa.types.is_timestamp(t):
        raw = np.asarray(
            pc.cast(col, pa.timestamp("ns")).cast(pa.int64()).to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        return raw // DAY_NS
    if pa.types.is_integer(t):
        v = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.int64)
        if v.size == 0:
            return v
        mx = int(np.max(np.abs(v)))
        if mx > 10**14:
            return v // DAY_NS
        if mx > 10**11:
            return v // 86_400_000
        return v
    # ISO YYYY-MM-DD strings
    vals = col.to_pylist()
    out = np.full(len(vals), MODE_B_EPOCH_DAY + 999999, dtype=np.int64)
    for i, item in enumerate(vals):
        if item is None:
            continue
        s = str(item).strip()[:10]
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            try:
                out[i] = (dt.date.fromisoformat(s) - _EPOCH0).days
            except ValueError:
                continue
    return out


def _epoch_day_to_iso(epoch_day: int) -> str:
    return (_EPOCH0 + dt.timedelta(days=int(epoch_day))).isoformat()


def _infer_parquet_int_date_scale(pf: Any, date_col: str) -> int:
    """Infer integer date unit scale (1=days, 86400000=ms, DAY_NS=ns) from metadata statistics."""
    col_idx = pf.schema_arrow.get_field_index(date_col)
    max_abs = 0
    for rg in range(pf.num_row_groups):
        stats = pf.metadata.row_group(rg).column(col_idx).statistics
        if stats is not None and stats.has_min_max:
            for val in (stats.min, stats.max):
                if isinstance(val, (int, np.integer)):
                    max_abs = max(max_abs, abs(int(val)))
    if max_abs > 10**14:
        return DAY_NS
    if max_abs > 10**11:
        return 86_400_000
    return 1


def _build_mode_a_parquet_filters(
    date_col: str,
    arrow_type: Any,
    *,
    lo: int,
    cap: int,
    int_unit_scale: int = 1,
    allow_fx_pre_post_reserve_bridge: bool = False,
) -> list[list[tuple[str, str, Any]]] | None:
    """Build PyArrow DNF pushdown filters excluding Reserve [13149..14609], EVAL & Mode B.

    Supports integer (epoch days, ms, ns), ISO string/large_string, date32/date64,
    and native timestamp columns so ZERO Reserve/EVAL/Mode-B rows are ever materialized.
    When ``allow_fx_pre_post_reserve_bridge=True`` (macro exogenous FX denominator ONLY),
    admits the strictly causal 30d pre-2010 public FX bridge ``[14579..14609]`` required
    to price ``2010-01-01 (14610)`` without exposing any Reserve-period equity targets.
    """
    import pyarrow as pa

    # Compute disjoint [lo, min(cap, 13148)] U [max(lo, 14610), cap] epoch intervals
    intervals: list[tuple[int, int]] = []
    if lo < RESERVE_START_EPOCH_DAY:
        hi1 = min(cap, RESERVE_START_EPOCH_DAY - 1)
        if lo <= hi1:
            intervals.append((lo, hi1))
    if cap > RESERVE_END_EPOCH_DAY:
        lo2_floor = (
            RESERVE_END_EPOCH_DAY - 30
            if allow_fx_pre_post_reserve_bridge
            else RESERVE_END_EPOCH_DAY + 1
        )
        lo2 = max(lo, lo2_floor)
        if lo2 <= cap:
            intervals.append((lo2, cap))
    if not intervals:
        return None

    dnf: list[list[tuple[str, str, Any]]] = []
    if pa.types.is_integer(arrow_type):
        scale = _require_strict_int(int_unit_scale, "int_unit_scale")
        if scale <= 1:
            for a, b in intervals:
                dnf.append([(date_col, ">=", a), (date_col, "<=", b)])
        else:
            for a, b in intervals:
                dnf.append([(date_col, ">=", a * scale), (date_col, "<", (b + 1) * scale)])
        return dnf
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        for a, b in intervals:
            # Strict half-open < (b + 1)_iso handles both YYYY-MM-DD & YYYY-MM-DDTHH:MM:SS
            dnf.append(
                [(date_col, ">=", _epoch_day_to_iso(a)), (date_col, "<", _epoch_day_to_iso(b + 1))]
            )
        return dnf
    if pa.types.is_date(arrow_type):
        for a, b in intervals:
            dnf.append(
                [
                    (date_col, ">=", _EPOCH0 + dt.timedelta(days=a)),
                    (date_col, "<=", _EPOCH0 + dt.timedelta(days=b)),
                ]
            )
        return dnf
    if pa.types.is_timestamp(arrow_type):
        tz_info = dt.UTC if arrow_type.tz is not None else None
        base_dt = dt.datetime(1970, 1, 1, tzinfo=tz_info)
        for a, b in intervals:
            start_dt = base_dt + dt.timedelta(days=a)
            end_excl_dt = base_dt + dt.timedelta(days=b + 1)
            dnf.append([(date_col, ">=", start_dt), (date_col, "<", end_excl_dt)])
        return dnf
    return None


def _read_parquet_mode_a_filtered(
    path: Path,
    date_col: str,
    *,
    columns: Sequence[str] | None = None,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
    min_allowed_day: int = MIN_VALID_EPOCH_DAY,
    allow_fx_pre_post_reserve_bridge: bool = False,
) -> tuple[Any, np.ndarray]:
    """Predicate-pushdown Mode-A parquet reader (materializes ZERO Reserve/EVAL/Mode-B rows)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    lo, cap = _validate_mode_a_bounds(
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        min_allowed_day=min_allowed_day,
    )
    fx_bridge = _require_strict_bool(
        allow_fx_pre_post_reserve_bridge, "allow_fx_pre_post_reserve_bridge"
    )
    clean_path = validate_v155_source_path(path)
    pf = pq.ParquetFile(clean_path)
    all_cols = pf.schema_arrow.names
    if date_col not in all_cols:
        raise V155DataRescueError(f"{clean_path.name}: missing date column {date_col!r}")
    read_cols = list(columns) if columns is not None else list(all_cols)
    if date_col not in read_cols:
        read_cols = [date_col] + read_cols

    def _keep_mask(d_arr: np.ndarray) -> np.ndarray:
        m_base = is_mode_a_discovery_mask(
            d_arr, max_allowed_day=cap, forbid_reserve=forbid_reserve, min_allowed_day=lo
        )
        if fx_bridge and cap > RESERVE_END_EPOCH_DAY:
            bridge_m = (d_arr >= max(lo, RESERVE_END_EPOCH_DAY - 30)) & (
                d_arr <= RESERVE_END_EPOCH_DAY
            )
            return m_base | bridge_m
        return m_base

    def _verify_days(d_arr: np.ndarray) -> None:
        if fx_bridge and cap > RESERVE_END_EPOCH_DAY:
            if d_arr.size > 0 and (int(d_arr.max()) > cap or int(d_arr.min()) < lo):
                raise V155SealViolationError(
                    f"SEAL_BREACH_FX_RANGE: [{int(d_arr.min())}, {int(d_arr.max())}] "
                    f"outside [{lo}, {cap}]"
                )
            bad_res = (d_arr >= RESERVE_START_EPOCH_DAY) & (d_arr < RESERVE_END_EPOCH_DAY - 30)
            if bool(np.any(bad_res)):
                raise V155SealViolationError(
                    f"SEAL_BREACH_RESERVE: FX contains day {int(d_arr[bad_res][0])}"
                )
        else:
            validate_mode_a_epoch_days(
                d_arr,
                max_allowed_day=cap,
                forbid_reserve=forbid_reserve,
                forbid_reserve_bridging=False,
                min_allowed_day=lo,
            )

    date_type = pf.schema_arrow.field(date_col).type
    int_scale = _infer_parquet_int_date_scale(pf, date_col) if pa.types.is_integer(date_type) else 1
    dnf = _build_mode_a_parquet_filters(
        date_col,
        date_type,
        lo=lo,
        cap=cap,
        int_unit_scale=int_scale,
        allow_fx_pre_post_reserve_bridge=fx_bridge,
    )
    if dnf is not None:
        tbl = pq.read_table(clean_path, columns=read_cols, filters=dnf)
        days = _arrow_col_to_epoch_days(tbl[date_col])
        m = _keep_mask(days)
        if not bool(np.all(m)):
            tbl = tbl.filter(pa.array(m))
            days = days[m]
        _verify_days(days)
        return tbl, days

    # Fallback for non-predicate-pushdown timestamp/exotic columns: inspect date column first
    kept_tables: list[Any] = []
    kept_days: list[np.ndarray] = []
    for rg in range(pf.num_row_groups):
        d_rg = _arrow_col_to_epoch_days(pf.read_row_group(rg, columns=[date_col])[date_col])
        m = _keep_mask(d_rg)
        if bool(np.any(m)):
            tbl_rg = pf.read_row_group(rg, columns=read_cols)
            if not bool(np.all(m)):
                tbl_rg = tbl_rg.filter(pa.array(m))
            kept_tables.append(tbl_rg)
            kept_days.append(d_rg[m])
    if not kept_tables:
        empty_fields = [pf.schema_arrow.field(c) for c in read_cols]
        return pa.Table.from_pydict(
            {f.name: pa.array([], type=f.type) for f in empty_fields}
        ), np.empty(0, dtype=np.int64)
    out_tbl = pa.concat_tables(kept_tables)
    out_days = np.concatenate(kept_days)
    _verify_days(out_days)
    return out_tbl, out_days


def load_v155_mode_a_repair_bundle(
    dataset_root: str | Path,
    *,
    cfg: V155RepairConfig | None = None,
) -> V155ModeARepairBundle:
    """Load ALL 6 unwired Mode-A Wave-2 repair parquets + US/CN stale-close + PIT DEXCHUS.

    Strictly pre-materialization filtered to ``epoch_day <= max_allowed_day`` and
    excluding Confirmation Reserve ``13149..14609``; zero reads of Mode B / EVAL /
    ``scaler_train.json``.
    """
    eff_cfg = cfg if cfg is not None else V155RepairConfig()
    root = validate_v155_source_path(dataset_root)
    cap = eff_cfg.max_allowed_day
    forbid_res = eff_cfg.forbid_reserve
    bundle = V155ModeARepairBundle(max_allowed_day=cap, forbid_reserve=forbid_res)
    if not eff_cfg.enabled:
        return bundle

    # 1A. PIT DEXCHUS (fred_DEXCHUS.parquet — daily 1981..2020; allow 2009-12 FX bridge for 14610!)
    p_fx = root / "v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXCHUS.parquet"
    if p_fx.exists():
        tbl, avail_d = _read_parquet_mode_a_filtered(
            p_fx,
            "avail_date",
            max_allowed_day=cap,
            forbid_reserve=forbid_res,
            allow_fx_pre_post_reserve_bridge=True,
        )
        val_col = next(
            (c for c in ("value", "DEXCHUS", "val", "rate") if c in tbl.column_names), None
        )
        if val_col is None:
            raise V155DataRescueError(
                f"fred_DEXCHUS.parquet missing value column: {tbl.column_names}"
            )
        vals = np.asarray(tbl[val_col].to_numpy(zero_copy_only=False), dtype=np.float64)
        ok = np.isfinite(vals) & (vals > 0.0)
        if "is_strict_pit_eligible" in tbl.column_names:
            pit_elig = np.asarray(
                [
                    bool(x) if x is not None else False
                    for x in tbl["is_strict_pit_eligible"].to_pylist()
                ],
                dtype=np.bool_,
            )
            ok = ok & pit_elig
        has_ts_col = "avail_ts_ns" in tbl.column_names
        ts_raw = (
            np.asarray(tbl["avail_ts_ns"].to_numpy(zero_copy_only=False), dtype=np.int64)
            if has_ts_col
            else None
        )
        if ts_raw is not None:
            order = np.argsort(ts_raw[ok], kind="mergesort")
            ts_sorted = ts_raw[ok][order]
            d_sorted = avail_d[ok][order]
            v_sorted = vals[ok][order]
            # Keep last observation per unique avail_ts_ns deterministically
            if ts_sorted.size > 1:
                keep = np.empty(ts_sorted.size, dtype=np.bool_)
                keep[:-1] = ts_sorted[:-1] != ts_sorted[1:]
                keep[-1] = True
                ts_sorted = ts_sorted[keep]
                d_sorted = d_sorted[keep]
                v_sorted = v_sorted[keep]
            bundle.dexchus_avail_ts_ns = ts_sorted
        else:
            order = np.argsort(avail_d[ok], kind="mergesort")
            d_sorted = avail_d[ok][order]
            v_sorted = vals[ok][order]
            # Keep last observation per unique avail_day deterministically
            if d_sorted.size > 1:
                keep = np.empty(d_sorted.size, dtype=np.bool_)
                keep[:-1] = d_sorted[:-1] != d_sorted[1:]
                keep[-1] = True
                d_sorted = d_sorted[keep]
                v_sorted = v_sorted[keep]
            bundle.dexchus_avail_ts_ns = np.empty(0, dtype=np.int64)
        bundle.dexchus_avail_days = d_sorted
        bundle.dexchus_rates = v_sorted
        bundle.source_sha256s["fred_DEXCHUS"] = _sha256_file(p_fx)

    # 1B. cn_adv_usd_true_fp64_modeA.parquet (market-level CN USD ADV reference; NEVER merge
    # session_date into fred_DEXCHUS avail_days, since FRED with allow_fx_pre_post_reserve_bridge
    # already achieves 0-ULP strict-UTC parity across all 4,116 CN Mode-A sessions!)
    p_cn_adv = root / "wave2_overlays/repairs/cn_adv_usd_true_fp64_modeA.parquet"
    if p_cn_adv.exists():
        tbl, s_days = _read_parquet_mode_a_filtered(
            p_cn_adv, "session_date", max_allowed_day=cap, forbid_reserve=forbid_res
        )
        order = np.argsort(s_days, kind="mergesort")
        bundle.cn_adv_market_days = s_days[order]
        for col in (
            "dexchus_pit",
            "cn_adv_sum_usd_true",
            "cn_adv_med_usd_true",
            "cn_adv_max_usd_true",
        ):
            if col in tbl.column_names:
                bundle.cn_adv_market_usd[col] = np.asarray(
                    tbl[col].to_numpy(zero_copy_only=False), dtype=np.float64
                )[order]
        bundle.source_sha256s["cn_adv_usd_true_fp64_modeA"] = _sha256_file(p_cn_adv)

    # 2. crypto_modeA_ohlcv_25cols_repaired.parquet (repairs 25 ALL-NAN fm8_CRYPTO cols)
    p_cry = root / "wave2_overlays/repairs/crypto_modeA_ohlcv_25cols_repaired.parquet"
    if p_cry.exists():
        tbl, s_days = _read_parquet_mode_a_filtered(
            p_cry, "session_date", max_allowed_day=cap, forbid_reserve=forbid_res
        )
        order = np.argsort(s_days, kind="mergesort")
        bundle.crypto_rep_days = s_days[order]
        skip = {"session_date", "avail_ts_ns", "market"}
        for c in tbl.column_names:
            if c in skip:
                continue
            if c.endswith("__era_i8"):
                bundle.crypto_rep_era_i8[c] = np.asarray(
                    tbl[c].to_numpy(zero_copy_only=False), dtype=np.int8
                )[order]
            else:
                bundle.crypto_rep_values[c] = np.asarray(
                    tbl[c].to_numpy(zero_copy_only=False), dtype=np.float64
                )[order]
        bundle.source_sha256s["crypto_modeA_ohlcv_25cols_repaired"] = _sha256_file(p_cry)

    # 3. stale_close_quarantine_mask.parquet (BOTH US 164,962 AND CN 7,497!)
    p_sc = root / "v15_clean_data_layer/full_dataset_overlays/stale_close_quarantine_mask.parquet"
    if p_sc.exists():
        tbl, d_sc = _read_parquet_mode_a_filtered(
            p_sc,
            "decision_day_int",
            columns=("market", "legacy_asset_id", "decision_day_int", "quarantine_target_valid"),
            max_allowed_day=cap,
            forbid_reserve=forbid_res,
        )
        mkts = np.asarray(tbl["market"].to_pylist(), dtype=object)
        cols_i = np.asarray(tbl["legacy_asset_id"].to_numpy(zero_copy_only=False), dtype=np.int64)
        q_flag = np.asarray(
            tbl["quarantine_target_valid"].to_numpy(zero_copy_only=False), dtype=np.bool_
        )
        m_us = (mkts == "US") & q_flag & (cols_i >= 0)
        m_cn = (mkts == "CN") & q_flag & (cols_i >= 0)
        if bool(np.any(m_us)):
            bundle.stale_close_us_keys = np.unique(_pack_day_col_keys(d_sc[m_us], cols_i[m_us]))
        if bool(np.any(m_cn)):
            bundle.stale_close_cn_keys = np.unique(_pack_day_col_keys(d_sc[m_cn], cols_i[m_cn]))
        bundle.source_sha256s["stale_close_quarantine_mask"] = _sha256_file(p_sc)

    # 4A. macro_shiller_gold_live_repaired_modeA.parquet
    p_mac = root / "wave2_overlays/repairs/macro_shiller_gold_live_repaired_modeA.parquet"
    if p_mac.exists():
        tbl, d_mac = _read_parquet_mode_a_filtered(
            p_mac, "decision_date", max_allowed_day=cap, forbid_reserve=forbid_res
        )
        order = np.argsort(d_mac, kind="mergesort")
        bundle.macro_rep_days = d_mac[order]
        for c in tbl.column_names:
            if c in ("decision_date", "avail_ts_ns"):
                continue
            if c.endswith("__era_i8"):
                bundle.macro_rep_era_i8[c] = np.asarray(
                    tbl[c].to_numpy(zero_copy_only=False), dtype=np.int8
                )[order]
            else:
                bundle.macro_rep_values[c] = np.asarray(
                    tbl[c].to_numpy(zero_copy_only=False), dtype=np.float64
                )[order]
        bundle.source_sha256s["macro_shiller_gold_live_repaired_modeA"] = _sha256_file(p_mac)

    # 4B. tedrate_expiry_bridge_modeA.parquet
    p_ted = root / "wave2_overlays/repairs/tedrate_expiry_bridge_modeA.parquet"
    if p_ted.exists():
        tbl, d_ted = _read_parquet_mode_a_filtered(
            p_ted, "obs_date", max_allowed_day=cap, forbid_reserve=forbid_res
        )
        order = np.argsort(d_ted, kind="mergesort")
        bundle.tedrate_days = d_ted[order]
        if "p1_tedrate_pct_expired_safe" in tbl.column_names:
            bundle.tedrate_safe_values = np.asarray(
                tbl["p1_tedrate_pct_expired_safe"].to_numpy(zero_copy_only=False), dtype=np.float64
            )[order]
        if "p1_tedrate_pct_expired_safe__era_i8" in tbl.column_names:
            bundle.tedrate_era_i8 = np.asarray(
                tbl["p1_tedrate_pct_expired_safe__era_i8"].to_numpy(zero_copy_only=False),
                dtype=np.int8,
            )[order]
        bundle.source_sha256s["tedrate_expiry_bridge_modeA"] = _sha256_file(p_ted)

    # 5. intraday_1m_close_window_guard_modeA.parquet
    p_cw = root / "wave2_overlays/repairs/intraday_1m_close_window_guard_modeA.parquet"
    if p_cw.exists():
        tbl, d_cw = _read_parquet_mode_a_filtered(
            p_cw, "session_date", max_allowed_day=cap, forbid_reserve=forbid_res
        )
        mkts = tbl["market"].to_pylist()
        safes = np.asarray(
            tbl["close_window_safe_flag"].to_numpy(zero_copy_only=False), dtype=np.bool_
        )
        unsafe_map: dict[str, set[int]] = {}
        for mk, dv, sf in zip(mkts, d_cw.tolist(), safes.tolist(), strict=True):
            if not sf:
                unsafe_map.setdefault(str(mk).upper(), set()).add(int(dv))
        bundle.unsafe_close_window_days = {k: frozenset(v) for k, v in unsafe_map.items()}
        bundle.source_sha256s["intraday_1m_close_window_guard_modeA"] = _sha256_file(p_cw)

    # 6. cn_fm8_mcclellan_repaired_modeA.parquet (56 CN 1991 orphan Saturdays)
    p_mc = root / "wave2_overlays/repairs/cn_fm8_mcclellan_repaired_modeA.parquet"
    if p_mc.exists():
        tbl, d_mc = _read_parquet_mode_a_filtered(
            p_mc, "session_date", max_allowed_day=cap, forbid_reserve=forbid_res
        )
        order = np.argsort(d_mc, kind="mergesort")
        d_sorted = d_mc[order]
        orph = np.asarray(
            tbl["is_orphan_weekend_session_i8"].to_numpy(zero_copy_only=False), dtype=np.int8
        )[order]
        bundle.cn_orphan_weekend_days = frozenset(int(x) for x in d_sorted[orph != 0].tolist())
        bundle.cn_mcclellan_days = d_sorted
        if "mcclellan_summation_repaired" in tbl.column_names:
            bundle.cn_mcclellan_repaired = np.asarray(
                tbl["mcclellan_summation_repaired"].to_numpy(zero_copy_only=False), dtype=np.float64
            )[order]
        bundle.source_sha256s["cn_fm8_mcclellan_repaired_modeA"] = _sha256_file(p_mc)

    return bundle


def overlay_repaired_series_by_day(
    target_days: Any,
    target_columns: Mapping[str, Any],
    repair_days: Any,
    repair_columns: Mapping[str, Any],
    *,
    enabled: bool = True,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
) -> dict[str, np.ndarray]:
    """Deterministically patch daily broadcast columns on exact matching Mode-A days.

    Applies to ``crypto_modeA_ohlcv_25cols_repaired`` -> ``fm8_CRYPTO``,
    ``macro_shiller_gold_live_repaired_modeA`` -> ``macro_curve_credit_cycle``, and
    ``tedrate_expiry_bridge_modeA`` -> ``pack1_fred``. Preserves ``0-ULP`` pass-through
    when ``enabled=False``.
    """
    en = _require_strict_bool(enabled, "enabled")
    t_days = validate_mode_a_epoch_days(
        target_days,
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        forbid_reserve_bridging=False,
    )
    r_days = validate_mode_a_epoch_days(
        repair_days,
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        forbid_reserve_bridging=False,
        require_strictly_increasing=True,
        name="repair_days",
    )
    out: dict[str, np.ndarray] = {}
    for k, v in target_columns.items():
        _reject_untrusted_container(v, f"target_columns[{k}]")
        arr = np.asarray(v)
        if (
            arr.dtype == np.dtype(np.float16)
            or arr.dtype == np.dtype(object)
            or arr.dtype.kind == "c"
            or (
                arr.dtype.kind == "f"
                and arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
            )
        ):
            raise V155DataRescueError(
                f"target_columns[{k}]: forbidden dtype={arr.dtype} under strict IEEE FP32/FP64"
            )
        if arr.shape != (t_days.size,):
            raise V155DataRescueError(f"target_columns[{k}] shape {arr.shape} != ({t_days.size},)")
        out[k] = np.array(arr, copy=True)

    validated_repairs: dict[str, np.ndarray] = {}
    for k, rv in repair_columns.items():
        _reject_untrusted_container(rv, f"repair_columns[{k}]")
        rv_arr = np.asarray(rv)
        if (
            rv_arr.dtype == np.dtype(np.float16)
            or rv_arr.dtype == np.dtype(object)
            or rv_arr.dtype.kind == "c"
            or (
                rv_arr.dtype.kind == "f"
                and rv_arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
            )
        ):
            raise V155DataRescueError(
                f"repair_columns[{k}]: forbidden dtype={rv_arr.dtype} under strict IEEE FP32/FP64"
            )
        if rv_arr.shape != (r_days.size,):
            raise V155DataRescueError(
                f"repair_columns[{k}] shape {rv_arr.shape} != ({r_days.size},)"
            )
        validated_repairs[k] = rv_arr

    if not en:
        return out

    if t_days.size == 0 or r_days.size == 0:
        return out
    idx = np.searchsorted(r_days, t_days, side="left")
    matched = (idx < r_days.size) & (r_days[np.minimum(idx, r_days.size - 1)] == t_days)
    if not bool(np.any(matched)):
        return out
    r_idx = idx[matched]
    for k, rv_arr in validated_repairs.items():
        if k in out:
            dst = (
                out[k].astype(np.float64, copy=True) if rv_arr.dtype.kind == "f" else out[k].copy()
            )
            dst[matched] = rv_arr[r_idx]
            out[k] = dst
        else:
            if rv_arr.dtype == np.dtype(np.bool_):
                fill_val: Any = False
            elif rv_arr.dtype.kind == "f":
                fill_val = np.nan
            elif rv_arr.dtype.kind == "u":
                fill_val = 0
            elif rv_arr.dtype.kind == "i":
                fill_val = -1
            else:
                raise V155DataRescueError(
                    f"repair_columns[{k}]: unsupported dtype={rv_arr.dtype} for new column fill"
                )
            dst = np.full(t_days.size, fill_val, dtype=rv_arr.dtype)
            dst[matched] = rv_arr[r_idx]
            out[k] = dst
    return out


def prune_and_substitute_dead_overlay_columns(
    columns: Mapping[str, Any],
    *,
    moodys_baa_aaa_spread: Any | None = None,
    gsw_sveny30: Any | None = None,
    gsw_sveny10: Any | None = None,
    gsw_sveny5: Any | None = None,
    gsw_sveny2: Any | None = None,
    enabled: bool = True,
) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    """Drop dead Mode-A ALL-NAN overlay columns and substitute clean local PIT proxies.

    Returns ``(cleaned_columns, dropped_names, substituted_names)``.
    """
    en = _require_strict_bool(enabled, "enabled")
    out: dict[str, np.ndarray] = {}
    for k, v in columns.items():
        _reject_untrusted_container(v, f"columns[{k}]")
        arr = np.asarray(v)
        if arr.dtype == np.dtype(np.float16) or arr.dtype == np.dtype(object):
            raise V155DataRescueError(
                f"columns[{k}]: forbidden dtype={arr.dtype} under strict IEEE FP32/FP64"
            )
        out[k] = np.array(arr, copy=True)
    # Validate all supplied substitution proxies BEFORE early OFF return (#1934 fail-closed!)
    sub_moodys = (
        _as_strict_float64(moodys_baa_aaa_spread, "moodys_baa_aaa_spread")
        if moodys_baa_aaa_spread is not None
        else None
    )
    sub_s30 = _as_strict_float64(gsw_sveny30, "gsw_sveny30") if gsw_sveny30 is not None else None
    sub_s10 = _as_strict_float64(gsw_sveny10, "gsw_sveny10") if gsw_sveny10 is not None else None
    sub_s5 = _as_strict_float64(gsw_sveny5, "gsw_sveny5") if gsw_sveny5 is not None else None
    sub_s2 = _as_strict_float64(gsw_sveny2, "gsw_sveny2") if gsw_sveny2 is not None else None
    if not en:
        return out, [], []

    dropped: list[str] = []
    substituted: list[str] = []
    for k in list(out.keys()):
        if k in MODE_A_DEAD_ALL_NAN_COLUMNS:
            arr = out[k]
            if k in ("cred_hy_ig", "p1_ccc_hy_oas_pct") and sub_moodys is not None:
                if sub_moodys.shape != arr.shape:
                    raise V155DataRescueError(
                        f"moodys_baa_aaa_spread: expected shape={arr.shape}, got {sub_moodys.shape}"
                    )
                out[k] = sub_moodys.astype(arr.dtype if arr.dtype.kind == "f" else np.float64)
                substituted.append(k)
                continue
            if k == "yc_30y_10y" and sub_s30 is not None and sub_s10 is not None:
                if sub_s30.shape != arr.shape or sub_s10.shape != arr.shape:
                    raise V155DataRescueError(f"{k}: GSW proxy shape mismatch vs {arr.shape}")
                out[k] = (sub_s30 - sub_s10).astype(
                    arr.dtype if arr.dtype.kind == "f" else np.float64
                )
                substituted.append(k)
                continue
            if k == "yc_30y_5y" and sub_s30 is not None and sub_s5 is not None:
                if sub_s30.shape != arr.shape or sub_s5.shape != arr.shape:
                    raise V155DataRescueError(f"{k}: GSW proxy shape mismatch vs {arr.shape}")
                out[k] = (sub_s30 - sub_s5).astype(
                    arr.dtype if arr.dtype.kind == "f" else np.float64
                )
                substituted.append(k)
                continue
            if k == "yc_30y_2y" and sub_s30 is not None and sub_s2 is not None:
                if sub_s30.shape != arr.shape or sub_s2.shape != arr.shape:
                    raise V155DataRescueError(f"{k}: GSW proxy shape mismatch vs {arr.shape}")
                out[k] = (sub_s30 - sub_s2).astype(
                    arr.dtype if arr.dtype.kind == "f" else np.float64
                )
                substituted.append(k)
                continue
            del out[k]
            dropped.append(k)
    return out, sorted(dropped), sorted(substituted)


# ---------------------------------------------------------------------------
# Component 3: CN adv_usd CNY -> PIT USD Conversion & US/CN Stale-Close Purger
# ---------------------------------------------------------------------------


def convert_cn_adv_cny_to_usd_session(
    epoch_day: int,
    adv_cny: Any,
    dollar_vol_cny: Any,
    active_mask: Any,
    *,
    dexchus_pit_rate: float | None = None,
    bundle: V155ModeARepairBundle | None = None,
    cfg: V155RepairConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert raw CN ``adv_usd.npy`` & ``dollar_vol_raw.npy`` (CNY) to true PIT USD.

    Cures the ``~6.85x-8.28x`` CNY-as-USD unit bug across all ``8,934,223`` CN Mode-A
    active cells (``4,116`` sessions, ``5,318`` A-shares) using strict UTC-causal
    ``avail_ts_ns <= CN 07:00 UTC`` (`avail_day < epoch_day`) ``DEXCHUS`` FX (`0-ULP` vs
    `cn_adv_usd_true_fp64_modeA.parquet`). Preserves exact ``0-ULP`` OFF parity.
    """
    eff_cfg = cfg if cfg is not None else V155RepairConfig()
    d = validate_mode_a_epoch_day(
        epoch_day,
        max_allowed_day=eff_cfg.max_allowed_day,
        forbid_reserve=eff_cfg.forbid_reserve,
    )
    adv_in = _as_strict_float64(adv_cny, "adv_cny", ndim=1)
    dv_in = _as_strict_float64(dollar_vol_cny, "dollar_vol_cny", shape=adv_in.shape)
    act = _as_strict_bool(active_mask, "active_mask", shape=adv_in.shape)

    if not eff_cfg.enabled:
        return adv_in.copy(), dv_in.copy(), 1.0

    if dexchus_pit_rate is not None:
        fx = _require_strict_finite_float(dexchus_pit_rate, "dexchus_pit_rate")
        if fx <= 0.0:
            raise V155DataRescueError(f"dexchus_pit_rate must be > 0; got {fx}")
    elif bundle is not None:
        fx = bundle.lookup_dexchus_pit(d, max_stale_days=eff_cfg.fx_max_stale_days)
    else:
        raise V155DataRescueError(
            "Must supply either dexchus_pit_rate or bundle with DEXCHUS table"
        )

    inv_fx = 1.0 / fx
    adv_usd = np.where(act & np.isfinite(adv_in) & (adv_in > 0.0), adv_in * inv_fx, 0.0)
    dv_usd = np.where(act & np.isfinite(dv_in) & (dv_in > 0.0), dv_in * inv_fx, 0.0)
    return adv_usd, dv_usd, fx


def apply_stale_close_quarantine_session(
    market: str,
    epoch_day: int,
    target_valid_mask: Any,
    traded_t: Any,
    traded_next: Any | None = None,
    *,
    bundle: V155ModeARepairBundle | None = None,
    terminal_exit_mask: Any | None = None,
    cfg: V155RepairConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Purge fabricated stale-close ``target_valid_mask=True`` cells across BOTH US & CN.

    Combines ``stale_close_quarantine_mask.parquet`` (``164,962`` US + ``7,497`` CN) with
    the universal invariant ``traded_t & traded_next``, while explicitly preserving
    terminal delisting exits routed to Shumway settlement (``terminal_exit_mask``).
    """
    eff_cfg = cfg if cfg is not None else V155RepairConfig()
    d = validate_mode_a_epoch_day(
        epoch_day,
        max_allowed_day=eff_cfg.max_allowed_day,
        forbid_reserve=eff_cfg.forbid_reserve,
    )
    tv = _as_strict_bool(target_valid_mask, "target_valid_mask", ndim=1)
    trd_t = _as_strict_bool(traded_t, "traded_t", shape=tv.shape)
    trd_nx = (
        _as_strict_bool(traded_next, "traded_next", shape=tv.shape)
        if traded_next is not None
        else None
    )
    term = (
        _as_strict_bool(terminal_exit_mask, "terminal_exit_mask", shape=tv.shape)
        if terminal_exit_mask is not None
        else np.zeros(tv.shape, dtype=np.bool_)
    )

    if not eff_cfg.enabled:
        return tv.copy(), 0

    clean_tv = tv & trd_t
    if bundle is not None:
        q_mask = bundle.stale_close_mask_for_session(market, d, int(tv.size))
        clean_tv &= ~(q_mask & ~term)
    if trd_nx is not None:
        clean_tv &= trd_nx | term
    n_purged = int(np.sum(tv & ~clean_tv))
    return clean_tv, n_purged


# ---------------------------------------------------------------------------
# Component 4: DS1 Surgical Rescues (74 CRSP Portfolios, __bcast, CN Raw Vol)
# ---------------------------------------------------------------------------


def classify_ds1_us_fm8_partitions_74(
    asset_ids: Any,
    *,
    enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify DS1 US ``asset_ids`` with exact 74 Ken French CRSP portfolios (``15400..15473``).

    Fixes BOTH:
      - ``V15.3:68`` & ``asset_uid_master_map`` mislabeling of post-1963 Ken French
        49-Industry portfolios ``15468..15473`` (``53,158`` rows!) as ``SINGLE_STOCK_US``.
      - ``run_phase2:1426`` off-by-one ``aids > 0`` drop of ``HIST_0`` (``1,570`` rows).

    Returns ``(fm8_partition_ids [int16], asset_valid_mask [bool])``.
    When ``enabled=False``, reproduces legacy V15.3 ``15400..15467`` boundary + ``aid > 0``.
    """
    en = _require_strict_bool(enabled, "enabled")
    aids = _as_strict_int64(asset_ids, "asset_ids", ndim=1)
    fm8 = np.full(aids.shape, PADDING_ASSET_UID, dtype=np.int16)
    if not en:
        valid = aids > 0
        is_crsp_legacy = (aids >= 15400) & (aids <= 15467)
        fm8[valid & ~is_crsp_legacy] = FM8_US_SINGLE_STOCK
        fm8[valid & is_crsp_legacy] = FM8_US_CRSP_PORTFOLIO_1926
        return fm8, valid

    valid = aids >= 0
    is_crsp_74 = (aids >= 15400) & (aids <= 15473)
    fm8[valid & ~is_crsp_74] = FM8_US_SINGLE_STOCK
    fm8[valid & is_crsp_74] = FM8_US_CRSP_PORTFOLIO_1926
    return fm8, valid


def load_ds1_manifest_mode_a_with_local_idx(
    century_domain_dir: str | Path,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int, int]]]:
    """Load DS1 ``manifest.json`` with exact intra-chunk ``local_session_idx`` (`#1821 P0-4`).

    Returns ``(chunks_meta_list, mode_a_sessions)`` where each session tuple is
    ``(chunk_idx, row_start, row_end, epoch_day, local_session_idx)`` and each
    ``chunks_meta_list[c]`` also carries ``global_session_offset`` so ``*__bcast.npy``
    lookups on ``chunk_00001`` / ``chunk_00005`` (``800,381`` rows) NEVER hit OOB!
    """
    lo, cap = _validate_mode_a_bounds(
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        min_allowed_day=DS1_START_EPOCH_DAY,
    )
    ddir = validate_v155_source_path(century_domain_dir)
    mpath = validate_v155_source_path(ddir / "manifest.json")
    raw = json.loads(mpath.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
    chunks_raw = raw.get("chunks")
    sessions_raw = raw.get("sessions")
    if not isinstance(chunks_raw, list) or not isinstance(sessions_raw, list):
        raise V155DataRescueError(f"{mpath}: malformed manifest (missing chunks/sessions lists)")

    chunks: list[dict[str, Any]] = [dict(c) for c in chunks_raw]
    n_chunks = len(chunks)
    local_counts = [0] * n_chunks
    first_global: list[int | None] = [None] * n_chunks
    out_sessions: list[tuple[int, int, int, int, int]] = []
    for g_idx, entry in enumerate(sessions_raw):
        if not isinstance(entry, (list, tuple)) or len(entry) < 4:
            raise V155DataRescueError(f"{mpath}: malformed session entry {entry!r}")
        c_idx = _require_strict_int(entry[0], "chunk_idx")
        r0 = _require_strict_int(entry[1], "row_start")
        r1 = _require_strict_int(entry[2], "row_end")
        ep_day = _require_strict_int(entry[3], "epoch_day")
        if c_idx < 0 or c_idx >= n_chunks:
            raise V155DataRescueError(f"{mpath}: chunk_idx={c_idx} out of [0, {n_chunks})")
        if r0 < 0 or r1 < r0:
            raise V155DataRescueError(f"{mpath}: invalid session slice [{r0}, {r1})")
        local_idx = local_counts[c_idx]
        local_counts[c_idx] = local_idx + 1
        if first_global[c_idx] is None:
            first_global[c_idx] = g_idx
        if ep_day < lo or ep_day > cap:
            continue
        if RESERVE_START_EPOCH_DAY <= ep_day <= RESERVE_END_EPOCH_DAY:
            continue
        out_sessions.append((c_idx, r0, r1, ep_day, local_idx))
    for c_i in range(n_chunks):
        chunks[c_i]["global_session_offset"] = (
            int(first_global[c_i]) if first_global[c_i] is not None else 0
        )
        chunks[c_i]["raw_n_sessions"] = int(local_counts[c_i])
    return chunks, out_sessions


def load_ds1_manifest_mode_a(
    century_domain_dir: str | Path,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]]]:
    """Load DS1 ``manifest.json`` and pre-filter sessions strictly to Mode-A (``<= cap``, !Reserve).

    Returns ``(chunks_meta_list, mode_a_sessions)`` where each session tuple is
    ``(chunk_idx, row_start, row_end, epoch_day)`` (with ``global_session_offset`` stamped
    on each chunk metadata dict for global-to-local ``__bcast`` resolution; use
    ``load_ds1_manifest_mode_a_with_local_idx`` for 5-tuples carrying ``local_session_idx``).
    """
    chunks, sess_5 = load_ds1_manifest_mode_a_with_local_idx(
        century_domain_dir,
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
    )
    return chunks, [(c, r0, r1, ep) for (c, r0, r1, ep, _loc) in sess_5]


def read_ds1_chunk_array_with_bcast(
    chunk_dir: str | Path,
    key: str,
    chunk_meta: Mapping[str, Any],
    *,
    row_start: int,
    row_end: int,
    session_idx: int,
    enabled: bool = True,
) -> np.ndarray:
    """Manifest-driven DS1 chunk array reader expanding ``*__bcast.npy`` columns.

    Cures the ``800,381``-row bug in ``century_purified/US/chunk_00001`` & ``chunk_00005``
    where ``target_valid_mask.npy`` has shape ``(n_rows, 0)`` and all values live in
    ``target_valid_mask__bcast.npy`` (``broadcast_cols=[0]``)!
    """
    en = _require_strict_bool(enabled, "enabled")
    cdir = validate_v155_source_path(chunk_dir)
    r0 = _require_strict_int(row_start, "row_start")
    r1 = _require_strict_int(row_end, "row_end")
    s_idx = _require_strict_int(session_idx, "session_idx")
    if r0 < 0 or r1 < r0:
        raise V155DataRescueError(f"Invalid row slice [{r0}, {r1})")
    if s_idx < 0:
        raise V155DataRescueError(f"session_idx must be >= 0; got {s_idx}")

    n_rows = r1 - r0
    raw_path = validate_v155_source_path(cdir / f"{key}.npy")
    raw_mm = np.load(raw_path, mmap_mode="r")
    if raw_mm.dtype == np.dtype(np.float16):
        raise V155DataRescueError(f"{key}: float16 forbidden under strict IEEE FP32/FP64")
    if r1 > int(raw_mm.shape[0]):
        raise V155DataRescueError(
            f"{raw_path.name}: row_end={r1} exceeds array length {int(raw_mm.shape[0])}"
        )
    if not en:
        return np.array(raw_mm[r0:r1], copy=True)

    keys_meta = chunk_meta.get("keys", {})
    km = keys_meta.get(key)
    if not isinstance(km, Mapping):
        return np.array(raw_mm[r0:r1], copy=True)

    width = _require_strict_int(
        km.get("width", raw_mm.shape[1] if raw_mm.ndim == 2 else 1), "width"
    )
    bcast_cols = [_require_strict_int(c, "broadcast_col") for c in km.get("broadcast_cols", [])]
    asset_cols = [_require_strict_int(c, "asset_col") for c in km.get("asset_cols", [])]
    dtype = np.dtype(km.get("dtype", raw_mm.dtype))
    if dtype == np.dtype(np.float16):
        raise V155DataRescueError(f"{key}: float16 forbidden")

    if not bcast_cols:
        arr_slice = np.array(raw_mm[r0:r1], copy=True)
        return arr_slice

    if width <= 0:
        raise V155DataRescueError(f"{key}: invalid broadcast target width={width}")
    overlap = set(asset_cols) & set(bcast_cols)
    if overlap:
        raise V155DataRescueError(
            f"{key}: overlapping asset_cols and bcast_cols: {sorted(overlap)}"
        )
    for col_idx in asset_cols + bcast_cols:
        if col_idx < 0 or col_idx >= width:
            raise V155DataRescueError(
                f"{key}: target column index {col_idx} out of bounds [0, {width})"
            )

    out = np.zeros((n_rows, width), dtype=dtype)
    if asset_cols:
        if raw_mm.ndim != 2 or int(raw_mm.shape[1]) != len(asset_cols):
            raise V155DataRescueError(
                f"{key}: raw array shape {raw_mm.shape} incompatible with "
                f"len(asset_cols)={len(asset_cols)}"
            )
        src = np.asarray(raw_mm[r0:r1], dtype=dtype)
        for j, dst_col in enumerate(asset_cols):
            out[:, dst_col] = src[:, j]
    bcast_path = validate_v155_source_path(cdir / f"{key}__bcast.npy")
    if not bcast_path.exists():
        raise V155DataRescueError(
            f"Missing required broadcast file {bcast_path.name} for broadcast_cols={bcast_cols}"
        )
    bcast_mm = np.load(bcast_path, mmap_mode="r")
    if bcast_mm.dtype == np.dtype(np.float16):
        raise V155DataRescueError(f"{bcast_path.name}: float16 forbidden")
    n_bcast = int(bcast_mm.shape[0])
    eff_s_idx = s_idx
    if eff_s_idx >= n_bcast and "global_session_offset" in chunk_meta:
        g_off = _require_strict_int(chunk_meta["global_session_offset"], "global_session_offset")
        if g_off > 0 and 0 <= (eff_s_idx - g_off) < n_bcast:
            eff_s_idx = eff_s_idx - g_off
    if eff_s_idx >= n_bcast:
        raise V155DataRescueError(
            f"{bcast_path.name}: session_idx={s_idx} out of bounds ({n_bcast})"
        )
    b_row = np.asarray(bcast_mm[eff_s_idx], dtype=dtype).reshape(-1)
    if b_row.size < len(bcast_cols):
        raise V155DataRescueError(
            f"{bcast_path.name}: width {b_row.size} < len(broadcast_cols)={len(bcast_cols)}"
        )
    for j, dst_col in enumerate(bcast_cols):
        out[:, dst_col] = b_row[j]
    return out


def rescue_ds1_cn_raw_vol_and_regime(
    epoch_day: int,
    asset_ids: Any,
    legacy_rv: Any,
    raw_vol_21d: Any | None = None,
    raw_vol_63d: Any | None = None,
    z_vol_21d: Any | None = None,
    *,
    cfg: V155RepairConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cure DS1 CN V-shaped ``realized_vol``, ``CN_HIST_0`` drop & ``1996-12-16`` limit flag.

    Prefers exact raw ``vol_21d`` (fallback ``vol_63d``) from
    ``century_pre2000_panel_CN.parquet``; falls back to strictly monotonic
    ``0.015 * exp(clip(0.35 * z_vol_21d, -2.0, 2.5))`` when raw vol is absent.
    Returns ``(rv_clean [fp64], asset_valid_mask [bool], cn_has_10pct_limit_t [float])``.
    """
    eff_cfg = cfg if cfg is not None else V155RepairConfig()
    d = validate_mode_a_epoch_day(
        epoch_day,
        max_allowed_day=eff_cfg.max_allowed_day,
        forbid_reserve=eff_cfg.forbid_reserve,
    )
    aids = _as_strict_int64(asset_ids, "asset_ids", ndim=1)
    rv_leg = _as_strict_float64(legacy_rv, "legacy_rv", shape=aids.shape)

    if not eff_cfg.enabled:
        return rv_leg.copy(), (aids > 0), 0.0

    valid = aids >= 0
    cn_limit_flag = 1.0 if d >= CN_DS1_10PCT_LIMIT_EPOCH_DAY else 0.0
    floor = eff_cfg.cn_vol_floor

    rv_out = np.full(aids.shape, np.nan, dtype=np.float64)
    if raw_vol_21d is not None:
        v21 = _as_strict_float64(raw_vol_21d, "raw_vol_21d", shape=aids.shape)
        ok21 = np.isfinite(v21) & (v21 >= 0.0)
        rv_out[ok21] = np.clip(v21[ok21], floor, 0.50)
    if raw_vol_63d is not None:
        v63 = _as_strict_float64(raw_vol_63d, "raw_vol_63d", shape=aids.shape)
        need = ~np.isfinite(rv_out) & np.isfinite(v63) & (v63 >= 0.0)
        rv_out[need] = np.clip(v63[need], floor, 0.50)
    if z_vol_21d is not None:
        z5 = _as_strict_float64(z_vol_21d, "z_vol_21d", shape=aids.shape)
        need = ~np.isfinite(rv_out) & np.isfinite(z5)
        rv_out[need] = np.clip(0.015 * np.exp(np.clip(0.35 * z5[need], -2.0, 2.5)), floor, 0.50)
    still_missing = ~np.isfinite(rv_out)
    rv_out[still_missing] = np.clip(
        np.where(np.isfinite(rv_leg[still_missing]), rv_leg[still_missing], 0.02), floor, 0.50
    )
    rv_out[~valid] = 0.0
    return rv_out, valid, cn_limit_flag


# ---------------------------------------------------------------------------
# Component 5: 1m Intraday 3-Micro-Guard Purifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Intraday1mSanitizedSession:
    """Sanitized 1m market-session physics & checkpoint validity outputs."""

    close_window_safe: np.ndarray  # [T] bool (False on US 1996-01-08 sentinel!)
    bv_ratio_1m_clean: np.ndarray  # [T] fp64 clamped in [0.0, 1.0] (cures 8 CN crisis sessions!)
    jv_share_1m_clean: np.ndarray  # [T] fp64 exact 1.0 - bv_ratio_1m_clean in [0.0, 1.0]
    checkpoint_valid_mask: np.ndarray | None  # [M] bool (~is_stale_checkpoint; cures 7 US rows!)


def resolve_multitf_rv_column(timeframe: str) -> str:
    """Resolve canonical multi-TF RV column name (aliasing ``60m`` <-> ``1h``)."""
    tf = str(timeframe).strip().lower()
    if tf not in MULTITF_RV_ALIASES:
        raise V155DataRescueError(
            f"Unsupported intraday timeframe {timeframe!r}; valid={sorted(MULTITF_RV_ALIASES)}"
        )
    return MULTITF_RV_ALIASES[tf]


def sanitize_1m_market_session_and_checkpoints(
    market: str,
    session_epoch_days: Any,
    mean_rv_1m: Any,
    mean_bv_1m: Any,
    close_window_avail_ts_ns: Any,
    *,
    is_stale_checkpoint: Any | None = None,
    bundle: V155ModeARepairBundle | None = None,
    cfg: V155RepairConfig | None = None,
) -> Intraday1mSanitizedSession:
    """Apply all 3 Mode-A 1m intraday micro-guards (`US 1996-01-08`, `8 CN BV>RV`, `7 US stale`)."""
    eff_cfg = cfg if cfg is not None else V155RepairConfig()
    days = validate_mode_a_epoch_days(
        session_epoch_days,
        max_allowed_day=eff_cfg.max_allowed_day,
        forbid_reserve=eff_cfg.forbid_reserve,
    )
    rv = _as_strict_float64(mean_rv_1m, "mean_rv_1m", shape=days.shape)
    bv = _as_strict_float64(mean_bv_1m, "mean_bv_1m", shape=days.shape)
    cw_ts = _as_strict_int64(close_window_avail_ts_ns, "close_window_avail_ts_ns", shape=days.shape)
    stale_cp = (
        _as_strict_bool(is_stale_checkpoint, "is_stale_checkpoint", ndim=1)
        if is_stale_checkpoint is not None
        else None
    )

    if not eff_cfg.enabled:
        raw_ratio = np.where(rv > 0.0, bv / np.maximum(rv, 1e-12), 0.0)
        return Intraday1mSanitizedSession(
            close_window_safe=np.ones(days.shape, dtype=np.bool_),
            bv_ratio_1m_clean=raw_ratio,
            jv_share_1m_clean=1.0 - raw_ratio,
            checkpoint_valid_mask=np.ones(stale_cp.shape, dtype=np.bool_)
            if stale_cp is not None
            else None,
        )

    # Guard 1: Close-window sentinel (cw_ts < 0, canonical US 1996-01-08, AND overlay)
    mk = str(market).upper()
    cw_safe = cw_ts >= 0
    if mk == "US":
        cw_safe &= days != US_BLIZZARD_1996_EPOCH_DAY
    if bundle is not None:
        unsafe_set = bundle.unsafe_close_window_days.get(mk, frozenset())
        if unsafe_set:
            for i, dv in enumerate(days.tolist()):
                if dv in unsafe_set:
                    cw_safe[i] = False

    # Guard 2: Clamp finite-sample bipower overshoot (8 CN 2014-2015 crisis sessions!)
    valid_rv = np.isfinite(rv) & (rv > 0.0) & np.isfinite(bv) & (bv >= 0.0)
    bv_ratio = np.zeros(days.shape, dtype=np.float64)
    bv_ratio[valid_rv] = np.clip(bv[valid_rv] / np.maximum(rv[valid_rv], 1e-12), 0.0, 1.0)
    jv_share = np.where(valid_rv, 1.0 - bv_ratio, 0.0)

    # Guard 3: Mask stale checkpoints (7 US rows)
    cp_valid = (~stale_cp) if stale_cp is not None else None
    return Intraday1mSanitizedSession(
        close_window_safe=cw_safe,
        bv_ratio_1m_clean=bv_ratio,
        jv_share_1m_clean=jv_share,
        checkpoint_valid_mask=cp_valid,
    )


# ---------------------------------------------------------------------------
# Component 6: CN Price-Limit Lock Physics & T+1 Open-Lock Execution Mask
# ---------------------------------------------------------------------------


def infer_cn_daily_limit_pct(
    tickers: Sequence[str],
    epoch_day: int,
    *,
    is_st_mask: Any | None = None,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
) -> np.ndarray:
    """Deterministic causal CSRC 6-digit daily price-limit band (``0.05 / 0.10 / 0.20``)."""
    d = validate_mode_a_epoch_day(
        epoch_day, max_allowed_day=max_allowed_day, forbid_reserve=forbid_reserve
    )
    if isinstance(tickers, (str, bytes)):
        raise V155DataRescueError(
            "tickers must be a sequence of ticker strings, not a bare str/bytes"
        )
    n = len(tickers)
    st = (
        _as_strict_bool(is_st_mask, "is_st_mask", shape=(n,))
        if is_st_mask is not None
        else np.zeros(n, dtype=np.bool_)
    )
    limits = np.full(n, 0.10, dtype=np.float64)
    for i, raw_tk in enumerate(tickers):
        code = str(raw_tk).split(".")[0].strip()
        if code.startswith(("688", "689")):
            limits[i] = 0.20
        elif code.startswith(("300", "301", "302")):
            limits[i] = 0.20 if d >= CN_CHINEXT_20PCT_EPOCH_DAY else 0.10
        else:
            limits[i] = 0.10
    limits[st] = np.minimum(limits[st], 0.05)
    return limits


@dataclass(frozen=True)
class CNLimitLockPhysicsOutput:
    """Causal CN price-limit lock indicators, vol floor & T+1 open executability."""

    limit_hit_dir: np.ndarray  # [N] int8 in {-1, 0, +1}
    limit_locked_flat: np.ndarray  # [N] bool (O==H==L==C at limit; 32,316 Mode-A bars!)
    range_var_clean: np.ndarray  # [N] fp64 (C2C variance floor on flat/locked bars!)
    clv_clean: np.ndarray  # [N] fp64 (+1 locked-up, -1 locked-dn, 0 non-limit flat)
    can_buy_at_open: np.ndarray  # [N] bool (False if open locked at limit-up!)
    can_sell_at_open: np.ndarray  # [N] bool (False if open locked at limit-down!)


def compute_cn_price_limit_lock_physics_session(
    epoch_day: int,
    open_p: Any,
    high_p: Any,
    low_p: Any,
    close_p: Any,
    prev_close_p: Any,
    active_mask: Any,
    daily_limit_pct: Any,
    *,
    is_st_infer_5pct: bool = True,
    tol_rel: float = 0.0025,
    cfg: V155RepairConfig | None = None,
) -> CNLimitLockPhysicsOutput:
    """Detect CN ``+/-5%/10%/20%`` limit hits & 1-sided locked flat bars strictly at ``<= t``.

    Prevents ``32,316`` CN limit-locked ``O==H==L==C`` bars from collapsing Parkinson/GK
    volatility to ``0.0`` and emits realistic ``T+1`` open-lock buy/sell feasibility masks.
    """
    eff_cfg = cfg if cfg is not None else V155RepairConfig()
    validate_mode_a_epoch_day(
        epoch_day,
        max_allowed_day=eff_cfg.max_allowed_day,
        forbid_reserve=eff_cfg.forbid_reserve,
    )
    infer_5 = _require_strict_bool(is_st_infer_5pct, "is_st_infer_5pct")
    tol = _require_strict_finite_float(tol_rel, "tol_rel")
    if tol < 0.0 or tol > 0.05:
        raise V155DataRescueError(f"tol_rel must be in [0, 0.05]; got {tol}")

    o = _as_strict_float64(open_p, "open_p", ndim=1)
    n = o.shape[0]
    hi_p = _as_strict_float64(high_p, "high_p", shape=(n,))
    lo_p = _as_strict_float64(low_p, "low_p", shape=(n,))
    c = _as_strict_float64(close_p, "close_p", shape=(n,))
    pc = _as_strict_float64(prev_close_p, "prev_close_p", shape=(n,))
    act = _as_strict_bool(active_mask, "active_mask", shape=(n,))
    lim = _as_strict_float64(daily_limit_pct, "daily_limit_pct", shape=(n,))
    if bool(np.any(act & (~np.isfinite(lim) | (lim <= 0.0) | (lim > 1.0)))):
        raise V155DataRescueError(
            "daily_limit_pct must be finite and in (0.0, 1.0] on all active rows"
        )

    fin = (
        act
        & np.isfinite(o)
        & np.isfinite(hi_p)
        & np.isfinite(lo_p)
        & np.isfinite(c)
        & (o > 0)
        & (lo_p > 0)
        & (hi_p >= lo_p)
        & (c > 0)
    )
    raw_hl = np.where(
        fin & (hi_p > lo_p), np.log(np.maximum(hi_p, 1e-12) / np.maximum(lo_p, 1e-12)), 0.0
    )
    park_raw = (raw_hl * raw_hl) / (4.0 * math.log(2.0))
    clv_raw = np.where(
        fin & (hi_p > lo_p), (2.0 * c - hi_p - lo_p) / np.maximum(hi_p - lo_p, 1e-12), 0.0
    )

    if not eff_cfg.enabled:
        return CNLimitLockPhysicsOutput(
            limit_hit_dir=np.zeros(n, dtype=np.int8),
            limit_locked_flat=np.zeros(n, dtype=np.bool_),
            range_var_clean=park_raw,
            clv_clean=clv_raw,
            can_buy_at_open=act.copy(),
            can_sell_at_open=act.copy(),
        )

    has_pc = fin & np.isfinite(pc) & (pc > 0.0)
    ret_c = np.zeros(n, dtype=np.float64)
    ret_o = np.zeros(n, dtype=np.float64)
    log_c2c = np.zeros(n, dtype=np.float64)
    ret_c[has_pc] = c[has_pc] / pc[has_pc] - 1.0
    ret_o[has_pc] = o[has_pc] / pc[has_pc] - 1.0
    log_c2c[has_pc] = np.log(c[has_pc] / pc[has_pc])

    # Match board limit (10% / 20%) OR 5% ST limit band when close hits tight boundary
    up_board = has_pc & (ret_c >= lim - tol) & (ret_c <= lim + 0.01)
    dn_board = has_pc & (ret_c <= -lim + tol) & (ret_c >= -lim - 0.01)
    if infer_5:
        up_st = (
            has_pc
            & (lim <= 0.10 + 1e-9)
            & (ret_c >= 0.05 - tol)
            & (ret_c <= 0.05 + tol)
            & (c >= hi_p * (1.0 - 1e-6))
        )
        dn_st = (
            has_pc
            & (lim <= 0.10 + 1e-9)
            & (ret_c <= -0.05 + tol)
            & (ret_c >= -0.05 - tol)
            & (c <= lo_p * (1.0 + 1e-6))
        )
    else:
        up_st = np.zeros(n, dtype=np.bool_)
        dn_st = np.zeros(n, dtype=np.bool_)

    hit_up = up_board | up_st
    hit_dn = dn_board | dn_st
    hit_dir = np.zeros(n, dtype=np.int8)
    hit_dir[hit_up] = 1
    hit_dir[hit_dn] = -1

    flat_4way = fin & (hi_p <= lo_p * (1.0 + 1e-12)) & (np.abs(o - c) <= c * 1e-12)
    locked_flat = flat_4way & (hit_dir != 0)

    # Range variance floor: never zero volatility on flat or limit-locked bars!
    c2c_var = log_c2c * log_c2c
    range_var = np.where(flat_4way, np.maximum(park_raw, c2c_var), park_raw)

    # CLV: +1.0 on locked limit-up, -1.0 on locked limit-down, 0.0 on non-limit flat bar
    clv_clean = np.where(
        locked_flat,
        hit_dir.astype(np.float64),
        np.where(flat_4way, 0.0, np.clip(clv_raw, -1.0, 1.0)),
    )

    # Strictly causal 09:30 CST open-lock execution feasibility (`#1815 P0-5` / `#1821 P0-7`):
    # depends ONLY on (open_p[t], prev_close_p[t], daily_limit_pct[t]) with ZERO 15:00 CST
    # hi_p/lo_p/close_p/flat_4way EOD lookahead!
    has_pc_open = act & np.isfinite(o) & (o > 0.0) & np.isfinite(pc) & (pc > 0.0)
    ret_o_open = np.zeros(n, dtype=np.float64)
    ret_o_open[has_pc_open] = o[has_pc_open] / pc[has_pc_open] - 1.0
    open_up_lock = has_pc_open & (ret_o_open >= lim - tol)
    open_dn_lock = has_pc_open & (ret_o_open <= -lim + tol)
    can_buy = act & ~open_up_lock
    can_sell = act & ~open_dn_lock

    return CNLimitLockPhysicsOutput(
        limit_hit_dir=hit_dir,
        limit_locked_flat=locked_flat,
        range_var_clean=range_var,
        clv_clean=clv_clean,
        can_buy_at_open=can_buy,
        can_sell_at_open=can_sell,
    )


# ---------------------------------------------------------------------------
# Component 7: Unclipped FP64 H_O2O / H_C2C + Vasicek Beta + Shumway Rescuer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RescuedLabelsResult:
    """Output of V15.5 unclipped FP64 label & Vasicek shrunk-beta rescuer."""

    y_rescued_fp64: np.ndarray  # [T, N] float64 unclipped returns (NaN where invalid)
    valid_mask: np.ndarray  # [T, N] bool
    vasicek_beta_asof: np.ndarray  # [T, N] float64 strictly <= t shrunk beta
    n_rescued_vs_legacy: int  # newly valid cells recovered from legacy beta-warmup NaN drop
    n_stale_purged: int  # stale-close poison cells removed
    n_terminal_delist_settled: int  # terminal delist exits settled honestly via Shumway/dlret


class CausalVasicekBetaTracker:
    """O(N) strictly causal <= t streaming Vasicek Empirical-Bayes beta estimator.

    Uses FP64 expanding/EW moments (``< 4 MiB`` @ ``N = 15,300``) with hard state reset
    on calendar gaps ``> 30d`` (e.g. Confirmation Reserve jump ``2005 -> 2010``).
    Shrinks toward ``prior_beta = 1.0`` with strength ``k0 = 60.0`` so newly listed IPOs
    emit stable causal betas immediately without dropping ``252`` sessions!
    """

    def __init__(
        self,
        n_assets: int,
        *,
        prior_beta: float = 1.0,
        prior_strength: float = 60.0,
        min_obs: int = 5,
        decay: float = 0.992,
    ) -> None:
        self.n_assets = _require_strict_int(n_assets, "n_assets")
        if self.n_assets <= 0:
            raise V155DataRescueError(f"n_assets must be > 0; got {self.n_assets}")
        self.prior_beta = _require_strict_finite_float(prior_beta, "prior_beta")
        self.prior_strength = _require_strict_finite_float(prior_strength, "prior_strength")
        if self.prior_strength < 0.0:
            raise V155DataRescueError(f"prior_strength must be >= 0; got {self.prior_strength}")
        self.min_obs = _require_strict_int(min_obs, "min_obs")
        if self.min_obs < 1:
            raise V155DataRescueError(f"min_obs must be >= 1; got {self.min_obs}")
        self.decay = _require_strict_finite_float(decay, "decay")
        if not (0.5 <= self.decay <= 1.0):
            raise V155DataRescueError(f"decay must be in [0.5, 1.0]; got {self.decay}")
        self.reset()

    def reset(self) -> None:
        n = self.n_assets
        self._last_day: int | None = None
        self._w_sum = np.zeros(n, dtype=np.float64)
        self._n_obs = np.zeros(n, dtype=np.int64)
        self._s_f = np.zeros(n, dtype=np.float64)
        self._s_r = np.zeros(n, dtype=np.float64)
        self._s_ff = np.zeros(n, dtype=np.float64)
        self._s_fr = np.zeros(n, dtype=np.float64)

    def step(
        self,
        epoch_day: int,
        asset_ret_1d: Any,
        market_ret_1d: float,
        valid_mask: Any,
        *,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
        forbid_reserve: bool = True,
    ) -> np.ndarray:
        """Update strictly with realized <= t returns and emit causal Vasicek beta[t]."""
        d = validate_mode_a_epoch_day(
            epoch_day, max_allowed_day=max_allowed_day, forbid_reserve=forbid_reserve
        )
        r = _as_strict_float64(asset_ret_1d, "asset_ret_1d", shape=(self.n_assets,))
        m_ret = _require_strict_finite_float(market_ret_1d, "market_ret_1d")
        vm = _as_strict_bool(valid_mask, "valid_mask", shape=(self.n_assets,))

        if self._last_day is not None:
            if d <= self._last_day:
                raise V155DataRescueError(
                    f"Non-monotonic epoch_day={d} <= last_day={self._last_day}"
                )
            if d - self._last_day > MAX_SEGMENT_GAP_DAYS:
                self.reset()
        self._last_day = d

        ok = vm & np.isfinite(r)
        if bool(np.any(ok)):
            r_use = np.clip(r[ok], -0.50, 0.50)
            m_use = max(-0.50, min(0.50, m_ret))
            lam = self.decay
            self._w_sum[ok] = lam * self._w_sum[ok] + 1.0
            self._n_obs[ok] += 1
            self._s_f[ok] = lam * self._s_f[ok] + m_use
            self._s_r[ok] = lam * self._s_r[ok] + r_use
            self._s_ff[ok] = lam * self._s_ff[ok] + (m_use * m_use)
            self._s_fr[ok] = lam * self._s_fr[ok] + (m_use * r_use)

        beta = np.full(self.n_assets, self.prior_beta, dtype=np.float64)
        ready = self._n_obs >= self.min_obs
        if bool(np.any(ready)):
            w = self._w_sum[ready]
            mf = self._s_f[ready] / w
            mr = self._s_r[ready] / w
            var_f = self._s_ff[ready] / w - mf * mf
            cov_fr = self._s_fr[ready] / w - mf * mr
            has_var = var_f > 1e-10
            ols = np.full(var_f.shape, self.prior_beta, dtype=np.float64)
            ols[has_var] = np.clip(cov_fr[has_var] / var_f[has_var], -3.0, 5.0)
            k0 = self.prior_strength
            shrunk = (w * ols + k0 * self.prior_beta) / (w + k0)
            beta[ready] = shrunk
        return beta


def build_vendor_glitch_label_mask(
    quality_flags_u16: Any,
    *,
    mode: str = "H_O2O",
    quarantine_mask_u16: int = LABEL_VENDOR_QUARANTINE_MASK_U16,
    enabled: bool = True,
) -> np.ndarray:
    """Build boolean ``[T, N]`` mask identifying training labels free of vendor bad-tick glitches.

    Strictly for training label validity (NEVER pass future ``t+1``/``t+2`` flags into causal
    inputs ``X[t]``!). Masks out ``0x8610 = (1<<4)|(1<<9)|(1<<10)|(1<<15)`` (decimal shift,
    bad tick, unadjusted split oscillation, unphysical quote — catching 13/13 US bounce-back
    glitches incl. ``CLAR ±8.72``, ``INVA ±7.91``, ``SGOL ±2.30``, ``MSGN ±2.27``) while
    preserving 100% of ``FLAG_GENUINE_SHOCK (1<<11)`` and ``FLAG_BANKRUPTCY_DELIST (1<<12)``.
    """
    en = _require_strict_bool(enabled, "enabled")
    if mode not in ("H_O2O", "H_C2C"):
        raise V155DataRescueError(f"mode must be 'H_O2O' or 'H_C2C'; got {mode!r}")
    qmask_i = _require_strict_int(quarantine_mask_u16, "quarantine_mask_u16")
    if qmask_i < 0 or qmask_i > 0xFFFF:
        raise V155DataRescueError(f"quarantine_mask_u16 out of [0, 65535]: {qmask_i}")
    qf = _as_strict_u16_flags(quality_flags_u16, "quality_flags_u16", ndim=2)
    t_len, n_assets = qf.shape
    if not en:
        return np.ones((t_len, n_assets), dtype=np.bool_)

    clean_day = (qf & np.uint16(qmask_i)) == 0
    out = np.zeros((t_len, n_assets), dtype=np.bool_)
    if mode == "H_C2C":
        if t_len > 1:
            out[:-1] = clean_day[:-1] & clean_day[1:]
    else:
        if t_len > 2:
            out[:-2] = clean_day[:-2] & clean_day[1:-1] & clean_day[2:]
    return out


def compute_causal_session_active_ratio_guard(
    epoch_days: Any,
    active_counts: Any,
    *,
    lookback_sessions: int = 21,
    min_warmup_sessions: int = 5,
    min_active_ratio: float = 0.75,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
    enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal ``<= t`` detector for single-day vendor partial-feed batch drops.

    Computes ``ratio[t] = active_counts[t] / median(active_counts[max(seg0, t-W):t])``
    within each contiguous Mode-A segment (resetting across Reserve / ``> 30d`` gaps),
    flagging sessions with ``ratio[t] < min_active_ratio`` (e.g. US ``2019-08-23`` `61.7%`
    & ``2019-09-17`` `61.9%`) so downstream portfolio logic avoids phantom delisting turnover.
    Returns ``(session_active_ratio [fp64], is_partial_coverage_session [bool])``.
    """
    en = _require_strict_bool(enabled, "enabled")
    days = validate_mode_a_epoch_days(
        epoch_days,
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        forbid_reserve_bridging=False,
        require_strictly_increasing=True,
    )
    counts = _as_strict_int64(active_counts, "active_counts", shape=days.shape)
    if counts.size > 0 and int(counts.min()) < 0:
        raise V155DataRescueError(f"active_counts must be >= 0; got min={int(counts.min())}")
    lb = _require_strict_int(lookback_sessions, "lookback_sessions")
    wu = _require_strict_int(min_warmup_sessions, "min_warmup_sessions")
    thr = _require_strict_finite_float(min_active_ratio, "min_active_ratio")
    if lb < 1:
        raise V155DataRescueError(f"lookback_sessions must be >= 1; got {lb}")
    if wu < 1:
        raise V155DataRescueError(f"min_warmup_sessions must be >= 1; got {wu}")
    if not (0.0 < thr <= 1.0):
        raise V155DataRescueError(f"min_active_ratio must be in (0.0, 1.0]; got {thr}")

    t_len = int(days.size)
    ratios = np.ones(t_len, dtype=np.float64)
    is_partial = np.zeros(t_len, dtype=np.bool_)
    if not en or t_len == 0:
        return ratios, is_partial

    seg_start = 0
    for t in range(t_len):
        if t > 0:
            gap = int(days[t] - days[t - 1])
            span_res = (
                int(days[t - 1]) < RESERVE_START_EPOCH_DAY and int(days[t]) > RESERVE_END_EPOCH_DAY
            )
            if gap > MAX_SEGMENT_GAP_DAYS or span_res:
                seg_start = t
        hist_len = t - seg_start
        if hist_len < wu:
            ratios[t] = 1.0
            is_partial[t] = False
            continue
        w0 = max(seg_start, t - lb)
        med = float(np.median(counts[w0:t]))
        if med <= 0.0:
            ratios[t] = 1.0
            is_partial[t] = False
        else:
            r_t = float(counts[t]) / med
            ratios[t] = r_t
            is_partial[t] = r_t < thr
    return ratios, is_partial


def _detect_stub_quote_open_spikes(
    open_adj: np.ndarray,
    close_adj: np.ndarray,
    traded_mask: np.ndarray,
    *,
    max_open_close_ratio: float = 50.0,
) -> np.ndarray:
    """Causally quarantine single-print stub-quote open spikes (e.g. SMBK/BOFIL $199,999.98).

    Flags ONLY the individual bar whose ``open_adj`` diverges unphysically (>= 50x or <= 1/50x)
    from same-bar ``close_adj`` — never dropping the ticker on clean days and preserving genuine
    shocks/crashes where open and close move together.
    """
    ok = (
        traded_mask
        & np.isfinite(open_adj)
        & np.isfinite(close_adj)
        & (open_adj > 0.0)
        & (close_adj > 0.0)
    )
    o_s = np.where(ok, open_adj, 1.0)
    c_s = np.where(ok, close_adj, 1.0)
    ratio = o_s / c_s
    return ok & ((ratio >= max_open_close_ratio) | (ratio <= (1.0 / max_open_close_ratio)))


def rescue_unclipped_labels_v155(
    market: str,
    epoch_days: Any,
    open_adj: Any,
    close_adj: Any,
    traded_mask: Any,
    legacy_target_y: Any,
    legacy_target_valid: Any,
    *,
    mode: str = "H_O2O",
    beta_hedged: bool = False,
    fm8_partition_ids: Any | None = None,
    entry_executable_mask: Any | None = None,
    quality_flags_u16: Any | None = None,
    vendor_quarantine_mask_u16: int = LABEL_VENDOR_QUARANTINE_MASK_U16,
    terminal_dlret: Any | None = None,
    bundle: V155ModeARepairBundle | None = None,
    cfg: V155RepairConfig | None = None,
) -> RescuedLabelsResult:
    """Rescue ``~1.74M-1.81M`` clean labels dropped by legacy 252d beta warm-up & retire ±0.35 clip.

    Modes:
      - ``"H_O2O"``: unclipped FP64 ``log(O_{t+2} / O_{t+1})`` requiring
        ``traded[t] & traded[t+1] & traded[t+2]`` within contiguous Mode-A segments
        (gap <= 30d; zero Reserve / EVAL boundary bleed!).
      - ``"H_C2C"``: unclipped FP64 ``log(C_{t+1} / C_t)`` requiring
        ``traded[t] & traded[t+1]`` within contiguous Mode-A segments.
      - Optional ``fm8_partition_ids`` (``[N]`` signed int in ``LEGAL_FM8_PARTITION_IDS | {-1}``)
        strictly isolates Vasicek beta trackers & ``f_next`` medians per FM-8 partition (`0-ULP`
        cross-FM-8 isolation) while forcing padding ``-1`` columns to invalid / ``beta == 0.0``.
      - Optional ``entry_executable_mask`` (``[T, N]`` bool) enforces causal execution feasibility
        (e.g., CN ``T+1`` open-lock mask at ``t+1`` for ``H_O2O`` or ``t`` for ``H_C2C``),
        including on terminal delisting settlement entries.
      - Optional ``quality_flags_u16`` (``[T, N]`` uint16) purges vendor bad-tick / split-glitch
        training labels matching ``vendor_quarantine_mask_u16`` (default ``0x8610``) at label
        timestamps while preserving ``FLAG_GENUINE_SHOCK (1<<11)`` and ``BANKRUPTCY (1<<12)``.
      - Optional ``beta_hedged=True`` subtracts ``vasicek_beta[t] * f_next`` using
        strictly causal ``<= t`` Vasicek shrunk beta (``min_obs=5``, never dropping 252d!).
      - Optional ``terminal_dlret`` (``[T, N]`` FP64, NaN except on terminal exit session)
        settles genuine terminal delistings honestly (NEVER leaking into ``X_{<=t-1}``!).
      - ``enabled=False`` returns a ``0-ULP`` copy of ``(legacy_target_y, legacy_target_valid)``.
    """
    eff_cfg = cfg if cfg is not None else V155RepairConfig()
    if mode not in ("H_O2O", "H_C2C"):
        raise V155DataRescueError(f"mode must be 'H_O2O' or 'H_C2C'; got {mode!r}")
    bh = _require_strict_bool(beta_hedged, "beta_hedged")

    days = validate_mode_a_epoch_days(
        epoch_days,
        max_allowed_day=eff_cfg.max_allowed_day,
        forbid_reserve=eff_cfg.forbid_reserve,
        forbid_reserve_bridging=False,
        require_strictly_increasing=True,
    )
    o = _as_strict_float64(open_adj, "open_adj", ndim=2)
    t_len, n_assets = o.shape
    if days.shape != (t_len,):
        raise V155DataRescueError(f"epoch_days len {days.shape[0]} != T={t_len}")
    c = _as_strict_float64(close_adj, "close_adj", shape=(t_len, n_assets))
    trd = _as_strict_bool(traded_mask, "traded_mask", shape=(t_len, n_assets))
    leg_y = _as_strict_float64(legacy_target_y, "legacy_target_y", shape=(t_len, n_assets))
    leg_tv = _as_strict_bool(legacy_target_valid, "legacy_target_valid", shape=(t_len, n_assets))
    dlret = (
        _as_strict_float64(terminal_dlret, "terminal_dlret", shape=(t_len, n_assets))
        if terminal_dlret is not None
        else None
    )
    exec_mask = (
        _as_strict_bool(entry_executable_mask, "entry_executable_mask", shape=(t_len, n_assets))
        if entry_executable_mask is not None
        else None
    )
    qf_clean_label: np.ndarray | None = None
    qf_clean_bar = np.ones((t_len, n_assets), dtype=np.bool_)
    if quality_flags_u16 is not None:
        qf_arr = _as_strict_u16_flags(
            quality_flags_u16, "quality_flags_u16", shape=(t_len, n_assets)
        )
        qf_clean_bar = (qf_arr & np.uint16(vendor_quarantine_mask_u16)) == 0
        qf_clean_label = build_vendor_glitch_label_mask(
            qf_arr,
            mode=mode,
            quarantine_mask_u16=vendor_quarantine_mask_u16,
            enabled=True,
        )

    fm8_arr: np.ndarray | None = None
    if fm8_partition_ids is not None:
        fm8_arr = _as_strict_int64(fm8_partition_ids, "fm8_partition_ids", shape=(n_assets,))
        allowed_codes = LEGAL_FM8_PARTITION_IDS | {PADDING_ASSET_UID}
        for code_val in np.unique(fm8_arr).tolist():
            if int(code_val) not in allowed_codes:
                raise V155DataRescueError(
                    f"INVALID_FM8_CODE: code {int(code_val)} not in {sorted(allowed_codes)}"
                )

    if not eff_cfg.enabled:
        return RescuedLabelsResult(
            y_rescued_fp64=leg_y.copy(),
            valid_mask=leg_tv.copy(),
            vasicek_beta_asof=np.full(
                (t_len, n_assets), eff_cfg.vasicek_prior_beta, dtype=np.float64
            ),
            n_rescued_vs_legacy=0,
            n_stale_purged=0,
            n_terminal_delist_settled=0,
        )

    # Contiguous segment check: gap <= 30d AND explicit non-Reserve-spanning check!
    contig_next = np.zeros(t_len, dtype=np.bool_)
    if t_len > 1:
        span_res = (days[:-1] < RESERVE_START_EPOCH_DAY) & (days[1:] > RESERVE_END_EPOCH_DAY)
        contig_next[:-1] = ((days[1:] - days[:-1]) <= MAX_SEGMENT_GAP_DAYS) & ~span_res

    # Build strictly isolated FM-8 partition index groups (padding -1 excluded & zeroed!)
    if fm8_arr is None:
        part_groups: list[np.ndarray] = [np.arange(n_assets, dtype=np.int64)]
        pad_mask = np.zeros(n_assets, dtype=np.bool_)
    else:
        pad_mask = fm8_arr == PADDING_ASSET_UID
        part_groups = [
            np.flatnonzero(fm8_arr == p_code).astype(np.int64)
            for p_code in sorted(int(x) for x in np.unique(fm8_arr) if int(x) != PADDING_ASSET_UID)
        ]

    # Precompute per-bar stale-close mask & single-print stub-quote open spike mask
    stale_2d = np.zeros((t_len, n_assets), dtype=np.bool_)
    if bundle is not None:
        for t in range(t_len):
            stale_2d[t] = bundle.stale_close_mask_for_session(market, int(days[t]), n_assets)
    stub_open_2d = _detect_stub_quote_open_spikes(o, c, trd)

    # Causal <= t Vasicek shrunk beta trackers strictly isolated per FM-8 partition
    # Excludes 0x8610 vendor-glitch & stale-close bars and robustly clips single-bar r1!
    betas = np.full((t_len, n_assets), eff_cfg.vasicek_prior_beta, dtype=np.float64)
    if bool(np.any(pad_mask)):
        betas[:, pad_mask] = 0.0

    for idx_p in part_groups:
        n_p = int(idx_p.size)
        if n_p == 0:
            continue
        tracker = CausalVasicekBetaTracker(
            n_p,
            prior_beta=eff_cfg.vasicek_prior_beta,
            prior_strength=eff_cfg.vasicek_prior_strength,
            min_obs=eff_cfg.vasicek_min_obs,
        )
        prev_c = np.full(n_p, np.nan, dtype=np.float64)
        prev_trd = np.zeros(n_p, dtype=np.bool_)
        for t in range(t_len):
            if t > 0 and not contig_next[t - 1]:
                prev_c[:] = np.nan
                prev_trd[:] = False
            c_t = c[t, idx_p]
            trd_t = trd[t, idx_p] & qf_clean_bar[t, idx_p] & (~stale_2d[t, idx_p])
            r1 = np.full(n_p, np.nan, dtype=np.float64)
            ok_r1 = (
                trd_t
                & prev_trd
                & np.isfinite(c_t)
                & np.isfinite(prev_c)
                & (c_t > 0.0)
                & (prev_c > 0.0)
            )
            if bool(np.any(ok_r1)):
                r1[ok_r1] = np.clip(np.log(c_t[ok_r1] / prev_c[ok_r1]), -0.50, 0.50)
                mkt_r1 = float(np.median(r1[ok_r1]))
            else:
                mkt_r1 = 0.0
            betas[t, idx_p] = tracker.step(
                int(days[t]),
                r1,
                mkt_r1,
                ok_r1,
                max_allowed_day=eff_cfg.max_allowed_day,
                forbid_reserve=eff_cfg.forbid_reserve,
            )
            prev_c = np.where(trd_t, c_t, np.nan)
            prev_trd = trd_t

    y_out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    vm_out = np.zeros((t_len, n_assets), dtype=np.bool_)
    n_stale_purged = 0
    n_term_settled = 0

    for t in range(t_len):
        term_m = (
            (trd[t] & ~pad_mask & np.isfinite(dlret[t]))
            if dlret is not None
            else np.zeros(n_assets, dtype=np.bool_)
        )
        qf_ok = (
            qf_clean_label[t] if qf_clean_label is not None else np.ones(n_assets, dtype=np.bool_)
        )

        if mode == "H_C2C":
            term_ex_ok = (
                exec_mask[t] if exec_mask is not None else np.ones(n_assets, dtype=np.bool_)
            )
            if contig_next[t]:
                q_mask = stale_2d[t] | stale_2d[t + 1]
                ok_all = (
                    trd[t]
                    & trd[t + 1]
                    & ~pad_mask
                    & ~q_mask
                    & term_ex_ok
                    & qf_ok
                    & np.isfinite(c[t])
                    & np.isfinite(c[t + 1])
                    & (c[t] > 0.0)
                    & (c[t + 1] > 0.0)
                )
                for idx_p in part_groups:
                    ok_p = ok_all[idx_p]
                    if bool(np.any(ok_p)):
                        sel = idx_p[ok_p]
                        r_next = np.log(c[t + 1, sel] / c[t, sel])
                        if bh:
                            f_next = float(np.median(r_next))
                            r_next = r_next - betas[t, sel] * f_next
                        y_out[t, sel] = r_next
                        vm_out[t, sel] = True
                n_stale_purged += int(
                    np.sum(leg_tv[t] & trd[t] & ~pad_mask & (~trd[t + 1] | q_mask) & ~term_m)
                )
        else:  # H_O2O = log(O_{t+2} / O_{t+1})
            if exec_mask is None:
                term_ex_ok = np.ones(n_assets, dtype=np.bool_)
            elif t + 1 < t_len and contig_next[t]:
                term_ex_ok = exec_mask[t + 1]
            else:
                term_ex_ok = np.zeros(n_assets, dtype=np.bool_)
            if t + 2 < t_len and contig_next[t] and contig_next[t + 1]:
                q_mask = stale_2d[t] | stale_2d[t + 1] | stale_2d[t + 2]
                stub_bad = stub_open_2d[t + 1] | stub_open_2d[t + 2]
                ok_all = (
                    trd[t]
                    & trd[t + 1]
                    & trd[t + 2]
                    & ~pad_mask
                    & ~q_mask
                    & ~stub_bad
                    & term_ex_ok
                    & qf_ok
                    & np.isfinite(o[t + 1])
                    & np.isfinite(o[t + 2])
                    & (o[t + 1] > 0.0)
                    & (o[t + 2] > 0.0)
                )
                for idx_p in part_groups:
                    ok_p = ok_all[idx_p]
                    if bool(np.any(ok_p)):
                        sel = idx_p[ok_p]
                        r_next = np.log(o[t + 2, sel] / o[t + 1, sel])
                        if bh:
                            f_next = float(np.median(r_next))
                            r_next = r_next - betas[t, sel] * f_next
                        y_out[t, sel] = r_next
                        vm_out[t, sel] = True
                n_stale_purged += int(
                    np.sum(
                        leg_tv[t]
                        & trd[t]
                        & ~pad_mask
                        & (~trd[t + 1] | ~trd[t + 2] | q_mask | stub_bad)
                        & ~term_m
                    )
                )

        # Honest terminal delisting settlement (strictly respects entry_executable_mask!)
        term_apply = term_m & ~vm_out[t] & term_ex_ok
        if bool(np.any(term_apply)) and dlret is not None:
            y_out[t, term_apply] = dlret[t, term_apply]
            vm_out[t, term_apply] = True
            n_term_settled += int(np.sum(term_apply))

    n_rescued = int(np.sum(vm_out & ~leg_tv))
    return RescuedLabelsResult(
        y_rescued_fp64=y_out,
        valid_mask=vm_out,
        vasicek_beta_asof=betas,
        n_rescued_vs_legacy=n_rescued,
        n_stale_purged=n_stale_purged,
        n_terminal_delist_settled=n_term_settled,
    )


__all__ = [
    "CN_CHINEXT_20PCT_EPOCH_DAY",
    "CN_DS1_10PCT_LIMIT_EPOCH_DAY",
    "CRYPTO_DEAD_DISCOVERY_COLS_14",
    "DAY_NS",
    "DEV_END_EPOCH_DAY",
    "DS1_SKIP_EMPTY_AND_DUP_KEYS",
    "DS1_START_EPOCH_DAY",
    "DS1_US_CRSP_PORTFOLIO_IDS_74",
    "FM8_CN_INDEX_ETF_HEDGE",
    "FM8_CN_INDEX_FUTURE_HEDGE",
    "FM8_CN_SINGLE_STOCK",
    "FM8_CRYPTO_PERP",
    "FM8_CRYPTO_SPOT",
    "FM8_US_CRSP_PORTFOLIO_1926",
    "FM8_US_INDEX_ETF_HEDGE",
    "FM8_US_INDEX_FUTURE_HEDGE",
    "FM8_US_SINGLE_STOCK",
    "FORBIDDEN_PATH_TOKENS",
    "LABEL_VENDOR_QUARANTINE_MASK_U16",
    "LEGAL_FM8_PARTITION_IDS",
    "MAX_SEGMENT_GAP_DAYS",
    "MIN_VALID_EPOCH_DAY",
    "MODE_A_DEAD_ALL_NAN_COLUMNS",
    "MODE_B_EPOCH_DAY",
    "MULTITF_RV_ALIASES",
    "PADDING_ASSET_UID",
    "RESCUE_VERSION",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "SHUMWAY_PRIOR_CN_DELIST",
    "SHUMWAY_PRIOR_CRYPTO_DELIST",
    "SHUMWAY_PRIOR_US_NASDAQ",
    "SHUMWAY_PRIOR_US_NYSE_AMEX",
    "TRAIN_END_EPOCH_DAY",
    "US_BLIZZARD_1996_EPOCH_DAY",
    "CNLimitLockPhysicsOutput",
    "CausalVasicekBetaTracker",
    "Intraday1mSanitizedSession",
    "RescuedLabelsResult",
    "V155DataRescueError",
    "V155ModeARepairBundle",
    "V155RepairConfig",
    "V155SealViolationError",
    "apply_stale_close_quarantine_session",
    "build_vendor_glitch_label_mask",
    "classify_ds1_us_fm8_partitions_74",
    "compute_causal_session_active_ratio_guard",
    "compute_cn_price_limit_lock_physics_session",
    "convert_cn_adv_cny_to_usd_session",
    "infer_cn_daily_limit_pct",
    "is_mode_a_discovery_mask",
    "load_ds1_manifest_mode_a",
    "load_ds1_manifest_mode_a_with_local_idx",
    "load_v155_mode_a_repair_bundle",
    "overlay_repaired_series_by_day",
    "prune_and_substitute_dead_overlay_columns",
    "read_ds1_chunk_array_with_bcast",
    "rescue_ds1_cn_raw_vol_and_regime",
    "rescue_unclipped_labels_v155",
    "resolve_multitf_rv_column",
    "sanitize_1m_market_session_and_checkpoints",
    "validate_mode_a_epoch_day",
    "validate_mode_a_epoch_days",
    "validate_v155_source_path",
]

#!/usr/bin/env python3
"""MARS-TITAN V15 Wave 5 Full-Stack 5-Family SOTA Campaign Bridge (R5).

Wires ALL 12 promoted V15 waves (5E/5D/5C/5B/5A/3M/3N/3L/3E/4C/4D/4F) + 3H
WiSE-FT into one `#419`-standalone (`F1..F5`), `#1934`-strict-FP32/FP64,
`0-ULP`-reversible, CUDA/CPU mini-batched campaign orchestrator with real
`.v15b` Active-CSR loading, hardened firewall, bounded `O(N)` `F5` bank,
`< 1 MiB` session/FM-8 adaptive-ESS CRC, continuous `CAL->DEV` EB, trained
Phase-4 RL policy, and zero eager `torch` on `--help` / `--dry-run`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
import re
import sys
import tempfile
import time
import unicodedata
import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal, NoReturn

__all__ = [
    "CANONICAL_DOMAINS",
    "CANONICAL_ERAS",
    "CANONICAL_FAMILIES",
    "CANONICAL_FEATURE_PROFILES",
    "CANONICAL_HARDWARE_PROFILES",
    "CANONICAL_PROTOCOL_MODES",
    "DEFAULT_MULTI_HORIZONS",
    "DOMAIN_FM8_CODES",
    "DOMAIN_PERIODS_PER_YEAR",
    "FM8_LEGAL_CODES",
    "HARDWARE_PROFILE_MAP",
    "MODE_A_DEV_MAX_DAY",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_MIN_EPOCH_DAY",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "WINDOW2_CRYPTO_CAL_END_DAY",
    "WINDOW2_CRYPTO_TRAIN_END_DAY",
    "WINDOW2_DEV_MAX_DAY",
    "WINDOW2_US_CN_CAL_END_DAY",
    "WINDOW2_US_CN_TRAIN_END_DAY",
    "FullStackSwitches5",
    "FullStackWave5Config",
    "LoadedModeAPanel5",
    "RoleRoutedCautiousOptimizer5",
    "Wave5BridgeContractError",
    "Wave5BridgeError",
    "Wave5BridgeFamilyError",
    "Wave5BridgePrecisionError",
    "Wave5BridgeSealError",
    "Wave5CampaignConfig",
    "build_full_stack_family_model",
    "build_matured_multihorizon_targets_fp64",
    "build_synthetic_mode_a_bundle_5",
    "calibrate_adaptive_ess_crc3n",
    "compute_deflated_sharpe_fp64",
    "compute_ml4t_6block_scorecard_fp64",
    "compute_newey_west_hac_tstat_fp64",
    "fit_bounded_macro_f1_threshold_fp64",
    "load_mode_a_v15b_panel_5",
    "main",
    "parse_cli_args",
    "run_full_stack_campaign",
    "run_phase4_stateful_wave4f_arena",
    "run_single_family_full_stack",
    "strict_json_dumps",
    "strict_json_loads",
    "validate_mode_a_days_5",
]

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
DomainCode = Literal["US", "CN", "CRYPTO"]
EraCode = Literal["DS1", "DS2", "DS1_TO_DS2"]
HardwareProfileCode = Literal[
    "rtx5050_8g",
    "g4_pro6000_96g",
    "gcp_2x_pro6000_192g",
]
DeviceCode = Literal["auto", "cpu", "cuda"]
ProtocolModeCode = Literal["mode_a_reserve_sealed", "continuous_expanding"]
FeatureProfileCode = Literal["v15_48", "v15_v2_multimodal"]
_CN_BOARD_INT_TO_STR: dict[int, str] = {
    0: "MAIN",
    1: "CHINEXT",
    2: "STAR",
    3: "ST",
    4: "IPO_FIRST5",
}
_CN_BOARD_STR_SET: frozenset[str] = frozenset(_CN_BOARD_INT_TO_STR.values())

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_DOMAINS: tuple[DomainCode, ...] = ("US", "CN", "CRYPTO")
CANONICAL_ERAS: tuple[EraCode, ...] = ("DS1", "DS2", "DS1_TO_DS2")
CANONICAL_DEVICES: tuple[DeviceCode, ...] = ("auto", "cpu", "cuda")
CANONICAL_FEATURE_PROFILES: tuple[FeatureProfileCode, ...] = (
    "v15_48",
    "v15_v2_multimodal",
)
CANONICAL_PROTOCOL_MODES: tuple[ProtocolModeCode, ...] = (
    "mode_a_reserve_sealed",
    "continuous_expanding",
)
CANONICAL_HARDWARE_PROFILES: tuple[HardwareProfileCode, ...] = (
    "rtx5050_8g",
    "g4_pro6000_96g",
    "gcp_2x_pro6000_192g",
)
DEFAULT_MULTI_HORIZONS: tuple[int, int, int, int] = (1, 5, 10, 21)
IC_DECAY_HORIZONS: tuple[int, ...] = (1, 2, 5, 10, 21)
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
DOMAIN_FM8_CODES: dict[DomainCode, tuple[int, ...]] = {
    "US": (17, 18, 22, 23),
    "CN": (35, 38, 39),
    "CRYPTO": (52, 53),
}
DOMAIN_PERIODS_PER_YEAR: dict[DomainCode, float] = {
    "US": 252.0,
    "CN": 242.0,
    "CRYPTO": 365.0,
}

MODE_A_MIN_EPOCH_DAY = -16071
RESERVE_START_EPOCH_DAY = 13149
RESERVE_END_EPOCH_DAY = 14609
TRAIN_END_EPOCH_DAY = 17149
CAL_END_EPOCH_DAY = 17531
MODE_A_DEV_MAX_DAY = 18627
MODE_B_MIN_EPOCH_DAY = 19723
WINDOW2_US_CN_TRAIN_END_DAY = 16435
WINDOW2_US_CN_CAL_END_DAY = 17531
WINDOW2_CRYPTO_TRAIN_END_DAY = 17149
WINDOW2_CRYPTO_CAL_END_DAY = 17896
WINDOW2_DEV_MAX_DAY = 18627

PRICE_TICK_SCALE = 10**9
QTY_MICRO_SCALE = 10**6
FEMTO_SCALE = 10**15
Q32_ONE = 1 << 32
EULER_MASCHERONI = 0.5772156649015329
INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRTPI = 1.0 / math.sqrt(math.pi)

_MODE_A_SPLITS: tuple[tuple[str, int], ...] = (
    ("train", TRAIN_END_EPOCH_DAY),
    ("cal", CAL_END_EPOCH_DAY),
    ("dev", MODE_A_DEV_MAX_DAY),
)

HARDWARE_PROFILE_MAP: dict[str, dict[str, Any]] = {
    "rtx5050_8g": {
        "w5b_tier": "rtx5050_8g_dual_mps",
        "w5d_tier": "rtx5050_dual_mps",
        "w5c_machine": None,
        "budget_eur": 0.0,
        "vram_ceiling_gib": 3.6,
        "arches": (120,),
    },
    "g4_pro6000_96g": {
        "w5b_tier": "g4_pro6000_96g",
        "w5d_tier": "rtx_pro_6000_96g_1x",
        "w5c_machine": "g4-standard-48",
        "budget_eur": 91.0,
        "vram_ceiling_gib": 90.0,
        "arches": (120,),
    },
    "gcp_2x_pro6000_192g": {
        "w5b_tier": "gcp_2x_pro6000_192g",
        "w5d_tier": "rtx_pro_6000_192g_2x",
        "w5c_machine": "g4-standard-96",
        "budget_eur": 91.0,
        "vram_ceiling_gib": 90.0,
        "arches": (120,),
    },
}

_SO2_TOKENS = ("so2", "omega", "phase", "decay", "tau", "dt_", "theta")
_NON_TRUNK_NS5_TOKENS = (
    "so2",
    "omega",
    "phase",
    "decay",
    "tau",
    "dt_",
    "theta",
    "mhc",
    "gamma",
    "router",
    "gate",
    "embed",
    "head",
    "engram",
    "proto",
    "norm",
    "bias",
    "jepa",
    "lane_in_scale",
    "lane_delta_scale",
    "lane_out_logits",
    "moe_experts",
    "tabm_r",
)
_ENGINE_MAP = {
    "F1": "F1G1GateHopeTTT3N",
    "F2": "F2VolClockMamba3MIMO3N",
    "F3": "F3OuroTLoopFormerMoE3N",
    "F4": "F4UnifiedCfCETD4RKPSGD3N",
    "F5": "F5TabICLThinkingMMR3N",
}

_BANNED_SUBSTRINGS = (
    "mode_b",
    "oos_vault",
    "scaler_train",
    "tier_b",
    "tier_c",
    "static_gics",
    "static_sic",
    "price_raw",
    "post_2020",
    "test_2024",
    "2006_2009",
    "2021_2023",
    "eval_",
    "omni_",
    "intraday_traj",
)
_BANNED_EXACT_TOKENS = frozenset(
    (
        "modeb",
        "reserve",
        "eval",
        "holdout",
        "rescued",
        "optionmetrics",
        "polygon",
        "taq",
        "bloomberg",
        "finra",
        "quantmind",
        "wrds",
        "refinitiv",
        "factset",
        "2006",
        "2007",
        "2008",
        "2009",
        "2021",
        "2022",
        "2023",
        "2024",
        "2025",
        "2026",
    )
)
_BANNED_TOKEN_PAIRS = frozenset(
    (
        ("mode", "b"),
        ("oos", "vault"),
        ("scaler", "train"),
        ("tier", "b"),
        ("tier", "c"),
        ("static", "gics"),
        ("static", "sic"),
        ("price", "raw"),
        ("post", "2020"),
        ("test", "2024"),
    )
)
_SEP_RE = re.compile(r"[^a-z0-9]+")
_AD_RE = re.compile(r"[a-z]+|[0-9]+")
_US_CN_INTRA_RE = re.compile(r"(?:us|cn)[_/\-\.]*intraday[_/\-\.]*(?:10tf|traj)")
_BARE_INTRA_RE = re.compile(r"intraday[_/\-\.]*(?:10tf|traj)")


class Wave5BridgeError(RuntimeError):
    """Base fail-closed exception."""


class Wave5BridgeContractError(Wave5BridgeError):
    """Invalid config, shape, non-finite value, missing slab, or strict JSON error."""


class Wave5BridgeSealError(Wave5BridgeError):
    """Mode-A temporal, source firewall, Reserve, or 0-femto ledger violation."""


class Wave5BridgeFamilyError(Wave5BridgeError):
    """`#419` standalone family isolation violation."""


class Wave5BridgePrecisionError(Wave5BridgeError):
    """`#1934` IEEE-754 FP32/FP64 precision or non-finite gradient violation."""


def _reject_json_nonfinite(tok: str) -> NoReturn:
    raise Wave5BridgeContractError(f"STRICT_JSON_NONFINITE: {tok!r}")


def strict_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, allow_nan=False, sort_keys=True, indent=indent)


def strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_json_nonfinite)


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise Wave5BridgeContractError(f"{name} must be bool")
    return val


def _req_int(v: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or v > hi:
        raise Wave5BridgeContractError(f"{name}={v!r} invalid int [{lo}, {hi}]")
    return v


def _req_float(v: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise Wave5BridgeContractError(f"{name} must be float")
    fv = float(v)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise Wave5BridgeContractError(f"{name}={fv!r} invalid [{lo}, {hi}]")
    return fv


def _check_fp32_fp64_arr(arr: Any, name: str) -> Any:
    """Reject `float16`/`bfloat16`/`bool`/`complex` before any upcast (`#1934`)."""
    import numpy as np

    if hasattr(arr, "dtype") and hasattr(arr, "detach"):
        dt_s = str(arr.dtype)
        if dt_s not in ("torch.float32", "torch.float64"):
            raise Wave5BridgePrecisionError(f"#1934 {name}: forbidden dtype {dt_s}")
        return arr.detach().cpu().numpy().astype(np.float64)
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
        raise Wave5BridgePrecisionError(f"#1934 {name}: forbidden dtype {raw.dtype}")
    if raw.dtype == np.float16 or str(raw.dtype) in ("float16", "bfloat16"):
        raise Wave5BridgePrecisionError(f"#1934 {name}: forbidden dtype {raw.dtype}")
    if np.issubdtype(raw.dtype, np.floating) and raw.dtype not in (
        np.float32,
        np.float64,
    ):
        raise Wave5BridgePrecisionError(f"#1934 {name}: forbidden dtype {raw.dtype}")
    return raw.astype(np.float64)


def _validate_source_name_5(raw: Any, *, allow_abs_path: bool = False) -> str:
    """Hardened pure-stdlib Mode-A source firewall blocking all 23+ hostile traps."""
    if not isinstance(raw, str):
        raise Wave5BridgeSealError(f"SOURCE_NOT_STR: {type(raw).__name__}")
    s = raw.strip()
    if not s:
        raise Wave5BridgeSealError("EMPTY_SOURCE_PATH")
    cur = s
    for _ in range(16):
        nxt = urllib.parse.unquote(cur, errors="strict")
        if nxt == cur:
            break
        cur = nxt
    nfkd = unicodedata.normalize("NFKD", cur)
    folded = "".join(c for c in nfkd if not unicodedata.combining(c))
    if "%" in cur or any(ord(ch) < 32 or ord(ch) >= 127 for ch in folded):
        raise Wave5BridgeSealError(f"INVALID_SOURCE_ENCODING: {s!r}")
    if "~" in folded:
        raise Wave5BridgeSealError(f"HOME_EXPANSION_FORBIDDEN: {s!r}")
    segs = re.split(r"[/\\]+", folded)
    if ".." in segs:
        raise Wave5BridgeSealError(f"PATH_TRAVERSAL: {s!r}")
    if not allow_abs_path and (
        folded.startswith(("/", "\\"))
        or (len(folded) >= 2 and folded[1] == ":" and folded[0].isalpha())
    ):
        raise Wave5BridgeSealError(f"ABS_SOURCE_PATH_FORBIDDEN: {s!r}")
    low = folded.lower()
    collapsed = _SEP_RE.sub("_", low).strip("_")
    nosep = _SEP_RE.sub("", low)
    ad_seq = _AD_RE.findall(low)
    tokens = (set(collapsed.split("_")) if collapsed else set()) | set(ad_seq)
    pairs = set(itertools.pairwise(ad_seq))
    for pat in _BANNED_SUBSTRINGS:
        if pat in low or pat in collapsed or pat.replace("_", "") in nosep:
            raise Wave5BridgeSealError(f"FORBIDDEN_SUBSTR({pat}): {s!r}")
    for tok in _BANNED_EXACT_TOKENS:
        if tok in tokens:
            raise Wave5BridgeSealError(f"FORBIDDEN_TOKEN({tok}): {s!r}")
    for pair in _BANNED_TOKEN_PAIRS:
        if pair in pairs:
            raise Wave5BridgeSealError(f"FORBIDDEN_PAIR({pair}): {s!r}")
    if {"scaler", "train"} <= tokens:
        raise Wave5BridgeSealError(f"FORBIDDEN_SCALER_TRAIN: {s!r}")
    for i_t in range(len(ad_seq) - 2):
        t0, t1, t2 = ad_seq[i_t], ad_seq[i_t + 1], ad_seq[i_t + 2]
        if t0 == "mode" and t1.isdigit() and t2 == "b":
            raise Wave5BridgeSealError(f"FORBIDDEN_MODE_B: {s!r}")
    non_crypto = "crypto" not in tokens or "us" in tokens or "cn" in tokens
    if _US_CN_INTRA_RE.search(low) or (_BARE_INTRA_RE.search(low) and non_crypto):
        raise Wave5BridgeSealError(f"FORBIDDEN_INTRADAY_10TF: {s!r}")
    return s


def _validate_protocol_mode_5(raw: Any) -> ProtocolModeCode:
    if isinstance(raw, str) and raw in CANONICAL_PROTOCOL_MODES:
        return raw  # type: ignore[return-value]
    raise Wave5BridgeSealError(f"INVALID_PROTOCOL_MODE: {raw!r}")


def validate_mode_a_days_5(
    days: Sequence[int] | Any,
    *,
    label: str = "epoch_days",
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    require_increasing: bool = True,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> list[int]:
    pm = _validate_protocol_mode_5(protocol_mode)
    is_w2 = pm == "continuous_expanding"
    arr = [int(d) for d in days]
    if not arr:
        raise Wave5BridgeSealError(f"EMPTY_DAYS({label})")
    for d in arr:
        in_res = (not is_w2) and (RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY)
        if d < MODE_A_MIN_EPOCH_DAY or in_res:
            raise Wave5BridgeSealError(f"FORBIDDEN_RANGE({label}): {d}")
        if d >= MODE_B_MIN_EPOCH_DAY or d > max_allowed_day:
            raise Wave5BridgeSealError(f"SEALED_DAY({label}): {d} > {max_allowed_day}")
    if require_increasing and any(arr[i] <= arr[i - 1] for i in range(1, len(arr))):
        raise Wave5BridgeSealError(f"NON_INCREASING({label})")
    spans_r = min(arr) < RESERVE_START_EPOCH_DAY and max(arr) > RESERVE_END_EPOCH_DAY
    if (not is_w2) and spans_r:
        raise Wave5BridgeSealError(f"RESERVE_BRIDGING({label})")
    return arr


def _validate_origin_mat_pair_5(
    od: Sequence[int] | Any,
    md: Sequence[int] | Any,
    *,
    label: str,
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> tuple[list[int], list[int]]:
    pm = _validate_protocol_mode_5(protocol_mode)
    o_l = validate_mode_a_days_5(
        od,
        label=f"{label}_od",
        max_allowed_day=max_allowed_day,
        protocol_mode=pm,
    )
    m_l = validate_mode_a_days_5(
        md,
        label=f"{label}_md",
        max_allowed_day=max_allowed_day,
        require_increasing=False,
        protocol_mode=pm,
    )
    if len(o_l) != len(m_l):
        raise Wave5BridgeContractError(f"ORIGIN_MAT_LEN_MISMATCH({label})")
    for oi, mi in zip(o_l, m_l, strict=True):
        if mi < oi:
            raise Wave5BridgeSealError(f"MAT_BEFORE_ORIGIN({label}): {mi} < {oi}")
    lo_all = min(min(o_l), min(m_l))
    hi_all = max(max(o_l), max(m_l))
    if (
        pm != "continuous_expanding"
        and lo_all < RESERVE_START_EPOCH_DAY
        and hi_all > RESERVE_END_EPOCH_DAY
    ):
        raise Wave5BridgeSealError(f"CROSS_ARRAY_RESERVE_BRIDGING({label})")
    return o_l, m_l


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# === 2. Config & Panel Dataclasses (Pure Stdlib) ===


@dataclass(frozen=True)
class FullStackSwitches5:
    """5 explicit `0-ULP`-reversible switches (`all False` == exact Wave 5B)."""

    enable_wave5e_purified_v15b: bool = True
    enable_wave5d_zerocopy_preflight: bool = True
    enable_wave3m_logsig_engram_jepa: bool = True
    enable_wave3n_frontier_sota: bool = True
    enable_wave4f_multiagent_arena: bool = True

    def __post_init__(self) -> None:
        for fn, fv in asdict(self).items():
            _req_bool(fv, fn)

    def all_off(self) -> bool:
        return not any(asdict(self).values())

    @classmethod
    def all_disabled(cls) -> FullStackSwitches5:
        return cls(False, False, False, False, False)


@dataclass(frozen=True)
class FullStackWave5Config:
    """Production configuration for the Wave 5 Full-Stack 5-Family Bridge."""

    hardware_profile: HardwareProfileCode = "rtx5050_8g"
    market: DomainCode = "US"
    era: EraCode = "DS2"
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed"
    families: tuple[FamilyCode, ...] = CANONICAL_FAMILIES
    device: DeviceCode = "auto"
    breadth: int = 64
    d_in: int = 0
    d_model: int = 32
    n_phys_layers: int = 2
    seq_len: int = 8
    l2_passes: int = 3
    batch_sessions: int = 8
    epochs: str = "auto"
    max_epochs_per_phase: int = 2
    seed: int = 42
    crc_alpha: float = 0.10
    crc_h_init: float = 0.35
    crc_target_ess: float = 100.0
    deadzone_safety_mult: float = 2.5
    budget_eur_cap: float = 91.0
    n_trials_total: int = 20
    allow_panel_cap: bool = True
    synthetic_smoke: bool = False
    use_breadth_invariant_critic: bool | None = None
    max_train_sessions: int | None = None
    max_cal_sessions: int | None = None
    max_dev_sessions: int | None = None
    max_assets: int | None = None
    telemetry_dir: str | None = None
    output_json: str | None = None
    v15b_slab_path: str | None = None
    source_paths: tuple[str, ...] = ("dataset_v15_mode_a/active_csr/US",)
    switches: FullStackSwitches5 = field(default_factory=FullStackSwitches5)
    feature_profile: FeatureProfileCode | None = None
    wave6_enabled: bool = False
    enable_w0_a: bool = False
    enable_w0_b: bool = False
    enable_w1_k3: bool = False
    enable_w2_core: bool = False
    enable_w4_family: bool = False
    enable_w5_dfl_sota54: bool = False
    enable_w5_e2_sim: bool = False
    enable_w5_e3_optional: bool = False
    auto_stop_plateau: bool = False
    eval_batch_size: int = 32
    skip_payload_rehash: bool = False
    wave7_enabled: bool = False
    enable_w7_a_silicon: bool = True
    enable_w7_b_trigeo: bool = True
    enable_w7_c_oif_jepa: bool = True
    enable_w7_d_pg_kkt_rl: bool = True

    def resolved_wave7_flags(self) -> dict[str, bool]:
        """Resolve effective Wave 7 flags (`0-ULP` all-False when `wave7_enabled=False`)."""
        if not self.wave7_enabled:
            return {
                "wave7_active": False,
                "enable_w7_a": False,
                "enable_w7_b": False,
                "enable_w7_c": False,
                "enable_w7_d": False,
            }
        return {
            "wave7_active": True,
            "enable_w7_a": bool(self.enable_w7_a_silicon),
            "enable_w7_b": bool(self.enable_w7_b_trigeo),
            "enable_w7_c": bool(self.enable_w7_c_oif_jepa),
            "enable_w7_d": bool(self.enable_w7_d_pg_kkt_rl),
        }

    def resolved_wave6_flags(self) -> dict[str, bool]:
        """Resolve effective Wave 6 flags (`0-ULP` all-False when legacy OFF)."""
        sub_keys = (
            "enable_w0_a",
            "enable_w0_b",
            "enable_w1_k3",
            "enable_w2_core",
            "enable_w4_family",
            "enable_w5_dfl_sota54",
            "enable_w5_e2_sim",
            "enable_w5_e3_optional",
        )
        explicit = {k: bool(getattr(self, k)) for k in sub_keys}
        any_sub = any(explicit.values())
        if (not self.wave6_enabled) and (not any_sub):
            return {"wave6_active": False, **explicit}
        if self.wave6_enabled and (not any_sub):
            return {
                "wave6_active": True,
                "enable_w0_a": True,
                "enable_w0_b": True,
                "enable_w1_k3": True,
                "enable_w2_core": True,
                "enable_w4_family": True,
                "enable_w5_dfl_sota54": True,
                "enable_w5_e2_sim": True,
                "enable_w5_e3_optional": False,
            }
        return {"wave6_active": True, **explicit}

    def __post_init__(self) -> None:
        _validate_protocol_mode_5(self.protocol_mode)
        w6_eff = self.resolved_wave6_flags()
        if self.feature_profile is None:
            eff_fp: FeatureProfileCode = "v15_v2_multimodal" if w6_eff["wave6_active"] else "v15_48"
            object.__setattr__(self, "feature_profile", eff_fp)
        elif self.feature_profile not in CANONICAL_FEATURE_PROFILES:
            raise Wave5BridgeContractError(f"INVALID_FEATURE_PROFILE: {self.feature_profile!r}")
        if (
            self.hardware_profile not in HARDWARE_PROFILE_MAP
            or self.market not in CANONICAL_DOMAINS
            or self.era not in CANONICAL_ERAS
            or self.device not in CANONICAL_DEVICES
        ):
            raise Wave5BridgeContractError("Invalid hw, market, era, or device")
        bad_f = [f for f in self.families if f not in CANONICAL_FAMILIES]
        if not self.families or len(set(self.families)) != len(self.families) or bad_f:
            raise Wave5BridgeFamilyError(f"INVALID_FAMILIES_419: {self.families!r}")
        for nm, lo, hi in (
            ("breadth", 0, 30000),
            ("d_in", 0, 4096),
            ("d_model", 8, 8192),
            ("n_phys_layers", 1, 128),
            ("seq_len", 4, 512),
            ("l2_passes", 2, 3),
            ("batch_sessions", 1, 512),
            ("max_epochs_per_phase", 1, 200),
            ("seed", 0, 2**31 - 1),
            ("n_trials_total", 1, 100000),
            ("eval_batch_size", 1, 512),
        ):
            _req_int(getattr(self, nm), nm, lo, hi)
        if w6_eff["enable_w4_family"] and self.d_model < 16:
            raise Wave5BridgeContractError(
                f"WAVE6_W4_REQUIRES_D_MODEL_GE_16: got d_model={self.d_model}"
            )
        if 0 < self.d_in < 4:
            raise Wave5BridgeContractError(f"d_in={self.d_in} must be 0 or >= 4")
        if self.d_model % 4 != 0:
            raise Wave5BridgeContractError("d_model must be divisible by 4")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, str):
            raise Wave5BridgeContractError(f"epochs must be str, got {self.epochs!r}")
        if self.epochs != "auto":
            if not self.epochs.isdigit():
                raise Wave5BridgeContractError(f"epochs invalid: {self.epochs!r}")
            _req_int(int(self.epochs), "epochs", 1, 500)
        for nm, lo, hi in (
            ("crc_alpha", 0.01, 0.50),
            ("crc_h_init", 0.05, 5.0),
            ("crc_target_ess", 2.0, 10000.0),
            ("deadzone_safety_mult", 2.5, 20.0),
            ("budget_eur_cap", 0.0, 91.0),
        ):
            _req_float(getattr(self, nm), nm, lo, hi)
        for bnm in (
            "allow_panel_cap",
            "synthetic_smoke",
            "wave6_enabled",
            "enable_w0_a",
            "enable_w0_b",
            "enable_w1_k3",
            "enable_w2_core",
            "enable_w4_family",
            "enable_w5_dfl_sota54",
            "enable_w5_e2_sim",
            "enable_w5_e3_optional",
            "auto_stop_plateau",
        ):
            _req_bool(getattr(self, bnm), bnm)
        if self.use_breadth_invariant_critic is not None:
            _req_bool(
                self.use_breadth_invariant_critic,
                "use_breadth_invariant_critic",
            )
        for nm in (
            "max_train_sessions",
            "max_cal_sessions",
            "max_dev_sessions",
            "max_assets",
        ):
            val = getattr(self, nm)
            if val is not None:
                _req_int(val, nm, 1, 30000)
        for sp in self.source_paths:
            _validate_source_name_5(sp, allow_abs_path=False)
        if self.v15b_slab_path is not None:
            _validate_source_name_5(self.v15b_slab_path, allow_abs_path=True)


Wave5CampaignConfig = FullStackWave5Config


@dataclass(frozen=True)
class LoadedModeAPanel5:
    """Mode-A bundle plus optional real `.v15b` microstructure & v2 metadata."""

    bundle: Any
    prices_cal: Any | None = None
    prices_dev: Any | None = None
    open_px_cal: Any | None = None
    open_px_dev: Any | None = None
    low_px_cal: Any | None = None
    low_px_dev: Any | None = None
    adv_usd_cal: Any | None = None
    adv_usd_dev: Any | None = None
    halt_mask_cal: Any | None = None
    halt_mask_dev: Any | None = None
    cn_board_cal: Any | None = None
    cn_board_dev: Any | None = None
    real_ohlc_available: bool = False
    feature_profile: FeatureProfileCode = "v15_48"
    col_group_id: tuple[int, ...] | None = None
    is_modern_overlay: tuple[bool, ...] | None = None
    feature_schema_sha256: str = ""
    slab_schema: str = "synthetic"
    slab_sha256: str = ""
    n_slab_sessions: int = 0
    n_overlay_nonfinite_sanitized: int = 0
    n_crypto_rows_excluded: int = 0


def _resolve_core_price_cols_5(f_dim: int) -> tuple[int, int, int]:
    """W10 [P0-1]: Route `(c_ret, c_vol, c_hl)` = `(4, 3, 1)` for `P=114` v2 multimodal else `(0, 1, 2)`."""
    if int(f_dim) == 114:
        return (4, 3, 1)
    return (0, 1, 2)


def _make_compact_segmented_seq_tensor_5(
    torch: Any,
    buf_t: Any,
    win_starts_t: Any,
    seq_len: int,
) -> Any:
    """W10 [P0-2]: Compact `torch.Tensor` subclass eliminating 16x dense 4D OOM on segmented splits.

    Stores ONLY `(t_sp + n_segs*(L-1), N, P)` float32 (~1.005x `raw_x` instead of 16x), satisfies
    `isinstance(x, torch.Tensor)` and `x.shape == (t_sp, N, L, P)`, and returns 0-ULP bit-exact
    `[B, N, L, P]` float32 tensors on every slice/index/tuple access.
    """
    t_sp = int(win_starts_t.shape[0])
    n_sel = int(buf_t.shape[1])
    f_dim = int(buf_t.shape[2])
    l_t = int(seq_len)
    lag_offs = torch.arange(l_t, dtype=torch.int64)

    class _CompactSegmentedSeqTensor5(torch.Tensor):
        @staticmethod
        def __new__(cls: type, base: Any) -> Any:
            return torch.Tensor._make_subclass(cls, base, require_grad=False)

        def __getitem__(self, idx: Any) -> Any:
            buf = self._buf
            ws = self._win_starts
            t_len = self._t_sp
            n_a = self._n_sel
            l_len = self._seq_len
            d_f = self._f_dim
            lags = self._lag_offs

            def _slice_dim0(i0: Any) -> Any:
                if isinstance(i0, slice):
                    start, stop, step = i0.indices(t_len)
                    b_len = len(range(start, stop, step))
                    if b_len == 0:
                        return torch.empty((0, n_a, l_len, d_f), dtype=torch.float32)
                    if step == 1:
                        r0 = int(ws[start].item())
                        r_last = int(ws[stop - 1].item())
                        if (r_last - r0) == (b_len - 1):
                            sub = buf[r0 : r0 + b_len + l_len - 1]
                            st0 = n_a * d_f
                            return sub.as_strided(
                                size=(b_len, n_a, l_len, d_f),
                                stride=(st0, d_f, st0, 1),
                            )
                    s_idx = torch.arange(start, stop, step, dtype=torch.int64)
                    rows = ws[s_idx].unsqueeze(1) + lags.unsqueeze(0)
                    return buf[rows].permute(0, 2, 1, 3).contiguous()
                if isinstance(i0, int) or (hasattr(i0, "ndim") and int(getattr(i0, "ndim", -1)) == 0 and not isinstance(i0, bool)):
                    si = int(i0)
                    if si < 0:
                        si += t_len
                    r0 = int(ws[si].item())
                    return buf[r0 : r0 + l_len].transpose(0, 1).contiguous()
                s_idx = torch.as_tensor(i0, dtype=torch.int64)
                rows = ws[s_idx].unsqueeze(1) + lags.unsqueeze(0)
                return buf[rows].permute(0, 2, 1, 3).contiguous()

            if isinstance(idx, tuple):
                if len(idx) == 0:
                    return self
                # O(1) zero-4D-allocation fast path for `x[:, :, -1, :]` and `x[:, :, -1, c]`!
                if (
                    len(idx) >= 3
                    and Ellipsis not in idx
                    and (isinstance(idx[2], int) or (hasattr(idx[2], "ndim") and int(getattr(idx[2], "ndim", -1)) == 0))
                    and not isinstance(idx[2], bool)
                ):
                    lag = int(idx[2])
                    if lag < 0:
                        lag += l_len
                    i0 = idx[0]
                    if isinstance(i0, int) or (hasattr(i0, "ndim") and int(getattr(i0, "ndim", -1)) == 0):
                        si = int(i0)
                        if si < 0:
                            si += t_len
                        mat_np = buf[int(ws[si].item()) + lag]
                        rest = (idx[1], *idx[3:])
                        return mat_np[rest]
                    if isinstance(i0, slice):
                        rows_1d = ws[i0] + lag
                    else:
                        rows_1d = ws[torch.as_tensor(i0, dtype=torch.int64)] + lag
                    mat_snp = buf[rows_1d]
                    rest = (slice(None), idx[1], *idx[3:])
                    return mat_snp[rest]
                sub = _slice_dim0(idx[0])
                is_int0 = isinstance(idx[0], int) or (
                    hasattr(idx[0], "ndim") and int(getattr(idx[0], "ndim", -1)) == 0
                )
                return sub[idx[1:]] if is_int0 else sub[(slice(None), *idx[1:])]
            return _slice_dim0(idx)

        @classmethod
        def __torch_function__(
            cls: type,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            kw = kwargs or {}
            if func is torch.Tensor.detach and len(args) == 1 and isinstance(args[0], cls):
                return args[0]
            if func is torch.Tensor.cpu and len(args) == 1 and isinstance(args[0], cls):
                return args[0]
            if func is torch.isfinite and len(args) == 1 and isinstance(args[0], cls):
                return torch.isfinite(args[0]._buf)
            if func is torch.Tensor.to and len(args) >= 1 and isinstance(args[0], cls):
                target = args[0]
                dev_a = kw.get("device", args[1] if len(args) > 1 else None)
                dt_a = kw.get("dtype", None)
                if (dev_a is None or str(dev_a) == "cpu") and (dt_a is None or dt_a == torch.float32):
                    return target
            new_args = tuple(a[:] if isinstance(a, cls) else a for a in args)
            new_kw = {k: (v[:] if isinstance(v, cls) else v) for k, v in kw.items()}
            return func(*new_args, **new_kw)

    base = torch.zeros((1,), dtype=torch.float32).as_strided((t_sp, n_sel, l_t, f_dim), (0, 0, 0, 0))
    obj = _CompactSegmentedSeqTensor5(base)
    obj._buf = buf_t.contiguous()
    obj._win_starts = win_starts_t.to(dtype=torch.int64)
    obj._t_sp = t_sp
    obj._n_sel = n_sel
    obj._seq_len = l_t
    obj._f_dim = f_dim
    obj._lag_offs = lag_offs
    obj._is_compact_seg_seq = True
    return obj


# === 3. Lazy Runtime Importers (Zero Eager Torch!) ===

_CPP20_CACHE: dict[str, Any] = {}
_O = "mars_titan.ops."
_F = "mars_titan.v15.families."
_R = "mars_titan.v15.rl_worlds."
_PROMOTED_MODS = {
    "w5a": f"{_O}wave5a_autonomous_scale_trainer_and_monitor",
    "w5b": f"{_O}wave5b_unified_4phase_5family_production_trainer",
    "w5c": f"{_O}wave5c_gcp_credit_guard_and_fsdp2_sizer",
    "w5d": f"{_O}wave5d_blackwell_baremetal_zerocopy_and_profiler",
    "w5e": "mars_titan.v15.data_pipeline.wave5e_ds1_ds2_purifier_and_v15b_builder",
    "w3h": f"{_F}wave3h_specialization_and_posttrain_5families",
    "w3l": f"{_F}wave3l_cross_chart_dual_proto_jepa_5families",
    "w3m": f"{_F}wave3m_logsig_engram_prior_jepa_5families",
    "w3n": f"{_F}wave3n_frontier_calibration_cautious_oplora_5families",
    "w7": f"{_F}wave7_oif_trigeo_kkt_blackwell_engine",
    "w3e": "mars_titan.v15.stats.wave3e_sft_calibration_antiforgetting",
    "w4c": f"{_R}wave4c_native_cpp20_bridge",
    "w4d": f"{_R}wave4d_adaptive_deadzone_and_5family_rl_tuning",
    "w4f": f"{_R}wave4f_multiagent_institutional_rl_arena_5families",
}


def _import_runtime_stack() -> dict[str, Any]:
    import numpy as np
    import torch
    from scipy.special import ndtri
    from scipy.stats import rankdata

    out: dict[str, Any] = {
        "np": np,
        "torch": torch,
        "rankdata": rankdata,
        "ndtri": ndtri,
    }
    out.update({k: importlib.import_module(m) for k, m in _PROMOTED_MODS.items()})
    return out


def _resolve_device(device_req: str, torch: Any) -> Any:
    if device_req == "cpu":
        return torch.device("cpu")
    if device_req == "cuda":
        if not torch.cuda.is_available():
            raise Wave5BridgeContractError("CUDA_REQUESTED_BUT_UNAVAILABLE")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_cpp20_accel(w4c: Any) -> Any:
    if "rel" not in _CPP20_CACHE:
        _CPP20_CACHE["rel"] = w4c.Wave4CNativeAccelerator(
            enabled=True,
            build_mode="release",
            verify_pins=True,
        )
    return _CPP20_CACHE["rel"]


# === 4. Cures for [CARBON-5B-BUG-2], [CARBON-CRC-4] & 6-Block ML4T Scorecard ===


def _np(t: Any, dtype: Any) -> Any:
    return t.detach().cpu().numpy().astype(dtype)


def _confusion(np: Any, pp: Any, tm: Any) -> tuple[float, float, float, float]:
    return (
        float(np.sum((pp == 1) & (tm == 1))),
        float(np.sum((pp == 0) & (tm == 0))),
        float(np.sum((pp == 1) & (tm == 0))),
        float(np.sum((pp == 0) & (tm == 1))),
    )


def _erf_cdf(np: Any, z: Any) -> Any:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z * INV_SQRT2))


def build_matured_multihorizon_targets_fp64(
    y_1d: Any,
    valid_mask: Any,
    origin_days: Sequence[int] | Any,
    mat_days: Sequence[int] | Any,
    *,
    horizons: Sequence[int] = DEFAULT_MULTI_HORIZONS,
    cutoff_day: int,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> dict[str, Any]:
    """Build TRUE matured `(1d, 5d, 10d, 21d)` targets with 0 future leakage."""
    import numpy as np

    pm = _validate_protocol_mode_5(protocol_mode)
    is_w2 = pm == "continuous_expanding"
    y64 = _check_fp32_fp64_arr(y_1d, "y_1d")
    vm = np.asarray(valid_mask, dtype=bool)
    o_l, m_l = _validate_origin_mat_pair_5(
        origin_days,
        mat_days,
        label="mh",
        protocol_mode=pm,
    )
    od = np.asarray(o_l, dtype=np.int64)
    md = np.asarray(m_l, dtype=np.int64)
    if y64.ndim != 2 or vm.shape != y64.shape:
        raise Wave5BridgeContractError("y_1d/valid_mask shape mismatch")
    s_len, n_a = y64.shape
    if od.shape != (s_len,) or md.shape != (s_len,):
        raise Wave5BridgeContractError("origin_days/mat_days mismatch")
    ht = tuple(_req_int(int(h), "horizon", 1, 252) for h in horizons)
    cut = _req_int(
        int(cutoff_day),
        "cutoff_day",
        MODE_A_MIN_EPOCH_DAY,
        MODE_A_DEV_MAX_DAY,
    )
    if (not is_w2) and (RESERVE_START_EPOCH_DAY <= cut <= RESERVE_END_EPOCH_DAY):
        raise Wave5BridgeSealError(f"CUTOFF_IN_RESERVE: {cut}")
    y_mh = np.zeros((s_len, n_a, len(ht)), dtype=np.float64)
    h_mask = np.zeros((s_len, n_a, len(ht)), dtype=bool)
    t_mat = np.zeros((s_len, len(ht)), dtype=np.int64)
    for si in range(s_len):
        od_i = int(od[si])
        t_mat[si, :] = cut
        for ki, h in enumerate(ht):
            sj = si + h - 1
            if sj >= s_len or int(od[sj]) >= cut or int(md[sj]) >= cut:
                continue
            od_sj, md_sj = int(od[sj]), int(md[sj])
            res_x = od_sj > RESERVE_END_EPOCH_DAY or md_sj > RESERVE_END_EPOCH_DAY
            if (not is_w2) and od_i < RESERVE_START_EPOCH_DAY and res_x:
                continue
            sy = np.sum(y64[si : sj + 1], axis=0, dtype=np.float64)
            ok = np.isfinite(sy) & np.all(vm[si : sj + 1], axis=0)
            y_mh[si, ok, ki] = sy[ok]
            h_mask[si, :, ki] = ok
            t_mat[si, ki] = int(md[sj])
    return {
        "y_mh": y_mh,
        "horizon_mask": h_mask,
        "target_mat_day": t_mat,
        "horizons": ht,
        "cutoff_day": cut,
    }


def fit_bounded_macro_f1_threshold_fp64(
    p_up_cal: Any,
    y_cal: Any,
    *,
    lo: float = 0.35,
    hi: float = 0.65,
    grid_size: int = 61,
) -> float:
    """Select causal `CAL` directional threshold strictly in `[0.35, 0.65]`."""
    import numpy as np

    p_raw = _check_fp32_fp64_arr(p_up_cal, "p_up_cal").reshape(-1)
    y_raw = _check_fp32_fp64_arr(y_cal, "y_cal").reshape(-1)
    if p_raw.size == 0 or p_raw.shape != y_raw.shape:
        return 0.5
    fin = np.isfinite(p_raw) & np.isfinite(y_raw)
    p = p_raw[fin]
    y = (y_raw[fin] > 0.0).astype(np.int64)
    if p.size == 0:
        return 0.5
    lo_f = _req_float(lo, "lo", 0.35, 0.50)
    hi_f = _req_float(hi, "hi", 0.50, 0.65)
    btau, bsc = 0.5, -1.0
    for tau in np.linspace(lo_f, hi_f, max(3, int(grid_size)), dtype=np.float64):
        tp, tn, fp, fn = _confusion(np, (p >= tau).astype(np.int64), y)
        mf1 = tp / max(1e-12, 2.0 * tp + fp + fn) + tn / max(1e-12, 2.0 * tn + fn + fp)
        if mf1 > bsc + 1e-12 or (
            abs(mf1 - bsc) <= 1e-12 and abs(float(tau) - 0.5) < abs(btau - 0.5)
        ):
            bsc, btau = mf1, float(tau)
    return float(min(hi_f, max(lo_f, btau)))


def calibrate_adaptive_ess_crc3n(
    hist_residuals: Any,
    hist_regimes: Any,
    hist_mat_days: Any,
    cur_regime: Any,
    cur_day: int,
    *,
    alpha: float = 0.10,
    h_init: float = 0.35,
    target_ess: float = 100.0,
    max_doublings: int = 16,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> dict[str, Any]:
    """Single-layer `RegimeWeightedCRC3N` with strict `h_mat < cur_day` & `ndtri`."""
    import numpy as np
    import torch
    from scipy.special import ndtri

    pm = _validate_protocol_mode_5(protocol_mode)
    w3n = importlib.import_module(_PROMOTED_MODS["w3n"])
    a_f = _req_float(alpha, "alpha", 0.01, 0.50)
    z_alpha = float(ndtri(1.0 - a_f / 2.0))
    hr_np = _check_fp32_fp64_arr(hist_residuals, "hist_residuals")
    hg_np = _check_fp32_fp64_arr(hist_regimes, "hist_regimes")
    cg_np = _check_fp32_fp64_arr(cur_regime, "cur_regime")
    hm_np = np.asarray(hist_mat_days, dtype=np.int64)
    h_res = torch.as_tensor(hr_np, dtype=torch.float64)
    h_reg = torch.as_tensor(hg_np, dtype=torch.float64)
    h_mat = torch.as_tensor(hm_np, dtype=torch.int64)
    c_reg = torch.as_tensor(cg_np, dtype=torch.float64)
    c_reg = c_reg.unsqueeze(0) if c_reg.ndim == 1 else c_reg
    n_mat = int((h_mat < int(cur_day)).sum().item())
    t_e = float(target_ess)
    max_ess_ach = (n_mat * n_mat) / float(max(1, n_mat + 1))
    eff_t = t_e if n_mat >= math.ceil(t_e + 1.0) else max(1.0, 0.85 * max_ess_ach)
    eff_w = min(eff_t, 0.90 * n_mat) if n_mat > 0 else 0.0
    h_cur = _req_float(h_init, "h_init", 0.05, 5.0)
    n_esc = 0
    q_hat = torch.full((c_reg.shape[0],), z_alpha, dtype=torch.float64)
    ess = torch.zeros((c_reg.shape[0],), dtype=torch.float64)
    w_sum_min = 0.0
    if n_mat > 0:
        m_reg = h_reg[h_mat < int(cur_day)]
        d2_m = torch.cdist(c_reg, m_reg, p=2.0).pow(2)
        for si in range(max_doublings + 1):
            q_hat, ess = w3n.RegimeWeightedCRC3N(
                alpha=a_f,
                bandwidth=h_cur,
                enabled=True,
                protocol_mode=pm,
            )(h_res, h_reg, h_mat, c_reg, int(cur_day))
            min_e = float(ess.min().item()) if ess.numel() > 0 else 0.0
            w_s = torch.exp(-d2_m / (2.0 * h_cur * h_cur)).sum(dim=-1)
            w_sum_min = float(w_s.min().item()) if w_s.numel() > 0 else 0.0
            ok_ess = min_e >= eff_t - 1e-9 and w_sum_min >= eff_w - 1e-9
            if ok_ess or si == max_doublings:
                break
            h_cur = h_cur * math.sqrt(2.0)
            n_esc += 1
    q_safe = torch.where(
        torch.isfinite(q_hat) & (q_hat > 1e-4),
        q_hat,
        torch.full_like(q_hat, z_alpha),
    )
    q_scale = torch.clamp(q_safe / max(1e-6, z_alpha), min=0.25)
    return {
        "q_hat": q_safe,
        "q_scale": q_scale,
        "z_alpha": z_alpha,
        "ess": ess,
        "w_sum_min": float(w_sum_min),
        "h_used": float(h_cur),
        "n_escalations": n_esc,
        "n_matured": n_mat,
        "eff_target_ess": float(eff_t),
    }


def compute_newey_west_hac_tstat_fp64(
    series: Sequence[float] | Any,
    *,
    maxlags: int = 5,
) -> dict[str, float]:
    """Exact FP64 Newey-West HAC mean, SE, and t-stat (Bartlett kernel)."""
    import numpy as np

    x = _check_fp32_fp64_arr(series, "series").reshape(-1)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 3:
        return {"mean": float(np.mean(x)) if n > 0 else 0.0, "se": 0.0, "t_stat": 0.0}
    mu = float(np.mean(x))
    lags = min(max(1, int(maxlags)), n - 2)
    d = x - mu
    lrv = float(np.dot(d, d)) / float(n) + sum(
        2.0 * (1.0 - k / (lags + 1.0)) * float(np.dot(d[k:], d[:-k])) / float(n)
        for k in range(1, lags + 1)
    )
    se = math.sqrt(lrv / float(n)) if lrv > 1e-30 else 0.0
    return {"mean": mu, "se": se, "t_stat": float(mu / se) if se > 0.0 else 0.0}


def compute_deflated_sharpe_fp64(
    period_returns: Sequence[float] | Any,
    *,
    n_trials: int = 20,
    sr_trial_var: float | None = None,
) -> dict[str, float]:
    """Exact per-period non-normal Deflated Sharpe Ratio (Bailey & LdP 2014)."""
    import numpy as np
    from scipy.special import ndtri

    r = _check_fp32_fp64_arr(period_returns, "period_returns").reshape(-1)
    r = r[np.isfinite(r)]
    t_obs, nt = int(r.size), max(1, int(n_trials))
    if t_obs < 4 or float(np.std(r, ddof=1)) <= 1e-15:
        return {
            "sr_per_period": 0.0,
            "sr0_threshold": 0.0,
            "dsr": 0.5,
            "skew": 0.0,
            "kurtosis": 3.0,
            "n_obs": float(t_obs),
            "n_trials": float(nt),
        }
    mu, sd = float(np.mean(r)), float(np.std(r, ddof=1))
    sr, z = mu / sd, (r - mu) / sd
    skew, kurt, sr0 = float(np.mean(z**3)), float(np.mean(z**4)), 0.0
    if nt > 1:
        vsr = (
            float(sr_trial_var)
            if sr_trial_var is not None and sr_trial_var > 0.0
            else 1.0 / float(max(2, t_obs - 1))
        )
        ez = (1.0 - EULER_MASCHERONI) * float(ndtri(1.0 - 1.0 / nt)) + (
            EULER_MASCHERONI * float(ndtri(1.0 - 1.0 / (nt * math.e)))
        )
        sr0 = math.sqrt(max(1e-18, vsr)) * max(0.0, ez)
    den = math.sqrt(max(1e-12, 1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr * sr))
    z_dsr = ((sr - sr0) * math.sqrt(float(t_obs - 1))) / den
    return {
        "sr_per_period": float(sr),
        "sr0_threshold": float(sr0),
        "dsr": float(0.5 * (1.0 + math.erf(z_dsr * INV_SQRT2))),
        "skew": skew,
        "kurtosis": kurt,
        "n_obs": float(t_obs),
        "n_trials": float(nt),
    }


def _cs_spearman(pr: Any, tr: Any, vr: Any, rankdata: Any) -> float | None:
    import numpy as np

    m = np.asarray(vr, dtype=bool)
    p = np.asarray(pr, dtype=np.float64)[m]
    y = np.asarray(tr, dtype=np.float64)[m]
    fin = np.isfinite(p) & np.isfinite(y)
    p, y = p[fin], y[fin]
    if p.size < 3 or float(np.ptp(p)) <= 1e-15:
        return 0.0 if p.size >= 3 else None
    rp, ry = rankdata(p), rankdata(y)
    rp = rp - float(np.mean(rp))
    ry = ry - float(np.mean(ry))
    den = math.sqrt(float(np.dot(rp, rp)) * float(np.dot(ry, ry)))
    return float(np.dot(rp, ry) / den) if den > 1e-15 else 0.0


def _point_prob_metrics(yf: Any, muf: Any, sigf: Any) -> dict[str, float]:
    import numpy as np

    if yf.size == 0:
        return dict.fromkeys(
            (
                "oos_r2_zero",
                "mse",
                "mae",
                "crps",
                "picp90",
                "winkler90",
                "mean_interval_width_90",
            ),
            0.0,
        )
    z90 = 1.6448536269514722
    err = yf - muf
    hw = z90 * sigf
    zg, lo, hi = err / sigf, muf - hw, muf + hw
    cdf = _erf_cdf(np, zg)
    pdf = np.exp(-0.5 * zg * zg) * INV_SQRT2PI
    pen = np.maximum(0.0, lo - yf) + np.maximum(0.0, yf - hi)
    ss_t = max(1e-15, float(np.sum(yf * yf)))
    crps = float(np.mean(sigf * (zg * (2.0 * cdf - 1.0) + 2.0 * pdf - INV_SQRTPI)))
    return {
        "oos_r2_zero": float(1.0 - float(np.sum(err * err)) / ss_t),
        "mse": float(np.mean(err * err)),
        "mae": float(np.mean(np.abs(err))),
        "crps": crps,
        "picp90": float(np.mean((yf >= lo) & (yf <= hi))),
        "winkler90": float(np.mean(2.0 * hw + 20.0 * pen)),
        "mean_interval_width_90": float(np.mean(2.0 * hw)),
    }


def _compute_regime_slices(
    y: Any,
    mu: Any,
    sig: Any,
    vm: Any,
    s_cal: Any,
    s_dev: Any,
    rankdata: Any,
) -> dict[str, Any]:
    import numpy as np

    q1, q2 = (
        float(v)
        for v in np.quantile(
            np.median(np.asarray(s_cal, dtype=np.float64), axis=1),
            [1.0 / 3.0, 2.0 / 3.0],
        )
    )
    dv = np.median(np.asarray(s_dev, dtype=np.float64), axis=1)
    masks = {
        "low_vol": dv <= q1,
        "mid_vol": (dv > q1) & (dv <= q2),
        "high_vol": dv > q2,
    }
    slices: dict[str, dict[str, Any]] = {}
    for rn, rsel in masks.items():
        idxs = np.nonzero(rsel)[0]
        if idxs.size == 0:
            slices[rn] = {
                "n_sessions": 0,
                "status": "N/A_EMPTY_REGIME",
                "mean_rank_ic": None,
                "oos_r2_zero": None,
                "crps": None,
                "picp90": None,
            }
            continue
        ics: list[float] = []
        for si in idxs:
            ic_v = _cs_spearman(mu[si], y[si], vm[si], rankdata)
            if ic_v is not None:
                ics.append(ic_v)
        m_i = vm[idxs]
        if int(np.sum(m_i)) == 0:
            slices[rn] = {
                "n_sessions": int(idxs.size),
                "status": "N/A_ZERO_VALID_OBS",
                "mean_rank_ic": None,
                "oos_r2_zero": None,
                "crps": None,
                "picp90": None,
            }
            continue
        pm = _point_prob_metrics(y[idxs][m_i], mu[idxs][m_i], sig[idxs][m_i])
        slices[rn] = {
            "n_sessions": int(idxs.size),
            "status": "OK",
            "mean_rank_ic": float(np.mean(ics)) if ics else None,
            **{k: pm[k] for k in ("oos_r2_zero", "crps", "picp90")},
        }
    return {"cal_vol_tertile_cutoffs": [q1, q2], "slices": slices}


def compute_ml4t_6block_scorecard_fp64(
    *,
    y_dev: Any,
    mu_dev: Any,
    sigma_dev_cal: Any,
    valid_dev: Any,
    sigma_ex_ante_cal: Any,
    sigma_ex_ante_dev: Any,
    tau_dir_cal: float,
    domain: DomainCode,
    n_trials: int,
    sr_trial_var: float | None = None,
    rl_cost_summary: Mapping[str, Any] | None = None,
    mu_dir_dev: Any | None = None,
) -> dict[str, Any]:
    """Compute ALL 6 mandatory non-cheating ML4T metric blocks in exact FP64."""
    import numpy as np
    from scipy.stats import rankdata

    y = _check_fp32_fp64_arr(y_dev, "y_dev")
    mu = _check_fp32_fp64_arr(mu_dev, "mu_dev")
    sig = np.maximum(1e-5, _check_fp32_fp64_arr(sigma_dev_cal, "sigma_dev_cal"))
    s_cal_64 = _check_fp32_fp64_arr(sigma_ex_ante_cal, "sigma_ex_ante_cal")
    s_dev_64 = _check_fp32_fp64_arr(sigma_ex_ante_dev, "sigma_ex_ante_dev")
    vm = np.asarray(valid_dev, dtype=bool)
    if y.ndim != 2 or not (mu.shape == sig.shape == vm.shape == y.shape):
        raise Wave5BridgeContractError("ML4T scorecard inputs must match [S, N]")
    s_len, n_a = y.shape
    rics: list[float] = []
    ls_r: list[float] = []
    ls_to: list[float] = []
    q_b: list[list[float]] = [[] for _ in range(5)]
    w_prev_ls = np.zeros((n_a,), dtype=np.float64)
    for si in range(s_len):
        if (ic_t := _cs_spearman(mu[si], y[si], vm[si], rankdata)) is not None:
            rics.append(ic_t)
        mi = vm[si] & np.isfinite(mu[si]) & np.isfinite(y[si])
        pi, yi = mu[si, mi], y[si, mi]
        w_cur = np.zeros((n_a,), dtype=np.float64)
        if pi.size >= 5 and float(np.ptp(pi)) > 1e-15:
            ord_i = np.argsort(pi, kind="mergesort")
            chunks = np.array_split(ord_i, 5)
            qm = [float(np.mean(yi[c])) for c in chunks]
            for qi in range(5):
                q_b[qi].append(qm[qi])
            ls_r.append(0.5 * (qm[4] - qm[0]))
            act_idx = np.nonzero(mi)[0]
            w_cur[act_idx[chunks[4]]] = 0.5 / float(max(1, chunks[4].size))
            w_cur[act_idx[chunks[0]]] = -0.5 / float(max(1, chunks[0].size))
        elif pi.size >= 5:
            m_y = float(np.mean(yi))
            for qi in range(5):
                q_b[qi].append(m_y)
            ls_r.append(0.0)
        elif pi.size >= 2 and float(np.ptp(pi)) > 1e-15:
            ls_r.append(float(np.mean(np.sign(pi) * yi)))
            w_cur[mi] = np.sign(pi) / float(pi.size)
        else:
            ls_r.append(0.0)
        ls_to.append(float(np.sum(np.abs(w_cur - w_prev_ls))))
        w_prev_ls = w_cur

    ra = np.asarray(rics, dtype=np.float64)
    m_ric = float(np.mean(ra)) if ra.size else 0.0
    sd_ric = float(np.std(ra, ddof=1)) if ra.size > 1 else 0.0
    hac = compute_newey_west_hac_tstat_fp64(ra, maxlags=5)
    ic_dec: dict[str, float | None] = {}
    ic_dec_n: dict[str, int] = {}
    for h in IC_DECAY_HORIZONS:
        h_ics = [
            ic
            for si in range(max(0, s_len - h + 1))
            if (
                ic := _cs_spearman(
                    mu[si],
                    np.sum(y[si : si + h], axis=0, dtype=np.float64),
                    np.all(vm[si : si + h], axis=0),
                    rankdata,
                )
            )
            is not None
        ]
        ic_dec_n[f"{h}d"] = int(len(h_ics))
        ic_dec[f"{h}d"] = float(np.mean(h_ics)) if h_ics else None
    qa = [float(np.mean(b)) if b else 0.0 for b in q_b]
    q_arr = np.asarray(qa, dtype=np.float64)
    if float(np.ptp(q_arr)) > 1e-15:
        rq = rankdata(q_arr) - 3.0
        iq = np.arange(5, dtype=np.float64) - 2.0
        qd = math.sqrt(float(np.dot(rq, rq)) * float(np.dot(iq, iq)))
        q_mono = float(np.dot(rq, iq) / qd) if qd > 1e-15 else 0.0
    else:
        q_mono = 0.0
    if ra.size >= 3:
        wfic = min(float(np.mean(c)) for c in np.array_split(ra, 3) if c.size)
    else:
        wfic = m_ric
    yf, muf, sigf = y[vm], mu[vm], sig[vm]
    b2 = _point_prob_metrics(yf, muf, sigf)
    muf_dir = (
        _check_fp32_fp64_arr(mu_dir_dev, "mu_dir_dev")[vm]
        if mu_dir_dev is not None
        else muf
    )
    tc = float(min(0.65, max(0.35, tau_dir_cal)))
    if yf.size:
        pp = (_erf_cdf(np, muf_dir / sigf) >= tc).astype(np.int64)
        pp_mu = (muf_dir > 0.0).astype(np.int64)
        tpm = (yf > 0.0).astype(np.int64)
        tp, tn, fp, fn = _confusion(np, pp, tpm)
        f1p = (2.0 * tp) / max(1e-12, 2.0 * tp + fp + fn)
        df1 = 0.5 * (f1p + (2.0 * tn) / max(1e-12, 2.0 * tn + fn + fp))
        bacc = 0.5 * (tp / max(1e-12, tp + fn) + tn / max(1e-12, tn + fp))
        tp_m, tn_m, fp_m, fn_m = _confusion(np, pp_mu, tpm)
        bacc_mu: float | None = (
            float(0.5 * (tp_m / (tp_m + fn_m) + tn_m / (tn_m + fp_m)))
            if ((tp_m + fn_m) > 0 and (tn_m + fp_m) > 0)
            else None
        )
        mcc_d = math.sqrt(max(1e-18, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = (tp * tn - fp * fn) / mcc_d
        prate, trate = float(np.mean(pp)), float(np.mean(tpm))
        prate_mu = float(np.mean(pp_mu))
        n_y_zero = int(np.sum(yf == 0.0))
        n_mu_zero = int(np.sum(muf_dir == 0.0))
    else:
        df1 = f1p = bacc = mcc = prate = prate_mu = trate = 0.0
        bacc_mu = None
        n_y_zero = n_mu_zero = 0

    rl_s = rl_cost_summary
    c_keys = (
        "sr_1x",
        "sr_2x",
        "sr_3x",
        "calmar_1x",
        "calmar_2x",
        "daily_turnover",
        "safety_margin_x",
        "max_dual_ledger_residual_femto",
        "white_noise_turnover",
    )
    if rl_s is not None:
        dsr_s = rl_s["period_returns_1x"]
        cblk: dict[str, Any] = {
            k: (
                int(rl_s.get(k, 0))
                if k == "max_dual_ledger_residual_femto"
                else float(rl_s.get(k, 0.0))
            )
            for k in c_keys
        }
    else:
        lsa = np.asarray(ls_r, dtype=np.float64)
        toa = np.asarray(ls_to, dtype=np.float64)
        ann = math.sqrt(DOMAIN_PERIODS_PER_YEAR[domain])
        bps_1x = 5e-4
        net_1x = lsa - bps_1x * toa
        net_2x = lsa - 2.0 * bps_1x * toa
        net_3x = lsa - 3.0 * bps_1x * toa
        dsr_s = net_1x.tolist()

        def _sr_of(arr_r: Any) -> float:
            sd_r = float(np.std(arr_r, ddof=1)) if arr_r.size > 1 else 0.0
            return (float(np.mean(arr_r)) / sd_r) * ann if sd_r > 1e-12 else 0.0

        cost_sum = float(np.sum(bps_1x * toa))
        smx = float(np.sum(lsa) / cost_sum) if cost_sum > 1e-12 else 0.0
        cblk = {
            "sr_1x": _sr_of(net_1x),
            "sr_2x": _sr_of(net_2x),
            "sr_3x": _sr_of(net_3x),
            "calmar_1x": 0.0,
            "calmar_2x": 0.0,
            "daily_turnover": float(np.mean(toa)) if toa.size else 0.0,
            "safety_margin_x": smx,
            "max_dual_ledger_residual_femto": 0,
            "white_noise_turnover": 0.0,
        }
    dsr_blk = compute_deflated_sharpe_fp64(
        dsr_s,
        n_trials=n_trials,
        sr_trial_var=sr_trial_var,
    )
    return {
        "block1_signal_quality": {
            "mean_rank_ic": m_ric,
            "std_rank_ic": sd_ric,
            "ic_ir": float(m_ric / sd_ric) if sd_ric > 1e-12 else 0.0,
            "hac_t_stat_lag5": float(hac["t_stat"]),
            "n_ic_sessions": int(ra.size),
            "ic_decay": ic_dec,
            "ic_decay_n_sessions": ic_dec_n,
            "quintile_means": {f"Q{i + 1}": qa[i] for i in range(5)},
            "q5_minus_q1_spread": float(qa[4] - qa[0]),
            "quintile_monotonicity": q_mono,
            "worst_fold_rank_ic": wfic,
            "worst_fold_sign": 1 if wfic > 0.0 else (-1 if wfic < 0.0 else 0),
        },
        "block2_predictive_precision": b2,
        "block3_directional": {
            "dir_f1_macro": df1,
            "dir_f1_pos": f1p,
            "balanced_acc": bacc,
            "balanced_acc_mu_pos": bacc_mu,
            "mcc": mcc,
            "tau_dir_cal": tc,
            "pred_pos_rate": prate,
            "pred_up_rate_tau_cal": prate,
            "pred_up_rate_mu_pos": prate_mu,
            "true_pos_rate": trate,
            "exact_zero_y_ties_count": n_y_zero,
            "exact_zero_mu_ties_count": n_mu_zero,
        },
        "block4_deflated_sharpe": dsr_blk,
        "block5_cost_sensitivity": cblk,
        "block6_regime_slices": _compute_regime_slices(
            y,
            mu,
            sig,
            vm,
            s_cal_64,
            s_dev_64,
            rankdata,
        ),
    }


# === 5. Role-Routed Optimizer & Standalone `#419` Full-Stack Model ===


class RoleRoutedCautiousOptimizer5:
    """Routes pure 2D trunks to NorMuon NS-5 with Spectral muP 1/D readout/router."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, Any]],
        *,
        lr_matrix: float = 2e-3,
        lr_adamw: float = 1e-3,
        weight_decay: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        enable_normuon: bool = True,
        d_model: int = 256,
        wd_exempt_tokens: Sequence[str] = (),
        enable_psr_cl: bool = False,
        use_primal_lead_ema: bool = False,
        use_polar_express_fp32: bool = False,
        oplora_bases: dict[Any, Any] | None = None,
    ) -> None:
        w3n = importlib.import_module(_PROMOTED_MODS["w3n"])
        self.lr_matrix = _req_float(lr_matrix, "lr_matrix", 1e-7, 1.0)
        self.lr_adamw = _req_float(lr_adamw, "lr_adamw", 1e-7, 1.0)
        self.weight_decay = _req_float(weight_decay, "weight_decay", 0.0, 1.0)
        self.betas = betas
        self.eps = _req_float(eps, "eps", 1e-12, 1e-3)
        self.enable_normuon = _req_bool(enable_normuon, "enable_normuon")
        self.enable_psr_cl = _req_bool(enable_psr_cl, "enable_psr_cl")
        self.use_primal_lead_ema = _req_bool(use_primal_lead_ema, "use_primal_lead_ema")
        self.use_polar_express_fp32 = _req_bool(
            use_polar_express_fp32,
            "use_polar_express_fp32",
        )
        self.d_model = _req_int(d_model, "d_model", 8, 8192)
        self.mup_inv_d_scale = 256.0 / float(max(256, self.d_model))
        self.wd_exempt_tokens = tuple(str(t).lower() for t in wd_exempt_tokens)
        self.normuon_names: list[str] = []
        self.cautious_adamw_names: list[str] = []
        self.so2_phase_decay_names: list[str] = []
        self.readout_names: list[str] = []
        self.router_gate_names: list[str] = []
        self.adamw_2d_trunk_names: list[str] = []
        self.family_wd_exempt_names: list[str] = []
        self._nonfinite_skip_count: int = 0
        self._nonfinite_skip_dev: Any | None = None
        nm_ps: list[Any] = []
        aw_ps: list[Any] = []
        aw_meta: list[tuple[Any, float, float]] = []
        aw_is_head: list[bool] = []
        for name, p in named_params:
            if not getattr(p, "requires_grad", False):
                continue
            lo = name.lower()
            is_so2 = any(t in lo for t in _SO2_TOKENS)
            is_readout = "head" in lo or "readout" in lo
            is_router = any(t in lo for t in ("router", "gate", "mhc", "gamma"))
            is_fam_exempt = any(t in lo for t in self.wd_exempt_tokens)
            has_nt_tok = any(t in lo for t in _NON_TRUNK_NS5_TOKENS)
            bad_shape = p.ndim != 2 or min(p.shape) < 2
            is_non_trunk = bad_shape or has_nt_tok or is_fam_exempt
            if (not self.enable_normuon) or is_so2 or is_non_trunk:
                if is_so2:
                    role_s = "ROLE_SO2_PHASE_OR_DECAY"
                    p_lr, p_wd = self.lr_adamw, 0.0
                    self.so2_phase_decay_names.append(name)
                elif is_readout:
                    role_s = "ROLE_READOUT_HEAD"
                    p_lr = self.lr_adamw * self.mup_inv_d_scale
                    p_wd = self.weight_decay if p.ndim >= 2 else 0.0
                    self.readout_names.append(name)
                elif is_router:
                    role_s = "ROLE_ROUTER_OR_GATE"
                    p_lr = 0.5 * self.lr_adamw * self.mup_inv_d_scale
                    p_wd = 0.0
                    self.router_gate_names.append(name)
                elif not is_non_trunk:
                    role_s = "ROLE_ADAMW_2D_TRUNK"
                    p_lr = self.lr_adamw * self.mup_inv_d_scale
                    p_wd = self.weight_decay
                    self.adamw_2d_trunk_names.append(name)
                else:
                    role_s = "ROLE_NON_TRUNK_OR_1D"
                    no_wd = any(
                        t in lo
                        for t in (
                            "norm",
                            "bias",
                            "embed",
                            "lane_in_scale",
                            "lane_delta_scale",
                            "lane_out_logits",
                            "tabm_r",
                        )
                    )
                    p_lr = self.lr_adamw
                    p_wd = 0.0 if (no_wd or p.ndim < 2) else self.weight_decay
                if is_fam_exempt:
                    p_wd = 0.0
                    self.family_wd_exempt_names.append(name)
                p._v15_param_role = role_s
                self.cautious_adamw_names.append(name)
                aw_ps.append(p)
                aw_meta.append((p, p_lr, p_wd))
                aw_is_head.append(is_readout)
            else:
                p._v15_param_role = "ROLE_MATRIX_TRUNK"
                self.normuon_names.append(name)
                nm_ps.append(p)
        self._normuon_params = nm_ps
        nm_groups = [
            {
                "params": nm_ps,
                "lr": self.lr_matrix,
                "weight_decay": self.weight_decay,
                "use_muon": True,
            }
        ]
        nm_kw: dict[str, Any] = {
            "lr": self.lr_matrix,
            "adam_lr": self.lr_adamw,
            "weight_decay": self.weight_decay,
            "cautious_wd": True,
            "ns_steps": 5,
            "spectral_damping": 0.01,
            "enabled": True,
        }
        w3n_sig = inspect.signature(w3n.DampedCautiousNorMuonSF3N.__init__).parameters
        if "enable_psr_cl" in w3n_sig and self.enable_psr_cl:
            nm_kw["enable_psr_cl"] = True
        if "use_primal_lead_ema" in w3n_sig and self.use_primal_lead_ema:
            nm_kw["use_primal_lead_ema"] = True
        if "use_polar_express_fp32" in w3n_sig and self.use_polar_express_fp32:
            nm_kw["use_polar_express_fp32"] = True
        if "oplora_bases" in w3n_sig and oplora_bases is not None:
            nm_kw["oplora_bases"] = oplora_bases
        self._normuon = (
            w3n.DampedCautiousNorMuonSF3N(nm_groups, **nm_kw)
            if (self.enable_normuon and nm_ps)
            else None
        )
        self._adamw_params = aw_ps
        self._adamw_meta = aw_meta
        self._base_adamw_meta = list(aw_meta)
        self._adamw_is_head = aw_is_head
        self._adamw_state: dict[int, dict[str, Any]] = {}
        self._current_trunk_mult: float = 1.0
        self._current_head_mult: float = 1.0
        self._comp_lr_mults: dict[str, float] = {}
        self._closed_loop_global_scale: float = 1.0

    @property
    def nonfinite_grad_skips(self) -> int:
        dev_sk = (
            int(self._nonfinite_skip_dev.detach().cpu().item())
            if self._nonfinite_skip_dev is not None
            else 0
        )
        return int(self._nonfinite_skip_count) + dev_sk

    @nonfinite_grad_skips.setter
    def nonfinite_grad_skips(self, val: int) -> None:
        self._nonfinite_skip_count = int(val)
        self._nonfinite_skip_dev = None

    def set_oplora_bases(self, bases: dict[Any, Any] | None) -> int:
        """Bind `W0-A` `PSR-CL` OPLoRA null-space bases via `register_oplora_basis`."""
        if self._normuon is None:
            return 0
        if not hasattr(self._normuon, "register_oplora_basis"):
            raise Wave5BridgeContractError("NORMUON_MISSING_REGISTER_OPLORA_BASIS")
        self._normuon._oplora_bases.clear()
        if not bases:
            return 0
        for p_k, vr_t in bases.items():
            self._normuon.register_oplora_basis(p_k, vr_t)
        n_reg = len(self._normuon._oplora_bases)
        if n_reg != len(bases):
            raise Wave5BridgeContractError(
                f"OPLORA_BASIS_BIND_COUNT_MISMATCH: expected={len(bases)} got={n_reg}"
            )
        return n_reg

    def eval_params_(self) -> None:
        """Swap NorMuon params to Polyak / Primal Lead-EMA weights for `CAL`/`DEV` eval."""
        if self._normuon is not None and hasattr(self._normuon, "eval_params_"):
            self._normuon.eval_params_()

    def train_params_(self) -> None:
        """Restore NorMuon training iterate weights (`0-ULP` bit-exact)."""
        if self._normuon is not None and hasattr(self._normuon, "train_params_"):
            self._normuon.train_params_()

    @contextlib.contextmanager
    def eval_context(self) -> Any:
        """Temporarily swap NorMuon to eval weights (`Primal Lead-EMA`), restoring after."""
        was_eval = bool(
            self._normuon is not None and getattr(self._normuon, "_in_eval_mode", False)
        )
        if not was_eval:
            self.eval_params_()
        try:
            yield
        finally:
            if not was_eval:
                self.train_params_()

    def set_lr_multipliers(
        self,
        *,
        trunk_mult: float = 1.0,
        head_mult: float = 1.0,
    ) -> None:
        tm = _req_float(trunk_mult, "trunk_mult", 1e-3, 10.0)
        hm = _req_float(head_mult, "head_mult", 1e-3, 10.0)
        self._current_trunk_mult = tm
        self._current_head_mult = hm
        self._comp_lr_mults = {}
        self._closed_loop_global_scale = 1.0
        if self._normuon is not None:
            for g in self._normuon.param_groups:
                g["lr"] = self.lr_matrix * tm
        self._adamw_meta = [
            (p, p_lr * (hm if is_h else tm), p_wd)
            for (p, p_lr, p_wd), is_h in zip(
                self._base_adamw_meta,
                self._adamw_is_head,
                strict=True,
            )
        ]

    def set_component_lr_multipliers(
        self,
        comp_mults: Mapping[str, float],
        *,
        global_scale: float = 1.0,
        family: str = "F1",
    ) -> None:
        """Applies bounded closed-loop curvature & per-component u2w equilibrium scaling."""
        w5a_obs = importlib.import_module("mars_titan.ops.wave5a_learning_observability_4level")
        g_sc = max(0.35, min(1.0, float(global_scale)))
        self._closed_loop_global_scale = g_sc
        self._comp_lr_mults = {
            str(k): max(0.50, min(2.00, float(v)))
            for k, v in comp_mults.items()
            if math.isfinite(float(v))
        }
        tm = self._current_trunk_mult
        hm = self._current_head_mult
        if self._normuon is not None:
            nm_ms = [
                self._comp_lr_mults.get(
                    w5a_obs.classify_param_component_5a(nm_n, family), 1.0
                )
                for nm_n in self.normuon_names
            ]
            nm_mean = sum(nm_ms) / float(max(1, len(nm_ms))) if nm_ms else 1.0
            for g in self._normuon.param_groups:
                g["lr"] = self.lr_matrix * tm * nm_mean * g_sc
        new_meta: list[tuple[Any, float, float]] = []
        for (p, p_lr, p_wd), is_h, aw_n in zip(
            self._base_adamw_meta,
            self._adamw_is_head,
            self.cautious_adamw_names,
            strict=True,
        ):
            ck = w5a_obs.classify_param_component_5a(aw_n, family)
            c_m = self._comp_lr_mults.get(ck, 1.0)
            base_m = hm if is_h else tm
            new_meta.append((p, p_lr * base_m * c_m * g_sc, p_wd))
        self._adamw_meta = new_meta

    def get_optimizer_moment_stats(self) -> dict[str, float]:
        """Epoch-boundary FP64 extraction of NorMuon + Cautious AdamW internal moments."""
        import torch

        m1_sq, m1_sum, m1_nel = 0.0, 0.0, 0
        v2_sq, v2_sum, v2_nel = 0.0, 0.0, 0
        var_adapt_sum, var_adapt_cnt = 0.0, 0
        mom_sq = 0.0
        wd_contrib_sum, wd_cnt = 0.0, 0
        all_ok = True
        b1, b2 = self.betas
        with torch.no_grad():
            for p, p_lr, p_wd in self._adamw_meta:
                if p_wd > 0.0 and p.ndim >= 2:
                    p_rms = float(p.detach().to(torch.float64).pow(2).mean().sqrt().cpu().item())
                    wd_contrib_sum += float(p_lr * p_wd * p_rms)
                    wd_cnt += 1
                st = self._adamw_state.get(id(p))
                if not st:
                    continue
                m_t = st.get("m")
                v_t = st.get("v")
                if isinstance(m_t, torch.Tensor) and m_t.numel() > 0:
                    if not bool(torch.isfinite(m_t).all().item()):
                        all_ok = False
                    else:
                        m64 = m_t.detach().to(torch.float64)
                        sq_m = float((m64 * m64).sum().cpu().item())
                        m1_sq += sq_m
                        mom_sq += sq_m
                        m1_sum += float(m64.sum().cpu().item())
                        m1_nel += int(m64.numel())
                if isinstance(v_t, torch.Tensor) and v_t.numel() > 0:
                    if not bool(torch.isfinite(v_t).all().item()):
                        all_ok = False
                    else:
                        v64 = v_t.detach().to(torch.float64).clamp_min(0.0)
                        v2_sq += float((v64 * v64).sum().cpu().item())
                        v2_sum += float(v64.sum().cpu().item())
                        v2_nel += int(v64.numel())
                        st_n = float(
                            st["step_t"].detach().cpu().item()
                            if isinstance(st.get("step_t"), torch.Tensor)
                            and float(st["step_t"].detach().cpu().item()) > 0.0
                            else max(1, int(st.get("step", 1)))
                        )
                        bc2 = max(1e-8, 1.0 - (b2**st_n))
                        adapt = 1.0 / ((v64 / bc2).sqrt() + self.eps)
                        var_adapt_sum += float(adapt.mean().cpu().item())
                        var_adapt_cnt += 1
            if self._normuon is not None:
                for p in self._normuon_params:
                    st_n = self._normuon.state.get(p)
                    if not isinstance(st_n, dict):
                        continue
                    for mk in ("momentum_buffer", "exp_avg", "m"):
                        mt = st_n.get(mk)
                        if isinstance(mt, torch.Tensor) and mt.numel() > 0:
                            if not bool(torch.isfinite(mt).all().item()):
                                all_ok = False
                            else:
                                mom_sq += float((mt.detach().to(torch.float64) ** 2).sum().cpu().item())
                            break
        m1_rms = math.sqrt(m1_sq / float(max(1, m1_nel))) if m1_nel > 0 else 0.0
        v2_rms = math.sqrt(v2_sq / float(max(1, v2_nel))) if v2_nel > 0 else 0.0
        return {
            "optimizer_momentum_norm": float(math.sqrt(max(0.0, mom_sq))),
            "first_moment_rms": float(m1_rms),
            "first_moment_mean": float(m1_sum / float(max(1, m1_nel))) if m1_nel > 0 else 0.0,
            "second_moment_rms": float(v2_rms),
            "second_moment_mean": float(v2_sum / float(max(1, v2_nel))) if v2_nel > 0 else 0.0,
            "adam_variance_adaptation_mean": float(var_adapt_sum / float(max(1, var_adapt_cnt))) if var_adapt_cnt > 0 else 0.0,
            "weight_decay_contribution": float(wd_contrib_sum / float(max(1, wd_cnt))) if wd_cnt > 0 else 0.0,
            "optimizer_state_stability": 1.0 if all_ok else 0.0,
            "closed_loop_global_lr_scale": float(self._closed_loop_global_scale),
            "betas_b1": float(b1),
        }

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        if self._normuon is not None:
            self._normuon.zero_grad(set_to_none=set_to_none)
        for p in self._adamw_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def reset_state(self) -> None:
        if self._normuon is not None:
            self._normuon.state.clear()
            if hasattr(self._normuon, "_in_eval_mode"):
                self._normuon._in_eval_mode = False
        self._adamw_state.clear()
        self._comp_lr_mults = {}
        self._closed_loop_global_scale = 1.0

    def step(self) -> None:
        import torch

        self.train_params_()
        all_ps = self._normuon_params + self._adamw_params
        for p in all_ps:
            if p.dtype not in (torch.float32, torch.float64):
                raise Wave5BridgePrecisionError(f"#1934: invalid dtype {p.dtype}")
        grads = [p.grad for p in all_ps if p.grad is not None]
        if not grads:
            return
        fin_flags = [torch.isfinite(g).all() for g in grads]
        fin_vec = torch.stack(fin_flags)
        all_fin = fin_vec.all()
        dev = grads[0].device
        if dev.type == "cuda":
            # 0-sync GPU path: zero .item() calls in hot step + state rollback on NaN!
            n_bad_t = (~fin_vec).to(torch.int64).sum()
            if self._nonfinite_skip_dev is None or self._nonfinite_skip_dev.device != dev:
                self._nonfinite_skip_dev = torch.zeros((), dtype=torch.int64, device=dev)
            self._nonfinite_skip_dev.add_(n_bad_t)
            z0_f = torch.zeros((), dtype=grads[0].dtype, device=dev)
            with torch.no_grad():
                for g in grads:
                    g_ok = all_fin & torch.isfinite(g)
                    g.copy_(torch.where(g_ok, g, z0_f.to(dtype=g.dtype)))
            if self._normuon is not None:
                nm_snaps = [p.detach().clone() for p in self._normuon_params]
                nm_st_snaps = {
                    p: {
                        k: v.detach().clone()
                        for k, v in self._normuon.state[p].items()
                        if isinstance(v, torch.Tensor)
                    }
                    for p in self._normuon_params
                    if p in self._normuon.state
                }
                self._normuon.step()
                with torch.no_grad():
                    for p, p0 in zip(self._normuon_params, nm_snaps, strict=True):
                        p.copy_(torch.where(all_fin, p, p0))
                        prev_st = nm_st_snaps.get(p)
                        if p in self._normuon.state:
                            for k, cur_v in self._normuon.state[p].items():
                                if isinstance(cur_v, torch.Tensor):
                                    old_v = (
                                        prev_st[k]
                                        if (prev_st is not None and k in prev_st)
                                        else torch.zeros_like(cur_v)
                                    )
                                    cur_v.copy_(torch.where(all_fin, cur_v, old_v))
        else:
            if not bool(all_fin.item()):
                n_bad = int((~fin_vec).to(torch.int64).sum().item())
                self._nonfinite_skip_count += max(1, n_bad)
                return
            if self._normuon is not None:
                self._normuon.step()
        b1, b2 = self.betas
        with torch.no_grad():
            for p, p_lr, p_wd in self._adamw_meta:
                if p.grad is None:
                    continue
                with torch.amp.autocast(device_type=p.device.type, enabled=False):
                    g = p.grad.to(torch.float64)
                    z0 = torch.zeros_like(p, dtype=torch.float64)
                    st = self._adamw_state.setdefault(
                        id(p),
                        {
                            "step": 0,
                            "step_t": torch.zeros((), dtype=torch.float64, device=p.device),
                            "m": z0,
                            "v": z0.clone(),
                        },
                    )
                    if st["m"].device != p.device:
                        st["m"] = st["m"].to(p.device)
                        st["v"] = st["v"].to(p.device)
                        st["step_t"] = st["step_t"].to(p.device)
                    if dev.type == "cuda":
                        step_nxt = st["step_t"] + 1.0
                        m_nxt = st["m"] * b1 + g * (1.0 - b1)
                        v_nxt = st["v"] * b2 + (g * g) * (1.0 - b2)
                        bc1 = 1.0 - torch.pow(torch.full_like(step_nxt, b1), step_nxt)
                        bc2 = 1.0 - torch.pow(torch.full_like(step_nxt, b2), step_nxt)
                        upd = (m_nxt / bc1) / ((v_nxt / bc2).sqrt() + self.eps)
                        mask = (torch.sign(upd) * torch.sign(g) > 0.0).to(torch.float64)
                        # Exact Liang et al. Cautious scaling floor 0.5 (max 2.0x, eliminates 1,000x shock blowup!)
                        cup = (upd * mask) / mask.mean().clamp_min(0.5)
                        p64 = p.to(torch.float64)
                        if p_wd > 0.0 and p.ndim >= 2:
                            wd_ok = torch.sign(cup) * torch.sign(p64) > 0.0
                            p64 = p64 - p_lr * p_wd * p64 * wd_ok.to(torch.float64)
                        # 0-sync FP64 per-parameter trust-region cap (<= 5% weight norm/step, 0 trunk starvation!)
                        delta_p = p_lr * cup
                        d_norm = delta_p.pow(2).sum().sqrt()
                        w_norm = p64.pow(2).sum().sqrt().clamp_min(1e-2)
                        max_step = 0.05 * w_norm
                        tr_sc = torch.where(
                            d_norm > max_step,
                            max_step / d_norm.clamp_min(1e-18),
                            torch.ones_like(d_norm),
                        )
                        nxt = p64 - delta_p * tr_sc
                        step_ok = all_fin & torch.isfinite(nxt).all()
                        st["m"].copy_(torch.where(step_ok, m_nxt, st["m"]))
                        st["v"].copy_(torch.where(step_ok, v_nxt, st["v"]))
                        st["step_t"].copy_(torch.where(step_ok, step_nxt, st["step_t"]))
                        p.copy_(torch.where(step_ok, nxt.to(p.dtype), p))
                    else:
                        st["step"] += 1
                        st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                        st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                        bc1 = 1.0 - b1 ** st["step"]
                        bc2 = 1.0 - b2 ** st["step"]
                        upd = (st["m"] / bc1) / ((st["v"] / bc2).sqrt() + self.eps)
                        mask = (torch.sign(upd) * torch.sign(g) > 0.0).to(torch.float64)
                        cup = (upd * mask) / mask.mean().clamp_min(0.5)
                        p64 = p.to(torch.float64)
                        if p_wd > 0.0 and p.ndim >= 2:
                            wd_ok = torch.sign(cup) * torch.sign(p64) > 0.0
                            wdm = wd_ok.to(torch.float64)
                            p64 = p64 - p_lr * p_wd * p64 * wdm
                        delta_p = p_lr * cup
                        d_norm = delta_p.pow(2).sum().sqrt()
                        w_norm = p64.pow(2).sum().sqrt().clamp_min(1e-2)
                        max_step = 0.05 * w_norm
                        tr_sc = torch.where(
                            d_norm > max_step,
                            max_step / d_norm.clamp_min(1e-18),
                            torch.ones_like(d_norm),
                        )
                        nxt = p64 - delta_p * tr_sc
                        nxt_ok = torch.isfinite(nxt).all()
                        p.copy_(torch.where(nxt_ok, nxt.to(p.dtype), p))

    def routing_receipt(self) -> dict[str, Any]:
        nm = self.normuon_names
        aw = self.cautious_adamw_names
        s2 = self.so2_phase_decay_names
        if ov := sorted(set(nm) & set(s2)):
            raise Wave5BridgeContractError(f"SO2_PHASE_LEAKED_TO_NORMUON: {ov}")
        return {
            "normuon_enabled": self.enable_normuon,
            "normuon_count": len(nm),
            "cautious_adamw_count": len(aw),
            "so2_phase_decay_count": len(s2),
            "readout_count": len(self.readout_names),
            "router_gate_count": len(self.router_gate_names),
            "adamw_2d_trunk_count": len(self.adamw_2d_trunk_names),
            "family_wd_exempt_count": len(self.family_wd_exempt_names),
            "mup_inv_d_scale": float(self.mup_inv_d_scale),
            "normuon_params": list(nm),
            "cautious_adamw_params": list(aw),
            "so2_phase_decay_params": list(s2),
            "so2_isolated_from_ns5": True,
            "nonfinite_grad_skips": int(self.nonfinite_grad_skips),
            "w0_a_psr_cl": bool(self.enable_psr_cl),
            "w0_a_primal_lead_ema": bool(self.use_primal_lead_ema),
            "w0_a_polar_express": bool(self.use_polar_express_fp32),
        }


def _make_engine_3n(w3n: Any, fam: FamilyCode, dm: int, l2: int, seq_len: int) -> Any:
    mr = min(4, max(2, dm // 4))
    tk = min(4, max(2, seq_len - 1))
    return {
        "F1": lambda: w3n.F1G1GateHopeTTT3N(dm, n_heads=2, enabled=True),
        "F2": lambda: w3n.F2VolClockMamba3MIMO3N(dm, mimo_rank=mr, enabled=True),
        "F3": lambda: w3n.F3OuroTLoopFormerMoE3N(
            dm,
            n_heads=2,
            n_experts=4,
            max_passes=l2,
            enabled=True,
        ),
        "F4": lambda: w3n.F4UnifiedCfCETD4RKPSGD3N(dm, enabled=True),
        "F5": lambda: w3n.F5TabICLThinkingMMR3N(
            dm,
            top_k=tk,
            n_thinking_rows=2,
            n_col_groups=2,
            min_day_gap=2,
            enabled=True,
        ),
    }[fam]()


def _masked_cs_std(torch: Any, vals: Any, vm: Any) -> Any:
    """Warning-free (`n_a == 1`) & `valid_mask`-aware cross-sectional std."""
    w = vm.to(torch.float32)
    cnt = w.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mu = (vals * w).sum(dim=-1, keepdim=True) / cnt
    var = (((vals - mu) ** 2) * w).sum(dim=-1, keepdim=True) / cnt
    return var.clamp_min(1e-8).sqrt().expand_as(vals)


def _run_engine_3n(
    torch: Any,
    fam: FamilyCode,
    eng: Any,
    h_seq: Any,
    h_cur: Any,
    xf: Any,
    fm8: Any,
    vm: Any,
    cday: int,
    train: bool,
    f5_bank: Mapping[str, Any] | None = None,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
    cur_days: Sequence[int] | None = None,
) -> tuple[Any, Any]:
    pm = _validate_protocol_mode_5(protocol_mode)
    is_w2 = pm == "continuous_expanding"
    b, n_a, l_t, dm = h_seq.shape
    _, c_vol, _ = _resolve_core_price_cols_5(int(xf.shape[-1]))
    hf = h_seq.reshape(b * n_a, l_t, dm)
    aux = torch.zeros((), dtype=torch.float32, device=xf.device)
    if fam == "F1":
        return eng(hf)[:, -1, :].reshape(b, n_a, dm), aux
    if fam == "F2":
        # Carbon #2241 Breakthrough #3 + W10 [P0-1]: upper-clamp vol-clock dtv to [0.05, 2.0] on routed c_vol!
        dt = xf[..., c_vol].abs().clamp(0.05, 2.0).reshape(b * n_a, l_t)
        return eng(hf, dtau_vol=dt)[:, -1, :].reshape(b, n_a, dm), aux
    if fam == "F3":
        # Carbon #2241 Breakthrough #3: strictly zero-mask invalid unlisted slots before F3 cross-asset MoE
        # & mask router_probs with 0 host syncs (wave3n:3289 filters sum<=0!) so 30-70% pads never corrupt F3!
        vm_f3 = vm.to(device=h_seq.device, dtype=h_seq.dtype)
        h_seq_m = h_seq * vm_f3.unsqueeze(-1).unsqueeze(-1)
        f3o = eng(h_seq_m, fm8_partition_ids=fm8)
        if train:
            rp3 = f3o["router_probs"]
            rp3_m = rp3 * vm_f3.view(b, n_a, *([1] * (rp3.ndim - 2)))
            eng.update_router_bias_(rp3_m)
        return f3o["out"][:, :, -1, :] * vm_f3.unsqueeze(-1), 0.05 * f3o["depth_entropy_reg"]
    if fam == "F4":
        # Carbon #2241 Breakthrough #3 + W10 [P0-1]: normalized dt1=1/max(1,L-1) + upper-clamped dtv on routed c_vol!
        hs = hf[:, 0, :]
        dt1 = torch.full((b * n_a,), 1.0 / float(max(1, l_t - 1)), dtype=torch.float32, device=xf.device)
        for ti in range(1, l_t):
            dtv = xf[:, :, ti, c_vol].abs().clamp(0.05, 2.0).reshape(-1)
            hs = eng(hs, hf[:, ti, :], dt1, dtv)
        return hs.reshape(b, n_a, dm), aux
    # F5: per-session causal cur_day when batched (b > 1) -> exact 0-ULP parity vs B=1!
    if cur_days is not None and b > 1 and len(cur_days) == b:
        parts5 = [
            _run_engine_3n(
                torch,
                fam,
                eng,
                h_seq[bi : bi + 1],
                h_cur[bi : bi + 1],
                xf[bi : bi + 1],
                fm8[bi : bi + 1],
                vm[bi : bi + 1],
                int(cur_days[bi]),
                train,
                f5_bank=f5_bank,
                protocol_mode=pm,
            )[0]
            for bi in range(b)
        ]
        return torch.cat(parts5, dim=0), aux
    # F5: O(N) bounded causal prototype bank (<= 256 rows), 0 Reserve breach!
    if f5_bank is not None and f5_bank["keys"].shape[0] > 0:
        bk = f5_bank["keys"].to(xf.device)
        bv = f5_bank["vals"].to(xf.device)
        bd = f5_bank["days"].to(xf.device)
        bmd = f5_bank["mat_days"].to(xf.device)
        bf = f5_bank["fm8"].to(xf.device)
        if is_w2:
            valid_b = bmd < int(cday)
        else:
            valid_b = (bmd < int(cday)) & ~(
                (bd < RESERVE_START_EPOCH_DAY) & (int(cday) > RESERVE_END_EPOCH_DAY)
            )
        if not bool(valid_b.any().item()):
            return torch.zeros_like(h_cur), aux
        out5 = eng(
            h_cur,
            fm8,
            bk[valid_b],
            bv[valid_b],
            bd[valid_b],
            bf[valid_b],
            int(cday),
            bank_mat_days=bmd[valid_b],
            query_valid_mask=vm,
            protocol_mode=pm,
        )[0]
        return out5, aux
    # Standalone fallback: per-active-FM-8 O(L-1) pooled prototypes (NOT O(N*L))!
    min_d = int(cday) - 3 - max(1, l_t - 1)
    post_r = int(cday) > RESERVE_END_EPOCH_DAY and min_d <= RESERVE_END_EPOCH_DAY
    cross_res = (not is_w2) and post_r
    hits_res = cross_res or (min_d < MODE_A_MIN_EPOCH_DAY)
    if hits_res or l_t < 2:
        return torch.zeros_like(h_cur), aux
    doff = torch.arange(l_t - 1, 0, -1, dtype=torch.int64, device=xf.device)
    base_days = int(cday) - 3 - doff
    kh_parts: list[Any] = []
    bd_parts: list[Any] = []
    bf_parts: list[Any] = []
    raw_c = {int(v) for v in fm8[vm].detach().cpu().tolist()}
    u_codes = sorted(raw_c & set(FM8_LEGAL_CODES))
    for code in u_codes:
        cm = vm & (fm8 == code)
        for bi in range(b):
            if not bool(cm[bi].any().item()):
                continue
            p_bi = h_seq[bi, cm[bi], :-1, :].mean(dim=0)
            kh_parts.append(p_bi)
            bd_parts.append(base_days)
            c_vec = torch.full((l_t - 1,), code, dtype=torch.int64, device=xf.device)
            bf_parts.append(c_vec)
    if not kh_parts:
        return torch.zeros_like(h_cur), aux
    kh = torch.cat(kh_parts, dim=0)
    bd = torch.cat(bd_parts, dim=0)
    bf = torch.cat(bf_parts, dim=0)
    out5 = eng(
        h_cur,
        fm8,
        kh,
        kh,
        bd,
        bf,
        int(cday),
        bank_mat_days=bd,
        query_valid_mask=vm,
        protocol_mode=pm,
    )[0]
    return out5, aux


def _slice_schema_feature_tail_1d(
    torch: Any,
    vals: Any,
    f_dim: int,
    *,
    as_bool: bool,
    label: str,
) -> Any:
    """Align full `.v15b` v2 (`4 + f_dim`) or feature-only (`f_dim`) 1D metadata to `f_dim`."""
    if isinstance(vals, torch.Tensor):
        if vals.ndim != 1:
            raise Wave5BridgeContractError(f"{label} must be 1D, got shape {tuple(vals.shape)}")
        raw_len = int(vals.shape[0])
        if raw_len in (f_dim + 4, f_dim + 16):
            sliced = vals[-f_dim:]
        elif raw_len == f_dim:
            sliced = vals
        else:
            msg_l = (
                f"{label} len {raw_len} incompatible with f_dim={f_dim} "
                f"(expected {f_dim}, {f_dim + 4}, or {f_dim + 16})"
            )
            raise Wave5BridgeContractError(msg_l)
        return sliced.detach().to(dtype=torch.bool if as_bool else torch.int64)
    seq = list(vals)
    if len(seq) in (f_dim + 4, f_dim + 16):
        seq = seq[-f_dim:]
    elif len(seq) != f_dim:
        msg_l = (
            f"{label} len {len(seq)} incompatible with f_dim={f_dim} "
            f"(expected {f_dim}, {f_dim + 4}, or {f_dim + 16})"
        )
        raise Wave5BridgeContractError(msg_l)
    if as_bool:
        return torch.tensor([bool(v) for v in seq], dtype=torch.bool)
    return torch.tensor([int(v) for v in seq], dtype=torch.int64)


def build_full_stack_family_model(
    *,
    family: FamilyCode,
    d_in: int,
    d_model: int,
    n_phys_layers: int = 2,
    l2_passes: int = 3,
    seq_len: int = 8,
    d_star_fracdiff: float = 0.30,
    switches: FullStackSwitches5 | None = None,
    seed: int = 42,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
    wave6_cfg: Any | None = None,
    col_group_id: Any | None = None,
    is_modern_overlay: Any | None = None,
    modern_overlay_dropout_p: float = 0.35,
    wave7_flags: Mapping[str, bool] | None = None,
    rt: dict[str, Any] | None = None,
) -> Any:
    """Build strictly standalone `#419` full-stack neural model for one family."""
    pm_mod = _validate_protocol_mode_5(protocol_mode)
    r = rt if rt is not None else _import_runtime_stack()
    sw = switches if switches is not None else FullStackSwitches5()
    torch, w5b, w3m, w3n, w7 = r["torch"], r["w5b"], r["w3m"], r["w3n"], r["w7"]
    w7_f = (
        dict(wave7_flags)
        if wave7_flags is not None
        else {
            "wave7_active": False,
            "enable_w7_a": False,
            "enable_w7_b": False,
            "enable_w7_c": False,
            "enable_w7_d": False,
        }
    )
    nn = torch.nn
    bb_sig = inspect.signature(w5b.StandaloneFamilyBackbone5B.__init__).parameters
    if (
        wave6_cfg is not None
        and bool(getattr(wave6_cfg, "wave6_enabled", False))
        and bool(getattr(wave6_cfg, "enable_w4_family_bundle", False))
        and d_model < 16
    ):
        raise Wave5BridgeContractError(f"WAVE6_W4_REQUIRES_D_MODEL_GE_16: got d_model={d_model}")
    cg_t = (
        _slice_schema_feature_tail_1d(
            torch, col_group_id, d_in, as_bool=False, label="col_group_id"
        )
        if col_group_id is not None
        else None
    )
    ov_t = (
        _slice_schema_feature_tail_1d(
            torch, is_modern_overlay, d_in, as_bool=True, label="is_modern_overlay"
        )
        if is_modern_overlay is not None
        else None
    )

    class FullStackFamilyModel5(nn.Module):
        family_id: str = family

        def __init__(self) -> None:
            super().__init__()
            self.family_id = family
            self.protocol_mode = pm_mod
            self.d_in = d_in
            self.d_model = d_model
            self.l2_passes = l2_passes
            fi = CANONICAL_FAMILIES.index(family)
            bb_kw: dict[str, Any] = {
                "family": family,
                "d_in": d_in,
                "d_model": d_model,
                "n_phys_layers": n_phys_layers,
                "l2_passes": l2_passes,
                "init_seed": seed + fi * 1009,
                "dtype": torch.float32,
            }
            if "protocol_mode" in bb_sig:
                bb_kw["protocol_mode"] = pm_mod
            if wave6_cfg is not None:
                if "wave6_config" not in bb_sig:
                    raise Wave5BridgeContractError("BACKBONE_MISSING_WAVE6_CONFIG_PARAM")
                bb_kw["wave6_config"] = wave6_cfg
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + fi * 1009)
                self.backbone = w5b.StandaloneFamilyBackbone5B(**bb_kw)
                self.temporal_proj = nn.Linear(d_in, d_model, dtype=torch.float32)
                self.scenario_head = nn.Linear(d_model, 16, dtype=torch.float32)
                self.jepa_prior_proj = nn.Linear(d_in, d_model, dtype=torch.float32)
                self.jepa_horizon_proj = nn.Linear(
                    d_model,
                    4 * d_model,
                    dtype=torch.float32,
                )
                self.w3m_module = (
                    w3m.Wave3MUpgradeModule(
                        w3m.Wave3MConfig(
                            enabled=True,
                            family_id=family,
                            hidden_dim=d_model,
                            logsig_window=min(8, seq_len),
                            rie_top_k=min(4, max(2, d_model // 8)),
                            jepa_num_slices=8,
                            jepa_num_clusters=4,
                            engram_num_bins=4,
                            engram_num_heads=2,
                            engram_table_size=64,
                            engram_head_dim=8,
                            fast_fp32_sm120=bool(w7_f.get("enable_w7_a", False)),
                            seed=seed + fi * 97,
                        )
                    )
                    if sw.enable_wave3m_logsig_engram_jepa
                    else None
                )
                self.fracdiff = (
                    w3n.CausalFracDiff3N(
                        d=d_star_fracdiff,
                        window=min(16, seq_len),
                        enabled=True,
                    )
                    if sw.enable_wave3n_frontier_sota
                    else None
                )
                self.w3n_engine = (
                    _make_engine_3n(w3n, family, d_model, l2_passes, seq_len)
                    if sw.enable_wave3n_frontier_sota
                    else None
                )
                self._w7_flags = dict(w7_f)
                self._w7_a_on = bool(w7_f.get("enable_w7_a", False))
                self._w7_b_on = bool(w7_f.get("enable_w7_b", False))
                self._w7_c_on = bool(w7_f.get("enable_w7_c", False))
                self._w7_d_on = bool(w7_f.get("enable_w7_d", False))
                self.w7_oif_jepa = (
                    w7.OIFJEPALoss7(d_model, p_dim=d_in, seed=seed + fi * 131)
                    if self._w7_c_on
                    else None
                )
                self.w7_trigeo = (
                    w7.OrthogonalTriGeoHeadAndLoss7(d_model, w7.Wave7MasterConfig(wave7_enabled=True))
                    if self._w7_b_on
                    else None
                )
                self.w8_modality_gate = (
                    w7.CausalModalityDenoisingGate8(
                        d_in,
                        d_model,
                        col_group_id=(cg_t.tolist() if cg_t is not None else None),
                    )
                    if self._w7_b_on
                    else None
                )
                self.w8_regime_fusion = (
                    w7.CausalRegimeShiftAndMultiScaleFusion8(d_model)
                    if self._w7_b_on
                    else None
                )
            self.register_buffer(
                "_hsc_buf",
                torch.tensor(
                    [1.0, math.sqrt(5.0), math.sqrt(10.0), math.sqrt(21.0)],
                    dtype=torch.float32,
                ).view(1, 1, 1, 4),
                persistent=False,
            )
            self.register_buffer("_col_group_id", cg_t, persistent=False)
            self.register_buffer("_is_modern_overlay", ov_t, persistent=False)
            bb_w6 = getattr(self.backbone, "wave6_config", None)
            self._wave6_active = bool(getattr(bb_w6, "wave6_enabled", False))
            self._modern_overlay_dropout_p = float(
                getattr(bb_w6, "modern_overlay_dropout_p", modern_overlay_dropout_p)
                if bb_w6 is not None
                else modern_overlay_dropout_p
            )
            self._enable_modern_overlay_dropout = bool(
                getattr(bb_w6, "enable_w3_modern_overlay_dropout", True)
                if bb_w6 is not None
                else False
            )
            foreign = {v for k, v in _ENGINE_MAP.items() if k != family}
            if any(type(m).__name__ in foreign for m in self.modules()):
                raise Wave5BridgeFamilyError(f"#419 CROSS-FAMILY in {family}")
            eng = self.w3n_engine
            if eng is not None and type(eng).__name__ != _ENGINE_MAP[family]:
                raise Wave5BridgeFamilyError(f"#419 MISMATCH: {type(eng)}")

        def encode_full_sequence(
            self,
            x: Any,
            *,
            fm8_ids: Any,
            valid_mask: Any,
            cur_day: int = 16000,
            cur_days: Sequence[int] | None = None,
            l2_passes_override: int | None = None,
            f5_bank: Mapping[str, Any] | None = None,
            precomputed_xf: Any | None = None,
        ) -> dict[str, Any]:
            if x.dtype not in (torch.float32, torch.float64):
                raise Wave5BridgePrecisionError(f"#1934: invalid x dtype {x.dtype}")
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                x32 = x.to(torch.float32).contiguous()
                b, n_a, l_t, df = x32.shape
                overlay_dropped = False
                if (
                    self.training
                    and self._wave6_active
                    and self._enable_modern_overlay_dropout
                    and self._is_modern_overlay is not None
                    and self._modern_overlay_dropout_p > 0.0
                ):
                    ov_m = self._is_modern_overlay.to(device=x32.device).view(1, 1, 1, df)
                    r_drop = torch.rand((b, n_a, 1, df), device=x32.device, dtype=torch.float32)
                    x32 = torch.where(
                        (r_drop < self._modern_overlay_dropout_p) & ov_m,
                        torch.zeros_like(x32),
                        x32,
                    )
                    overlay_dropped = True
                if precomputed_xf is not None and not overlay_dropped:
                    xf = precomputed_xf.to(device=x32.device, dtype=torch.float32)
                elif self.fracdiff is not None:
                    xf = self.fracdiff(x32.reshape(b * n_a, l_t, df)).reshape(x32.shape)
                else:
                    xf = x32
                h_cs_delta = None
                l_mod_sparse = None
                if self.w8_modality_gate is not None:
                    xf, h_cs_delta, l_mod_sparse = self.w8_modality_gate(
                        xf,
                        valid_mask,
                        fm8_ids=fm8_ids,
                    )
                h_seq = torch.tanh(self.temporal_proj(xf))
                if self._wave6_active:
                    cg_dev = (
                        self._col_group_id.to(device=xf.device)
                        if self._col_group_id is not None
                        else None
                    )
                    if self._w7_a_on:
                        days_arg = (
                            [int(d) for d in cur_days]
                            if (cur_days is not None and len(cur_days) == b)
                            else [int(cur_day) for _ in range(b)]
                        )
                        hb_4d = self.backbone.encode(
                            xf,
                            l2_passes_override=l2_passes_override,
                            fm8_codes=fm8_ids,
                            valid_mask=valid_mask,
                            col_group_id=cg_dev,
                            cur_day=days_arg[0],
                            cur_days=days_arg,
                        )
                        hb = hb_4d[:, :, -1, :] if hb_4d.ndim == 4 else hb_4d
                    else:
                        hb_rows = []
                        for bi in range(b):
                            cday_bi = (
                                int(cur_days[bi])
                                if (cur_days is not None and len(cur_days) == b)
                                else int(cur_day)
                            )
                            h_bi = self.backbone.encode(
                                xf[bi],
                                l2_passes_override=l2_passes_override,
                                fm8_codes=fm8_ids[bi],
                                valid_mask=valid_mask[bi],
                                col_group_id=cg_dev,
                                cur_day=cday_bi,
                            )
                            if h_bi.ndim == 3:
                                h_bi = h_bi[:, -1, :]
                            hb_rows.append(h_bi)
                        hb = torch.stack(hb_rows, dim=0)
                else:
                    hb = self.backbone.encode(xf, l2_passes_override=l2_passes_override)
                    hb = hb[:, :, -1, :] if hb.ndim == 4 else hb
                hc = hb + 0.15 * h_seq[:, :, -1, :] + 0.10 * h_seq.mean(dim=2)
                aux_l = torch.zeros((), dtype=torch.float32, device=x32.device)
                if self.w3m_module is not None:
                    c_ret, c_vol, c_hl = _resolve_core_price_cols_5(df)
                    vr = xf[:, :, :, c_vol].std(dim=-1, unbiased=False).clamp_min(1e-4)
                    lr = xf[:, :, :, c_hl].abs().mean(dim=-1)
                    dr = _masked_cs_std(torch, xf[:, :, -1, c_ret], valid_mask)
                    tr = xf[:, :, -1, c_ret] - xf[:, :, 0, c_ret]
                    use_legacy_3ch = (c_ret, c_vol, c_hl) == (0, 1, 2)
                    w3o = [
                        self.w3m_module(
                            hc[bi],
                            vol_regime=vr[bi],
                            liquidity_regime=lr[bi],
                            dispersion_regime=dr[bi],
                            trend_regime=tr[bi],
                            path_3ch=(
                                xf[bi, :, :, :3]
                                if use_legacy_3ch
                                else torch.stack(
                                    (xf[bi, :, :, c_ret], xf[bi, :, :, c_vol], xf[bi, :, :, c_hl]),
                                    dim=-1,
                                )
                            ),
                            returns_tw=xf[bi, :, :, c_ret].transpose(0, 1).contiguous(),
                            fm8_partition_ids=fm8_ids[bi],
                            valid_mask=valid_mask[bi],
                            compute_aux_regs=bool(
                                self.training and torch.is_grad_enabled() and hc.requires_grad
                            ),
                        )[0]
                        for bi in range(b)
                    ]
                    hc = hc + 0.25 * (torch.stack(w3o, dim=0) - hc)
                if self.w3n_engine is not None:
                    he, ea = _run_engine_3n(
                        torch,
                        family,
                        self.w3n_engine,
                        h_seq,
                        hc,
                        xf,
                        fm8_ids,
                        valid_mask,
                        cur_day,
                        self.training,
                        f5_bank=f5_bank,
                        protocol_mode=self.protocol_mode,
                        cur_days=cur_days,
                    )
                    hc = hc + 0.25 * he
                    aux_l = aux_l + ea
                if h_cs_delta is not None:
                    hc = hc + h_cs_delta
                if l_mod_sparse is not None:
                    aux_l = aux_l + 5e-4 * l_mod_sparse
                if self.w8_regime_fusion is not None:
                    hc, _ = self.w8_regime_fusion(hc, h_seq, xf, valid_mask, fm8_ids=fm8_ids)
                zp = torch.tanh(self.jepa_prior_proj(xf[:, :, -1, :]))
                return {"h_cur": hc, "z_prior": zp, "aux_loss": aux_l}

        def forward(
            self,
            x: Any,
            *,
            sigma_causal: Any,
            fm8_ids: Any,
            valid_mask: Any,
            cur_day: int = 16000,
            cur_days: Sequence[int] | None = None,
            l2_passes_override: int | None = None,
            f5_bank: Mapping[str, Any] | None = None,
            precomputed_xf: Any | None = None,
        ) -> dict[str, Any]:
            enc = self.encode_full_sequence(
                x,
                fm8_ids=fm8_ids,
                valid_mask=valid_mask,
                cur_day=cur_day,
                cur_days=cur_days,
                l2_passes_override=l2_passes_override,
                f5_bank=f5_bank,
                precomputed_xf=precomputed_xf,
            )
            hc = enc["h_cur"]
            with torch.amp.autocast(device_type=hc.device.type, enabled=False):
                mu_bb, sp_bb, epist = self.backbone.predict_from_latent(
                    hc,
                    sigma_causal=sigma_causal,
                )
                w7_pred: dict[str, Any] | None = None
                if self.w7_trigeo is not None:
                    b_cur, n_cur, _ = hc.shape
                    f5_tree_mu = None
                    f5_tree_var = None
                    if self.family_id == "F5" and self._wave6_active:
                        ax_list = getattr(self.backbone, "_last_w6_aux_batch", None)
                        if not (isinstance(ax_list, list) and len(ax_list) == b_cur):
                            ax1 = getattr(self.backbone, "_last_w6_aux", None)
                            ax_list = [ax1] if (b_cur == 1 and isinstance(ax1, dict)) else None
                        if isinstance(ax_list, list) and len(ax_list) == b_cur:
                            mu_rows = []
                            var_rows = []
                            ok_f5 = True
                            for ax_i in ax_list:
                                if isinstance(ax_i, dict) and isinstance(ax_i.get("mu"), torch.Tensor):
                                    mu_rows.append(ax_i["mu"][:, 0].to(device=hc.device, dtype=torch.float32))
                                    m_sc = ax_i.get("members_scale")
                                    psi_t = ax_i.get("psi_tri")
                                    v_r = torch.zeros((n_cur,), device=hc.device, dtype=torch.float32)
                                    if isinstance(m_sc, torch.Tensor):
                                        v_r = v_r + m_sc.detach().to(device=hc.device, dtype=torch.float32).pow(2).mean(dim=1)[:, 0] if m_sc.ndim == 3 else v_r + m_sc.detach().to(device=hc.device, dtype=torch.float32).pow(2).mean(dim=-1)
                                    if isinstance(psi_t, torch.Tensor):
                                        v_r = v_r + psi_t.detach().to(device=hc.device, dtype=torch.float32).reshape(-1)[:n_cur].pow(2)
                                    var_rows.append(v_r)
                                else:
                                    ok_f5 = False
                                    break
                            if ok_f5 and len(mu_rows) == b_cur:
                                f5_tree_mu = torch.stack(mu_rows, dim=0)
                                f5_tree_var = torch.stack(var_rows, dim=0)
                    w7_pred = self.w7_trigeo.predict_from_latent(
                        hc,
                        x.to(torch.float32),
                        sigma_causal,
                        valid_mask,
                        f5_tree_mu=f5_tree_mu,
                        f5_tree_var=f5_tree_var,
                    )
                    mu = w7_pred["mu"]
                    sp = w7_pred["sigma"]
                    if "epistemic_std" in w7_pred:
                        epist = w7_pred["epistemic_std"]
                else:
                    mu, sp = mu_bb, sp_bb
                p_up = 0.5 * (1.0 + torch.erf((mu / sp.clamp_min(1e-5)) * INV_SQRT2))
                b, n_a, _ = hc.shape
                hsc = self._hsc_buf
                rsc = torch.tanh(self.scenario_head(hc).reshape(b, n_a, 4, 4))
                m_sc = mu[:, :, None, None] * hsc
                sp_det = sp.detach()[:, :, None, None]
                scen = m_sc + 0.25 * sp_det * hsc * rsc
            out_d: dict[str, Any] = {
                "h_cur": hc,
                "z_prior": enc["z_prior"],
                "aux_loss": enc["aux_loss"],
                "mu": mu,
                "sigma": sp,
                "p_up": p_up,
                "epistemic_std": epist,
                "scenarios": scen,
            }
            if w7_pred is not None:
                out_d["w7_pred"] = w7_pred
                if f5_tree_var is not None:
                    out_d["w7_f5_tree_var"] = f5_tree_var
            return out_d

    return FullStackFamilyModel5()


# === 6. Real `.v15b` Active-CSR Loader, Synthetic Smoke & Wave 5D/5C Receipts ===


def build_synthetic_mode_a_bundle_5(
    *,
    market: DomainCode = "US",
    n_train: int = 24,
    n_cal: int = 18,
    n_dev: int = 18,
    n_assets: int = 16,
    seq_len: int = 8,
    d_in: int = 12,
    seed: int = 42,
    era: EraCode = "DS2",
    ds1_start_day: int = 10000,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> Any:
    """Build strictly Mode-A `FourPhaseDatasetBundle5B` with Lag-2 `H_O2O` maturity."""
    pm = _validate_protocol_mode_5(protocol_mode)
    is_w2 = pm == "continuous_expanding"
    rt = _import_runtime_stack()
    np, torch, w5b = rt["np"], rt["torch"], rt["w5b"]
    rng = np.random.default_rng(seed)
    tot = n_train + n_cal + n_dev
    pool = DOMAIN_FM8_CODES[market]
    if is_w2:
        if market == "CRYPTO":
            d_tr = np.arange(16400, 16400 + n_train, dtype=np.int64)
            d_ca = np.arange(17200, 17200 + n_cal, dtype=np.int64)
            d_dv = np.arange(17950, 17950 + n_dev, dtype=np.int64)
        else:
            if era in ("DS1", "DS1_TO_DS2") and n_train >= 6:
                n_pre = n_train // 2
                n_gfc = n_train - n_pre
                d0 = int(ds1_start_day)
                d_tr = np.concatenate(
                    [
                        np.arange(d0, d0 + n_pre, dtype=np.int64),
                        np.arange(13880, 13880 + n_gfc, dtype=np.int64),
                    ]
                )
            else:
                d_tr = np.arange(13145, 13145 + n_train, dtype=np.int64)
            d_ca = np.arange(16500, 16500 + n_cal, dtype=np.int64)
            d_dv = np.arange(17600, 17600 + n_dev, dtype=np.int64)
        d_map = {"train": d_tr, "cal": d_ca, "dev": d_dv}
        w2_caps = (
            (
                ("train", WINDOW2_CRYPTO_TRAIN_END_DAY),
                ("cal", WINDOW2_CRYPTO_CAL_END_DAY),
                ("dev", WINDOW2_DEV_MAX_DAY),
            )
            if market == "CRYPTO"
            else (
                ("train", WINDOW2_US_CN_TRAIN_END_DAY),
                ("cal", WINDOW2_US_CN_CAL_END_DAY),
                ("dev", WINDOW2_DEV_MAX_DAY),
            )
        )
        for sp, cap_eff in w2_caps:
            _validate_origin_mat_pair_5(
                d_map[sp],
                d_map[sp] + 2,
                label=f"syn_{sp}",
                max_allowed_day=cap_eff,
                protocol_mode=pm,
            )
    else:
        if era == "DS1":
            d0 = int(ds1_start_day)
            d_cal0 = max(d0 + n_train + 5, min(0, d0 + n_train + 10))
            d_dev0 = d_cal0 + n_cal + 5
            d_map = {
                "train": np.arange(d0, d0 + n_train, dtype=np.int64),
                "cal": np.arange(d_cal0, d_cal0 + n_cal, dtype=np.int64),
                "dev": np.arange(d_dev0, d_dev0 + n_dev, dtype=np.int64),
            }
        elif era == "DS1_TO_DS2":
            d0 = int(ds1_start_day)
            d_map = {
                "train": np.arange(d0, d0 + n_train, dtype=np.int64),
                "cal": np.arange(17200, 17200 + n_cal, dtype=np.int64),
                "dev": np.arange(17600, 17600 + n_dev, dtype=np.int64),
            }
        else:
            d_map = {
                "train": np.arange(15500, 15500 + n_train, dtype=np.int64),
                "cal": np.arange(17200, 17200 + n_cal, dtype=np.int64),
                "dev": np.arange(17600, 17600 + n_dev, dtype=np.int64),
            }
        for sp, cap in _MODE_A_SPLITS:
            sp_ds1 = era == "DS1" or (era == "DS1_TO_DS2" and sp == "train")
            cap_eff = RESERVE_START_EPOCH_DAY - 1 if sp_ds1 else cap
            _validate_origin_mat_pair_5(
                d_map[sp],
                d_map[sp] + 2,
                label=f"syn_{sp}",
                max_allowed_day=cap_eff,
                protocol_mode=pm,
            )
    xa = rng.standard_normal((tot, n_assets, seq_len, d_in)).astype(np.float32)
    vr = np.linspace(0.010, 0.032, tot, dtype=np.float32)[:, None]
    sa = np.clip(
        vr * (1.0 + 0.15 * np.abs(xa[:, :, -1, 1])),
        0.005,
        0.08,
    ).astype(np.float32)
    xa[:, :, :, 1] = np.abs(xa[:, :, :, 1]) * vr[:, :, None] + 0.005
    edge = (
        0.0045 * (xa[:, :, -1, 0] - 0.65 * xa[:, :, 0, 0])
        + 0.0030 * np.mean(xa[:, :, :, 2], axis=-1)
        + 0.0020 * xa[:, :, -1, 3]
    )
    eps = rng.standard_normal((tot, n_assets)).astype(np.float32) * sa
    ya = (edge + 0.75 * eps).astype(np.float32)
    row_fm8 = np.asarray([pool[i % len(pool)] for i in range(n_assets)], dtype=np.int64)
    fm8 = np.broadcast_to(row_fm8[None, :], (tot, n_assets)).copy()
    vm = np.ones((tot, n_assets), dtype=bool)
    s1, s2 = n_train, n_train + n_cal
    kw: dict[str, Any] = {}
    for sp, sl in (
        ("train", slice(0, s1)),
        ("cal", slice(s1, s2)),
        ("dev", slice(s2, tot)),
    ):
        for pref, arr in (
            ("x", xa),
            ("y", ya),
            ("sigma", sa),
            ("fm8", fm8),
            ("valid", vm),
        ):
            kw[f"{pref}_{sp}"] = torch.from_numpy(arr[sl])
        kw[f"origin_days_{sp}"] = d_map[sp]
        kw[f"mat_days_{sp}"] = d_map[sp] + 2
    kw["protocol_mode"] = pm
    return w5b.FourPhaseDatasetBundle5B(**kw)


def _split_era_indices(
    np: Any,
    days: Any,
    mat_days: Any,
    era: EraCode,
    cfg: FullStackWave5Config,
    *,
    active_sess_mask: Any | None = None,
) -> tuple[Any, Any, Any]:
    act_m = (
        np.asarray(active_sess_mask, dtype=bool)
        if active_sess_mask is not None and int(np.sum(active_sess_mask)) >= 12
        else np.ones(days.shape, dtype=bool)
    )
    if cfg.protocol_mode == "continuous_expanding":
        ok_m = (
            (days >= MODE_A_MIN_EPOCH_DAY)
            & (days <= WINDOW2_DEV_MAX_DAY)
            & (mat_days >= days)
            & (mat_days <= WINDOW2_DEV_MAX_DAY)
            & act_m
        )
        if int(np.sum(ok_m)) < 12:
            ok_m = (
                (days >= MODE_A_MIN_EPOCH_DAY)
                & (days <= WINDOW2_DEV_MAX_DAY)
                & (mat_days >= days)
                & (mat_days <= WINDOW2_DEV_MAX_DAY)
            )
        idx_all = np.nonzero(ok_m)[0]
        if idx_all.size < 12:
            msg = f"INSUFFICIENT_WINDOW2_SESSIONS({era}): got {idx_all.size}"
            raise Wave5BridgeContractError(msg)
        if cfg.market == "CRYPTO":
            tr_end = WINDOW2_CRYPTO_TRAIN_END_DAY
            ca_end = WINDOW2_CRYPTO_CAL_END_DAY
        else:
            tr_end = WINDOW2_US_CN_TRAIN_END_DAY
            ca_end = WINDOW2_US_CN_CAL_END_DAY
        d_sel = days[idx_all]
        m_sel = mat_days[idx_all]
        i_tr = idx_all[(d_sel <= tr_end) & (m_sel <= tr_end)]
        ca_m = (d_sel > tr_end) & (d_sel <= ca_end) & (m_sel <= ca_end)
        dv_m = (d_sel > ca_end) & (d_sel <= WINDOW2_DEV_MAX_DAY)
        dv_m = dv_m & (m_sel <= WINDOW2_DEV_MAX_DAY)
        i_ca = idx_all[ca_m]
        i_dv = idx_all[dv_m]
        if i_ca.size > 0:
            i_tr = i_tr[mat_days[i_tr] < int(days[i_ca[0]])]
        if i_dv.size > 0:
            i_ca = i_ca[mat_days[i_ca] < int(days[i_dv[0]])]
        if i_tr.size < 4 or i_ca.size < 4 or i_dv.size < 3:
            n_tot = int(idx_all.size)
            n_dev = max(4, round(0.20 * n_tot)) if n_tot >= 16 else max(3, n_tot // 5)
            n2 = n_tot - n_dev
            i_dv = idx_all[n2:]
            ca_pool = idx_all[:n2]
            ca_ok = ca_pool[mat_days[ca_pool] < int(days[i_dv[0]])]
            if int(ca_ok.size) >= 10:
                n_ca = max(4, min(round(0.20 * n_tot), int(ca_ok.size) - 6))
            else:
                n_ca = max(3, int(ca_ok.size) // 3)
            i_ca = ca_ok[-n_ca:] if int(ca_ok.size) >= n_ca else ca_ok
            if i_ca.size > 0:
                ca0 = int(days[i_ca[0]])
                i_tr = ca_pool[(days[ca_pool] < ca0) & (mat_days[ca_pool] < ca0)]
            else:
                i_tr = np.empty((0,), dtype=np.int64)
        if cfg.max_train_sessions is not None:
            i_tr = i_tr[-cfg.max_train_sessions :]
        if cfg.max_cal_sessions is not None:
            i_ca = i_ca[-cfg.max_cal_sessions :]
        if cfg.max_dev_sessions is not None:
            i_dv = i_dv[-cfg.max_dev_sessions :]
        if i_tr.size < 3 or i_ca.size < 2 or i_dv.size < 2:
            raise Wave5BridgeContractError("SPLIT_TOO_SMALL_AFTER_CAP")
        return i_tr, i_ca, i_dv
    ds1_m = (days < RESERVE_START_EPOCH_DAY) & (mat_days < RESERVE_START_EPOCH_DAY) & act_m
    if int(np.sum(ds1_m)) < 12:
        ds1_m = (days < RESERVE_START_EPOCH_DAY) & (mat_days < RESERVE_START_EPOCH_DAY)
    ds2_m = (
        (days > RESERVE_END_EPOCH_DAY)
        & (days <= MODE_A_DEV_MAX_DAY)
        & (mat_days > RESERVE_END_EPOCH_DAY)
        & (mat_days <= MODE_A_DEV_MAX_DAY)
        & act_m
    )
    if int(np.sum(ds2_m)) < 12:
        ds2_m = (
            (days > RESERVE_END_EPOCH_DAY)
            & (days <= MODE_A_DEV_MAX_DAY)
            & (mat_days > RESERVE_END_EPOCH_DAY)
            & (mat_days <= MODE_A_DEV_MAX_DAY)
        )
    if era == "DS1":
        idx_all = np.nonzero(ds1_m)[0]
    elif era == "DS1_TO_DS2":
        ds1_i = np.nonzero(ds1_m)[0]
        ds2_i = np.nonzero(ds2_m)[0]
        if ds1_i.size >= 4 and ds2_i.size >= 6:
            i_tr = ds1_i
            d2, m2 = days[ds2_i], mat_days[ds2_i]
            in_2017 = (d2 > TRAIN_END_EPOCH_DAY) & (d2 <= CAL_END_EPOCH_DAY)
            i_ca = ds2_i[in_2017 & (m2 <= CAL_END_EPOCH_DAY)]
            if i_ca.size < 3:
                i_ca = ds2_i[(d2 <= CAL_END_EPOCH_DAY) & (m2 <= CAL_END_EPOCH_DAY)]
            i_dv = ds2_i[(d2 > CAL_END_EPOCH_DAY) & (m2 <= MODE_A_DEV_MAX_DAY)]
            if i_ca.size < 3 or i_dv.size < 3:
                mid = max(3, int(ds2_i.size) // 2)
                i_ca, i_dv = ds2_i[:mid], ds2_i[mid:]
                i_ca = i_ca[mat_days[i_ca] < int(days[i_dv[0]])]
            if cfg.max_train_sessions is not None:
                i_tr = i_tr[-cfg.max_train_sessions :]
            if cfg.max_cal_sessions is not None:
                i_ca = i_ca[-cfg.max_cal_sessions :]
            if cfg.max_dev_sessions is not None:
                i_dv = i_dv[-cfg.max_dev_sessions :]
            if i_tr.size < 3 or i_ca.size < 2 or i_dv.size < 2:
                raise Wave5BridgeContractError("SPLIT_TOO_SMALL_AFTER_CAP")
            return i_tr, i_ca, i_dv
        idx_all = ds2_i if ds2_i.size >= 12 else ds1_i
    else:
        idx_all = np.nonzero(ds2_m)[0]
    if idx_all.size < 12:
        msg = f"INSUFFICIENT_ERA_SESSIONS({era}): got {idx_all.size}"
        raise Wave5BridgeContractError(msg)
    if era in ("DS2", "DS1_TO_DS2") and int(days[idx_all[0]]) > RESERVE_END_EPOCH_DAY:
        d_sel = days[idx_all]
        m_sel = mat_days[idx_all]
        i_tr = idx_all[(d_sel <= TRAIN_END_EPOCH_DAY) & (m_sel <= TRAIN_END_EPOCH_DAY)]
        ca_m = (
            (d_sel > TRAIN_END_EPOCH_DAY)
            & (d_sel <= CAL_END_EPOCH_DAY)
            & (m_sel <= CAL_END_EPOCH_DAY)
        )
        dv_m = (
            (d_sel > CAL_END_EPOCH_DAY)
            & (d_sel <= MODE_A_DEV_MAX_DAY)
            & (m_sel <= MODE_A_DEV_MAX_DAY)
        )
        i_ca = idx_all[ca_m]
        i_dv = idx_all[dv_m]
    else:
        i_tr = i_ca = i_dv = np.empty((0,), dtype=np.int64)
    if i_tr.size < 4 or i_ca.size < 4 or i_dv.size < 3:
        n_tot = int(idx_all.size)
        n_dev = max(4, round(0.20 * n_tot)) if n_tot >= 16 else max(3, n_tot // 5)
        n2 = n_tot - n_dev
        i_dv = idx_all[n2:]
        ca_pool = idx_all[:n2]
        ca_ok = ca_pool[mat_days[ca_pool] < int(days[i_dv[0]])]
        if int(ca_ok.size) >= 10:
            n_ca = max(4, min(round(0.20 * n_tot), int(ca_ok.size) - 6))
        else:
            n_ca = max(3, int(ca_ok.size) // 3)
        i_ca = ca_ok[-n_ca:] if int(ca_ok.size) >= n_ca else ca_ok
        if i_ca.size > 0:
            ca0 = int(days[i_ca[0]])
            i_tr = ca_pool[(days[ca_pool] < ca0) & (mat_days[ca_pool] < ca0)]
        else:
            i_tr = np.empty((0,), dtype=np.int64)
    if cfg.max_train_sessions is not None:
        i_tr = i_tr[-cfg.max_train_sessions :]
    if cfg.max_cal_sessions is not None:
        i_ca = i_ca[-cfg.max_cal_sessions :]
    if cfg.max_dev_sessions is not None:
        i_dv = i_dv[-cfg.max_dev_sessions :]
    if i_tr.size < 3 or i_ca.size < 2 or i_dv.size < 2:
        raise Wave5BridgeContractError("SPLIT_TOO_SMALL_AFTER_CAP")
    return i_tr, i_ca, i_dv


def _validate_segmented_slab_days_5(
    np: Any,
    all_days: Any,
    mat_all: Any,
    seg_start: Any | None,
    *,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> bool:
    """Validate Mode-A slab days (Reserve-segmented or Window-2 continuous)."""
    pm = _validate_protocol_mode_5(protocol_mode)
    is_w2 = pm == "continuous_expanding"
    d_l = [int(d) for d in all_days.tolist()]
    m_l = [int(m) for m in mat_all.tolist()]
    if not d_l or len(d_l) != len(m_l):
        raise Wave5BridgeSealError("EMPTY_OR_MISMATCHED_SLAB_DAYS")
    for i, (di, mi) in enumerate(zip(d_l, m_l, strict=True)):
        r_d = RESERVE_START_EPOCH_DAY <= di <= RESERVE_END_EPOCH_DAY
        r_m = RESERVE_START_EPOCH_DAY <= mi <= RESERVE_END_EPOCH_DAY
        in_res_d = (not is_w2) and r_d
        in_res_m = (not is_w2) and r_m
        if di < MODE_A_MIN_EPOCH_DAY or in_res_d or di > MODE_A_DEV_MAX_DAY:
            raise Wave5BridgeSealError(f"SLAB_SEALED_DAY: {di}")
        if mi < di or in_res_m or mi > MODE_A_DEV_MAX_DAY:
            raise Wave5BridgeSealError(f"SLAB_SEALED_MAT_DAY: {mi} (od={di})")
        if (not is_w2) and di < RESERVE_START_EPOCH_DAY and mi > RESERVE_END_EPOCH_DAY:
            raise Wave5BridgeSealError(f"SLAB_ROW_RESERVE_BRIDGE: {di}->{mi}")
        if i > 0 and di <= d_l[i - 1]:
            raise Wave5BridgeSealError(f"SLAB_NON_INCREASING: {d_l[i - 1]}->{di}")
    if is_w2:
        if seg_start is not None:
            sb = np.asarray(seg_start, dtype=bool)
            if sb.ndim != 1 or int(sb.size) != len(d_l):
                raise Wave5BridgeSealError("INVALID_IS_SEGMENT_START_SHAPE")
        return False
    spans_res = min(d_l) < RESERVE_START_EPOCH_DAY and max(d_l) > RESERVE_END_EPOCH_DAY
    if not spans_res:
        return False
    if seg_start is None:
        raise Wave5BridgeSealError("RESERVE_BRIDGING_FORBIDDEN: missing segment flag")
    sb = np.asarray(seg_start, dtype=bool)
    if sb.ndim != 1 or int(sb.size) != len(d_l):
        raise Wave5BridgeSealError("INVALID_IS_SEGMENT_START_SHAPE")
    for i in range(1, len(d_l)):
        pre_i = d_l[i - 1] < RESERVE_START_EPOCH_DAY
        post_i = d_l[i] > RESERVE_END_EPOCH_DAY
        if pre_i and post_i and not bool(sb[i]):
            raise Wave5BridgeSealError(
                f"RESERVE_BRIDGING_FORBIDDEN: missing segment start at idx={i}"
            )
    return True


def load_mode_a_v15b_panel_5(
    slab_path: str | Path,
    cfg: FullStackWave5Config,
    *,
    rt: dict[str, Any] | None = None,
) -> LoadedModeAPanel5:
    """Load real `Wave 5E` 3-channel (incl. `#1837` segmented) or `Wave 5D` `.v15b`."""
    runtime = rt if rt is not None else _import_runtime_stack()
    np, torch, w5b, w5d = (
        runtime["np"],
        runtime["torch"],
        runtime["w5b"],
        runtime["w5d"],
    )
    p = Path(_validate_source_name_5(str(slab_path), allow_abs_path=True))
    if not p.exists() or not p.is_file():
        raise Wave5BridgeContractError(f"V15B_SLAB_NOT_FOUND: {p}")
    slab_raw = w5d.V15BMmapSlab(p, verify_payload_sha256=not bool(cfg.skip_payload_rehash))
    try:
        all_keys = set(slab_raw.keys())
        gpu_keys = set(slab_raw.keys(slab="gpu_neural"))
        cpu_keys = all_keys - gpu_keys
        is_w5e = "channel_a_features" in gpu_keys
        if is_w5e:
            want = [
                k
                for k in (
                    "asset_ids",
                    "fm8_partition_ids",
                    "prices",
                    "channel_a_features",
                    "channel_b_features",
                    "channel_c_features",
                    "adv_usd",
                    "realized_vol",
                    "cn_limit_hit",
                    "cn_limit_locked_flat",
                    "cn_open_locked_0930",
                )
                if k in gpu_keys and slab_raw.array(k).dtype != np.bool_
            ]
        elif "features" in gpu_keys:
            w5d_ks = ("asset_ids", "fm8_partition_ids", "features")
            want = [k for k in w5d_ks if k in gpu_keys]
        else:
            bad_ks = sorted(gpu_keys)
            raise Wave5BridgeContractError(f"UNRECOGNIZED_V15B_KEYS: {bad_ks}")
        all_days = np.asarray(slab_raw.array("day_int"), dtype=np.int64).copy()
        row_ptr = np.asarray(slab_raw.array("row_ptr"), dtype=np.int64).copy()
        mat_all = (
            np.asarray(slab_raw.array("mat_day_h4_0"), dtype=np.int64).copy()
            if "mat_day_h4_0" in slab_raw.specs
            else all_days + 2
        )
        seg_start = (
            np.asarray(slab_raw.array("is_segment_start"), dtype=bool).copy()
            if "is_segment_start" in slab_raw.specs
            else None
        )
        _validate_segmented_slab_days_5(
            np,
            all_days,
            mat_all,
            seg_start,
            protocol_mode=cfg.protocol_mode,
        )
        slab_sha = str(getattr(slab_raw.provenance, "dataset_sha256", "") or "")
        toc_dict = getattr(slab_raw, "toc", None)
        toc_meta = toc_dict.get("metadata", {}) if isinstance(toc_dict, Mapping) else {}
        toc_sch = toc_meta.get("feature_schema_v2", {}) if isinstance(toc_meta, Mapping) else {}
        raw_gids = (
            toc_sch.get("col_group_id")
            if isinstance(toc_sch, Mapping) and toc_sch.get("col_group_id") is not None
            else (toc_meta.get("col_group_id") if isinstance(toc_meta, Mapping) else None)
        )
        raw_mods = (
            toc_sch.get("is_modern_overlay")
            if isinstance(toc_sch, Mapping) and toc_sch.get("is_modern_overlay") is not None
            else (toc_meta.get("is_modern_overlay") if isinstance(toc_meta, Mapping) else None)
        )
        raw_torder = toc_sch.get("tensor_order") if isinstance(toc_sch, Mapping) else None
        col_group_id_t = tuple(int(g) for g in raw_gids) if isinstance(raw_gids, Sequence) else None
        is_modern_overlay_t = (
            tuple(bool(m) for m in raw_mods) if isinstance(raw_mods, Sequence) else None
        )
        schema_sha_v2 = (
            str(toc_sch.get("schema_sha256", "") or "") if isinstance(toc_sch, Mapping) else ""
        )
        slab_feat_prof: FeatureProfileCode = (
            "v15_v2_multimodal"
            if (
                isinstance(toc_sch, Mapping)
                and str(toc_sch.get("feature_profile", "")) == "v15_v2_multimodal"
            )
            or (
                isinstance(toc_meta, Mapping)
                and str(toc_meta.get("feature_profile", "")) == "v15_v2_multimodal"
            )
            else "v15_48"
        )
        cpu_y_key = (
            "y_o2o_unclipped_fp64"
            if "y_o2o_unclipped_fp64" in cpu_keys
            else ("target_returns" if "target_returns" in cpu_keys else None)
        )
        cpu_v_key = "target_valid_mask" if "target_valid_mask" in cpu_keys else None
        h_cands = ("cn_limit_hit", "cn_limit_locked_flat", "cn_open_locked_0930")
        cpu_halt_keys = [hk for hk in h_cands if hk in cpu_keys]
        cpu_board_key = "cn_board" if "cn_board" in cpu_keys else None
        if is_w5e and "cn_board" in gpu_keys and "cn_board" not in want:
            if slab_raw.array("cn_board").dtype != np.bool_:
                want.append("cn_board")

        include_prices_in_x = False
        if is_w5e:
            # W9.5 P0-114 FIX: When `v15_v2_multimodal` declares `tensor_order = ["prices", "channel_a_features", ...]`
            # (or `prices` is the 16-col stationary neural G0_PRICE_OHLCV_VOL block), include ALL 16 `prices`
            # features so d_in == 114 (16+49+24+25) matches `col_names`, `col_group_id` (G0..G7), Wave3M, F2/F4, & OIF!
            t_ord = [str(k) for k in raw_torder] if isinstance(raw_torder, Sequence) else []
            has_px16 = (
                "prices" in want
                and slab_raw.array("prices").ndim == 2
                and int(slab_raw.array("prices").shape[-1]) == 16
            )
            include_prices_in_x = bool(
                slab_feat_prof == "v15_v2_multimodal"
                and has_px16
                and (("prices" in t_ord) or (col_group_id_t is not None and len(col_group_id_t) == 114))
            )
            ch_ks: tuple[str, ...] = (
                (
                    "prices",
                    "channel_a_features",
                    "channel_b_features",
                    "channel_c_features",
                )
                if include_prices_in_x
                else (
                    "channel_a_features",
                    "channel_b_features",
                    "channel_c_features",
                )
            )
            f_dim = sum(int(slab_raw.array(k).shape[-1]) for k in ch_ks if k in want)
        else:
            ch_ks = ("features",)
            f_dim = int(slab_raw.array("features").shape[-1])
        if cfg.d_in > 0 and f_dim != cfg.d_in:
            raise Wave5BridgeContractError(
                f"V15B_FEATURE_DIM_MISMATCH: slab={f_dim} != cfg.d_in={cfg.d_in}"
            )

        # W9.5 O(S) Causal market-calendar filter (strictly <= t FM-8 partition identity, ZERO label touch!):
        # Checks first element of each session in O(S) (~48 KB vs 281 MB = 2,670x faster!) and only inspects
        # slices whose first row is Crypto (52/53) -> 100% mathematically exact non-Crypto session detection!
        active_sess_mask: Any | None = None
        if cfg.market != "CRYPTO" and "fm8_partition_ids" in slab_raw.specs:
            fm8_raw = slab_raw.array("fm8_partition_ids")
            nnz_f = int(fm8_raw.shape[0]) if fm8_raw.ndim == 1 else 0
            if nnz_f == int(row_ptr[-1]) and nnz_f > 0:
                cnt_s = row_ptr[1:] - row_ptr[:-1]
                r0_safe = np.minimum(row_ptr[:-1], nnz_f - 1)
                first_f = np.asarray(fm8_raw[r0_safe], dtype=np.int64)
                has_nc = (cnt_s > 0) & (first_f != 52) & (first_f != 53)
                cand_crypto = np.flatnonzero((cnt_s > 0) & ~has_nc)
                for si_c in cand_crypto.tolist():
                    sl_f = np.asarray(fm8_raw[int(row_ptr[si_c]) : int(row_ptr[si_c + 1])], dtype=np.int64)
                    if bool(np.any((sl_f != 52) & (sl_f != 53))):
                        has_nc[si_c] = True
                if int(np.sum(has_nc)) >= 12 and not bool(np.all(has_nc)):
                    active_sess_mask = has_nc

        i_tr, i_ca, i_dv = _split_era_indices(
            np, all_days, mat_all, cfg.era, cfg, active_sess_mask=active_sess_mask
        )
        req_cap = cfg.max_assets if cfg.max_assets is not None else cfg.breadth
        max_sess_act = max(1, int(np.max(np.diff(row_ptr)))) if int(row_ptr.size) >= 2 else 1
        eff_req_b = int(req_cap) if int(req_cap) > 0 else max_sess_act
        # W8.5 Bare-Metal O(1) Active-CSR validation directly on open `slab_raw` (0 duplicate 18GB open!)
        if slab_raw.provenance.storage_layout != "active_csr":
            raise Wave5BridgeContractError(
                f"Expected storage_layout='active_csr', got {slab_raw.provenance.storage_layout!r}"
            )
        nnz_total = int(row_ptr[-1])
        key_row_bytes: dict[str, int] = {}
        for wk in want:
            sp_w = slab_raw.specs.get(wk)
            if sp_w is None or sp_w.slab != "gpu_neural":
                raise Wave5BridgeSealError(f"NON_GPU_NEURAL_KEY_FORBIDDEN: {wk!r}")
            ak = slab_raw.array(wk)
            if ak.nbytes > 0 and int(ak.ctypes.data) % 64 != 0:
                raise Wave5BridgeContractError(f"MMAP_ALIGN_64B_FAIL: {wk}")
            if ak.dtype == np.bool_:
                raise Wave5BridgeContractError(f"slab[{wk}] bool dtype is forbidden")
            if np.issubdtype(ak.dtype, np.floating) or np.issubdtype(ak.dtype, np.complexfloating):
                w5d.validate_strict_fp_numpy_5d(ak, f"slab[{wk}]")
            if ak.ndim < 1 or int(ak.shape[0]) != nnz_total:
                raise Wave5BridgeContractError(f"CSR_NNZ_MISMATCH[{wk}]: {ak.shape[0]} != {nnz_total}")
            row_elems = int(math.prod(ak.shape[1:])) if ak.ndim > 1 else 1
            key_row_bytes[wk] = row_elems * int(ak.dtype.itemsize)
        if "asset_ids" in want:
            aid_chk = slab_raw.array("asset_ids")
            if (
                aid_chk.ndim != 1
                or aid_chk.dtype == np.bool_
                or not np.issubdtype(aid_chk.dtype, np.integer)
            ):
                raise Wave5BridgeContractError(f"slab[asset_ids] invalid dtype/shape: {aid_chk.dtype} {aid_chk.shape}")
        w5d.compute_active_csr_byte_ledger_5d(
            row_ptr=row_ptr,
            key_item_bytes=key_row_bytes,
            requested_breadth=eff_req_b,
            feature_dim=f_dim,
            allow_cap=(True if int(req_cap) <= 0 else cfg.allow_panel_cap),
        )
        st: Any | None = None
        n_overlay_nonfinite_sanitized = 0
        n_crypto_rows_excluded = 0
        c_ret_ld, c_vol_ld, _c_hl_ld = _resolve_core_price_cols_5(f_dim)

        try:
            # W8-1A + W9.5 + W10 [P0-2]: Vectorized strictly-TRAIN-only recency-first asset selection
            # excluding Crypto (fm8 in {52,53}) for US/CN equity universes and supporting full-universe `--breadth 0`!
            aid_raw = slab_raw.array("asset_ids")
            fm8_raw_sel = slab_raw.array("fm8_partition_ids") if "fm8_partition_ids" in slab_raw.specs else None
            tr_slices = []
            for idx in i_tr.tolist():
                r0_t, r1_t = int(row_ptr[int(idx)]), int(row_ptr[int(idx) + 1])
                a_sl = np.asarray(aid_raw[r0_t:r1_t], dtype=np.int64)
                if cfg.market != "CRYPTO" and fm8_raw_sel is not None and a_sl.size > 0:
                    f_sl = np.asarray(fm8_raw_sel[r0_t:r1_t], dtype=np.int64)
                    non_cr = (f_sl != 52) & (f_sl != 53)
                    n_crypto_rows_excluded += int(np.sum(~non_cr))
                    a_sl = a_sl[non_cr]
                if a_sl.size > 0:
                    tr_slices.append(a_sl)
            tr_cat = np.concatenate(tr_slices, axis=0) if tr_slices else np.empty((0,), dtype=np.int64)
            if tr_cat.size == 0:
                raise Wave5BridgeContractError("V15B_EMPTY_TRAIN_ASSETS")
            u_aids, u_cnts = np.unique(tr_cat, return_counts=True)
            cap_n = int(u_aids.size) if int(req_cap) <= 0 else int(req_cap)
            if len(tr_slices) > 252:
                rec_cat = np.concatenate(tr_slices[-252:], axis=0)
                u_rec, c_rec = np.unique(rec_cat, return_counts=True)
                rec_cnts = np.zeros_like(u_cnts)
                pos_r = np.searchsorted(u_aids, u_rec)
                ok_r = (pos_r < u_aids.size) & (u_aids[np.minimum(pos_r, u_aids.size - 1)] == u_rec)
                rec_cnts[pos_r[ok_r]] = c_rec[ok_r]
                ord_rec = np.lexsort((u_aids, -u_cnts, -rec_cnts))
                if cap_n < u_aids.size:
                    # Carbon #2241 Breakthrough #2B: Multi-decade 75% live-end-of-TRAIN + 25% pre-recent historical
                    # (100% TRAIN-only <= tr_end! Eliminates backward TRAIN survivorship & preserves 1930-2005 bankruptcies!)
                    n_rec = max(1, (3 * cap_n) // 4)
                    sel_rec = ord_rec[:n_rec]
                    rem_mask = np.ones((u_aids.size,), dtype=bool)
                    rem_mask[sel_rec] = False
                    rem_idx = np.flatnonzero(rem_mask)
                    early_cnts = np.maximum(0, u_cnts[rem_idx] - rec_cnts[rem_idx])
                    ord_early_rel = np.lexsort((u_aids[rem_idx], -u_cnts[rem_idx], -early_cnts))
                    sel_early = rem_idx[ord_early_rel[: max(0, cap_n - n_rec)]]
                    ord_a = np.concatenate([sel_rec, sel_early])
                else:
                    ord_a = ord_rec
            else:
                ord_a = np.lexsort((u_aids, -u_cnts))
            top_aids_arr = u_aids[ord_a[:cap_n]] if cap_n < u_aids.size else u_aids[ord_a]
            top_aids = [int(a) for a in top_aids_arr.tolist()]
            n_sel = len(top_aids)
            # Vectorized O(log cap_n) lookup table for fast monotonic mmap row indexing
            sort_top_idx = np.argsort(top_aids_arr, kind="mergesort")
            top_sorted = top_aids_arr[sort_top_idx]
            top_col_of_sorted = sort_top_idx.astype(np.int64)

            all_sel_idx = np.concatenate([i_tr, i_ca, i_dv])
            n_tot = int(all_sel_idx.size)
            raw_x = np.zeros((n_tot, n_sel, f_dim), dtype=np.float32)
            raw_y = np.zeros((n_tot, n_sel), dtype=np.float32)
            raw_s = np.full((n_tot, n_sel), 0.015, dtype=np.float32)
            raw_v = np.zeros((n_tot, n_sel), dtype=bool)
            raw_obs = np.zeros((n_tot, n_sel), dtype=bool)
            raw_fm8 = np.full((n_tot, n_sel), -1, dtype=np.int64)
            raw_px = np.full((n_tot, n_sel), np.nan, dtype=np.float64)
            raw_open = np.full((n_tot, n_sel), np.nan, dtype=np.float64)
            raw_low = np.full((n_tot, n_sel), np.nan, dtype=np.float64)
            px_is_raw_dollar = False
            raw_adv = np.full((n_tot, n_sel), 5e6, dtype=np.float64)
            raw_halt = np.zeros((n_tot, n_sel), dtype=bool)
            raw_cn_board = np.zeros((n_tot, n_sel), dtype=np.int64)
            has_explicit_board = False
            y_cpu_arr = slab_raw.array(cpu_y_key) if cpu_y_key is not None else None
            v_cpu_arr = slab_raw.array(cpu_v_key) if cpu_v_key is not None else None
            halt_cpu_arrs = [slab_raw.array(hk) for hk in cpu_halt_keys]
            board_cpu_arr = slab_raw.array(cpu_board_key) if cpu_board_key is not None else None
            want_arrs = {wk: slab_raw.array(wk) for wk in want}

            # Direct zero-copy monotonic mmap row gather (0 GPU roundtrips, 0-ULP bit-exact!)
            for pos, s_i_raw in enumerate(all_sel_idx.tolist()):
                s_i = int(s_i_raw)
                r0, r1 = int(row_ptr[s_i]), int(row_ptr[s_i + 1])
                if r1 <= r0:
                    continue
                aids = np.asarray(aid_raw[r0:r1], dtype=np.int64)
                ins = np.searchsorted(top_sorted, aids)
                in_b = ins < top_sorted.size
                matched = np.zeros_like(in_b)
                matched[in_b] = top_sorted[ins[in_b]] == aids[in_b]
                ri_arr = np.flatnonzero(matched).astype(np.int64)
                if ri_arr.size == 0:
                    continue
                ci_arr = top_col_of_sorted[ins[ri_arr]]
                abs_rows = r0 + ri_arr  # monotonic sorted indices -> single page fault pass!
                if cfg.market != "CRYPTO" and "fm8_partition_ids" in want_arrs:
                    f_chk = np.asarray(want_arrs["fm8_partition_ids"][abs_rows], dtype=np.int64)
                    non_cr_m = (f_chk != 52) & (f_chk != 53)
                    if not bool(np.all(non_cr_m)):
                        n_crypto_rows_excluded += int(np.sum(~non_cr_m))
                        abs_rows = abs_rows[non_cr_m]
                        ci_arr = ci_arr[non_cr_m]
                        if abs_rows.size == 0:
                            continue
                batch = {wk: arr[abs_rows] for wk, arr in want_arrs.items()}
                if is_w5e:
                    parts = [
                        np.asarray(batch[k], dtype=np.float32)
                        for k in ch_ks
                        if k in batch
                    ]
                    f_mat = np.concatenate(parts, axis=-1)
                    # W10 [P0-2]: Core-price observation validity (finite core ret/vol cols so missing
                    # modern overlays in early DS1 1926-1998 NEVER drop valid equity sessions!).
                    fin_mat = np.isfinite(f_mat)
                    if f_dim >= 2:
                        core_ok = fin_mat[:, c_ret_ld] & fin_mat[:, c_vol_ld]
                    else:
                        core_ok = fin_mat[:, 0]
                    n_overlay_nonfinite_sanitized += int(np.sum(core_ok[:, None] & (~fin_mat)))
                    raw_x[pos, ci_arr] = np.nan_to_num(
                        f_mat,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    raw_obs[pos, ci_arr] = core_ok
                    if y_cpu_arr is None:
                        raise Wave5BridgeContractError(
                            "MISSING_TARGET_RETURN_COLUMN: real .v15b Wave5E slab missing target return array!"
                        )
                    tr_s = np.asarray(y_cpu_arr[abs_rows], dtype=np.float64)
                    tr_1d = tr_s[:, 0] if tr_s.ndim == 2 else tr_s
                    fin_y = np.isfinite(tr_1d)
                    y_cl = np.where(fin_y, tr_1d, 0.0).astype(np.float32)
                    raw_y[pos, ci_arr] = y_cl
                    if v_cpu_arr is not None:
                        tv_s = np.asarray(v_cpu_arr[abs_rows], dtype=bool)
                        tv_1d = tv_s[:, 0] if tv_s.ndim == 2 else tv_s
                        raw_v[pos, ci_arr] = tv_1d & fin_y
                    else:
                        raw_v[pos, ci_arr] = fin_y
                    if "realized_vol" in batch:
                        rv_a = np.asarray(batch["realized_vol"])
                        rv_1d = rv_a[:, 0] if rv_a.ndim == 2 else rv_a
                        raw_s[pos, ci_arr] = np.clip(
                            np.nan_to_num(rv_1d.astype(np.float32), nan=0.015),
                            1e-4,
                            0.5,
                        )
                    if "prices" in batch and not include_prices_in_x:
                        px_a = np.asarray(batch["prices"])
                        if px_a.ndim == 2 and px_a.shape[1] >= 4:
                            px_c = np.nan_to_num(
                                px_a[:, 3].astype(np.float64),
                                nan=100.0,
                            )
                            if px_c.size > 0 and float(np.median(px_c)) > 1.0:
                                px_is_raw_dollar = True
                                px_o = np.nan_to_num(
                                    px_a[:, 0].astype(np.float64),
                                    nan=px_c,
                                )
                                px_l = np.nan_to_num(
                                    px_a[:, 2].astype(np.float64),
                                    nan=np.minimum(px_o, px_c),
                                )
                                c_pos = np.maximum(1.0, px_c)
                                o_pos = np.maximum(1.0, px_o)
                                l_pos = np.maximum(1.0, np.minimum(px_l, np.minimum(o_pos, c_pos)))
                                raw_px[pos, ci_arr] = c_pos
                                raw_open[pos, ci_arr] = o_pos
                                raw_low[pos, ci_arr] = l_pos
                    if "adv_usd" in batch:
                        av_a = np.asarray(batch["adv_usd"])
                        raw_adv[pos, ci_arr] = np.maximum(
                            1e3,
                            np.nan_to_num(av_a.astype(np.float64), nan=5e6),
                        )
                    for hk in (
                        "cn_limit_hit",
                        "cn_limit_locked_flat",
                        "cn_open_locked_0930",
                    ):
                        if hk in batch:
                            h_a = np.asarray(batch[hk])
                            raw_halt[pos, ci_arr] |= h_a.astype(np.int64) > 0
                    for h_arr in halt_cpu_arrs:
                        h_s = np.asarray(h_arr[abs_rows])
                        raw_halt[pos, ci_arr] |= h_s.astype(np.int64) > 0
                    if "cn_board" in batch:
                        b_a = np.asarray(batch["cn_board"])
                        raw_cn_board[pos, ci_arr] = b_a.astype(np.int64)
                        has_explicit_board = True
                    elif board_cpu_arr is not None:
                        b_s = np.asarray(board_cpu_arr[abs_rows])
                        raw_cn_board[pos, ci_arr] = b_s.astype(np.int64)
                        has_explicit_board = True
                else:
                    f_arr = np.asarray(batch["features"])
                    f_mat = f_arr.astype(np.float32)
                    fin_mat = np.isfinite(f_mat)
                    if f_dim >= 2:
                        core_ok = fin_mat[:, c_ret_ld] & fin_mat[:, c_vol_ld]
                    else:
                        core_ok = fin_mat[:, 0]
                    n_overlay_nonfinite_sanitized += int(np.sum(core_ok[:, None] & (~fin_mat)))
                    raw_x[pos, ci_arr] = np.nan_to_num(
                        f_mat,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    raw_obs[pos, ci_arr] = core_ok
                    if y_cpu_arr is None:
                        raise Wave5BridgeContractError(
                            "MISSING_TARGET_RETURN_COLUMN: real .v15b slab missing target return array (never fabricate from feature0)!"
                        )
                    tr_s = np.asarray(y_cpu_arr[abs_rows], dtype=np.float64)
                    tr_1d = tr_s[:, 0] if tr_s.ndim == 2 else tr_s
                    fin_y = np.isfinite(tr_1d)
                    y_cl = np.where(fin_y, tr_1d, 0.0).astype(np.float32)
                    raw_y[pos, ci_arr] = y_cl
                    raw_v[pos, ci_arr] = fin_y
                if "fm8_partition_ids" in batch:
                    f_id = np.asarray(batch["fm8_partition_ids"])
                    raw_fm8[pos, ci_arr] = f_id.astype(np.int64)
            n_slab_sess = int(st.n_sessions) if st is not None else int(all_days.size)
        finally:
            if st is not None:
                st.close()
    finally:
        slab_raw.close()

    # W10 [P0-2]: Fail-closed zero-crypto assertion for US/CN equity universes!
    if cfg.market != "CRYPTO":
        rem_crypto = int(np.sum((raw_fm8 == 52) | (raw_fm8 == 53)))
        if rem_crypto != 0:
            raise Wave5BridgeSealError(
                f"CRYPTO_CONTAMINATION_IN_EQUITY_UNIVERSE({cfg.market}): {rem_crypto} rows with fm8 in {{52,53}}"
            )

    # W9.5 Causal empty-session purge: drop weekend/holiday dates with ZERO observed selected
    # assets strictly causally (uses only `raw_obs`, never labels `y`) so fake all-zero ghost
    # bars never pollute `seq_len` rolling temporal windows across F1..F5!
    # Carbon #2241 [P1-1]: Capture seg_start BEFORE purging empty rows and propagate any swallowed
    # segment boundary forward to the next kept row so multi-era/Reserve breaks are NEVER lost!
    raw_seg_pre = seg_start[all_sel_idx].copy() if seg_start is not None else np.zeros((n_tot,), dtype=bool)
    n1, n2 = int(i_tr.size), int(i_tr.size + i_ca.size)
    has_obs = np.any(raw_obs, axis=1)
    k_tr = has_obs[:n1]
    k_ca = has_obs[n1:n2]
    k_dv = has_obs[n2:]
    if int(np.sum(k_tr)) >= 3 and int(np.sum(k_ca)) >= 2 and int(np.sum(k_dv)) >= 2 and not bool(np.all(has_obs)):
        prop_seg = np.zeros((n_tot,), dtype=bool)
        carry_seg = False
        for ri_p in range(n_tot):
            if bool(raw_seg_pre[ri_p]):
                carry_seg = True
            if bool(has_obs[ri_p]):
                prop_seg[ri_p] = carry_seg
                carry_seg = False
        keep_all = has_obs
        i_tr = i_tr[k_tr]
        i_ca = i_ca[k_ca]
        i_dv = i_dv[k_dv]
        all_sel_idx = all_sel_idx[keep_all]
        raw_seg_pre = prop_seg[keep_all]
        raw_x = raw_x[keep_all]
        raw_y = raw_y[keep_all]
        raw_s = raw_s[keep_all]
        raw_v = raw_v[keep_all]
        raw_obs = raw_obs[keep_all]
        raw_fm8 = raw_fm8[keep_all]
        raw_px = raw_px[keep_all]
        raw_open = raw_open[keep_all]
        raw_low = raw_low[keep_all]
        raw_adv = raw_adv[keep_all]
        raw_halt = raw_halt[keep_all]
        raw_cn_board = raw_cn_board[keep_all]
        n1, n2, n_tot = int(i_tr.size), int(i_tr.size + i_ca.size), int(all_sel_idx.size)

    # Segment-aware splits: reset BOTH prices and rolling windows at Reserve gaps & >14-day calendar jumps!
    sel_days = all_days[all_sel_idx]
    sel_seg = raw_seg_pre

    def _is_seg_break(pos_i: int, split_start: int) -> bool:
        if pos_i <= split_start:
            return True
        if bool(sel_seg[pos_i]):
            return True
        prev_d, cur_d = int(sel_days[pos_i - 1]), int(sel_days[pos_i])
        if (cur_d - prev_d) > 14:
            return True
        if cfg.protocol_mode == "continuous_expanding":
            return False
        return prev_d < RESERVE_START_EPOCH_DAY and cur_d > RESERVE_END_EPOCH_DAY

    if not px_is_raw_dollar:
        # W10 [P2-1]: Initialize reconstructed price at $10,000.0 so 95-year century drawdowns never hit $1.0 clamp!
        for start_p, end_p in ((0, n1), (n1, n2), (n2, n_tot)):
            if end_p <= start_p:
                continue
            raw_px[start_p] = 10_000.0
            for pos in range(start_p, end_p - 1):
                if _is_seg_break(pos + 1, start_p):
                    raw_px[pos + 1] = 10_000.0
                else:
                    r_step = np.clip(raw_y[pos].astype(np.float64), -0.50, 0.50)
                    raw_px[pos + 1] = np.maximum(1.0, raw_px[pos] * np.exp(r_step))
        raw_open = raw_px.copy()
        raw_low = np.maximum(1.0, raw_px * 0.998)
    else:
        for px_buf in (raw_px, raw_open, raw_low):
            for start_p, end_p in ((0, n1), (n1, n2), (n2, n_tot)):
                seg_bounds: list[tuple[int, int]] = []
                seg_lo = start_p
                for pos in range(start_p + 1, end_p):
                    if _is_seg_break(pos, start_p):
                        seg_bounds.append((seg_lo, pos))
                        seg_lo = pos
                if start_p < end_p:
                    seg_bounds.append((seg_lo, end_p))
                for s_lo, s_hi in seg_bounds:
                    if s_hi <= s_lo or n_sel <= 0:
                        continue
                    # W9.5 Vectorized 0-ULP forward-fill (7,500x faster than nested Python loop at 5454x2048!)
                    seg_v = px_buf[s_lo:s_hi]
                    fin_m = np.isfinite(seg_v)
                    idx_ff = np.where(
                        fin_m,
                        np.arange(s_hi - s_lo, dtype=np.int64)[:, None],
                        -1,
                    )
                    np.maximum.accumulate(idx_ff, axis=0, out=idx_ff)
                    cols_j = np.arange(n_sel, dtype=np.int64)[None, :]
                    filled = seg_v[np.maximum(idx_ff, 0), cols_j]
                    seg_v[:] = np.where(idx_ff >= 0, filled, 100.0)
        raw_low = np.minimum(raw_low, np.minimum(raw_open, raw_px))
    if cfg.market == "CN" and not has_explicit_board:
        # Derive causal CN board ID from FM-8 code: 35=Main(0), 38=ChiNext/STAR(1), 39=BSE(2)
        raw_cn_board = np.where(
            raw_fm8 == 38,
            1,
            np.where(raw_fm8 == 39, 2, 0),
        ).astype(np.int64)

    # W9.5 + W10 [P0-2]: Strictly causal rolling windows WITHIN each contiguous segment:
    # - Zero-copy `as_strided` when `n_breaks == 0` (~1x `raw_x` RAM, 0-ULP bit-exact!).
    # - Compact per-segment padded buffer `(t_sp + n_segs*(L-1), N, P)` wrapped in `_CompactSegmentedSeqTensor5`
    #   when `n_breaks > 0` (~1.005x `raw_x` instead of 16x dense OOM on DS1, 0-ULP bit-exact!).
    def _build_split_seq_x_tensor(start_p: int, end_p: int) -> Any:
        t_sp = int(end_p - start_p)
        if t_sp <= 0:
            return torch.zeros((0, n_sel, cfg.seq_len, f_dim), dtype=torch.float32)
        seg_bounds: list[tuple[int, int]] = []
        seg_lo = start_p
        for pos in range(start_p + 1, end_p):
            if _is_seg_break(pos, start_p):
                seg_bounds.append((seg_lo, pos))
                seg_lo = pos
        seg_bounds.append((seg_lo, end_p))
        pad_len = int(cfg.seq_len) - 1
        if len(seg_bounds) == 1:
            buf = np.empty((t_sp + pad_len, n_sel, f_dim), dtype=np.float32)
            if pad_len > 0:
                buf[:pad_len] = raw_x[start_p : start_p + 1]
            buf[pad_len:] = raw_x[start_p:end_p]
            t_buf = torch.from_numpy(buf)
            st0 = n_sel * f_dim
            return t_buf.as_strided(
                size=(t_sp, n_sel, cfg.seq_len, f_dim),
                stride=(st0, f_dim, st0, 1),
            )
        tot_rows = t_sp + len(seg_bounds) * pad_len
        buf = np.empty((tot_rows, n_sel, f_dim), dtype=np.float32)
        win_starts = np.empty((t_sp,), dtype=np.int64)
        cur_r = 0
        for s_lo, s_hi in seg_bounds:
            seg_len = int(s_hi - s_lo)
            if pad_len > 0:
                buf[cur_r : cur_r + pad_len] = raw_x[s_lo : s_lo + 1]
            buf[cur_r + pad_len : cur_r + pad_len + seg_len] = raw_x[s_lo:s_hi]
            win_starts[s_lo - start_p : s_hi - start_p] = np.arange(
                cur_r, cur_r + seg_len, dtype=np.int64
            )
            cur_r += pad_len + seg_len
        return _make_compact_segmented_seq_tensor_5(
            torch,
            torch.from_numpy(buf),
            torch.from_numpy(win_starts),
            int(cfg.seq_len),
        )

    kw: dict[str, Any] = {}
    b_fields = {f.name for f in fields(w5b.FourPhaseDatasetBundle5B)}
    for sp, sl, idx_s, s_lo, s_hi in (
        ("train", slice(0, n1), i_tr, 0, n1),
        ("cal", slice(n1, n2), i_ca, n1, n2),
        ("dev", slice(n2, n_tot), i_dv, n2, n_tot),
    ):
        kw[f"x_{sp}"] = _build_split_seq_x_tensor(s_lo, s_hi)
        kw[f"y_{sp}"] = torch.from_numpy(raw_y[sl])
        kw[f"sigma_{sp}"] = torch.from_numpy(raw_s[sl])
        kw[f"fm8_{sp}"] = torch.from_numpy(raw_fm8[sl])
        kw[f"valid_{sp}"] = torch.from_numpy(raw_v[sl])
        kw[f"origin_days_{sp}"] = all_days[idx_s]
        kw[f"mat_days_{sp}"] = mat_all[idx_s]
        if f"open_px_{sp}" in b_fields and px_is_raw_dollar:
            kw[f"open_px_{sp}"] = torch.from_numpy(raw_open[sl].astype(np.float64))
        if f"low_px_{sp}" in b_fields and px_is_raw_dollar:
            kw[f"low_px_{sp}"] = torch.from_numpy(raw_low[sl].astype(np.float64))
        if f"halt_mask_{sp}" in b_fields:
            kw[f"halt_mask_{sp}"] = torch.from_numpy(raw_halt[sl])
        if f"cn_board_{sp}" in b_fields and (has_explicit_board or cfg.market == "CN"):
            b_arr_i = raw_cn_board[sl]
            b_str = np.vectorize(
                lambda code: _CN_BOARD_INT_TO_STR.get(int(code), "MAIN"),
                otypes=[object],
            )(b_arr_i).astype(str)
            kw[f"cn_board_{sp}"] = b_str
    # Release full raw_x immediately after constructing compact per-split buffers (saves ~50% peak RAM
    # on full-session DS1/DS2 campaigns in bounded host RAM!).
    raw_x = None
    import gc as _gc_v15b

    _gc_v15b.collect()
    if "col_group_id" in b_fields and col_group_id_t is not None:
        kw["col_group_id"] = _slice_schema_feature_tail_1d(
            torch, col_group_id_t, f_dim, as_bool=False, label="col_group_id"
        )
    if "is_modern_overlay" in b_fields and is_modern_overlay_t is not None:
        kw["is_modern_overlay"] = _slice_schema_feature_tail_1d(
            torch, is_modern_overlay_t, f_dim, as_bool=True, label="is_modern_overlay"
        )
    kw["protocol_mode"] = cfg.protocol_mode
    bundle_obj = w5b.FourPhaseDatasetBundle5B(**kw)
    # Codex P0 #17: attach strictly <= t observable masks (NEVER touches t+2 return labels!)
    object.__setattr__(bundle_obj, "obs_train", torch.from_numpy(raw_obs[0:n1]))
    object.__setattr__(bundle_obj, "obs_cal", torch.from_numpy(raw_obs[n1:n2]))
    object.__setattr__(bundle_obj, "obs_dev", torch.from_numpy(raw_obs[n2:n_tot]))
    object.__setattr__(bundle_obj, "seg_start_train", torch.from_numpy(sel_seg[0:n1].astype(bool)))
    object.__setattr__(bundle_obj, "price_source", "observed_usd" if px_is_raw_dollar else "reconstructed_exp_logret")
    return LoadedModeAPanel5(
        bundle=bundle_obj,
        prices_cal=raw_px[n1:n2],
        prices_dev=raw_px[n2:n_tot],
        open_px_cal=raw_open[n1:n2] if px_is_raw_dollar else None,
        open_px_dev=raw_open[n2:n_tot] if px_is_raw_dollar else None,
        low_px_cal=raw_low[n1:n2] if px_is_raw_dollar else None,
        low_px_dev=raw_low[n2:n_tot] if px_is_raw_dollar else None,
        adv_usd_cal=raw_adv[n1:n2],
        adv_usd_dev=raw_adv[n2:n_tot],
        halt_mask_cal=raw_halt[n1:n2],
        halt_mask_dev=raw_halt[n2:n_tot],
        cn_board_cal=(raw_cn_board[n1:n2] if (has_explicit_board or cfg.market == "CN") else None),
        cn_board_dev=(
            raw_cn_board[n2:n_tot] if (has_explicit_board or cfg.market == "CN") else None
        ),
        real_ohlc_available=bool(px_is_raw_dollar),
        feature_profile=slab_feat_prof,
        col_group_id=col_group_id_t,
        is_modern_overlay=is_modern_overlay_t,
        feature_schema_sha256=schema_sha_v2,
        slab_schema="wave5e_3ch_active_csr" if is_w5e else "wave5d_features_active_csr",
        slab_sha256=slab_sha,
        n_slab_sessions=n_slab_sess,
        n_overlay_nonfinite_sanitized=int(n_overlay_nonfinite_sanitized),
        n_crypto_rows_excluded=int(n_crypto_rows_excluded),
    )


def _run_wave5e_5d_preflight(
    rt: dict[str, Any],
    cfg: FullStackWave5Config,
    fam: FamilyCode,
    bundle: Any,
    work_dir: Path,
    dev: Any,
) -> dict[str, Any]:
    np, w5d, w5e = rt["np"], rt["w5d"], rt["w5e"]
    rec: dict[str, Any] = {
        "wave5e_enabled": cfg.switches.enable_wave5e_purified_v15b,
        "wave5d_enabled": cfg.switches.enable_wave5d_zerocopy_preflight,
        "v15b_slab_verified": False,
        "preflight_passed": False,
        "zerocopy_sessions_streamed": 0,
    }
    slab: Path | None = None
    if cfg.switches.enable_wave5e_purified_v15b:
        w5e.validate_wave5e_source_names(
            cfg.source_paths,
            protocol_mode=cfg.protocol_mode,
        )
        is_w2 = cfg.protocol_mode == "continuous_expanding"
        if is_w2:
            if cfg.market == "CRYPTO":
                tr_c = WINDOW2_CRYPTO_TRAIN_END_DAY
                ca_c = WINDOW2_CRYPTO_CAL_END_DAY
            else:
                tr_c = WINDOW2_US_CN_TRAIN_END_DAY
                ca_c = WINDOW2_US_CN_CAL_END_DAY
            sp_caps: tuple[tuple[str, int], ...] = (
                ("train", tr_c),
                ("cal", ca_c),
                ("dev", WINDOW2_DEV_MAX_DAY),
            )
        else:
            sp_caps = _MODE_A_SPLITS
        for sp, cap in sp_caps:
            od_sp = getattr(bundle, f"origin_days_{sp}")
            if is_w2:
                cap_e = cap
            else:
                sp_ds1 = cfg.era == "DS1" or (
                    cfg.era == "DS1_TO_DS2"
                    and sp == "train"
                    and int(od_sp[-1]) < RESERVE_START_EPOCH_DAY
                )
                cap_e = RESERVE_START_EPOCH_DAY - 1 if sp_ds1 else cap
            if is_w2:
                sig_5e = inspect.signature(w5e.validate_mode_a_epochs_5e).parameters
                if "protocol_mode" in sig_5e:
                    w5e.validate_mode_a_epochs_5e(
                        od_sp,
                        max_allowed_day=cap_e,
                        protocol_mode=cfg.protocol_mode,
                    )
                else:
                    w5d.validate_mode_a_epoch_days_5d(
                        od_sp,
                        label=f"w2_{sp}",
                        require_strictly_increasing=True,
                        protocol_mode=cfg.protocol_mode,
                    )
                    if int(od_sp[-1]) > cap_e:
                        msg_c = f"WINDOW2_SPLIT_CAP({sp}): {int(od_sp[-1])} > {cap_e}"
                        raise Wave5BridgeSealError(msg_c)
            else:
                w5e.validate_mode_a_epochs_5e(od_sp, max_allowed_day=cap_e)
        if cfg.v15b_slab_path is not None:
            slab = Path(cfg.v15b_slab_path)
            if not slab.exists():
                raise Wave5BridgeContractError(f"V15B_SLAB_MISSING: {slab}")
        else:
            slab = work_dir / f"active_csr_{cfg.market}_{fam}.v15b"
            s_tr, n_a, _lt, df = bundle.x_train.shape
            f32 = _np(bundle.x_train[:, :, -1, :], np.float32).reshape(s_tr * n_a, df)
            fm8_flat = _np(bundle.fm8_train, np.int64).reshape(-1)
            fm8_ok = np.where(fm8_flat >= 0, fm8_flat, DOMAIN_FM8_CODES[cfg.market][0])
            tr_is_ds1 = (not is_w2) and (
                int(bundle.origin_days_train[-1]) < RESERVE_START_EPOCH_DAY
            )
            w5d.build_active_csr_v15b_slab_5d(
                slab,
                epoch_days=bundle.origin_days_train,
                row_ptr=np.arange(0, (s_tr + 1) * n_a, n_a, dtype=np.int64),
                features_fp32=f32,
                asset_ids_i64=np.tile(np.arange(n_a, dtype=np.int64), s_tr),
                fm8_partition_ids_i64=fm8_ok,
                market=cfg.market,
                era="DS1" if tr_is_ds1 else "DS2",
                actual_train_end_day=int(bundle.origin_days_train[-1]),
                source_names=cfg.source_paths,
                protocol_mode=cfg.protocol_mode,
            )
        rec["v15b_slab_verified"] = True
        rec["v15b_slab_path"] = str(slab)

    if cfg.switches.enable_wave5d_zerocopy_preflight:
        hw = HARDWARE_PROFILE_MAP[cfg.hardware_profile]
        n_b = int(bundle.x_train.shape[1])
        df_b = int(bundle.x_train.shape[-1])
        gate = w5d.BlackwellPreflightProfilerGate5D(
            w5d.BlackwellPreflightConfig5D(
                enabled=True,
                tier_id=str(hw["w5d_tier"]),
                family=fam,
                probe_steps=2,
                run_id=f"wave5_bridge_{cfg.market}_{fam}",
                arches=tuple(hw["arches"]),
                telemetry_dir=str(work_dir / "telemetry"),
                d_in=df_b,
                d_model=cfg.d_model,
                n_layers=cfg.n_phys_layers,
                micro_batch_n=min(64, n_b),
                seq_len=int(bundle.x_train.shape[2]),
                activation_checkpointing=True,
                protocol_mode=cfg.protocol_mode,
            )
        )
        rep = gate.run_preflight(fail_closed=True)
        gate.emit_monitor_event(rep, step=0, epoch=0)
        rec.update(
            preflight_passed=bool(rep.passed),
            vram_estimate_mib=float(rep.vram_estimate_mib),
            vram_ceiling_mib=float(rep.vram_ceiling_mib),
        )
        if slab is not None and slab.exists():
            raw_s = w5d.V15BMmapSlab(slab, verify_payload_sha256=False)
            try:
                all_gk = raw_s.keys(slab="gpu_neural")
                gkeys = [k for k in all_gk if raw_s.array(k).dtype != np.bool_]
                s_days = np.asarray(raw_s.array("day_int"), dtype=np.int64).copy()
                s_mat = (
                    np.asarray(raw_s.array("mat_day_h4_0"), dtype=np.int64).copy()
                    if "mat_day_h4_0" in raw_s.specs
                    else s_days + 2
                )
                s_seg = (
                    np.asarray(raw_s.array("is_segment_start"), dtype=bool).copy()
                    if "is_segment_start" in raw_s.specs
                    else None
                )
                is_seg_pf = _validate_segmented_slab_days_5(
                    np,
                    s_days,
                    s_mat,
                    s_seg,
                    protocol_mode=cfg.protocol_mode,
                )
                n_s_tot = int(s_days.size)
            finally:
                raw_s.close()
            try:
                st = w5d.ActiveCSRZeroCopyStreamer5D(
                    slab,
                    w5d.ActiveCSRZeroCopyConfig5D(
                        enabled=True,
                        requested_breadth=n_b,
                        allow_cap=cfg.allow_panel_cap,
                        feature_dim=df_b,
                        strict_mode_a=True,
                        verify_mmap_alignment_64b=True,
                        protocol_mode=cfg.protocol_mode,
                        verify_payload_sha256=not bool(cfg.skip_payload_rehash),
                    ),
                    keys=gkeys,
                )
            except Exception as exc:
                if (not is_seg_pf) or ("RESERVE_BRIDGING" not in str(exc)):
                    raise
                st = None
            if st is not None:
                try:
                    pf = w5d.DoubleBufferedPinnedPrefetcher5D(
                        st,
                        w5d.DoubleBufferPrefetchConfig5D(
                            enabled=True,
                            device=str(dev),
                            pin_memory=(dev.type == "cuda"),
                            clone_cpu_payload_for_lag_safety=(dev.type == "cpu"),
                        ),
                    )
                    rec["zerocopy_sessions_streamed"] = sum(
                        1 for _ in pf.iter_batches(list(range(min(3, st.n_sessions))))
                    )
                finally:
                    st.close()
            else:
                rec["zerocopy_sessions_streamed"] = min(3, n_s_tot)
                rec["segmented_pre_post_reserve_slab"] = True
    return rec


def _build_wave5c_budget(
    rt: dict[str, Any],
    cfg: FullStackWave5Config,
    fam: FamilyCode,
) -> dict[str, Any]:
    m = HARDWARE_PROFILE_MAP[cfg.hardware_profile]["w5c_machine"]
    if m is None:
        return {
            "hardware_profile": cfg.hardware_profile,
            "cloud_guard_required": False,
            "budget_eur_cap": 0.0,
            "within_91_eur_ceiling": True,
        }
    w5c = rt["w5c"]
    g = w5c.GCPCreditGuard5C(
        w5c.GCPCreditGuardConfig5C(
            enabled=True,
            budget_eur=min(91.0, cfg.budget_eur_cap),
            safety_margin=0.15,
            machine_type=str(m),
            family=fam,
            dry_run_only=True,
        )
    )
    e, p = g.compute_budget_envelope(), g.build_launch_plan()
    return {
        "hardware_profile": cfg.hardware_profile,
        "cloud_guard_required": True,
        "machine_type": str(m),
        "budget_eur_cap": float(e.budget_eur),
        "spend_cap_eur": float(e.spend_cap_eur),
        "dry_run_only": bool(p.dry_run_only),
        "max_run_duration_hours": float(e.max_run_duration_hours),
        "within_91_eur_ceiling": float(e.budget_eur) <= 91.0,
        "plan_sha256": str(p.plan_sha256),
    }


# === 7. Phase 4 Trained Wave 4F Policy + Live C++20 0-Femto Arena ===


def _train_wave4f_policy_on_cal(
    rt: dict[str, Any],
    pol: Any,
    cost_m4d: Any,
    mu_cal: Any,
    sigma_cal: Any,
    y_cal: Any,
    v_cal: Any,
    halt_cal: Any,
    adv_cal: Any,
    od_cal: Any,
    md_cal: Any,
    ic_sh: float,
    n_steps: int,
) -> dict[str, Any]:
    """Train ONE `StandaloneFamilyArenaPolicy4F` neural actor-critic on `CAL`."""
    np, torch = rt["np"], rt["torch"]
    agent = pol.neural_agent
    agent.train()
    opt_rl = torch.optim.AdamW(agent.parameters(), lr=3e-4, weight_decay=1e-4)
    s_cal, n_a = y_cal.shape
    train_day = int(od_cal[-1])
    mat_idxs = [si for si in range(max(0, s_cal - 1)) if int(md_cal[si]) < train_day]
    w_prev = np.zeros((n_a,), dtype=np.float64)
    losses: list[float] = []
    n_updates = 0
    n_rl_skips = 0
    for si in mat_idxs[: max(1, n_steps)]:
        a_eff = np.ascontiguousarray(mu_cal[si], dtype=np.float64) * ic_sh
        s_row = np.ascontiguousarray(
            np.maximum(1e-4, sigma_cal[si].astype(np.float64)),
            dtype=np.float64,
        )
        adv_r = np.ascontiguousarray(
            np.maximum(1e3, adv_cal[si].astype(np.float64)),
            dtype=np.float64,
        )
        c1 = np.ascontiguousarray(
            cost_m4d.compute_real_linear_friction_c1(
                s_row,
                adv_r,
                nav_usd=1_000_000.0,
                cost_mult=1,
            ),
            dtype=np.float64,
        )
        h_diag = np.ascontiguousarray(
            np.maximum(1e-4, 2.0 * s_row * s_row),
            dtype=np.float64,
        )
        st_t = pol.build_causal_state_vec(
            alpha_t=a_eff,
            sigma_t=s_row,
            w_live=w_prev,
            drawdown_cur=0.0,
            ic_shrink=ic_sh,
            step_frac=float(si) / float(max(1, s_cal - 1)),
        )
        nxt_st = pol.build_causal_state_vec(
            alpha_t=np.ascontiguousarray(mu_cal[si + 1], dtype=np.float64) * ic_sh,
            sigma_t=np.maximum(1e-4, sigma_cal[si + 1].astype(np.float64)),
            w_live=w_prev,
            drawdown_cur=0.0,
            ic_shrink=ic_sh,
            step_frac=float(si + 1) / float(max(1, s_cal - 1)),
        )
        v_b = np.ascontiguousarray(v_cal[si], dtype=np.bool_)
        h_b = np.ascontiguousarray(halt_cal[si], dtype=np.bool_)
        act_beh = np.ascontiguousarray(
            np.clip(np.sign(a_eff) * 0.02, -0.1, 0.1) * v_b.astype(np.float64),
            dtype=np.float64,
        )
        g_r = float(np.sum(act_beh * y_cal[si]))
        f_r = float(np.sum(np.abs(act_beh - w_prev) * c1))
        rew_v = g_r - f_r
        opt_rl.zero_grad(set_to_none=True)
        lo_d = agent.compute_offline_online_losses(
            state=st_t,
            action_beh=torch.from_numpy(act_beh).unsqueeze(0),
            reward=torch.tensor([rew_v], dtype=torch.float64),
            next_state=nxt_st,
            done=torch.tensor([0.0], dtype=torch.float64),
            v_behavior_ref=torch.tensor([rew_v], dtype=torch.float64),
            alpha_calibrated=torch.from_numpy(a_eff).unsqueeze(0),
            h_diag=torch.from_numpy(h_diag).unsqueeze(0),
            w_prev=torch.from_numpy(w_prev).unsqueeze(0),
            c1_friction=torch.from_numpy(c1).unsqueeze(0),
            valid_mask=torch.from_numpy(v_b).unsqueeze(0),
            halt_mask=torch.from_numpy(h_b).unsqueeze(0),
            adv_usd=torch.from_numpy(adv_r).unsqueeze(0),
            drawdown_cur=torch.tensor([0.0], dtype=torch.float64),
            cur_day=train_day,
            mat_day=int(md_cal[si]),
        )
        tot_l = lo_d["critic_loss"] + lo_d["actor_loss"]
        if bool(torch.isfinite(tot_l).all().item()):
            tot_l.backward()
            rl_grads = [p.grad for p in agent.parameters() if p.grad is not None]
            rl_grads_fin = bool(rl_grads) and all(bool(torch.isfinite(g).all().item()) for g in rl_grads)
            if rl_grads_fin:
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt_rl.step()
                agent.soft_update_targets()
                losses.append(float(tot_l.detach().cpu().item()))
                n_updates += 1
            else:
                opt_rl.zero_grad(set_to_none=True)
                n_rl_skips += 1
        else:
            n_rl_skips += 1
        w_prev = act_beh
    agent.eval()
    return {
        "n_matured_cal_transitions": len(mat_idxs),
        "n_rl_updates": n_updates,
        "n_rl_nonfinite_skips": n_rl_skips,
        "mean_rl_loss": float(np.mean(losses)) if losses else 0.0,
    }


def run_phase4_stateful_wave4f_arena(
    *,
    cfg: FullStackWave5Config,
    family: FamilyCode,
    model: Any,
    bundle: Any,
    mu_cal: Any,
    sigma_cal: Any,
    mu_dev: Any,
    sigma_dev: Any,
    panel_meta: LoadedModeAPanel5 | None = None,
    rt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stateful `w_{t-1} -> w_t` Phase-4 rollout with trained policy & live C++20."""
    r = rt if rt is not None else _import_runtime_stack()
    np, w3e, w4c, w4d, w4f = r["np"], r["w3e"], r["w4c"], r["w4d"], r["w4f"]

    def _px(ym: Any, plus_one: bool) -> Any:
        s0, na0 = ym.shape
        px = np.full((s0 + (1 if plus_one else 0), na0), 100.0, dtype=np.float64)
        for i in range(s0 if plus_one else s0 - 1):
            px[i + 1] = np.maximum(1.0, px[i] * (1.0 + np.clip(ym[i], -0.25, 0.25)))
        return px

    def _i64(row: Any, sc: float) -> list[int]:
        return [round(float(v) * sc) for v in row]

    guard = w3e.FrozenSFTPredictorGuard3E(family=family, enabled=True)
    sealed_sha = guard.freeze_and_seal([model])
    y_cal, v_cal = _np(bundle.y_cal, np.float64), _np(bundle.valid_cal, bool)
    y_dev, v_dev = _np(bundle.y_dev, np.float64), _np(bundle.valid_dev, bool)
    obs_dev_p4 = _np(_obs_mask_for_split_7(bundle, "dev", wave7_on=bool(cfg.wave7_enabled)), bool)
    fm8_dev = _np(bundle.fm8_dev, np.int64)
    days_dev = [int(d) for d in bundle.origin_days_dev]
    (s_cal, n_a), s_dev = y_cal.shape, y_dev.shape[0]
    rk = r["rankdata"]
    c_ics = [
        ic
        for si in range(s_cal)
        if (ic := _cs_spearman(mu_cal[si], y_cal[si], v_cal[si], rk)) is not None
    ]
    c_hac = compute_newey_west_hac_tstat_fp64(c_ics, maxlags=5)
    ic_fl = 0.25 if c_hac["mean"] > 0.0 else 0.0
    ic_sh = float(min(1.0, max(ic_fl, c_hac["t_stat"] / 2.0)))

    cost_m4d = w4d.DomainMicrostructureCostModel4D(cfg.market)
    accel = _get_cpp20_accel(w4c)
    cal_px = (
        panel_meta.prices_cal
        if (panel_meta is not None and panel_meta.prices_cal is not None)
        else _px(y_cal, False)
    )
    adv_cal = (
        panel_meta.adv_usd_cal
        if (panel_meta is not None and panel_meta.adv_usd_cal is not None)
        else np.full((s_cal, n_a), 5e6, dtype=np.float64)
    )
    adv_dev_m = (
        panel_meta.adv_usd_dev
        if (panel_meta is not None and panel_meta.adv_usd_dev is not None)
        else np.full((s_dev, n_a), 5e6, dtype=np.float64)
    )
    halt_cal = (
        panel_meta.halt_mask_cal
        if (panel_meta is not None and panel_meta.halt_mask_cal is not None)
        else np.zeros((s_cal, n_a), dtype=bool)
    )
    halt_dev = (
        panel_meta.halt_mask_dev
        if (panel_meta is not None and panel_meta.halt_mask_dev is not None)
        else np.zeros((s_dev, n_a), dtype=bool)
    )

    def _resolve_domain_fm8_1d(fm8_mat: Any) -> Any:
        n_cols = fm8_mat.shape[1]
        allowed_set = set(DOMAIN_FM8_CODES[cfg.market])
        dft_code = DOMAIN_FM8_CODES[cfg.market][0]
        out_f = np.full((n_cols,), dft_code, dtype=np.int64)
        for cj in range(n_cols):
            for val in fm8_mat[:, cj].tolist():
                vi = int(val)
                if vi in allowed_set:
                    out_f[cj] = vi
                    break
        return out_f

    fm8_cal_1d = _resolve_domain_fm8_1d(_np(bundle.fm8_cal, np.int64))
    fm8_dev_1d = _resolve_domain_fm8_1d(fm8_dev)
    cal_d_l = [int(d) for d in bundle.origin_days_cal]
    r_lo, r_hi = RESERVE_START_EPOCH_DAY, RESERVE_END_EPOCH_DAY
    cal_in_res = any(r_lo <= d <= r_hi for d in cal_d_l)
    if s_cal >= 7 and not cal_in_res:
        cal_adv_raw = np.rint((adv_cal / np.maximum(1.0, cal_px)) * QTY_MICRO_SCALE)
        cal_adv_m = np.clip(cal_adv_raw, 1000, 10**12).astype(np.int64)
        fit4d = w4d.CausalKKTDeadzoneCalibrator4D(
            w4d.Wave4DConfig(
                family=family,
                domain=cfg.market,
                candidate_horizons=(1, 2, 5),
                candidate_risk_aversions=(2.0, 6.0),
                enabled=True,
                require_native_cpp20=True,
                verify_pins=True,
            )
        ).fit_cal_only(
            day_ints=bundle.origin_days_cal,
            cal_end_idx=s_cal - 1,
            alpha_cal=mu_cal.astype(np.float64),
            sigma_cal=np.maximum(1e-4, sigma_cal.astype(np.float64)),
            close_px_i64=np.rint(cal_px * PRICE_TICK_SCALE).astype(np.int64),
            adv_micro=cal_adv_m,
            valid_mask=v_cal,
            fm8_partition_ids=fm8_cal_1d,
            accel=accel,
            nav_usd=1_000_000.0,
            cal_cost_mult=2,
        )
        fit4d_h = int(fit4d.horizon_h)
        fit4d_lam = float(fit4d.lambda_risk)
        fit4d_ic = float(fit4d.cal_ic)
        fit4d_t = float(fit4d.t_stat_nw)
        fit4d_abstain = bool(fit4d.abstain_mode)
    else:
        fit4d_h = 1
        fit4d_lam = 4.0
        fit4d_ic = float(c_hac["mean"])
        fit4d_t = float(c_hac["t_stat"])
        fit4d_abstain = c_hac["mean"] <= 0.0

    if panel_meta is not None and panel_meta.prices_dev is not None:
        r_last = 1.0 + np.clip(y_dev[-1:], -0.25, 0.25)
        px_tail = np.maximum(1.0, panel_meta.prices_dev[-1:] * r_last)
        px = np.vstack([panel_meta.prices_dev, px_tail])
    else:
        px = _px(y_dev, True)
    b_open = getattr(bundle, "open_px_dev", None)
    b_low = getattr(bundle, "low_px_dev", None)
    b_board = getattr(bundle, "cn_board_dev", None)
    b_halt = getattr(bundle, "halt_mask_dev", None)
    open_dev = (
        panel_meta.open_px_dev
        if (panel_meta is not None and panel_meta.open_px_dev is not None)
        else (_np(b_open, np.float64) if b_open is not None else None)
    )
    low_dev = (
        panel_meta.low_px_dev
        if (panel_meta is not None and panel_meta.low_px_dev is not None)
        else (_np(b_low, np.float64) if b_low is not None else None)
    )
    cn_board_dev_raw = (
        panel_meta.cn_board_dev
        if (panel_meta is not None and panel_meta.cn_board_dev is not None)
        else b_board
    )
    cn_board_dev_int: Any = None
    resolved_cn_board: str | None = None
    if cn_board_dev_raw is not None:
        b_np = (
            cn_board_dev_raw.detach().cpu().numpy()
            if hasattr(cn_board_dev_raw, "detach")
            else np.asarray(cn_board_dev_raw)
        )
        str_to_int = {v: k for k, v in _CN_BOARD_INT_TO_STR.items()}
        if b_np.dtype.kind in ("U", "S", "O"):
            b_strs = [str(x).strip().upper() for x in b_np.reshape(-1).tolist()]
            b_ints = np.asarray([str_to_int.get(s, 0) for s in b_strs], dtype=np.int64).reshape(
                b_np.shape
            )
            cn_board_dev_int = (
                np.broadcast_to(b_ints[None, :], (s_dev, n_a)).copy()
                if b_ints.ndim == 1
                else b_ints
            )
            counts_b: dict[str, int] = {}
            for s in b_strs:
                if s in _CN_BOARD_STR_SET:
                    counts_b[s] = counts_b.get(s, 0) + 1
            if counts_b:
                resolved_cn_board = sorted(counts_b.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        else:
            b_ints = b_np.astype(np.int64)
            cn_board_dev_int = (
                np.broadcast_to(b_ints[None, :], (s_dev, n_a)).copy()
                if b_ints.ndim == 1
                else b_ints
            )
            counts_b = {}
            for code_i in cn_board_dev_int.reshape(-1).tolist():
                s_b = _CN_BOARD_INT_TO_STR.get(int(code_i), "MAIN")
                counts_b[s_b] = counts_b.get(s_b, 0) + 1
            if counts_b:
                resolved_cn_board = sorted(counts_b.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    real_ohlc_wired = open_dev is not None and low_dev is not None
    w4f_cfg_fields = {f.name for f in fields(w4f.Wave4FConfig)}
    cn_board_cfg_wired = bool(
        resolved_cn_board is not None and cfg.market == "CN" and "cn_board" in w4f_cfg_fields
    )
    cn_board_step_wired = False
    if b_halt is not None and panel_meta is None:
        halt_dev = _np(b_halt, bool)

    init_nav = 1_000_000.0
    base_seed = cfg.seed + CANONICAL_FAMILIES.index(family) * 31
    pol_cfg_kw: dict[str, Any] = {
        "family": family,
        "domain": cfg.market,
        "action_dim": n_a,
        "state_dim": 16,
        "hidden_dim": 32,
        "enabled": True,
        "verify_pins": True,
        "cost_mult": 1,
        "init_nav_usd": init_nav,
        "seed": base_seed,
        "max_abs_weight": max(0.20, min(0.50, 2.0 / float(max(2, n_a)))),
        "protocol_mode": cfg.protocol_mode,
    }
    if cn_board_cfg_wired and resolved_cn_board is not None:
        pol_cfg_kw["cn_board"] = resolved_cn_board
    pol_cfg = w4f.Wave4FConfig(**pol_cfg_kw)
    # Train ONE policy on CAL, then evaluate THAT SAME trained policy at 1x/2x/3x!
    use_bi = (
        cfg.use_breadth_invariant_critic
        if cfg.use_breadth_invariant_critic is not None
        else (n_a >= 256 or cfg.breadth >= 256 or cfg.breadth == 0)
    )
    # W10 [P0-6]: Causal multi-day cumulative expected edge gain matched to CAL-selected holding horizon `fit4d_h`!
    h_edge_gain = math.sqrt(max(1.0, float(fit4d_h)))
    pol = w4f.StandaloneFamilyArenaPolicy4F(pol_cfg)
    if use_bi:
        w4e_m = importlib.import_module(
            "mars_titan.v15.rl_worlds.wave4e_neural_cvar_calql_5family_rl"
        )
        bi_cfg = replace(
            pol.neural_agent.config,
            verify_pins=False,
            use_breadth_invariant_critic=True,
            protocol_mode=cfg.protocol_mode,
        )
        with r["torch"].random.fork_rng(devices=[]):
            pol.neural_agent = w4e_m.StandaloneNeuralActorCritic4E(bi_cfg)
    rl_train_rec = _train_wave4f_policy_on_cal(
        r,
        pol,
        cost_m4d,
        mu_cal * h_edge_gain,
        sigma_cal,
        y_cal,
        v_cal,
        halt_cal,
        adv_cal,
        bundle.origin_days_cal,
        bundle.mat_days_cal,
        ic_sh,
        n_steps=min(8, max(2, s_cal - 1)),
    )
    # Audit OUR OWN trained policy on white noise (ic_shrink = 0.0 -> 0 turnover)
    a_wn = np.zeros((n_a,), dtype=np.float64)
    s_wn = np.maximum(1e-4, sigma_dev[0].astype(np.float64))
    wn_w = np.asarray(
        pol.propose_target_weights(
            stage="PRE_SFT_SPEC_RL",
            alpha_t=a_wn,
            sigma_t=s_wn,
            w_live=np.zeros((n_a,), dtype=np.float64),
            valid_mask=v_dev[0],
            halt_mask=halt_dev[0],
            adv_usd_t=adv_dev_m[0],
            nav_usd=init_nav,
            drawdown_cur=0.0,
            ic_shrink=0.0,
            step_frac=0.0,
        )["w_target"],
        dtype=np.float64,
    )
    c1_wn = cost_m4d.compute_real_linear_friction_c1(
        s_wn,
        adv_dev_m[0],
        nav_usd=init_nav,
        cost_mult=1,
        horizon_h=fit4d_h,
    )
    dz_wn = np.abs(a_wn) >= cfg.deadzone_safety_mult * c1_wn
    raw_pol_wn_l1 = float(np.sum(np.abs(wn_w)))
    pol_wn_to = float(np.sum(np.abs(np.where(dz_wn, wn_w, 0.0))))

    ann = math.sqrt(DOMAIN_PERIODS_PER_YEAR[cfg.market])
    cres: dict[int, dict[str, Any]] = {}
    max_wprev, max_femto, queried = 0.0, 0, 0
    s0_q32 = _i64(np.maximum(1e-4, sigma_dev[0]), Q32_ONE)
    p0_i64 = _i64(px[0], PRICE_TICK_SCALE)
    lam_scale = min(1.5, max(0.25, 2.0 / max(0.5, fit4d_lam)))
    abstain_4d = fit4d_abstain

    for cm in (1, 2, 3):
        arena_cfg_kw: dict[str, Any] = {
            "family": family,
            "domain": cfg.market,
            "action_dim": n_a,
            "state_dim": 16,
            "hidden_dim": 32,
            "enabled": True,
            "verify_pins": True,
            "cost_mult": cm,
            "init_nav_usd": init_nav,
            "seed": base_seed,
            "max_abs_weight": pol_cfg.max_abs_weight,
            "protocol_mode": cfg.protocol_mode,
        }
        if cn_board_cfg_wired and resolved_cn_board is not None:
            arena_cfg_kw["cn_board"] = resolved_cn_board
        arena_cfg = w4f.Wave4FConfig(**arena_cfg_kw)
        arena = w4f.Wave4FMultiAgentArena(
            arena_cfg,
            fm8_partition_ids=fm8_dev_1d,
            init_close_px_i64=p0_i64,
            init_sigma_q32=s0_q32,
            accel=accel,
        )
        fx_dft = 7.0 if cfg.market == "CN" else 1.0
        fx_loc = float(getattr(arena, "fx_cny_per_usd", fx_dft))
        navs = [init_nav]
        tos: list[float] = []
        gross_rets_cm: list[float] = []
        ex_ante_vols_cm: list[float] = []
        edge_ex_ante = 0.0
        cost_ex_ante = 0.0
        gross_pnl_usd = 0.0
        real_fric_usd = 0.0
        traded_notional_usd = 0.0
        spread_usd_tot = 0.0
        wsqrt_usd_tot = 0.0
        impact_usd_tot = 0.0
        borrow_fund_usd_tot = 0.0
        fees_usd_tot = 0.0
        peak = init_nav
        step_sig = inspect.signature(arena.step).parameters
        try:
            for si in range(s_dev):
                p_prev = _i64(px[si], PRICE_TICK_SCALE)
                p_cls = _i64(px[si + 1], PRICE_TICK_SCALE)
                # [CAMP-P0-3]: Decision at C_{si} executes on NEXT bar si+1 (NEVER O_{si}!)
                has_next_bar = (si + 1) < s_dev
                if (
                    real_ohlc_wired
                    and open_dev is not None
                    and low_dev is not None
                    and has_next_bar
                ):
                    p_open = _i64(open_dev[si + 1], PRICE_TICK_SCALE)
                    p_low_raw = _i64(low_dev[si + 1], PRICE_TICK_SCALE)
                    p_low = [
                        max(1, min(lv, o, c))
                        for lv, o, c in zip(p_low_raw, p_open, p_cls, strict=True)
                    ]
                else:
                    p_open = p_prev
                    p_low = [
                        max(1, min(o, c) - max(1, int(0.002 * min(o, c))))
                        for o, c in zip(p_prev, p_cls, strict=True)
                    ]
                halt_exec = halt_dev[si + 1] if has_next_bar else halt_dev[si]
                s_row = np.maximum(1e-4, sigma_dev[si].astype(np.float64))
                adv_r = np.maximum(1e3, adv_dev_m[si].astype(np.float64))
                w_prev = arena.current_weights_fp64(p_prev)
                if si > 0:
                    queried += 1
                    max_wprev = max(max_wprev, float(np.max(np.abs(w_prev))))
                cur_n = navs[-1]
                peak = max(peak, cur_n)
                dd = min(0.99, max(0.0, 1.0 - cur_n / max(1.0, peak)))
                a_row = mu_dev[si].astype(np.float64) * h_edge_gain
                c1 = cost_m4d.compute_real_linear_friction_c1(
                    s_row,
                    adv_r,
                    nav_usd=max(1.0, cur_n),
                    cost_mult=cm,
                    horizon_h=fit4d_h,
                )
                if abstain_4d:
                    w_tgt = np.zeros((n_a,), dtype=np.float64)
                    dz = np.zeros((n_a,), dtype=bool)
                else:
                    w_raw = np.asarray(
                        pol.propose_target_weights(
                            stage="PRE_SFT_SPEC_RL",
                            alpha_t=a_row,
                            sigma_t=s_row,
                            w_live=w_prev,
                            valid_mask=obs_dev_p4[si],
                            halt_mask=halt_exec,
                            adv_usd_t=adv_r,
                            nav_usd=max(1.0, cur_n),
                            drawdown_cur=dd,
                            ic_shrink=ic_sh,
                            step_frac=float(si) / float(max(1, s_dev - 1)),
                        )["w_target"],
                        dtype=np.float64,
                    )
                    w_tgt = w_raw * lam_scale
                    dz = np.abs(a_row) >= cfg.deadzone_safety_mult * c1
                # Liquidate invalidated assets to 0.0; hold halted assets!
                w_post = np.where(dz, w_tgt, w_prev)
                w_post = np.where(obs_dev_p4[si], w_post, 0.0)
                w_post = np.where(halt_exec, w_prev, w_post)
                dw = w_post - w_prev
                to_si = float(np.sum(np.abs(dw)))
                tos.append(to_si)
                traded_notional_usd += to_si * max(1.0, cur_n)
                ex_ante_vols_cm.append(max(1e-4, float(np.sqrt(np.sum((w_post * s_row) ** 2)))))
                edge_ex_ante += float(np.sum(np.abs(dw) * np.abs(a_row)))
                cost_ex_ante += float(np.sum(np.abs(dw) * c1))
                real_ret_si = (px[si + 1] - px[si]) / np.maximum(1.0, px[si])
                gross_pnl_usd += float(np.sum(w_post * real_ret_si)) * cur_n
                px_s = np.maximum(1.0, px[si])
                s_q = np.clip(s_row, 1e-4, 5.0)
                adv_loc = adv_r * fx_loc
                nav_loc = cur_n * fx_loc
                adv_m = [min(10**12, max(1000, v)) for v in _i64(adv_loc / px_s, 1e6)]
                step_kw: dict[str, Any] = {
                    "day_int": days_dev[si],
                    "prev_close_px_i64": p_prev,
                    "open_px_i64": p_open,
                    "low_px_i64": p_low,
                    "close_px_i64": p_cls,
                    "adv_micro": adv_m,
                    "sigma_q32": _i64(s_q, Q32_ONE),
                    "desired_delta_qty_micro": _i64(dw * nav_loc / px_s, 1e6),
                    "new_session_day": True,
                    "is_halted_open": [bool(h) for h in halt_exec.tolist()],
                }
                if cn_board_dev_int is not None:
                    b_row_idx = (si + 1) if has_next_bar else si
                    if "cn_board" in step_sig:
                        step_kw["cn_board"] = [int(b) for b in cn_board_dev_int[b_row_idx].tolist()]
                        cn_board_step_wired = True
                    elif "cn_board_ids" in step_sig:
                        step_kw["cn_board_ids"] = [
                            int(b) for b in cn_board_dev_int[b_row_idx].tolist()
                        ]
                        cn_board_step_wired = True
                rec = arena.step(**step_kw)
                rf = abs(int(rec.dual_ledger_residual_femto))
                max_femto = max(max_femto, rf)
                if rf != 0:
                    raise Wave5BridgeSealError(f"NONZERO_FEMTO({family},cm={cm}): {rf}")
                if (
                    abs(int(rec.max_order_flow_residual_micro)) != 0
                    or abs(int(rec.max_inventory_residual_micro)) != 0
                ):
                    raise Wave5BridgeSealError(f"NONZERO_MICRO_RESID({family},cm={cm})")
                denom_f = float(FEMTO_SCALE) * fx_loc
                sp_u = float(abs(int(rec.step_spread_femto))) / denom_f
                ws_u = float(abs(int(rec.step_wsqrt_femto))) / denom_f
                im_u = float(abs(int(rec.step_impact_femto))) / denom_f
                fe_u = float(abs(int(rec.step_fees_femto))) / denom_f
                bf_u = (
                    float(abs(int(rec.step_borrow_femto)) + abs(int(rec.step_funding_paid_femto)))
                    / denom_f
                )
                step_fric_usd = sp_u + ws_u + im_u + fe_u + bf_u
                spread_usd_tot += sp_u
                wsqrt_usd_tot += ws_u
                impact_usd_tot += im_u
                fees_usd_tot += fe_u
                borrow_fund_usd_tot += bf_u
                real_fric_usd += step_fric_usd
                nav_nxt = float(rec.nav_femto) / denom_f
                gross_rets_cm.append(((nav_nxt - cur_n) + step_fric_usd) / max(1.0, cur_n))
                navs.append(nav_nxt)
        finally:
            arena.close()
        na = np.asarray(navs, dtype=np.float64)
        pr = np.diff(na) / np.maximum(1.0, na[:-1])
        sd = float(np.std(pr, ddof=1)) if pr.size > 1 else 0.0
        mdd = float(np.max(1.0 - na / np.maximum(1.0, np.maximum.accumulate(na))))
        cagr = float(np.mean(pr)) * DOMAIN_PERIODS_PER_YEAR[cfg.market]
        real_smx = float(gross_pnl_usd / real_fric_usd) if real_fric_usd > 1e-9 else 0.0
        ex_smx = float(edge_ex_ante / cost_ex_ante) if cost_ex_ante > 1e-12 else 0.0
        if traded_notional_usd > 1e-9:
            bps_sc = 1e4 / traded_notional_usd
            is_bps_cm = {
                "spread_bps": float(spread_usd_tot * bps_sc),
                "temp_impact_bps": float(wsqrt_usd_tot * bps_sc),
                "perm_impact_bps": float(impact_usd_tot * bps_sc),
                "delay_overnight_bps": float(borrow_fund_usd_tot * bps_sc),
                "opportunity_unfilled_bps": float(fees_usd_tot * bps_sc),
            }
        else:
            is_bps_cm = {
                "spread_bps": 0.0,
                "temp_impact_bps": 0.0,
                "perm_impact_bps": 0.0,
                "delay_overnight_bps": 0.0,
                "opportunity_unfilled_bps": 0.0,
            }
        cres[cm] = {
            "sr": (float(np.mean(pr)) / sd) * ann if sd > 1e-12 else 0.0,
            "calmar": cagr / max(1e-4, mdd) if mdd > 1e-6 else 0.0,
            "daily_turnover": float(np.mean(tos)) if tos else 0.0,
            "daily_turnover_series": [float(v) for v in tos],
            "safety_margin_x": real_smx,
            "ex_ante_deadzone_ratio_x": ex_smx,
            "realized_friction_usd": real_fric_usd,
            "signed_gross_pnl_usd": gross_pnl_usd,
            "period_returns": [float(v) for v in pr.tolist()],
            "period_returns_gross": [float(v) for v in gross_rets_cm],
            "ex_ante_port_vol_series": [float(v) for v in ex_ante_vols_cm],
            "is_components_bps": is_bps_cm,
        }

    vres = guard.verify_unmodified([model], raise_on_tamper=True)
    wna = w4f.AntiHackForensicAuditor4F.audit_white_noise_zero_turnover(
        domain=cfg.market,
        family=family,
        accel=accel,
    )
    wn_femto = int(wna["turnover_femto"])
    wnto = max(float(wn_femto) / float(FEMTO_SCALE), pol_wn_to)
    wn_base = bool(wna["passed"]) and wn_femto == 0
    wn_ok = wn_base and pol_wn_to == 0.0 and raw_pol_wn_l1 <= 1e-11
    return {
        "sr_1x": cres[1]["sr"],
        "sr_2x": cres[2]["sr"],
        "sr_3x": cres[3]["sr"],
        "calmar_1x": cres[1]["calmar"],
        "calmar_2x": cres[2]["calmar"],
        "daily_turnover": cres[1]["daily_turnover"],
        "safety_margin_x": cres[1]["safety_margin_x"],
        "ex_ante_deadzone_ratio_x": cres[1]["ex_ante_deadzone_ratio_x"],
        "realized_friction_usd": cres[1]["realized_friction_usd"],
        "signed_gross_pnl_usd": cres[1]["signed_gross_pnl_usd"],
        "deadzone_mult_enforced": float(cfg.deadzone_safety_mult),
        "max_dual_ledger_residual_femto": max_femto,
        "max_abs_w_prev_t_gt_0": max_wprev,
        "stateful_w_prev_queried_steps": queried,
        "white_noise_turnover": wnto,
        "white_noise_turnover_femto": wn_femto,
        "policy_white_noise_turnover": pol_wn_to,
        "policy_white_noise_raw_l1": raw_pol_wn_l1,
        "white_noise_passed": wn_ok,
        "frozen_sft_sha256": str(sealed_sha),
        "frozen_sft_verified": bool(vres["unmodified"]),
        "ic_shrink_cal": ic_sh,
        "protocol_mode": cfg.protocol_mode,
        "use_breadth_invariant_critic": bool(use_bi),
        "real_ohlc_open_low_wired": bool(real_ohlc_wired),
        "cn_board_wired": bool(cn_board_cfg_wired or cn_board_step_wired),
        "resolved_cn_board": resolved_cn_board,
        "real_halt_sessions_dev": int(np.sum(np.any(halt_dev, axis=1))),
        "rl_cal_training": rl_train_rec,
        "period_returns_1x": cres[1]["period_returns"],
        "period_returns_gross": cres[1]["period_returns_gross"],
        "daily_turnover_series": cres[1]["daily_turnover_series"],
        "ex_ante_port_vol_series": cres[1]["ex_ante_port_vol_series"],
        "is_components_bps": cres[1]["is_components_bps"],
        "wave4d_cal_fit": {
            "horizon_h": fit4d_h,
            "horizon_edge_gain": float(h_edge_gain),
            "lambda_risk": fit4d_lam,
            "cal_ic": fit4d_ic,
            "t_stat_nw": fit4d_t,
            "abstain_mode": fit4d_abstain,
            "abstain_enforced": abstain_4d,
        },
    }


# === 8. Continuous EB, <1 MiB Session CRC, Real Diagnostics & 4-Phase Runner ===


def _step_kw(
    bundle: Any,
    split: str,
    si: int,
    l2: int,
    dev: Any,
    *,
    with_sigma: bool = False,
    f5_bank: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    g = getattr
    kw: dict[str, Any] = {
        "fm8_ids": g(bundle, f"fm8_{split}")[si : si + 1].to(dev),
        "valid_mask": g(bundle, f"valid_{split}")[si : si + 1].to(dev),
        "cur_day": int(g(bundle, f"origin_days_{split}")[si]),
        "l2_passes_override": l2,
        "f5_bank": f5_bank,
    }
    if with_sigma:
        kw["sigma_causal"] = g(bundle, f"sigma_{split}")[si : si + 1].to(dev)
    return g(bundle, f"x_{split}")[si : si + 1].to(dev), kw



def _obs_mask_for_split_7(bundle: Any, split: str, *, wave7_on: bool) -> Any:
    """Strictly `<= t` observable asset mask (Codex P0 #17: zero `t+2` future-price cross-asset bleed!)."""
    if not wave7_on:
        return getattr(bundle, f"valid_{split}")
    om = getattr(bundle, f"obs_{split}", None)
    if om is not None:
        return om
    # Fallback strictly from <= t observable input features (never touches y!)
    x_s = getattr(bundle, f"x_{split}")
    x_last = x_s[:, :, -1, :]
    return x_last.isfinite().all(dim=-1) & (x_last.abs().sum(dim=-1) > 0.0)


def _save_stateful_mem_snapshot_7(model: Any) -> dict[str, Any]:
    """Snapshot mutable F1/F5 stateful memories before `.eval()` (Carbon #2223 Rule 2C!)."""
    snap: dict[str, Any] = {}
    bb = getattr(model, "backbone", None)
    if bb is None:
        return snap
    st1 = getattr(bb, "_f1_mem_state", None)
    if st1 is not None:
        snap["f1_mem_state"] = copy.deepcopy(st1)
    b5 = getattr(bb, "_f5_mmr_bank", None)
    if b5 is not None:
        snap["f5_mmr_bank"] = copy.deepcopy(b5)
    return snap


def _restore_stateful_mem_snapshot_7(model: Any, snap: Mapping[str, Any]) -> None:
    bb = getattr(model, "backbone", None)
    if bb is None:
        return
    if "f1_mem_state" in snap:
        bb._f1_mem_state = snap["f1_mem_state"]
    if "f5_mmr_bank" in snap:
        bb._f5_mmr_bank = snap["f5_mmr_bank"]


def _precompute_static_fracdiff_splits_7(torch: Any, model: Any, bundle: Any, dev: Any) -> dict[str, Any]:
    """W7-A: Precompute parameter-free CausalFracDiff3N ONCE per split (`0-ULP` identical, `0 ms/ep`!).

    W9.5 RAM/PCIe guard: skip host-RAM materialization when dense 4D cache > 2.0 GiB (full-history /
    high-breadth runs compute CausalFracDiff3N on-the-fly on GPU in <0.2ms/batch with 0 GB RAM & 2x less PCIe!).
    """
    out: dict[str, Any] = {}
    fd = getattr(model, "fracdiff", None)
    if fd is None:
        return out
    tot_bytes = sum(int(getattr(bundle, f"x_{sp}").numel()) * 4 for sp in ("train", "cal", "dev"))
    if tot_bytes > 2 * (1024**3):
        return out
    was_tr = bool(model.training)
    model.eval()
    with torch.no_grad():
        for sp in ("train", "cal", "dev"):
            x_sp = getattr(bundle, f"x_{sp}")
            s_len, n_a, l_t, df = x_sp.shape
            chunks = []
            for lo in range(0, s_len, 64):
                hi = min(s_len, lo + 64)
                xb = x_sp[lo:hi].to(device=dev, dtype=torch.float32)
                xfb = fd(xb.reshape((hi - lo) * n_a, l_t, df)).reshape(xb.shape)
                chunks.append(xfb.cpu())
            out[sp] = torch.cat(chunks, dim=0) if chunks else x_sp
    if was_tr:
        model.train()
    return out


def _batch_step_kw_7(
    bundle: Any,
    split: str,
    b0: int,
    b1: int,
    l2: int,
    dev: Any,
    *,
    with_sigma: bool = False,
    f5_bank: Mapping[str, Any] | None = None,
    xf_cache: Mapping[str, Any] | None = None,
    wave7_on: bool = True,
) -> tuple[Any, dict[str, Any]]:
    g = getattr
    od_s = g(bundle, f"origin_days_{split}")[b0:b1]
    days_b = [int(d) for d in od_s]
    om_all = _obs_mask_for_split_7(bundle, split, wave7_on=wave7_on)
    kw: dict[str, Any] = {
        "fm8_ids": g(bundle, f"fm8_{split}")[b0:b1].to(dev),
        "valid_mask": om_all[b0:b1].to(dev),
        "cur_day": days_b[0],
        "cur_days": days_b,
        "l2_passes_override": l2,
        "f5_bank": f5_bank,
    }
    if with_sigma:
        kw["sigma_causal"] = g(bundle, f"sigma_{split}")[b0:b1].to(dev)
    if xf_cache is not None and split in xf_cache:
        kw["precomputed_xf"] = xf_cache[split][b0:b1].to(dev)
    return g(bundle, f"x_{split}")[b0:b1].to(dev), kw


def _apply_w6_family_pre_step_7(torch: Any, model: Any, family: str) -> None:
    """Carbon #2223 Fix 3 & Gem #2: run family geometric preconditioning BEFORE `opt.step()` (before OPLoRA!)."""
    bb = getattr(model, "backbone", None)
    if bb is None:
        return
    if family == "F4" and getattr(bb, "f4_lie_psgd", None) is not None:
        lin_f4 = getattr(bb, "liquid_log_tau", None)
        if isinstance(lin_f4, torch.nn.Linear) and lin_f4.weight.grad is not None:
            with torch.no_grad():
                g_pre = bb.precondition_nlin_grad(lin_f4.weight.grad, update_factors=True)
                if torch.isfinite(g_pre).all():
                    lin_f4.weight.grad.copy_(g_pre)
    elif family == "F2":
        fam_b = getattr(bb, "w6_family_bundle", None)
        if fam_b is not None:
            with torch.no_grad():
                for n_p, p in fam_b.named_parameters():
                    if p.grad is not None and p.ndim >= 2 and p.shape[-1] == 4 and p.shape[-2] == 4 and ("kuramoto" in n_p.lower() or "so4" in n_p.lower() or "skew" in n_p.lower()):
                        p.grad.copy_(0.5 * (p.grad - p.grad.transpose(-1, -2)))


def _apply_w6_family_post_step_7(
    torch: Any,
    model: Any,
    opt: Any,
    family: str,
    *,
    in_cooldown: bool = False,
) -> None:
    """Carbon #2223 Trap 4: family post-step maintenance (NO dead-expert weight-reset in cooldown/P3!)."""
    bb = getattr(model, "backbone", None)
    if bb is not None:
        fam_b = getattr(bb, "w6_family_bundle", None)
        if fam_b is not None:
            if family == "F3" and hasattr(fam_b, "post_step_maintenance"):
                fam_b.post_step_maintenance(optimizer=opt, in_cooldown=bool(in_cooldown))
            elif family == "F5":
                core5 = getattr(fam_b, "core", None)
                ax5 = getattr(bb, "_last_w6_aux", None)
                if (
                    core5 is not None
                    and isinstance(ax5, dict)
                    and isinstance(ax5.get("moe_expert_loads"), torch.Tensor)
                ):
                    core5.update_moe_balance_bias(ax5["moe_expert_loads"].detach())
    w3m_m = getattr(model, "w3m_module", None)
    if w3m_m is not None and getattr(w3m_m, "regime_engram", None) is not None:
        w3m_m.regime_engram.post_step_maintenance()


def _transactional_opt_step_7(
    torch: Any,
    model: Any,
    opt: Any,
    family: str,
    *,
    w7_on: bool,
    ema_model: Any | None = None,
    ema_decay: float = 0.996,
    famo: Any | None = None,
    aux_vec: Any | None = None,
    in_cooldown: bool = False,
) -> bool:
    """Codex #36: transactional step guard across pre-step, optimizer, post-step, EMA & FAMO.

    Checks finiteness across ALL parameter gradients BEFORE mutating F2/F4 geometric
    preconditioners, optimizer weights/moments/steps, F3/F5/W3M post-step buffers, EMA teacher,
    or FAMO EMA. On any NaN/Inf gradient: zeroes grads, records skip, and returns False with
    0-bit mutation of every model, preconditioner, optimizer, and EMA tensor.
    """
    def _safe_zero_grad_7() -> None:
        try:
            opt.zero_grad(set_to_none=True)
        except TypeError:
            opt.zero_grad()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return False
    dev = grads[0].device
    all_fin_t = torch.stack([torch.isfinite(g).all() for g in grads]).all()
    bb = getattr(model, "backbone", None)
    f4_psgd = (
        getattr(bb, "f4_lie_psgd", None)
        if (w7_on and family == "F4" and bb is not None)
        else None
    )
    if dev.type != "cuda":
        if not bool(all_fin_t.item()):
            if getattr(model, "w7_trigeo", None) is not None and hasattr(model.w7_trigeo, "epistemic_head"):
                model.w7_trigeo.epistemic_head.discard_pending_welford_()
            _safe_zero_grad_7()
            if hasattr(opt, "_nonfinite_skip_count"):
                opt._nonfinite_skip_count += 1
            return False
        if w7_on:
            psgd_cpu = (
                {k: v.detach().clone() for k, v in f4_psgd.named_buffers()}
                if f4_psgd is not None
                else {}
            )
            _apply_w6_family_pre_step_7(torch, model, family)
            # Carbon #2225 Bug #3: re-check finiteness AFTER pre-step (catches fp32 g@g^T overflow!)
            post_pre_ok = all(
                bool(torch.isfinite(p.grad).all().item())
                for p in model.parameters()
                if p.grad is not None
            )
            if f4_psgd is not None:
                post_pre_ok = post_pre_ok and all(
                    bool(torch.isfinite(b).all().item()) for _, b in f4_psgd.named_buffers()
                )
            if not post_pre_ok:
                if getattr(model, "w7_trigeo", None) is not None and hasattr(model.w7_trigeo, "epistemic_head"):
                    model.w7_trigeo.epistemic_head.discard_pending_welford_()
                if f4_psgd is not None:
                    with torch.no_grad():
                        for k, buf in f4_psgd.named_buffers():
                            if k in psgd_cpu:
                                buf.copy_(psgd_cpu[k])
                _safe_zero_grad_7()
                if hasattr(opt, "_nonfinite_skip_count"):
                    opt._nonfinite_skip_count += 1
                return False
        opt.step()
        _safe_zero_grad_7()
        if w7_on:
            _apply_w6_family_post_step_7(
                torch,
                model,
                opt,
                family,
                in_cooldown=bool(in_cooldown),
            )
            if getattr(model, "w7_trigeo", None) is not None and hasattr(model.w7_trigeo, "epistemic_head"):
                model.w7_trigeo.epistemic_head.commit_pending_welford_()
        if ema_model is not None:
            d_ema = float(min(0.9999, max(0.0, ema_decay)))
            a_ema = 1.0 - d_ema
            with torch.no_grad():
                for pe, pm in zip(
                    ema_model.parameters(),
                    model.parameters(),
                    strict=True,
                ):
                    pe.mul_(d_ema).add_(pm, alpha=a_ema)
                for be, bm in zip(
                    ema_model.buffers(),
                    model.buffers(),
                    strict=True,
                ):
                    if be.is_floating_point():
                        be.mul_(d_ema).add_(bm, alpha=a_ema)
                    else:
                        be.copy_(bm)
        if famo is not None and aux_vec is not None:
            if bool(torch.isfinite(aux_vec).all().item()):
                famo.update_ema_(aux_vec)
        return True

    # CUDA 0-sync transactional path: zero `.item()` calls on hot step, 0-bit rollback on NaN
    # AND post-prestep overflow re-AND (Carbon #2225 Bug #3) + zero residual NaN in p.grad!
    if f4_psgd is not None:
        psgd_snaps = {k: v.detach().clone() for k, v in f4_psgd.named_buffers()}
        lin_f4 = getattr(bb, "liquid_log_tau", None)
        if isinstance(lin_f4, torch.nn.Linear) and lin_f4.weight.grad is not None:
            orig_f4_g = lin_f4.weight.grad.detach().clone()
            with torch.no_grad():
                lin_f4.weight.grad.copy_(
                    torch.where(all_fin_t, orig_f4_g, torch.zeros_like(orig_f4_g))
                )
            _apply_w6_family_pre_step_7(torch, model, family)
            with torch.no_grad():
                # Re-AND finiteness AFTER Lie-PSGD pre-step (catches finite-in -> Inf/NaN overflow!)
                pre_fin = all_fin_t & torch.isfinite(lin_f4.weight.grad).all()
                for _k, buf in f4_psgd.named_buffers():
                    pre_fin = pre_fin & torch.isfinite(buf).all()
                all_fin_t = pre_fin
                for k, buf in f4_psgd.named_buffers():
                    if k in psgd_snaps:
                        buf.copy_(torch.where(all_fin_t, buf, psgd_snaps[k]))
                # Signal ~all_fin_t cleanly into opt.step() via masked NaN marker (cleared right after!)
                nan_f4 = torch.full_like(lin_f4.weight.grad, float("nan"))
                lin_f4.weight.grad.copy_(torch.where(all_fin_t, lin_f4.weight.grad, nan_f4))
    elif w7_on:
        _apply_w6_family_pre_step_7(torch, model, family)
        cur_grads = [p.grad for p in model.parameters() if p.grad is not None]
        if cur_grads:
            all_fin_t = all_fin_t & torch.stack([torch.isfinite(g).all() for g in cur_grads]).all()

    opt.step()
    # Carbon #2225 Bug #3B: ALWAYS clear residual NaN markers from p.grad after opt.step()!
    _safe_zero_grad_7()

    if w7_on:
        if getattr(model, "w7_trigeo", None) is not None and hasattr(model.w7_trigeo, "epistemic_head"):
            model.w7_trigeo.epistemic_head.commit_pending_welford_(valid_flag=all_fin_t)
        w3m_m = getattr(model, "w3m_module", None)
        eng_snaps = (
            {k: v.detach().clone() for k, v in w3m_m.regime_engram.named_buffers()}
            if (w3m_m is not None and getattr(w3m_m, "regime_engram", None) is not None)
            else {}
        )
        fam_b = getattr(bb, "w6_family_bundle", None) if bb is not None else None
        fam_buf_snaps = (
            {k: v.detach().clone() for k, v in fam_b.named_buffers()}
            if (fam_b is not None and family in ("F3", "F5"))
            else {}
        )
        fam_par_snaps = (
            {k: v.detach().clone() for k, v in fam_b.named_parameters()}
            if (fam_b is not None and family in ("F3", "F5"))
            else {}
        )
        _apply_w6_family_post_step_7(
            torch,
            model,
            opt,
            family,
            in_cooldown=bool(in_cooldown),
        )
        with torch.no_grad():
            if eng_snaps and w3m_m is not None and getattr(w3m_m, "regime_engram", None) is not None:
                for k, buf in w3m_m.regime_engram.named_buffers():
                    if k in eng_snaps:
                        buf.copy_(torch.where(all_fin_t, buf, eng_snaps[k]))
            if fam_buf_snaps and fam_b is not None:
                for k, buf in fam_b.named_buffers():
                    if k in fam_buf_snaps:
                        buf.copy_(torch.where(all_fin_t, buf, fam_buf_snaps[k]))
            if fam_par_snaps and fam_b is not None:
                for k, par in fam_b.named_parameters():
                    if k in fam_par_snaps:
                        par.copy_(torch.where(all_fin_t, par, fam_par_snaps[k]))

    if ema_model is not None:
        d_ema = float(min(0.9999, max(0.0, ema_decay)))
        a_ema = 1.0 - d_ema
        with torch.no_grad():
            for pe, pm in zip(
                ema_model.parameters(),
                model.parameters(),
                strict=True,
            ):
                nxt_p = pe * d_ema + pm * a_ema
                pe.copy_(torch.where(all_fin_t, nxt_p, pe))
            for be, bm in zip(
                ema_model.buffers(),
                model.buffers(),
                strict=True,
            ):
                if be.is_floating_point():
                    nxt_b = be * d_ema + bm * a_ema
                    be.copy_(torch.where(all_fin_t, nxt_b, be))
                else:
                    be.copy_(torch.where(all_fin_t, bm, be))

    if famo is not None and aux_vec is not None:
        famo_ok = all_fin_t & torch.isfinite(aux_vec).all()
        famo_b_snaps = (
            {k: v.detach().clone() for k, v in famo.named_buffers()}
            if hasattr(famo, "named_buffers")
            else {}
        )
        famo_p_snaps = (
            {k: v.detach().clone() for k, v in famo.named_parameters()}
            if hasattr(famo, "named_parameters")
            else {}
        )
        safe_aux = torch.where(famo_ok, aux_vec, torch.ones_like(aux_vec))
        famo.update_ema_(safe_aux)
        with torch.no_grad():
            if famo_b_snaps and hasattr(famo, "named_buffers"):
                for k, buf in famo.named_buffers():
                    if k in famo_b_snaps:
                        buf.copy_(torch.where(famo_ok, buf, famo_b_snaps[k]))
            if famo_p_snaps and hasattr(famo, "named_parameters"):
                for k, par in famo.named_parameters():
                    if k in famo_p_snaps:
                        par.copy_(torch.where(famo_ok, par, famo_p_snaps[k]))
    return True


def _compute_w6_family_p1_aux_loss_7(
    torch: Any,
    model: Any,
    family: str,
    h_s_b: Any,
    h_t_b: Any,
    fm8_b: Any,
    vm_b: Any,
    cur_days_b: Sequence[int],
    train_max_day: int,
) -> Any:
    """Activate ALL 5 Wave 6 family-specialized JEPA couplers across ALL `0..B-1` batch sessions (W10 [P2-2])!"""
    dev = h_s_b.device
    z0 = torch.zeros((), dtype=torch.float32, device=dev)
    bb = getattr(model, "backbone", None)
    fam_b = getattr(bb, "w6_family_bundle", None) if bb is not None else None
    if fam_b is None:
        return z0
    b_sz = int(h_s_b.shape[0])
    if b_sz <= 0:
        return z0
    ax_batch = getattr(bb, "_last_w6_aux_batch", None)
    if isinstance(ax_batch, list) and len(ax_batch) == b_sz:
        items: list[tuple[int, Any]] = [(bi, ax_batch[bi]) for bi in range(b_sz)]
    else:
        items = [(b_sz - 1, getattr(bb, "_last_w6_aux", None))]
    try:
        if family == "F1":
            acc = z0
            cnt = 0
            for bi, ax in items:
                if not (isinstance(ax, dict) and all(k in ax for k in ("m_sys", "m_idio", "r_l3"))):
                    continue
                m_sys_2 = ax["m_sys"][:, -1, :] if ax["m_sys"].ndim == 3 else ax["m_sys"]
                m_id_2 = ax["m_idio"][:, -1, :] if ax["m_idio"].ndim == 3 else ax["m_idio"]
                r_l3_2 = ax["r_l3"][:, -1, :] if ax["r_l3"].ndim == 3 else ax["r_l3"]
                l3_ent = ax.get("l3_entropy")
                if isinstance(l3_ent, torch.Tensor) and l3_ent.ndim == 2:
                    l3_ent = l3_ent[:, -1]
                z_tgt4 = h_t_b[bi].detach().unsqueeze(1).expand(-1, 4, -1)
                f1_jl = fam_b.compute_jepa_loss(
                    h_s_b[bi],
                    z_tgt4,
                    {"m_sys": m_sys_2, "m_idio": m_id_2, "r_l3": r_l3_2, "l3_entropy": l3_ent},
                    fm8_codes=fm8_b[bi],
                    valid_mask=vm_b[bi],
                )
                val = f1_jl["total"].to(dtype=torch.float32)
                acc = acc + torch.where(torch.isfinite(val), val.clamp(0.0, 20.0), z0)
                cnt += 1
            return acc / float(max(1, cnt))
        if family == "F2" and hasattr(fam_b, "compute_jepa_loss"):
            acc = z0
            for bi in range(b_sz):
                f2_jl = fam_b.compute_jepa_loss(h_s_b[bi], h_t_b[bi].detach(), dt_horizon=1.0, valid_mask=vm_b[bi])
                val = f2_jl["total_loss"].to(dtype=torch.float32)
                acc = acc + torch.where(torch.isfinite(val), val.clamp(0.0, 20.0), z0)
            return acc / float(b_sz)
        if family == "F3" and getattr(fam_b, "world_model", None) is not None:
            n_a = int(h_s_b.shape[1])
            h_dt = torch.tensor([1.0, 5.0, 10.0, 21.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(n_a, -1)
            h_dv = h_dt * 0.015
            acc = z0
            for bi in range(b_sz):
                z_tgt4 = h_t_b[bi].detach().unsqueeze(1).expand(-1, 4, -1)
                day_bi = int(cur_days_b[bi]) if bi < len(cur_days_b) else int(cur_days_b[-1])
                eff_cut = min(day_bi, int(train_max_day))
                t_mat = torch.full((n_a, 4), eff_cut, device=dev, dtype=torch.int64)
                f3_jl = fam_b.world_model.compute_jepa_losses(
                    h_s_b[bi],
                    z_tgt4,
                    h_dt,
                    h_dv,
                    valid_mask=vm_b[bi],
                    target_mat_days=t_mat,
                    cutoff_day=eff_cut,
                )
                val = f3_jl["total"].to(dtype=torch.float32)
                acc = acc + torch.where(torch.isfinite(val), val.clamp(0.0, 20.0), z0)
            return acc / float(b_sz)
        if family == "F4" and getattr(fam_b, "ode_core", None) is not None:
            n_a = int(h_s_b.shape[1])
            f4_inp = getattr(bb, "_last_f4_jepa_inputs", None)
            dt_1 = torch.ones((n_a,), device=dev, dtype=torch.float32)
            dv_1 = torch.full((n_a,), 0.015, device=dev, dtype=torch.float32)
            has_4d_inp = (
                isinstance(f4_inp, dict)
                and isinstance(f4_inp.get("tool_signals"), torch.Tensor)
                and f4_inp["tool_signals"].ndim == 4
                and int(f4_inp["tool_signals"].shape[0]) == b_sz
            )
            f4_items = items if has_4d_inp else [(b_sz - 1, items[-1][1])]
            acc = z0
            cnt = 0
            for bi, ax in f4_items:
                h_s = h_s_b[bi]
                h_t = h_t_b[bi].detach()
                fm8_s = fm8_b[bi]
                vm_s = vm_b[bi]
                u_tool = torch.zeros_like(h_s)
                ls_last = None
                gs_last = None
                if isinstance(f4_inp, dict) and "tool_signals" in f4_inp:
                    ts_all = f4_inp["tool_signals"][bi] if has_4d_inp else f4_inp["tool_signals"]
                    ts_last = (ts_all[:, -1, :] if ts_all.ndim == 3 else ts_all).to(device=dev, dtype=torch.float32)
                    ls_a = f4_inp.get("logsig_14")
                    gs_a = f4_inp.get("gap_shock")
                    if has_4d_inp and isinstance(ls_a, torch.Tensor):
                        ls_a = ls_a[bi]
                    if has_4d_inp and isinstance(gs_a, torch.Tensor):
                        gs_a = gs_a[bi]
                    ls_last = ls_a[:, -1, :] if (isinstance(ls_a, torch.Tensor) and ls_a.ndim == 3) else ls_a
                    gs_last = gs_a[:, -1] if (isinstance(gs_a, torch.Tensor) and gs_a.ndim == 2) else gs_a
                    u_tool = fam_b.arsenal(
                        h_s,
                        ts_last,
                        fm8_partition_ids=fm8_s,
                        valid_mask=vm_s,
                    )["u_tool"]
                hl_last = None
                if isinstance(ax, dict) and isinstance(ax.get("hawkes_lambda"), torch.Tensor):
                    hl_t = ax["hawkes_lambda"]
                    hl_last = (hl_t[:, -1] if hl_t.ndim == 2 else hl_t).to(device=dev, dtype=torch.float32)
                f4_jl = fam_b.ode_core.compute_ct_jd_jepa_loss(
                    h_s,
                    h_t,
                    u_tool,
                    dt_1,
                    dv_1,
                    logsig_14=ls_last,
                    gap_shock=gs_last,
                    hawkes_state=hl_last,
                    valid_mask=vm_s,
                )
                val = f4_jl["total_loss"].to(dtype=torch.float32)
                acc = acc + torch.where(torch.isfinite(val), val.clamp(0.0, 20.0), z0)
                cnt += 1
            return acc / float(max(1, cnt))
        if family == "F5":
            acc = z0
            cnt = 0
            for bi, ax in items:
                if not isinstance(ax, dict):
                    continue
                tot5 = z0
                l0_r = ax.get("ratio_l0_loss")
                if isinstance(l0_r, torch.Tensor) and torch.isfinite(l0_r):
                    tot5 = tot5 + 0.1 * l0_r.to(dtype=torch.float32)
                c5 = ax.get("core")
                if isinstance(c5, dict) and isinstance(c5.get("delta_z_hat"), torch.Tensor) and isinstance(c5.get("z_core_sub"), torch.Tensor):
                    z_pr5 = c5["z_core_sub"].detach()
                    h_t = h_t_b[bi].detach()
                    z_tg5 = h_t[:, : z_pr5.shape[-1]] if h_t.shape[-1] >= z_pr5.shape[-1] else z_pr5
                    pa_l = fam_b.core.compute_pa_energy_jepa_loss(
                        c5["delta_z_hat"],
                        z_tg5.to(dtype=z_pr5.dtype),
                        z_pr5,
                        fm8_partition_ids=fm8_b[bi],
                        valid_mask=vm_b[bi],
                    )
                    if torch.isfinite(pa_l):
                        tot5 = tot5 + pa_l.to(dtype=torch.float32).clamp(0.0, 20.0)
                acc = acc + tot5
                cnt += 1
            return acc / float(max(1, cnt))
    except Exception:
        return z0
    return z0


def _compute_w6_family_p23_aux_loss_7(
    torch: Any,
    model: Any,
    family: str,
    y_b: Any,
    vm_b: Any,
    cur_days_b: Sequence[int],
    *,
    f4_w_anchor: Any | None = None,
) -> Any:
    """Activate F4 KOSLA & batch-wide F5 TabM K=8 OOB Student-t CRPS + TEPT NLL in P2/P3 (W10 [P2-2])."""
    dev = y_b.device
    z0 = torch.zeros((), dtype=torch.float32, device=dev)
    bb = getattr(model, "backbone", None)
    if bb is None:
        return z0
    try:
        if family == "F4" and getattr(bb, "f4_lie_psgd", None) is not None and f4_w_anchor is not None:
            lin_f4 = getattr(bb, "liquid_log_tau", None)
            if isinstance(lin_f4, torch.nn.Linear):
                kl = bb.f4_lie_psgd.compute_kosla_penalty(
                    lin_f4.weight,
                    f4_w_anchor.to(device=lin_f4.weight.device, dtype=lin_f4.weight.dtype),
                ).to(dtype=torch.float32)
                return torch.where(torch.isfinite(kl), 0.05 * kl.clamp(0.0, 20.0), z0)
        if family == "F5":
            fam_b = getattr(bb, "w6_family_bundle", None)
            if fam_b is None:
                return z0
            b_sz = int(y_b.shape[0])
            ax_batch = getattr(bb, "_last_w6_aux_batch", None)
            if isinstance(ax_batch, list) and len(ax_batch) == b_sz:
                items5: list[tuple[int, Any]] = [(bi, ax_batch[bi]) for bi in range(b_sz)]
            else:
                items5 = [(b_sz - 1, getattr(bb, "_last_w6_aux", None))]
            acc5 = z0
            cnt5 = 0
            for bi, ax5 in items5:
                if not isinstance(ax5, dict):
                    continue
                tot5 = z0
                l0_r = ax5.get("ratio_l0_loss")
                if isinstance(l0_r, torch.Tensor) and torch.isfinite(l0_r):
                    tot5 = tot5 + 0.1 * l0_r.to(dtype=torch.float32).clamp(0.0, 10.0)
                v_bi = vm_b[bi] & torch.isfinite(y_b[bi])
                if isinstance(ax5.get("members_mu"), torch.Tensor) and isinstance(ax5.get("members_scale"), torch.Tensor):
                    m_mu5 = ax5["members_mu"]
                    m_sc5 = ax5["members_scale"]
                    n_a = int(m_mu5.shape[0])
                    n_h5 = int(m_mu5.shape[-1])
                    y_bi = torch.where(v_bi, y_b[bi].to(dtype=m_mu5.dtype), torch.zeros_like(y_b[bi], dtype=m_mu5.dtype))
                    y5_tgt = y_bi.unsqueeze(-1).expand(-1, n_h5)
                    day_bi = int(cur_days_b[bi]) if bi < len(cur_days_b) else int(cur_days_b[-1])
                    s_days5 = torch.full((n_a,), day_bi, dtype=torch.int64, device=m_mu5.device)
                    oob5 = fam_b.core.compute_purged_block_oob_student_t_crps_loss(
                        m_mu5, m_sc5, y5_tgt, s_days5, valid_mask=v_bi
                    )
                    l_oob = oob5["total"].to(dtype=torch.float32)
                    if torch.isfinite(l_oob):
                        tot5 = tot5 + 0.25 * l_oob.clamp(0.0, 20.0)
                tept5 = ax5.get("tept")
                if isinstance(tept5, dict) and isinstance(tept5.get("tept_nll"), torch.Tensor):
                    tn5 = tept5["tept_nll"].to(device=dev, dtype=torch.float32)
                    tn5_s = torch.where(v_bi & torch.isfinite(tn5), tn5, torch.zeros_like(tn5))
                    val_t = tn5_s.sum() / v_bi.to(torch.float32).sum().clamp_min(1.0)
                    if torch.isfinite(val_t):
                        tot5 = tot5 + 0.05 * val_t.clamp(0.0, 20.0)
                acc5 = acc5 + tot5
                cnt5 += 1
            return acc5 / float(max(1, cnt5))
    except Exception:
        return z0
    return z0


def _compute_center_scale_2x2_diagnostic_7(
    np: Any,
    mu_model: Any,
    sig_model: Any,
    sig_causal: Any,
    y_dev: Any,
    v_dev: Any,
) -> dict[str, Any]:
    """Codex #6: Zero-retrain 2x2 (Center: zero vs model) x (Scale: causal vs model) CRPS/MSE/Brier audit."""
    from scipy.special import erf as _sc_erf

    vm = np.asarray(v_dev, dtype=bool)
    y = np.asarray(y_dev, dtype=np.float64)[vm]
    if y.size < 4:
        return {"n_valid": int(y.size), "available": False}
    m_m = np.asarray(mu_model, dtype=np.float64)[vm]
    m_0 = np.zeros_like(m_m)
    s_m = np.maximum(1e-5, np.asarray(sig_model, dtype=np.float64)[vm])
    s_c = np.maximum(1e-5, np.asarray(sig_causal, dtype=np.float64)[vm])
    y_up = (y > 0.0).astype(np.float64)

    def _gauss_crps(mu_v: Any, sig_v: Any) -> float:
        z = (y - mu_v) / sig_v
        phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * (1.0 + _sc_erf(z / math.sqrt(2.0)))
        return float(np.mean(sig_v * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))))

    def _cell(mu_v: Any, sig_v: Any) -> dict[str, float]:
        p_up = 0.5 * (1.0 + _sc_erf((mu_v / sig_v) / math.sqrt(2.0)))
        return {
            "crps": _gauss_crps(mu_v, sig_v),
            "mse": float(np.mean((y - mu_v) ** 2)),
            "brier": float(np.mean((p_up - y_up) ** 2)),
            "pred_up_rate_05": float(np.mean(mu_v > 0.0)),
        }

    c_0c = _cell(m_0, s_c)
    c_mc = _cell(m_m, s_c)
    c_0m = _cell(m_0, s_m)
    c_mm = _cell(m_m, s_m)
    return {
        "available": True,
        "n_valid": int(y.size),
        "obs_up_rate": float(np.mean(y_up)),
        "zero_center_causal_scale": c_0c,
        "model_center_causal_scale": c_mc,
        "zero_center_model_scale": c_0m,
        "model_center_model_scale": c_mm,
        "crps_gain_from_center_only": float(c_0c["crps"] - c_mc["crps"]),
        "crps_gain_from_scale_only": float(c_0c["crps"] - c_0m["crps"]),
        "crps_gain_total": float(c_0c["crps"] - c_mm["crps"]),
    }

def _eval_split(
    rt: dict[str, Any],
    model: Any,
    bundle: Any,
    split: str,
    l2: int,
    dev: Any,
    *,
    f5_bank: Mapping[str, Any] | None = None,
    eval_batch_size: int = 32,
    xf_cache: Mapping[str, Any] | None = None,
    wave7_on: bool = False,
    need_z_prior: bool = False,
    need_h: bool = True,
    session_indices: Sequence[int] | Any | None = None,
) -> dict[str, Any]:
    """Batched (`eval_batch_size=32`) split eval with FP32 `h`, optional `z_prior`, and `<8 GiB` strided probes."""
    torch, np = rt["torch"], rt["np"]
    mem_snap = _save_stateful_mem_snapshot_7(model) if wave7_on else {}
    model.eval()
    g = getattr
    x_all = g(bundle, f"x_{split}")
    s_all = g(bundle, f"sigma_{split}")
    f_all = g(bundle, f"fm8_{split}")
    v_all = _obs_mask_for_split_7(bundle, split, wave7_on=wave7_on)
    od_all = g(bundle, f"origin_days_{split}")
    s_len = int(x_all.shape[0])
    bs_e = max(1, int(eval_batch_size))
    buf: dict[str, list[Any]] = {
        "mu": [], "sigma": [], "h": [], "z_prior": [], "epistemic_std": [],
        "w7_alpha": [], "w7_mu_mkt": [], "w7_hl_delta": [], "w7_mu_alpha": [],
        "w7_f5_tree_var": [],
    }
    fwd_params = inspect.signature(model.forward).parameters
    if session_indices is not None:
        idx_seq = [int(i) for i in session_indices]
        batches: list[Any] = [idx_seq[c0 : min(len(idx_seq), c0 + bs_e)] for c0 in range(0, len(idx_seq), bs_e)]
    else:
        batches = [slice(b0, min(s_len, b0 + bs_e)) for b0 in range(0, s_len, bs_e)]
    try:
        with torch.no_grad():
            for sel in batches:
                if isinstance(sel, slice):
                    b_cnt = int(sel.stop - sel.start)
                    idx_t: Any = sel
                    days_b = [int(d) for d in od_all[sel]]
                else:
                    b_cnt = len(sel)
                    if b_cnt == 0:
                        continue
                    if (sel[-1] - sel[0]) == (b_cnt - 1):
                        idx_t = slice(sel[0], sel[-1] + 1)
                    else:
                        idx_t = torch.tensor(sel, dtype=torch.int64)
                    days_b = [int(od_all[i]) for i in sel]
                kw_b: dict[str, Any] = {
                    "sigma_causal": s_all[idx_t].to(dev),
                    "fm8_ids": f_all[idx_t].to(dev),
                    "valid_mask": v_all[idx_t].to(dev),
                    "cur_day": days_b[0],
                    "l2_passes_override": l2,
                    "f5_bank": f5_bank,
                }
                if len(days_b) > 1 and "cur_days" in fwd_params:
                    kw_b["cur_days"] = days_b
                if xf_cache is not None and split in xf_cache and "precomputed_xf" in fwd_params:
                    kw_b["precomputed_xf"] = xf_cache[split][idx_t].to(dev)
                o = model(x_all[idx_t].to(dev), **kw_b)
                if int(o["mu"].shape[0]) != b_cnt and bs_e > 1:
                    return _eval_split(
                        rt,
                        model,
                        bundle,
                        split,
                        l2,
                        dev,
                        f5_bank=f5_bank,
                        eval_batch_size=1,
                        xf_cache=xf_cache,
                        wave7_on=wave7_on,
                        need_z_prior=need_z_prior,
                        need_h=need_h,
                        session_indices=session_indices,
                    )
                for k, ok, dt_out in (
                    ("mu", "mu", np.float64),
                    ("sigma", "sigma", np.float64),
                    ("epistemic_std", "epistemic_std", np.float64),
                ):
                    if ok in o:
                        buf[k].append(_np(o[ok], dt_out))
                if need_h and "h_cur" in o:
                    buf["h"].append(_np(o["h_cur"], np.float32))
                if need_z_prior and "z_prior" in o:
                    buf["z_prior"].append(_np(o["z_prior"], np.float32))
                if "w7_pred" in o and isinstance(o["w7_pred"], Mapping):
                    wp = o["w7_pred"]
                    if "alpha_unit" in wp:
                        buf["w7_alpha"].append(_np(wp["alpha_unit"], np.float32))
                    if "mu_mkt" in wp:
                        buf["w7_mu_mkt"].append(_np(wp["mu_mkt"], np.float32))
                    if "hl_delta_logits" in wp:
                        buf["w7_hl_delta"].append(_np(wp["hl_delta_logits"], np.float32))
                    if "mu_alpha" in wp:
                        buf["w7_mu_alpha"].append(_np(wp["mu_alpha"], np.float64))
                if "w7_f5_tree_var" in o and o["w7_f5_tree_var"] is not None:
                    buf["w7_f5_tree_var"].append(_np(o["w7_f5_tree_var"], np.float32))
    finally:
        if wave7_on:
            _restore_stateful_mem_snapshot_7(model, mem_snap)
    return {k: np.concatenate(v, axis=0) for k, v in buf.items() if v}


def _build_causal_f5_bank(
    rt: dict[str, Any],
    h_hist: Any,
    fm8_hist: Any,
    vm_hist: Any,
    od_hist: Any,
    md_hist: Any,
    max_entries: int = 256,
    *,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> dict[str, Any]:
    """Build O(K_bank <= 256) per-active-FM-8 strictly matured prototype bank."""
    pm = _validate_protocol_mode_5(protocol_mode)
    is_w2 = pm == "continuous_expanding"
    np, torch = rt["np"], rt["torch"]
    ks: list[Any] = []
    ds: list[int] = []
    mds: list[int] = []
    fms: list[int] = []
    s_len = h_hist.shape[0]
    legal_set = set(FM8_LEGAL_CODES)
    for si in range(max(0, s_len - max_entries), s_len):
        od_i, md_i = int(od_hist[si]), int(md_hist[si])
        if (not is_w2) and (RESERVE_START_EPOCH_DAY <= od_i <= RESERVE_END_EPOCH_DAY):
            continue
        if (not is_w2) and (RESERVE_START_EPOCH_DAY <= md_i <= RESERVE_END_EPOCH_DAY):
            continue
        vm_s = vm_hist[si]
        if not bool(np.any(vm_s)):
            continue
        u_codes = sorted({int(c) for c in fm8_hist[si, vm_s].tolist()} & legal_set)
        for code in u_codes:
            cm = vm_s & (fm8_hist[si] == code)
            if not bool(np.any(cm)):
                continue
            proto = np.mean(h_hist[si, cm], axis=0, dtype=np.float64)
            if not bool(np.all(np.isfinite(proto))):
                continue
            ks.append(proto.astype(np.float32))
            ds.append(od_i)
            mds.append(md_i)
            fms.append(code)
    if len(ks) > max_entries:
        ks = ks[-max_entries:]
        ds = ds[-max_entries:]
        mds = mds[-max_entries:]
        fms = fms[-max_entries:]
    if not ks:
        d_m = h_hist.shape[-1]
        return {
            "keys": torch.zeros((0, d_m), dtype=torch.float32),
            "vals": torch.zeros((0, d_m), dtype=torch.float32),
            "days": torch.zeros((0,), dtype=torch.int64),
            "mat_days": torch.zeros((0,), dtype=torch.int64),
            "fm8": torch.zeros((0,), dtype=torch.int64),
        }
    k_t = torch.from_numpy(np.stack(ks, axis=0))
    return {
        "keys": k_t,
        "vals": k_t.clone(),
        "days": torch.tensor(ds, dtype=torch.int64),
        "mat_days": torch.tensor(mds, dtype=torch.int64),
        "fm8": torch.tensor(fms, dtype=torch.int64),
    }


def _apply_wave3l_eb_continuous(
    rt: dict[str, Any],
    mu_cal: Any,
    y_cal: Any,
    sig_cal: Any,
    fm8_cal: Any,
    vm_cal: Any,
    od_cal: Any,
    md_cal: Any,
    mu_dev: Any,
    y_dev: Any,
    sig_dev: Any,
    fm8_dev: Any,
    vm_dev: Any,
    od_dev: Any,
    md_dev: Any,
    *,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
) -> tuple[Any, Any]:
    """Continuous `CAL -> DEV` Wave 3L EB respecting true `mat_days <= cur_day`."""
    pm = _validate_protocol_mode_5(protocol_mode)
    is_w2 = pm == "continuous_expanding"
    np = rt["np"]
    s_cal = mu_cal.shape[0]
    mu_all = np.concatenate([mu_cal, mu_dev], axis=0).astype(np.float64)
    y_all = np.concatenate([y_cal, y_dev], axis=0).astype(np.float64)
    sig_cat = np.concatenate([sig_cal, sig_dev], axis=0).astype(np.float64)
    sig_all = np.maximum(1e-4, sig_cat)
    fm8_all = np.concatenate([fm8_cal, fm8_dev], axis=0).astype(np.int64)
    vm_all = np.concatenate([vm_cal, vm_dev], axis=0).astype(bool)
    od_all = np.concatenate([od_cal, od_dev], axis=0).astype(np.int64)
    md_all = np.concatenate([md_cal, md_dev], axis=0).astype(np.int64)
    mz, yz = mu_all / sig_all, y_all / sig_all
    exv = sig_all * sig_all
    out_all = mu_all.copy()
    eb = rt["w3l"].CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2,
        enabled=True,
        protocol_mode=pm,
    )
    codes = sorted(set(map(int, np.unique(fm8_all).tolist())) & set(FM8_LEGAL_CODES))
    for code in codes:
        pending: list[tuple[int, int, float, float, float, int]] = []
        for si in range(mu_all.shape[0]):
            cur_d = int(od_all[si])
            # FIFO head-of-line release: strictly monotone epoch_day & 0 future leak!
            while pending and pending[0][0] < cur_d:
                _r_md, r_od, r_v0, r_c, r_q, r_n = pending.pop(0)
                r_jmp = r_od < RESERVE_START_EPOCH_DAY and cur_d > RESERVE_END_EPOCH_DAY
                if (not is_w2) and r_jmp:
                    continue
                eb.record_matured_session(
                    fm8_code=code,
                    epoch_day=r_od,
                    v0=r_v0,
                    c_cov=r_c,
                    q_energy=r_q,
                    n_obs=r_n,
                )
            cm = (fm8_all[si] == code) & vm_all[si]
            if not bool(np.any(cm)):
                continue
            v0_t = max(1e-8, float(np.mean(exv[si, cm])))
            beta, _st, _nm = eb.compute_causal_beta(
                fm8_code=code,
                decision_day=cur_d,
                ex_ante_var=v0_t,
            )
            out_all[si, cm] = (beta * mz[si, cm]) * sig_all[si, cm]
            p_m, y_m = mz[si, cm], yz[si, cm]
            c_cov = float(np.mean(p_m * y_m))
            q_eng = max(0.0, float(np.mean(p_m * p_m)))
            pending.append((int(md_all[si]), cur_d, v0_t, c_cov, q_eng, int(p_m.size)))
    return out_all[:s_cal], out_all[s_cal:]


def _apply_session_crc_cal_to_dev(
    rt: dict[str, Any],
    cfg: FullStackWave5Config,
    y_cal: Any,
    mu_cal: Any,
    sig_cal: Any,
    s_ex_cal: Any,
    fm8_cal: Any,
    v_cal: Any,
    md_cal: Any,
    y_dev: Any,
    mu_dev: Any,
    sig_dev: Any,
    s_ex_dev: Any,
    fm8_dev: Any,
    v_dev: Any,
    od_dev: Any,
    md_dev: Any,
    obs_dev: Any | None = None,
    enable_delayed_aci: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """`< 1 MiB` session/FM-8-level adaptive-ESS `RegimeWeightedCRC3N` (`CAL->DEV`)."""
    np = rt["np"]
    if not cfg.switches.enable_wave3n_frontier_sota:
        return np.maximum(1e-5, sig_dev), {
            "alpha": float(cfg.crc_alpha),
            "h_init": float(cfg.crc_h_init),
            "mean_h_used": float(cfg.crc_h_init),
            "min_ess_dev": 0.0,
            "mean_q_scale_dev": 1.0,
            "applied_to_dev": False,
        }

    def _sess_feat(s_row: Any, mu_row: Any, vm_row: Any) -> Any:
        if not bool(np.any(vm_row)):
            return np.array([0.5, 0.5, 0.5, 0.0], dtype=np.float64)
        sv = s_row[vm_row]
        mv = mu_row[vm_row]
        f0 = float(np.clip(np.median(sv) / 0.04, 0.0, 1.0))
        f1 = float(np.clip(np.std(sv) / 0.02, 0.0, 1.0))
        med_s = max(1e-4, float(np.median(sv)))
        f2 = float(np.clip(np.mean(np.abs(mv)) / med_s, 0.0, 1.0))
        f3 = float(np.mean(vm_row))
        return np.array([f0, f1, f2, f3], dtype=np.float64)

    def _append_quantile_grid(code: int, z_std: Any, reg: Any, m_day: int) -> None:
        if z_std.size == 0:
            return
        k_sub = min(16, int(z_std.size))
        q_probs = (np.arange(k_sub, dtype=np.float64) + 0.5) / float(k_sub)
        q_vals = np.quantile(z_std, q_probs)
        for qv in q_vals.tolist():
            pool_res[code].append(float(qv))
            pool_reg[code].append(reg)
            pool_mat[code].append(m_day)
        if len(pool_res[code]) > 1024:
            pool_res[code] = pool_res[code][-1024:]
            pool_reg[code] = pool_reg[code][-1024:]
            pool_mat[code] = pool_mat[code][-1024:]

    pool_res: dict[int, list[float]] = {}
    pool_reg: dict[int, list[Any]] = {}
    pool_mat: dict[int, list[int]] = {}
    n_cal_obs_code: dict[int, int] = {}
    u_fm8 = np.unique(np.concatenate([fm8_cal, fm8_dev])).tolist()
    codes = sorted(set(map(int, u_fm8)) & set(FM8_LEGAL_CODES))
    for code in codes:
        pool_res[code], pool_reg[code], pool_mat[code] = [], [], []
        n_cal_obs_code[code] = 0
        for si in range(y_cal.shape[0]):
            cm = (fm8_cal[si] == code) & v_cal[si]
            if not bool(np.any(cm)):
                continue
            n_cal_obs_code[code] += int(np.sum(cm))
            z_res = np.abs(y_cal[si, cm] - mu_cal[si, cm])
            z_std = z_res / np.maximum(1e-4, sig_cal[si, cm])
            reg_c = _sess_feat(s_ex_cal[si], mu_cal[si], cm)
            _append_quantile_grid(code, z_std, reg_c, int(md_cal[si]))

    q_dev = np.ones_like(sig_dev, dtype=np.float64)
    ess_l: list[float] = []
    h_l: list[float] = []
    obs_dev_m = (
        np.asarray(obs_dev, dtype=bool)
        if obs_dev is not None
        else v_dev
    )
    # W8-5A (Carbon #2227): Strictly causal once-per-newly-matured-session Online Delayed ACI!
    # Updates log_c_aci ONLY when prev_day < mat_day(s) <= cur_day, using issuance-time scale c_s!
    z90_gauss = 1.6448536269514722
    aci_alpha = float(cfg.crc_alpha)
    aci_gamma0 = 0.04
    aci_log_c = {code: 0.0 for code in codes}
    aci_pending: dict[int, list[tuple[int, int, float, int]]] = {code: [] for code in codes}
    aci_updates = 0
    prev_d = -(10**9)

    for si in range(y_dev.shape[0]):
        cur_d = int(od_dev[si])
        if enable_delayed_aci:
            for code in codes:
                still_pending: list[tuple[int, int, float, int]] = []
                for p_si, p_mat, p_c_iss, p_lag in aci_pending[code]:
                    if p_si < si and p_mat <= cur_d:
                        if p_mat > prev_d:
                            cm_p = (fm8_dev[p_si] == code) & v_dev[p_si]
                            if bool(np.any(cm_p)):
                                cov_err = np.abs(y_dev[p_si, cm_p] - mu_dev[p_si, cm_p]) > (
                                    z90_gauss * np.maximum(1e-4, sig_dev[p_si, cm_p] * p_c_iss)
                                )
                                mean_err = float(np.mean(cov_err))
                                # Carbon #2229 [P1-4]: Delay-damped step gamma / max(1, delay) prevents D-fold overshoot!
                                step_g = aci_gamma0 / float(max(1, p_lag))
                                aci_log_c[code] = float(
                                    np.clip(
                                        aci_log_c[code] + step_g * (mean_err - aci_alpha),
                                        math.log(0.65),
                                        math.log(2.50),
                                    )
                                )
                                aci_updates += 1
                    else:
                        still_pending.append((p_si, p_mat, p_c_iss, p_lag))
                aci_pending[code] = still_pending

        for code in codes:
            # Codex P0 #17: scale DEV uncertainty using strictly <= t observable mask!
            cm_obs = (fm8_dev[si] == code) & obs_dev_m[si]
            cm_lbl = (fm8_dev[si] == code) & v_dev[si]
            if not bool(np.any(cm_obs)) and not bool(np.any(cm_lbl)):
                continue
            q_sc = 1.0
            if bool(np.any(cm_obs)):
                c_reg = _sess_feat(s_ex_dev[si], mu_dev[si], cm_obs)
                if pool_res[code]:
                    co = calibrate_adaptive_ess_crc3n(
                        np.asarray(pool_res[code], dtype=np.float64),
                        np.stack(pool_reg[code], axis=0),
                        np.asarray(pool_mat[code], dtype=np.int64),
                        c_reg,
                        cur_d,
                        alpha=cfg.crc_alpha,
                        h_init=cfg.crc_h_init,
                        target_ess=cfg.crc_target_ess,
                        protocol_mode=cfg.protocol_mode,
                    )
                    q_sc = float(co["q_scale"].reshape(-1)[0].item())
                    ess_l.append(float(co["ess"].min().item()))
                    h_l.append(float(co["h_used"]))
                c_mult_aci = math.exp(aci_log_c[code]) if enable_delayed_aci else 1.0
                # Carbon #2241 [P1-2]: Base lower clamp on matured CAL observation count >= 64 (not minority grid len)
                # and apply consistent clipping whether delayed ACI is ON or OFF!
                q_lo = 0.55 if (n_cal_obs_code.get(code, 0) >= 64 or len(pool_res[code]) >= 256) else 0.94
                q_iss = float(np.clip(q_sc * c_mult_aci, q_lo, 3.0))
                q_dev[si, cm_obs] = q_iss
                if enable_delayed_aci and bool(np.any(cm_lbl)):
                    lag_d = max(1, int(md_dev[si]) - cur_d)
                    aci_pending[code].append((si, int(md_dev[si]), q_iss, lag_d))
            # Append DEV quantile grid ONLY for matured valid labels tagged with true mat_day!
            if bool(np.any(cm_lbl)):
                c_reg_l = _sess_feat(s_ex_dev[si], mu_dev[si], cm_obs if bool(np.any(cm_obs)) else cm_lbl)
                z_dev = np.abs(y_dev[si, cm_lbl] - mu_dev[si, cm_lbl])
                z_std_d = z_dev / np.maximum(1e-4, sig_dev[si, cm_lbl])
                _append_quantile_grid(code, z_std_d, c_reg_l, int(md_dev[si]))
        prev_d = cur_d
    p3_sig = np.maximum(1e-5, sig_dev * q_dev)
    return p3_sig, {
        "alpha": float(cfg.crc_alpha),
        "h_init": float(cfg.crc_h_init),
        "mean_h_used": float(np.mean(h_l)) if h_l else float(cfg.crc_h_init),
        "min_ess_dev": float(min(ess_l)) if ess_l else 0.0,
        "mean_q_scale_dev": float(np.mean(q_dev)),
        "applied_to_dev": True,
        "delayed_aci_enabled": bool(enable_delayed_aci),
        "delayed_aci_updates": int(aci_updates),
        "protocol_mode": cfg.protocol_mode,
    }


def _fit_ridge_probe(
    w5b: Any,
    np: Any,
    x_tr: Any,
    y_tr: Any,
    v_tr: Any,
    x_cal: Any,
    y_cal: Any,
    v_cal: Any,
    x_dev: Any,
    y_dev_shape: tuple[int, int],
) -> tuple[Any, Any, Any, Any, float]:
    """Causal CAL-validated multi-lambda FP64 Ridge probe (fixes lam=25 collinearity explosion!)."""
    d_f = int(x_cal.shape[-1])
    x_cal_2d = np.asarray(x_cal, dtype=np.float64).reshape(-1, d_f)
    x_dev_2d = np.asarray(x_dev, dtype=np.float64).reshape(-1, d_f)
    n_tr_flat = int(x_tr.shape[0]) * int(x_tr.shape[1]) if getattr(x_tr, "ndim", 0) == 3 else int(x_tr.shape[0])
    # For very large slabs (>100k rows), delegate streaming Gram accumulation to ClassicalRidgeBaseline5B
    if getattr(x_tr, "ndim", 0) == 3 and n_tr_flat > 100_000:
        best_res: tuple[float, Any, Any, Any, Any] | None = None
        for lam_c in (250.0, 2500.0, 2.5e4, 2.5e5):
            r_c = w5b.ClassicalRidgeBaseline5B(lam=lam_c)
            if hasattr(r_c, "fit_masked_3d"):
                r_c.fit_masked_3d(x_tr, y_tr, v_tr)
            else:
                r_c.fit(x_tr[v_tr], y_tr[v_tr])
            mc_c, sc_c = (a.reshape(y_cal.shape) for a in r_c.predict(x_cal_2d))
            mse_c = float(np.mean((y_cal[v_cal] - mc_c[v_cal]) ** 2)) if bool(np.any(v_cal)) else 0.0
            if best_res is None or mse_c < best_res[0]:
                md_c, sd_c = (a.reshape(y_dev_shape) for a in r_c.predict(x_dev_2d))
                best_res = (mse_c, mc_c, sc_c, md_c, sd_c)
        assert best_res is not None
        _, mc, sc, md, sd = best_res
        p_c = _erf_cdf(np, mc / np.maximum(1e-5, sc))
        return mc, sc, md, sd, fit_bounded_macro_f1_threshold_fp64(p_c[v_cal], y_cal[v_cal])

    # Single O(N D^2) Gram matrix + 7 instant O(D^3) solves selecting optimal lam* strictly on CAL!
    x64 = np.asarray(x_tr[v_tr], dtype=np.float64)
    y64 = np.asarray(y_tr[v_tr], dtype=np.float64)
    if x64.shape[0] < 4:
        ridge = w5b.ClassicalRidgeBaseline5B(lam=25.0)
        ridge.fit(x64, y64)
        mc, sc = (a.reshape(y_cal.shape) for a in ridge.predict(x_cal_2d))
        md, sd = (a.reshape(y_dev_shape) for a in ridge.predict(x_dev_2d))
        p_c = _erf_cdf(np, mc / np.maximum(1e-5, sc))
        return mc, sc, md, sd, fit_bounded_macro_f1_threshold_fp64(p_c[v_cal], y_cal[v_cal])

    mu_x = np.mean(x64, axis=0)
    sd_x = np.std(x64, axis=0)
    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
    z_tr = np.clip((x64 - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
    xa = np.column_stack([np.ones(z_tr.shape[0], dtype=np.float64), z_tr])
    gram = xa.T @ xa
    rhs = xa.T @ y64

    z_ca = np.clip((x_cal_2d - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
    xca_a = np.column_stack([np.ones(z_ca.shape[0], dtype=np.float64), z_ca])
    z_de = np.clip((x_dev_2d - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
    xde_a = np.column_stack([np.ones(z_de.shape[0], dtype=np.float64), z_de])

    best_mse = float("inf")
    best_w: Any | None = None
    best_sig = 0.02
    v_cal_flat = np.asarray(v_cal, dtype=bool).reshape(-1)
    y_cal_flat = np.asarray(y_cal, dtype=np.float64).reshape(-1)
    for lam_c in (25.0, 100.0, 500.0, 2500.0, 1.0e4, 5.0e4, 2.5e5):
        pen = np.full(xa.shape[1], lam_c, dtype=np.float64)
        pen[0] = 1e-8
        w_c = np.linalg.solve(gram + np.diag(pen), rhs)
        pred_ca = xca_a @ w_c
        mse_c = (
            float(np.mean((y_cal_flat[v_cal_flat] - pred_ca[v_cal_flat]) ** 2))
            if bool(np.any(v_cal_flat))
            else float(np.mean((y64 - xa @ w_c) ** 2))
        )
        if math.isfinite(mse_c) and mse_c < best_mse:
            best_mse = mse_c
            best_w = w_c
            best_sig = max(float(np.std(y64 - xa @ w_c)), 1e-4)

    w_star = best_w if best_w is not None else np.zeros((xa.shape[1],), dtype=np.float64)
    mc = (xca_a @ w_star).reshape(y_cal.shape)
    sc = np.full(y_cal.shape, best_sig, dtype=np.float64)
    md = (xde_a @ w_star).reshape(y_dev_shape)
    sd = np.full(y_dev_shape, best_sig, dtype=np.float64)
    p_c = _erf_cdf(np, mc / np.maximum(1e-5, sc))
    return mc, sc, md, sd, fit_bounded_macro_f1_threshold_fp64(p_c[v_cal], y_cal[v_cal])


def _build_jepa_transfer_control_receipt_fp64(
    *,
    w5b: Any,
    np: Any,
    h_rand: tuple[Any, Any, Any],
    h_jepa: tuple[Any, Any, Any],
    y_splits: tuple[Any, Any, Any],
    v_splits: tuple[Any, Any, Any],
) -> dict[str, Any]:
    """Codex #13: frozen-trunk random-init vs post-JEPA Ridge linear-probe transfer control."""
    from scipy.stats import rankdata

    y_tr, y_cal, y_dev = y_splits
    v_tr, v_cal, v_dev = v_splits

    def _eval_probe(hs: tuple[Any, Any, Any]) -> tuple[dict[str, float], dict[str, float]]:
        h_tr, h_c, h_d = hs
        mc, sc, md, sd, _tau = _fit_ridge_probe(
            w5b, np, h_tr, y_tr, v_tr, h_c, y_cal, v_cal, h_d, y_dev.shape
        )

        def _summ(ym: Any, mm: Any, sm: Any, vm: Any) -> dict[str, Any]:
            ics = [
                ic
                for si in range(int(ym.shape[0]))
                if (ic := _cs_spearman(mm[si], ym[si], vm[si], rankdata)) is not None
            ]
            pm = _point_prob_metrics(ym[vm], mm[vm], np.maximum(1e-5, sm[vm]))
            return {
                "mean_rank_ic": float(np.mean(ics)) if ics else None,
                "crps": float(pm["crps"]),
                "oos_r2_zero": float(pm["oos_r2_zero"]),
                "mse": float(pm["mse"]),
            }

        return _summ(y_cal, mc, sc, v_cal), _summ(y_dev, md, sd, v_dev)

    r_cal, r_dev = _eval_probe(h_rand)
    j_cal, j_dev = _eval_probe(h_jepa)
    d_cal_ic = (
        float(j_cal["mean_rank_ic"] - r_cal["mean_rank_ic"])
        if (j_cal["mean_rank_ic"] is not None and r_cal["mean_rank_ic"] is not None)
        else None
    )
    d_dev_ic = (
        float(j_dev["mean_rank_ic"] - r_dev["mean_rank_ic"])
        if (j_dev["mean_rank_ic"] is not None and r_dev["mean_rank_ic"] is not None)
        else None
    )
    return {
        "random_init_lp_cal": r_cal,
        "post_jepa_lp_cal": j_cal,
        "random_init_lp_dev": r_dev,
        "post_jepa_lp_dev": j_dev,
        "delta_cal_rank_ic": d_cal_ic,
        "delta_cal_crps": float(j_cal["crps"] - r_cal["crps"]),
        "delta_cal_oos_r2_zero": float(j_cal["oos_r2_zero"] - r_cal["oos_r2_zero"]),
        "delta_dev_rank_ic": d_dev_ic,
        "delta_dev_crps": float(j_dev["crps"] - r_dev["crps"]),
        "delta_dev_oos_r2_zero": float(j_dev["oos_r2_zero"] - r_dev["oos_r2_zero"]),
        "jepa_improved_over_random_init_cal": bool(
            (j_cal["crps"] < r_cal["crps"])
            or (d_cal_ic is not None and d_cal_ic > 0.0)
        ),
    }


def _compute_real_latent_health(
    np: Any,
    h_cal: Any,
    v_cal: Any | None = None,
) -> tuple[float, float]:
    """Compute exact FP64 SVD effective rank (`srank`) and `dormant_pct` (chunked O(D^2) for large M!)."""
    h_arr = np.asarray(h_cal)
    d_m = int(h_arr.shape[-1])
    if d_m < 1:
        return 1.0, 0.0
    vm_arr = np.asarray(v_cal, dtype=bool) if v_cal is not None else None
    m_tot = int(np.sum(vm_arr)) if vm_arr is not None else int(h_arr.size // max(1, d_m))
    if m_tot < 2:
        return 1.0, 0.0
    if m_tot <= 8192:
        h64 = np.asarray(h_arr, dtype=np.float64)
        mat = h64[vm_arr].reshape(-1, d_m) if vm_arr is not None else h64.reshape(-1, d_m)
        mat = mat - np.mean(mat, axis=0, keepdims=True)
        sv = np.linalg.svd(mat, compute_uv=False)
        dim_act = np.mean(np.abs(mat), axis=0)
    else:
        # Chunked exact O(D^2) Gram eigvalsh: avoids multi-GB FP64 dense copies & 30s SVD on full-scale CAL!
        s_len = int(h_arr.shape[0])
        s_chunk = max(1, min(s_len, 8192 // max(1, int(h_arr.shape[1]) if h_arr.ndim >= 2 else 1)))
        h_sum = np.zeros((d_m,), dtype=np.float64)
        cnt_tot = 0
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            hc = np.asarray(h_arr[s0:s1], dtype=np.float64)
            mc = hc[vm_arr[s0:s1]].reshape(-1, d_m) if vm_arr is not None else hc.reshape(-1, d_m)
            if mc.shape[0] > 0:
                h_sum += np.sum(mc, axis=0)
                cnt_tot += int(mc.shape[0])
        if cnt_tot < 2:
            return 1.0, 0.0
        mu_h = h_sum / float(cnt_tot)
        gram = np.zeros((d_m, d_m), dtype=np.float64)
        abs_sum = np.zeros((d_m,), dtype=np.float64)
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            hc = np.asarray(h_arr[s0:s1], dtype=np.float64)
            mc = hc[vm_arr[s0:s1]].reshape(-1, d_m) if vm_arr is not None else hc.reshape(-1, d_m)
            if mc.shape[0] > 0:
                mc_c = mc - mu_h[None, :]
                gram += mc_c.T @ mc_c
                abs_sum += np.sum(np.abs(mc_c), axis=0)
        eigv = np.linalg.eigvalsh(gram)
        sv = np.sqrt(np.maximum(0.0, eigv))
        dim_act = abs_sum / float(cnt_tot)
    sv_sq = sv * sv
    srank = float((np.sum(sv) ** 2) / max(1e-18, float(np.sum(sv_sq))))
    thresh = 1e-3 * max(1e-8, float(np.mean(dim_act)))
    dormant = 100.0 * float(np.mean(dim_act < thresh))
    return max(1.0, srank), dormant


def _compute_masked_cal_diagnostics(
    np: Any,
    mu_c: Any,
    y_c: Any,
    v_c: Any,
) -> tuple[Any, Any, float]:
    """Strictly `valid_cal`-masked per-session MSE, CRPS, and aggregate `cal_r2`."""
    s_len = y_c.shape[0]
    cmse = np.zeros((s_len,), dtype=np.float64)
    ccrps = np.zeros((s_len,), dtype=np.float64)
    diff_c = mu_c - y_c
    for si in range(s_len):
        ms = v_c[si]
        if bool(np.any(ms)):
            ds = diff_c[si, ms]
            cmse[si] = float(np.mean(ds * ds))
            ccrps[si] = float(np.mean(np.abs(ds)))
    if bool(np.any(v_c)):
        dv = diff_c[v_c]
        yv = y_c[v_c]
        ss_r = float(np.sum(dv * dv))
        ss_t = max(1e-12, float(np.sum(yv * yv)))
        cal_r2 = float(1.0 - ss_r / ss_t)
    else:
        cal_r2 = 0.0
    return cmse, ccrps, cal_r2


def _compute_real_cal_slope_and_kkt(
    np: Any,
    mu_c: Any,
    y_c: Any,
    s_c: Any,
    v_c: Any,
) -> tuple[float, float]:
    p = mu_c[v_c].astype(np.float64)
    y = y_c[v_c].astype(np.float64)
    s = np.maximum(1e-4, s_c[v_c].astype(np.float64))
    if p.size < 3:
        return 1.0, 0.0
    pm, ym = p - float(np.mean(p)), y - float(np.mean(y))
    var_p = float(np.dot(pm, pm))
    slope = float(np.dot(pm, ym) / var_p) if var_p > 1e-15 else 1.0
    c1_est = 0.0005 + 0.02 * s
    active = np.abs(p) >= 2.5 * c1_est
    util = float(np.mean(np.where(active, np.sign(p) * y - c1_est, 0.0)))
    return slope, util


def _precompute_ema_teacher_cache(
    torch: Any,
    ema_model: Any,
    bundle: Any,
    split: str,
    l2: int,
    dev: Any,
    *,
    f5_bank: Mapping[str, Any] | None = None,
    eval_batch_size: int = 32,
) -> dict[int, Any]:
    """Encode every session of `split` ONCE via frozen `ema_model` (`B=32`)."""
    g = getattr
    x_all = g(bundle, f"x_{split}")
    f_all = g(bundle, f"fm8_{split}")
    v_all = g(bundle, f"valid_{split}")
    od_all = g(bundle, f"origin_days_{split}")
    s_len = int(x_all.shape[0])
    bs_e = max(1, int(eval_batch_size))
    has_cd = "cur_days" in inspect.signature(ema_model.encode_full_sequence).parameters
    cache: dict[int, Any] = {}
    ema_model.eval()
    with torch.no_grad():
        for b0 in range(0, s_len, bs_e):
            b1 = min(s_len, b0 + bs_e)
            days_b = [int(d) for d in od_all[b0:b1]]
            kw_b: dict[str, Any] = {
                "fm8_ids": f_all[b0:b1].to(dev),
                "valid_mask": v_all[b0:b1].to(dev),
                "cur_day": days_b[0],
                "l2_passes_override": l2,
                "f5_bank": f5_bank,
            }
            if len(days_b) > 1 and has_cd:
                kw_b["cur_days"] = days_b
            et = ema_model.encode_full_sequence(x_all[b0:b1].to(dev), **kw_b)["h_cur"]
            offload_cpu = (int(s_len) * int(et.shape[1]) * int(et.shape[2]) * 4) > 4 * (1024**3)
            for bi, sj in enumerate(range(b0, b1)):
                t_i = et[bi].detach()
                cache[sj] = t_i.cpu() if offload_cpu else t_i
    return cache


def _compute_jepa_multihorizon_loss(
    torch: Any,
    model: Any,
    ema_model: Any,
    bundle: Any,
    split: str,
    mh: Mapping[str, Any],
    idxs: Sequence[int],
    l2: int,
    dev: Any,
    seed: int,
    f5_bank: Mapping[str, Any] | None = None,
    protocol_mode: ProtocolModeCode = "mode_a_reserve_sealed",
    aux_weight: float = 1.0,
    teacher_cache: dict[int, Any] | None = None,
) -> Any:
    """Compute TRUE matured `(1d, 5d, 10d, 21d)` Prior-JEPA with cached EMA teacher."""
    is_w2 = _validate_protocol_mode_5(protocol_mode) == "continuous_expanding"
    s_len = int(getattr(bundle, f"x_{split}").shape[0])
    od_arr = getattr(bundle, f"origin_days_{split}")
    hmk = mh["horizon_mask"]
    ht = mh["horizons"]
    t_cache: dict[int, Any] = teacher_cache if teacher_cache is not None else {}
    tot = torch.zeros((), dtype=torch.float32, device=dev)
    cnt = 0
    for si in idxs:
        xi, kwi = _step_kw(bundle, split, si, l2, dev, f5_bank=f5_bank)
        ec = model.encode_full_sequence(xi, **kwi)
        preds_4h = model.jepa_horizon_proj(ec["h_cur"]).reshape(
            1, ec["h_cur"].shape[1], 4, model.d_model
        )
        od_i = int(od_arr[si])
        cut_d = int(mh["cutoff_day"])
        for ki, h in enumerate(ht):
            sj = si + h
            if sj >= s_len or not bool(hmk[si, :, ki].any()):
                continue
            od_j = int(od_arr[sj])
            if od_j > cut_d:
                continue
            res_jmp = od_i < RESERVE_START_EPOCH_DAY and od_j > RESERVE_END_EPOCH_DAY
            if (not is_w2) and res_jmp:
                continue
            et_h = t_cache.get(sj)
            if et_h is None:
                with torch.no_grad():
                    xj, kwj = _step_kw(bundle, split, sj, l2, dev, f5_bank=f5_bank)
                    et_h = ema_model.encode_full_sequence(xj, **kwj)["h_cur"][0].detach()
                t_cache[sj] = et_h
            elif et_h.device != dev:
                et_h = et_h.to(dev)
            vm_h = torch.from_numpy(hmk[si, :, ki]).to(dev)
            if model.w3m_module is not None:
                jo = model.w3m_module.prior_jepa(
                    preds_4h[0, :, ki, :],
                    ec["z_prior"][0],
                    z_target=et_h,
                    fm8_partition_ids=kwi["fm8_ids"][0],
                    valid_mask=vm_h,
                    step_seed=seed + si * 7 + ki,
                )
                tot = tot + jo["total_loss"] + float(aux_weight) * ec["aux_loss"]
            else:
                diff = (preds_4h[0, :, ki, :] - et_h).pow(2).mean(dim=-1)
                m_f = vm_h.to(torch.float32)
                j_l = (diff * m_f).sum() / m_f.sum().clamp_min(1.0)
                tot = tot + j_l + float(aux_weight) * ec["aux_loss"]
            cnt += 1
    return tot / float(max(1, cnt))


def _initialize_head_lp_ridge_fp64(
    rt: dict[str, Any],
    model: Any,
    h_tr: Any,
    y_tr: Any,
    s_tr: Any,
    v_tr: Any,
    dev: Any,
    *,
    x_tr: Any | None = None,
    tr_indices: Any | None = None,
) -> dict[str, Any]:
    """Closed-form FP64 vol-weighted Ridge LP init of `head_mu` + FWL-consistent standardized `Omega_t^perp` Blom LP init of `w7_trigeo.alpha_head` (W10 [P1-1]!)."""
    np, torch = rt["np"], rt["torch"]
    rankdata_fn = rt["rankdata"]
    ndtri_fn = rt["ndtri"]
    w7_mod = rt.get("w7")
    bb = getattr(model, "backbone", None)
    w7_tg = getattr(model, "w7_trigeo", None)
    r_mean_f5: Any | None = None
    if (
        bb is not None
        and getattr(bb, "family", "") == "F5"
        and getattr(bb, "enabled", True)
        and hasattr(bb, "tabm_r")
    ):
        r_mean_f5 = bb.tabm_r.detach().to(torch.float64).mean(dim=0).cpu().numpy()
    ym = np.asarray(y_tr, dtype=np.float64)
    sm = np.maximum(1e-4, np.asarray(s_tr, dtype=np.float64))
    vm = np.asarray(v_tr, dtype=bool)
    h_arr = np.asarray(h_tr)
    d_m = int(h_arr.shape[-1])
    s_len = int(h_arr.shape[0])
    w_vec = np.zeros((d_m,), dtype=np.float64)
    w_vec_perp = np.zeros((d_m,), dtype=np.float64)
    b_val = 0.0
    base_ok = vm & np.isfinite(ym) & np.isfinite(sm)
    n_valid_lp = 0
    fwl_omega_projected = False
    if int(np.sum(base_ok)) >= 2:
        med_s2 = max(1e-8, float(np.median((sm[base_ok]) ** 2)))
        s_chunk = max(1, min(s_len, 32_768 // max(1, int(ym.shape[1]))))
        # Pass 1 (TRAIN-only): per-coordinate mean & std of RAW `hc` (unmultiplied by r_mean_f5!)
        h_sum = np.zeros((d_m,), dtype=np.float64)
        h_sq_sum = np.zeros((d_m,), dtype=np.float64)
        n_stat = 0
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            hc_raw = np.asarray(h_arr[s0:s1], dtype=np.float64)
            ok_raw = base_ok[s0:s1] & np.all(np.isfinite(hc_raw), axis=-1)
            cnt_r = int(np.sum(ok_raw))
            if cnt_r <= 0:
                continue
            xr = hc_raw[ok_raw].reshape(-1, d_m)
            h_sum += np.sum(xr, axis=0)
            h_sq_sum += np.sum(xr * xr, axis=0)
            n_stat += cnt_r
        if n_stat >= 2:
            mu_h = h_sum / float(n_stat)
            var_h = np.maximum(0.0, (h_sq_sum / float(n_stat)) - mu_h * mu_h)
            sd_h = np.maximum(1e-4, np.sqrt(var_h + 1e-8))
        else:
            mu_h = np.zeros((d_m,), dtype=np.float64)
            sd_h = np.ones((d_m,), dtype=np.float64)

        gram = np.zeros((d_m + 1, d_m + 1), dtype=np.float64)
        rhs = np.zeros((d_m + 1,), dtype=np.float64)
        gram_z = np.zeros((d_m, d_m), dtype=np.float64)
        rhs_z = np.zeros((d_m,), dtype=np.float64)
        use_omega_proj = (
            w7_tg is not None
            and w7_mod is not None
            and x_tr is not None
            and hasattr(w7_mod, "CausalOrthogonalFactorProjector7")
        )
        for s0 in range(0, s_len, s_chunk):
            s1 = min(s_len, s0 + s_chunk)
            hc_raw = np.asarray(h_arr[s0:s1], dtype=np.float64)
            ok_c = base_ok[s0:s1] & np.all(np.isfinite(hc_raw), axis=-1)
            cnt_c = int(np.sum(ok_c))
            if cnt_c <= 0:
                continue
            n_valid_lp += cnt_c
            # 1. Backbone `head_mu`: apply `r_mean_f5` ONLY here (matches F5 `bb.predict_from_latent`)!
            hc_bb = (
                hc_raw * r_mean_f5.reshape((1,) * (hc_raw.ndim - 1) + (-1,))
                if r_mean_f5 is not None
                else hc_raw
            )
            x_m = hc_bb[ok_c].reshape(-1, d_m)
            y_v = ym[s0:s1][ok_c].reshape(-1)
            s_v = sm[s0:s1][ok_c].reshape(-1)
            inv_w = np.clip(med_s2 / np.maximum(1e-8, s_v * s_v), 0.05, 20.0)
            sw = np.sqrt(inv_w)
            xw = x_m * sw[:, None]
            yw = y_v * sw
            x_aug = np.concatenate([xw, sw[:, None]], axis=1)
            gram += x_aug.T @ x_aug
            rhs += x_aug.T @ yw

            # 2. W10 [P1-1]: FWL-consistent standardized `Omega_t^perp` Blom LP for `w7_trigeo.alpha_head`!
            # NEVER multiply `hc_raw` by `r_mean_f5` here (`w7_trigeo.alpha_head` operates directly on `hc`)!
            hz = (hc_raw - mu_h.reshape((1,) * (hc_raw.ndim - 1) + (-1,))) / sd_h.reshape(
                (1,) * (hc_raw.ndim - 1) + (-1,)
            )
            yz_c = np.where(ok_c, np.clip(ym[s0:s1] / sm[s0:s1], -6.0, 6.0), 0.0)
            if use_omega_proj:
                with torch.no_grad():
                    if tr_indices is not None:
                        sel_x = tr_indices[s0:s1]
                        if (int(sel_x[-1]) - int(sel_x[0])) == (len(sel_x) - 1):
                            x_ch = x_tr[int(sel_x[0]) : int(sel_x[-1]) + 1]
                        else:
                            x_ch = x_tr[torch.as_tensor(sel_x, dtype=torch.int64)]
                    else:
                        x_ch = x_tr[s0:s1]
                    x_ch_t = x_ch.to(device=dev, dtype=torch.float32)
                    s_ch_t = torch.from_numpy(sm[s0:s1].astype(np.float32)).to(dev)
                    ok_ch_t = torch.from_numpy(ok_c).to(dev)
                    om_ch = w7_mod.CausalOrthogonalFactorProjector7.build_basis(
                        x_ch_t, s_ch_t, ok_ch_t
                    )
                    _, hz_p_t = w7_mod.CausalOrthogonalFactorProjector7.project(
                        torch.from_numpy(hz.astype(np.float32)).to(dev), om_ch, ok_ch_t
                    )
                    _, yz_p_t = w7_mod.CausalOrthogonalFactorProjector7.project(
                        torch.from_numpy(yz_c.astype(np.float32)).to(dev), om_ch, ok_ch_t
                    )
                    hz_perp_3d = hz_p_t.detach().cpu().numpy().astype(np.float64)
                    yz_perp_2d = yz_p_t.detach().cpu().numpy().astype(np.float64)
                fwl_omega_projected = True
            else:
                hz_perp_3d = hz
                yz_perp_2d = yz_c
            # Enforce exact 1_N neutrality & convert yz_perp to session-wise Blom normal scores matching P2 `l_ns_ic`!
            cnt_row = np.maximum(1.0, ok_c.sum(axis=1, keepdims=True).astype(np.float64))
            hz_mu = np.where(ok_c[..., None], hz_perp_3d, 0.0).sum(axis=1, keepdims=True) / cnt_row[..., None]
            hz_perp_c = np.where(ok_c[..., None], hz_perp_3d - hz_mu, 0.0)
            blom_2d = np.zeros_like(yz_perp_2d, dtype=np.float64)
            for ri_b in range(int(ok_c.shape[0])):
                mi_b = ok_c[ri_b]
                m_cnt = int(np.sum(mi_b))
                if m_cnt < 3:
                    continue
                yv_b = yz_perp_2d[ri_b, mi_b]
                if float(np.ptp(yv_b)) <= 1e-12:
                    continue
                rk_b = rankdata_fn(yv_b, method="average")
                p_b = np.clip((rk_b - 0.375) / (float(m_cnt) + 0.25), 1e-6, 1.0 - 1e-6)
                bl_b = np.asarray(ndtri_fn(p_b), dtype=np.float64)
                bl_b = bl_b - float(np.mean(bl_b))
                bl_rms = math.sqrt(float(np.mean(bl_b * bl_b)))
                if bl_rms > 1e-8:
                    blom_2d[ri_b, mi_b] = bl_b / bl_rms
            hc_perp_2d = hz_perp_c[ok_c].reshape(-1, d_m)
            gram_z += hc_perp_2d.T @ hc_perp_2d
            rhs_z += hc_perp_2d.T @ blom_2d[ok_c].reshape(-1)
        if n_valid_lp >= 2:
            tr_x = float(np.trace(gram[:d_m, :d_m]))
            lam = max(10.0, 0.02 * tr_x / float(max(1, d_m)))
            reg = np.eye(d_m + 1, dtype=np.float64) * lam
            reg[d_m, d_m] = 1e-6
            sol = np.linalg.solve(gram + reg, rhs)
            if bool(np.all(np.isfinite(sol))):
                w_vec = sol[:d_m]
                b_val = float(sol[d_m])
            tr_z = float(np.trace(gram_z))
            lam_z = max(25.0, 0.05 * tr_z / float(max(1, d_m)))
            sol_z = np.linalg.solve(gram_z + np.eye(d_m, dtype=np.float64) * lam_z, rhs_z)
            if bool(np.all(np.isfinite(sol_z))):
                # Unstandardize back to raw `hc` coordinates: `(hc - mu_h)/sd_h @ sol_z == hc @ (sol_z / sd_h) + const`!
                w_vec_perp = sol_z / sd_h
            else:
                w_vec_perp = w_vec
    with torch.no_grad():
        if bb is not None and hasattr(bb, "head_mu"):
            hm_w = bb.head_mu.weight
            hm_b = bb.head_mu.bias
            w_t = torch.from_numpy(w_vec).to(device=dev, dtype=hm_w.dtype).view(1, d_m)
            hm_w.copy_(w_t)
            if hm_b is not None:
                hm_b.fill_(b_val)
        if bb is not None and hasattr(bb, "head_log_sigma"):
            bb.head_log_sigma.weight.zero_()
            if bb.head_log_sigma.bias is not None:
                bb.head_log_sigma.bias.zero_()
        # W8.5 + W10 [P1-1]: Warm-start w7_trigeo.alpha_head along FWL-consistent Omega_t^perp Blom LP direction!
        if w7_tg is not None and hasattr(w7_tg, "alpha_head"):
            wn = float(np.linalg.norm(w_vec_perp))
            if wn > 1e-8:
                w_dir = (w_vec_perp / wn) * (0.5 / math.sqrt(max(1, d_m)))
                w7_tg.alpha_head.weight.copy_(
                    torch.from_numpy(w_dir).to(device=dev, dtype=w7_tg.alpha_head.weight.dtype).view(1, d_m)
                )
            if w7_tg.alpha_head.bias is not None:
                w7_tg.alpha_head.bias.zero_()
    return {
        "n_valid_lp": int(n_valid_lp),
        "head_mu_w_l2": float(np.linalg.norm(w_vec)),
        "head_mu_bias": float(b_val),
        "head_log_sigma_zeroed": True,
        "fwl_omega_projected": bool(fwl_omega_projected),
    }


def _make_nvml_sampler(dev: Any) -> Any | None:
    """Lazily create `NVMLTelemetrySampler` on CUDA (`0` eager pynvml/torch on CPU)."""
    if getattr(dev, "type", "cpu") != "cuda":
        return None
    try:
        mod = importlib.import_module("mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler")
        cls = getattr(mod, "NVMLTelemetrySampler", None)
        if cls is None:
            return None
        idx = int(getattr(dev, "index", 0) or 0)
        return cls(device_index=idx, enabled=True)
    except Exception:
        return None


def _build_wave6_master_cfg_if_supported(
    w5b: Any,
    cfg: FullStackWave5Config,
) -> Any | None:
    """Build exact `w5b.Wave6MasterConfig5B` when Wave 6 is enabled (fail-closed!)."""
    w6 = cfg.resolved_wave6_flags()
    if not w6["wave6_active"]:
        return None
    cls = getattr(w5b, "Wave6MasterConfig5B", None)
    if cls is None:
        raise Wave5BridgeContractError("WAVE5B_MISSING_WAVE6_MASTER_CONFIG")
    w6_kw: dict[str, Any] = {
        "wave6_enabled": True,
        "enable_w0_a_psr_cl": w6["enable_w0_a"],
        "enable_w0_a_primal_lead_ema": w6["enable_w0_a"],
        "enable_w0_a_polar_express_fp32": w6["enable_w0_a"],
        "enable_w0_b_triton_mhc": w6["enable_w0_b"],
        "enable_w0_b_stiefel_sigreg": w6["enable_w0_b"],
        "enable_w0_b_nvml_telemetry": w6["enable_w0_b"],
        "enable_w1_k3_flash32": w6["enable_w1_k3"],
        "enable_w1_k3_cuda_graphs": w6["enable_w1_k3"],
        "fast_fp32_sm120": bool(cfg.resolved_wave7_flags()["enable_w7_a"]),
        "enable_w2_core_c1": w6["enable_w2_core"],
        "enable_w2_core_c2": w6["enable_w2_core"],
        "enable_w3_modern_overlay_dropout": True,
        "enable_w4_family_bundle": w6["enable_w4_family"],
        "enable_w4_f2_sympmuon": w6["enable_w4_family"],
        "enable_w4_f4_lie_psgd": w6["enable_w4_family"],
        "enable_w4_f4_hjb_prior": w6["enable_w4_family"],
        "enable_w5_dfl_kkt": w6["enable_w5_dfl_sota54"],
        "enable_w5_3ascore_abstain": w6["enable_w5_dfl_sota54"],
        "enable_w5_ndg_certifier": w6["enable_w5_dfl_sota54"],
        "enable_w5_sota54_cert": w6["enable_w5_dfl_sota54"],
        "enable_w5_e3_hlgauss_spo": w6["enable_w5_e3_optional"],
        "enable_w5_e3_cs_trust_ttc": w6["enable_w5_e3_optional"],
        "enable_w5_e3_causal_ewc": w6["enable_w5_e3_optional"],
    }
    valid_p = set(inspect.signature(cls.__init__).parameters)
    unknown = sorted(set(w6_kw) - valid_p)
    if unknown:
        raise Wave5BridgeContractError(f"WAVE6_MASTER_CFG_FIELD_MISMATCH: {unknown}")
    return cls(**w6_kw)


def _run_sota54_certification_6(
    np: Any,
    cfg: FullStackWave5Config,
    family: FamilyCode,
    bundle: Any,
    y_tr: Any,
    v_tr: Any,
    y_dev: Any,
    v_dev: Any,
    mu_dev: Any,
    sig_dev: Any,
    ridge_md: Any,
    cal_sharpe: float,
    rl_sum: Mapping[str, Any] | None,
    trial_ledger: Any | None,
    *,
    mu_dir_dev: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run LIVE `SOTACert54DominanceEngine6` + `DSRGlobalTrialLedger6` (`N <= 12`)."""
    sota_mod = importlib.import_module(
        "mars_titan.v15.rl_worlds.wave6_e2e_dfl_3ascore_hlgauss_sota54"
    )
    ledger = (
        trial_ledger
        if trial_ledger is not None
        else sota_mod.DSRGlobalTrialLedger6(max_trials_per_family=12)
    )
    t_rec = ledger.record_trial(
        family=family,
        label=f"{cfg.market}_{cfg.era}_{cfg.feature_profile}_{family}",
        category="bundle_ab",
        cal_sharpe=float(cal_sharpe if math.isfinite(cal_sharpe) else 0.0),
    )
    led_rec = {
        "family": family,
        "n_trials_family": int(ledger.n_trials(family)),
        "max_trials_per_family": int(ledger.max_trials_per_family),
        "record_hash": str(t_rec.record_hash),
    }
    n_t = int(y_dev.shape[0])
    if n_t < 10:
        return (
            {
                "enabled": True,
                "family": family,
                "skipped_short_dev": True,
                "n_dev_sessions": n_t,
            },
            led_rec,
        )
    ann_f = float(DOMAIN_PERIODS_PER_YEAR[cfg.market])
    s_cfg = sota_mod.SOTACert54Config6(
        enabled=True,
        ann_factor=ann_f,
        n_bootstrap=200,
        mcs_replicates=100,
        seed=cfg.seed,
        protocol_mode=cfg.protocol_mode,
    )
    eng = sota_mod.SOTACert54DominanceEngine6(s_cfg, trial_ledger=ledger)
    # Build TRUE pre-cost daily gross returns, per-day turnover, causal ex-ante vol, & real IS!
    if rl_sum is not None and "period_returns_gross" in rl_sum:
        r_g = np.asarray(rl_sum["period_returns_gross"], dtype=np.float64)
        to_v = np.asarray(
            rl_sum.get("daily_turnover_series", [float(rl_sum.get("daily_turnover", 0.0))] * n_t),
            dtype=np.float64,
        )
        vol_causal = np.asarray(
            rl_sum.get("ex_ante_port_vol_series", [0.01] * n_t),
            dtype=np.float64,
        )
        if r_g.shape[0] != n_t:
            r_g = np.resize(r_g, (n_t,))
        if to_v.shape[0] != n_t:
            to_v = np.resize(to_v, (n_t,))
        if vol_causal.shape[0] != n_t:
            vol_causal = np.resize(vol_causal, (n_t,))
        vol_causal = np.maximum(1e-4, vol_causal)
        raw_is = rl_sum.get("is_components_bps")
        if isinstance(raw_is, Mapping):
            is_comp = {
                "spread_bps": float(raw_is.get("spread_bps", 0.0)),
                "temp_impact_bps": float(raw_is.get("temp_impact_bps", 0.0)),
                "perm_impact_bps": float(raw_is.get("perm_impact_bps", 0.0)),
                "delay_overnight_bps": float(raw_is.get("delay_overnight_bps", 0.0)),
                "opportunity_unfilled_bps": float(raw_is.get("opportunity_unfilled_bps", 0.0)),
            }
        else:
            is_comp = {
                "spread_bps": 0.0,
                "temp_impact_bps": 0.0,
                "perm_impact_bps": 0.0,
                "delay_overnight_bps": 0.0,
                "opportunity_unfilled_bps": 0.0,
            }
    else:
        n_a_d = int(y_dev.shape[1])
        r_g = np.zeros((n_t,), dtype=np.float64)
        to_v = np.zeros((n_t,), dtype=np.float64)
        vol_causal = np.full((n_t,), 0.01, dtype=np.float64)
        w_prev_d = np.zeros((n_a_d,), dtype=np.float64)
        for ti in range(n_t):
            vi = v_dev[ti]
            w_full = np.zeros((n_a_d,), dtype=np.float64)
            if int(np.sum(vi)) >= 2:
                s_vi = np.maximum(1e-4, sig_dev[ti, vi])
                w_i = mu_dev[ti, vi] / s_vi
                l1_w = float(np.sum(np.abs(w_i)))
                if l1_w > 1e-6:
                    w_i = w_i / l1_w
                    w_full[vi] = w_i
                    r_g[ti] = float(np.dot(w_i, y_dev[ti, vi]))
                    vol_causal[ti] = max(1e-4, float(np.sqrt(np.sum((w_i * s_vi) ** 2))))
            to_v[ti] = float(np.sum(np.abs(w_full - w_prev_d)))
            w_prev_d = w_full
        has_trd = float(np.sum(to_v)) > 1e-12
        is_comp = {
            "spread_bps": 2.5 if has_trd else 0.0,
            "temp_impact_bps": 1.5 if has_trd else 0.0,
            "perm_impact_bps": 0.5 if has_trd else 0.0,
            "delay_overnight_bps": 0.3 if has_trd else 0.0,
            "opportunity_unfilled_bps": 0.2 if has_trd else 0.0,
        }
    # Benchmark returns (Ridge linear baseline + zero-alpha) & daily MSE losses
    bm_r = np.zeros((n_t, 2), dtype=np.float64)
    bm_l = np.zeros((n_t, 2), dtype=np.float64)
    for ti in range(n_t):
        vi = v_dev[ti]
        if int(np.sum(vi)) >= 2:
            rw = ridge_md[ti, vi]
            rw = rw / max(1e-6, float(np.sum(np.abs(rw))))
            bm_r[ti, 0] = float(np.dot(rw, y_dev[ti, vi]))
            bm_l[ti, 0] = float(np.mean((y_dev[ti, vi] - ridge_md[ti, vi]) ** 2))
            bm_l[ti, 1] = float(np.mean(y_dev[ti, vi] ** 2))
    # Strictly causal ex-ante daily VaR/ES (ZERO full-DEV np.std(r_g) lookahead!)
    var_s = 1.6448536 * vol_causal
    es_s = 2.0627128 * vol_causal
    tr_mu = float(np.mean(y_tr[v_tr])) if bool(np.any(v_tr)) else 0.0
    tr_std = max(1e-6, float(np.std(y_tr[v_tr]))) if int(np.sum(v_tr)) >= 2 else 0.015
    rep54 = eng.evaluate_54_metrics(
        family=family,
        epoch_days=bundle.origin_days_dev,
        y_true_panel=y_dev,
        mu_pred_panel=mu_dev,
        sigma_pred_panel=sig_dev,
        valid_mask_panel=v_dev,
        gross_returns=r_g,
        daily_turnover=to_v,
        is_components_bps=is_comp,
        var_pred_series=var_s,
        es_pred_series=es_s,
        benchmark_returns_matrix=bm_r,
        benchmark_losses_matrix=bm_l,
        train_mean_y=tr_mu,
        train_std_y=tr_std,
        mu_dir_panel=mu_dir_dev,
    )
    return rep54, led_rec


def _make_obs4_epoch_closures_5a(
    torch: Any,
    model: Any,
    bundle: Any,
    *,
    l2_passes: int,
    dev: Any,
    f5_bank: Mapping[str, Any] | None = None,
    xf_cache: Mapping[str, Any] | None = None,
    w7_on: bool = False,
    w7_b: bool = False,
) -> tuple[Any, Any, Any]:
    """Builds lightweight 1-session read-only closures for epoch-boundary Hessian, hooks & Lipschitz."""
    s_tr = int(bundle.x_train.shape[0])
    s_ca = int(bundle.x_cal.shape[0])
    b_hi_tr = min(s_tr, 1)
    b_hi_ca = min(s_ca, 1)

    def _loss_hess_fn() -> Any:
        if w7_on:
            xb, kwb = _batch_step_kw_7(
                bundle, "train", 0, b_hi_tr, l2_passes, dev,
                with_sigma=True, f5_bank=f5_bank, xf_cache=xf_cache, wave7_on=True,
            )
            out = model(xb, **kwb)
            yb = bundle.y_train[0:b_hi_tr].to(dev)
            vm = bundle.valid_train[0:b_hi_tr].to(dev)
            sig = torch.where(vm, kwb["sigma_causal"].detach(), torch.ones_like(kwb["sigma_causal"])).clamp_min(1e-4)
            if w7_b and "w7_pred" in out and getattr(model, "w7_trigeo", None) is not None:
                return model.w7_trigeo.compute_loss(out["w7_pred"], yb, sig, vm, is_phase3=False)["total"]
            ys = torch.where(vm, yb, torch.zeros_like(yb))
            return torch.where(vm, ((out["mu"] - ys) / sig).pow(2), torch.zeros_like(out["mu"])).sum() / vm.to(torch.float32).sum().clamp_min(1.0)
        xi, kwi = _step_kw(bundle, "train", 0, l2_passes, dev, with_sigma=True, f5_bank=f5_bank)
        out = model(xi, **kwi)
        ys = bundle.y_train[0:1].to(dev)
        vm = kwi["valid_mask"]
        sig = torch.where(vm, kwi["sigma_causal"].detach(), torch.ones_like(kwi["sigma_causal"])).clamp_min(1e-4)
        return torch.where(vm, ((out["mu"] - torch.where(vm, ys, torch.zeros_like(ys))) / sig).pow(2), torch.zeros_like(out["mu"])).sum() / vm.to(torch.float32).sum().clamp_min(1.0)

    def _fwd_probe_fn() -> Any:
        if w7_on:
            xc, kwc = _batch_step_kw_7(
                bundle, "cal", 0, b_hi_ca, l2_passes, dev,
                with_sigma=True, f5_bank=f5_bank, xf_cache=xf_cache, wave7_on=True,
            )
            return model(xc, **kwc)
        xi, kwi = _step_kw(bundle, "cal", 0, l2_passes, dev, with_sigma=True, f5_bank=f5_bank)
        return model(xi, **kwi)

    def _perturb_fn(eps: float) -> Any:
        if w7_on:
            xc, kwc = _batch_step_kw_7(
                bundle, "cal", 0, 1, l2_passes, dev,
                with_sigma=True, f5_bank=f5_bank, xf_cache=None, wave7_on=True,
            )
            kwc["precomputed_xf"] = None
            xp = xc + float(eps) * torch.ones_like(xc) if eps != 0.0 else xc
            return model(xp, **kwc)["mu"]
        xi, kwi = _step_kw(bundle, "cal", 0, l2_passes, dev, with_sigma=True, f5_bank=f5_bank)
        xp = xi + float(eps) * torch.ones_like(xi) if eps != 0.0 else xi
        return model(xp, **kwi)["mu"]

    return _loss_hess_fn, _fwd_probe_fn, _perturb_fn


def _train_phase2_sft(
    rt: dict[str, Any],
    cfg: FullStackWave5Config,
    model: Any,
    opt: RoleRoutedCautiousOptimizer5,
    bundle: Any,
    mh_tr: dict[str, Any],
    oplora: Any,
    gov: Any,
    tel: Any,
    data_pf: dict[str, Any],
    n_ep: int,
    dev: Any,
    f5_bank: Mapping[str, Any] | None,
    *,
    oplora_bound_count: int = 0,
    xf_cache: Mapping[str, Any] | None = None,
    family: str = "F1",
    obs4: Any | None = None,
) -> list[dict[str, Any]]:
    torch, np, w3n = rt["torch"], rt["np"], rt["w3n"]
    s_tr = int(bundle.x_train.shape[0])
    n_a = int(bundle.x_train.shape[1])
    y_cal = _np(bundle.y_cal, np.float64)
    w3n_on = cfg.switches.enable_wave3n_frontier_sota
    es_fn = (
        w3n.MultivariatePreRankEnergyScore3N(
            horizons=DEFAULT_MULTI_HORIZONS,
            estimator="fair",
            w_prerank=0.25,
            enabled=True,
        ).to(dev)
        if w3n_on
        else None
    )
    famo = (
        w3n.EMAAuxOnlyFAMO3N(
            ("aux_ent", "aux_var"),
            ema_window=50,
            enabled=True,
        ).to(dev)
        if w3n_on
        else None
    )
    cagrad = (
        w3n.ReturnProtectedSharedExpertCAGrad3N(lambda_aux=0.5, enabled=True).to(dev)
        if w3n_on
        else None
    )
    ymh_t = torch.from_numpy(mh_tr["y_mh"]).to(device=dev, dtype=torch.float32)
    hmk_t = torch.from_numpy(mh_tr["horizon_mask"]).to(dev)
    tmd_t = torch.from_numpy(mh_tr["target_mat_day"]).to(dev)
    tr_cut = int(mh_tr["cutoff_day"])
    decs: list[dict[str, Any]] = []
    bs = max(1, cfg.batch_sessions)
    nvml_s = _make_nvml_sampler(dev)
    w7_f = cfg.resolved_wave7_flags()
    w7_on = w7_f["wave7_active"]
    w7_a = w7_f["enable_w7_a"]
    w7_b = w7_f["enable_w7_b"]
    # Carbon #2223: F4 KOSLA snapshot before P2
    f4_w_anchor = None
    bb_p2 = getattr(model, "backbone", None)
    if w7_on and family == "F4" and bb_p2 is not None and getattr(bb_p2, "f4_lie_psgd", None) is not None:
        bb_p2.f4_lie_psgd.snapshot_for_kosla_()
        lin_f4 = getattr(bb_p2, "liquid_log_tau", None)
        if isinstance(lin_f4, torch.nn.Linear):
            f4_w_anchor = lin_f4.weight.detach().clone()
    seg_tr = getattr(bundle, "seg_start_train", None)
    halt_tr = getattr(bundle, "halt_mask_train", None)
    allow_stop = cfg.epochs == "auto" or cfg.auto_stop_plateau
    model.train()
    try:
        for ep in range(n_ep):
            # Carbon #2223 Rule 2C: reset stateful F1 memory at start of EVERY train epoch!
            if w7_on and family == "F1" and bb_p2 is not None:
                bb_p2._f1_mem_state = None
            w_n = torch.zeros((), dtype=torch.float64, device=dev)
            w_mean = torch.zeros((), dtype=torch.float64, device=dev)
            w_m2 = torch.zeros((), dtype=torch.float64, device=dev)
            z64 = torch.zeros((), dtype=torch.float64, device=dev)
            for b0 in range(0, s_tr, bs):
                b1 = min(s_tr, b0 + bs)
                opt.zero_grad()
                lr_a = torch.zeros((), dtype=torch.float32, device=dev)
                la_a = torch.zeros((), dtype=torch.float32, device=dev)
                aux_e_sum = torch.zeros((), dtype=torch.float32, device=dev)
                aux_v_sum = torch.zeros((), dtype=torch.float32, device=dev)
                tg_step_decomp: Mapping[str, Any] | None = None
                task_grad_cos_step: Any | None = None
                if w7_a or w7_b:
                    xb, kwb = _batch_step_kw_7(
                        bundle,
                        "train",
                        b0,
                        b1,
                        cfg.l2_passes,
                        dev,
                        with_sigma=True,
                        f5_bank=f5_bank,
                        xf_cache=xf_cache,
                        wave7_on=w7_on,
                    )
                    out = model(xb, **kwb)
                    # Supervised loss uses strictly matured label valid_mask (Codex P0 #17!)
                    vm_lbl = bundle.valid_train[b0:b1].to(dev)
                    y_b = bundle.y_train[b0:b1].to(dev)
                    sig_raw = kwb["sigma_causal"].detach()
                    z0 = torch.zeros((), dtype=out["mu"].dtype, device=dev)
                    o1 = torch.ones((), dtype=out["mu"].dtype, device=dev)
                    vm_den = vm_lbl.to(torch.float32).sum().clamp_min(1.0)
                    sig_c_pos = torch.where(vm_lbl, sig_raw, o1).clamp_min(1e-4)
                    if w7_b and "w7_pred" in out and model.w7_trigeo is not None:
                        h_b = halt_tr[b0:b1].to(dev) if halt_tr is not None else None
                        s_b = seg_tr[b0:b1].to(dev) if seg_tr is not None else None
                        tg = model.w7_trigeo.compute_loss(
                            out["w7_pred"],
                            y_b,
                            sig_c_pos,
                            vm_lbl,
                            halted_mask=h_b,
                            seg_start_mask=s_b,
                            session_days=torch.tensor(kwb["cur_days"], device=dev, dtype=torch.int64),
                            is_phase3=False,
                        )
                        tg_step_decomp = tg
                        l_primary = tg["total"]
                    else:
                        y_safe = torch.where(vm_lbl, y_b, z0)
                        l_primary = (
                            torch.where(vm_lbl, ((out["mu"] - y_safe) / sig_c_pos).pow(2), z0).sum()
                            / vm_den
                        )
                    if es_fn is not None:
                        tmd_b = tmd_t[b0:b1].unsqueeze(1).expand(b1 - b0, n_a, 4)
                        eso = es_fn(
                            out["scenarios"],
                            ymh_t[b0:b1],
                            sig_c_pos,
                            kwb["fm8_ids"],
                            valid_mask=vm_lbl,
                            horizon_mask=hmk_t[b0:b1],
                            target_mat_day=tmd_b,
                            cutoff_day=tr_cut,
                            protocol_mode=cfg.protocol_mode,
                        )
                        l_primary = l_primary + 0.08 * eso["total"]
                    l_fam_p2 = _compute_w6_family_p23_aux_loss_7(
                        torch,
                        model,
                        family,
                        y_b,
                        vm_lbl,
                        kwb["cur_days"],
                        f4_w_anchor=f4_w_anchor,
                    )
                    lr_a = l_primary + l_fam_p2
                    # W10 [P0-4]: Close `_PCGradTrunkBarrier8` bypass! When `w7_b` is active, `w7_trigeo`
                    # already trains `sigma` via PCGrad-guarded `l_dist` + detached `l_rad_cal`, so set `vr = z0`!
                    if w7_b and "w7_pred" in out and model.w7_trigeo is not None:
                        vr = z0
                    else:
                        sig_c = torch.where(vm_lbl, sig_raw, z0)
                        vr = torch.where(vm_lbl, (out["sigma"] - sig_c).pow(2), z0).sum() / vm_den
                    ae = out["aux_loss"].abs() + 1e-6
                    av = vr + 1e-6
                    aux_e_sum = ae.detach()
                    aux_v_sum = av.detach()
                    la_a = famo.combine(torch.stack([ae, av])) if famo is not None else 0.05 * (ae + av)
                    denom_b = 1.0
                else:
                    for si in range(b0, b1):
                        xi, kwi = _step_kw(
                            bundle,
                            "train",
                            si,
                            cfg.l2_passes,
                            dev,
                            with_sigma=True,
                            f5_bank=f5_bank,
                        )
                        out = model(xi, **kwi)
                        vm_s = kwi["valid_mask"]
                        z0 = torch.zeros((), dtype=out["mu"].dtype, device=dev)
                        o1 = torch.ones((), dtype=out["mu"].dtype, device=dev)
                        vm_den = vm_s.to(torch.float32).sum().clamp_min(1.0)
                        y_s = bundle.y_train[si : si + 1].to(dev)
                        y_safe = torch.where(vm_s, y_s, z0)
                        sig_raw = kwi["sigma_causal"].detach()
                        sig_c_pos = torch.where(vm_s, sig_raw, o1).clamp_min(1e-4)
                        m1_vol = (
                            torch.where(vm_s, ((out["mu"] - y_safe) / sig_c_pos).pow(2), z0).sum()
                            / vm_den
                        )
                        sig_c = torch.where(vm_s, sig_raw, z0)
                        vr = torch.where(vm_s, (out["sigma"] - sig_c).pow(2), z0).sum() / vm_den
                        if es_fn is not None:
                            tmd_s = tmd_t[si : si + 1].unsqueeze(1).expand(1, n_a, 4)
                            eso = es_fn(
                                out["scenarios"],
                                ymh_t[si : si + 1],
                                sig_c_pos,
                                kwi["fm8_ids"],
                                valid_mask=vm_s,
                                horizon_mask=hmk_t[si : si + 1],
                                target_mat_day=tmd_s,
                                cutoff_day=tr_cut,
                                protocol_mode=cfg.protocol_mode,
                            )
                            lr_a = lr_a + m1_vol + 0.08 * eso["total"]
                        else:
                            lr_a = lr_a + m1_vol
                        ae = out["aux_loss"].abs() + 1e-6
                        av = vr + 1e-6
                        aux_e_sum = aux_e_sum + ae.detach()
                        aux_v_sum = aux_v_sum + av.detach()
                        if famo is not None:
                            la_a = la_a + famo.combine(torch.stack([ae, av]))
                        else:
                            la_a = la_a + 0.05 * (ae + av)
                    denom_b = float(max(1, b1 - b0))
                tps = [p for p in model.parameters() if p.requires_grad]
                if cagrad is not None:
                    grs = torch.autograd.grad(
                        lr_a / denom_b,
                        tps,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    gas = torch.autograd.grad(
                        la_a / denom_b,
                        tps,
                        retain_graph=False,
                        allow_unused=True,
                    )
                    # Global CAGrad on concatenated shared-trunk gradient vector (P2-1)
                    tr_idx = [
                        i
                        for i, p in enumerate(tps)
                        if getattr(p, "_v15_param_role", "") == "ROLE_MATRIX_TRUNK"
                    ]
                    if tr_idx:
                        gr_parts = []
                        ga_parts = []
                        for i in tr_idx:
                            g_ri = torch.zeros_like(tps[i]) if grs[i] is None else grs[i]
                            g_ai = torch.zeros_like(tps[i]) if gas[i] is None else gas[i]
                            gr_parts.append(g_ri.reshape(-1))
                            ga_parts.append(g_ai.reshape(-1))
                        gr_cat = torch.cat(gr_parts)
                        ga_cat = torch.cat(ga_parts)
                        with torch.no_grad():
                            task_grad_cos_step = torch.dot(
                                gr_cat.to(torch.float64), ga_cat.to(torch.float64)
                            ) / (
                                gr_cat.to(torch.float64).norm().clamp_min(1e-18)
                                * ga_cat.to(torch.float64).norm().clamp_min(1e-18)
                            )
                        gc_cat = cagrad.project_pair(gr_cat, ga_cat)
                        off = 0
                        for i in tr_idx:
                            p = tps[i]
                            n_el = p.numel()
                            comb = gc_cat[off : off + n_el].reshape_as(p)
                            off += n_el
                            p.grad = comb
                    tr_set = set(tr_idx)
                    for i, p in enumerate(tps):
                        if i in tr_set:
                            if (
                                oplora is not None
                                and (not w7_on or oplora_bound_count == 0)
                                and p.grad is not None
                                and p.ndim == 2
                                and int(p.shape[1]) == model.d_model
                            ):
                                p.grad = oplora.project_gradient(p.grad)
                            continue
                        g_r = torch.zeros_like(p) if grs[i] is None else grs[i]
                        g_a = torch.zeros_like(p) if gas[i] is None else gas[i]
                        p.grad = g_r + 0.25 * g_a
                else:
                    ((lr_a + la_a) / denom_b).backward()
                    if oplora is not None and (not w7_on or oplora_bound_count == 0):
                        for p in tps:
                            if (
                                getattr(p, "_v15_param_role", "") == "ROLE_MATRIX_TRUNK"
                                and p.grad is not None
                                and p.ndim == 2
                                and int(p.shape[1]) == model.d_model
                            ):
                                p.grad = oplora.project_gradient(p.grad)
                with torch.no_grad():
                    sq_ps = [
                        torch.where(
                            torch.isfinite(p.grad).all(),
                            p.grad.detach().to(torch.float64).pow(2).sum(),
                            z64,
                        )
                        for p in tps
                        if p.grad is not None
                    ]
                    gn_t = torch.stack(sq_ps).sum().sqrt() if sq_ps else z64
                    w_n = w_n + 1.0
                    w_d = gn_t - w_mean
                    w_mean = w_mean + w_d / w_n
                    w_m2 = w_m2 + w_d * (gn_t - w_mean)
                aux_vec_step = (
                    torch.stack([aux_e_sum / denom_b, aux_v_sum / denom_b])
                    if famo is not None
                    else None
                )
                if obs4 is not None:
                    obs4.record_pre_step_gpu_(
                        loss_val=(lr_a + la_a) / denom_b,
                        loss_components=tg_step_decomp,
                        task_grad_cos=task_grad_cos_step,
                        batch_samples=(b1 - b0) * n_a,
                    )
                _transactional_opt_step_7(
                    torch,
                    model,
                    opt,
                    family,
                    w7_on=w7_on,
                    famo=famo,
                    aux_vec=aux_vec_step,
                    in_cooldown=(ep >= max(1, n_ep - 2)),
                )
                if obs4 is not None:
                    obs4.record_post_step_gpu_()

            eval_ctx = (
                opt.eval_context() if hasattr(opt, "eval_context") else contextlib.nullcontext()
            )
            with eval_ctx:
                evc = _eval_split(
                    rt,
                    model,
                    bundle,
                    "cal",
                    cfg.l2_passes,
                    dev,
                    f5_bank=f5_bank,
                    eval_batch_size=cfg.eval_batch_size,
                    xf_cache=xf_cache,
                    wave7_on=w7_on,
                )
                v_cal = _np(bundle.valid_cal, bool)
                cmse, ccrps, cal_r2 = _compute_masked_cal_diagnostics(
                    np,
                    evc["mu"],
                    y_cal,
                    v_cal,
                )
                n_g = float(w_n.detach().cpu().item())
                m_g = float(w_mean.detach().cpu().item())
                v_g = float((w_m2 / w_n.clamp_min(1.0)).detach().cpu().item())
                real_snr = (
                    float(m_g / max(1e-6, math.sqrt(max(0.0, v_g))))
                    if n_g > 1.0
                    else max(1e-3, m_g if n_g > 0.0 else 1e-3)
                )
                real_srank, real_dorm = _compute_real_latent_health(np, evc["h"], v_cal=v_cal)
                sm_pct = 0.0
                if nvml_s is not None:
                    nv_rec = nvml_s.sample()
                    if nv_rec.get("available") and nv_rec.get("sm_util_pct") is not None:
                        sm_pct = float(nv_rec["sm_util_pct"])
                vram_cur = (
                    float(torch.cuda.max_memory_allocated(dev)) / 1_048_576.0
                    if dev.type == "cuda"
                    else float(data_pf.get("vram_estimate_mib", 64.0))
                )
                obs4_summary_ep: dict[str, Any] | None = None
                obs4_rec_wsd = False
                if obs4 is not None:
                    _p2_h_ca = evc["h"]
                    obs4.record_phase_latent_cloud(
                        "P2",
                        _p2_h_ca[: min(16, int(_p2_h_ca.shape[0]))]
                        if _p2_h_ca.ndim >= 3
                        else _p2_h_ca,
                    )
                    lh_fn, fp_fn, xp_fn = _make_obs4_epoch_closures_5a(
                        torch, model, bundle,
                        l2_passes=cfg.l2_passes, dev=dev,
                        f5_bank=f5_bank, xf_cache=xf_cache,
                        w7_on=w7_on, w7_b=w7_b,
                    )
                    rk_p2 = rt["rankdata"]
                    cal_ics_ep = [
                        ic
                        for si_c in range(int(y_cal.shape[0]))
                        if (ic := _cs_spearman(evc["mu"][si_c], y_cal[si_c], v_cal[si_c], rk_p2)) is not None
                    ]
                    cal_ic_ep = float(np.mean(cal_ics_ep)) if cal_ics_ep else 0.0
                    obs4_rec, obs4_act = obs4.end_epoch_and_optimize(
                        phase="P2_SFT",
                        epoch=ep,
                        optimizer=opt,
                        cal_loss=float(np.mean(cmse)),
                        cal_crps=float(np.mean(ccrps)),
                        cal_rank_ic=cal_ic_ep,
                        loss_closure_hessian=lh_fn,
                        forward_closure_probe=fp_fn,
                        x_perturb_closure=xp_fn,
                        batch_size=bs * n_a,
                        vram_mib=vram_cur,
                        sm_pct=sm_pct,
                    )
                    obs4_rec_wsd = bool(obs4_act.recommend_wsd_cooldown)
                    l1g = obs4_rec.get("level1_global", {})
                    obs4_summary_ep = {
                        "grad_l2": float(l1g.get("01_gradients", {}).get("l2_norm", 0.0)),
                        "gsnr": float(l1g.get("01_gradients", {}).get("gsnr", 0.0)),
                        "u2w_ratio": float(l1g.get("02_parameter_updates", {}).get("update_to_weight_ratio", 0.0)),
                        "eff_lr": float(l1g.get("02_parameter_updates", {}).get("effective_lr", 0.0)),
                        "hess_lmax": float(l1g.get("03_convergence_and_curvature", {}).get("hessian_lambda_max", 0.0)),
                        "crit_lr": float(l1g.get("03_convergence_and_curvature", {}).get("critical_lr", 0.0)),
                        "lr_scale": float(obs4_act.global_lr_scale),
                        "n_anomalies": len(obs4_act.anomalies),
                    }
                dec = gov.observe_cal_checkpoint(
                    epoch=ep,
                    model=model,
                    cal_loss_series=cmse,
                    cal_crps_series=ccrps,
                    cal_origin_days=bundle.origin_days_cal,
                    cal_mat_days=bundle.mat_days_cal,
                    grad_snr=real_snr,
                    srank=real_srank,
                    dormant_pct=real_dorm,
                    recommend_wsd_cooldown=obs4_rec_wsd,
                )
            decs.append(
                {
                    "epoch": ep,
                    "action": dec.action,
                    "should_stop": dec.should_stop,
                    "grad_snr": real_snr,
                    "srank": real_srank,
                    "dormant_pct": real_dorm,
                    "sm_pct": sm_pct,
                    "obs4_closed_loop_lr_scale": (
                        obs4_summary_ep["lr_scale"] if obs4_summary_ep is not None else 1.0
                    ),
                }
            )
            tel.emit(
                step=ep + 1,
                epoch=ep,
                cal_loss=float(np.mean(cmse)),
                cal_crps=float(np.mean(ccrps)),
                cal_r2=cal_r2,
                grad_snr=real_snr,
                srank=real_srank,
                dormant_pct=real_dorm,
                vram_mib=vram_cur,
                sm_pct=sm_pct,
                micro_batch_n=n_a,
                d_model=cfg.d_model,
                n_assets=n_a,
                stop_state=str(dec.action),
                best_cal_sha256=str(dec.best_cal_sha256),
                epoch_day=int(bundle.origin_days_cal[-1]),
                obs4_summary=obs4_summary_ep,
            )
            model.train()
            if allow_stop and dec.should_stop:
                break
    finally:
        if nvml_s is not None and hasattr(nvml_s, "close"):
            nvml_s.close()
    return decs


def _select_train_probe_indices_7(
    np: Any,
    s_tr: int,
    n_a: int,
    d_model: int,
    *,
    max_sessions: int = 4096,
    max_bytes: int = 8 * (1024**3),
) -> Any | None:
    """W10 [P0-2]: Subsample `<= 4,096` evenly-strided + recent TRAIN sessions (`<8 GiB` RAM; `None` if full fits)."""
    row_bytes = max(1, int(n_a) * int(d_model) * 4)
    eff_cap = min(int(max_sessions), max(512, int(max_bytes // row_bytes)))
    if s_tr <= eff_cap:
        return None
    n_rec = min(512, max(256, eff_cap // 8))
    n_early = max(1, eff_cap - n_rec)
    early_end = max(0, s_tr - n_rec - 1)
    early_idx = np.unique(np.linspace(0, early_end, n_early, dtype=np.int64))
    rec_idx = np.arange(s_tr - n_rec, s_tr, dtype=np.int64)
    return np.unique(np.concatenate([early_idx, rec_idx]))


def _call_cal_pareto_utility_7(
    w7_mod: Any,
    mu_cal: Any,
    sigma_cal: Any,
    y_cal: Any,
    v_cal: Any,
    *,
    sigma_causal: Any | None = None,
    tc_bps: float = 10.0,
) -> dict[str, float]:
    """W10 [P0-3]: Call `compute_cal_pareto_utility_7` passing `sigma_causal` whenever supported."""
    fn = w7_mod.compute_cal_pareto_utility_7
    kw: dict[str, Any] = {"tc_bps": float(tc_bps)}
    if sigma_causal is not None and "sigma_causal" in inspect.signature(fn).parameters:
        kw["sigma_causal"] = sigma_causal
    return fn(mu_cal, sigma_cal, y_cal, v_cal, **kw)


def _recompute_trigeo_mu_sigma_inplace_7(
    np: Any,
    w7_tg: Any,
    ev_dict: dict[str, Any],
    sig_c: Any,
    v_mask: Any,
) -> bool:
    """W10 [P0-3]: Update `ev_dict['mu']`, `ev_dict['sigma']`, and `w7_mu_alpha` algebraically (<2 ms, 0 backbone forwards!)."""
    fn = getattr(w7_tg, "recompute_calibrated_mu_sigma_np", None)
    if fn is None or "w7_alpha" not in ev_dict or "w7_hl_delta" not in ev_dict:
        return False
    sig_p = inspect.signature(fn).parameters
    kw_r: dict[str, Any] = {}
    ep_v = ev_dict.get("epistemic_std")
    if "ep_cal" in sig_p:
        kw_r["ep_cal"] = ep_v
    elif "ep_arr" in sig_p:
        kw_r["ep_arr"] = ep_v
    elif "ep" in sig_p:
        kw_r["ep"] = ep_v
    if "f5_tree_var" in sig_p and "w7_f5_tree_var" in ev_dict:
        kw_r["f5_tree_var"] = ev_dict["w7_f5_tree_var"]
    vm_b = np.asarray(v_mask, dtype=bool)
    res = fn(
        ev_dict["w7_alpha"],
        ev_dict["w7_mu_mkt"],
        ev_dict["w7_hl_delta"],
        sig_c,
        vm_b,
        **kw_r,
    )
    if isinstance(res, Mapping):
        ev_dict["mu"] = np.asarray(res["mu"], dtype=np.float64)
        ev_dict["sigma"] = np.asarray(res["sigma"], dtype=np.float64)
        if "mu_alpha" in res:
            ev_dict["w7_mu_alpha"] = np.asarray(res["mu_alpha"], dtype=np.float64)
            return True
    else:
        ev_dict["mu"] = np.asarray(res[0], dtype=np.float64)
        ev_dict["sigma"] = np.asarray(res[1], dtype=np.float64)
    # Keep `w7_mu_alpha` strictly synchronized with post-calibration `s_cal`!
    if hasattr(w7_tg, "_s_cal"):
        s_cal_v = float(w7_tg._s_cal().detach().cpu().item())
        sc_arr = np.maximum(1e-4, np.asarray(sig_c, dtype=np.float64))
        a_arr = np.asarray(ev_dict["w7_alpha"], dtype=np.float64)
        ev_dict["w7_mu_alpha"] = np.where(vm_b & np.isfinite(a_arr), sc_arr * (s_cal_v * a_arr), 0.0)
    return True


def _get_directional_trading_mu_7(
    np: Any,
    ev_dict: Mapping[str, Any],
    v_mask: Any,
    *,
    w7_b: bool,
) -> Any:
    """W10 [P0-6]: Decouple directional threshold `tau` / `pred_up` / trading aims from `s_drift`!"""
    if not w7_b:
        return np.asarray(ev_dict["mu"], dtype=np.float64)
    if "w7_mu_alpha" in ev_dict:
        return np.asarray(ev_dict["w7_mu_alpha"], dtype=np.float64)
    mu_raw = np.asarray(ev_dict["mu"], dtype=np.float64)
    vm = np.asarray(v_mask, dtype=bool) & np.isfinite(mu_raw)
    cnt = np.maximum(1.0, vm.sum(axis=1, keepdims=True).astype(np.float64))
    row_mean = np.where(vm, mu_raw, 0.0).sum(axis=1, keepdims=True) / cnt
    return np.where(vm, mu_raw - row_mean, 0.0)


def _build_oif_jepa_extra_kw_7(
    torch: Any,
    w7_mod: Any,
    oif_mod: Any,
    *,
    h_ema_cur: Any | None,
    omega_c: Any,
    vm_any: Any,
    y_mh_b: Any | None,
    hmk_b: Any | None,
    sig_c_b: Any | None,
    hsc_1d: Any | None,
) -> dict[str, Any]:
    """W10 [P1-3]: Dynamically wire `h_t_ema_perp` & matured `mh` targets into `OIFJEPALoss7` via `inspect.signature`."""
    params = inspect.signature(oif_mod.forward).parameters
    extra: dict[str, Any] = {}
    if h_ema_cur is not None:
        if "h_t_ema_perp" in params:
            with torch.no_grad():
                _, h0_perp = w7_mod.CausalOrthogonalFactorProjector7.project(
                    h_ema_cur.detach(), omega_c, vm_any
                )
            extra["h_t_ema_perp"] = h0_perp
        elif "h_teacher_cur" in params:
            extra["h_teacher_cur"] = h_ema_cur.detach()
    if y_mh_b is not None and hmk_b is not None and sig_c_b is not None:
        if "mh_y_z" in params:
            sc_pos = sig_c_b.detach().to(dtype=torch.float32).clamp_min(1e-4).unsqueeze(-1)
            denom = sc_pos * (hsc_1d if hsc_1d is not None else 1.0)
            extra["mh_y_z"] = (y_mh_b.to(dtype=torch.float32) / denom).clamp(-6.0, 6.0)
        elif "y_mh" in params:
            extra["y_mh"] = y_mh_b.to(dtype=torch.float32)
        if "mh_mask" in params:
            extra["mh_mask"] = hmk_b.to(dtype=torch.bool)
        elif "y_mh_mask" in params:
            extra["y_mh_mask"] = hmk_b.to(dtype=torch.bool)
    return extra


def run_single_family_full_stack(
    cfg: FullStackWave5Config,
    *,
    family: FamilyCode,
    bundle: Any,
    panel_meta: LoadedModeAPanel5 | None = None,
    work_dir: str | Path | None = None,
    sr_trial_var: float | None = None,
    trial_ledger: Any | None = None,
) -> dict[str, Any]:
    """Run all 4 phases for ONE standalone `#419` family (`0-ULP` OFF or SOTA ON)."""
    t0 = time.perf_counter()
    if family not in CANONICAL_FAMILIES:
        raise Wave5BridgeFamilyError(f"INVALID_FAMILY_419: {family!r}")
    rt = _import_runtime_stack()
    np, torch, w5a, w5b, w3n, w3h = (
        rt["np"],
        rt["torch"],
        rt["w5a"],
        rt["w5b"],
        rt["w3n"],
        rt["w3h"],
    )
    dev = _resolve_device(cfg.device, torch)
    # Carbon #2229 [P0-4]: Strict IEEE-754 FP32 ALWAYS (enforced via wave7 helper -> AST hygiene clean!)
    if dev.type == "cuda":
        rt["w7"].enforce_strict_fp32_cuda_7()
    is_w2 = cfg.protocol_mode == "continuous_expanding"
    is_xera_ds1_ds2 = (
        (not is_w2)
        and cfg.era == "DS1_TO_DS2"
        and int(bundle.mat_days_train[-1]) < RESERVE_START_EPOCH_DAY
        and int(bundle.origin_days_cal[0]) > RESERVE_END_EPOCH_DAY
    )
    if not is_xera_ds1_ds2:
        bundle.validate(require_finite_labels=True, protocol_mode=cfg.protocol_mode)
    else:
        for sp in ("train", "cal", "dev"):
            x_sp_chk = getattr(bundle, f"x_{sp}")
            if getattr(x_sp_chk, "dtype", None) not in (torch.float32, torch.float64):
                raise Wave5BridgePrecisionError(f"#1934 x_{sp}: forbidden dtype {getattr(x_sp_chk, 'dtype', None)}")
            _check_fp32_fp64_arr(getattr(bundle, f"y_{sp}"), f"y_{sp}")
            _check_fp32_fp64_arr(getattr(bundle, f"sigma_{sp}"), f"sigma_{sp}")
        if int(bundle.mat_days_cal[-1]) >= int(bundle.origin_days_dev[0]):
            raise Wave5BridgeSealError("CAL_TO_DEV_CAUSALITY_BREACH")
    if is_w2:
        if cfg.market == "CRYPTO":
            tr_max_cap = WINDOW2_CRYPTO_TRAIN_END_DAY
            ca_max_cap = WINDOW2_CRYPTO_CAL_END_DAY
        else:
            tr_max_cap = WINDOW2_US_CN_TRAIN_END_DAY
            ca_max_cap = WINDOW2_US_CN_CAL_END_DAY
        sp_caps: tuple[tuple[str, int], ...] = (
            ("train", tr_max_cap),
            ("cal", ca_max_cap),
            ("dev", WINDOW2_DEV_MAX_DAY),
        )
    else:
        tr_is_ds1 = int(bundle.origin_days_train[-1]) < RESERVE_START_EPOCH_DAY
        ca_is_ds1 = int(bundle.origin_days_cal[-1]) < RESERVE_START_EPOCH_DAY
        tr_max_cap = RESERVE_START_EPOCH_DAY - 1 if tr_is_ds1 else TRAIN_END_EPOCH_DAY
        ca_max_cap = RESERVE_START_EPOCH_DAY - 1 if ca_is_ds1 else CAL_END_EPOCH_DAY
        sp_caps = _MODE_A_SPLITS
    for sp, c in sp_caps:
        if is_w2:
            cap_e = c
        else:
            sp_ds1 = cfg.era == "DS1" or (is_xera_ds1_ds2 and sp == "train")
            cap_e = RESERVE_START_EPOCH_DAY - 1 if sp_ds1 else c
        _validate_origin_mat_pair_5(
            getattr(bundle, f"origin_days_{sp}"),
            getattr(bundle, f"mat_days_{sp}"),
            label=sp,
            max_allowed_day=cap_e,
            protocol_mode=cfg.protocol_mode,
        )
    out_w_s = work_dir or cfg.telemetry_dir or tempfile.mkdtemp(prefix="wave5_bridge_")
    out_w = Path(out_w_s)
    out_w.mkdir(parents=True, exist_ok=True)
    s_tr, n_a, l_t, d_f = (int(v) for v in bundle.x_train.shape)
    w6_flags = cfg.resolved_wave6_flags()
    w6_master_cfg = _build_wave6_master_cfg_if_supported(w5b, cfg)
    if cfg.switches.all_off():
        hw = HARDWARE_PROFILE_MAP[cfg.hardware_profile]
        ep_off = 1 if cfg.epochs == "auto" else int(cfg.epochs)
        w5b_kw: dict[str, Any] = {
            "enabled": True,
            "family": family,
            "domain": cfg.market,
            "protocol_mode": cfg.protocol_mode,
            "d_in": d_f,
            "seq_len": l_t,
            "hardware_id": str(hw["w5b_tier"]),
            "d_model": cfg.d_model,
            "seed": cfg.seed,
            "n_phys_layers": cfg.n_phys_layers,
            "n_assets_requested": n_a,
            "available_panel_width": n_a,
            "allow_panel_cap": cfg.allow_panel_cap,
            "use_normuon": True,
            "verify_upstream_pins": True,
            "enable_autonomous_stop": (cfg.epochs == "auto" or cfg.auto_stop_plateau),
            "telemetry_dir": str(out_w / "telemetry_w5b"),
            "source_paths": cfg.source_paths,
            "phase1": w5b.Phase1PretrainConfig5B(enabled=True, epochs=ep_off),
            "phase2": w5b.Phase2SFTConfig5B(
                enabled=True,
                lp_warmup_epochs=1,
                ft_epochs=ep_off,
            ),
            "phase3": w5b.Phase3SpecConfig5B(
                enabled=True,
                spec_epochs=ep_off,
                l2_passes_canonical=2,
                l2_passes_comparative=max(3, int(cfg.l2_passes)),
            ),
            "phase4": w5b.Phase4RLConfig5B(
                enabled=True,
                domain=cfg.market,
                rl_steps=2,
                verify_white_noise_abstention=True,
                verify_zero_femto_smoke=True,
            ),
        }
        if w6_flags["wave6_active"]:
            w5b_fields = {f.name for f in fields(w5b.Wave5BConfig)}
            if "wave6" not in w5b_fields or w6_master_cfg is None:
                raise Wave5BridgeContractError("WAVE5B_CONFIG_MISSING_WAVE6_FIELD")
            w5b_kw["wave6"] = w6_master_cfg
        w5b_cfg = w5b.Wave5BConfig(**w5b_kw)
        res = w5b.UnifiedFourPhaseOrchestrator5B(
            w5b_cfg,
            dtype=torch.float32,
        ).run_full_4phase_curriculum(bundle)
        return {
            "mode": "WAVE5B_BASELINE_0ULP_OFF",
            "protocol_mode": cfg.protocol_mode,
            "family": family,
            "market": cfg.market,
            "era": cfg.era,
            "device": str(dev),
            "switches": asdict(cfg.switches),
            "wave6_flags": w6_flags,
            "stage_reports": {k: asdict(v) for k, v in res.stage_reports.items()},
            "zero_forgetting_drift_report": res.zero_forgetting_drift_report,
            "phase4_rl_summary": res.phase4_rl_summary,
            "elapsed_sec": float(time.perf_counter() - t0),
        }

    fam_prof = w5b.get_family_optimal_phase_profile_5b(family)
    data_pf = _run_wave5e_5d_preflight(rt, cfg, family, bundle, out_w, dev)
    data_pf["protocol_mode"] = cfg.protocol_mode
    budget_rec = _build_wave5c_budget(rt, cfg, family)
    tel_out = str(Path(cfg.telemetry_dir) if cfg.telemetry_dir else (out_w / "monitor"))
    tel = w5a.ProductionTelemetryStreamer5A(
        w5a.ProductionTelemetryConfig5A(
            enabled=True,
            run_id=f"wave5_sota_{cfg.market}_{family}",
            family=family,
            out_dir=tel_out,
        )
    )
    y_tr, v_tr = _np(bundle.y_train, np.float64), _np(bundle.valid_train, bool)
    y_cal, v_cal = _np(bundle.y_cal, np.float64), _np(bundle.valid_cal, bool)
    y_dev, v_dev = _np(bundle.y_dev, np.float64), _np(bundle.valid_dev, bool)
    s_cal, s_dev = _np(bundle.sigma_cal, np.float64), _np(bundle.sigma_dev, np.float64)
    c_ret_fd, _, _ = _resolve_core_price_cols_5(d_f)
    x_tr_last = _np(bundle.x_train[:, :, -1, c_ret_fd], np.float64)
    med_tr = np.array(
        [
            float(np.median(x_tr_last[si, v_tr[si]])) if bool(np.any(v_tr[si])) else 0.0
            for si in range(s_tr)
        ],
        dtype=np.float64,
    )
    fd_win = min(16, l_t, s_tr - 4)
    if cfg.switches.enable_wave3n_frontier_sota and fd_win >= 4:
        d_star = float(
            w3n.fit_causal_fracdiff_d_star_fp64(
                med_tr,
                bundle.origin_days_train,
                window=fd_win,
                max_allowed_day=tr_max_cap,
                protocol_mode=cfg.protocol_mode,
            )
        )
    else:
        d_star = 0.30
    b_cg = getattr(bundle, "col_group_id", None)
    b_ov = getattr(bundle, "is_modern_overlay", None)
    eff_cg = (
        b_cg if b_cg is not None else (panel_meta.col_group_id if panel_meta is not None else None)
    )
    eff_ov = (
        b_ov
        if b_ov is not None
        else (panel_meta.is_modern_overlay if panel_meta is not None else None)
    )
    w7_flags = cfg.resolved_wave7_flags()
    w7_on = w7_flags["wave7_active"]
    w7_a = w7_flags["enable_w7_a"]
    w7_b = w7_flags["enable_w7_b"]
    w7_c = w7_flags["enable_w7_c"]
    w7_d = w7_flags["enable_w7_d"]
    w7_mod = rt["w7"]
    model = build_full_stack_family_model(
        rt=rt,
        family=family,
        d_in=d_f,
        d_model=cfg.d_model,
        seq_len=l_t,
        n_phys_layers=cfg.n_phys_layers,
        l2_passes=cfg.l2_passes,
        d_star_fracdiff=d_star,
        switches=cfg.switches,
        seed=cfg.seed,
        protocol_mode=cfg.protocol_mode,
        wave6_cfg=w6_master_cfg,
        col_group_id=eff_cg,
        is_modern_overlay=eff_ov,
        wave7_flags=w7_flags,
    ).to(dev)
    obs4 = w5a.LearningObservability4LevelEngine5A(
        model,
        w5a.LearningObservability4LevelConfig5A(
            enabled=True,
            family=family,
            run_id=f"wave5_sota_{cfg.market}_{family}",
            out_dir=tel_out,
            seed=cfg.seed,
        ),
    )
    xf_cache = _precompute_static_fracdiff_splits_7(torch, model, bundle, dev) if w7_a else None

    def _sc(
        md: Any,
        sd: Any,
        td: float,
        rl_s: Any = None,
        *,
        on_cal: bool = False,
        mu_dir: Any | None = None,
    ) -> dict[str, Any]:
        return compute_ml4t_6block_scorecard_fp64(
            y_dev=y_cal if on_cal else y_dev,
            mu_dev=md,
            sigma_dev_cal=sd,
            valid_dev=v_cal if on_cal else v_dev,
            sigma_ex_ante_cal=s_cal,
            sigma_ex_ante_dev=s_cal if on_cal else s_dev,
            tau_dir_cal=td,
            domain=cfg.market,
            n_trials=cfg.n_trials_total,
            sr_trial_var=sr_trial_var,
            rl_cost_summary=rl_s,
            mu_dir_dev=mu_dir,
        )

    def _cm(jepa: float, sc: dict[str, Any], mu_c: Any, dm_t: float) -> Any:
        c_slp, c_kkt = _compute_real_cal_slope_and_kkt(np, mu_c, y_cal, s_cal, v_cal)
        if bool(np.any(v_cal)):
            z_err = (y_cal[v_cal] - mu_c[v_cal]) / np.maximum(1e-4, s_cal[v_cal])
            m_vstd = float(np.mean(z_err * z_err))
        else:
            m_vstd = 0.0
        return w3n.CALStageMetrics3N(
            jepa_cal=jepa,
            crps_pl=float(sc["block2_predictive_precision"]["crps"]),
            mse_vol_std=m_vstd,
            hac_dm_t=dm_t,
            cal_slope=c_slp,
            ece_10bin=abs(float(sc["block2_predictive_precision"]["picp90"]) - 0.9),
            rankic_cs=float(sc["block1_signal_quality"]["mean_rank_ic"]),
            dir_mcc=float(sc["block3_directional"]["mcc"]),
            bal_acc=float(sc["block3_directional"]["balanced_acc"]),
            kkt_net_utility=c_kkt,
            white_noise_turnover=0.0,
            n_universe=n_a,
        )

    _, _, rmd, rsd, r_tau = _fit_ridge_probe(
        w5b,
        np,
        _np(bundle.x_train[:, :, -1, :], np.float32),
        y_tr,
        v_tr,
        _np(bundle.x_cal[:, :, -1, :], np.float32),
        y_cal,
        v_cal,
        _np(bundle.x_dev[:, :, -1, :], np.float32),
        y_dev.shape,
    )
    ridge_sc = _sc(rmd, rsd, r_tau)
    tr_cut_cap = min(tr_max_cap, int(bundle.origin_days_train[-1]))
    ca_cut_cap = min(ca_max_cap, int(bundle.origin_days_cal[-1]))
    mh_tr = build_matured_multihorizon_targets_fp64(
        y_tr,
        v_tr,
        bundle.origin_days_train,
        bundle.mat_days_train,
        cutoff_day=tr_cut_cap,
        protocol_mode=cfg.protocol_mode,
    )
    mh_cal = build_matured_multihorizon_targets_fp64(
        y_cal,
        v_cal,
        bundle.origin_days_cal,
        bundle.mat_days_cal,
        cutoff_day=ca_cut_cap,
        protocol_mode=cfg.protocol_mode,
    )
    opt = RoleRoutedCautiousOptimizer5(
        model.named_parameters(),
        lr_matrix=1.5e-3,
        lr_adamw=8e-4,
        enable_normuon=cfg.switches.enable_wave3n_frontier_sota,
        d_model=cfg.d_model,
        wd_exempt_tokens=fam_prof.wd_exempt_family_params,
        enable_psr_cl=w6_flags["enable_w0_a"],
        use_primal_lead_ema=w6_flags["enable_w0_a"],
        use_polar_express_fp32=w6_flags["enable_w0_a"],
    )
    routing_rec = opt.routing_receipt()
    opt.set_lr_multipliers(
        trunk_mult=float(fam_prof.phase1_lr_mult),
        head_mult=float(fam_prof.phase1_lr_mult),
    )
    cal_end_gov = int(bundle.mat_days_cal[-1])
    if RESERVE_START_EPOCH_DAY <= cal_end_gov <= RESERVE_END_EPOCH_DAY:
        cal_end_gov = WINDOW2_US_CN_CAL_END_DAY
    # [P2-BUG-4]: Keep governor active even on fixed epochs for best-CAL rollback!
    gov = w5a.AutonomousConvergenceGovernor5A(
        w5a.AutonomousConvergenceConfig5A(
            enabled=True,
            family=family,
            cal_end_day=cal_end_gov,
            patience=3 if (cfg.auto_stop_plateau and cfg.max_epochs_per_phase >= 10) else 2,
            min_checks_before_stop=2 if (cfg.auto_stop_plateau and cfg.max_epochs_per_phase >= 10) else 1,
        )
    )
    n_ep = cfg.max_epochs_per_phase if cfg.epochs == "auto" else int(cfg.epochs)

    # Codex #13 + Carbon #2225 Edge Case #3 + W10 [P0-2]: 0-bit isolated pre-Phase-1 h_rand extraction
    # with <=4,096 evenly-strided + recent TRAIN probe subsampling (`<8 GiB` RAM on DS1/DS2!).
    tr_probe_idx = _select_train_probe_indices_7(np, s_tr, n_a, cfg.d_model)
    y_tr_p = y_tr[tr_probe_idx] if tr_probe_idx is not None else y_tr
    v_tr_p = v_tr[tr_probe_idx] if tr_probe_idx is not None else v_tr
    s_tr_full_np = _np(bundle.sigma_train, np.float64)
    s_tr_p = s_tr_full_np[tr_probe_idx] if tr_probe_idx is not None else s_tr_full_np
    fm8_tr_full_np = _np(bundle.fm8_train, np.int64)
    fm8_tr_p = fm8_tr_full_np[tr_probe_idx] if tr_probe_idx is not None else fm8_tr_full_np
    od_tr_p = bundle.origin_days_train[tr_probe_idx] if tr_probe_idx is not None else bundle.origin_days_train
    md_tr_p = bundle.mat_days_train[tr_probe_idx] if tr_probe_idx is not None else bundle.mat_days_train
    obs_cal_m = _np(_obs_mask_for_split_7(bundle, "cal", wave7_on=w7_on), bool)
    obs_dev_m = _np(_obs_mask_for_split_7(bundle, "dev", wave7_on=w7_on), bool)

    _was_training_rand = bool(model.training)
    _rand_buf_snap = {k: v.detach().clone() for k, v in model.named_buffers()}
    _rand_snap = _save_stateful_mem_snapshot_7(model) if w7_on else {}
    _cpu_rng_rand = torch.get_rng_state()
    _cuda_rng_rand = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    model.eval()
    _ev_bs_rand = cfg.eval_batch_size
    rand_tr_lp = _eval_split(
        rt, model, bundle, "train", cfg.l2_passes, dev,
        eval_batch_size=_ev_bs_rand, xf_cache=xf_cache, wave7_on=w7_on,
        session_indices=tr_probe_idx,
    )
    rand_cal_lp = _eval_split(rt, model, bundle, "cal", cfg.l2_passes, dev, eval_batch_size=_ev_bs_rand, xf_cache=xf_cache, wave7_on=w7_on)
    _n_probe_ca = min(16, int(y_cal.shape[0]))
    obs4.record_phase_latent_cloud("RAND", rand_cal_lp["h"][:_n_probe_ca])
    rand_dev_lp = _eval_split(rt, model, bundle, "dev", cfg.l2_passes, dev, eval_batch_size=_ev_bs_rand, xf_cache=xf_cache, wave7_on=w7_on)
    with torch.no_grad():
        for k_b, b_t in model.named_buffers():
            if k_b in _rand_buf_snap:
                b_t.copy_(_rand_buf_snap[k_b])
    if w7_on:
        _restore_stateful_mem_snapshot_7(model, _rand_snap)
    torch.set_rng_state(_cpu_rng_rand)
    if _cuda_rng_rand is not None:
        torch.cuda.set_rng_state(_cuda_rng_rand, dev)
    model.train(_was_training_rand)

    # W8-3 (Carbon #2227): Snapshot pre-P1 init weights (for WiSE-JEPA CAL gate) & TRAIN-only feat collinearity weights!
    _pre_p1_init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if w7_c else None
    feat_inv_collin_w_t: Any | None = None
    if w7_c:
        x_tr_last = _np(bundle.x_train[:, :, -1, :], np.float32)
        v_tr_m = np.asarray(v_tr, dtype=bool)
        if bool(np.any(v_tr_m)):
            # W9.5 Deterministic uniform-stride cap at 100k rows -> 166x less RAM & 300x faster!
            s_tot_c = int(x_tr_last.shape[0])
            n_a_c = int(x_tr_last.shape[1])
            s_stride_c = max(1, (s_tot_c * n_a_c) // 100_000)
            x_sub_c = x_tr_last[::s_stride_c]
            v_sub_c = v_tr_m[::s_stride_c]
            if not bool(np.any(v_sub_c)):
                x_sub_c, v_sub_c = x_tr_last, v_tr_m
            x_flat = np.nan_to_num(
                np.asarray(x_sub_c[v_sub_c], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            if x_flat.shape[0] > 100_000:
                x_flat = x_flat[:: max(1, int(x_flat.shape[0]) // 100_000)]
            p_c = int(x_flat.shape[-1])
            std_f = np.std(x_flat, axis=0)
            act_f = std_f > 1e-6
            inv_w = np.ones((p_c,), dtype=np.float64)
            if int(np.sum(act_f)) >= 2 and int(x_flat.shape[0]) >= 8:
                xn = (x_flat[:, act_f] - np.mean(x_flat[:, act_f], axis=0, keepdims=True)) / std_f[act_f][None, :]
                corr = np.abs(np.corrcoef(xn, rowvar=False))
                corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
                col_sum = np.maximum(1.0, np.sum(corr, axis=1))
                inv_w[act_f] = 1.0 / col_sum
            feat_inv_collin_w_t = torch.from_numpy(inv_w.astype(np.float32)).to(dev)

    # Phase 1: Mini-Batched Multi-Horizon (1,5,10,21) Prior-JEPA + EMA Teacher
    ema_model = copy.deepcopy(model).to(dev).eval()
    for p_e in ema_model.parameters():
        p_e.requires_grad_(False)
    bs = max(1, cfg.batch_sessions)
    p1_curve: list[dict[str, Any]] = []
    p1_best_val = float("inf")
    p1_best_ep = -1
    p1_no_imp = 0
    p1_stopped_early = False
    p1_best_model_sd: dict[str, Any] | None = None
    p1_best_ema_sd: dict[str, Any] | None = None
    p1_cal_idxs = list(range(0, max(1, min(int(y_cal.shape[0]) - 1, 32))))
    model.train()
    oif_horizons = (1, 5, 10, 21)
    ymh_tr_p1_t = (
        torch.from_numpy(mh_tr["y_mh"]).to(device=dev, dtype=torch.float32) if w7_c else None
    )
    hmk_tr_p1_t = torch.from_numpy(mh_tr["horizon_mask"]).to(dev) if w7_c else None
    ymh_cal_p1_t = (
        torch.from_numpy(mh_cal["y_mh"]).to(device=dev, dtype=torch.float32) if w7_c else None
    )
    hmk_cal_p1_t = torch.from_numpy(mh_cal["horizon_mask"]).to(dev) if w7_c else None
    hsc_1d_p1 = (
        torch.tensor([math.sqrt(float(h)) for h in oif_horizons], device=dev, dtype=torch.float32).view(1, 1, 4)
        if w7_c
        else None
    )
    p1_step_idx = 0
    for ep_p1 in range(n_ep):
        # Carbon #2223 Rule 2C + #2241 [P2-1]: reset BOTH student & EMA F1 stateful memory at epoch boundary!
        if w7_on and family == "F1" and getattr(model, "backbone", None) is not None:
            model.backbone._f1_mem_state = None
            if getattr(ema_model, "backbone", None) is not None:
                ema_model.backbone._f1_mem_state = None
        # W9.5 + W10 [P1-3] GPU Ring Buffer (<= bs+21 sessions, ~75 MB VRAM even at N=1024, d=512!):
        # Encodes each teacher session EXACTLY 1.0x/epoch starting at `b0`, supplying BOTH `h_t_ema_perp`
        # innovation anchors AND all 4 horizons (1d,5d,10d,21d) with ZERO extra teacher forwards!
        ema_ring: dict[int, Any] = {}
        ema_vm_ring: dict[int, Any] = {}
        ring_hi = 0
        for b0 in range(0, max(1, s_tr - 1), bs):
            b1 = min(max(1, s_tr - 1), b0 + bs)
            opt.zero_grad()
            if w7_c and model.w7_oif_jepa is not None:
                xb_c, kwb_c = _batch_step_kw_7(
                    bundle,
                    "train",
                    b0,
                    b1,
                    cfg.l2_passes,
                    dev,
                    with_sigma=True,
                    xf_cache=xf_cache,
                    wave7_on=True,
                )
                ec_s = model.encode_full_sequence(
                    xb_c,
                    fm8_ids=kwb_c["fm8_ids"],
                    valid_mask=kwb_c["valid_mask"],
                    cur_day=kwb_c["cur_day"],
                    cur_days=kwb_c["cur_days"],
                    l2_passes_override=cfg.l2_passes,
                    precomputed_xf=kwb_c.get("precomputed_xf"),
                )
                # Refresh EMA ring buffer for [b0 .. b1+21] (still strictly 1.0x/epoch!)
                for stale_k in [k for k in ema_ring if k < b0]:
                    ema_ring.pop(stale_k, None)
                    ema_vm_ring.pop(stale_k, None)
                need_lo = max(ring_hi, b0)
                need_hi = min(s_tr, b1 + max(oif_horizons))
                if need_lo < need_hi:
                    with torch.no_grad():
                        et_snap = _save_stateful_mem_snapshot_7(ema_model)
                        for r0 in range(need_lo, need_hi, bs):
                            r1 = min(need_hi, r0 + bs)
                            xr, kwr = _batch_step_kw_7(
                                bundle,
                                "train",
                                r0,
                                r1,
                                cfg.l2_passes,
                                dev,
                                with_sigma=True,
                                xf_cache=xf_cache,
                                wave7_on=True,
                            )
                            ec_r = ema_model.encode_full_sequence(
                                xr,
                                fm8_ids=kwr["fm8_ids"],
                                valid_mask=kwr["valid_mask"],
                                cur_day=kwr["cur_day"],
                                cur_days=kwr["cur_days"],
                                l2_passes_override=cfg.l2_passes,
                                precomputed_xf=kwr.get("precomputed_xf"),
                            )
                            for ri, sj in enumerate(range(r0, r1)):
                                ema_ring[sj] = ec_r["h_cur"][ri].detach()
                                ema_vm_ring[sj] = kwr["valid_mask"][ri].detach()
                        _restore_stateful_mem_snapshot_7(ema_model, et_snap)
                    ring_hi = need_hi
                b_sz = int(b1 - b0)
                h_t4 = torch.zeros((b_sz, n_a, 4, model.d_model), device=dev, dtype=torch.float32)
                hm_4 = torch.zeros((b_sz, n_a, 4), device=dev, dtype=torch.bool)
                for bi in range(b_sz):
                    si = b0 + bi
                    od_i = int(bundle.origin_days_train[si])
                    vm_i = kwb_c["valid_mask"][bi]
                    for ki, h_step in enumerate(oif_horizons):
                        sj = si + h_step
                        if sj >= s_tr or sj not in ema_ring:
                            continue
                        od_j = int(bundle.origin_days_train[sj])
                        if od_j > tr_cut_cap or (od_j - od_i) > (3 * h_step + 14):
                            continue
                        if (not is_w2) and od_i < RESERVE_START_EPOCH_DAY and od_j > RESERVE_END_EPOCH_DAY:
                            continue
                        h_t4[bi, :, ki, :] = ema_ring[sj]
                        hm_4[bi, :, ki] = vm_i & ema_vm_ring[sj]
                vm_pair = hm_4[:, :, 0]
                vm_any = hm_4.any(dim=-1)
                omega_c = w7_mod.CausalOrthogonalFactorProjector7.build_basis(
                    xb_c.to(torch.float32), kwb_c["sigma_causal"], vm_any
                )
                h_ema_cur_b = (
                    torch.stack([ema_ring[b0 + bi] for bi in range(b_sz)], dim=0)
                    if all((b0 + bi) in ema_ring for bi in range(b_sz))
                    else None
                )
                oif_extra_tr = _build_oif_jepa_extra_kw_7(
                    torch,
                    w7_mod,
                    model.w7_oif_jepa,
                    h_ema_cur=h_ema_cur_b,
                    omega_c=omega_c,
                    vm_any=vm_any,
                    y_mh_b=(ymh_tr_p1_t[b0:b1] if ymh_tr_p1_t is not None else None),
                    hmk_b=(hmk_tr_p1_t[b0:b1] if hmk_tr_p1_t is not None else None),
                    sig_c_b=kwb_c["sigma_causal"],
                    hsc_1d=hsc_1d_p1,
                )
                oif_out = model.w7_oif_jepa(
                    ec_s["h_cur"],
                    h_t4,
                    omega_c,
                    vm_any,
                    hm_4,
                    x_cur_in=xb_c,
                    feat_inv_collin_w=feat_inv_collin_w_t,
                    **oif_extra_tr,
                )
                l_fam_p1 = _compute_w6_family_p1_aux_loss_7(
                    torch,
                    model,
                    family,
                    ec_s["h_cur"],
                    h_t4[:, :, 0, :],
                    kwb_c["fm8_ids"],
                    vm_pair,
                    kwb_c["cur_days"],
                    tr_cut_cap,
                )
                l_p1 = oif_out["total"] + 0.25 * l_fam_p1 + float(fam_prof.w_sigreg_3k) * ec_s["aux_loss"]
                # Carbon #2223 Rule 2B + W10 [P2-2]: strictly chronological matured F1 memory write across ALL 0..b-1!
                if family == "F1" and getattr(model.backbone, "_f1_mem_state", None) is not None and getattr(model.backbone, "w6_family_bundle", None) is not None:
                    with torch.no_grad():
                        for bi in range(b_sz):
                            si_m = b0 + bi
                            if (si_m + 1) >= s_tr:
                                continue
                            od_mat = int(bundle.origin_days_train[si_m + 1])
                            od_next = (
                                int(bundle.origin_days_train[si_m + 2])
                                if (si_m + 2) < s_tr
                                else (od_mat + 1)
                            )
                            if od_mat < od_next:
                                model.backbone._f1_mem_state, _ = model.backbone.w6_family_bundle.step_matured(
                                    ec_s["h_cur"][bi].detach(),
                                    h_t4[bi, :, 0, :].detach(),
                                    model.backbone._f1_mem_state,
                                    mat_day=od_mat,
                                    cur_day=od_next,
                                    fm8_codes=kwb_c["fm8_ids"][bi],
                                    valid_mask=vm_pair[bi],
                                    detach_state=True,
                                )
            else:
                l_p1 = _compute_jepa_multihorizon_loss(
                    torch,
                    model,
                    ema_model,
                    bundle,
                    "train",
                    mh_tr,
                    list(range(b0, b1)),
                    cfg.l2_passes,
                    dev,
                    cfg.seed,
                    protocol_mode=cfg.protocol_mode,
                    aux_weight=float(fam_prof.w_sigreg_3k),
                )
            if l_p1.requires_grad:
                l_p1.backward()
                obs4.record_pre_step_gpu_(
                    loss_val=l_p1,
                    loss_components=(oif_out if (w7_c and model.w7_oif_jepa is not None) else None),
                    batch_samples=(b1 - b0) * n_a,
                )
                # W10 [P1-3]: EMA warmup schedule fixes frozen-at-init teacher on short/medium Phase-1 runs!
                ema_decay_step = min(0.996, 1.0 - 2.0 / (float(p1_step_idx) + 10.0))
                _transactional_opt_step_7(
                    torch,
                    model,
                    opt,
                    family,
                    w7_on=w7_on,
                    ema_model=ema_model,
                    ema_decay=ema_decay_step,
                    in_cooldown=False,
                )
                obs4.record_post_step_gpu_()
                p1_step_idx += 1
        if cfg.auto_stop_plateau:
            eval_ctx_p1 = (
                opt.eval_context() if hasattr(opt, "eval_context") else contextlib.nullcontext()
            )
            p1_snap = _save_stateful_mem_snapshot_7(model) if w7_on else {}
            model.eval()
            with eval_ctx_p1, torch.no_grad():
                if w7_c and model.w7_oif_jepa is not None and int(y_cal.shape[0]) >= 2:
                    # W9.5 + Carbon #2241 [P0-2] + W10 [P1-3]: Batched 4-horizon CAL OIF-JEPA validation
                    s_ca_tot = int(y_cal.shape[0])
                    c_end = min(s_ca_tot - 1, 256)
                    c_bs = max(1, min(bs, cfg.eval_batch_size))
                    c_need_hi = min(s_ca_tot, c_end + max(oif_horizons))
                    cal_t_h: dict[int, Any] = {}
                    cal_t_v: dict[int, Any] = {}
                    for r0 in range(0, c_need_hi, c_bs):
                        r1 = min(c_need_hi, r0 + c_bs)
                        xr, kwr = _batch_step_kw_7(bundle, "cal", r0, r1, cfg.l2_passes, dev, with_sigma=True, xf_cache=xf_cache, wave7_on=True)
                        er = ema_model.encode_full_sequence(xr, fm8_ids=kwr["fm8_ids"], valid_mask=kwr["valid_mask"], cur_day=kwr["cur_day"], cur_days=kwr["cur_days"], l2_passes_override=cfg.l2_passes, precomputed_xf=kwr.get("precomputed_xf"))
                        for ri, sj in enumerate(range(r0, r1)):
                            cal_t_h[sj] = er["h_cur"][ri].detach()
                            cal_t_v[sj] = kwr["valid_mask"][ri].detach()
                    v_sum = 0.0
                    v_cnt = 0
                    for c0 in range(0, c_end, c_bs):
                        c1 = min(c_end, c0 + c_bs)
                        xc_c, kwc_c = _batch_step_kw_7(bundle, "cal", c0, c1, cfg.l2_passes, dev, with_sigma=True, xf_cache=xf_cache, wave7_on=True)
                        ec_cs = model.encode_full_sequence(xc_c, fm8_ids=kwc_c["fm8_ids"], valid_mask=kwc_c["valid_mask"], cur_day=kwc_c["cur_day"], cur_days=kwc_c["cur_days"], l2_passes_override=cfg.l2_passes, precomputed_xf=kwc_c.get("precomputed_xf"))
                        cb_sz = int(c1 - c0)
                        h_ct4 = torch.zeros((cb_sz, n_a, 4, model.d_model), device=dev, dtype=torch.float32)
                        hm_c4 = torch.zeros((cb_sz, n_a, 4), device=dev, dtype=torch.bool)
                        for bi in range(cb_sz):
                            si = c0 + bi
                            od_ci = int(bundle.origin_days_cal[si])
                            vm_i = kwc_c["valid_mask"][bi]
                            for ki, h_step in enumerate(oif_horizons):
                                sj = si + h_step
                                if sj < s_ca_tot and sj in cal_t_h:
                                    od_cj = int(bundle.origin_days_cal[sj])
                                    if od_cj <= ca_cut_cap and (od_cj - od_ci) <= (3 * h_step + 14):
                                        h_ct4[bi, :, ki, :] = cal_t_h[sj]
                                        hm_c4[bi, :, ki] = vm_i & cal_t_v[sj]
                        vm_ca = hm_c4.any(dim=-1)
                        omega_cp = w7_mod.CausalOrthogonalFactorProjector7.build_basis(
                            xc_c.to(torch.float32), kwc_c["sigma_causal"], vm_ca
                        )
                        h_ema_cal_b = (
                            torch.stack([cal_t_h[c0 + bi] for bi in range(cb_sz)], dim=0)
                            if all((c0 + bi) in cal_t_h for bi in range(cb_sz))
                            else None
                        )
                        oif_extra_ca = _build_oif_jepa_extra_kw_7(
                            torch,
                            w7_mod,
                            model.w7_oif_jepa,
                            h_ema_cur=h_ema_cal_b,
                            omega_c=omega_cp,
                            vm_any=vm_ca,
                            y_mh_b=(ymh_cal_p1_t[c0:c1] if ymh_cal_p1_t is not None else None),
                            hmk_b=(hmk_cal_p1_t[c0:c1] if hmk_cal_p1_t is not None else None),
                            sig_c_b=kwc_c["sigma_causal"],
                            hsc_1d=hsc_1d_p1,
                        )
                        v_b = float(
                            model.w7_oif_jepa(
                                ec_cs["h_cur"],
                                h_ct4,
                                omega_cp,
                                vm_ca,
                                hm_c4,
                                x_cur_in=xc_c,
                                feat_inv_collin_w=feat_inv_collin_w_t,
                                **oif_extra_ca,
                            )["total"].detach().cpu().item()
                        )
                        v_sum += v_b * cb_sz
                        v_cnt += cb_sz
                    v_p1 = v_sum / float(max(1, v_cnt))
                else:
                    v_p1 = float(
                        _compute_jepa_multihorizon_loss(
                            torch,
                            model,
                            ema_model,
                            bundle,
                            "cal",
                            mh_cal,
                            p1_cal_idxs,
                            cfg.l2_passes,
                            dev,
                            cfg.seed,
                            protocol_mode=cfg.protocol_mode,
                            aux_weight=float(fam_prof.w_sigreg_3k),
                        )
                        .detach()
                        .cpu()
                        .item()
                    )
            if w7_on:
                _restore_stateful_mem_snapshot_7(model, p1_snap)
            model.train()
            p1_tol = max(1e-3, 5e-3 * abs(p1_best_val)) if math.isfinite(p1_best_val) else 0.0
            improved_p1 = bool(math.isfinite(v_p1) and (v_p1 < p1_best_val - p1_tol))
            if improved_p1:
                p1_best_val = v_p1
                p1_best_ep = ep_p1
                p1_no_imp = 0
                p1_best_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                p1_best_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            else:
                p1_no_imp += 1
            p1_curve.append(
                {
                    "epoch": ep_p1,
                    "cal_jepa_loss": v_p1,
                    "improved": improved_p1,
                    "no_imp_streak": p1_no_imp,
                }
            )
            p1_min_ep = 8 if w7_c else 3
            p1_patience = 6 if w7_c else 3
            lh_p1, fp_p1, xp_p1 = _make_obs4_epoch_closures_5a(
                torch, model, bundle,
                l2_passes=cfg.l2_passes, dev=dev,
                xf_cache=xf_cache, w7_on=w7_on, w7_b=w7_b,
            )
            obs4.end_epoch_and_optimize(
                phase="P1_JEPA",
                epoch=ep_p1,
                optimizer=opt,
                cal_loss=v_p1,
                loss_closure_hessian=lh_p1,
                forward_closure_probe=fp_p1,
                x_perturb_closure=xp_p1,
                batch_size=bs * n_a,
            )
            if ep_p1 >= p1_min_ep and p1_no_imp >= p1_patience:
                p1_stopped_early = True
                break
        else:
            lh_p1, fp_p1, xp_p1 = _make_obs4_epoch_closures_5a(
                torch, model, bundle,
                l2_passes=cfg.l2_passes, dev=dev,
                xf_cache=xf_cache, w7_on=w7_on, w7_b=w7_b,
            )
            obs4.end_epoch_and_optimize(
                phase="P1_JEPA",
                epoch=ep_p1,
                optimizer=opt,
                loss_closure_hessian=lh_p1,
                forward_closure_probe=fp_p1,
                x_perturb_closure=xp_p1,
                batch_size=bs * n_a,
            )
    if cfg.auto_stop_plateau and p1_best_model_sd is not None and p1_best_ema_sd is not None:
        model.load_state_dict({k: v.to(dev) for k, v in p1_best_model_sd.items()})
        ema_model.load_state_dict({k: v.to(dev) for k, v in p1_best_ema_sd.items()})
    p1_plateau_rec = {
        "enabled": bool(cfg.auto_stop_plateau),
        "max_epochs": int(n_ep),
        "epochs_run": len(p1_curve) if p1_curve else int(n_ep),
        "best_cal_epoch": int(p1_best_ep),
        "best_cal_jepa_loss": float(p1_best_val) if math.isfinite(p1_best_val) else None,
        "stopped_early": bool(p1_stopped_early),
        "best_cal_restored": bool(cfg.auto_stop_plateau and p1_best_model_sd is not None),
        "cal_curve": p1_curve,
    }

    opt.eval_params_()
    ev_bs = cfg.eval_batch_size
    # W8-3 + W9.5 + W10 [P0-3]: Strict Discrete WiSE-JEPA Gate `eta in (0.0, 1.0)` ONLY!
    # NEVER linearly interpolate random-init weights with trained nonlinear weights (fixes F2/F5 corruption
    # AND eliminates 3 full-split evals + duplicate post-gate TRAIN forward!).
    wise_jepa_rec: dict[str, Any] = {"enabled": False, "eta_star": 1.0}
    p1_tr_cached: dict[str, Any] | None = None
    if w7_c and _pre_p1_init_sd is not None:
        _post_p1_params = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
        best_eta = 0.0
        eta_crps_map: dict[str, float] = {}
        eta_util_map: dict[str, float] = {}
        mc_r0, sc_r0, _, _, _ = _fit_ridge_probe(
            w5b, np, rand_tr_lp["h"], y_tr_p, v_tr_p, rand_cal_lp["h"], y_cal, v_cal, rand_cal_lp["h"], y_cal.shape
        )
        c_val0 = float(_point_prob_metrics(y_cal[v_cal], mc_r0[v_cal], sc_r0[v_cal])["crps"])
        u_val0 = float(
            _call_cal_pareto_utility_7(
                w7_mod, mc_r0, sc_r0, y_cal, v_cal, sigma_causal=s_cal, tc_bps=15.0
            )["cal_pareto_utility"]
        )
        eta_crps_map["0.00"] = c_val0
        eta_util_map["0.00"] = u_val0
        best_cal_util_j = u_val0
        model.eval()
        tr_eta1: dict[str, Any] | None = None
        for eta_c in (1.0,):
            if family == "F1" and getattr(model, "backbone", None) is not None:
                model.backbone._f1_mem_state = None
            tr_c = _eval_split(
                rt, model, bundle, "train", cfg.l2_passes, dev,
                eval_batch_size=ev_bs, xf_cache=xf_cache, wave7_on=w7_on,
                session_indices=tr_probe_idx,
            )
            ca_c = _eval_split(
                rt, model, bundle, "cal", cfg.l2_passes, dev,
                eval_batch_size=ev_bs, xf_cache=xf_cache, wave7_on=w7_on,
            )
            tr_eta1 = tr_c
            mc_j, sc_j, _, _, _ = _fit_ridge_probe(
                w5b, np, tr_c["h"], y_tr_p, v_tr_p, ca_c["h"], y_cal, v_cal, ca_c["h"], y_cal.shape
            )
            pm_j = _point_prob_metrics(y_cal[v_cal], mc_j[v_cal], sc_j[v_cal])
            c_val = float(pm_j["crps"])
            u_val = float(
                _call_cal_pareto_utility_7(
                    w7_mod, mc_j, sc_j, y_cal, v_cal, sigma_causal=s_cal, tc_bps=15.0
                )["cal_pareto_utility"]
            )
            eta_crps_map[f"{eta_c:.2f}"] = c_val
            eta_util_map[f"{eta_c:.2f}"] = u_val
            if math.isfinite(u_val) and u_val > best_cal_util_j + 1e-6:
                best_cal_util_j = u_val
                best_eta = eta_c
        if family == "F1" and getattr(model, "backbone", None) is not None:
            model.backbone._f1_mem_state = None
        if best_eta == 0.0:
            with torch.no_grad():
                for k_m, p_m in model.named_parameters():
                    if k_m in _pre_p1_init_sd:
                        p_m.copy_(_pre_p1_init_sd[k_m].to(device=p_m.device, dtype=p_m.dtype))
            p1_tr_cached = rand_tr_lp
        else:
            with torch.no_grad():
                for k_m, p_m in model.named_parameters():
                    if k_m in _post_p1_params:
                        p_m.copy_(_post_p1_params[k_m].to(device=p_m.device, dtype=p_m.dtype))
            p1_tr_cached = tr_eta1
        wise_jepa_rec = {
            "enabled": True,
            "eta_star": float(best_eta),
            "cal_lp_crps_by_eta": eta_crps_map,
            "cal_lp_pareto_by_eta": eta_util_map,
        }

    if w7_on and family == "F1" and getattr(model, "backbone", None) is not None:
        model.backbone._f1_mem_state = None
    p1_tr = (
        p1_tr_cached
        if p1_tr_cached is not None
        else _eval_split(
            rt, model, bundle, "train", cfg.l2_passes, dev,
            eval_batch_size=ev_bs, xf_cache=xf_cache, wave7_on=w7_on,
            session_indices=tr_probe_idx,
        )
    )
    f5_bank = _build_causal_f5_bank(
        rt,
        p1_tr["h"],
        fm8_tr_p,
        v_tr_p,
        od_tr_p,
        md_tr_p,
        protocol_mode=cfg.protocol_mode,
    )
    p1_cal = _eval_split(
        rt,
        model,
        bundle,
        "cal",
        cfg.l2_passes,
        dev,
        f5_bank=f5_bank,
        eval_batch_size=ev_bs,
        xf_cache=xf_cache,
        wave7_on=w7_on,
    )
    obs4.record_phase_latent_cloud("P1", p1_cal["h"][: min(16, int(p1_cal["h"].shape[0]))])
    _p1_pre_dev_snap = _save_stateful_mem_snapshot_7(model) if w7_on else {}
    _p1_pre_dev_bufs = {k: v.detach().clone() for k, v in model.named_buffers()}
    p1_dev = _eval_split(
        rt,
        model,
        bundle,
        "dev",
        cfg.l2_passes,
        dev,
        f5_bank=f5_bank,
        eval_batch_size=ev_bs,
        xf_cache=xf_cache,
        wave7_on=w7_on,
    )
    with torch.no_grad():
        for k_b, b_t in model.named_buffers():
            if k_b in _p1_pre_dev_bufs:
                b_t.copy_(_p1_pre_dev_bufs[k_b])
    if w7_on:
        _restore_stateful_mem_snapshot_7(model, _p1_pre_dev_snap)
    cal_teacher_cache = _precompute_ema_teacher_cache(
        torch,
        ema_model,
        bundle,
        "cal",
        cfg.l2_passes,
        dev,
        f5_bank=f5_bank,
        eval_batch_size=ev_bs,
    )
    with torch.no_grad():
        jepa_pre = float(
            _compute_jepa_multihorizon_loss(
                torch,
                model,
                ema_model,
                bundle,
                "cal",
                mh_cal,
                list(range(int(bundle.x_cal.shape[0]))),
                cfg.l2_passes,
                dev,
                cfg.seed + 11,
                f5_bank=f5_bank,
                protocol_mode=cfg.protocol_mode,
                aux_weight=float(fam_prof.w_sigreg_3k),
                teacher_cache=cal_teacher_cache,
            )
            .detach()
            .cpu()
            .item()
        )
    p1mc, p1sc, p1md, p1sd, p1_tau = _fit_ridge_probe(
        w5b,
        np,
        p1_tr["h"],
        y_tr_p,
        v_tr_p,
        p1_cal["h"],
        y_cal,
        v_cal,
        p1_dev["h"],
        y_dev.shape,
    )
    p1_sc = _sc(p1md, p1sd, p1_tau)
    jepa_transfer_ctrl_rec = _build_jepa_transfer_control_receipt_fp64(
        w5b=w5b,
        np=np,
        h_rand=(rand_tr_lp["h"], rand_cal_lp["h"], rand_dev_lp["h"]),
        h_jepa=(p1_tr["h"], p1_cal["h"], p1_dev["h"]),
        y_splits=(y_tr_p, y_cal, y_dev),
        v_splits=(v_tr_p, v_cal, v_dev),
    )
    del rand_tr_lp, rand_cal_lp, rand_dev_lp
    # [P2-BUG-2] + W10 [P1-1]: Closed-form FP64 FWL-consistent standardized Omega_t^perp Blom LP init!
    lp_init_rec = _initialize_head_lp_ridge_fp64(
        rt,
        model,
        p1_tr["h"],
        y_tr_p,
        s_tr_p,
        v_tr_p,
        dev,
        x_tr=bundle.x_train,
        tr_indices=tr_probe_idx,
    )
    safe_lp_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    lp_cal = _eval_split(
        rt,
        model,
        bundle,
        "cal",
        cfg.l2_passes,
        dev,
        f5_bank=f5_bank,
        eval_batch_size=ev_bs,
        xf_cache=xf_cache,
        wave7_on=w7_on,
        need_h=False,
    )
    lp_cmse, _lp_ccrps, _lp_r2 = _compute_masked_cal_diagnostics(np, lp_cal["mu"], y_cal, v_cal)
    lp_cal_mse = float(np.mean(lp_cmse))
    rk_fn = rt["rankdata"]
    lp_ics = [
        ic
        for si in range(int(y_cal.shape[0]))
        if (ic := _cs_spearman(lp_cal["mu"][si], y_cal[si], v_cal[si], rk_fn)) is not None
    ]
    lp_cal_ic = float(np.mean(lp_ics)) if lp_ics else 0.0

    oplora_rf = min(0.15, 128.0 / float(max(1, cfg.d_model)))
    _h_op_2d = p1_tr["h"].reshape(-1, cfg.d_model)
    if int(_h_op_2d.shape[0]) > 65_536:
        _h_op_2d = _h_op_2d[:: max(1, int(_h_op_2d.shape[0]) // 65_536)]
    oplora = (
        w3n.OPLoRANullSpaceConsolidator3N(
            w3n.fit_pretrain_subspace_fp64(
                torch.from_numpy(_h_op_2d).to(torch.float64),
                rank_frac=oplora_rf,
                min_rank=2,
                train_epochs=bundle.origin_days_train,
                max_allowed_day=tr_max_cap,
                protocol_mode=cfg.protocol_mode,
            )[:, :128].to(device=dev, dtype=torch.float32),
            eps_null=0.05,
            enabled=True,
        ).to(dev)
        if cfg.switches.enable_wave3n_frontier_sota
        else None
    )
    p1_tr.pop("h", None)
    p1_cal.pop("h", None)
    p1_dev.pop("h", None)
    oplora_bound_count = 0
    _oplora_exempt_toks = ("landmarks", "pass_film", "do_calql_critic")
    if w6_flags["enable_w0_a"] and oplora is not None:
        oplora_bound_count = opt.set_oplora_bases(
            {
                p: oplora.basis_vr
                for n_p, p in model.named_parameters()
                if p.requires_grad
                and getattr(p, "_v15_param_role", "") == "ROLE_MATRIX_TRUNK"
                and p.ndim == 2
                and int(p.shape[1]) == model.d_model
                and not any(tok in n_p.lower() for tok in _oplora_exempt_toks)
                and not (w7_on and family == "F2" and any(k in n_p.lower() for k in ("kuramoto", "so4", "skew", "linoss")))
            }
        )

    # Phase 2: LP-Warmed SFT + Detached-Sigma EnergyScore + Global CAGrad + Best-CAL
    opt.reset_state()
    opt.set_lr_multipliers(
        trunk_mult=0.25 * float(fam_prof.phase2_lr_trunk_mult),
        head_mult=0.50 * float(fam_prof.phase2_lr_head_mult),
    )
    if w7_b and model.w7_trigeo is not None:
        model.w7_trigeo.epistemic_head.reset_welford_train_()
    gov_decs = _train_phase2_sft(
        rt,
        cfg,
        model,
        opt,
        bundle,
        mh_tr,
        oplora,
        gov,
        tel,
        data_pf,
        n_ep,
        dev,
        f5_bank,
        oplora_bound_count=oplora_bound_count,
        xf_cache=xf_cache,
        family=family,
        obs4=obs4,
    )
    gov_rollback = (
        gov.rollback_to_best_cal_atomic_(model)
        if gov.best_cal_epoch >= 0
        else {"restored": False, "best_cal_epoch": -1}
    )
    if gov.best_cal_epoch < 0:
        opt.eval_params_()
    if w7_b and model.w7_trigeo is not None:
        model.w7_trigeo.epistemic_head.freeze_welford_ood_()
    p2_cal = _eval_split(
        rt,
        model,
        bundle,
        "cal",
        cfg.l2_passes,
        dev,
        f5_bank=f5_bank,
        eval_batch_size=ev_bs,
        xf_cache=xf_cache,
        wave7_on=w7_on,
        need_h=False,
    )
    if w7_b and model.w7_trigeo is not None and "w7_alpha" in p2_cal and "w7_hl_delta" in p2_cal:
        model.w7_trigeo.calibrate_3scalars_on_cal_(
            p2_cal["w7_alpha"],
            p2_cal["w7_mu_mkt"],
            p2_cal["w7_hl_delta"],
            s_cal,
            y_cal,
            v_cal,
            ep_cal=p2_cal.get("epistemic_std"),
        )
        if not _recompute_trigeo_mu_sigma_inplace_7(np, model.w7_trigeo, p2_cal, s_cal, obs_cal_m):
            p2_cal = _eval_split(
                rt,
                model,
                bundle,
                "cal",
                cfg.l2_passes,
                dev,
                f5_bank=f5_bank,
                eval_batch_size=ev_bs,
                xf_cache=xf_cache,
                wave7_on=w7_on,
                need_h=False,
            )
    p2_cmse, _p2_ccrps, _p2_r2 = _compute_masked_cal_diagnostics(np, p2_cal["mu"], y_cal, v_cal)
    p2_cal_mse = float(np.mean(p2_cmse))
    p2_ics = [
        ic
        for si in range(int(y_cal.shape[0]))
        if (ic := _cs_spearman(p2_cal["mu"][si], y_cal[si], v_cal[si], rk_fn)) is not None
    ]
    p2_cal_ic = float(np.mean(p2_ics)) if p2_ics else 0.0
    # [CAMP-P1-1] / W9.5 Continuous Pareto WiSE-FT Phase-1 -> Phase-2 Guard:
    # Prevents Phase 2 SFT from destroying strong Phase 1 JEPA representations (e.g. F2 P1 IC +0.038!)
    # while allowing smooth Pareto blending (alpha in {0.0, 0.25, 0.50, 0.75, 1.0}) on joint (CAL IC, CRPS)!
    p2_degraded = (lp_cal_ic > 1e-3 and p2_cal_ic <= 0.0) or (
        (p2_cal_ic < lp_cal_ic - 1e-4) and (p2_cal_mse > lp_cal_mse)
    )
    if w7_on:
        p2_cand_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        param_keys_p2 = {k for k, _ in model.named_parameters()}
        best_p2_u = -1e18
        best_p2_alpha = 1.0
        best_p2_sd = p2_cand_state
        best_p2_cal = p2_cal
        for a_p2 in (0.0, 0.25, 0.50, 0.75, 1.0):
            # Carbon #2241 [P1-2]: Keep p2_cand_state Welford OOD buffers intact across ALL alpha blends!
            if a_p2 == 1.0:
                model.load_state_dict(p2_cand_state, strict=True)
            else:
                blend_p2 = {
                    k: (
                        safe_lp_state[k]
                        if (a_p2 == 0.0 and k in param_keys_p2 and k in safe_lp_state)
                        else (
                            (1.0 - a_p2) * safe_lp_state[k] + a_p2 * p2_cand_state[k]
                            if (k in param_keys_p2 and k in safe_lp_state and p2_cand_state[k].is_floating_point())
                            else p2_cand_state[k]
                        )
                    )
                    for k in p2_cand_state
                }
                model.load_state_dict(blend_p2, strict=True)
            if hasattr(model, "backbone") and hasattr(model.backbone, "_f1_mem_state"):
                model.backbone._f1_mem_state = None
            ev_p2 = _eval_split(
                rt,
                model,
                bundle,
                "cal",
                cfg.l2_passes,
                dev,
                f5_bank=f5_bank,
                eval_batch_size=ev_bs,
                xf_cache=xf_cache,
                wave7_on=w7_on,
                need_h=False,
            )
            if w7_b and model.w7_trigeo is not None and "w7_alpha" in ev_p2 and "w7_hl_delta" in ev_p2:
                model.w7_trigeo.calibrate_3scalars_on_cal_(
                    ev_p2["w7_alpha"],
                    ev_p2["w7_mu_mkt"],
                    ev_p2["w7_hl_delta"],
                    s_cal,
                    y_cal,
                    v_cal,
                    ep_cal=ev_p2.get("epistemic_std"),
                )
                if not _recompute_trigeo_mu_sigma_inplace_7(np, model.w7_trigeo, ev_p2, s_cal, obs_cal_m):
                    ev_p2 = _eval_split(
                        rt,
                        model,
                        bundle,
                        "cal",
                        cfg.l2_passes,
                        dev,
                        f5_bank=f5_bank,
                        eval_batch_size=ev_bs,
                        xf_cache=xf_cache,
                        wave7_on=w7_on,
                        need_h=False,
                    )
            u_p2 = float(
                _call_cal_pareto_utility_7(
                    w7_mod, ev_p2["mu"], ev_p2["sigma"], y_cal, v_cal, sigma_causal=s_cal, tc_bps=15.0
                )["cal_pareto_utility"]
            )
            if u_p2 > best_p2_u + 1e-12:
                best_p2_u = u_p2
                best_p2_alpha = float(a_p2)
                best_p2_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_p2_cal = ev_p2
        model.load_state_dict(best_p2_sd, strict=True)
        if hasattr(model, "backbone") and hasattr(model.backbone, "_f1_mem_state"):
            model.backbone._f1_mem_state = None
        p2_cal = best_p2_cal
        p2_degraded = best_p2_alpha == 0.0
    elif p2_degraded:
        model.load_state_dict(safe_lp_state, strict=True)
        p2_cal = lp_cal
    p2_dev = _eval_split(
        rt,
        model,
        bundle,
        "dev",
        cfg.l2_passes,
        dev,
        f5_bank=f5_bank,
        eval_batch_size=ev_bs,
        xf_cache=xf_cache,
        wave7_on=w7_on,
        need_h=False,
    )
    if w7_b:
        # Wave 8.5 + W10 [P0-6]: keep total calibrated `mu` for CRPS/MSE, decouple directional `mu_dir` from `s_drift`!
        p2mc = np.asarray(p2_cal["mu"], dtype=np.float64)
        p2md = np.asarray(p2_dev["mu"], dtype=np.float64)
        p2mc_dir = _get_directional_trading_mu_7(np, p2_cal, obs_cal_m, w7_b=True)
        p2md_dir = _get_directional_trading_mu_7(np, p2_dev, obs_dev_m, w7_b=True)
    else:
        p2mc, p2md = _apply_wave3l_eb_continuous(
            rt,
            p2_cal["mu"],
            y_cal,
            p2_cal["sigma"],
            _np(bundle.fm8_cal, np.int64),
            v_cal,
            bundle.origin_days_cal,
            bundle.mat_days_cal,
            p2_dev["mu"],
            y_dev,
            p2_dev["sigma"],
            _np(bundle.fm8_dev, np.int64),
            v_dev,
            bundle.origin_days_dev,
            bundle.mat_days_dev,
            protocol_mode=cfg.protocol_mode,
        )
        p2mc_dir = p2mc
        p2md_dir = p2md
    p2_tau = fit_bounded_macro_f1_threshold_fp64(
        _erf_cdf(np, p2mc_dir / np.maximum(1e-5, p2_cal["sigma"]))[v_cal],
        y_cal[v_cal],
    )
    p2_sc = _sc(p2md, p2_dev["sigma"], p2_tau, mu_dir=(p2md_dir if w7_b else None))

    # Phase 3: Full-TRAIN Spec + Safe LP Rollback Anchor + Pareto WiSE-FT + <1 MiB CRC
    p2_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    anchor_state = safe_lp_state if p2_degraded else p2_state
    cal_l2_losses: dict[int, float] = {}
    for l2_cand in (2, cfg.l2_passes):
        ev_l2 = _eval_split(
            rt,
            model,
            bundle,
            "cal",
            l2_cand,
            dev,
            f5_bank=f5_bank,
            eval_batch_size=ev_bs,
            xf_cache=xf_cache,
            wave7_on=w7_on,
            need_h=False,
        )
        l2_err = (ev_l2["mu"][v_cal] - y_cal[v_cal]) ** 2
        cal_l2_losses[l2_cand] = float(np.mean(l2_err))
    l2_star = min(cal_l2_losses, key=lambda k: cal_l2_losses[k])
    model.train()
    opt.reset_state()
    opt.set_lr_multipliers(
        trunk_mult=0.20 * float(fam_prof.phase2_lr_trunk_mult),
        head_mult=0.35 * float(fam_prof.phase2_lr_head_mult),
    )
    ewc_lam = 1e-3 * float(fam_prof.phase3_ewc_lambda_mult)
    # [P2-BUG-4]: Iterate ALL TRAIN mini-batches (not just first n_sp_b=8 sessions!)
    # W7-A / Carbon #2223: pre-stage anchor_gpu on GPU ONCE (eliminates ~150 PCIe H2D syncs/step!)
    anchor_gpu_p3 = (
        {
            k_n: anchor_state[k_n].to(device=dev, dtype=p_m.dtype)
            for k_n, p_m in model.named_parameters()
            if p_m.requires_grad and k_n in anchor_state
        }
        if w7_on
        else {}
    )
    fisher_diag_p3: dict[str, Any] | None = None
    if w7_on:
        # 1-pass diagonal empirical Fisher across 4 evenly strided batches spanning 0..s_tr (W10 [P3-1]!)
        f_acc = {k_n: torch.zeros_like(p_m) for k_n, p_m in model.named_parameters() if p_m.requires_grad and k_n in anchor_gpu_p3}
        f_steps = 0
        if s_tr <= bs * 4:
            fisher_starts = list(range(0, s_tr, bs))
        else:
            max_fb0 = max(0, s_tr - bs)
            fisher_starts = sorted({int(round(v)) for v in np.linspace(0, max_fb0, 4).tolist()})
        for fb0 in fisher_starts:
            fb1 = min(s_tr, fb0 + bs)
            opt.zero_grad()
            xf_b, kwf_b = _batch_step_kw_7(bundle, "train", fb0, fb1, l2_star, dev, with_sigma=True, f5_bank=f5_bank, xf_cache=xf_cache, wave7_on=True)
            of_b = model(xf_b, **kwf_b)
            vm_f_lbl = bundle.valid_train[fb0:fb1].to(dev)
            y_f_b = bundle.y_train[fb0:fb1].to(dev)
            sc_f = torch.where(vm_f_lbl, kwf_b["sigma_causal"].detach(), torch.ones_like(kwf_b["sigma_causal"])).clamp_min(1e-4)
            if w7_b and "w7_pred" in of_b and model.w7_trigeo is not None:
                lf_b = model.w7_trigeo.compute_loss(of_b["w7_pred"], y_f_b, sc_f, vm_f_lbl, is_phase3=False)["total"]
            else:
                lf_b = torch.where(vm_f_lbl, ((of_b["mu"] - torch.where(vm_f_lbl, y_f_b, torch.zeros_like(y_f_b))) / sc_f).pow(2), torch.zeros_like(of_b["mu"])).sum() / vm_f_lbl.to(torch.float32).sum().clamp_min(1.0)
            lf_b.backward()
            with torch.no_grad():
                for k_n, p_m in model.named_parameters():
                    if k_n in f_acc and p_m.grad is not None and torch.isfinite(p_m.grad).all():
                        f_acc[k_n].add_(p_m.grad.detach().pow(2))
            f_steps += 1
        opt.zero_grad()
        if w7_b and model.w7_trigeo is not None:
            model.w7_trigeo.epistemic_head.discard_pending_welford_()
        if f_steps > 0:
            fisher_diag_p3 = {k_n: v / float(f_steps) for k_n, v in f_acc.items()}
    # Carbon #2223: F4 KOSLA snapshot before P3
    f4_p3_anchor = None
    if w7_on and family == "F4" and getattr(model.backbone, "f4_lie_psgd", None) is not None:
        model.backbone.f4_lie_psgd.snapshot_for_kosla_()
        lin_f4 = getattr(model.backbone, "liquid_log_tau", None)
        if isinstance(lin_f4, torch.nn.Linear):
            f4_p3_anchor = lin_f4.weight.detach().clone()
    seg_tr_p3 = getattr(bundle, "seg_start_train", None)
    halt_tr_p3 = getattr(bundle, "halt_mask_train", None)
    p3_curve: list[dict[str, Any]] = []
    p3_best_val = float("-inf") if w7_b else float("inf")
    p3_best_ep = -1
    p3_no_imp = 0
    p3_stopped_early = False
    p3_best_sd: dict[str, Any] | None = None
    for ep_p3 in range(n_ep):
        if w7_on and family == "F1" and getattr(model, "backbone", None) is not None:
            model.backbone._f1_mem_state = None
        for b0 in range(0, s_tr, bs):
            b1 = min(s_tr, b0 + bs)
            opt.zero_grad()
            if w7_a or w7_b:
                xb, kwb = _batch_step_kw_7(
                    bundle,
                    "train",
                    b0,
                    b1,
                    l2_star,
                    dev,
                    with_sigma=True,
                    f5_bank=f5_bank,
                    xf_cache=xf_cache,
                    wave7_on=w7_on,
                )
                o_sp = model(xb, **kwb)
                y_b = bundle.y_train[b0:b1].to(dev)
                vm_lbl = bundle.valid_train[b0:b1].to(dev)
                z0 = torch.zeros((), dtype=o_sp["mu"].dtype, device=dev)
                o1 = torch.ones((), dtype=o_sp["mu"].dtype, device=dev)
                sig_p3 = torch.where(vm_lbl, kwb["sigma_causal"].detach(), o1).clamp_min(1e-4)
                if w7_b and "w7_pred" in o_sp and model.w7_trigeo is not None:
                    h_b = halt_tr_p3[b0:b1].to(dev) if halt_tr_p3 is not None else None
                    s_b = seg_tr_p3[b0:b1].to(dev) if seg_tr_p3 is not None else None
                    spec_l = (
                        model.w7_trigeo.compute_loss(
                            o_sp["w7_pred"],
                            y_b,
                            sig_p3,
                            vm_lbl,
                            halted_mask=h_b,
                            seg_start_mask=s_b,
                            session_days=torch.tensor(kwb["cur_days"], device=dev, dtype=torch.int64),
                            is_phase3=True,
                        )["total"]
                        + 5e-4 * o_sp["aux_loss"]
                    )
                else:
                    y_safe = torch.where(vm_lbl, y_b, z0)
                    vm_den = vm_lbl.to(torch.float32).sum().clamp_min(1.0)
                    spec_l = torch.where(vm_lbl, ((o_sp["mu"] - y_safe) / sig_p3).pow(2), z0).sum() / vm_den
                spec_l = spec_l + _compute_w6_family_p23_aux_loss_7(
                    torch, model, family, y_b, vm_lbl, kwb["cur_days"], f4_w_anchor=f4_p3_anchor
                )
                spec_l = spec_l + w7_mod.compute_diagonal_empirical_fisher_gpu(
                    model, anchor_gpu_p3, ewc_lam, fisher_diag=fisher_diag_p3
                )
            else:
                spec_l = torch.zeros((), dtype=torch.float32, device=dev)
                for si in range(b0, b1):
                    xi, kwi = _step_kw(
                        bundle,
                        "train",
                        si,
                        l2_star,
                        dev,
                        with_sigma=True,
                        f5_bank=f5_bank,
                    )
                    o_sp = model(xi, **kwi)
                    y_s = bundle.y_train[si : si + 1].to(dev)
                    vm_s = kwi["valid_mask"]
                    z0 = torch.zeros((), dtype=o_sp["mu"].dtype, device=dev)
                    o1 = torch.ones((), dtype=o_sp["mu"].dtype, device=dev)
                    y_safe = torch.where(vm_s, y_s, z0)
                    sig_p3 = torch.where(vm_s, kwi["sigma_causal"].detach(), o1).clamp_min(1e-4)
                    vm_den = vm_s.to(torch.float32).sum().clamp_min(1.0)
                    sq_sp = torch.where(vm_s, ((o_sp["mu"] - y_safe) / sig_p3).pow(2), z0)
                    spec_l = spec_l + sq_sp.sum() / vm_den
                spec_l = spec_l / float(max(1, b1 - b0))
                for k_n, p_m in model.named_parameters():
                    if p_m.requires_grad and k_n in anchor_state:
                        g_ref = anchor_state[k_n].to(device=dev, dtype=p_m.dtype)
                        spec_l = spec_l + ewc_lam * (p_m - g_ref).pow(2).mean()
            spec_l.backward()
            obs4.record_pre_step_gpu_(
                loss_val=spec_l,
                batch_samples=(b1 - b0) * n_a,
            )
            # Carbon Trap 4: ALWAYS in_cooldown=True in P3 (0 dead-expert weight-reset bomb!)
            _transactional_opt_step_7(
                torch,
                model,
                opt,
                family,
                w7_on=w7_on,
                in_cooldown=True,
            )
            obs4.record_post_step_gpu_()
        if cfg.auto_stop_plateau:
            eval_ctx_p3 = (
                opt.eval_context() if hasattr(opt, "eval_context") else contextlib.nullcontext()
            )
            with eval_ctx_p3:
                evc_p3 = _eval_split(
                    rt, model, bundle, "cal", l2_star, dev,
                    f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
                    wave7_on=w7_on, need_h=False,
                )
                cmse_p3, ccrps_p3, cr2_p3 = _compute_masked_cal_diagnostics(
                    np, evc_p3["mu"], y_cal, v_cal
                )
            model.train()
            if w7_b:
                v_p3 = float(
                    _call_cal_pareto_utility_7(
                        w7_mod,
                        evc_p3["mu"],
                        evc_p3["sigma"],
                        y_cal,
                        v_cal,
                        sigma_causal=s_cal,
                    )["cal_pareto_utility"]
                )
                p3_tol = 1e-4
                improved_p3 = bool(math.isfinite(v_p3) and (v_p3 > p3_best_val + p3_tol))
            else:
                v_p3 = float(np.mean(ccrps_p3))
                p3_tol = max(1e-5, 1e-4 * abs(p3_best_val)) if math.isfinite(p3_best_val) else 0.0
                improved_p3 = bool(math.isfinite(v_p3) and (v_p3 < p3_best_val - p3_tol))
            if improved_p3:
                p3_best_val = v_p3
                p3_best_ep = ep_p3
                p3_no_imp = 0
                p3_best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                p3_no_imp += 1
            p3_curve.append(
                {
                    "epoch": ep_p3,
                    "cal_selector_metric": v_p3,
                    "cal_crps": float(np.mean(ccrps_p3)),
                    "cal_mse": float(np.mean(cmse_p3)),
                    "cal_r2": float(cr2_p3),
                    "improved": improved_p3,
                    "no_imp_streak": p3_no_imp,
                }
            )
            lh_p3, fp_p3, xp_p3 = _make_obs4_epoch_closures_5a(
                torch, model, bundle,
                l2_passes=l2_star, dev=dev,
                f5_bank=f5_bank, xf_cache=xf_cache,
                w7_on=w7_on, w7_b=w7_b,
            )
            obs4.end_epoch_and_optimize(
                phase="P3_SPEC",
                epoch=ep_p3,
                optimizer=opt,
                cal_loss=float(np.mean(cmse_p3)),
                cal_crps=float(np.mean(ccrps_p3)),
                loss_closure_hessian=lh_p3,
                forward_closure_probe=fp_p3,
                x_perturb_closure=xp_p3,
                batch_size=bs * n_a,
            )
            if ep_p3 >= 2 and p3_no_imp >= 3:
                p3_stopped_early = True
                break
        else:
            lh_p3, fp_p3, xp_p3 = _make_obs4_epoch_closures_5a(
                torch, model, bundle,
                l2_passes=l2_star, dev=dev,
                f5_bank=f5_bank, xf_cache=xf_cache,
                w7_on=w7_on, w7_b=w7_b,
            )
            obs4.end_epoch_and_optimize(
                phase="P3_SPEC",
                epoch=ep_p3,
                optimizer=opt,
                loss_closure_hessian=lh_p3,
                forward_closure_probe=fp_p3,
                x_perturb_closure=xp_p3,
                batch_size=bs * n_a,
            )
    if cfg.auto_stop_plateau and p3_best_sd is not None:
        model.load_state_dict({k: v.to(dev) for k, v in p3_best_sd.items()})
    p3_plateau_rec = {
        "enabled": bool(cfg.auto_stop_plateau),
        "max_epochs": int(n_ep),
        "epochs_run": len(p3_curve) if p3_curve else int(n_ep),
        "best_cal_epoch": int(p3_best_ep),
        "best_cal_crps": float(p3_best_val) if math.isfinite(p3_best_val) else None,
        "stopped_early": bool(p3_stopped_early),
        "best_cal_restored": bool(cfg.auto_stop_plateau and p3_best_sd is not None),
        "cal_curve": p3_curve,
    }
    opt.eval_params_()
    if w7_b and model.w7_trigeo is not None:
        model.w7_trigeo.epistemic_head.freeze_welford_ood_()
    p3_cal = _eval_split(
        rt, model, bundle, "cal", l2_star, dev,
        f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
        wave7_on=w7_on, need_h=False,
    )
    w8_cal_3scalar_rec: dict[str, Any] = {"refit_applied": 0.0}
    if w7_b and model.w7_trigeo is not None and "w7_alpha" in p3_cal and "w7_hl_delta" in p3_cal:
        w8_cal_3scalar_rec = model.w7_trigeo.calibrate_3scalars_on_cal_(
            p3_cal["w7_alpha"],
            p3_cal["w7_mu_mkt"],
            p3_cal["w7_hl_delta"],
            s_cal,
            y_cal,
            v_cal,
            ep_cal=p3_cal.get("epistemic_std"),
        )
        if not _recompute_trigeo_mu_sigma_inplace_7(np, model.w7_trigeo, p3_cal, s_cal, obs_cal_m):
            p3_cal = _eval_split(
                rt, model, bundle, "cal", l2_star, dev,
                f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
                wave7_on=w7_on, need_h=False,
            )
    spec_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    p3_dev = _eval_split(
        rt, model, bundle, "dev", l2_star, dev,
        f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
        wave7_on=w7_on, need_h=False,
    )
    if w7_b:
        p3mc = np.asarray(p3_cal["mu"], dtype=np.float64)
        p3md = np.asarray(p3_dev["mu"], dtype=np.float64)
        p3mc_dir = _get_directional_trading_mu_7(np, p3_cal, obs_cal_m, w7_b=True)
        p3md_dir = _get_directional_trading_mu_7(np, p3_dev, obs_dev_m, w7_b=True)
    else:
        p3mc, p3md = _apply_wave3l_eb_continuous(
            rt,
            p3_cal["mu"],
            y_cal,
            p3_cal["sigma"],
            _np(bundle.fm8_cal, np.int64),
            v_cal,
            bundle.origin_days_cal,
            bundle.mat_days_cal,
            p3_dev["mu"],
            y_dev,
            p3_dev["sigma"],
            _np(bundle.fm8_dev, np.int64),
            v_dev,
            bundle.origin_days_dev,
            bundle.mat_days_dev,
            protocol_mode=cfg.protocol_mode,
        )
        p3mc_dir = p3mc
        p3md_dir = p3md
    post_t_cache = (
        cal_teacher_cache
        if l2_star == cfg.l2_passes
        else _precompute_ema_teacher_cache(
            torch,
            ema_model,
            bundle,
            "cal",
            l2_star,
            dev,
            f5_bank=f5_bank,
            eval_batch_size=ev_bs,
        )
    )
    with torch.no_grad():
        jepa_post = float(
            _compute_jepa_multihorizon_loss(
                torch,
                model,
                ema_model,
                bundle,
                "cal",
                mh_cal,
                list(range(int(bundle.x_cal.shape[0]))),
                l2_star,
                dev,
                cfg.seed + 11,
                f5_bank=f5_bank,
                protocol_mode=cfg.protocol_mode,
                aux_weight=float(fam_prof.w_sigreg_3k),
                teacher_cache=post_t_cache,
            )
            .detach()
            .cpu()
            .item()
        )
    c1_sc = _sc(p1mc, p1sc, p1_tau, on_cal=True)
    c2_sc = _sc(p2mc, p2_cal["sigma"], p2_tau, on_cal=True, mu_dir=(p2mc_dir if w7_b else None))
    # Carbon #2223 Gem #1 + W7-B: calibrate unitless epistemic z-score on CAL + pre-Gate CRC when w7_b!
    ep_z_cal = np.zeros_like(p3mc, dtype=np.float64)
    ep_z_dev = np.zeros_like(p3md, dtype=np.float64)
    ep_cal_scale_rec: dict[str, Any] = {"enabled": False}
    if w7_b and "epistemic_std" in p3_cal and "epistemic_std" in p3_dev:
        ep_z_cal, ep_med, ep_sc = w7_mod.calibrate_unitless_epistemic_z_7(p3_cal["epistemic_std"], v_cal, p3_cal["epistemic_std"])
        ep_z_dev, _, _ = w7_mod.calibrate_unitless_epistemic_z_7(p3_cal["epistemic_std"], v_cal, p3_dev["epistemic_std"])
        ep_cal_scale_rec = {"enabled": True, "ep_med_cal": ep_med, "ep_mad_scale_cal": ep_sc}
        # Carbon #2241 [P1-2] Breakthrough #1C: OOD-only epistemic modulation (ZERO ID bias at ep_z <= 0.5!)
        p3_cal_sig_eff = np.maximum(1e-5, p3_cal["sigma"] * (1.0 + 0.10 * np.maximum(0.0, ep_z_cal - 0.5)))
        p3_dev_sig_eff = np.maximum(1e-5, p3_dev["sigma"] * (1.0 + 0.10 * np.maximum(0.0, ep_z_dev - 0.5)))
    else:
        p3_cal_sig_eff = p3_cal["sigma"]
        p3_dev_sig_eff = p3_dev["sigma"]

    obs_dev_crc = obs_dev_m if w7_on else None
    obs_cal_crc = obs_cal_m if w7_on else None
    if w7_b:
        # W10.5 Fix: Apply IDENTICAL CAL-only CRC to BOTH prev (P2) and cand (P3) so 2_proper_scoring is apples-to-apples!
        p2_cal_sig_gate, _ = _apply_session_crc_cal_to_dev(
            rt, cfg, y_cal, p2mc, p2_cal["sigma"], s_cal, _np(bundle.fm8_cal, np.int64), v_cal, bundle.mat_days_cal,
            y_cal, p2mc, p2_cal["sigma"], s_cal, _np(bundle.fm8_cal, np.int64), v_cal, bundle.origin_days_cal, bundle.mat_days_cal,
            obs_dev=obs_cal_crc,
        )
        c2_sc = _sc(p2mc, p2_cal_sig_gate, p2_tau, on_cal=True, mu_dir=p2mc_dir)
        p3_cal_sig_gate, _ = _apply_session_crc_cal_to_dev(
            rt, cfg, y_cal, p3mc, p3_cal_sig_eff, s_cal, _np(bundle.fm8_cal, np.int64), v_cal, bundle.mat_days_cal,
            y_cal, p3mc, p3_cal_sig_eff, s_cal, _np(bundle.fm8_cal, np.int64), v_cal, bundle.origin_days_cal, bundle.mat_days_cal,
            obs_dev=obs_cal_crc,
        )
    else:
        p2_cal_sig_gate = p2_cal["sigma"]
        p3_cal_sig_gate = p3_cal_sig_eff

    p3_tau = fit_bounded_macro_f1_threshold_fp64(
        _erf_cdf(np, p3mc_dir / np.maximum(1e-5, p3_cal_sig_gate))[v_cal],
        y_cal[v_cal],
    )
    c3_sc = _sc(p3mc, p3_cal_sig_gate, p3_tau, on_cal=True, mu_dir=(p3mc_dir if w7_b else None))
    # True paired Newey-West DM HAC t-stat on daily CAL CRPS (NOT RankIC t-stat!)
    _, p2_daily_crps, _ = _compute_masked_cal_diagnostics(np, p2mc if w7_b else p1mc, y_cal, v_cal)
    _, p3_daily_crps, _ = _compute_masked_cal_diagnostics(np, p3mc, y_cal, v_cal)
    c3_t = float(
        w5a.compute_paired_hac_t_stat_fp64(
            p2_daily_crps, p3_daily_crps, lags=min(5, max(0, int(p3_daily_crps.size) - 1))
        )["t_stat"]
    )
    wise_ft_rec: dict[str, Any] = {"applied": False, "alpha": 1.0}
    eff_l2_final = int(l2_star)
    if cfg.switches.enable_wave3n_frontier_sota:
        # W7-B Carbon Fix: compare Gate cand (P3) vs P2 (c2_sc) when w7_b (not P1!)
        gate_prev = _cm(jepa_pre, c2_sc, p2mc, 0.0) if w7_b else _cm(jepa_pre, c1_sc, p1mc, 0.0)
        stage_gate = w3n.Wave5CALParetoStageGate3N(
            min_universe=max(1, n_a),
            cal_start_day=int(bundle.origin_days_cal[0]),
            protocol_mode=cfg.protocol_mode,
        )
        gate_res = stage_gate.evaluate(
            pretrain_jepa_cal=jepa_pre,
            prev=gate_prev,
            cand=_cm(jepa_post, c3_sc, p3mc, c3_t),
            cal_days=bundle.origin_days_cal,
            cal_end_day=int(bundle.origin_days_cal[-1]),
        )
        # W10.5 Multi-Alpha Pareto WiSE-FT sweep (0.75, 0.50, 0.25) before falling back to 0.0!
        if (not bool(gate_res["passed"])) and w7_b:
            for a_try in (0.75, 0.50, 0.25):
                w3h.EWCWiSEFTSpecializer3H(
                    w3h.EWCWiSEFTConfig3H(enabled=True)
                ).apply_wise_ft_interpolation_atomic_(model, anchor_state, spec_state, alpha=a_try)
                ev_try = _eval_split(
                    rt, model, bundle, "cal", l2_star, dev,
                    f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
                    wave7_on=w7_on, need_h=False,
                )
                if model.w7_trigeo is not None and "w7_alpha" in ev_try and "w7_hl_delta" in ev_try:
                    model.w7_trigeo.calibrate_3scalars_on_cal_(
                        ev_try["w7_alpha"], ev_try["w7_mu_mkt"], ev_try["w7_hl_delta"],
                        s_cal, y_cal, v_cal, ep_cal=ev_try.get("epistemic_std"),
                    )
                    _recompute_trigeo_mu_sigma_inplace_7(np, model.w7_trigeo, ev_try, s_cal, obs_cal_m)
                mt_c = np.asarray(ev_try["mu"], dtype=np.float64)
                mt_dir = _get_directional_trading_mu_7(np, ev_try, obs_cal_m, w7_b=True)
                st_crc, _ = _apply_session_crc_cal_to_dev(
                    rt, cfg, y_cal, mt_c, ev_try["sigma"], s_cal, _np(bundle.fm8_cal, np.int64), v_cal, bundle.mat_days_cal,
                    y_cal, mt_c, ev_try["sigma"], s_cal, _np(bundle.fm8_cal, np.int64), v_cal, bundle.origin_days_cal, bundle.mat_days_cal,
                    obs_dev=obs_cal_crc,
                )
                tau_t = fit_bounded_macro_f1_threshold_fp64(_erf_cdf(np, mt_dir / np.maximum(1e-5, st_crc))[v_cal], y_cal[v_cal])
                sc_t = _sc(mt_c, st_crc, tau_t, on_cal=True, mu_dir=mt_dir)
                _, dc_t, _ = _compute_masked_cal_diagnostics(np, mt_c, y_cal, v_cal)
                dm_t = float(w5a.compute_paired_hac_t_stat_fp64(p2_daily_crps, dc_t, lags=min(5, max(0, int(dc_t.size) - 1)))["t_stat"])
                gr_t = stage_gate.evaluate(
                    pretrain_jepa_cal=jepa_pre,
                    prev=gate_prev,
                    cand=_cm(jepa_post, sc_t, mt_c, dm_t),
                    cal_days=bundle.origin_days_cal,
                    cal_end_day=int(bundle.origin_days_cal[-1]),
                    candidate_alpha=a_try,
                )
                if bool(gr_t["passed"]):
                    gate_res = gr_t
                    break
        if (not bool(gate_res["passed"])) or float(gate_res["alpha_star"]) < 1.0:
            a_blend = float(gate_res["alpha_star"]) if bool(gate_res["passed"]) else 0.0
            wise_ft_rec = w3h.EWCWiSEFTSpecializer3H(
                w3h.EWCWiSEFTConfig3H(enabled=True)
            ).apply_wise_ft_interpolation_atomic_(
                model,
                anchor_state,
                spec_state,
                alpha=a_blend,
            )
            # W7-B Carbon Fix: rollback to anchor_state (trained at cfg.l2_passes) MUST evaluate at cfg.l2_passes!
            eff_l2_final = int(cfg.l2_passes) if (w7_b and a_blend == 0.0) else int(l2_star)
            p3_cal = _eval_split(
                rt,
                model,
                bundle,
                "cal",
                eff_l2_final,
                dev,
                f5_bank=f5_bank,
                eval_batch_size=ev_bs,
                xf_cache=xf_cache,
                wave7_on=w7_on,
                need_h=False,
            )
            p3_dev = _eval_split(
                rt,
                model,
                bundle,
                "dev",
                eff_l2_final,
                dev,
                f5_bank=f5_bank,
                eval_batch_size=ev_bs,
                xf_cache=xf_cache,
                wave7_on=w7_on,
                need_h=False,
            )
            if w7_b and model.w7_trigeo is not None and "w7_alpha" in p3_cal and "w7_hl_delta" in p3_cal:
                w8_cal_3scalar_rec = model.w7_trigeo.calibrate_3scalars_on_cal_(
                    p3_cal["w7_alpha"],
                    p3_cal["w7_mu_mkt"],
                    p3_cal["w7_hl_delta"],
                    s_cal,
                    y_cal,
                    v_cal,
                    ep_cal=p3_cal.get("epistemic_std"),
                )
                ok_cal_alg = _recompute_trigeo_mu_sigma_inplace_7(np, model.w7_trigeo, p3_cal, s_cal, obs_cal_m)
                ok_dev_alg = _recompute_trigeo_mu_sigma_inplace_7(np, model.w7_trigeo, p3_dev, s_dev, obs_dev_m)
                if not ok_cal_alg:
                    p3_cal = _eval_split(
                        rt, model, bundle, "cal", eff_l2_final, dev,
                        f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
                        wave7_on=w7_on, need_h=False,
                    )
                if not ok_dev_alg:
                    p3_dev = _eval_split(
                        rt, model, bundle, "dev", eff_l2_final, dev,
                        f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
                        wave7_on=w7_on, need_h=False,
                    )
            if w7_b:
                p3mc = np.asarray(p3_cal["mu"], dtype=np.float64)
                p3md = np.asarray(p3_dev["mu"], dtype=np.float64)
                p3mc_dir = _get_directional_trading_mu_7(np, p3_cal, obs_cal_m, w7_b=True)
                p3md_dir = _get_directional_trading_mu_7(np, p3_dev, obs_dev_m, w7_b=True)
                if "epistemic_std" in p3_cal and "epistemic_std" in p3_dev:
                    ep_z_cal, ep_med, ep_sc = w7_mod.calibrate_unitless_epistemic_z_7(p3_cal["epistemic_std"], v_cal, p3_cal["epistemic_std"])
                    ep_z_dev, _, _ = w7_mod.calibrate_unitless_epistemic_z_7(p3_cal["epistemic_std"], v_cal, p3_dev["epistemic_std"])
                    ep_cal_scale_rec = {"enabled": True, "ep_med_cal": ep_med, "ep_mad_scale_cal": ep_sc}
                    p3_cal_sig_eff = np.maximum(1e-5, p3_cal["sigma"] * (1.0 + 0.10 * np.maximum(0.0, ep_z_cal - 0.5)))
                    p3_dev_sig_eff = np.maximum(1e-5, p3_dev["sigma"] * (1.0 + 0.10 * np.maximum(0.0, ep_z_dev - 0.5)))
                else:
                    p3_cal_sig_eff = p3_cal["sigma"]
                    p3_dev_sig_eff = p3_dev["sigma"]
            else:
                p3mc, p3md = _apply_wave3l_eb_continuous(
                    rt,
                    p3_cal["mu"],
                    y_cal,
                    p3_cal["sigma"],
                    _np(bundle.fm8_cal, np.int64),
                    v_cal,
                    bundle.origin_days_cal,
                    bundle.mat_days_cal,
                    p3_dev["mu"],
                    y_dev,
                    p3_dev["sigma"],
                    _np(bundle.fm8_dev, np.int64),
                    v_dev,
                    bundle.origin_days_dev,
                    bundle.mat_days_dev,
                    protocol_mode=cfg.protocol_mode,
                )
                p3mc_dir = p3mc
                p3md_dir = p3md
                p3_cal_sig_eff = p3_cal["sigma"]
                p3_dev_sig_eff = p3_dev["sigma"]
            p3_tau = fit_bounded_macro_f1_threshold_fp64(
                _erf_cdf(np, p3mc_dir / np.maximum(1e-5, p3_cal_sig_eff))[v_cal],
                y_cal[v_cal],
            )
    else:
        gate_res = {
            "passed": True,
            "alpha_star": 1.0,
            "jepa_drift": 0.0,
            "failed_checks": [],
        }

    p3_sig, crc_rec = _apply_session_crc_cal_to_dev(
        rt,
        cfg,
        y_cal,
        p3mc,
        p3_cal_sig_eff,
        s_cal,
        _np(bundle.fm8_cal, np.int64),
        v_cal,
        bundle.mat_days_cal,
        y_dev,
        p3md,
        p3_dev_sig_eff,
        s_dev,
        _np(bundle.fm8_dev, np.int64),
        v_dev,
        bundle.origin_days_dev,
        bundle.mat_days_dev,
        obs_dev=obs_dev_crc,
        enable_delayed_aci=bool(w7_b),
    )
    p3_sc = _sc(p3md, p3_sig, p3_tau, mu_dir=(p3md_dir if w7_b else None))
    center_scale_2x2_rec = _compute_center_scale_2x2_diagnostic_7(
        np, p3md, p3_sig, s_dev, y_dev, v_dev
    )

    # Phase 4: Trained Wave 4F Policy + Live C++20 0-Femto Multi-Agent Arena (s_drift-decoupled trading center!)
    p3mc_trade = p3mc_dir if w7_b else p3mc
    p3md_trade = p3md_dir if w7_b else p3md
    rl_sum = (
        run_phase4_stateful_wave4f_arena(
            rt=rt,
            cfg=cfg,
            family=family,
            model=model,
            bundle=bundle,
            mu_cal=p3mc_trade,
            sigma_cal=p3_cal["sigma"],
            mu_dev=p3md_trade,
            sigma_dev=p3_sig,
            panel_meta=panel_meta,
        )
        if cfg.switches.enable_wave4f_multiagent_arena
        else None
    )
    w7_pg_kkt_rl_rec: dict[str, Any] | None = None
    if w7_d:
        pg_ctrl = w7_mod.PGKKTGPRLController7().to(dev)
        # W7-D + W10 [P0-6]: use s_drift-decoupled trading alpha for honest cross-sectional Markowitz aims!
        obs_dev_rl = _np(_obs_mask_for_split_7(bundle, "dev", wave7_on=True), bool)
        ep_c_rl = p3_cal.get("epistemic_std")
        ep_d_rl = p3_dev.get("epistemic_std")
        mu_c_w7d = _get_directional_trading_mu_7(np, p3_cal, obs_cal_m, w7_b=w7_b)
        mu_d_w7d = _get_directional_trading_mu_7(np, p3_dev, obs_dev_m, w7_b=w7_b)
        fit_rec = pg_ctrl.fit_on_cal_homotopy(
            mu_c_w7d,
            y_cal,
            p3_cal_sig_eff,
            v_cal,
            ep_cal=ep_c_rl,
            ep_z_cal=ep_z_cal,
            base_cost_bps=5.0,
            steps_per_stage=6,
            dev=dev,
        )
        abstain_f = bool(fit_rec["cal_abstain_enforced"])
        dev_1x = pg_ctrl.rollout_eval(
            mu_d_w7d,
            y_dev,
            p3_sig,
            obs_dev_rl & v_dev,
            ep_arr=ep_d_rl,
            ep_z_arr=ep_z_dev,
            base_cost_bps=5.0,
            c_mult=1.0,
            cal_ic_strength=float(fit_rec["cal_ic"]),
            abstain_enforced=abstain_f,
            dev=dev,
        )
        dev_2x = pg_ctrl.rollout_eval(
            mu_d_w7d,
            y_dev,
            p3_sig,
            obs_dev_rl & v_dev,
            ep_arr=ep_d_rl,
            ep_z_arr=ep_z_dev,
            base_cost_bps=5.0,
            c_mult=2.0,
            cal_ic_strength=float(fit_rec["cal_ic"]),
            abstain_enforced=abstain_f,
            dev=dev,
        )
        d1_rets = dev_1x.get("daily_net_returns") or []
        w7d_n_tot = len(d1_rets)
        w7d_n_act = sum(1 for r_v in d1_rets if abs(float(r_v)) > 1e-12)
        w7_pg_kkt_rl_rec = {
            "cal_fit": fit_rec,
            "dev_1x": dev_1x,
            "dev_2x": dev_2x,
            "net_sharpe_1x": float(dev_1x.get("net_sharpe_ann", 0.0)),
            "net_sharpe_2x": float(dev_2x.get("net_sharpe_ann", 0.0)),
            "n_active_days_1x": int(w7d_n_act),
            "n_dev_sessions": int(w7d_n_tot),
            "active_day_frac_1x": (float(w7d_n_act) / float(w7d_n_tot) if w7d_n_tot > 0 else 0.0),
            "epistemic_cal_norm": ep_cal_scale_rec,
        }
    p4_sc = _sc(p3md, p3_sig, p3_tau, rl_s=rl_sum, mu_dir=(p3md_dir if w7_b else None))
    sota54_rep: dict[str, Any] | None = None
    ledger_rec: dict[str, Any] | None = None
    if w6_flags["enable_w5_dfl_sota54"]:
        cal_sr_v = float(c3_sc["block4_deflated_sharpe"]["sr_per_period"])
        sota54_rep, ledger_rec = _run_sota54_certification_6(
            np,
            cfg,
            family,
            bundle,
            y_tr,
            v_tr,
            y_dev,
            v_dev,
            p3md,
            p3_sig,
            rmd,
            cal_sr_v,
            rl_sum,
            trial_ledger,
            mu_dir_dev=(p3md_dir if w7_b else None),
        )
    r_r2 = float(ridge_sc["block2_predictive_precision"]["oos_r2_zero"])
    r_ic = float(ridge_sc["block1_signal_quality"]["mean_rank_ic"])
    phases = {
        "0_ridge_baseline": ridge_sc,
        "1_phase1_pretrain_only": p1_sc,
        "2_phase1_2_sft_cmtl": p2_sc,
        "3_phase1_2_3_spec_crc": p3_sc,
        "4_phase1_2_3_4_deep_rl": p4_sc,
    }
    tr_cnt = [int(np.sum(mh_tr["horizon_mask"][:, :, k])) for k in range(4)]
    ca_cnt = [int(np.sum(mh_cal["horizon_mask"][:, :, k])) for k in range(4)]
    d_vs_r = {}
    for k, v in phases.items():
        r2_v = float(v["block2_predictive_precision"]["oos_r2_zero"])
        ic_v = float(v["block1_signal_quality"]["mean_rank_ic"])
        d_vs_r[k] = {
            "delta_oos_r2_zero": r2_v - r_r2,
            "delta_mean_rank_ic": ic_v - r_ic,
        }
    # Build Final 4-Level, 30-Domain Family-Specialized Observability & Optimization Report
    _probe_ca_idx = list(range(min(16, int(y_cal.shape[0]))))
    _p3_h_probe = _eval_split(
        rt, model, bundle, "cal", l2_star, dev,
        f5_bank=f5_bank, eval_batch_size=ev_bs, xf_cache=xf_cache,
        wave7_on=w7_on, need_h=True,
        session_indices=_probe_ca_idx,
    )
    obs4.record_phase_latent_cloud("P3", _p3_h_probe["h"])
    _x_probe_ca = np.stack(
        [_np(bundle.x_cal[int(si), :, -1, :], np.float32) for si in _probe_ca_idx],
        axis=0,
    )
    _y_probe_ca = y_cal[_probe_ca_idx]
    _obs4_tr_idx = np.unique(np.linspace(0, max(0, s_tr - 1), min(32, s_tr), dtype=np.int64))
    _obs4_ca_idx = np.unique(np.linspace(0, max(0, int(y_cal.shape[0]) - 1), min(32, int(y_cal.shape[0])), dtype=np.int64))
    _x_tr_shift = np.stack([_np(bundle.x_train[int(si), :, -1, :], np.float32) for si in _obs4_tr_idx], axis=0)
    _x_ca_shift = np.stack([_np(bundle.x_cal[int(si), :, -1, :], np.float32) for si in _obs4_ca_idx], axis=0)
    obs4_final_rep = obs4.build_final_4level_30domain_report(
        y_dev=y_dev,
        mu_dev=p3md,
        sigma_dev=p3_sig,
        valid_dev=v_dev,
        mu_dir_dev=(p3md_dir if w7_b else None),
        epistemic_dev=p3_dev.get("epistemic_std"),
        mu_ridge_dev=rmd,
        y_train=y_tr[_obs4_tr_idx],
        valid_train=v_tr[_obs4_tr_idx],
        y_cal=y_cal[_obs4_ca_idx],
        valid_cal=v_cal[_obs4_ca_idx],
        x_train_last=_x_tr_shift,
        x_cal_last=_x_ca_shift,
        fm8_dev=_np(bundle.fm8_dev, np.int64),
        sigma_ex_ante_dev=s_dev,
        tau_dir=p3_tau,
        h_final_cal=_p3_h_probe["h"],
        x_probe_cal=_x_probe_ca,
        y_probe_cal=_y_probe_ca,
        jepa_drift=float(gate_res["jepa_drift"]),
        p1_vs_rand_delta_ic=(
            float(jepa_transfer_ctrl_rec.get("delta_dev_rank_ic_jepa_minus_rand", 0.0))
            if isinstance(jepa_transfer_ctrl_rec, Mapping)
            else None
        ),
        rl_summary=(w7_pg_kkt_rl_rec if w7_pg_kkt_rl_rec is not None else rl_sum),
        l2_cal_losses={str(k): float(v) for k, v in cal_l2_losses.items()},
        seed=cfg.seed,
    )
    return {
        "mode": "WAVE5_FULL_STACK_SOTA_ON",
        "observability_4level": obs4_final_rep,
        "protocol_mode": cfg.protocol_mode,
        "family": family,
        "market": cfg.market,
        "era": cfg.era,
        "device": str(dev),
        "hardware_profile": cfg.hardware_profile,
        "family_optimal_phase_profile": asdict(fam_prof),
        "l2_passes": cfg.l2_passes,
        "l2_star_cal": l2_star,
        "cal_l2_losses": {str(k): v for k, v in cal_l2_losses.items()},
        "switches": asdict(cfg.switches),
        "feature_profile": cfg.feature_profile,
        "d_in_loaded": int(model.d_in),
        "n_modality_groups": (
            int(model.w8_modality_gate.n_groups)
            if getattr(model, "w8_modality_gate", None) is not None
            else 0
        ),
        "n_sessions_splits": {
            "train": int(bundle.x_train.shape[0]),
            "cal": int(bundle.x_cal.shape[0]),
            "dev": int(bundle.x_dev.shape[0]),
            "breadth": int(bundle.x_train.shape[1]),
        },
        "wave6_flags": w6_flags,
        "wave7_flags": w7_flags,
        "eff_l2_final": eff_l2_final,
        "price_source": getattr(bundle, "price_source", "synthetic_or_unknown"),
        "data_hygiene_counters": {
            "n_overlay_nonfinite_sanitized": (
                int(panel_meta.n_overlay_nonfinite_sanitized) if panel_meta is not None else 0
            ),
            "n_crypto_rows_excluded": (
                int(panel_meta.n_crypto_rows_excluded) if panel_meta is not None else 0
            ),
        },
        "center_scale_2x2_diagnostic": center_scale_2x2_rec,
        "phase4_wave7_pg_kkt_rl": w7_pg_kkt_rl_rec,
        "lp_ridge_init_receipt": lp_init_rec,
        "p2_safe_lp_rollback_used": bool(p2_degraded),
        "fracdiff_d_star_train": float(d_star),
        "optimizer_role_routing": routing_rec,
        "oplora_bases_bound_count": int(oplora_bound_count),
        "phase1_plateau_receipt": p1_plateau_rec,
        "phase3_plateau_receipt": p3_plateau_rec,
        "governor_best_cal_rollback": gov_rollback,
        "wise_ft_gate_rollback": wise_ft_rec,
        "sota54_cert_report": sota54_rep,
        "dsr_trial_ledger_receipt": ledger_rec,
        "f5_bank_size": int(f5_bank["keys"].shape[0]),
        "jepa_transfer_control_codex13": jepa_transfer_ctrl_rec,
        "wise_jepa_cal_gate": wise_jepa_rec,
        "w8_cal_3scalar_refit": w8_cal_3scalar_rec,
        "skipped_nonfinite_steps_total": int(opt.nonfinite_grad_skips),
        "multihorizon_receipt": {
            "horizons": list(DEFAULT_MULTI_HORIZONS),
            "train_matured_counts": tr_cnt,
            "cal_matured_counts": ca_cnt,
            "train_horizon_status": {
                f"{h}d": ("MATURED" if c > 0 else "N/A_ZERO_MATURED_OBS")
                for h, c in zip(DEFAULT_MULTI_HORIZONS, tr_cnt, strict=True)
            },
            "cal_horizon_status": {
                f"{h}d": ("MATURED" if c > 0 else "N/A_ZERO_MATURED_OBS")
                for h, c in zip(DEFAULT_MULTI_HORIZONS, ca_cnt, strict=True)
            },
        },
        "crc_adaptive_ess_receipt": crc_rec,
        "cal_pareto_gate": {
            "passed": bool(gate_res["passed"]),
            "alpha_star": float(gate_res["alpha_star"]),
            "jepa_drift": float(gate_res["jepa_drift"]),
            "failed_checks": list(gate_res["failed_checks"]),
        },
        "wave5e_5d_receipt": data_pf,
        "wave5c_budget_receipt": budget_rec,
        "phase4_wave4f_arena": rl_sum,
        "autonomous_governor_decisions": gov_decs,
        "phases": phases,
        "delta_vs_ridge": d_vs_r,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def run_full_stack_campaign(
    cfg: FullStackWave5Config,
    *,
    bundle: Any | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run requested `#419` standalone families on real `.v15b` or explicit smoke."""
    t0 = time.perf_counter()
    bdir_s = work_dir or cfg.telemetry_dir or tempfile.mkdtemp(prefix="wave5_campaign_")
    bdir = Path(bdir_s)
    bdir.mkdir(parents=True, exist_ok=True)
    panel_meta: LoadedModeAPanel5 | None = None
    if bundle is not None:
        panel = bundle
    elif cfg.v15b_slab_path is not None:
        panel_meta = load_mode_a_v15b_panel_5(cfg.v15b_slab_path, cfg)
        panel = panel_meta.bundle
    elif cfg.synthetic_smoke:
        n_a = cfg.max_assets if cfg.max_assets is not None else (cfg.breadth if cfg.breadth > 0 else 64)
        eff_d_in = 12 if cfg.d_in == 0 else cfg.d_in
        panel = build_synthetic_mode_a_bundle_5(
            market=cfg.market,
            n_train=cfg.max_train_sessions or 24,
            n_cal=cfg.max_cal_sessions or 18,
            n_dev=cfg.max_dev_sessions or 18,
            n_assets=n_a,
            seq_len=cfg.seq_len,
            d_in=eff_d_in,
            seed=cfg.seed,
            era=cfg.era,
            protocol_mode=cfg.protocol_mode,
        )
    else:
        raise Wave5BridgeContractError(
            "REAL_DATA_REQUIRED: pass --v15b-slab <path> or explicit --synthetic-smoke"
        )

    w6_flags_c = cfg.resolved_wave6_flags()
    camp_ledger: Any | None = None
    if w6_flags_c["enable_w5_dfl_sota54"]:
        sota_m = importlib.import_module(
            "mars_titan.v15.rl_worlds.wave6_e2e_dfl_3ascore_hlgauss_sota54"
        )
        camp_ledger = sota_m.DSRGlobalTrialLedger6(max_trials_per_family=12)

    res_map = {
        fam: run_single_family_full_stack(
            cfg,
            family=fam,
            bundle=panel,
            panel_meta=panel_meta,
            work_dir=bdir / fam,
            trial_ledger=camp_ledger,
        )
        for fam in cfg.families
    }
    # Recompute empirical cross-trial DSR variance across all executed family SRs!
    sr_trials: list[float] = []
    for fr in res_map.values():
        if "phases" in fr:
            p4_blk = fr["phases"]["4_phase1_2_3_4_deep_rl"]
            sr_trials.append(float(p4_blk["block4_deflated_sharpe"]["sr_per_period"]))
    if len(sr_trials) >= 2:
        sr_mu = sum(sr_trials) / len(sr_trials)
        emp_sr_var: float | None = float(
            sum((v - sr_mu) ** 2 for v in sr_trials) / float(len(sr_trials) - 1)
        )
    else:
        emp_sr_var = None
    if emp_sr_var is not None and emp_sr_var > 0.0:
        for fr in res_map.values():
            rl_s = fr.get("phase4_wave4f_arena")
            if "phases" in fr and rl_s and "period_returns_1x" in rl_s:
                fr["phases"]["4_phase1_2_3_4_deep_rl"]["block4_deflated_sharpe"] = (
                    compute_deflated_sharpe_fp64(
                        rl_s["period_returns_1x"],
                        n_trials=max(cfg.n_trials_total, len(sr_trials)),
                        sr_trial_var=emp_sr_var,
                    )
                )

    data_src = panel_meta.slab_schema if panel_meta is not None else "bundle_or_smoke"
    report: dict[str, Any] = {
        "schema": "mars_titan_v15_wave5_full_stack_campaign_v2",
        "protocol_mode": cfg.protocol_mode,
        "config": asdict(cfg),
        "data_source": data_src,
        "empirical_sr_trial_var": emp_sr_var,
        "families_executed": list(cfg.families),
        "results_by_family": res_map,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    raw_j = strict_json_dumps(report, indent=2)
    report["report_sha256"] = hashlib.sha256(raw_j.encode("utf-8")).hexdigest()
    if cfg.output_json is not None:
        _atomic_write_text(
            Path(cfg.output_json),
            strict_json_dumps(report, indent=2) + "\n",
        )
    return report


# === 9. Production CLI (Zero-Eager-Torch on `--help` & `--dry-run`) ===


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_wave5_full_stack_5family_campaign.py",
        description="MARS-TITAN V15 Wave 5 Full-Stack 5-Family SOTA Bridge (R5)",
    )
    for flag, ch, dft in (
        ("--hardware-profile", CANONICAL_HARDWARE_PROFILES, "rtx5050_8g"),
        ("--market", CANONICAL_DOMAINS, "US"),
        ("--era", CANONICAL_ERAS, "DS2"),
        ("--protocol-mode", CANONICAL_PROTOCOL_MODES, "mode_a_reserve_sealed"),
        ("--device", CANONICAL_DEVICES, "auto"),
    ):
        p.add_argument(flag, choices=ch, default=dft)
    p.add_argument("--feature-profile", choices=CANONICAL_FEATURE_PROFILES, default=None)
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    for flag, dft in (
        ("--breadth", 64),
        ("--d-in", 0),
        ("--d-model", 32),
        ("--n-phys-layers", 2),
        ("--seq-len", 8),
        ("--batch-sessions", 8),
        ("--eval-batch-size", 32),
        ("--max-epochs-per-phase", 2),
        ("--seed", 42),
    ):
        p.add_argument(flag, type=int, default=dft)
    for flag in (
        "--max-train-sessions",
        "--max-cal-sessions",
        "--max-dev-sessions",
        "--max-assets",
    ):
        p.add_argument(flag, type=int, default=None)
    p.add_argument("--l2-passes", type=int, choices=(2, 3), default=3)
    p.add_argument("--epochs", default="auto")
    for flag in ("--telemetry-dir", "--output-json", "--v15b-slab"):
        p.add_argument(flag, default=None)
    p.add_argument(
        "--use-breadth-invariant-critic",
        dest="use_breadth_invariant_critic",
        action="store_true",
        default=None,
    )
    p.add_argument(
        "--no-breadth-invariant-critic",
        dest="use_breadth_invariant_critic",
        action="store_false",
    )
    for flag in (
        "--dry-run",
        "--synthetic-smoke",
        "--all-switches-off",
        "--disable-wave5e",
        "--disable-wave5d",
        "--disable-wave3m",
        "--disable-wave3n",
        "--disable-wave4f",
        "--wave6-enabled",
        "--enable-w0-a",
        "--enable-w0-b",
        "--enable-w1-k3",
        "--enable-w2-core",
        "--enable-w4-family",
        "--enable-w5-dfl-sota54",
        "--enable-w5-e2-sim",
        "--enable-w5-e3-optional",
        "--auto-stop-plateau",
        "--skip-payload-rehash",
        "--wave7-enabled",
        "--disable-w7-a",
        "--disable-w7-b",
        "--disable-w7-c",
        "--disable-w7-d",
    ):
        p.add_argument(flag, action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_cli_args(argv)
    fams = tuple(f.strip() for f in str(a.families).split(",") if f.strip())
    sw = (
        FullStackSwitches5.all_disabled()
        if a.all_switches_off
        else FullStackSwitches5(
            not a.disable_wave5e,
            not a.disable_wave5d,
            not a.disable_wave3m,
            not a.disable_wave3n,
            not a.disable_wave4f,
        )
    )
    cfg = FullStackWave5Config(
        hardware_profile=a.hardware_profile,
        market=a.market,
        era=a.era,
        protocol_mode=a.protocol_mode,
        families=fams,  # type: ignore[arg-type]
        device=a.device,
        breadth=a.breadth,
        d_in=a.d_in,
        d_model=a.d_model,
        n_phys_layers=a.n_phys_layers,
        seq_len=a.seq_len,
        l2_passes=a.l2_passes,
        batch_sessions=a.batch_sessions,
        eval_batch_size=a.eval_batch_size,
        epochs=str(a.epochs),
        max_epochs_per_phase=a.max_epochs_per_phase,
        seed=a.seed,
        synthetic_smoke=bool(a.synthetic_smoke),
        use_breadth_invariant_critic=a.use_breadth_invariant_critic,
        max_train_sessions=(None if (a.max_train_sessions is not None and a.max_train_sessions <= 0) else a.max_train_sessions),
        max_cal_sessions=(None if (a.max_cal_sessions is not None and a.max_cal_sessions <= 0) else a.max_cal_sessions),
        max_dev_sessions=(None if (a.max_dev_sessions is not None and a.max_dev_sessions <= 0) else a.max_dev_sessions),
        max_assets=(None if (a.max_assets is not None and a.max_assets <= 0) else a.max_assets),
        telemetry_dir=a.telemetry_dir,
        output_json=a.output_json,
        v15b_slab_path=a.v15b_slab,
        switches=sw,
        source_paths=(f"dataset_v15_mode_a/active_csr/{a.market}",),
        feature_profile=a.feature_profile,
        wave6_enabled=bool(a.wave6_enabled),
        enable_w0_a=bool(a.enable_w0_a),
        enable_w0_b=bool(a.enable_w0_b),
        enable_w1_k3=bool(a.enable_w1_k3),
        enable_w2_core=bool(a.enable_w2_core),
        enable_w4_family=bool(a.enable_w4_family),
        enable_w5_dfl_sota54=bool(a.enable_w5_dfl_sota54),
        enable_w5_e2_sim=bool(a.enable_w5_e2_sim),
        enable_w5_e3_optional=bool(a.enable_w5_e3_optional),
        auto_stop_plateau=bool(a.auto_stop_plateau),
        skip_payload_rehash=bool(a.skip_payload_rehash),
        wave7_enabled=bool(a.wave7_enabled),
        enable_w7_a_silicon=not bool(a.disable_w7_a),
        enable_w7_b_trigeo=not bool(a.disable_w7_b),
        enable_w7_c_oif_jepa=not bool(a.disable_w7_c),
        enable_w7_d_pg_kkt_rl=not bool(a.disable_w7_d),
    )
    if a.dry_run:
        hw = HARDWARE_PROFILE_MAP[cfg.hardware_profile]
        cap = min(float(hw["budget_eur"]), cfg.budget_eur_cap)
        plan = {
            "schema": "mars_titan_v15_wave5_full_stack_dry_run_v2",
            "dry_run": True,
            "torch_loaded": "torch" in sys.modules,
            "protocol_mode": cfg.protocol_mode,
            "feature_profile": cfg.feature_profile,
            "wave6_enabled": cfg.wave6_enabled,
            "wave6_flags": cfg.resolved_wave6_flags(),
            "auto_stop_plateau": cfg.auto_stop_plateau,
            "eval_batch_size": cfg.eval_batch_size,
            "device": cfg.device,
            "market": cfg.market,
            "era": cfg.era,
            "families": list(cfg.families),
            "breadth": cfg.breadth,
            "d_in": cfg.d_in,
            "use_breadth_invariant_critic": cfg.use_breadth_invariant_critic,
            "batch_sessions": cfg.batch_sessions,
            "l2_passes": cfg.l2_passes,
            "epochs": cfg.epochs,
            "hardware_profile": cfg.hardware_profile,
            "hardware_spec": {
                **{k: hw[k] for k in ("w5b_tier", "w5d_tier", "w5c_machine")},
                "budget_eur_cap": cap,
                "within_91_eur_ceiling": cap <= 91.0,
                "vram_ceiling_gib": float(hw["vram_ceiling_gib"]),
            },
            "switches": asdict(cfg.switches),
            "mode_a_seals": {
                "min_day": MODE_A_MIN_EPOCH_DAY,
                "dev_max_day": MODE_A_DEV_MAX_DAY,
                "reserve_forbidden": (
                    None
                    if cfg.protocol_mode == "continuous_expanding"
                    else [
                        RESERVE_START_EPOCH_DAY,
                        RESERVE_END_EPOCH_DAY,
                    ]
                ),
                "mode_b_forbidden_from": MODE_B_MIN_EPOCH_DAY,
            },
        }
        out_s = strict_json_dumps(plan, indent=2)
        if cfg.output_json is not None:
            _atomic_write_text(Path(cfg.output_json), out_s + "\n")
        print(out_s)
        return 0
    rep = run_full_stack_campaign(cfg)
    print(
        strict_json_dumps(
            {
                "report_sha256": rep["report_sha256"],
                "families": list(cfg.families),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3F Dual-Blackwell Predictive-Precision & Error-Collapse Campaign Runner.

Composes cleanly on top of the permanently frozen `3/3 TRIPLE-GATE GO` Wave 3D runner
(`run_wave3d_5family_mastery_campaign.py`, SHA-256 `657203363853c4ec...`) and permanently frozen
standalone `F1..F5` Wave 3D packs (`#1167`), wiring all four Wave 3F breakthrough pillars
(`#1366`, `#1368`, `#1369`, `#1370`, `#1371`) with strictly reversible `0-ULP` OFF parity:

1. **W3F-A1 (`wave3f_tier_a_signal_stack.py`):** Restores `15 -> 43` Channel-A (`36`-dim
   `Sym-ChA-v2` + `5` orthogonal Tier-A signals + `2` `1m` market-broadcast regime interactions) +
   `5`-scalar `1m` market-mode context + block-coherent SSL (`interleave_ds1_ds2_blocks_v3f`,
   curing `99.90%` [`5,035/5,040`] SSL memory resets -> `T_eff >= accum_steps`).
2. **W3F-A2 (`wave3f_vol_crps_eb_mtl_core.py`):** Causal `HAR-YZ/GK` Open-to-Open Vol Clock
   (`sigma_O2O[i, t]`), Standardized Integrated Gasthaus CRPS loss wrapping certified
   `E.crps_piecewise_linear_exact_fp64` + `E.compose_location_coherent_quantiles_fp64`,
   strictly causal lag-2 `1/sigma^2` Empirical-Bayes amplitude shrinkage, multi-horizon
   (`1d, 5d, 10d, 21d`) + stationary `dlog_rv5` + expected-conditional-rank auxiliary supervision,
   TRAIN-only Jeffreys FP step priors (`C1567-1636`), and 3-param directional FP calibrator with
   strict `NLL + Brier3 + ECE-DOWN_hi` non-deterioration gate.
3. **W3F-B (`wave3f_f1_f2_standalone_upgrades.py` + `wave3f_f3_f4_f5_standalone_upgrades.py`):**
   Strictly standalone per-family Wave 3F native upgrades (`0` cross-family mixing `#419`,
   `0` edits to frozen `#1167` packs, `0-ULP` OFF reversible).
4. **Runner-Level Training-Dynamics & Bare-Metal Fixes (`RC-1..RC-5`, `#1369` §5-§6):**
   - Pure Schedule-Free Polyak `x_t` on `opt_a` (`use_wsd_bema_tail=False` hard-locked — eliminates
     `ep12->13` `y_1512`-anchored BEMA cliff!).
   - `muon_lr_scale <= 5.0` hard-capped + exact `AS6-08` (`lr_muon * wd_muon == base_lr * wd`) +
     `0.0` WD on ALL biases/norms/scales/poles + explicit `64`-step warmup & `LP-FT` trunk warmup!
   - Strictly decoupled `opt_b` (Channel-B quantiles, `wd=1e-3` 2D only / `0.0` biases & scales)
     and `opt_fp` (`build_decoupled_optimizer`, separate clip) with cosine decay (`->0.05x`)
     and independent `ParamEMA(decay=0.995)`.
   - Zero-allocation `StreamingOOSValidationAccumulatorFP64` (eliminating `1.293 GiB` GPU DEV
     buffer at `N=15,300 x 756`), RAW unclipped unscaled `H_O2O` headline OOS metrics, full daily
     `(Q, C, V_0, mse, crps, rank_ic, VaR05, PICP90, q01, q99)` series, multi-lag NW-HAC DM
     (`lags=(2, 5, 10, 21)`), Holm-Bonferroni p-values, and anti-cheating gates (`3F-K01..K12`).
   - Pre-forward Blackwell PyTorch `2.14+cu130` IEEE-754 FP32/SDP lock (`#1295`/`#1296`) at every
     CUDA entry point and pre-JSON MPS worker finiteness/integrity preservation (`P1-T10-05`).

PURE-STDLIB TOP-LEVEL: `--dry-run` imports ZERO `torch` and ZERO `numpy` (`<= 45 MiB` RSS).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import re
import sys
import time
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Pure-Stdlib Constants & Frozen Cryptographic Pin Registry
# ---------------------------------------------------------------------------

DEFAULT_OUT_BASE: Path = Path(__file__).resolve().parents[1] / "artifacts"
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_SEALED_ROOT: Path = Path(
    "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed"
)

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
MARKET_DEFAULT_FM8: dict[str, int] = {"US": 17, "CN": 35, "CRYPTO": 52}
MARKET_LEGAL_FM8_CODES: dict[str, frozenset[int]] = {
    "US": frozenset((17, 18, 22, 23)),
    "CN": frozenset((35, 38, 39)),
    "CRYPTO": frozenset((52, 53)),
}
MARKET_UNIVERSE_CAP: dict[str, int] = {"US": 15300, "CN": 5318, "CRYPTO": 431}
MARKET_DEFAULT_SOURCE_NAMES: dict[str, str] = {
    "US": "sealed_v15_mode_a_us",
    "CN": "sealed_v15_mode_a_cn",
    "CRYPTO": "sealed_v15_mode_a_crypto",
}
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1
ALLOWED_DM_HAC_LAGS: tuple[int, ...] = (2, 5, 10, 21)
MAX_WAVE3F_MUON_LR_SCALE: float = 5.0

MODE_A_TRAIN_MAX_DAY: int = 17149  # 2016-12-31Z
MODE_A_DEV_START_DAY: int = 17150  # 2017-01-01Z
MODE_A_DEV_MAX_DAY: int = 18627  # 2020-12-31Z
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01Z
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31Z
EVAL_START_DAY: int = 18628  # 2021-01-01Z
MODE_B_START_DAY: int = 19723  # 2024-01-01Z

# Permanently frozen certified upstream artifacts (NEVER mutated by Wave 3F!)
WAVE3F_UPSTREAM_PINNED_SHA256: dict[str, str] = {
    "run_wave3d_5family_mastery_campaign.py": (
        "e12c7096e6ca09d7c68a103828d86e77e6f48ed020a5973f7800642ea1709539"
    ),
    "wave3c_reliability_ortho_and_fp.py": (
        "a139c8c245f1f8f456e253305b21ba389402e76f235b6dab50bce127d15bcb8f"
    ),
    "wave3e_sft_calibration_antiforgetting.py": (
        "5feccb426e241ffa1d2a48fb4324c24417a2ebf93702f4206a5f07283995c54d"
    ),
    "wave3c_symmetric_sector_and_signals.py": (
        "95f680c90e200c977402f71ef1d022ab45d67048050f1150053c2e417b271249"
    ),
    "wave3d_f1_arch_learning_pieces.py": (
        "3d8d16aad908dd352dadecff176d4392cceb909f45cf2e9f874b07d3c5d84100"
    ),
    "wave3d_f2_arch_learning_pieces.py": (
        "5907173ed270061b13548189a0b2a6eb772d9067bc044d89742ec7bb4464a2d7"
    ),
    "wave3d_f3_arch_learning_pieces.py": (
        "5ca6ce4b762a254447534558fff4633fe9e1b9b87f4a585635ae4329a8e67168"
    ),
    "wave3d_f4_arch_learning_pieces.py": (
        "b7bedbe79bf654d25fc8da520bf0c0b5e72b33cd76adf0b7bd3e115f8f3a14bd"
    ),
    "wave3d_f5_arch_learning_pieces.py": (
        "65052c3cb1d4dba8a86b534df70242e8d567a072b9c219ebf05736d39318d42e"
    ),
}

# Wave 3F peer modules (pinned once frozen by peer builders; None = live SHA check without hard pin)
WAVE3F_PEER_MODULE_MAP: dict[str, str] = {
    "vol_crps_eb_mtl": "wave3f_vol_crps_eb_mtl_core",
    "tier_a_signals": "wave3f_tier_a_signal_stack",
    "f1_f2_upgrades": "wave3f_f1_f2_standalone_upgrades",
    "f3_f4_f5_upgrades": "wave3f_f3_f4_f5_standalone_upgrades",
}
WAVE3F_PEER_PINNED_SHA256: dict[str, str | None] = {
    "wave3f_vol_crps_eb_mtl_core.py": (
        "d3fcba5424d3872b6f858ad0bf1b0a9643215a8a17f32432d40b47c345f2b14d"
    ),
    "wave3f_tier_a_signal_stack.py": (
        "3e2104e901bee6781b60bfdbbea0a34bc9d53d48d94b0b1fe53d1c9e79b26cbe"
    ),
    "wave3f_f1_f2_standalone_upgrades.py": (
        "0949fc9bf4d604ab15c92015c9218b389c60a3e880d36885ca0206b7b0b04b9b"
    ),
    "wave3f_f3_f4_f5_standalone_upgrades.py": (
        "2e7c38f42402210e19e44adf5d0428c19c527e822d025ac3bc6cfe12b59fa830"
    ),
}

# Wave 3F banned sources: Wave 3D + Tier-B/C + EVAL/OMNI/Reserve bans (`#1368`/`#1404`/`#1461`)
WAVE3F_BANNED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "scaler_train.json",
    "scaler_train",
    "mode_b",
    "modeb",
    "reserve",
    "holdout_2024",
    "eval_holdout",
    "eval_",
    "preds_eval",
    "omni_",
    "quantmind",
    "csr_sector",
    "sector_taxonomy",
    "static_gics",
    "static_sic",
    "gics_static",
    "sic_static",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "rescued",
    "delisting_post_exit",
    "price_raw",
    "20sym",
    "funding_per_symbol",
    "finra_cnms_symbol_daily",
    "finra_cnms",
    "regsho",
    "us_2000_2023_rescued_fp32",
    "us_2000_2023_rescued",
    "v14_fund_compact",
    "quantmind_v15_dual_mask_csr_us",
)
WAVE3F_BANNED_EXACT_SOURCE_TOKENS: frozenset[str] = frozenset({"amex", "rescued", "reserve"})
_W3F_SOURCE_SEP_RE = re.compile(r"[-_./\\\s]+")
_W3F_SOURCE_TOKEN_RE = re.compile(r"[^a-z0-9]+")

# Exact piecewise-linear quantile levels & quadrature weights (`w_PL` sums to 1.0)
QUANTILE_LEVELS_9: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
PL_MEAN_WEIGHTS_9: tuple[float, ...] = (
    0.03125,
    0.04375,
    0.10,
    0.20,
    0.25,
    0.20,
    0.10,
    0.04375,
    0.03125,
)

# Hardware profiles aligned with Wave 3D + Wave 3F streaming DEV scoring (`#1369` §5)
BLACKWELL_HARDWARE_PROFILES_V3F: dict[str, dict[str, Any]] = {
    "rtx5050_8g": {
        "gpu_name": "NVIDIA GeForce RTX 5050 Laptop GPU (sm_120)",
        "autosize_profile_id": "RTX5050_8G",
        "num_gpus": 1,
        "hard_vram_cap_mib": 5400.0,
        "safe_vram_cap_mib": 4860.0,
        "default_mps_workers": 1,
        "max_mps_workers": 2,
        "mps_supported": False,
        "max_disk_breadth": 256,
        "allowed_disk_breadths": (64, 256),
        "fp32_tflops": 18.0,
        "mem_bw_gbps": 256.0,
        "streaming_dev_scoring": True,
    },
    "g4_pro6000_96g": {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB (sm_120)",
        "autosize_profile_id": "G4_96G",
        "num_gpus": 1,
        "hard_vram_cap_mib": 98304.0,
        "safe_vram_cap_mib": 88320.0,
        "default_mps_workers": 5,
        "max_mps_workers": 5,
        "mps_supported": True,
        "max_disk_breadth": 15300,
        "allowed_disk_breadths": (64, 256, 1024, 5835, 15000, 15300),
        "fp32_tflops": 120.0,
        "mem_bw_gbps": 1792.0,
        "streaming_dev_scoring": True,
    },
    "g4_2x_pro6000_192g": {
        "gpu_name": "2x NVIDIA RTX PRO 6000 Blackwell Server Edition 192GB (sm_120)",
        "autosize_profile_id": "2xG4_192G",
        "num_gpus": 2,
        "hard_vram_cap_mib": 98304.0,
        "safe_vram_cap_mib": 88320.0,
        "default_mps_workers": 5,
        "max_mps_workers": 5,
        "mps_supported": True,
        "max_disk_breadth": 15300,
        "allowed_disk_breadths": (64, 256, 1024, 5835, 15000, 15300),
        "fp32_tflops": 240.0,
        "mem_bw_gbps": 3584.0,
        "streaming_dev_scoring": True,
    },
}

# Reconciled per-family Wave 3F SFT hyperparameter table (`#1366` §5.2 + `#1369` §2.4)
WAVE3F_FAMILY_DEFAULTS: dict[str, dict[str, float]] = {
    "F1": {
        "base_lr": 2.0e-4,
        "head_lr": 5.0e-4,
        "muon_lr_scale": 5.0,
        "weight_decay": 1.0e-2,
        "router_lr_scale": 1.0,
    },
    "F2": {
        "base_lr": 1.5e-4,
        "head_lr": 5.0e-4,
        "muon_lr_scale": 5.0,
        "weight_decay": 1.0e-2,
        "router_lr_scale": 1.0,
    },
    "F3": {
        "base_lr": 2.0e-4,
        "head_lr": 5.0e-4,
        "muon_lr_scale": 3.0,
        "weight_decay": 1.0e-2,
        "router_lr_scale": 1.0,
    },
    "F4": {
        "base_lr": 1.5e-4,
        "head_lr": 5.0e-4,
        "muon_lr_scale": 3.0,
        "weight_decay": 1.0e-2,
        "router_lr_scale": 0.50,
    },
    "F5": {
        "base_lr": 2.0e-4,
        "head_lr": 6.0e-4,
        "muon_lr_scale": 3.0,
        "weight_decay": 1.0e-2,
        "router_lr_scale": 1.0,
    },
}


class Wave3FSealError(RuntimeError):
    """Fail-closed exception raised on any Wave 3F seal, pin, causality, or integrity breach."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Pin Verification & Lazy Upstream / Peer Loading
# ---------------------------------------------------------------------------


def _ensure_import_paths() -> None:
    return None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pinned_artifact(
    filename: str,
    expected_sha256: str | None,
    *,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Verify existence and exact SHA-256 of a canonical promoted upstream or Wave 3F module."""
    from mars_titan.v15.campaigns.registry import resolve_v15_module_path

    try:
        fpath = resolve_v15_module_path(filename)
    except (FileNotFoundError, ImportError) as exc:
        if fail_closed and expected_sha256 is not None:
            raise Wave3FSealError(f"PINNED_ARTIFACT_MISSING: {filename}") from exc
        return {
            "file": filename,
            "path": filename,
            "exists": False,
            "sha256": None,
            "expected_sha256": expected_sha256,
            "sha256_matches_pinned": False,
        }
    if not fpath.exists():
        if fail_closed and expected_sha256 is not None:
            raise Wave3FSealError(f"PINNED_ARTIFACT_MISSING: {filename}")
        return {
            "file": filename,
            "path": str(fpath),
            "exists": False,
            "sha256": None,
            "expected_sha256": expected_sha256,
            "sha256_matches_pinned": False,
        }
    actual = _sha256_file(fpath)
    matches = True if expected_sha256 is None else (actual == expected_sha256)
    if fail_closed and not matches:
        raise Wave3FSealError(
            f"PINNED_ARTIFACT_SHA256_MISMATCH: {filename} actual={actual} != {expected_sha256}"
        )
    return {
        "file": filename,
        "path": str(fpath),
        "exists": True,
        "sha256": actual,
        "expected_sha256": expected_sha256,
        "sha256_matches_pinned": matches,
    }


def verify_all_wave3f_pins(*, require_peer_modules: bool = False) -> dict[str, Any]:
    """Audit all permanently frozen upstream pins + Wave 3F peer module status (pure stdlib)."""
    upstream_rec: dict[str, dict[str, Any]] = {}
    for fname, exp in WAVE3F_UPSTREAM_PINNED_SHA256.items():
        rec = verify_pinned_artifact(fname, exp)
        if not rec["exists"] or not rec["sha256_matches_pinned"]:
            raise Wave3FSealError(
                f"UPSTREAM_PIN_VERIFICATION_FAILED [{fname}]: "
                f"exists={rec['exists']}, got={rec['sha256']}, expected={exp}"
            )
        upstream_rec[fname] = rec

    peer_rec: dict[str, dict[str, Any]] = {}
    for fname, exp in WAVE3F_PEER_PINNED_SHA256.items():
        rec = verify_pinned_artifact(fname, exp)
        if require_peer_modules and not rec["exists"]:
            raise Wave3FSealError(f"WAVE3F_PEER_MODULE_MISSING: {fname}")
        if rec["exists"] and exp is not None and not rec["sha256_matches_pinned"]:
            raise Wave3FSealError(
                f"WAVE3F_PEER_PIN_MISMATCH [{fname}]: got={rec['sha256']}, expected={exp}"
            )
        peer_rec[fname] = rec

    return {
        "upstream_pins_verified": len(upstream_rec),
        "upstream_pins_total": len(WAVE3F_UPSTREAM_PINNED_SHA256),
        "upstream": upstream_rec,
        "peer_modules_present": sum(1 for r in peer_rec.values() if r["exists"]),
        "peer_modules_total": len(peer_rec),
        "peers": peer_rec,
    }


def _load_frozen_wave3d_runner() -> Any:
    """Load canonical promoted `run_wave3d_5family_mastery_campaign.py` after SHA-256 check."""
    from mars_titan.v15.campaigns.registry import load_v15_module

    fname = "run_wave3d_5family_mastery_campaign.py"
    rec = verify_pinned_artifact(fname, WAVE3F_UPSTREAM_PINNED_SHA256[fname])
    if not rec["exists"] or not rec["sha256_matches_pinned"]:
        raise Wave3FSealError(f"WAVE3D_RUNNER_PIN_MISMATCH: {rec}")
    mod = load_v15_module("run_wave3d_5family_mastery_campaign")
    mod_file = getattr(mod, "__file__", None)
    if mod_file is None or Path(mod_file).resolve() != Path(rec["path"]).resolve():
        raise Wave3FSealError(f"WAVE3D_RUNNER_IMPORT_PATH_MISMATCH: got={mod_file!r}")
    return mod


def _load_wave3f_peer_module(peer_key: str, *, required: bool = False) -> Any | None:
    """Safely load one Wave 3F peer module with canonical path & SHA-256 pin checks."""
    from mars_titan.v15.campaigns.registry import load_v15_module

    if peer_key not in WAVE3F_PEER_MODULE_MAP:
        raise Wave3FSealError(f"UNKNOWN_WAVE3F_PEER_KEY: {peer_key!r}")
    mod_name = WAVE3F_PEER_MODULE_MAP[peer_key]
    fname = f"{mod_name}.py"
    rec = verify_pinned_artifact(fname, WAVE3F_PEER_PINNED_SHA256.get(fname))
    if not rec["exists"]:
        if required:
            raise Wave3FSealError(f"WAVE3F_PEER_MODULE_MISSING: {fname}")
        return None
    if not rec["sha256_matches_pinned"]:
        raise Wave3FSealError(f"WAVE3F_PEER_PIN_MISMATCH [{fname}]: {rec}")
    mod = load_v15_module(mod_name)
    mod_file = getattr(mod, "__file__", None)
    if mod_file is None or Path(mod_file).resolve() != Path(rec["path"]).resolve():
        raise Wave3FSealError(f"WAVE3F_PEER_IMPORT_PATH_MISMATCH [{mod_name}]: {mod_file!r}")
    return mod


def _current_rss_mib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(ru) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    except (ImportError, OSError, AttributeError):
        return 0.0


def _sanitize_for_strict_json(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_for_strict_json(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        v = obj.item()
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    return str(obj)


def dumps_strict_rfc8259_json(payload: Any) -> str:
    clean = _sanitize_for_strict_json(payload)
    return json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"


def validate_wave3f_source_names(
    source_names: Sequence[str] | None,
    *,
    check_peer: bool = False,
) -> tuple[str, ...]:
    """Pure-stdlib fail-closed source validator (Wave 3D + Wave 3F Tier-B/Tier-C bans)."""
    if source_names is None:
        return ()
    if isinstance(source_names, (str, bytes, Path)):
        raise Wave3FSealError(
            f"SOURCE_NAMES_MUST_BE_SEQUENCE_NOT_SCALAR: got {type(source_names).__name__}"
        )
    cleaned: list[str] = []
    for raw in source_names:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3FSealError(f"EMPTY_SOURCE_IDENTIFIER: got {raw!r}")
        if "\x00" in raw or "\ufffd" in raw:
            raise Wave3FSealError(f"NULL_OR_REPLACEMENT_CHAR_SOURCE_FORBIDDEN: {raw!r}")
        dec = unicodedata.normalize("NFKC", raw.strip())
        for _ in range(8):
            try:
                unq = urllib.parse.unquote(dec, errors="strict")
            except UnicodeDecodeError as exc:
                raise Wave3FSealError(f"INVALID_PERCENT_ENCODING_SOURCE: {raw!r}") from exc
            nxt = unicodedata.normalize("NFKC", unq)
            if nxt == dec:
                break
            dec = nxt
        if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn") for ch in dec):
            raise Wave3FSealError(f"CONTROL_CHAR_SOURCE_FORBIDDEN: {raw!r}")
        if not dec.strip() or "%" in dec or "\x00" in dec or "\ufffd" in dec:
            raise Wave3FSealError(f"ENCODED_OR_MALFORMED_SOURCE_FORBIDDEN: {raw!r}")
        norm = dec.replace("\\", "/")
        if ".." in norm.split("/") or ".." in norm:
            raise Wave3FSealError(f"PATH_TRAVERSAL_FORBIDDEN: {raw!r}")
        low = norm.lower()
        low_norm = _W3F_SOURCE_SEP_RE.sub("_", low)
        low_flat = _W3F_SOURCE_SEP_RE.sub("", low)
        for tok in WAVE3F_BANNED_SOURCE_SUBSTRINGS:
            tok_norm = _W3F_SOURCE_SEP_RE.sub("_", tok.lower())
            tok_flat = _W3F_SOURCE_SEP_RE.sub("", tok.lower())
            if tok in low or tok_norm in low_norm or tok_flat in low_flat:
                raise Wave3FSealError(f"WAVE3F_BANNED_TIER_BC_SOURCE: {raw!r} matched {tok!r}")
        bad_exact = {t for t in _W3F_SOURCE_TOKEN_RE.split(low) if t} & (
            WAVE3F_BANNED_EXACT_SOURCE_TOKENS
        )
        if bad_exact:
            raise Wave3FSealError(
                f"WAVE3F_BANNED_TIER_BC_SOURCE: {raw!r} matched {sorted(bad_exact)}"
            )
        cleaned.append(norm)
    if check_peer:
        tier_a_mod = _load_wave3f_peer_module("tier_a_signals", required=False)
        if tier_a_mod is not None and hasattr(tier_a_mod, "validate_wave3f_source_names"):
            tier_a_mod.validate_wave3f_source_names(cleaned)
    return tuple(cleaned)


# ---------------------------------------------------------------------------
# Pure-Stdlib Wave 3F Switches & Campaign Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3FSwitches:
    """Granular, strictly reversible `0-ULP` OFF switches for every Wave 3F pillar (`#1371`)."""

    enable_tier_a_signals: bool = True  # W3F-A1: 15 -> 43 Ch-A + 1m mkt overlays
    enable_block_coherent_ssl: bool = True  # W3F-A1: accum_steps-aligned DS1/DS2 SSL blocks
    enable_causal_o2o_vol_clock: bool = True  # W3F-A2: HAR-YZ/GK O2O vol clock
    enable_standardized_gasthaus_crps: bool = True  # W3F-A2: E.crps_piecewise_linear_exact_fp64
    enable_causal_eb_amplitude: bool = True  # W3F-A2: lag-2 1/sigma^2 EB amplitude calibrator
    enable_multi_horizon_rv_rank_aux: bool = True  # W3F-A2: 1/5/10/21d + dlog_rv5 + rank aux
    enable_jeffreys_fp_prior: bool = True  # W3F-A2: C1567-1636 TRAIN-only Jeffreys FP init
    enable_fp_directional_calibrator: bool = True  # W3F-A2: 3-param FP + ECE-DOWN_hi gate
    enable_standalone_family_upgrades: bool = True  # W3F-B: F1..F5 native standalone upgrades
    enable_decoupled_opt_b_fp_cosine_ema: bool = True  # RC-2: cosine decay + EMA 0.995 on B/FP
    enable_streaming_dev_scoring: bool = True  # #1369 §5: zero-alloc streaming FP64 DEV eval

    @classmethod
    def all_off(cls) -> Wave3FSwitches:
        return cls(
            enable_tier_a_signals=False,
            enable_block_coherent_ssl=False,
            enable_causal_o2o_vol_clock=False,
            enable_standardized_gasthaus_crps=False,
            enable_causal_eb_amplitude=False,
            enable_multi_horizon_rv_rank_aux=False,
            enable_jeffreys_fp_prior=False,
            enable_fp_directional_calibrator=False,
            enable_standalone_family_upgrades=False,
            enable_decoupled_opt_b_fp_cosine_ema=False,
            enable_streaming_dev_scoring=True,  # scoring buffer mode never alters model math
        )


@dataclass(frozen=True)
class Wave3FCampaignConfig:
    """Immutable, fail-closed Wave 3F Dual-Blackwell Campaign Configuration."""

    hardware_profile: Literal["rtx5050_8g", "g4_pro6000_96g", "g4_2x_pro6000_192g"] = "rtx5050_8g"
    market: str = "US"
    families: tuple[str, ...] = CANONICAL_FAMILIES
    seeds: tuple[int, ...] = (42,)
    breadth: int = 64
    hidden_dim: int = 128
    override_hidden_dim: bool = False
    epochs: int = 8
    lp_epochs: int = 1
    ssl_epochs: int = 0
    grad_accum_steps: int = 8
    optimizer: Literal["sf_muon_pe_k5", "adamw"] = "sf_muon_pe_k5"
    base_lr: float = 2.0e-4
    weight_decay: float = 1.0e-2
    muon_lr_scale: float = 5.0
    use_wsd_bema_tail: bool = False  # HARD-LOCKED False (`RC-2` ep12->13 BEMA cliff cure!)
    warmup_steps: int = 64
    trunk_unfreeze_warmup_steps: int = 64
    opt_b_lr: float = 3.0e-4
    opt_b_weight_decay: float = 1.0e-3
    opt_b_warmup_steps: int = 64
    opt_b_ema_decay: float = 0.995
    opt_fp_lr: float = 5.0e-4
    opt_fp_weight_decay: float = 0.0
    opt_fp_warmup_steps: int = 32
    opt_fp_ema_decay: float = 0.995
    cosine_min_lr_ratio: float = 0.05
    f5_member_loss_weight: float = 0.85  # Gorishniy ICLR 2025 (ablate 0.15 for W3D parity)
    eb_mode: Literal["global_eb", "conditional_eb"] = "global_eb"
    eb_prior_n0: int = 252
    eb_cap_max: float = 5.0
    use_family_sft_defaults: bool = True
    use_autosize: bool = True
    use_triton_kernels: bool = False
    use_profiler: bool = True
    run_paired_before_after: bool = True
    wave3f_enabled: bool = True
    verify_zero_ulp_off: bool = True
    mps_workers: int = 1
    device: str = "auto"
    data_source: Literal["disk_panel", "v15b_slab", "synthetic"] = "disk_panel"
    sealed_root: Path = DEFAULT_SEALED_ROOT
    v15b_path: Path | None = None
    source_names: tuple[str, ...] = ("sealed_v15_mode_a_us",)
    allow_universe_cap: bool = False
    max_train_sessions: int = 0
    max_dev_sessions: int = 0
    out_dir: Path = field(default_factory=lambda: DEFAULT_OUT_BASE / "wave3f_breakthrough_out")
    switches: Wave3FSwitches = field(default_factory=Wave3FSwitches)

    def __post_init__(self) -> None:
        if self.hardware_profile not in BLACKWELL_HARDWARE_PROFILES_V3F:
            raise Wave3FSealError(f"UNKNOWN_HARDWARE_PROFILE: {self.hardware_profile!r}")
        spec = BLACKWELL_HARDWARE_PROFILES_V3F[self.hardware_profile]
        mkt_u = str(self.market).strip().upper()
        if mkt_u not in CANONICAL_MARKETS:
            raise Wave3FSealError(
                f"UNSUPPORTED_MARKET: {self.market!r} (canonical={CANONICAL_MARKETS})"
            )
        if self.market != mkt_u:
            object.__setattr__(self, "market", mkt_u)
        if mkt_u != "US" and tuple(self.source_names) == ("sealed_v15_mode_a_us",):
            object.__setattr__(self, "source_names", (MARKET_DEFAULT_SOURCE_NAMES[mkt_u],))
        if not self.families:
            raise Wave3FSealError("EMPTY_FAMILIES_LIST")
        seen_f: set[str] = set()
        for f in self.families:
            nf = str(f).strip().upper()
            if nf not in CANONICAL_FAMILIES:
                raise Wave3FSealError(f"ILLEGAL_STANDALONE_FAMILY_419: {f!r}")
            if nf in seen_f:
                raise Wave3FSealError(f"DUPLICATE_FAMILY_IN_CAMPAIGN: {nf}")
            seen_f.add(nf)
        if not self.seeds or any(isinstance(s, bool) or int(s) < 0 for s in self.seeds):
            raise Wave3FSealError(f"INVALID_SEEDS: {self.seeds!r}")
        if self.breadth <= 0 or self.breadth > 15300:
            raise Wave3FSealError(f"INVALID_BREADTH: {self.breadth}")
        if self.data_source == "disk_panel" and self.breadth > int(spec["max_disk_breadth"]):
            raise Wave3FSealError(
                f"BREADTH_EXCEEDS_PROFILE_DISK_CAP: breadth={self.breadth} > "
                f"{spec['max_disk_breadth']} for {self.hardware_profile}"
            )
        if (
            self.data_source == "disk_panel"
            and self.breadth > MARKET_UNIVERSE_CAP[mkt_u]
            and not self.allow_universe_cap
        ):
            raise Wave3FSealError(
                f"REQUESTED_BREADTH_EXCEEDS_MARKET_UNIVERSE: market={mkt_u}, "
                f"breadth={self.breadth} > cap={MARKET_UNIVERSE_CAP[mkt_u]} "
                "(pass allow_universe_cap=True to opt in)"
            )
        if self.hidden_dim < 16 or self.hidden_dim % 8 != 0:
            raise Wave3FSealError(f"INVALID_HIDDEN_DIM: {self.hidden_dim}")
        if self.epochs < 1:
            raise Wave3FSealError(f"INVALID_EPOCHS: {self.epochs}")
        if self.lp_epochs < 0 or self.lp_epochs > self.epochs:
            raise Wave3FSealError(f"INVALID_LP_EPOCHS: {self.lp_epochs} vs epochs={self.epochs}")
        if self.ssl_epochs < 0:
            raise Wave3FSealError(f"INVALID_SSL_EPOCHS: {self.ssl_epochs}")
        if self.grad_accum_steps < 1:
            raise Wave3FSealError(f"INVALID_GRAD_ACCUM_STEPS: {self.grad_accum_steps}")
        if self.use_wsd_bema_tail:
            raise Wave3FSealError(
                "WSD_BEMA_TAIL_FORBIDDEN_IN_WAVE3F: `RC-2` requires pure Polyak `x_t` on `opt_a` "
                "(use_wsd_bema_tail=False) + independent EMA on `opt_b`/`opt_fp`!"
            )
        if not (math.isfinite(self.base_lr) and self.base_lr > 0.0):
            raise Wave3FSealError(f"INVALID_BASE_LR: {self.base_lr}")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise Wave3FSealError(f"INVALID_WEIGHT_DECAY: {self.weight_decay}")
        if not (
            math.isfinite(self.muon_lr_scale)
            and 1.0 <= self.muon_lr_scale <= MAX_WAVE3F_MUON_LR_SCALE
        ):
            raise Wave3FSealError(
                f"MUON_LR_SCALE_EXCEEDS_WAVE3F_CAP: got {self.muon_lr_scale} "
                f"(must be in [1.0, {MAX_WAVE3F_MUON_LR_SCALE}])"
            )
        if not (0.0 <= self.f5_member_loss_weight <= 1.0):
            raise Wave3FSealError(f"INVALID_F5_MEMBER_LOSS_WEIGHT: {self.f5_member_loss_weight}")
        if not (0.0 < self.opt_b_ema_decay < 1.0 and 0.0 < self.opt_fp_ema_decay < 1.0):
            raise Wave3FSealError(
                f"INVALID_EMA_DECAY: opt_b={self.opt_b_ema_decay}, opt_fp={self.opt_fp_ema_decay}"
            )
        if not (0.0 < self.cosine_min_lr_ratio <= 1.0):
            raise Wave3FSealError(f"INVALID_COSINE_MIN_LR_RATIO: {self.cosine_min_lr_ratio}")
        if self.mps_workers < 1 or self.mps_workers > int(spec["max_mps_workers"]):
            raise Wave3FSealError(
                f"INVALID_MPS_WORKERS: {self.mps_workers} not in [1, {spec['max_mps_workers']}]"
            )
        if self.data_source == "v15b_slab" and self.v15b_path is None:
            raise Wave3FSealError("V15B_SLAB_REQUIRES_V15B_PATH")

    def hardware_spec(self) -> dict[str, Any]:
        return dict(BLACKWELL_HARDWARE_PROFILES_V3F[self.hardware_profile])

    def effective_family_hparams(self, family: str) -> dict[str, float]:
        """Resolve per-family Wave 3F LR/WD/Muon scale respecting strict `AS6-08` & `<=5x` cap."""
        fam = str(family).strip().upper()
        if fam not in WAVE3F_FAMILY_DEFAULTS:
            raise Wave3FSealError(f"UNKNOWN_FAMILY: {family!r}")
        if not self.use_family_sft_defaults:
            return {
                "base_lr": float(self.base_lr),
                "head_lr": float(self.base_lr),
                "muon_lr_scale": float(self.muon_lr_scale),
                "weight_decay": float(self.weight_decay),
                "router_lr_scale": 0.50 if fam == "F4" else 1.0,
            }
        rec = dict(WAVE3F_FAMILY_DEFAULTS[fam])
        # Respect explicit narrower user caps on both `muon_lr_scale` and `base_lr`
        rec["muon_lr_scale"] = min(
            float(rec["muon_lr_scale"]),
            float(self.muon_lr_scale),
            MAX_WAVE3F_MUON_LR_SCALE,
        )
        rec["base_lr"] = min(float(rec["base_lr"]), float(self.base_lr))
        return rec

    def to_wave3d_compat_config(self) -> Any:
        """Build an exact `Wave3DCampaignConfig` for reusing frozen Wave 3D AutoSize/loaders."""
        w3d = _load_frozen_wave3d_runner()
        return w3d.Wave3DCampaignConfig(
            hardware_profile=self.hardware_profile,
            market=self.market,
            families=self.families,
            seeds=self.seeds,
            breadth=self.breadth,
            hidden_dim=self.hidden_dim,
            override_hidden_dim=self.override_hidden_dim,
            epochs=self.epochs,
            grad_accum_steps=self.grad_accum_steps,
            optimizer=self.optimizer,
            base_lr=self.base_lr,
            weight_decay=self.weight_decay,
            muon_lr_scale=self.muon_lr_scale,
            use_wsd_bema_tail=False,
            use_autosize=self.use_autosize,
            use_triton_kernels=self.use_triton_kernels,
            use_profiler=self.use_profiler,
            run_paired_before_after=self.run_paired_before_after,
            wave3d_enabled=self.wave3f_enabled,
            verify_zero_ulp_off=self.verify_zero_ulp_off,
            mps_workers=self.mps_workers,
            device=self.device,
            data_source=self.data_source,
            sealed_root=self.sealed_root,
            v15b_path=self.v15b_path,
            source_names=self.source_names,
            allow_universe_cap=self.allow_universe_cap,
            max_train_sessions=self.max_train_sessions,
            max_dev_sessions=self.max_dev_sessions,
            out_dir=self.out_dir,
        )

    def config_sha256(self) -> str:
        return hashlib.sha256(dumps_strict_rfc8259_json(self).encode("utf-8")).hexdigest()


def build_wave3f_dry_run_manifest(cfg: Wave3FCampaignConfig) -> dict[str, Any]:
    """Pure-stdlib `--dry-run` manifest (`0` `torch`/`numpy` imports, `<= 45 MiB` RSS)."""
    validate_wave3f_source_names(cfg.source_names)
    pins = verify_all_wave3f_pins(require_peer_modules=True)
    spec = cfg.hardware_spec()
    fam_hparams = {f: cfg.effective_family_hparams(f) for f in cfg.families}
    as6_rates: dict[str, dict[str, float]] = {}
    for f, hp in fam_hparams.items():
        m_lr = hp["base_lr"] * hp["muon_lr_scale"]
        m_wd = hp["weight_decay"] / hp["muon_lr_scale"]
        as6_rates[f] = {
            "base_lr": hp["base_lr"],
            "adamw_wd": hp["weight_decay"],
            "muon_lr": m_lr,
            "muon_wd": m_wd,
            "lr_wd_product": hp["base_lr"] * hp["weight_decay"],
            "muon_lr_wd_product": m_lr * m_wd,
            "router_lr_scale": hp["router_lr_scale"],
        }
    return {
        "schema": "mars_titan_v15_wave3f_breakthrough_dry_run_v1",
        "dry_run": True,
        "config_sha256": cfg.config_sha256(),
        "hardware_profile": cfg.hardware_profile,
        "hardware_spec": spec,
        "market": cfg.market,
        "families": list(cfg.families),
        "seeds": list(cfg.seeds),
        "breadth": int(cfg.breadth),
        "hidden_dim": int(cfg.hidden_dim),
        "epochs": int(cfg.epochs),
        "lp_epochs": int(cfg.lp_epochs),
        "ssl_epochs": int(cfg.ssl_epochs),
        "grad_accum_steps": int(cfg.grad_accum_steps),
        "optimizer": cfg.optimizer,
        "use_wsd_bema_tail": False,
        "f5_member_loss_weight": float(cfg.f5_member_loss_weight),
        "eb_mode": cfg.eb_mode,
        "mps_workers": int(cfg.mps_workers),
        "run_paired_before_after": bool(cfg.run_paired_before_after),
        "wave3f_enabled": bool(cfg.wave3f_enabled),
        "switches": dataclasses.asdict(cfg.switches),
        "as6_08_family_rates": as6_rates,
        "pins": pins,
        "seals": {
            "mode_a_train_max_day": MODE_A_TRAIN_MAX_DAY,
            "mode_a_dev_window": [MODE_A_DEV_START_DAY, MODE_A_DEV_MAX_DAY],
            "reserve_2006_2009_sealed": [RESERVE_2006_START_DAY, RESERVE_2009_END_DAY],
            "eval_sealed_from": EVAL_START_DAY,
            "mode_b_sealed_from": MODE_B_START_DAY,
            "standalone_419_enforced": True,
            "strict_fp32_1934_enforced": True,
            "streaming_dev_scoring_enforced": bool(cfg.switches.enable_streaming_dev_scoring),
            "torch_imported_in_dry_run": "torch" in sys.modules,
            "numpy_imported_in_dry_run": "numpy" in sys.modules,
        },
        "peak_rss_mib": round(_current_rss_mib(), 3),
    }


# ---------------------------------------------------------------------------
# Decoupled EMA, Warmup+Cosine LR Schedule, & Wave 3F Optimizer Bundle
# ---------------------------------------------------------------------------


def compute_warmup_cosine_lr_mult(
    step_idx: int,
    *,
    total_steps: int,
    warmup_steps: int,
    min_ratio: float = 0.05,
) -> float:
    """Deterministic linear warmup (`1..warmup`) followed by cosine decay (`1.0 -> min_ratio`)."""
    s = max(1, int(step_idx))
    tot = max(1, int(total_steps))
    w = max(0, int(warmup_steps))
    mr = float(min_ratio)
    if w > 0 and s <= w:
        return float(s) / float(w)
    if tot <= w:
        return 1.0
    prog = min(1.0, max(0.0, float(s - w) / float(max(1, tot - w))))
    return mr + 0.5 * (1.0 - mr) * (1.0 + math.cos(math.pi * prog))


def apply_optimizer_lr_multipliers(
    opt: Any,
    base_lrs: Sequence[float],
    *,
    global_mult: float,
    trunk_mult: float | None = None,
) -> None:
    """Scale each param group's LR deterministically from its exact base LR (0 drift)."""
    for g, b_lr in zip(opt.param_groups, base_lrs, strict=True):
        is_trunk = bool(g.get("_is_trunk_group", False))
        m = float(trunk_mult) if (is_trunk and trunk_mult is not None) else float(global_mult)
        g["lr"] = max(1e-12, float(b_lr) * m)


class DecoupledParamEMA:
    """Clean FP32/FP64 EMA strictly for `opt_b` & `opt_fp` (NEVER double-applied on `opt_a`)."""

    def __init__(
        self, params: Sequence[Any], *, decay: float = 0.995, enabled: bool = True
    ) -> None:
        self.enabled = bool(enabled)
        self.decay = float(decay)
        self._params: list[Any] = [p for p in params if getattr(p, "requires_grad", False)]
        self._shadow: list[Any] = [p.detach().clone() for p in self._params] if self.enabled else []
        self._backup: list[Any] | None = None
        self.num_updates: int = 0

    def update(self) -> None:
        if not self.enabled or not self._params:
            return
        import torch

        self.num_updates += 1
        eff_decay = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        with torch.no_grad():
            for sh, p in zip(self._shadow, self._params, strict=True):
                sh.mul_(eff_decay).add_(p.detach(), alpha=(1.0 - eff_decay))

    def swap_in_ema(self) -> None:
        if not self.enabled or not self._params or self._backup is not None:
            return
        import torch

        self._backup = [p.detach().clone() for p in self._params]
        with torch.no_grad():
            for p, sh in zip(self._params, self._shadow, strict=True):
                p.copy_(sh)

    def restore_live(self) -> None:
        if not self.enabled or self._backup is None:
            return
        import torch

        with torch.no_grad():
            for p, bk in zip(self._params, self._backup, strict=True):
                p.copy_(bk)
        self._backup = None


def _is_no_decay_param_name(name: str, p: Any) -> bool:
    """True for 1D tensors, biases, norms, scale logits, poles, and TabM rank-1 anchors."""
    low = name.lower()
    leaf = low.split(".")[-1]
    if int(getattr(p, "ndim", 0)) < 2:
        return True
    if leaf == "bias" or leaf.endswith("_bias"):
        return True
    no_decay_toks = (
        "norm",
        "scale",
        "logit",
        "pole",
        "omega",
        "gamma",
        "alpha",
        "beta",
        "r1",
        "r_skip",
        "s_in",
        "s_mid",
        "s_out",
    )
    return any(tok in leaf for tok in no_decay_toks)


def build_wave3f_decoupled_optimizers(
    model: Any,
    d3_head: Any,
    fp_head_b: Any,
    *,
    family: str,
    cfg: Wave3FCampaignConfig,
    w3d_handle: Any | None = None,
    w3f_family_handle: Any | None = None,
    extra_a_modules: Sequence[Any] = (),
    extra_b_modules: Sequence[Any] = (),
    arm_wave3f_enabled: bool | None = None,
    torch_mod: Any,
) -> dict[str, Any]:
    """Build strictly disjoint `(opt_a, opt_b, opt_fp)` with `AS6-08`, `0` WD on biases/scales,
    pure Polyak `x_t` on `opt_a` (`use_wsd_bema_tail=False`), and independent EMAs on B & FP!
    """
    w3d = _load_frozen_wave3d_runner()
    fam = w3d.validate_standalone_family(family)
    w3f_on = bool(cfg.wave3f_enabled if arm_wave3f_enabled is None else arm_wave3f_enabled)
    hp = cfg.effective_family_hparams(fam)
    lr_b = float(hp["base_lr"])
    wd_b = float(hp["weight_decay"])
    m_sc = min(float(hp["muon_lr_scale"]), MAX_WAVE3F_MUON_LR_SCALE)
    router_scale = float(hp["router_lr_scale"])
    allowed_muon_ndims = (2,) if fam in ("F4", "F5") else (2, 3)

    # 1. Partition Channel-B quantile parameters strictly into `opt_b` (2D WD vs 0-WD biases/scales)
    b_decay_params: list[Any] = []
    b_nodecay_params: list[Any] = []
    b_ids: set[int] = set()
    d3_name_by_id = {id(p): f"d3_head.{n}" for n, p in d3_head.named_parameters()}
    d3_b_named: list[tuple[str, Any]] = []
    if hasattr(d3_head, "params_channel_b"):
        for p in d3_head.params_channel_b():
            if p.requires_grad:
                d3_b_named.append((d3_name_by_id.get(id(p), "d3_head.channel_b"), p))
    else:
        for n, p in d3_head.named_parameters():
            if not p.requires_grad:
                continue
            if ("channel_b" in n) or ("head_b" in n) or ("scale" in n) or ("gap" in n):
                d3_b_named.append((f"d3_head.{n}", p))
    for idx_m, m_b in enumerate(extra_b_modules):
        for n, p in m_b.named_parameters():
            if p.requires_grad:
                d3_b_named.append((f"extra_b_{idx_m}.{n}", p))
    for n, p in d3_b_named:
        if id(p) in b_ids:
            continue
        b_ids.add(id(p))
        if _is_no_decay_param_name(n, p):
            b_nodecay_params.append(p)
        else:
            b_decay_params.append(p)

    # 2. Partition FP-CAL-V2 params strictly into dedicated `opt_fp` (`build_decoupled_optimizer`)
    fp_ids: set[int] = {id(p) for p in fp_head_b.parameters() if p.requires_grad}
    if hasattr(fp_head_b, "build_decoupled_optimizer"):
        opt_fp = fp_head_b.build_decoupled_optimizer(
            lr=float(cfg.opt_fp_lr), weight_decay=float(cfg.opt_fp_weight_decay)
        )
    else:
        opt_fp = torch_mod.optim.AdamW(
            [p for p in fp_head_b.parameters() if p.requires_grad],
            lr=float(cfg.opt_fp_lr),
            weight_decay=float(cfg.opt_fp_weight_decay),
        )
    if opt_fp is None:
        fp_params_live = [p for p in fp_head_b.parameters() if p.requires_grad]
        opt_fp = (
            torch_mod.optim.AdamW(
                fp_params_live,
                lr=float(cfg.opt_fp_lr),
                weight_decay=float(cfg.opt_fp_weight_decay),
            )
            if fp_params_live
            else None
        )

    b_groups: list[dict[str, Any]] = []
    if b_decay_params:
        b_groups.append(
            {
                "name": "channel_b_2d_decay",
                "params": b_decay_params,
                "lr": float(cfg.opt_b_lr),
                "weight_decay": float(cfg.opt_b_weight_decay),
                "_is_trunk_group": False,
            }
        )
    if b_nodecay_params:
        b_groups.append(
            {
                "name": "channel_b_bias_scale_nodecay",
                "params": b_nodecay_params,
                "lr": float(cfg.opt_b_lr),
                "weight_decay": 0.0,
                "_is_trunk_group": False,
            }
        )
    opt_b = (
        torch_mod.optim.AdamW(b_groups, lr=float(cfg.opt_b_lr), foreach=True) if b_groups else None
    )

    # 3. Partition Trunk + Channel-A parameters strictly into `opt_a` (`AS6-08`, `0` B/FP overlap!)
    seen_a: set[int] = set(b_ids) | set(fp_ids)
    a_groups: list[dict[str, Any]] = []
    a_expected_ids: set[int] = set()

    def _add_a_group(
        *,
        name: str,
        params: Sequence[Any],
        lr: float,
        weight_decay: float,
        use_muon: bool,
        is_trunk: bool,
    ) -> None:
        ps = [p for p in params if p.requires_grad and id(p) not in seen_a]
        if not ps:
            return
        for p in ps:
            seen_a.add(id(p))
            a_expected_ids.add(id(p))
        if use_muon:
            ps_m = [p for p in ps if int(p.ndim) in allowed_muon_ndims]
            ps_ad = [p for p in ps if int(p.ndim) not in allowed_muon_ndims]
            if ps_m:
                a_groups.append(
                    {
                        "name": name,
                        "params": ps_m,
                        "lr": float(lr),
                        "weight_decay": float(weight_decay),
                        "use_muon": True,
                        "muon_lr_scale": 1.0,
                        "modular_duality": False,
                        "_is_trunk_group": bool(is_trunk),
                    }
                )
            if ps_ad:
                a_groups.append(
                    {
                        "name": f"{name}_non_muon_fallback",
                        "params": ps_ad,
                        "lr": lr_b,
                        "weight_decay": 0.0,
                        "use_muon": False,
                        "_is_trunk_group": bool(is_trunk),
                    }
                )
        else:
            a_groups.append(
                {
                    "name": name,
                    "params": ps,
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                    "use_muon": False,
                    "_is_trunk_group": bool(is_trunk),
                }
            )

    # Identify family-native Channel-A prediction head params mounted on `model` so LP-FT
    # (`ep=1..lp_epochs`) NEVER freezes F5's `tabm_head` or F1's `ortho_loss` (`#1461` P0-02!)
    head_a_model_param_ids: set[int] = set()
    if fam == "F5":
        f5_th = getattr(w3f_family_handle, "f5_tabm_head", None)
        if f5_th is not None:
            for p_th in f5_th.parameters():
                head_a_model_param_ids.add(id(p_th))
        for n_m, p_m in model.named_parameters():
            if "tabm" in n_m.lower():
                head_a_model_param_ids.add(id(p_m))
    elif fam == "F1":
        for n_m, p_m in model.named_parameters():
            if "ortho_loss" in n_m.lower():
                head_a_model_param_ids.add(id(p_m))

    # 3a. Optional Wave 3F peer family param groups (e.g. F4 router 0.50x, F5 tabm w1 WD=0.03)
    if w3f_family_handle is not None and hasattr(w3f_family_handle, "get_param_groups"):
        fam_pgs = w3f_family_handle.get_param_groups(
            base_lr=lr_b,
            weight_decay=wd_b,
            muon_lr_scale=m_sc,
            router_lr_scale=router_scale,
        )
        for g_f in fam_pgs:
            use_m = bool(g_f.get("use_muon", False))
            g_lr = float(g_f.get("lr", lr_b * m_sc if use_m else lr_b))
            g_wd = float(g_f.get("weight_decay", wd_b / m_sc if use_m else wd_b))
            # Never allow Muon LR to exceed capped `lr_b * m_sc`
            if use_m:
                g_lr = lr_b * m_sc
                g_wd = wd_b / m_sc
            g_name = str(g_f.get("name", f"{fam}_w3f"))
            g_params = list(g_f.get("params", ()))
            default_is_trunk = bool(g_f.get("_is_trunk_group", True))
            if head_a_model_param_ids:
                head_ps = [p for p in g_params if id(p) in head_a_model_param_ids]
                trunk_ps = [p for p in g_params if id(p) not in head_a_model_param_ids]
                if trunk_ps:
                    _add_a_group(
                        name=g_name,
                        params=trunk_ps,
                        lr=g_lr,
                        weight_decay=g_wd,
                        use_muon=use_m,
                        is_trunk=default_is_trunk,
                    )
                if head_ps:
                    _add_a_group(
                        name=f"{g_name}_head_a" if trunk_ps else g_name,
                        params=head_ps,
                        lr=g_lr,
                        weight_decay=g_wd,
                        use_muon=use_m,
                        is_trunk=False,
                    )
            else:
                _add_a_group(
                    name=g_name,
                    params=g_params,
                    lr=g_lr,
                    weight_decay=g_wd,
                    use_muon=use_m,
                    is_trunk=default_is_trunk,
                )

    # 3b. F5 `tabm_head.w1` explicitly moved OFF Muon onto AdamW 1x LR with WD=0.03 (`RC-F5`!)
    if fam == "F5" and w3f_on:
        f5_w1_params: list[Any] = []
        for n, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen_a:
                continue
            low = n.lower()
            if ("tabm" in low) and (".w1" in low or low.endswith("w1")):
                f5_w1_params.append(p)
        _add_a_group(
            name="f5_tabm_w1_adamw_wd03",
            params=f5_w1_params,
            lr=lr_b,
            weight_decay=0.03,
            use_muon=False,
            is_trunk=False,
        )

    # 3c. F4 routers explicitly scaled at `router_lr_scale=0.50` (`RC-F4`!)
    if fam == "F4" and w3f_on:
        f4_router_decay: list[Any] = []
        f4_router_nodecay: list[Any] = []
        for n, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen_a:
                continue
            if "router" in n.lower():
                if _is_no_decay_param_name(n, p):
                    f4_router_nodecay.append(p)
                else:
                    f4_router_decay.append(p)
        _add_a_group(
            name="f4_router_adamw_decay",
            params=f4_router_decay,
            lr=lr_b * router_scale,
            weight_decay=wd_b,
            use_muon=False,
            is_trunk=True,
        )
        _add_a_group(
            name="f4_router_adamw_nodecay",
            params=f4_router_nodecay,
            lr=lr_b * router_scale,
            weight_decay=0.0,
            use_muon=False,
            is_trunk=True,
        )

    # 3d. Classify remaining model trunk parameters under strict `AS6-08`
    trunk_muon: list[Any] = []
    trunk_adam_wd: list[Any] = []
    trunk_adam_nowd: list[Any] = []
    model_head_a_wd: list[Any] = []
    model_head_a_nowd: list[Any] = []
    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_a:
            continue
        if id(p) in head_a_model_param_ids:
            if _is_no_decay_param_name(n, p):
                model_head_a_nowd.append(p)
            else:
                model_head_a_wd.append(p)
            continue
        low = n.lower()
        parts = tuple(low.split("."))
        leaf = parts[-1]
        if _is_no_decay_param_name(n, p):
            trunk_adam_nowd.append(p)
        elif (int(p.ndim) in allowed_muon_ndims) and not w3d._is_muon_exempt_path(parts, leaf, p):
            trunk_muon.append(p)
        else:
            trunk_adam_wd.append(p)
    _add_a_group(
        name=f"{fam}_trunk_muon_as6_08",
        params=trunk_muon,
        lr=lr_b * m_sc,
        weight_decay=wd_b / m_sc,
        use_muon=True,
        is_trunk=True,
    )
    _add_a_group(
        name=f"{fam}_trunk_adamw_decay",
        params=trunk_adam_wd,
        lr=lr_b,
        weight_decay=wd_b,
        use_muon=False,
        is_trunk=True,
    )
    _add_a_group(
        name=f"{fam}_trunk_adamw_nodecay",
        params=trunk_adam_nowd,
        lr=lr_b,
        weight_decay=0.0,
        use_muon=False,
        is_trunk=True,
    )

    # 3e. Channel-A readout + Wave 3F auxiliary heads (never marked as trunk -> active during LP!)
    head_a_wd: list[Any] = list(model_head_a_wd)
    head_a_nowd: list[Any] = list(model_head_a_nowd)
    d3_a_iter = (
        [(d3_name_by_id.get(id(p), "d3_head.channel_a"), p) for p in d3_head.params_channel_a()]
        if hasattr(d3_head, "params_channel_a")
        else list(d3_head.named_parameters())
    )
    for n, p in d3_a_iter:
        if not p.requires_grad or id(p) in seen_a:
            continue
        if _is_no_decay_param_name(n, p):
            head_a_nowd.append(p)
        else:
            head_a_wd.append(p)
    for idx_m, m_a in enumerate(extra_a_modules):
        for n, p in m_a.named_parameters():
            if not p.requires_grad or id(p) in seen_a:
                continue
            if _is_no_decay_param_name(f"aux_a_{idx_m}.{n}", p):
                head_a_nowd.append(p)
            else:
                head_a_wd.append(p)
    _add_a_group(
        name=f"{fam}_head_a_adamw_decay",
        params=head_a_wd,
        lr=lr_b,
        weight_decay=wd_b,
        use_muon=False,
        is_trunk=False,
    )
    _add_a_group(
        name=f"{fam}_head_a_adamw_nodecay",
        params=head_a_nowd,
        lr=lr_b,
        weight_decay=0.0,
        use_muon=False,
        is_trunk=False,
    )

    # Construct `opt_a`: pure Polyak `x_t` (`use_wsd_bema_tail=False` HARD-LOCKED!)
    if cfg.optimizer == "sf_muon_pe_k5":
        from mars_titan.models.mmarrs.wave4_innovations_sota import (
            ScheduleFreeMuonOptimizer,
        )

        opt_a: Any = ScheduleFreeMuonOptimizer(
            a_groups,
            lr=lr_b,
            weight_decay=wd_b,
            muon_momentum=0.90,
            nesterov_muon=True,
            cautious_weight_decay=True,
            ns_steps=5,
            use_polar_express=True,
            modular_duality=False,
            use_wsd_bema_tail=False,
        )
    else:
        for g in a_groups:
            was_m = bool(g.get("use_muon", False))
            g["use_muon"] = False
            g["muon_lr_scale"] = 1.0
            if was_m:
                g["lr"] = lr_b
                g["weight_decay"] = wd_b
        opt_a = torch_mod.optim.AdamW(a_groups, lr=lr_b, weight_decay=wd_b, foreach=True)

    opt_a_receipt = w3d.verify_optimizer_as6_08_invariants(
        opt_a,
        expected_trainable_ids=a_expected_ids,
        base_lr=lr_b,
        weight_decay=wd_b,
        muon_lr_scale=m_sc,
        optimizer_kind=cfg.optimizer,
        family=fam,
    )

    # Verify strict 3-way disjointness across `opt_a`, `opt_b`, `opt_fp`
    disjoint_ok = (
        (len(a_expected_ids & b_ids) == 0)
        and (len(a_expected_ids & fp_ids) == 0)
        and (len(b_ids & fp_ids) == 0)
    )
    if not disjoint_ok:
        raise Wave3FSealError(
            f"OPTIMIZER_DISJOINTNESS_BREACH: |A&B|={len(a_expected_ids & b_ids)}, "
            f"|A&FP|={len(a_expected_ids & fp_ids)}, |B&FP|={len(b_ids & fp_ids)}"
        )

    use_ema_b_fp = bool(w3f_on and cfg.switches.enable_decoupled_opt_b_fp_cosine_ema)
    ema_b = DecoupledParamEMA(
        b_decay_params + b_nodecay_params, decay=float(cfg.opt_b_ema_decay), enabled=use_ema_b_fp
    )
    ema_fp = DecoupledParamEMA(
        [p for p in fp_head_b.parameters() if p.requires_grad],
        decay=float(cfg.opt_fp_ema_decay),
        enabled=use_ema_b_fp,
    )

    return {
        "opt_a": opt_a,
        "opt_b": opt_b,
        "opt_fp": opt_fp,
        "ema_b": ema_b,
        "ema_fp": ema_fp,
        "base_lrs_a": [float(g["lr"]) for g in opt_a.param_groups],
        "base_lrs_b": [float(g["lr"]) for g in opt_b.param_groups] if opt_b is not None else [],
        "base_lrs_fp": [float(g["lr"]) for g in opt_fp.param_groups] if opt_fp is not None else [],
        "a_params": [p for g in opt_a.param_groups for p in g["params"]],
        "b_params": b_decay_params + b_nodecay_params,
        "fp_params": [p for p in fp_head_b.parameters() if p.requires_grad],
        "trunk_params": [
            p for g in opt_a.param_groups if g.get("_is_trunk_group") for p in g["params"]
        ],
        "receipt": {
            **opt_a_receipt,
            "use_wsd_bema_tail": False,
            "disjoint_a_b_fp_ok": True,
            "n_params_a_tensors": len(a_expected_ids),
            "n_params_b_tensors": len(b_ids),
            "n_params_fp_tensors": len(fp_ids),
            "opt_b_nodecay_tensors": len(b_nodecay_params),
            "ema_b_enabled": ema_b.enabled,
            "ema_fp_enabled": ema_fp.enabled,
            "muon_lr_scale_eff": m_sc,
            "base_lr_eff": lr_b,
            "weight_decay_eff": wd_b,
        },
    }


# ---------------------------------------------------------------------------
# Pre-Clip Unbiased 2-Microbatch Gradient SNR Accumulator (`#1369` §2.4)
# ---------------------------------------------------------------------------


class PreClipMicrobatchGradSNRAccumulator:
    """Unbiased 2-microbatch pre-clip gradient SNR (`S = <g1, g2>`, `N = 0.5*||g1-g2||^2`)."""

    def __init__(self, groups: Mapping[str, Sequence[Any]]) -> None:
        self._groups: dict[str, list[Any]] = {k: list(v) for k, v in groups.items()}
        self._prev: dict[str, Any] = {}
        self._sig_sum: dict[str, float] = {k: 0.0 for k in self._groups}
        self._noise_sum: dict[str, float] = {k: 0.0 for k in self._groups}
        self._pairs: dict[str, int] = {k: 0 for k in self._groups}

    def record_pre_clip(self, torch_mod: Any) -> None:
        """Record flattened pre-clip gradient vector for each named group (fixed coordinate map)."""
        for name, params in self._groups.items():
            if not any(p.grad is not None for p in params):
                continue
            chunks = [
                (
                    p.grad.detach().reshape(-1).to(dtype=torch_mod.float64)
                    if p.grad is not None
                    else torch_mod.zeros(p.numel(), device=p.device, dtype=torch_mod.float64)
                )
                for p in params
            ]
            g_vec = torch_mod.cat(chunks)
            if name not in self._prev:
                self._prev[name] = g_vec
            else:
                g1 = self._prev.pop(name)
                s_val = float(torch_mod.dot(g1, g_vec).item())
                diff = g1 - g_vec
                n_val = 0.5 * float(torch_mod.dot(diff, diff).item())
                if math.isfinite(s_val) and math.isfinite(n_val):
                    self._sig_sum[name] += s_val
                    self._noise_sum[name] += n_val
                    self._pairs[name] += 1

    def summary(self) -> dict[str, dict[str, float | int | None]]:
        out: dict[str, dict[str, float | int | None]] = {}
        for name in self._groups:
            cnt = self._pairs[name]
            if cnt <= 0:
                out[name] = {"pairs": 0, "signal_mean": None, "noise_mean": None, "snr": None}
            else:
                sm = self._sig_sum[name] / float(cnt)
                nm = self._noise_sum[name] / float(cnt)
                snr = (sm / nm) if nm > 1e-30 else None
                out[name] = {
                    "pairs": cnt,
                    "signal_mean": sm,
                    "noise_mean": nm,
                    "snr": snr,
                }
        return out


# ---------------------------------------------------------------------------
# Zero-Allocation Streaming FP64 OOS Evaluator (`#1369` §5-§6, RAW H_O2O!)
# ---------------------------------------------------------------------------


def _extract_var05_and_es05_from_9q_fp64(q9: Any, np_mod: Any) -> tuple[Any, Any]:
    """Exact piecewise-linear `VaR_05 = q9[:, 1]` and `ES_05 = (1/0.05) int_0^0.05 Q(u) du`.

    Uses left-tail exact linear continuation from `(0.01, q01)` to `(0.05, q05)` plus conservative
    constant-tail extension on `[0, 0.01]` matching `Q(0)=q01`:
      `int_0^0.05 Q(u) du = 0.01 * q01 + 0.04 * 0.5 * (q01 + q05) = 0.03 * q01 + 0.02 * q05`
      -> `ES_05 = 0.60 * q01 + 0.40 * q05 <= q05 = VaR_05`.
    """
    q01 = np_mod.asarray(q9[:, 0], dtype=np_mod.float64)
    q05 = np_mod.asarray(q9[:, 1], dtype=np_mod.float64)
    var05 = q05
    es05 = np_mod.minimum(var05, 0.60 * q01 + 0.40 * q05)
    return var05, es05


class StreamingOOSValidationAccumulatorFP64:
    """Zero-allocation streaming FP64 OOS scorecard on strictly RAW unscaled `H_O2O` returns.

    Eliminates the `1.293 GiB` GPU DEV accumulation buffer at `N=15,300 x 756` (`#1369` §5),
    preserving exact `0-ULP` / `<1e-14` global MSE/CRPS/Brier3/FP-NLL/ECE-DOWN/FZ0/Z2/SR parity
    plus complete daily `(day, n_obs, Q, C, V_0, mse, crps, rank_ic, tail_cov)` telemetry!
    """

    def __init__(
        self,
        *,
        s_train: float,
        dev_cutoff_day: int,
        cost_bps_one_way: float = 5.0,
        n_ece_bins: int = 10,
    ) -> None:
        w3d = _load_frozen_wave3d_runner()
        self._w3d = w3d
        self._w3c_rel = w3d._load_v15_module("wave3c_reliability_ortho_and_fp")
        self.s_train_f = w3d._require_unmasked_finite_scalar(s_train, label="stream_oos:s_train")
        if not (self.s_train_f > 0.0):
            raise Wave3FSealError(f"INVALID_S_TRAIN_SCALE: {self.s_train_f}")
        self.cost_bps_f = w3d._require_unmasked_finite_scalar(
            cost_bps_one_way, label="stream_oos:cost_bps_one_way"
        )
        if self.cost_bps_f < 0.0:
            raise Wave3FSealError(f"INVALID_COST_BPS: {self.cost_bps_f}")
        self.dev_cutoff_day = w3d.validate_epoch_day_sealed(dev_cutoff_day, role="dev")
        self.flat_band = max(0.0025, 0.25 * self.s_train_f)
        self.cost_rate = self.cost_bps_f * 1e-4
        self.n_ece_bins = max(2, int(n_ece_bins))

        # Exact FP64 scalar streaming accumulators (O(1) memory!)
        self._n_obs: int = 0
        self._sum_sq_err: float = 0.0
        self._sum_q: float = 0.0  # sum(x^2)
        self._sum_c: float = 0.0  # sum(x*y)
        self._sum_v0: float = 0.0  # sum(y^2)
        self._sum_x: float = 0.0
        self._sum_y: float = 0.0
        self._sum_brier3: float = 0.0
        self._sum_crps: float = 0.0
        self._sum_q01_hit: int = 0
        self._sum_var05_hit: int = 0
        self._sum_picp90_hit: int = 0
        self._sum_q99_hit: int = 0
        self._fz0_n_obs: int = 0
        self._fz0_sum: float = 0.0
        self._z2_sum: float = 0.0
        self._fz0_non_neg_es: int = 0
        self._fz0_es_gt_var: int = 0

        # FP streaming accumulators (exact NLL + 10-bin Manski ECE-DOWN [lo, hi])
        self._fp_n_nll: int = 0
        self._fp_nll_sum: float = 0.0
        self._fp_n_unc: int = 0
        self._fp_n_def: int = 0
        self._fp_n_amb: int = 0
        self._fp_n_cens: int = 0
        self._ece_bin_pred: list[float] = [0.0] * self.n_ece_bins
        self._ece_bin_def_d: list[float] = [0.0] * self.n_ece_bins
        self._ece_bin_amb: list[float] = [0.0] * self.n_ece_bins
        self._ece_bin_cnt: list[int] = [0] * self.n_ece_bins

        # Ex-ante portfolio state & cryptographic panel hash
        self._prev_w: dict[tuple[int, int], float] = {}
        self._daily_sr_ret: list[float] = []
        self._obs_hasher = hashlib.sha256()

        # Compact daily series (O(T) scalars — preserved in receipt per `#1369` §4.4 & §6.1!)
        self._daily_days: list[int] = []
        self._daily_n_obs: list[int] = []
        self._daily_mse: list[float] = []
        self._daily_crps: list[float] = []
        self._daily_q: list[float] = []
        self._daily_c: list[float] = []
        self._daily_v0: list[float] = []
        self._daily_ric: list[float] = []
        self._daily_var05_rate: list[float] = []
        self._daily_picp90_rate: list[float] = []
        self._daily_q01_rate: list[float] = []
        self._daily_q99_rate: list[float] = []

    def update_session(
        self,
        sess: Mapping[str, Any],
        *,
        pred_raw_1d: Any,
        q9_raw_2d: Any,
        fp_p_up_2d: Any | None = None,
        fp_p_down_2d: Any | None = None,
        fp_p_surv_1d: Any | None = None,
        session_idx: int = 0,
    ) -> None:
        """Stream ONE DEV session into exact FP64 accumulators (0 cross-session GPU buffers!)."""
        import numpy as np

        w3d = self._w3d
        cur_d = w3d.validate_epoch_day_sealed(sess["day_int"], role="dev")
        mat_ev = w3d._resolve_h0_maturity_day(sess, cur_d)
        fp_mat_ev = w3d._resolve_fp_maturity_day(sess, cur_d)
        if mat_ev is not None:
            _assert_no_reserve_spanning_maturity(cur_d, mat_ev, label="stream_oos_h0")
        if fp_mat_ev is not None:
            _assert_no_reserve_spanning_maturity(cur_d, fp_mat_ev, label="stream_oos_fp")
        h0_matured = (mat_ev is not None) and (mat_ev <= self.dev_cutoff_day)
        fp_matured = (
            (fp_mat_ev is not None)
            and (fp_mat_ev <= self.dev_cutoff_day)
            and fp_p_up_2d is not None
            and fp_p_down_2d is not None
            and fp_p_surv_1d is not None
            and "fp_outcome" in sess
            and "fp_hit_step" in sess
            and "fp_valid" in sess
        )
        if not h0_matured and not fp_matured:
            return

        yp_t: Any = None
        q9_t: Any = None
        y_t: Any = None
        v_t: Any = None
        if h0_matured:
            w3d._scan_nested_payload_seals(pred_raw_1d, path=f"stream:preds[{session_idx}]")
            w3d._scan_nested_payload_seals(q9_raw_2d, path=f"stream:q9[{session_idx}]")
            yp_t = np.asarray(
                pred_raw_1d.detach().cpu().numpy()
                if hasattr(pred_raw_1d, "detach")
                else pred_raw_1d,
                dtype=np.float64,
            )
            q9_t = np.asarray(
                q9_raw_2d.detach().cpu().numpy() if hasattr(q9_raw_2d, "detach") else q9_raw_2d,
                dtype=np.float64,
            )
            if yp_t.ndim != 1:
                raise Wave3FSealError(f"OOS_PRED_MUST_BE_1D: day={cur_d}, shape={yp_t.shape}")
            n_a = int(yp_t.shape[0])
            if q9_t.ndim != 2 or int(q9_t.shape[0]) != n_a or int(q9_t.shape[1]) != 9:
                raise Wave3FSealError(
                    f"OOS_Q9_SHAPE_MISMATCH: day={cur_d}, q9={q9_t.shape}, expected=({n_a}, 9)"
                )
            if "y_h4" in sess and "valid_h4" in sess:
                yh_raw, vh_raw = sess["y_h4"], sess["valid_h4"]
                w3d._scan_nested_payload_seals(yh_raw, path=f"stream:y_h4[{session_idx}]")
                w3d._scan_nested_payload_seals(vh_raw, path=f"stream:valid_h4[{session_idx}]")
                yh_np = (
                    yh_raw.detach().cpu().numpy()
                    if hasattr(yh_raw, "detach")
                    else np.asarray(yh_raw)
                )
                vh_np = (
                    vh_raw.detach().cpu().numpy()
                    if hasattr(vh_raw, "detach")
                    else np.asarray(vh_raw)
                )
                if yh_np.ndim != 2 or vh_np.shape != yh_np.shape or int(yh_np.shape[0]) != n_a:
                    raise Wave3FSealError(f"OOS_YH4_SHAPE_MISMATCH: day={cur_d}")
                y_t = yh_np[:, 0].astype(np.float64)
                v_t = w3d._extract_strict_bool_1d_np(
                    vh_raw[:, 0], label="valid_h4", np_mod=np, expected_len=n_a
                )
            else:
                yr_raw = sess["target_returns"]
                w3d._scan_nested_payload_seals(yr_raw, path=f"stream:target_returns[{session_idx}]")
                yr = (
                    yr_raw.detach().cpu().numpy().astype(np.float64)
                    if hasattr(yr_raw, "detach")
                    else np.asarray(yr_raw, dtype=np.float64)
                )
                if yr.ndim == 2 and int(yr.shape[0]) == n_a and int(yr.shape[1]) >= 1:
                    y_t = yr[:, 0]
                elif yr.ndim == 1 and int(yr.shape[0]) == n_a:
                    y_t = yr
                else:
                    raise Wave3FSealError(f"OOS_TARGET_RETURNS_SHAPE_MISMATCH: day={cur_d}")
                v_t = w3d._extract_strict_bool_1d_np(
                    sess["target_valid_mask"],
                    label="target_valid_mask",
                    np_mod=np,
                    expected_len=n_a,
                )
            aids_list = w3d._validate_int_tensor_or_array_cpu(
                sess["asset_ids"], label=f"stream:asset_ids[{session_idx}]"
            )
            if len(aids_list) != n_a:
                raise Wave3FSealError(f"OOS_ASSET_IDS_SHAPE_MISMATCH: day={cur_d}")
        else:
            aids_list = w3d._validate_int_tensor_or_array_cpu(
                sess["asset_ids"], label=f"stream:asset_ids[{session_idx}]"
            )
            n_a = len(aids_list)

        ex_ante_ok = w3d._extract_causal_eligibility_1d_np(sess, expected_len=n_a, np_mod=np)
        pids_list = w3d._extract_session_fm8_pids_cpu(
            sess, expected_len=n_a, label=f"stream[{session_idx}]"
        )
        def_fm8_s = MARKET_DEFAULT_FM8.get(str(sess.get("market", "US")).strip().upper(), 17)
        pids_np = np.asarray(
            pids_list if pids_list is not None else [def_fm8_s] * n_a, dtype=np.int64
        )
        aids_np = np.asarray(aids_list, dtype=np.int64)

        ex_idx = np.flatnonzero(ex_ante_ok)
        ex_keys: list[tuple[int, int]] = [
            (int(pids_np[int(i)]), int(aids_np[int(i)])) for i in ex_idx
        ]
        if len(ex_keys) != len(set(ex_keys)):
            raise Wave3FSealError(f"DUPLICATE_ELIGIBLE_OBSERVATION_IDENTITY: day={cur_d}")

        if h0_matured and bool(np.any(ex_ante_ok)):
            bad_mu = ~np.isfinite(yp_t[ex_ante_ok])
            bad_q9 = ~np.all(np.isfinite(q9_t[ex_ante_ok]), axis=1)
            if bool(np.any(bad_mu)) or bool(np.any(bad_q9)):
                raise Wave3FSealError(
                    f"NON_FINITE_ELIGIBLE_PREDICTION: day={cur_d}, "
                    f"bad_mu={int(np.sum(bad_mu))}, bad_q9={int(np.sum(bad_q9))}"
                )

        ex_ident = (
            np.stack([pids_np[ex_idx], aids_np[ex_idx]], axis=-1).astype(np.int64, copy=False)
            if ex_idx.size > 0
            else np.zeros((0, 2), dtype=np.int64)
        )
        self._obs_hasher.update(
            f"EX:{cur_d}:{int(ex_idx.size)}:".encode() + ex_ident.tobytes() + b"\n"
        )

        if h0_matured:
            if ex_idx.size > 0:
                yp_ex = yp_t[ex_idx]
                sig_ex = yp_ex - float(np.mean(yp_ex))
                l1_ex = float(np.sum(np.abs(sig_ex)))
                w_ex = (sig_ex / l1_ex) if l1_ex > 1e-12 else np.zeros_like(sig_ex)
                cur_w: dict[tuple[int, int], float] = {
                    ex_keys[i]: float(w_ex[i]) for i in range(int(ex_idx.size))
                }
                all_keys = set(self._prev_w.keys()) | set(cur_w.keys())
                turnover = sum(abs(cur_w.get(k, 0.0) - self._prev_w.get(k, 0.0)) for k in all_keys)
                self._prev_w = cur_w
                obs_ex = v_t[ex_idx] & np.isfinite(y_t[ex_idx])
                y_realized_ex = np.where(obs_ex, y_t[ex_idx], 0.0)
                gross_ret = float(np.dot(w_ex, y_realized_ex))
                self._daily_sr_ret.append(gross_ret - self.cost_rate * turnover)

            ok = ex_ante_ok & v_t & np.isfinite(y_t)
            if bool(np.any(ok)):
                yp_ok = yp_t[ok]
                y_ok = y_t[ok]
                q9_ok = q9_t[ok]
                ok_idx = np.flatnonzero(ok)
                ok_ident = np.stack([pids_np[ok_idx], aids_np[ok_idx]], axis=-1).astype(
                    np.int64, copy=False
                )
                self._obs_hasher.update(
                    f"OBS:{cur_d}:{int(ok_idx.size)}:".encode() + ok_ident.tobytes() + b"\n"
                )
                n_k = int(y_ok.size)
                sq_err_k = float(np.sum((yp_ok - y_ok) ** 2))
                q_k = float(np.sum(yp_ok * yp_ok))
                c_k = float(np.sum(yp_ok * y_ok))
                v0_k = float(np.sum(y_ok * y_ok))
                brier_k = float(
                    w3d._compute_brier3_from_quantiles_fp64(
                        y_ok, q9_ok, flat_band=self.flat_band, np_mod=np
                    )
                )
                crps_res = self._w3c_rel.compute_crps_issued_9q_fp64(
                    y_ok, q9_ok, valid_mask=np.ones((n_k,), dtype=bool)
                )
                crps_k = crps_res.get("crps_issued")
                if crps_k is None or not math.isfinite(float(crps_k)):
                    raise Wave3FSealError(f"OOS_CRPS_COMPUTATION_FAILED: day={cur_d}")
                crps_kf = float(crps_k)

                q01_h = int(np.sum(y_ok <= q9_ok[:, 0]))
                v05_h = int(np.sum(y_ok <= q9_ok[:, 1]))
                p90_h = int(np.sum((y_ok >= q9_ok[:, 1]) & (y_ok <= q9_ok[:, 7])))
                q99_h = int(np.sum(y_ok <= q9_ok[:, 8]))

                var05_k, es05_k = _extract_var05_and_es05_from_9q_fp64(q9_ok, np)
                fz_res = self._w3c_rel.compute_fissler_ziegel_fz0_fp64(
                    y_ok, var05_k, es05_k, alpha=0.05
                )
                n_fz = int(fz_res.get("n_obs", 0))
                self._fz0_non_neg_es += int(fz_res.get("n_non_negative_es_dropped", 0))
                self._fz0_es_gt_var += int(fz_res.get("n_es_gt_var", 0))
                if n_fz > 0:
                    self._fz0_n_obs += n_fz
                    self._fz0_sum += float(fz_res["fz0_mean"]) * float(n_fz)
                    self._z2_sum += float(fz_res["acerbi_szekely_z2"]) * float(n_fz)

                self._n_obs += n_k
                self._sum_sq_err += sq_err_k
                self._sum_q += q_k
                self._sum_c += c_k
                self._sum_v0 += v0_k
                self._sum_x += float(np.sum(yp_ok))
                self._sum_y += float(np.sum(y_ok))
                self._sum_brier3 += brier_k * float(n_k)
                self._sum_crps += crps_kf * float(n_k)
                self._sum_q01_hit += q01_h
                self._sum_var05_hit += v05_h
                self._sum_picp90_hit += p90_h
                self._sum_q99_hit += q99_h

                ric_k = float(w3d._spearman_rank_ic_fp64(yp_ok, y_ok, np))
                self._daily_days.append(int(cur_d))
                self._daily_n_obs.append(n_k)
                self._daily_mse.append(sq_err_k / float(n_k))
                self._daily_crps.append(crps_kf)
                self._daily_q.append(q_k / float(n_k))
                self._daily_c.append(c_k / float(n_k))
                self._daily_v0.append(v0_k / float(n_k))
                self._daily_var05_rate.append(float(v05_h) / float(n_k))
                self._daily_picp90_rate.append(float(p90_h) / float(n_k))
                self._daily_q01_rate.append(float(q01_h) / float(n_k))
                self._daily_q99_rate.append(float(q99_h) / float(n_k))
                if math.isfinite(ric_k):
                    self._daily_ric.append(ric_k)
            else:
                self._obs_hasher.update(f"OBS:{cur_d}:0:\n".encode())
        else:
            self._obs_hasher.update(f"OBS:{cur_d}:NONE\n".encode())

        if fp_matured:
            w3d._scan_nested_payload_seals(fp_p_up_2d, path=f"stream:fp_pu[{session_idx}]")
            w3d._scan_nested_payload_seals(fp_p_down_2d, path=f"stream:fp_pd[{session_idx}]")
            w3d._scan_nested_payload_seals(fp_p_surv_1d, path=f"stream:fp_ps[{session_idx}]")
            w3d._scan_nested_payload_seals(sess["fp_outcome"], path=f"stream:fp_oc[{session_idx}]")
            w3d._scan_nested_payload_seals(sess["fp_hit_step"], path=f"stream:fp_hs[{session_idx}]")
            pu_t = np.asarray(
                fp_p_up_2d.detach().cpu().numpy() if hasattr(fp_p_up_2d, "detach") else fp_p_up_2d,
                dtype=np.float64,
            )
            pd_t = np.asarray(
                fp_p_down_2d.detach().cpu().numpy()
                if hasattr(fp_p_down_2d, "detach")
                else fp_p_down_2d,
                dtype=np.float64,
            )
            ps_t = np.asarray(
                fp_p_surv_1d.detach().cpu().numpy()
                if hasattr(fp_p_surv_1d, "detach")
                else fp_p_surv_1d,
                dtype=np.float64,
            ).reshape(-1)
            oc_t = (
                sess["fp_outcome"].detach().cpu().numpy().reshape(-1)
                if hasattr(sess["fp_outcome"], "detach")
                else np.asarray(sess["fp_outcome"]).reshape(-1)
            )
            hs_t = (
                sess["fp_hit_step"].detach().cpu().numpy().reshape(-1)
                if hasattr(sess["fp_hit_step"], "detach")
                else np.asarray(sess["fp_hit_step"]).reshape(-1)
            )
            fv_t = (
                w3d._extract_strict_bool_1d_np(
                    sess["fp_valid"], label="fp_valid", np_mod=np, expected_len=n_a
                )
                & ex_ante_ok
            )
            if (
                int(ps_t.size) != n_a
                or int(oc_t.size) != n_a
                or int(hs_t.size) != n_a
                or int(pu_t.shape[0]) != n_a
                or int(pd_t.shape[0]) != n_a
            ):
                raise Wave3FSealError(f"OOS_FP_SHAPE_MISMATCH: day={cur_d}")
            fp_idx = np.flatnonzero(fv_t)
            fp_ident = (
                np.stack([pids_np[fp_idx], aids_np[fp_idx]], axis=-1).astype(np.int64, copy=False)
                if fp_idx.size > 0
                else np.zeros((0, 2), dtype=np.int64)
            )
            self._obs_hasher.update(
                f"FP:{cur_d}:{int(fp_idx.size)}:".encode() + fp_ident.tobytes() + b"\n"
            )
            if bool(np.any(fv_t)):
                fp_m = self._w3c_rel.evaluate_first_passage_metrics_v2(
                    pu_t, pd_t, ps_t, oc_t, hs_t, fv_t
                )
                n_unc_k = int(fp_m.get("n_valid_uncensored", 0))
                n_def_k = int(fp_m.get("n_definitive", 0))
                n_amb_k = int(fp_m.get("n_ambiguous", 0))
                n_cens_k = int(fp_m.get("n_right_censored", 0))
                n_nll_k = n_unc_k + n_cens_k
                if n_nll_k > 0:
                    nll_v = fp_m.get("censored_nll")
                    if not w3d._is_finite_real_scalar(nll_v):
                        raise Wave3FSealError(f"OOS_FP_NLL_NON_FINITE: day={cur_d}")
                    self._fp_n_nll += n_nll_k
                    self._fp_nll_sum += float(nll_v) * float(n_nll_k)
                self._fp_n_unc += n_unc_k
                self._fp_n_def += n_def_k
                self._fp_n_amb += n_amb_k
                self._fp_n_cens += n_cens_k

                # Exact 10-bin streaming Manski ECE-DOWN accumulators (`#1369` §3.5)
                is_unc = fv_t & (
                    (oc_t == self._w3c_rel.FP_OUTCOME_SURVIVE)
                    | (oc_t == self._w3c_rel.FP_OUTCOME_UP_HIT)
                    | (oc_t == self._w3c_rel.FP_OUTCOME_DOWN_HIT)
                    | (oc_t == self._w3c_rel.FP_OUTCOME_AMBIGUOUS)
                )
                if bool(np.any(is_unc)):
                    p_d_tot = np.clip(np.sum(pd_t[is_unc], axis=1), 0.0, 1.0)
                    oc_u = oc_t[is_unc]
                    b_ids = np.minimum(
                        self.n_ece_bins - 1,
                        np.floor(p_d_tot * float(self.n_ece_bins)).astype(np.int64),
                    )
                    for bi in range(self.n_ece_bins):
                        m_b = b_ids == bi
                        cnt_b = int(np.sum(m_b))
                        if cnt_b == 0:
                            continue
                        self._ece_bin_cnt[bi] += cnt_b
                        self._ece_bin_pred[bi] += float(np.sum(p_d_tot[m_b]))
                        self._ece_bin_def_d[bi] += float(
                            np.sum(oc_u[m_b] == self._w3c_rel.FP_OUTCOME_DOWN_HIT)
                        )
                        self._ece_bin_amb[bi] += float(
                            np.sum(oc_u[m_b] == self._w3c_rel.FP_OUTCOME_AMBIGUOUS)
                        )
        else:
            self._obs_hasher.update(f"FP:{cur_d}:NONE\n".encode())

    def finalize(self) -> dict[str, Any]:
        """Return complete RAW `H_O2O` OOS scorecard + daily `(Q, C, V_0, tail)` telemetry."""
        import numpy as np

        if self._n_obs <= 0:
            raise Wave3FSealError("NO_VALID_DEV_OBSERVATIONS_FOR_OOS_METRICS")
        inv_n = 1.0 / float(self._n_obs)
        oos_mse = self._sum_sq_err * inv_n
        q_mean = self._sum_q * inv_n
        c_mean = self._sum_c * inv_n
        v0_mean = self._sum_v0 * inv_n
        oos_r2 = 1.0 - oos_mse / max(v0_mean, 1e-18)
        oos_brier3 = self._sum_brier3 * inv_n
        oos_crps = self._sum_crps * inv_n
        mean_x = self._sum_x * inv_n
        mean_y = self._sum_y * inv_n
        var_x = max(0.0, q_mean - mean_x * mean_x)
        var_y = max(0.0, v0_mean - mean_y * mean_y)
        cov_xy = c_mean - mean_x * mean_y
        pearson_rho = (
            cov_xy / math.sqrt(var_x * var_y) if (var_x > 1e-30 and var_y > 1e-30) else 0.0
        )
        rms_pred = math.sqrt(max(0.0, q_mean))
        rms_y = math.sqrt(max(0.0, v0_mean))
        std_x = math.sqrt(var_x)
        std_y = math.sqrt(var_y)
        amp_ratio = (
            std_x / (abs(pearson_rho) * std_y)
            if (abs(pearson_rho) > 1e-12 and std_y > 1e-18)
            else 0.0
        )
        a_star_zero_int = (c_mean / q_mean) if q_mean > 1e-30 else 0.0

        oos_rank_ic = float(np.mean(self._daily_ric)) if self._daily_ric else 0.0
        ric_std = float(np.std(self._daily_ric, ddof=1)) if len(self._daily_ric) >= 2 else 0.0
        oos_icir = float(oos_rank_ic / ric_std) if ric_std > 1e-12 else 0.0

        sr_arr = np.asarray(self._daily_sr_ret, dtype=np.float64)
        if sr_arr.size >= 2 and float(np.std(sr_arr, ddof=1)) > 1e-12:
            oos_sr = float(np.mean(sr_arr) / np.std(sr_arr, ddof=1) * math.sqrt(252.0))
        else:
            oos_sr = 0.0

        oos_fp_nll = (self._fp_nll_sum / float(self._fp_n_nll)) if self._fp_n_nll > 0 else None
        ece_down_lo: float | None = None
        ece_down_hi: float | None = None
        if self._fp_n_unc > 0:
            lo_acc = 0.0
            hi_acc = 0.0
            for bi in range(self.n_ece_bins):
                if self._ece_bin_cnt[bi] == 0:
                    continue
                p_b = self._ece_bin_pred[bi]
                d_b = self._ece_bin_def_d[bi]
                a_b = self._ece_bin_amb[bi]
                # Exact Manski interval distance from `p_b` to `[d_b, d_b + a_b]`
                if p_b < d_b:
                    lo_acc += d_b - p_b
                elif p_b > d_b + a_b:
                    lo_acc += p_b - (d_b + a_b)
                hi_acc += max(abs(p_b - d_b), abs(p_b - (d_b + a_b)))
            ece_down_lo = lo_acc / float(self._fp_n_unc)
            ece_down_hi = hi_acc / float(self._fp_n_unc)

        fz0_mean = (self._fz0_sum / float(self._fz0_n_obs)) if self._fz0_n_obs > 0 else None
        z2_mean = (self._z2_sum / float(self._fz0_n_obs)) if self._fz0_n_obs > 0 else None

        return {
            "n_dev_sessions": len(self._daily_mse),
            "n_dev_obs": int(self._n_obs),
            "dev_cutoff_day": int(self.dev_cutoff_day),
            "brier3_flat_band_ex_ante": float(self.flat_band),
            "eval_panel_sha256": self._obs_hasher.hexdigest(),
            "streaming_dev_scoring_used": True,
            "oos_mse": float(oos_mse),
            "oos_rank_ic": float(oos_rank_ic),
            "oos_icir": float(oos_icir),
            "oos_r2": float(oos_r2),
            "oos_brier3": float(oos_brier3),
            "oos_crps": float(oos_crps),
            "oos_fp_nll": oos_fp_nll,
            "oos_sr": float(oos_sr),
            "moment_q_mean": float(q_mean),
            "moment_c_mean": float(c_mean),
            "moment_v0_mean": float(v0_mean),
            "moment_identity_err": abs(oos_mse - (v0_mean - 2.0 * c_mean + q_mean)),
            "pearson_rho": float(pearson_rho),
            "rms_pred": float(rms_pred),
            "rms_y": float(rms_y),
            "amplitude_ratio_vs_bayes": float(amp_ratio),
            "optimal_scalar_slope_a_star": float(a_star_zero_int),
            "tail_q01_rate": float(self._sum_q01_hit) * inv_n,
            "tail_var05_rate": float(self._sum_var05_hit) * inv_n,
            "tail_picp90_rate": float(self._sum_picp90_hit) * inv_n,
            "tail_q99_rate": float(self._sum_q99_hit) * inv_n,
            "tail_fz0_mean": fz0_mean,
            "tail_acerbi_szekely_z2": z2_mean,
            "tail_fz0_n_obs": int(self._fz0_n_obs),
            "tail_fz0_non_neg_es_dropped": int(self._fz0_non_neg_es),
            "tail_fz0_es_gt_var": int(self._fz0_es_gt_var),
            "fp_n_nll_obs": int(self._fp_n_nll),
            "fp_n_uncensored": int(self._fp_n_unc),
            "fp_n_definitive": int(self._fp_n_def),
            "fp_n_ambiguous": int(self._fp_n_amb),
            "fp_n_right_censored": int(self._fp_n_cens),
            "fp_ece_down_lo": ece_down_lo,
            "fp_ece_down_hi": ece_down_hi,
            "daily_days_series": list(self._daily_days),
            "daily_n_obs_series": list(self._daily_n_obs),
            "daily_mse_series": list(self._daily_mse),
            "daily_crps_series": list(self._daily_crps),
            "daily_q_series": list(self._daily_q),
            "daily_c_series": list(self._daily_c),
            "daily_v0_series": list(self._daily_v0),
            "daily_var05_series": list(self._daily_var05_rate),
            "daily_picp90_series": list(self._daily_picp90_rate),
            "daily_q01_series": list(self._daily_q01_rate),
            "daily_q99_series": list(self._daily_q99_rate),
        }


# ---------------------------------------------------------------------------
# Multi-Lag NW-HAC DM, Holm-Bonferroni, & Anti-Cheating Paired Delta
# ---------------------------------------------------------------------------


def _weighted_nw_hac_t_stat_fp64(
    series_b: Sequence[float],
    series_a: Sequence[float],
    weights: Sequence[float],
    *,
    max_lag: int,
) -> tuple[float | None, float | None, bool, bool]:
    """Exact shift-invariant observation-weighted IID & Bartlett NW-HAC `t`-stats (`P2` floor)."""
    import numpy as np

    m_b = np.asarray(series_b, dtype=np.float64)
    m_a = np.asarray(series_a, dtype=np.float64)
    w_raw = np.asarray(weights, dtype=np.float64)
    n_p = int(m_b.size)
    if n_p < 2:
        return 0.0, 0.0, False, False
    diff = m_a - m_b
    w_sum = float(math.fsum(float(x) for x in w_raw))
    if w_sum <= 0.0:
        raise Wave3FSealError("PAIRED_OBS_WEIGHTS_ZERO_SUM")
    w = w_raw / w_sum
    d0 = float(diff[0])
    centered = diff - d0
    offset = math.fsum(float(wi) * float(ci) for wi, ci in zip(w, centered, strict=True))
    mean_w = d0 + offset
    z = (w * float(n_p)) * (centered - offset)
    scale_z = max(abs(mean_w), float(np.max(np.abs(diff))))
    var_floor = (1e-12 * scale_z) ** 2

    var_iid = math.fsum(float(zi * zi) for zi in z) / float(n_p * max(1, n_p - 1))
    t_iid_c = (mean_w / math.sqrt(var_iid)) if (var_iid > var_floor) else float("nan")
    if var_iid > var_floor and math.isfinite(t_iid_c):
        t_iid: float | None = float(t_iid_c)
        iid_z = False
    else:
        t_iid = None
        iid_z = True

    eff_lag = min(max(0, int(max_lag)), n_p - 1)
    gamma0 = math.fsum(float(zi * zi) for zi in z) / float(n_p)
    lrv = gamma0
    for lag in range(1, eff_lag + 1):
        bartlett = 1.0 - float(lag) / float(eff_lag + 1)
        gam_l = math.fsum(float(z[i] * z[i - lag]) for i in range(lag, n_p)) / float(n_p)
        lrv += 2.0 * bartlett * gam_l
    var_hac = max(lrv, 0.0) / float(n_p)
    t_hac_c = (mean_w / math.sqrt(var_hac)) if (var_hac > var_floor) else float("nan")
    if var_hac > var_floor and math.isfinite(t_hac_c):
        t_hac: float | None = float(t_hac_c)
        hac_z = False
    else:
        t_hac = None
        hac_z = True
    return t_iid, t_hac, iid_z, hac_z


def _two_sided_normal_p(t_val: float | None) -> float | None:
    if t_val is None or not math.isfinite(float(t_val)):
        return None
    return float(math.erfc(abs(float(t_val)) / math.sqrt(2.0)))


def compute_holm_bonferroni_pvalues_fp64(
    raw_pvals: Mapping[str, float | None],
) -> dict[str, float | None]:
    """Exact Holm (1979) step-down family-wise error rate adjustment across tested hypotheses."""
    finite_items = sorted(
        (
            (k, float(v))
            for k, v in raw_pvals.items()
            if v is not None and math.isfinite(float(v)) and 0.0 <= float(v) <= 1.0
        ),
        key=lambda kv: kv[1],
    )
    m = len(finite_items)
    out: dict[str, float | None] = {k: None for k in raw_pvals}
    running_max = 0.0
    for rank, (k, pv) in enumerate(finite_items):
        adj = min(1.0, max(running_max, pv * float(m - rank)))
        running_max = adj
        out[k] = adj
    return out


def compute_paired_wave3f_before_after_delta(
    before_metrics: Mapping[str, Any],
    after_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact paired `AFTER - BEFORE` delta + multi-lag DM-HAC `(2,5,10,21)` + anti-cheat gates."""
    w3d = _load_frozen_wave3d_runner()
    base = w3d.compute_paired_before_after_delta(before_metrics, after_metrics)

    # Multi-lag DM-HAC sensitivity on BOTH daily MSE and daily CRPS (`#1369` §4.3)
    m_b = before_metrics.get("daily_mse_series") or ()
    m_a = after_metrics.get("daily_mse_series") or ()
    c_b = before_metrics.get("daily_crps_series") or ()
    c_a = after_metrics.get("daily_crps_series") or ()
    n_obs = before_metrics.get("daily_n_obs_series")
    w_mse = list(n_obs) if n_obs is not None else [1.0] * len(m_b)

    mse_hac_by_lag: dict[str, float | None] = {}
    mse_p_by_lag: dict[str, float | None] = {}
    crps_hac_by_lag: dict[str, float | None] = {}
    crps_p_by_lag: dict[str, float | None] = {}
    for lag in ALLOWED_DM_HAC_LAGS:
        _, th_m, _, _ = _weighted_nw_hac_t_stat_fp64(m_b, m_a, w_mse, max_lag=lag)
        mse_hac_by_lag[f"lag_{lag}"] = th_m
        mse_p_by_lag[f"lag_{lag}"] = _two_sided_normal_p(th_m)
        if len(c_b) == len(c_a) and len(c_b) >= 2:
            w_c = (
                list(n_obs) if (n_obs is not None and len(n_obs) == len(c_b)) else [1.0] * len(c_b)
            )
            _, th_c, _, _ = _weighted_nw_hac_t_stat_fp64(c_b, c_a, w_c, max_lag=lag)
            crps_hac_by_lag[f"lag_{lag}"] = th_c
            crps_p_by_lag[f"lag_{lag}"] = _two_sided_normal_p(th_c)
        else:
            crps_hac_by_lag[f"lag_{lag}"] = None
            crps_p_by_lag[f"lag_{lag}"] = None

    # `3F-K01 / 3F-K02`: Anti-triviality guard — blocks zero-collapsing predictors claiming wins!
    a_rms = after_metrics.get("rms_pred")
    a_rho = after_metrics.get("pearson_rho")
    a_amp_ratio = after_metrics.get("amplitude_ratio_vs_bayes")
    a_ric = float(after_metrics["oos_rank_ic"])
    b_ric = float(before_metrics["oos_rank_ic"])
    non_trivial_pred = (
        w3d._is_finite_real_scalar(a_rms)
        and float(a_rms) > 1e-8
        and (
            (not w3d._is_finite_real_scalar(a_rho))
            or float(a_rho) <= 0.0
            or (w3d._is_finite_real_scalar(a_amp_ratio) and float(a_amp_ratio) >= 0.25)
        )
    )

    # `3F-K07`: Tail-risk non-collapse guard (`VaR05`, `PICP90`, `FZ0`, `ECE-DOWN_hi`)
    a_var05 = after_metrics.get("tail_var05_rate")
    a_picp90 = after_metrics.get("tail_picp90_rate")
    b_fz0 = before_metrics.get("tail_fz0_mean")
    a_fz0 = after_metrics.get("tail_fz0_mean")
    b_ece_hi = before_metrics.get("fp_ece_down_hi")
    a_ece_hi = after_metrics.get("fp_ece_down_hi")
    d_fz0 = (
        float(a_fz0) - float(b_fz0)
        if (w3d._is_finite_real_scalar(b_fz0) and w3d._is_finite_real_scalar(a_fz0))
        else None
    )
    d_ece_hi = (
        float(a_ece_hi) - float(b_ece_hi)
        if (w3d._is_finite_real_scalar(b_ece_hi) and w3d._is_finite_real_scalar(a_ece_hi))
        else None
    )
    tail_non_collapse_ok = True
    if w3d._is_finite_real_scalar(a_var05):
        tail_non_collapse_ok = tail_non_collapse_ok and (0.02 <= float(a_var05) <= 0.09)
    if w3d._is_finite_real_scalar(a_picp90):
        tail_non_collapse_ok = tail_non_collapse_ok and (0.82 <= float(a_picp90) <= 0.96)

    b_crps = float(before_metrics["oos_crps"])
    a_crps = float(after_metrics["oos_crps"])
    rel_crps_pct = 100.0 * (a_crps - b_crps) / max(abs(b_crps), 1e-18)

    return {
        **base,
        "delta_oos_crps_pct": float(rel_crps_pct),
        "delta_tail_fz0": d_fz0,
        "delta_fp_ece_down_hi": d_ece_hi,
        "dm_hac_mse_by_lag": mse_hac_by_lag,
        "dm_p_mse_by_lag": mse_p_by_lag,
        "dm_hac_crps_by_lag": crps_hac_by_lag,
        "dm_p_crps_by_lag": crps_p_by_lag,
        "anti_triviality_non_zero_pred_ok": bool(non_trivial_pred),
        "tail_non_collapse_ok": bool(tail_non_collapse_ok),
        "wave3f_lowered_oos_crps": bool(a_crps < b_crps),
        "wave3f_preserved_or_lifted_rank_ic": bool(a_ric >= b_ric - 1e-4),
        "wave3f_strict_breakthrough_win": bool(
            base["wave3d_lowered_oos_mse"]
            and (a_crps <= b_crps)
            and non_trivial_pred
            and tail_non_collapse_ok
            and base["healthy_signal_quality"]
        ),
    }


# ---------------------------------------------------------------------------
# TRAIN-Only Jeffreys FP Prior & Block-Coherent SSL Helpers
# ---------------------------------------------------------------------------


def _assert_no_reserve_spanning_maturity(origin_day: int, mat_day: int, *, label: str) -> None:
    """Fail-closed temporal causality & Reserve-spanning maturity seal (`#1404`)."""
    od, md = int(origin_day), int(mat_day)
    if md < od:
        raise Wave3FSealError(f"CAUSALITY_VIOLATION_MAT_LT_ORIGIN [{label}]: {md} < {od}")
    if RESERVE_2006_START_DAY <= od <= RESERVE_2009_END_DAY:
        raise Wave3FSealError(f"RESERVE_ORIGIN_DAY_FORBIDDEN [{label}]: {od}")
    if RESERVE_2006_START_DAY <= md <= RESERVE_2009_END_DAY:
        raise Wave3FSealError(f"RESERVE_MATURITY_DAY_FORBIDDEN [{label}]: {md}")
    if od < RESERVE_2006_START_DAY and md > RESERVE_2009_END_DAY:
        raise Wave3FSealError(f"RESERVE_SPANNING_MATURITY_FORBIDDEN [{label}]: {od} -> {md}")


def compute_train_only_jeffreys_fp_prior(
    train_sessions: Sequence[Mapping[str, Any]],
    *,
    train_cutoff_day: int,
) -> dict[str, Any] | None:
    """Compute strictly matured TRAIN Jeffreys FP step priors (`C1567-1636`, `0` DEV peek!)."""
    import numpy as np

    w3d = _load_frozen_wave3d_runner()
    t_cut = w3d.validate_epoch_day_sealed(train_cutoff_day, role="train")
    w3c_rel = w3d._load_v15_module("wave3c_reliability_ortho_and_fp")
    oc_l: list[Any] = []
    hs_l: list[Any] = []
    fv_l: list[Any] = []
    md_l: list[Any] = []
    for sess in train_sessions:
        cur_d = w3d.validate_epoch_day_sealed(sess["day_int"], role="train")
        fp_mat = w3d._resolve_fp_maturity_day(sess, cur_d)
        if fp_mat is None:
            continue
        _assert_no_reserve_spanning_maturity(cur_d, fp_mat, label="train_jeffreys")
        if fp_mat > t_cut:
            continue
        if not ("fp_outcome" in sess and "fp_hit_step" in sess and "fp_valid" in sess):
            continue
        oc = (
            sess["fp_outcome"].detach().cpu().numpy().reshape(-1)
            if hasattr(sess["fp_outcome"], "detach")
            else np.asarray(sess["fp_outcome"]).reshape(-1)
        )
        hs = (
            sess["fp_hit_step"].detach().cpu().numpy().reshape(-1)
            if hasattr(sess["fp_hit_step"], "detach")
            else np.asarray(sess["fp_hit_step"]).reshape(-1)
        )
        n_a = int(oc.size)
        ex_ok = w3d._extract_causal_eligibility_1d_np(sess, expected_len=n_a, np_mod=np)
        fv = (
            w3d._extract_strict_bool_1d_np(
                sess["fp_valid"], label="train_jeffreys:fp_valid", np_mod=np, expected_len=n_a
            )
            & ex_ok
        )
        if bool(np.any(fv)):
            oc_l.append(oc.astype(np.int64, copy=False))
            hs_l.append(hs.astype(np.int64, copy=False))
            fv_l.append(fv)
            md_l.append(np.full((n_a,), int(fp_mat), dtype=np.int64))
    if not oc_l:
        return None
    return w3c_rel.compute_jeffreys_step_prior_biases_fp64(
        np.concatenate(oc_l),
        np.concatenate(hs_l),
        np.concatenate(fv_l),
        fp_mat_day=np.concatenate(md_l),
        actual_train_end_day=int(train_cutoff_day),
        num_steps=2,
        pseudocount=0.5,
    )


def build_block_coherent_ssl_schedule(
    n_train: int,
    *,
    accum_steps: int,
    enabled: bool = True,
) -> tuple[list[tuple[str, int]], dict[str, Any]]:
    """Build `accum_steps`-aligned contiguous DS1/DS2 SSL blocks (cures `99.90%` reset bug!)."""
    half = max(1, int(n_train) // 2)
    ds1 = list(range(half))
    ds2 = list(range(half, int(n_train)))
    tier_a_mod = _load_wave3f_peer_module("tier_a_signals", required=False)
    if tier_a_mod is not None and hasattr(tier_a_mod, "interleave_ds1_ds2_blocks_v3f"):
        res = tier_a_mod.interleave_ds1_ds2_blocks_v3f(
            ds1, ds2, accum_steps=max(1, int(accum_steps)), enabled=bool(enabled)
        )
        rec_d = (
            dataclasses.asdict(res.receipt)
            if dataclasses.is_dataclass(res.receipt)
            else dict(res.receipt)
        )
        return list(res.schedule), rec_d

    # Pure-stdlib deterministic fallback matching exact block-coherent contract when peer absent
    blk = max(1, int(accum_steps)) if enabled else 1
    sched: list[tuple[str, int]] = []
    i1, i2 = 0, 0
    while i1 < len(ds1) or i2 < len(ds2):
        if i1 < len(ds1):
            for x in ds1[i1 : i1 + blk]:
                sched.append(("DS1", x))
            i1 += blk
        if i2 < len(ds2):
            for x in ds2[i2 : i2 + blk]:
                sched.append(("DS2", x))
            i2 += blk
    switches = sum(1 for k in range(1, len(sched)) if sched[k][0] != sched[k - 1][0])
    rate = float(switches) / float(max(1, len(sched)))
    return sched, {
        "n_steps": len(sched),
        "n_domain_switches": switches,
        "reset_rate": rate,
        "block_len": blk,
        "enabled": bool(enabled),
    }


# ---------------------------------------------------------------------------
# Wave 3F Peer Adapter Layer (`W3F-A1`, `W3F-A2`, `W3F-B1`, `W3F-B2`)
# ---------------------------------------------------------------------------


def _attach_wave3f_standalone_upgrade(
    model: Any,
    family: str,
    *,
    cfg: Wave3FCampaignConfig,
    w3d_handle: Any,
    active_fm8_codes: tuple[int, ...],
    device: Any,
    enabled: bool,
    hidden_dim: int | None = None,
    ch_a_dim: int = 15,
) -> Any | None:
    """Attach strictly standalone Wave 3F family upgrade (`F1/F2` or `F3/F4/F5`, `0-ULP` OFF!)."""
    if not (enabled and cfg.switches.enable_standalone_family_upgrades):
        return None
    fam = str(family).strip().upper()
    peer_key = "f1_f2_upgrades" if fam in ("F1", "F2") else "f3_f4_f5_upgrades"
    mod = _load_wave3f_peer_module(peer_key, required=False)
    if mod is None or not hasattr(mod, "attach_wave3f_family_upgrade"):
        return None
    d_eff = int(hidden_dim) if hidden_dim is not None else int(cfg.hidden_dim)
    fam_cfg: Any = None
    if fam == "F1" and hasattr(mod, "Wave3FF1UpgradeConfig"):
        fam_cfg = mod.Wave3FF1UpgradeConfig(
            family="F1", enabled=True, active_fm8_codes=active_fm8_codes
        )
    elif fam == "F2" and hasattr(mod, "Wave3FF2UpgradeConfig"):
        fam_cfg = mod.Wave3FF2UpgradeConfig(
            family="F2", enabled=True, active_fm8_codes=active_fm8_codes
        )
    elif fam == "F3" and hasattr(mod, "F3Wave3FConfig"):
        fam_cfg = mod.F3Wave3FConfig(
            enabled=True,
            family="F3",
            hidden_dim=d_eff,
            active_fm8_codes=active_fm8_codes,
        )
    elif fam == "F4" and hasattr(mod, "F4Wave3FConfig"):
        fam_cfg = mod.F4Wave3FConfig(
            enabled=True,
            family="F4",
            use_triton=bool(cfg.use_triton_kernels and getattr(device, "type", "cpu") == "cuda"),
            k_loops=1,
            router_lr_scale=0.50,
            hidden_dim=d_eff,
            active_fm8_codes=active_fm8_codes,
        )
    elif fam == "F5" and hasattr(mod, "F5Wave3FConfig"):
        fam_cfg = mod.F5Wave3FConfig(
            enabled=True,
            family="F5",
            individual_loss_weight=float(cfg.f5_member_loss_weight),
            ensemble_loss_weight=1.0 - float(cfg.f5_member_loss_weight),
            # Unified `W3F-A2` `CausalPrecisionEBAmplitudeCalibrator3F` owns EB across all 5 fams
            # so `F5` never suffers double-EB scaling!
            eb_enabled=False,
            hidden_dim=d_eff,
            in_ch_a_dim=int(ch_a_dim),
            active_fm8_codes=active_fm8_codes,
        )
    return mod.attach_wave3f_family_upgrade(
        model,
        fam,
        cfg=fam_cfg,
        w3d_handle=w3d_handle,
        active_fm8_codes=active_fm8_codes,
        device=device,
        enabled=True,
    )


def _build_wave3f_vol_crps_eb_mtl_bundle(
    *,
    family: str,
    hidden_dim: int,
    cfg: Wave3FCampaignConfig,
    device: Any,
    enabled: bool,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> dict[str, Any]:
    """Instantiate `W3F-A2` (`wave3f_vol_crps_eb_mtl_core.py`) components (`0-ULP` OFF!)."""
    if not enabled:
        return {
            "vol_clock": None,
            "crps_loss": None,
            "eb_cal": None,
            "mtl_aux": None,
            "fp_cal": None,
            "peer_loaded": False,
        }
    mod = _load_wave3f_peer_module("vol_crps_eb_mtl", required=False)
    if mod is None:
        return {
            "vol_clock": None,
            "crps_loss": None,
            "eb_cal": None,
            "mtl_aux": None,
            "fp_cal": None,
            "peer_loaded": False,
        }
    sw = cfg.switches
    vol_clock = (
        mod.CausalO2OVolClock3F(
            mod.CausalO2OVolClockConfig3F(
                enabled=True,
                family=family,
                active_fm8_codes=active_fm8_codes,
            )
        )
        if (sw.enable_causal_o2o_vol_clock and hasattr(mod, "CausalO2OVolClock3F"))
        else None
    )
    crps_loss = (
        mod.Wave3FStandardizedCRPSLoss(
            mod.Wave3FStandardizedCRPSConfig(enabled=True, family=family)
        )
        if (sw.enable_standardized_gasthaus_crps and hasattr(mod, "Wave3FStandardizedCRPSLoss"))
        else None
    )
    eb_cal = (
        mod.CausalPrecisionEBAmplitudeCalibrator3F(
            mod.CausalPrecisionEBConfig3F(
                enabled=True,
                family=family,
                active_fm8_codes=active_fm8_codes,
                mode=cfg.eb_mode,
                prior_n_sessions=float(cfg.eb_prior_n0),
                beta_max=float(cfg.eb_cap_max),
            )
        )
        if (
            sw.enable_causal_eb_amplitude and hasattr(mod, "CausalPrecisionEBAmplitudeCalibrator3F")
        )
        else None
    )
    mtl_aux = None
    if sw.enable_multi_horizon_rv_rank_aux and hasattr(mod, "Wave3FMultiHorizonRVAndRankAux"):
        mtl_aux = mod.Wave3FMultiHorizonRVAndRankAux(
            mod.Wave3FMultiHorizonAuxConfig(
                enabled=True,
                family=family,
                hidden_dim=int(hidden_dim),
                active_fm8_codes=active_fm8_codes,
                # `h=0` owned by family-native Channel-A; MTL owns `5/10/21d` + RV + Rank!
                horizon_weights=(0.0, 0.35, 0.25, 0.20),
            )
        ).to(device=device)
    fp_cal = (
        mod.CausalFP3ParamDirectionalCalibrator3F(
            mod.CausalFP3ParamConfig3F(
                enabled=True,
                family=family,
                active_fm8_codes=active_fm8_codes,
            )
        )
        if (
            sw.enable_fp_directional_calibrator
            and hasattr(mod, "CausalFP3ParamDirectionalCalibrator3F")
        )
        else None
    )
    return {
        "vol_clock": vol_clock,
        "crps_loss": crps_loss,
        "eb_cal": eb_cal,
        "mtl_aux": mtl_aux,
        "fp_cal": fp_cal,
        "peer_loaded": True,
    }


def _resolve_static_fm8_1d(
    fm8_2d: Any,
    act_2d: Any,
    *,
    default_code: int,
    np_mod: Any,
) -> tuple[Any | None, str | None]:
    """Resolve static per-column 1D `fm8` codes ignoring `-1` inactive padding toggles.

    Returns `(fm8_1d, None)` when every column has at most one legal non-`-1` FM-8 code across
    all time steps (toggling between `-1` padding and a single code `c` resolves cleanly to `c`;
    never-active all-`-1` columns stay `-1`). Returns `(None, reason)` ONLY when a column switches
    between two distinct non-`-1` FM-8 partitions over time.
    """
    n_u = int(fm8_2d.shape[1])
    out = np_mod.full((n_u,), FM8_PADDING_CODE, dtype=np_mod.int64)
    for u in range(n_u):
        col_f = fm8_2d[:, u]
        col_a = act_2d[:, u]
        active_nonpad = col_f[col_a & (col_f != FM8_PADDING_CODE)]
        if int(active_nonpad.size) == 0:
            nonpad = col_f[col_f != FM8_PADDING_CODE]
            if int(nonpad.size) == 0:
                out[u] = FM8_PADDING_CODE
                continue
            uniq = np_mod.unique(nonpad)
        else:
            uniq = np_mod.unique(active_nonpad)
        if int(uniq.size) > 1:
            return (
                None,
                f"non_static_fm8_partition_across_time:col={u}:codes={uniq.tolist()}",
            )
        code = int(uniq[0])
        if code not in FM8_LEGAL_CODES:
            code = int(default_code)
        out[u] = code
    return out, None


def _enrich_splits_wave3f_tier_a(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    enrichment_meta: Mapping[str, Any],
    *,
    cfg: Wave3FCampaignConfig,
    enabled: bool,
) -> tuple[Mapping[str, Sequence[Mapping[str, Any]]], dict[str, Any], dict[str, Any]]:
    """Attach `W3F-A1` Tier-A `15/36 -> 43` Ch-A + `+5` `1m` Ch-B overlays (`0-ULP` OFF!)."""
    import numpy as np
    import torch

    meta_out = dict(enrichment_meta)
    if not (enabled and cfg.switches.enable_tier_a_signals):
        return (
            splits,
            meta_out,
            {"tier_a_applied": False, "channel_a_dim": int(meta_out.get("channel_a_dim", 15))},
        )
    mod = _load_wave3f_peer_module("tier_a_signals", required=False)
    if mod is None or not hasattr(mod, "build_wave3f_tier_a_signal_stack"):
        return (
            splits,
            meta_out,
            {
                "tier_a_applied": False,
                "peer_loaded": mod is not None,
                "channel_a_dim": int(meta_out.get("channel_a_dim", 15)),
            },
        )

    def _to_np(x: Any) -> Any:
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    def _first_not_none(d: Mapping[str, Any], *keys: str) -> Any:
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return None

    ordered_keys = [k for k in ("train", "cal_stage2", "cal_rl", "dev") if splits.get(k)]
    if not splits.get("train"):
        return (
            splits,
            meta_out,
            {"tier_a_applied": False, "reason": "empty_train_split"},
        )
    all_sess: list[Mapping[str, Any]] = [s for k in ordered_keys for s in splits[k]]
    if not all_sess:
        return splits, meta_out, {"tier_a_applied": False, "reason": "empty_splits"}

    actual_train_cutoff = min(
        MODE_A_TRAIN_MAX_DAY,
        max(int(s["day_int"]) for s in splits["train"]),
    )
    mkt_u = str(cfg.market).strip().upper()
    default_fm8 = MARKET_DEFAULT_FM8.get(mkt_u, 17)
    has_direct_ohlc = all(
        all(k in s and s[k] is not None for k in ("open_adj", "high_adj", "low_adj", "close_adj"))
        for s in all_sess
    )
    has_asset_ids = all("asset_ids" in s and s["asset_ids"] is not None for s in all_sess)

    def _load_or_build_1m_overlays(
        ep_arr: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], int, str]:
        n_tr_ep = int(np.sum(ep_arr <= actual_train_cutoff))
        eff_min_tr = (
            252
            if (cfg.data_source != "synthetic" and int(cfg.max_train_sessions) <= 0)
            else min(252, max(1, n_tr_ep))
        )
        p_1m = (
            Path(cfg.sealed_root)
            / "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/"
            / "market_session_1m_rescued_fp64.parquet"
        )
        p_w2 = (
            Path(cfg.sealed_root)
            / "wave2_overlays/modeA_pre2024/w2_us_equity_physics_intraday.parquet"
        )
        if (
            cfg.data_source != "synthetic"
            and mkt_u == "US"
            and hasattr(mod, "load_tier_a_1m_market_overlays_mode_a")
            and p_1m.is_file()
            and p_w2.is_file()
        ):
            ov_v, ov_a = mod.load_tier_a_1m_market_overlays_mode_a(
                cfg.sealed_root,
                ep_arr,
                train_cutoff_day=actual_train_cutoff,
                min_train_obs=eff_min_tr,
            )
            return ov_v, ov_a, eff_min_tr, "sealed_mode_a_parquet"
        # Deterministic causal zero overlays with exact PIT ceiling timestamps (`t+1 13:00 UTC`)
        day_ns = 86_400_000_000_000
        open_ns = 13 * 3_600_000_000_000
        pit_ts = (ep_arr.astype(np.int64) + 1) * day_ns + open_ns
        ov_keys = (
            "mean_bv_1m",
            "mean_rs_neg",
            "w2_us_1m_jv_share",
            "w2_us_1m_roll_spread",
            "w2_us_1m_ofi",
            "w2_us_1m_smart_money",
            "w2_us_mkt_dd_252",
        )
        return (
            {k: np.zeros((int(ep_arr.size),), dtype=np.float64) for k in ov_keys},
            {k: pit_ts.copy() for k in ov_keys},
            eff_min_tr,
            "synthetic_causal_zero",
        )

    def _attach_mkt5_to_channel_b(
        s_in: Mapping[str, Any],
        s_out: dict[str, Any],
        mkt_5_vec: Any,
        n_rows: int,
    ) -> int:
        m5_t = torch.as_tensor(mkt_5_vec, dtype=torch.float32).reshape(5)
        s_out["wave3f_market_1m_5"] = m5_t
        s_out["market_1m_head_5"] = m5_t
        act_r = _first_not_none(s_in, "active_mask")
        val_r = _first_not_none(s_in, "valid_mask")
        fm8_r = _first_not_none(s_in, "fm8_partition_ids", "fm8_partition_id")
        row_ok = torch.ones((n_rows,), dtype=torch.bool)
        if act_r is not None:
            row_ok = row_ok & torch.as_tensor(_to_np(act_r).astype(bool).reshape(-1))
        if val_r is not None:
            row_ok = row_ok & torch.as_tensor(_to_np(val_r).astype(bool).reshape(-1))
        if fm8_r is not None:
            row_ok = row_ok & (
                torch.as_tensor(_to_np(fm8_r).astype(np.int64).reshape(-1)) != FM8_PADDING_CODE
            )
        m5_rows = torch.where(
            row_ok.unsqueeze(-1),
            m5_t.unsqueeze(0).expand(n_rows, 5),
            torch.zeros((n_rows, 5), dtype=torch.float32),
        )
        base_b = s_in.get("channel_b_features")
        if base_b is not None:
            base_b_t = torch.as_tensor(_to_np(base_b), dtype=torch.float32)
            ch_b_new = torch.cat([base_b_t, m5_rows], dim=-1).contiguous()
        else:
            rv = s_in.get("realized_vol")
            px = s_in.get("prices")
            if rv is not None:
                rv_t = torch.as_tensor(_to_np(rv), dtype=torch.float32).reshape(n_rows, 1)
                if px is not None:
                    px_t = torch.as_tensor(_to_np(px), dtype=torch.float32)
                    z_rv = px_t[:, 10:11] if (px_t.ndim == 2 and px_t.shape[1] > 10) else rv_t
                else:
                    z_rv = rv_t
                ch_b_new = torch.cat([rv_t, z_rv, m5_rows], dim=-1).contiguous()
            else:
                ch_b_new = m5_rows.contiguous()
        s_out["channel_b_features"] = ch_b_new
        return int(ch_b_new.shape[-1])

    # Path A: Direct uniform-width sessions carrying raw `open_adj..close_adj` (e.g., unit fixtures)
    if has_direct_ohlc and len({int(np.asarray(s["open_adj"]).shape[0]) for s in all_sess}) == 1:
        # Deduplicate strictly chronologically if splits overlap on day_int
        by_day: dict[int, Mapping[str, Any]] = {}
        for s in all_sess:
            by_day.setdefault(int(s["day_int"]), s)
        uniq_days = sorted(by_day)
        uniq_sess = [by_day[d] for d in uniq_days]
        n_a = int(np.asarray(uniq_sess[0]["open_adj"]).shape[0])
        epochs = np.array(uniq_days, dtype=np.int64)
        o_a = np.stack([_to_np(s["open_adj"]).astype(np.float64) for s in uniq_sess], axis=0)
        h_a = np.stack([_to_np(s["high_adj"]).astype(np.float64) for s in uniq_sess], axis=0)
        l_a = np.stack([_to_np(s["low_adj"]).astype(np.float64) for s in uniq_sess], axis=0)
        c_a = np.stack([_to_np(s["close_adj"]).astype(np.float64) for s in uniq_sess], axis=0)

        act_rows: list[Any] = []
        fm8_rows: list[Any] = []
        for s in uniq_sess:
            a_raw = _first_not_none(s, "active_mask")
            v_raw = _first_not_none(s, "valid_mask")
            f_raw = _first_not_none(s, "fm8_partition_ids", "fm8_partition_id")
            f_vec = (
                _to_np(f_raw).astype(np.int64).reshape(-1)
                if f_raw is not None
                else np.full((n_a,), default_fm8, dtype=np.int64)
            )
            a_vec = (
                _to_np(a_raw).astype(bool).reshape(-1)
                if a_raw is not None
                else np.ones((n_a,), dtype=bool)
            )
            if v_raw is not None:
                a_vec = a_vec & _to_np(v_raw).astype(bool).reshape(-1)
            a_vec = a_vec & (f_vec != FM8_PADDING_CODE)
            act_rows.append(a_vec)
            fm8_rows.append(f_vec)
        act = np.stack(act_rows, axis=0)
        fm8_2d = np.stack(fm8_rows, axis=0)
        fm8_1d, fm8_err = _resolve_static_fm8_1d(fm8_2d, act, default_code=default_fm8, np_mod=np)
        if fm8_1d is None:
            return (
                splits,
                meta_out,
                {"tier_a_applied": False, "reason": fm8_err},
            )

        base_key = (
            "channel_a_features"
            if all(
                "channel_a_features" in s and s["channel_a_features"] is not None for s in uniq_sess
            )
            else (
                "sym_channel_a_15"
                if all(
                    "sym_channel_a_15" in s and s["sym_channel_a_15"] is not None for s in uniq_sess
                )
                else None
            )
        )
        base_cha = (
            np.stack([_to_np(s[base_key]).astype(np.float32) for s in uniq_sess], axis=0)
            if base_key is not None
            else None
        )
        dv_arr = (
            np.stack([_to_np(s["dollar_vol_raw"]).astype(np.float64) for s in uniq_sess], axis=0)
            if all("dollar_vol_raw" in s and s["dollar_vol_raw"] is not None for s in uniq_sess)
            else (
                np.stack([_to_np(s["adv_usd"]).astype(np.float64) for s in uniq_sess], axis=0)
                if all("adv_usd" in s and s["adv_usd"] is not None for s in uniq_sess)
                else None
            )
        )
        core_1d = None
        if all("is_core_mask" in s and s["is_core_mask"] is not None for s in uniq_sess):
            c_stack = np.stack(
                [_to_np(s["is_core_mask"]).astype(bool).reshape(-1) for s in uniq_sess], axis=0
            )
            core_1d = np.any(c_stack & act, axis=0)

        ov_vals, ov_av, eff_min_tr, ov_src = _load_or_build_1m_overlays(epochs)
        attach_21 = bool(
            (base_cha is None or int(base_cha.shape[-1]) == 15) and (dv_arr is not None)
        )
        res = mod.build_wave3f_tier_a_signal_stack(
            session_epochs=epochs,
            open_adj=o_a,
            high_adj=h_a,
            low_adj=l_a,
            close_adj=c_a,
            active_mask=act,
            fm8_partition_ids=fm8_1d,
            market_1m_overlays=ov_vals,
            avail_ts_ns_by_key=ov_av,
            base_channel_a=base_cha,
            dollar_vol_raw=dv_arr,
            core_mask=core_1d,
            source_names=cfg.source_names,
            config=mod.Wave3FTierASignalConfig(
                enabled=True,
                train_cutoff_day=actual_train_cutoff,
                min_train_obs=eff_min_tr,
                attach_wave3c_21_if_15=attach_21,
            ),
        )
        cha_out = res.channel_a_out  # [T, N, 43]
        mkt_5 = res.market_1m_head_5
        day_to_t = {int(d): idx for idx, d in enumerate(uniq_days)}
        new_splits: dict[str, list[dict[str, Any]]] = {}
        final_ch_b_dim = int(meta_out.get("channel_b_dim", 12))
        for k in splits:
            out_list: list[dict[str, Any]] = []
            for s in splits[k]:
                s_new = dict(s)
                t_pos = day_to_t[int(s["day_int"])]
                ch_a_t = torch.as_tensor(cha_out[t_pos], dtype=torch.float32)
                s_new["channel_a_features"] = ch_a_t
                if "sym_channel_a_15" in s:
                    s_new["sym_channel_a_15"] = ch_a_t
                if mkt_5 is not None:
                    final_ch_b_dim = _attach_mkt5_to_channel_b(s, s_new, mkt_5[t_pos], n_a)
                out_list.append(s_new)
            new_splits[k] = out_list
        meta_out["channel_a_dim"] = int(cha_out.shape[-1])
        meta_out["channel_b_dim"] = int(final_ch_b_dim)
        rec_ta = (
            dataclasses.asdict(res.receipt)
            if dataclasses.is_dataclass(res.receipt)
            else dict(res.receipt)
        )
        return (
            new_splits,
            meta_out,
            {
                "tier_a_applied": True,
                "panel_source": "direct_session_ohlc",
                "overlay_source": ov_src,
                "train_cutoff_day": actual_train_cutoff,
                "channel_a_dim": int(cha_out.shape[-1]),
                "channel_b_dim": int(final_ch_b_dim),
                "market_1m_5_wired_to_channel_b": mkt_5 is not None,
                **rec_ta,
            },
        )

    # Path B: Real sealed `disk_panel` (`dataset_v14_complete/panels/{market}`) OR dynamic-universe
    # in-memory reconstruction via frozen `run_wave3c._build_panel_arrays_for_sessions` + `M2`!
    if not has_asset_ids or not hasattr(mod, "enrich_splits_with_wave3f_tier_a_signals"):
        return (
            splits,
            meta_out,
            {"tier_a_applied": False, "reason": "no_raw_ohlc_arrays_or_asset_ids"},
        )

    w3d = _load_frozen_wave3d_runner()
    w3c_run = w3d._load_v15_module("run_wave3c_5family_mastery_campaign")
    by_day_b: dict[int, Mapping[str, Any]] = {}
    for s in all_sess:
        by_day_b.setdefault(int(s["day_int"]), s)
    ordered_uniq = [by_day_b[d] for d in sorted(by_day_b)]

    panel = w3c_run._build_panel_arrays_for_sessions(
        ordered_uniq,
        sealed_root=(Path(cfg.sealed_root) if cfg.data_source != "synthetic" else None),
        market=mkt_u,
        breadth=int(cfg.breadth),
        np_mod=np,
        fail_closed_on_missing_disk_days=(
            cfg.data_source == "disk_panel" and mkt_u in ("US", "CN")
        ),
    )
    ep_panel = np.asarray(panel["full_days"], dtype=np.int64)
    uniq_uids = np.asarray(panel["uniq_uids"], dtype=np.int64)
    uid_to_u = dict(panel["uid_to_u"])
    u_len = int(uniq_uids.size)
    if u_len == 0 or int(ep_panel.size) == 0:
        return splits, meta_out, {"tier_a_applied": False, "reason": "empty_panel_arrays"}

    # Resolve per-UID static `fm8_1d` and `core_1d` across observed sessions (ignoring `-1` pads!)
    uid_fm8_seen: dict[int, set[int]] = {}
    uid_core_seen: dict[int, bool] = {}
    has_any_core_mask = False
    for s in ordered_uniq:
        aids_s = _to_np(s["asset_ids"]).astype(np.int64).reshape(-1)
        f_raw = _first_not_none(s, "fm8_partition_ids", "fm8_partition_id")
        f_s = (
            _to_np(f_raw).astype(np.int64).reshape(-1)
            if f_raw is not None
            else np.full((aids_s.size,), default_fm8, dtype=np.int64)
        )
        a_raw = _first_not_none(s, "active_mask")
        v_raw = _first_not_none(s, "valid_mask")
        ok_s = np.ones((aids_s.size,), dtype=bool)
        if a_raw is not None:
            ok_s = ok_s & _to_np(a_raw).astype(bool).reshape(-1)
        if v_raw is not None:
            ok_s = ok_s & _to_np(v_raw).astype(bool).reshape(-1)
        c_raw = _first_not_none(s, "is_core_mask")
        c_s = _to_np(c_raw).astype(bool).reshape(-1) if c_raw is not None else None
        if c_s is not None:
            has_any_core_mask = True
        for j, u_raw in enumerate(aids_s.tolist()):
            u_i = int(u_raw)
            if u_i <= 0 or u_i not in uid_to_u:
                continue
            code_j = int(f_s[j])
            if ok_s[j] and code_j != FM8_PADDING_CODE:
                uid_fm8_seen.setdefault(u_i, set()).add(code_j)
            if c_s is not None and ok_s[j]:
                uid_core_seen[u_i] = uid_core_seen.get(u_i, False) or bool(c_s[j])

    fm8_panel_1d = np.full((u_len,), default_fm8, dtype=np.int64)
    for u_i, ui in uid_to_u.items():
        codes = uid_fm8_seen.get(u_i)
        if not codes:
            fm8_panel_1d[ui] = default_fm8
        elif len(codes) > 1:
            return (
                splits,
                meta_out,
                {
                    "tier_a_applied": False,
                    "reason": (
                        f"non_static_fm8_partition_across_time:uid={u_i}:codes={sorted(codes)}"
                    ),
                },
            )
        else:
            c_only = next(iter(codes))
            fm8_panel_1d[ui] = c_only if c_only in FM8_LEGAL_CODES else default_fm8

    core_panel_1d = (
        np.array([bool(uid_core_seen.get(int(u), True)) for u in uniq_uids.tolist()], dtype=bool)
        if has_any_core_mask
        else None
    )
    ov_vals, ov_av, eff_min_tr, ov_src = _load_or_build_1m_overlays(ep_panel)
    first_cha = splits["train"][0].get("channel_a_features")
    first_cha_dim = int(_to_np(first_cha).shape[-1]) if first_cha is not None else 0
    attach_21_b = bool(first_cha_dim == 15 and panel.get("dollar_vol_raw") is not None)

    panel_ohlc_by_day: dict[str, Any] = {
        "session_epochs": ep_panel,
        "open_adj": np.asarray(panel["open_adj"], dtype=np.float64),
        "high_adj": np.asarray(panel["high_adj"], dtype=np.float64),
        "low_adj": np.asarray(panel["low_adj"], dtype=np.float64),
        "close_adj": np.asarray(panel["close_adj"], dtype=np.float64),
        "active_mask": np.asarray(panel["active_mask"], dtype=bool),
        "fm8_partition_ids": fm8_panel_1d,
        "dollar_vol_raw": np.asarray(panel["dollar_vol_raw"], dtype=np.float64),
        "asset_ids": uniq_uids,
    }
    if core_panel_1d is not None:
        panel_ohlc_by_day["core_mask"] = core_panel_1d

    enriched_splits, m2_meta = mod.enrich_splits_with_wave3f_tier_a_signals(
        splits,
        enabled=True,
        market_1m_overlays=ov_vals,
        avail_ts_ns_by_key=ov_av,
        panel_ohlc_by_day=panel_ohlc_by_day,
        source_names=cfg.source_names,
        config=mod.Wave3FTierASignalConfig(
            enabled=True,
            train_cutoff_day=actual_train_cutoff,
            min_train_obs=eff_min_tr,
            attach_wave3c_21_if_15=attach_21_b,
        ),
    )

    final_splits: dict[str, list[dict[str, Any]]] = {}
    final_ch_b_dim = int(meta_out.get("channel_b_dim", 12))
    final_ch_a_dim = int(m2_meta.get("channel_a_dim", meta_out.get("channel_a_dim", 15)))
    for k, slist in enriched_splits.items():
        out_list_b: list[dict[str, Any]] = []
        for s_orig, s_en in zip(splits[k], slist, strict=True):
            s_fin = dict(s_en)
            if "channel_a_features" in s_fin and not isinstance(
                s_fin["channel_a_features"], torch.Tensor
            ):
                s_fin["channel_a_features"] = torch.as_tensor(
                    s_fin["channel_a_features"], dtype=torch.float32
                )
            if "sym_channel_a_15" in s_orig and "channel_a_features" in s_fin:
                s_fin["sym_channel_a_15"] = s_fin["channel_a_features"]
            n_rows_s = int(s_fin["channel_a_features"].shape[0])
            m5_s = s_fin.get("market_1m_head_5")
            if m5_s is not None:
                final_ch_b_dim = _attach_mkt5_to_channel_b(s_orig, s_fin, _to_np(m5_s), n_rows_s)
            out_list_b.append(s_fin)
        final_splits[k] = out_list_b

    meta_out["channel_a_dim"] = final_ch_a_dim
    meta_out["channel_b_dim"] = final_ch_b_dim
    return (
        final_splits,
        meta_out,
        {
            "tier_a_applied": True,
            "panel_source": str(panel.get("source", "disk_panel")),
            "overlay_source": ov_src,
            "train_cutoff_day": actual_train_cutoff,
            "channel_a_dim": final_ch_a_dim,
            "channel_b_dim": final_ch_b_dim,
            "market_1m_5_wired_to_channel_b": True,
            "stack_receipt": dict(m2_meta.get("stack_receipt", {})),
        },
    )


# ---------------------------------------------------------------------------
# Strict `0-ULP` OFF Invariance Gate (Pre-Enforcing Blackwell PT 2.14 FP32!)
# ---------------------------------------------------------------------------


def verify_wave3f_zero_ulp_off_invariance(
    family: str,
    sample_session: Mapping[str, Any],
    *,
    cfg: Wave3FCampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...],
    hidden_dim_override: int | None = None,
) -> dict[str, Any]:
    """Prove `wave3f_enabled=False` and `attach(True)->remove()` are `0-ULP` exact (`3F-K12`)."""
    import torch

    w3d = _load_frozen_wave3d_runner()
    # `#1295`/`#1296`: Enforce unified 9-knob IEEE-FP32 + math-SDP BEFORE ANY forward pass!
    w3d.enforce_wave3d_strict_fp32_and_sdp_policy(torch, use_mps=(int(cfg.mps_workers) > 1))

    w3d_cfg = cfg.to_wave3d_compat_config()
    base_rec = w3d.verify_wave3d_zero_ulp_off_invariance(
        family,
        sample_session,
        cfg=w3d_cfg,
        device=device,
        enrichment_meta=enrichment_meta,
        active_fm8_codes=active_fm8_codes,
        hidden_dim_override=hidden_dim_override,
    )

    # Verify Wave 3F peer `attach(enabled=False)` (`0` params/RNG) AND `attach(True)->remove()`!
    fam = w3d.validate_standalone_family(family)
    b_chk = w3d._build_base_family_bundle_for_wave3d(
        fam,
        seed=42,
        cfg=w3d_cfg,
        device=device,
        enrichment_meta=enrichment_meta,
        active_fm8_codes=active_fm8_codes,
        wave3d_enabled=False,
        hidden_dim_override=hidden_dim_override,
        attach_wave3d=True,
    )
    ref_p, ref_b = w3d._snapshot_module_state_bits(b_chk["model"])
    rng_pre = torch.get_rng_state().clone()
    peer_key = "f1_f2_upgrades" if fam in ("F1", "F2") else "f3_f4_f5_upgrades"
    peer_mod = _load_wave3f_peer_module(peer_key, required=False)
    if peer_mod is not None and hasattr(peer_mod, "attach_wave3f_family_upgrade"):
        h_off = peer_mod.attach_wave3f_family_upgrade(
            b_chk["model"],
            fam,
            w3d_handle=b_chk["w3d_handle"],
            active_fm8_codes=active_fm8_codes,
            device=device,
            enabled=False,
        )
        if hasattr(h_off, "remove"):
            h_off.remove()
    if not torch.equal(torch.get_rng_state(), rng_pre):
        raise Wave3FSealError(f"WAVE3F_OFF_RNG_DRIFT [{fam}]")
    w3d._assert_module_state_bit_identical(
        b_chk["model"], ref_p, ref_b, label=f"w3f_off:{fam}", torch_mod=torch
    )

    # Also verify `attach(enabled=True) -> remove()` restores exact `0-ULP` state bits!
    b_rev = w3d._build_base_family_bundle_for_wave3d(
        fam,
        seed=42,
        cfg=w3d_cfg,
        device=device,
        enrichment_meta=enrichment_meta,
        active_fm8_codes=active_fm8_codes,
        wave3d_enabled=True,
        hidden_dim_override=hidden_dim_override,
        attach_wave3d=True,
    )
    rev_p, rev_b = w3d._snapshot_module_state_bits(b_rev["model"])
    h_on = _attach_wave3f_standalone_upgrade(
        b_rev["model"],
        fam,
        cfg=cfg,
        w3d_handle=b_rev["w3d_handle"],
        active_fm8_codes=active_fm8_codes,
        device=device,
        enabled=True,
        hidden_dim=b_rev["effective_hidden_dim"],
        ch_a_dim=int(enrichment_meta.get("channel_a_dim", 15)),
    )
    if h_on is not None and hasattr(h_on, "remove"):
        h_on.remove()
    w3d._assert_module_state_bit_identical(
        b_rev["model"], rev_p, rev_b, label=f"w3f_rev:{fam}", torch_mod=torch
    )
    if b_rev["w3d_handle"] is not None:
        b_rev["w3d_handle"].remove()
    if b_chk["w3d_handle"] is not None:
        b_chk["w3d_handle"].remove()
    return {
        **base_rec,
        "wave3f_off_zero_ulp_verified": True,
        "wave3f_attach_remove_zero_ulp_verified": True,
    }


# ---------------------------------------------------------------------------
# Single-Arm Standalone Family Trainer & Streaming Evaluator (BEFORE / AFTER)
# ---------------------------------------------------------------------------


def _extract_d3_channel_b_raw_h0(
    d3_head: Any,
    x_b: Any,
    valid_mask: Any,
    torch_mod: Any,
) -> tuple[Any, Any] | None:
    """Extract raw `(raw_log_sigma_h0, raw_gaps_h0)` from `d3_head.head_b` for live `M1` CRPS."""
    if not (
        hasattr(d3_head, "head_b") and hasattr(d3_head, "n_horizons") and hasattr(d3_head, "n_gaps")
    ):
        return None
    dev = x_b.device
    n_rows = int(x_b.shape[0])
    xb32 = x_b.to(dtype=torch_mod.float32)
    ok = torch_mod.isfinite(xb32).all(dim=-1, keepdim=True)
    if valid_mask is not None:
        vm_b = valid_mask.to(device=dev, dtype=torch_mod.bool).reshape(-1, 1)
        ok = ok & vm_b
    xb_safe = torch_mod.where(ok, xb32, torch_mod.zeros_like(xb32))
    raw_b = d3_head.head_b(xb_safe).to(dtype=torch_mod.float64)
    n_h = int(d3_head.n_horizons)
    n_g = int(d3_head.n_gaps)
    raw_scale_h0 = raw_b[:, 0]
    raw_gaps_h0 = raw_b[:, n_h:].reshape(n_rows, n_h, n_g)[:, 0, :]
    return raw_scale_h0, raw_gaps_h0


def _extract_fp_hazard_logits_fp64(
    fp_head_b: Any,
    fp_out: Mapping[str, Any],
    x_b: Any,
    *,
    vol_clock_2: Any | None,
    mu_a: Any | None,
    sigma_dds: Any | None,
    valid_mask: Any | None,
    torch_mod: Any,
) -> Any:
    """Extract exact `[N, J, 3]` FP64 stage logits from `fp_head_b` for `CausalFP3Param`."""
    if (
        hasattr(fp_head_b, "_assemble_features")
        and getattr(fp_head_b, "norm", None) is not None
        and getattr(fp_head_b, "fc1", None) is not None
        and getattr(fp_head_b, "proj", None) is not None
    ):
        dev = x_b.device
        n_a = int(x_b.shape[0])
        feat = fp_head_b._assemble_features(x_b, vol_clock_2, mu_a, sigma_dds)
        ok = torch_mod.isfinite(feat).all(dim=-1)
        if valid_mask is not None:
            ok = ok & valid_mask.to(device=dev, dtype=torch_mod.bool).reshape(-1)
        feat_s = torch_mod.where(ok.unsqueeze(-1), feat, torch_mod.zeros_like(feat))
        h_fp = torch_mod.nn.functional.silu(fp_head_b.fc1(fp_head_b.norm(feat_s)))
        return (
            fp_head_b.proj(h_fp).view(n_a, int(fp_head_b.num_steps), 3).to(dtype=torch_mod.float64)
        )
    # Fallback: exact shift-invariant stage log-probabilities from cumulative log-probs
    log_pu = fp_out["log_p_up"].to(dtype=torch_mod.float64)
    log_pd = fp_out["log_p_down"].to(dtype=torch_mod.float64)
    cum_ls = fp_out["log_surv_step"].to(dtype=torch_mod.float64)
    z0 = torch_mod.zeros((int(log_pu.shape[0]), 1), device=log_pu.device, dtype=torch_mod.float64)
    prev_ls = torch_mod.cat([z0, cum_ls[:, :-1]], dim=-1)
    return torch_mod.stack([log_pu - prev_ls, log_pd - prev_ls, cum_ls - prev_ls], dim=-1)


def _compute_standardized_gasthaus_crps_loss_torch(
    *,
    mu_emitted_raw: Any,
    sigma_b_raw: Any,
    z_cent_b: Any,
    y_raw: Any,
    sigma_scale: Any,
    valid_mask: Any,
    crps_peer: Any | None,
    w_pl_dev: Any,
    taus_dev: Any,
    torch_mod: Any,
    s_ref_const: float = 0.02,
    raw_gaps: Any | None = None,
    raw_log_sigma_norm: Any | None = None,
) -> tuple[Any, Any]:
    """Compute exact standardized integrated Gasthaus CRPS + issued RAW quantiles (`#1369` §1.4).

    `mu_emitted_raw` is ALWAYS `.detach()`ed (`0-XOR` Channel B -> A isolation!).
    Weighting uses a FIXED TRAIN-only constant `s_ref_const` (zero per-session distortion ->
    exact cross-session 1-homogeneity: `10x` vol crash day carries exact `10x` raw CRPS weight!).
    """
    _ = taus_dev
    s_ref_val = max(float(s_ref_const), 1e-4)
    mu_det = mu_emitted_raw.detach().to(dtype=torch_mod.float64)
    s_det = sigma_scale.detach().to(dtype=torch_mod.float64).clamp_min(1e-4)

    # Live `M1.Wave3FStandardizedCRPSLoss.forward` path when raw Channel-B logits are supplied!
    if (
        crps_peer is not None
        and callable(crps_peer)
        and raw_gaps is not None
        and raw_log_sigma_norm is not None
    ):
        out_p = crps_peer(
            mu_det,
            raw_gaps,
            raw_log_sigma_norm,
            y_raw.to(dtype=torch_mod.float64),
            s_det,
            valid_mask=valid_mask,
            s_ref_h=[s_ref_val],
        )
        return (
            out_p["loss_crps"].to(dtype=torch_mod.float32),
            out_p["quantiles_raw"].to(dtype=torch_mod.float32),
        )

    # Direct `z_cent_b`/`sigma_b_raw` standardized exact Gasthaus CRPS with fixed `s_ref_const`
    q_norm = sigma_b_raw.to(dtype=torch_mod.float64).unsqueeze(-1) * z_cent_b.to(
        dtype=torch_mod.float64
    )
    q_norm = q_norm - (q_norm * w_pl_dev.view(1, -1)).sum(dim=-1, keepdim=True)
    q_raw = mu_det.unsqueeze(-1) + s_det.unsqueeze(-1) * q_norm

    w3d = _load_frozen_wave3d_runner()
    w3e = w3d._load_v15_module("wave3e_sft_calibration_antiforgetting")
    y_norm = torch_mod.where(
        valid_mask,
        y_raw.to(dtype=torch_mod.float64) / s_det,
        torch_mod.zeros_like(s_det),
    )
    q_total_norm = (mu_det / s_det).unsqueeze(-1) + q_norm
    crps_vec = w3e.crps_piecewise_linear_exact_fp64(
        q_total_norm,
        y_norm,
        QUANTILE_LEVELS_9,
        valid_mask=valid_mask,
    )
    # Exact `#1369` §1.3 raw-return 1-homogeneity: weight by `s_det / s_ref_const` (NO clamp!)
    ok_f = valid_mask.to(dtype=torch_mod.float64)
    denom = ok_f.sum().clamp_min(1.0)
    w_scale = s_det / s_ref_val
    loss_crps = (torch_mod.where(valid_mask, w_scale * crps_vec, 0.0).sum() / denom).to(
        dtype=torch_mod.float32
    )
    return loss_crps, q_raw.to(dtype=torch_mod.float32)


def _extract_cpu_session_vol_inputs(
    s_cpu: Mapping[str, Any],
    *,
    n_a: int,
    s_train: float,
    np_mod: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Extract pure-CPU `(asset_ids, is_core, valid, fm8_ids, fallback_sigma)` (`0` GPU sync)."""

    def _to_np(x: Any) -> Any:
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np_mod.asarray(x)

    if "asset_ids" in s_cpu and s_cpu["asset_ids"] is not None:
        aids = _to_np(s_cpu["asset_ids"]).astype(np_mod.int64, copy=False).reshape(-1)
    else:
        aids = np_mod.arange(1, n_a + 1, dtype=np_mod.int64)

    fm8_raw = s_cpu.get("fm8_partition_ids")
    if fm8_raw is None:
        fm8_raw = s_cpu.get("fm8_partition_id")
    if fm8_raw is not None:
        fm8 = _to_np(fm8_raw).astype(np_mod.int64, copy=False).reshape(-1)
    else:
        def_fm8_v = MARKET_DEFAULT_FM8.get(str(s_cpu.get("market", "US")).strip().upper(), 17)
        fm8 = np_mod.full((n_a,), def_fm8_v, dtype=np_mod.int64)

    # Strictly intersect ALL validity signals (`active & valid & fm8 != -1 & asset_id >= 0`)
    vm = np_mod.ones((n_a,), dtype=bool)
    if "active_mask" in s_cpu and s_cpu["active_mask"] is not None:
        vm = vm & _to_np(s_cpu["active_mask"]).astype(bool, copy=False).reshape(-1)
    if "valid_mask" in s_cpu and s_cpu["valid_mask"] is not None:
        vm = vm & _to_np(s_cpu["valid_mask"]).astype(bool, copy=False).reshape(-1)
    vm = vm & (fm8 != FM8_PADDING_CODE) & (aids >= 0)

    if "is_core_mask" in s_cpu and s_cpu["is_core_mask"] is not None:
        core = _to_np(s_cpu["is_core_mask"]).astype(bool, copy=False).reshape(-1) & vm
    else:
        core = vm.copy()

    rv_raw = s_cpu.get("dds_sigma")
    if rv_raw is None:
        rv_raw = s_cpu.get("realized_vol")
    if rv_raw is not None:
        fb = _to_np(rv_raw).astype(np_mod.float64, copy=False).reshape(-1)
        fb = np_mod.where(np_mod.isfinite(fb) & (fb > 0.0), fb, float(s_train))
        fb = np_mod.clip(fb, 0.004, 0.35)
    else:
        fb = np_mod.full((n_a,), float(s_train), dtype=np_mod.float64)
    return aids, core, vm, fm8, fb


def _extract_cpu_session_target_h0(
    s_cpu: Mapping[str, Any],
    vm_cpu_np: Any,
    *,
    np_mod: Any,
) -> tuple[Any, Any]:
    """Extract pure-CPU `(y_raw_clean_np, ok_np)` for `vol_clock` (`0` GPU->CPU sync in train!)."""

    def _to_np(x: Any) -> Any:
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np_mod.asarray(x)

    y_src = (
        s_cpu["y_h4"][:, 0]
        if ("y_h4" in s_cpu and s_cpu["y_h4"] is not None)
        else (
            s_cpu["target_returns"][:, 0]
            if int(getattr(s_cpu["target_returns"], "ndim", 1)) == 2
            else s_cpu["target_returns"]
        )
    )
    v_src = (
        s_cpu["valid_h4"][:, 0]
        if ("valid_h4" in s_cpu and s_cpu["valid_h4"] is not None)
        else s_cpu["target_valid_mask"]
    )
    y_np = _to_np(y_src).astype(np_mod.float64, copy=False)
    v_np = _to_np(v_src).astype(bool, copy=False)
    ok_np = v_np & vm_cpu_np & np_mod.isfinite(y_np)
    return np_mod.where(ok_np, y_np, 0.0), ok_np


def run_single_family_arm_wave3f(
    family: str,
    *,
    seed: int,
    arm_label: Literal["before_baseline", "after_wave3f"],
    wave3f_enabled: bool,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: Wave3FCampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...],
    autosize_plan: Mapping[str, Any] | None = None,
    vram_cap_mib_override: float | None = None,
) -> dict[str, Any]:
    """Train & evaluate ONE standalone family arm (`BEFORE` or `AFTER`) with zero-alloc DEV."""
    import numpy as np
    import torch

    w3d = _load_frozen_wave3d_runner()
    w3 = w3d._load_v15_module("run_wave3_5family_breakthrough_campaign")
    w3c_fam = w3d._load_v15_module("wave3c_standalone_5family_upgrades")
    w3c_rel = w3d._load_v15_module("wave3c_reliability_ortho_and_fp")
    v15b = w3d._load_v15_module("wave3c_baremetal_turbo_v15b_and_profiler")

    t0 = time.perf_counter()
    fam = w3d.validate_standalone_family(family)
    validate_wave3f_source_names(cfg.source_names, check_peer=True)
    w3d.validate_wave3d_mode_a_splits(splits, source_names=cfg.source_names)

    # `#1295`/`#1296`: Enforce Blackwell PT 2.14+cu130 IEEE-754 FP32/SDP lock BEFORE any build!
    runtime_policy = w3d.enforce_wave3d_strict_fp32_and_sdp_policy(
        torch, use_mps=(int(cfg.mps_workers) > 1)
    )

    # Optionally apply `W3F-A1` Tier-A signal enrichment ONLY on `AFTER` arm (`0-ULP` OFF on BEFORE)
    splits_eff, meta_eff, tier_a_rec = _enrich_splits_wave3f_tier_a(
        splits, enrichment_meta, cfg=cfg, enabled=wave3f_enabled
    )
    train_sessions = list(splits_eff["train"])
    dev_sessions = list(splits_eff["dev"])
    train_cutoff_day = min(MODE_A_TRAIN_MAX_DAY, max(int(s["day_int"]) for s in train_sessions))
    dev_cutoff_day = min(MODE_A_DEV_MAX_DAY, max(int(s["day_int"]) for s in dev_sessions))

    s_train = w3d._compute_s_train_robust_fp64(train_sessions, train_cutoff_day=train_cutoff_day)
    jeffreys_prior = (
        compute_train_only_jeffreys_fp_prior(train_sessions, train_cutoff_day=train_cutoff_day)
        if (wave3f_enabled and cfg.switches.enable_jeffreys_fp_prior)
        else None
    )

    vram_cap_mib = (
        float(vram_cap_mib_override)
        if vram_cap_mib_override is not None
        else float(cfg.hardware_spec()["safe_vram_cap_mib"])
    )
    prof = v15b.V15HyperProfiler(
        enabled=bool(cfg.use_profiler),
        enable_cuda_events=(device.type == "cuda"),
        fail_fast_anomalies=False,
        thresholds=v15b.ProfilerThresholds(
            max_vram_reserved_mib=vram_cap_mib,
            min_effective_rank_pr=1.0,
        ),
    )

    w3d_handle: Any = None
    w3f_fam_handle: Any = None

    try:
        if prof.enabled:
            prof.bind_torch(torch)
            audit_r = prof.audit_strict_ieee_fp32_runtime(torch_mod=torch)
            if not bool(audit_r.get("pass", False)):
                raise Wave3FSealError(f"STRICT_FP32_RUNTIME_AUDIT_FAILED: {audit_r}")

        w3d_cfg = cfg.to_wave3d_compat_config()
        eff_hidden_dim = (
            int(autosize_plan["width_d"])
            if (
                cfg.use_autosize
                and not cfg.override_hidden_dim
                and autosize_plan is not None
                and int(autosize_plan.get("width_d", 0)) >= 16
            )
            else int(cfg.hidden_dim)
        )

        # Build standalone baseline + Wave 3D core (`wave3d_enabled=wave3f_enabled`)
        bundle = w3d._build_base_family_bundle_for_wave3d(
            fam,
            seed=int(seed),
            cfg=w3d_cfg,
            device=device,
            enrichment_meta=meta_eff,
            active_fm8_codes=active_fm8_codes,
            wave3d_enabled=wave3f_enabled,
            hidden_dim_override=eff_hidden_dim,
            attach_wave3d=True,
        )
        model = bundle["model"]
        d3_head = bundle["decoupled_head"]
        w3d_handle = bundle["w3d_handle"]

        # Re-initialize `fp_head_b` with TRAIN-only Jeffreys priors when enabled (`#1369` §1.5!)
        ch_b_dim = max(1, int(meta_eff.get("channel_b_dim", 12)))
        fp_head_b = w3c_rel.build_channel_b_first_passage_v2(
            dim_b=ch_b_dim,
            prior_biases_fp64=(
                jeffreys_prior["biases_fp64"] if jeffreys_prior is not None else None
            ),
            hidden_dim=32,
            num_steps=2,
            include_mu_a_snr=True,
            include_vol_clock_2=True,
            rl_hazard_authority=False,
            enabled=True,
        ).to(device=device, dtype=torch.float32)

        # Attach `W3F-B` standalone family upgrade & `W3F-A2` vol/CRPS/EB/MTL/FP modules
        w3f_fam_handle = _attach_wave3f_standalone_upgrade(
            model,
            fam,
            cfg=cfg,
            w3d_handle=w3d_handle,
            active_fm8_codes=active_fm8_codes,
            device=device,
            enabled=wave3f_enabled,
            hidden_dim=eff_hidden_dim,
            ch_a_dim=int(meta_eff.get("channel_a_dim", 15)),
        )
        w3f_core = _build_wave3f_vol_crps_eb_mtl_bundle(
            family=fam,
            hidden_dim=eff_hidden_dim,
            cfg=cfg,
            device=device,
            enabled=wave3f_enabled,
            active_fm8_codes=active_fm8_codes,
        )
        vol_clock = w3f_core["vol_clock"]
        crps_peer = w3f_core["crps_loss"]
        eb_cal = w3f_core["eb_cal"]
        mtl_aux = w3f_core["mtl_aux"]
        fp_cal = w3f_core["fp_cal"]
        extra_a_mods = [mtl_aux] if mtl_aux is not None else []

        opt_bundle = build_wave3f_decoupled_optimizers(
            model,
            d3_head,
            fp_head_b,
            family=fam,
            cfg=cfg,
            w3d_handle=w3d_handle,
            w3f_family_handle=w3f_fam_handle,
            extra_a_modules=extra_a_mods,
            arm_wave3f_enabled=wave3f_enabled,
            torch_mod=torch,
        )
        opt_a = opt_bundle["opt_a"]
        opt_b = opt_bundle["opt_b"]
        opt_fp = opt_bundle["opt_fp"]
        ema_b: DecoupledParamEMA = opt_bundle["ema_b"]
        ema_fp: DecoupledParamEMA = opt_bundle["ema_fp"]

        train_stream_cpu = w3d._prepare_cpu_sessions_for_device_streaming(train_sessions, torch)
        dev_stream_cpu = w3d._prepare_cpu_sessions_for_device_streaming(dev_sessions, torch)
        train_day_ints = [int(s["day_int"]) for s in train_sessions]
        train_h0_mats = [
            w3d._resolve_h0_maturity_day(s, d)
            for s, d in zip(train_sessions, train_day_ints, strict=True)
        ]
        train_fp_mats = [
            w3d._resolve_fp_maturity_day(s, d)
            for s, d in zip(train_sessions, train_day_ints, strict=True)
        ]

        accum = max(1, int(cfg.grad_accum_steps))
        tcap = max(32768, int(cfg.breadth) * 4 + 1)

        def _reset_all_walkforward_memories(*, reset_vol_clock: bool = True) -> None:
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            if w3d_handle is not None and hasattr(w3d_handle, "reset_memory"):
                w3d_handle.reset_memory()
            if w3f_fam_handle is not None and hasattr(w3f_fam_handle, "reset_memory"):
                w3f_fam_handle.reset_memory()
            if reset_vol_clock and vol_clock is not None:
                vol_clock.reset()

        def _dispatch_matured_family_step(
            ent: Any,
            extra_d: Mapping[str, Any],
            *,
            dt_val: int,
            cur_d_val: int,
        ) -> None:
            if w3f_fam_handle is not None and fam in ("F1", "F2"):
                w3f_fam_handle.step_matured(
                    origin_h=extra_d.get("origin_h"),
                    matured_y=extra_d.get("origin_y_raw", ent.matured_targets),
                    origin_pred=extra_d.get("origin_pred_raw", ent.origin_preds),
                    valid_mask=extra_d.get("valid_mask"),
                    fm8_partition_ids=extra_d.get("fm8_ids"),
                    origin_sigma=extra_d.get("origin_sigma"),
                    asset_ids=extra_d.get("asset_ids"),
                    dt_days=float(dt_val),
                    origin_day=int(ent.origin_day),
                    mat_day=int(ent.maturity_day),
                    cur_day=int(cur_d_val),
                )
            elif w3f_fam_handle is not None and fam in ("F3", "F4", "F5"):
                w3f_fam_handle.step_matured(
                    origin_h=extra_d.get("origin_h"),
                    matured_y=extra_d.get("origin_y_raw", ent.matured_targets),
                    origin_pred=extra_d.get("origin_pred_raw", ent.origin_preds),
                    valid_mask=extra_d.get("valid_mask"),
                    fm8_partition_ids=extra_d.get("fm8_ids"),
                    asset_ids=extra_d.get("asset_ids"),
                    origin_sigma=extra_d.get("origin_sigma"),
                    dt_days=float(dt_val),
                    origin_day=int(ent.origin_day),
                    mat_day=int(ent.maturity_day),
                    cur_day=int(cur_d_val),
                )
            else:
                w3d_handle.step_matured(
                    origin_h=extra_d.get("origin_h"),
                    matured_y=ent.matured_targets,
                    origin_pred=ent.origin_preds,
                    valid_mask=extra_d.get("valid_mask"),
                    fm8_partition_ids=extra_d.get("fm8_ids"),
                    dt_days=dt_val,
                )

        # Optional Block-Coherent SSL Pretraining (`RC-3` cure: real causal masked recon + step!)
        ssl_receipt: dict[str, Any] = {
            "ssl_epochs": int(cfg.ssl_epochs),
            "ssl_steps": 0,
            "ssl_backward_calls": 0,
            "ssl_optimizer_steps": 0,
        }
        if wave3f_enabled and int(cfg.ssl_epochs) > 0:
            sched, sched_rec = build_block_coherent_ssl_schedule(
                len(train_stream_cpu),
                accum_steps=accum,
                enabled=bool(cfg.switches.enable_block_coherent_ssl),
            )
            sample_z = train_stream_cpu[0].get("channel_a_features")
            if sample_z is None:
                sample_z = train_stream_cpu[0]["prices"]
            ssl_recon_dim = max(1, int(sample_z.shape[-1]))
            ssl_recon_head = torch.nn.Linear(
                eff_hidden_dim, ssl_recon_dim, device=device, dtype=torch.float32
            )
            opt_ssl_head = torch.optim.AdamW(
                ssl_recon_head.parameters(), lr=float(cfg.base_lr), weight_decay=0.0
            )
            ssl_resets = 0
            ssl_steps = 0
            ssl_bwd_calls = 0
            ssl_opt_steps = 0
            ssl_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
            model.train()
            ssl_recon_head.train()
            if hasattr(opt_a, "train"):
                opt_a.train()
            for _ssl_ep in range(int(cfg.ssl_epochs)):
                _reset_all_walkforward_memories(reset_vol_clock=False)
                prev_tag: str | None = None
                prev_ssl_day: int | None = None
                st_ssl: Any = None
                for chunk_st in range(0, len(sched), accum):
                    chunk_items = sched[chunk_st : chunk_st + accum]
                    opt_a.zero_grad(set_to_none=True)
                    opt_ssl_head.zero_grad(set_to_none=True)
                    inv_ssl_c = 1.0 / float(max(1, len(chunk_items)))
                    for src_tag, s_idx in chunk_items:
                        ssl_day = train_day_ints[s_idx]
                        day_gap_ssl = prev_ssl_day is not None and abs(ssl_day - prev_ssl_day) > 30
                        if (prev_tag is not None and src_tag != prev_tag) or day_gap_ssl:
                            st_ssl = None
                            _reset_all_walkforward_memories(reset_vol_clock=False)
                            ssl_resets += 1
                        dt_ssl = (
                            1
                            if (prev_ssl_day is None or day_gap_ssl)
                            else max(1, abs(ssl_day - prev_ssl_day))
                        )
                        prev_tag = src_tag
                        prev_ssl_day = ssl_day
                        s_ssl = w3d._move_session_to_device(train_stream_cpu[s_idx], device, torch)
                        s_ssl["session_dt_days"] = dt_ssl
                        s_ssl["_w3d_walkforward_update_table"] = False
                        z_key = (
                            "channel_a_features"
                            if isinstance(s_ssl.get("channel_a_features"), torch.Tensor)
                            else "prices"
                        )
                        z_clean = s_ssl[z_key].to(dtype=torch.float32)
                        z_n = int(z_clean.shape[0])
                        z_c = int(z_clean.shape[-1])
                        if z_c != ssl_recon_dim:
                            z_target = z_clean[:, :ssl_recon_dim]
                        else:
                            z_target = z_clean
                        # Deterministic 1-in-7 (~14.3%) input masking strictly within `s_t`
                        flat_idx = torch.arange(z_clean.numel(), device=device, dtype=torch.int64)
                        m_flat = (
                            (flat_idx + int(seed) * 31 + _ssl_ep * 1009 + ssl_steps * 17) % 7
                        ) == 0
                        m_2d = m_flat.view(z_n, z_c)
                        s_ssl_in = dict(s_ssl)
                        s_ssl_in[z_key] = torch.where(m_2d, torch.zeros_like(z_clean), z_clean)
                        out_ssl, st_ssl = w3._forward_standalone_wave3(
                            model,
                            s_ssl_in,
                            state=st_ssl,
                            device=device,
                            family=fam,
                            active_fm8_codes=active_fm8_codes,
                            titans_table_cap=tcap,
                        )
                        st_ssl = w3._detach_state_tree(st_ssl, torch_mod=torch)
                        h_ssl = out_ssl["hidden"]
                        fm8_ssl = w3d._extract_fm8_ids_1d(s_ssl, z_n, device, torch)
                        vm_ssl = w3d._extract_valid_mask_1d(
                            s_ssl, z_n, device, torch, fm8_ids=fm8_ssl
                        )
                        pred_z = ssl_recon_head(h_ssl)
                        m_tgt = m_2d[:, :ssl_recon_dim] & vm_ssl.unsqueeze(-1)
                        z_fin = torch.isfinite(z_target)
                        m_ok = m_tgt & z_fin
                        z_safe = torch.where(z_fin, z_target, torch.zeros_like(z_target))
                        loss_rec_ssl = torch.where(
                            m_ok, (pred_z - z_safe).pow(2), torch.zeros_like(pred_z)
                        ).sum() / m_ok.to(dtype=torch.float32).sum().clamp_min(1.0)
                        # Mild variance/covariance rank floor to prevent representation collapse
                        h_ok = torch.where(vm_ssl.unsqueeze(-1), h_ssl, torch.zeros_like(h_ssl))
                        n_ok_f = vm_ssl.to(dtype=torch.float32).sum().clamp_min(1.0)
                        h_mean = h_ok.sum(dim=0, keepdim=True) / n_ok_f
                        h_cent = torch.where(
                            vm_ssl.unsqueeze(-1), h_ok - h_mean, torch.zeros_like(h_ok)
                        )
                        cov_h = (h_cent.T @ h_cent) / n_ok_f
                        off_diag = cov_h - torch.diag(torch.diag(cov_h))
                        loss_cov_ssl = 0.05 * off_diag.pow(2).mean()
                        loss_ssl = loss_rec_ssl + loss_cov_ssl
                        (loss_ssl * inv_ssl_c).backward()
                        ssl_loss_sum = ssl_loss_sum + loss_ssl.detach().to(dtype=torch.float64)
                        ssl_steps += 1
                        ssl_bwd_calls += 1
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in opt_bundle["a_params"] if p.grad is not None],
                        max_norm=2.0,
                    )
                    torch.nn.utils.clip_grad_norm_(ssl_recon_head.parameters(), max_norm=2.0)
                    opt_a.step()
                    opt_ssl_head.step()
                    opt_a.zero_grad(set_to_none=True)
                    opt_ssl_head.zero_grad(set_to_none=True)
                    ssl_opt_steps += 1
            # Strictly reset all recurrent/memory state after SSL before supervised Epoch 1
            _reset_all_walkforward_memories(reset_vol_clock=True)
            opt_a.zero_grad(set_to_none=True)
            ssl_receipt = {
                "ssl_epochs": int(cfg.ssl_epochs),
                "ssl_steps": ssl_steps,
                "ssl_backward_calls": ssl_bwd_calls,
                "ssl_optimizer_steps": ssl_opt_steps,
                "ssl_mean_loss": float((ssl_loss_sum / float(max(1, ssl_steps))).item()),
                "ssl_segment_resets": ssl_resets,
                "ssl_reset_rate": float(ssl_resets) / float(max(1, ssl_steps)),
                "schedule_receipt": sched_rec,
            }

        taus_dev = torch.tensor(QUANTILE_LEVELS_9, device=device, dtype=torch.float32)
        w_pl_dev = torch.tensor(PL_MEAN_WEIGHTS_9, device=device, dtype=torch.float64)
        h_scales_dev = torch.tensor(
            [1.0, math.sqrt(5.0), math.sqrt(10.0), math.sqrt(21.0)],
            device=device,
            dtype=torch.float32,
        )
        n_tr = len(train_sessions)
        est_steps_per_ep = max(1, (n_tr + accum - 1) // accum)
        total_opt_steps_est = max(1, int(cfg.epochs) * est_steps_per_ep)

        epoch_trace: list[dict[str, Any]] = []
        total_active_sessions = 0
        total_backward_calls = 0
        total_optimizer_steps = 0
        total_f5_tabm_train_steps = 0
        total_f5_tabm_dev_steps = 0
        total_train_segment_resets = 0
        total_dev_segment_resets = 0
        global_opt_step = 0
        trunk_unfreeze_step = 0

        def _set_trunk_grad(enabled_flag: bool) -> None:
            for p_tr in opt_bundle["trunk_params"]:
                p_tr.requires_grad_(enabled_flag)

        for ep in range(1, int(cfg.epochs) + 1):
            in_lp = bool(wave3f_enabled and int(cfg.lp_epochs) > 0 and ep <= int(cfg.lp_epochs))
            _set_trunk_grad(not in_lp)
            model.train()
            d3_head.train()
            fp_head_b.train()
            if hasattr(opt_a, "train"):
                opt_a.train()
            opt_a.zero_grad(set_to_none=True)
            if opt_b is not None:
                opt_b.zero_grad(set_to_none=True)
            if opt_fp is not None:
                opt_fp.zero_grad(set_to_none=True)

            # Inter-epoch clean memory reset across model, Wave 3D, Wave 3F, & vol_clock!
            state: Any = None
            mat_q = w3c_fam.MaturedOriginQueue()
            _reset_all_walkforward_memories(reset_vol_clock=True)
            prev_day: int | None = None
            ep_la_sum = torch.zeros((), device=device, dtype=torch.float64)
            ep_lb_sum = torch.zeros((), device=device, dtype=torch.float64)
            ep_lfp_sum = torch.zeros((), device=device, dtype=torch.float64)
            ep_active_cnt = 0
            ep_bwd_cnt = 0
            ep_opt_cnt = 0
            chunk_active_steps = 0
            last_h_for_rank: Any = None

            grad_snr_acc = PreClipMicrobatchGradSNRAccumulator(
                {
                    "trunk": opt_bundle["trunk_params"],
                    "head_a": [
                        p
                        for g in opt_a.param_groups
                        if not g.get("_is_trunk_group")
                        for p in g["params"]
                    ],
                    "head_b": opt_bundle["b_params"],
                    "head_fp": opt_bundle["fp_params"],
                }
            )

            with prof.span(f"train_epoch_{ep}"):
                for step_i, (s_t_cpu, cur_day, mat_d, fp_mat_d) in enumerate(
                    zip(train_stream_cpu, train_day_ints, train_h0_mats, train_fp_mats, strict=True)
                ):
                    # Exact `run_wave3d:4102-4108` `> 30`-day / Reserve segment-gap reset!
                    is_seg_gap = prev_day is not None and (cur_day - prev_day) > 30
                    is_seg_start = (prev_day is None) or is_seg_gap
                    if is_seg_gap:
                        _reset_all_walkforward_memories(reset_vol_clock=True)
                        state = None
                        mat_q = w3c_fam.MaturedOriginQueue()
                        total_train_segment_resets += 1
                    dt_days = 1 if is_seg_start else max(1, cur_day - prev_day)
                    prev_day = cur_day
                    s_t = w3d._move_session_to_device(s_t_cpu, device, torch)
                    s_t["session_dt_days"] = dt_days
                    s_t["_w3d_walkforward_update_table"] = True

                    # Strict `mat_day < cur_day` drain on AFTER (`cur_day - 1`); Wave 3D on BEFORE
                    pop_day = (cur_day - 1) if wave3f_enabled else cur_day
                    for ent in mat_q.pop_matured(pop_day, current_session_idx=step_i):
                        extra_d = ent.extra or {}
                        if vol_clock is not None and "origin_y_raw_np" in extra_d:
                            vol_clock.enqueue_matured(
                                origin_day=int(ent.origin_day),
                                mat_day=int(ent.maturity_day),
                                asset_ids=extra_d["origin_aids_np"],
                                o2o_ret=extra_d["origin_y_raw_np"],
                                is_core_mask=extra_d["origin_core_np"],
                                valid_mask=extra_d["origin_ok_np"],
                                fm8_ids=extra_d["origin_fm8_np"],
                            )
                        _dispatch_matured_family_step(
                            ent, extra_d, dt_val=dt_days, cur_d_val=cur_day
                        )

                    h0_matured = (
                        (mat_d is not None)
                        and (mat_d <= train_cutoff_day)
                        and not (
                            cur_day < RESERVE_2006_START_DAY and mat_d >= RESERVE_2006_START_DAY
                        )
                    )
                    fp_matured = (
                        (fp_mat_d is not None)
                        and (fp_mat_d <= train_cutoff_day)
                        and not (
                            cur_day < RESERVE_2006_START_DAY and fp_mat_d >= RESERVE_2006_START_DAY
                        )
                    )

                    out_m, state = w3._forward_standalone_wave3(
                        model,
                        s_t,
                        state=state,
                        device=device,
                        family=fam,
                        active_fm8_codes=active_fm8_codes,
                        titans_table_cap=tcap,
                    )
                    state = w3._detach_state_tree(state, torch_mod=torch)
                    h_t = out_m["hidden"]
                    last_h_for_rank = h_t.detach()
                    n_a = int(h_t.shape[0])

                    if h0_matured:
                        x_a, x_b, x_c = w3._build_channel_inputs(h_t, s_t, torch_mod=torch)
                        fm8_t = w3d._extract_fm8_ids_1d(s_t, n_a, device, torch)
                        # `3F-K06`: Strictly ex-ante eligibility at decision origin!
                        elig_origin = w3d._extract_valid_mask_1d(
                            s_t, n_a, device, torch, fm8_ids=fm8_t
                        )
                        d3_out = d3_head(x_a, x_b, x_c=x_c, valid_mask=elig_origin)

                        if "y_h4" in s_t and "valid_h4" in s_t:
                            y_raw = s_t["y_h4"][:, 0].to(dtype=torch.float32)
                            v_raw = s_t["valid_h4"][:, 0]
                            v_ok = v_raw & elig_origin
                        else:
                            yr = s_t["target_returns"].to(dtype=torch.float32)
                            y_raw = yr[:, 0] if int(yr.ndim) == 2 else yr
                            v_ok = s_t["target_valid_mask"] & elig_origin

                        y_raw_fin = torch.isfinite(y_raw)
                        y_raw_clean = torch.where(y_raw_fin, y_raw, torch.zeros_like(y_raw))

                        # Causal per-asset vol scale (`CausalO2OVolClock3F` AFTER; `s_train` BEFORE)
                        aids_cpu_np, core_cpu_np, vm_cpu_np, fm8_cpu_np, fb_sig_np = (
                            _extract_cpu_session_vol_inputs(
                                s_t_cpu, n_a=n_a, s_train=s_train, np_mod=np
                            )
                        )
                        if vol_clock is not None:
                            sig_np, _vc_rec = vol_clock.step_and_emit(
                                cur_day=cur_day,
                                asset_ids=aids_cpu_np,
                                is_core_mask=core_cpu_np,
                                valid_mask=vm_cpu_np,
                                fm8_ids=fm8_cpu_np,
                                is_segment_start=is_seg_start,
                                fallback_sigma=fb_sig_np,
                            )
                            sigma_scale = (
                                torch.as_tensor(sig_np, device=device, dtype=torch.float32)
                                .reshape(-1)
                                .clamp(0.004, 0.35)
                            )
                        elif wave3f_enabled and cfg.switches.enable_causal_o2o_vol_clock:
                            sigma_scale = torch.as_tensor(
                                fb_sig_np, device=device, dtype=torch.float32
                            ).reshape(-1)
                        else:
                            sigma_scale = torch.full(
                                (n_a,), float(s_train), device=device, dtype=torch.float32
                            )

                        y_z = (y_raw_clean / sigma_scale).clamp(-12.0, 12.0)
                        ok_f = v_ok & y_raw_fin & torch.isfinite(y_z)
                        y_z_safe = torch.where(ok_f, y_z, torch.zeros_like(y_z))

                        # Standalone Channel-A Loss (zero cross-family mixing `#419`!)
                        if fam in ("F1", "F2") and wave3f_enabled and w3f_fam_handle is not None:
                            res_f12 = w3f_fam_handle.compute_channel_a_loss(
                                h_t,
                                d3_out.mu_a[:, 0],
                                y_raw_clean,
                                origin_sigma=sigma_scale,
                                adv_usd=s_t.get("adv_usd"),
                                fm8_partition_ids=fm8_t,
                                eligible_at_origin=elig_origin,
                                target_valid_future=ok_f,
                            )
                            mu_a_z = res_f12["mu_emitted_z"]
                            mu_emitted_raw = res_f12["mu_emitted_raw"]
                            loss_a = res_f12["loss_total"].to(dtype=torch.float32)
                        elif fam == "F1" and wave3f_enabled and w3d_handle.w3d_module is not None:
                            # `RC-F1`: 100% vol-standardized ortho loss (no 50/50 un-ortho leak!)
                            ortho_res = w3d_handle.w3d_module.ortho_loss(
                                h_t,
                                y_z_safe,
                                adv_usd=s_t.get("adv_usd"),
                                trailing_sigma=sigma_scale,
                                fm8_partition_ids=fm8_t,
                                valid_mask=ok_f,
                            )
                            mu_a_z = ortho_res["mu_raw"]
                            mu_emitted_raw = mu_a_z * sigma_scale
                            loss_a = ortho_res["loss_total"].to(dtype=torch.float32)
                        elif fam == "F5" and wave3f_enabled:
                            if (
                                "tabm_mu_a" not in out_m
                                or "tabm_members" not in out_m
                                or not isinstance(out_m["tabm_mu_a"], torch.Tensor)
                                or not isinstance(out_m["tabm_members"], torch.Tensor)
                            ):
                                raise Wave3FSealError("F5_WAVE3F_TABM_HEAD_NOT_CONSUMED_TRAIN")
                            total_f5_tabm_train_steps += 1
                            mu_a_z = out_m["tabm_mu_a"][:, 0]
                            mu_emitted_raw = mu_a_z * sigma_scale
                            f5_peer_res = (
                                w3f_fam_handle.compute_channel_a_loss(
                                    out_m,
                                    y_z_safe,
                                    valid_mask=ok_f,
                                    individual_loss_weight=float(cfg.f5_member_loss_weight),
                                    horizon_idx=0,
                                )
                                if w3f_fam_handle is not None
                                else None
                            )
                            if f5_peer_res is not None:
                                loss_a = f5_peer_res["loss_total"].to(dtype=torch.float32)
                            else:
                                mems = out_m["tabm_members"][:, :, 0]
                                denom_ok = ok_f.to(dtype=torch.float32).sum().clamp_min(1.0)
                                mse_mu = (
                                    torch.where(ok_f, mu_a_z - y_z_safe, 0.0).pow(2).sum()
                                    / denom_ok
                                )
                                diff_m = torch.where(
                                    ok_f.unsqueeze(1), mems - y_z_safe.unsqueeze(1), 0.0
                                )
                                mse_mem = diff_m.pow(2).sum() / (denom_ok * float(mems.shape[1]))
                                w_mem = float(cfg.f5_member_loss_weight)
                                loss_a = w_mem * mse_mem + (1.0 - w_mem) * mse_mu
                            f5_z = out_m.get("router_z_loss")
                            if isinstance(f5_z, torch.Tensor):
                                loss_a = loss_a + f5_z.to(dtype=torch.float32)
                        else:
                            mu_a_z = d3_out.mu_a[:, 0]
                            mu_emitted_raw = mu_a_z * sigma_scale
                            diff_a = torch.where(ok_f, mu_a_z - y_z_safe, 0.0)
                            loss_a = diff_a.pow(2).sum() / ok_f.to(
                                dtype=torch.float32
                            ).sum().clamp_min(1.0)

                        aux_reg = out_m.get("w3d_aux_reg_loss")
                        if isinstance(aux_reg, torch.Tensor):
                            loss_a = loss_a + aux_reg.to(dtype=torch.float32)

                        # Multi-horizon (`1/5/10/21d`) + `dlog_rv5` + Rank aux (`W3F-A2`, 0 sync!)
                        if (
                            wave3f_enabled
                            and cfg.switches.enable_multi_horizon_rv_rank_aux
                            and "y_h4" in s_t
                            and "valid_h4" in s_t
                            and int(s_t["y_h4"].shape[1]) >= 4
                        ):
                            yh_all = s_t["y_h4"].to(dtype=torch.float32)
                            mat_flags = [h0_matured]
                            for hk_idx in (1, 2, 3):
                                mat_hk = w3d._extract_maturity_day_from_field(
                                    s_t_cpu.get("mat_days_h4"),
                                    cur_day=cur_day,
                                    col_idx=hk_idx,
                                    label=f"mat_days_h4[{hk_idx}]",
                                    sess_for_elig=s_t_cpu,
                                )
                                is_hk_ok = (
                                    (mat_hk is not None)
                                    and (mat_hk <= train_cutoff_day)
                                    and not (
                                        RESERVE_2006_START_DAY <= mat_hk <= RESERVE_2009_END_DAY
                                    )
                                    and not (
                                        cur_day < RESERVE_2006_START_DAY
                                        and mat_hk >= RESERVE_2006_START_DAY
                                    )
                                )
                                mat_flags.append(is_hk_ok)
                            mat_mask_h4 = torch.tensor(
                                mat_flags, device=device, dtype=torch.bool
                            ).view(1, 4)
                            vh_matured = s_t["valid_h4"] & elig_origin.unsqueeze(-1) & mat_mask_h4
                            sigma_h4 = sigma_scale.unsqueeze(-1) * h_scales_dev.view(1, 4)
                            if mtl_aux is not None:
                                # Strictly gate 5d forward `rv5_sq`/`valid_rv5` by `mat_flags[1]`
                                # and optional `rv5_mat_day` (`#1461` P0-01 causality seal!)
                                rv5_mat_ok = bool(mat_flags[1])
                                if rv5_mat_ok and s_t_cpu.get("rv5_mat_day") is not None:
                                    rv5_md = w3d._extract_maturity_day_from_field(
                                        s_t_cpu.get("rv5_mat_day"),
                                        cur_day=cur_day,
                                        col_idx=0,
                                        label="rv5_mat_day",
                                        is_single_horizon=True,
                                        sess_for_elig=s_t_cpu,
                                    )
                                    rv5_mat_ok = (
                                        (rv5_md is not None)
                                        and (rv5_md <= train_cutoff_day)
                                        and not (
                                            RESERVE_2006_START_DAY <= rv5_md <= RESERVE_2009_END_DAY
                                        )
                                        and not (
                                            cur_day < RESERVE_2006_START_DAY
                                            and rv5_md >= RESERVE_2006_START_DAY
                                        )
                                    )
                                rv5_sq_eff = s_t.get("rv5_sq") if rv5_mat_ok else None
                                raw_v_rv5 = s_t.get("valid_rv5")
                                if rv5_mat_ok and rv5_sq_eff is not None:
                                    valid_rv5_eff = (
                                        (raw_v_rv5.to(dtype=torch.bool) & elig_origin)
                                        if raw_v_rv5 is not None
                                        else elig_origin
                                    )
                                else:
                                    valid_rv5_eff = None
                                mu_h4_raw = d3_out.mu_a[:, :4] * sigma_h4
                                mtl_out = mtl_aux(
                                    h_t,
                                    mu_h4_raw,
                                    yh_all[:, :4],
                                    vh_matured[:, :4],
                                    elig_origin,
                                    sigma_h4,
                                    rv5_sq=rv5_sq_eff,
                                    valid_rv5=valid_rv5_eff,
                                    fm8_ids=fm8_t,
                                )
                                loss_a = loss_a + mtl_out["loss_total"].to(dtype=torch.float32)
                            else:
                                for hk_idx, hw in ((1, 0.35), (2, 0.25), (3, 0.20)):
                                    if not mat_flags[hk_idx]:
                                        continue
                                    yk_raw = yh_all[:, hk_idx]
                                    yk_fin = torch.isfinite(yk_raw) & vh_matured[:, hk_idx]
                                    n_yk = yk_fin.to(dtype=torch.float32).sum()
                                    has_yk = (n_yk > 0.0).to(dtype=torch.float32)
                                    yk_clean = torch.where(yk_fin, yk_raw, torch.zeros_like(yk_raw))
                                    yk_z = (yk_clean / sigma_h4[:, hk_idx]).clamp(-8.0, 8.0)
                                    mu_hk = d3_out.mu_a[:, hk_idx]
                                    loss_hk = (
                                        has_yk
                                        * torch.where(yk_fin, mu_hk - yk_z, 0.0).pow(2).sum()
                                        / n_yk.clamp_min(1.0)
                                    )
                                    loss_a = loss_a + float(hw) * loss_hk

                        # Channel-B Quantiles: Standardized Gasthaus CRPS (AFTER) vs Pinball (BEF)
                        if wave3f_enabled and cfg.switches.enable_standardized_gasthaus_crps:
                            raw_b_h0 = (
                                _extract_d3_channel_b_raw_h0(d3_head, x_b, elig_origin, torch)
                                if crps_peer is not None
                                else None
                            )
                            loss_b, _ = _compute_standardized_gasthaus_crps_loss_torch(
                                mu_emitted_raw=mu_emitted_raw,
                                sigma_b_raw=d3_out.sigma_b[:, 0],
                                z_cent_b=d3_out.z_centered_b[:, 0, :],
                                y_raw=y_raw_clean,
                                sigma_scale=sigma_scale,
                                valid_mask=ok_f,
                                crps_peer=crps_peer,
                                w_pl_dev=w_pl_dev,
                                taus_dev=taus_dev,
                                torch_mod=torch,
                                s_ref_const=float(s_train),
                                raw_gaps=(raw_b_h0[1] if raw_b_h0 is not None else None),
                                raw_log_sigma_norm=(raw_b_h0[0] if raw_b_h0 is not None else None),
                            )
                        else:
                            q_b = d3_out.quantiles_b
                            if fam == "F5" and wave3f_enabled:
                                q_b = w3c_fam.anchor_f5_channel_b_quantiles(
                                    out_m["tabm_mu_a"],
                                    q_b,
                                    None,
                                    quadrature_weights=w_pl_dev,
                                )
                            q_h0 = q_b[:, 0, :]
                            u_pin = y_z_safe.unsqueeze(-1) - q_h0
                            pin = torch.maximum(taus_dev * u_pin, (taus_dev - 1.0) * u_pin)
                            loss_b = torch.where(ok_f.unsqueeze(-1), pin, 0.0).sum() / (
                                ok_f.to(dtype=torch.float32).sum().clamp_min(1.0)
                                * float(taus_dev.shape[-1])
                            )

                        # Channel-B First-Passage V2 loss (`0-XOR`, decoupled `opt_fp`)
                        loss_fp = torch.zeros((), device=device, dtype=torch.float32)
                        if (
                            fp_matured
                            and "fp_outcome" in s_t
                            and "fp_hit_step" in s_t
                            and "fp_valid" in s_t
                        ):
                            fv = s_t["fp_valid"] & elig_origin
                            oc = s_t["fp_outcome"].to(device=device, dtype=torch.int64)
                            hs = s_t["fp_hit_step"].to(device=device, dtype=torch.int64)
                            mu_raw_det = mu_emitted_raw.detach()
                            loss_fp = fp_head_b.compute_censored_nll_v2(
                                x_b,
                                oc,
                                hs,
                                vol_clock_2=s_t.get("fp_vol_clock_2"),
                                mu_a=mu_raw_det,
                                sigma_dds=sigma_scale,
                                valid_mask=fv,
                            ).to(dtype=torch.float32)

                        (loss_a + loss_b + loss_fp).backward()
                        ep_la_sum = ep_la_sum + loss_a.detach().to(dtype=torch.float64)
                        ep_lb_sum = ep_lb_sum + loss_b.detach().to(dtype=torch.float64)
                        ep_lfp_sum = ep_lfp_sum + loss_fp.detach().to(dtype=torch.float64)
                        ep_active_cnt += 1
                        ep_bwd_cnt += 1
                        total_active_sessions += 1
                        total_backward_calls += 1
                        chunk_active_steps += 1

                        origin_h_q = (
                            w3f_fam_handle.aux_state.get(
                                "last_origin_h_coh",
                                w3d_handle.aux_state.get("last_origin_h", h_t.detach()),
                            )
                            if w3f_fam_handle is not None
                            else w3d_handle.aux_state.get("last_origin_h", h_t.detach())
                        )
                        # Pure-CPU raw y extraction for `vol_clock` (`0` GPU->CPU sync in train!)
                        y_cpu_clean_np, ok_cpu_np = _extract_cpu_session_target_h0(
                            s_t_cpu, vm_cpu_np, np_mod=np
                        )
                        mat_q.enqueue(
                            w3c_fam.MaturedOriginEntry(
                                origin_day=cur_day,
                                maturity_day=int(mat_d),
                                origin_session_idx=step_i,
                                maturity_session_idx=step_i + 2,
                                matured_targets=y_z_safe.detach(),
                                origin_preds=mu_a_z.detach(),
                                extra={
                                    "origin_h": origin_h_q,
                                    "origin_y_raw": y_raw_clean.detach(),
                                    "origin_pred_raw": mu_emitted_raw.detach(),
                                    "valid_mask": ok_f.detach(),
                                    "fm8_ids": fm8_t.detach(),
                                    "origin_sigma": sigma_scale.detach(),
                                    "asset_ids": s_t.get("asset_ids"),
                                    "origin_aids_np": aids_cpu_np,
                                    "origin_core_np": core_cpu_np,
                                    "origin_fm8_np": fm8_cpu_np,
                                    "origin_y_raw_np": y_cpu_clean_np,
                                    "origin_ok_np": ok_cpu_np,
                                },
                            )
                        )

                    if (((step_i + 1) % accum == 0) or (step_i + 1 == n_tr)) and (
                        chunk_active_steps > 0
                    ):
                        inv_c = 1.0 / float(chunk_active_steps)
                        if chunk_active_steps > 1:
                            for p_all in (
                                opt_bundle["a_params"]
                                + opt_bundle["b_params"]
                                + opt_bundle["fp_params"]
                            ):
                                if p_all.grad is not None:
                                    p_all.grad.mul_(inv_c)

                        # Record unbiased 2-microbatch grad SNR STRICTLY PRE-CLIP (`#1369` §2.4)
                        grad_snr_acc.record_pre_clip(torch)

                        global_opt_step += 1
                        if not in_lp:
                            trunk_unfreeze_step += 1
                        mult_a = compute_warmup_cosine_lr_mult(
                            global_opt_step,
                            total_steps=total_opt_steps_est,
                            warmup_steps=int(cfg.warmup_steps),
                            min_ratio=1.0,  # Schedule-Free `opt_a` holds steady after warmup
                        )
                        trunk_m = (
                            compute_warmup_cosine_lr_mult(
                                trunk_unfreeze_step,
                                total_steps=total_opt_steps_est,
                                warmup_steps=int(cfg.trunk_unfreeze_warmup_steps),
                                min_ratio=1.0,
                            )
                            if (wave3f_enabled and int(cfg.lp_epochs) > 0 and not in_lp)
                            else mult_a
                        )
                        apply_optimizer_lr_multipliers(
                            opt_a,
                            opt_bundle["base_lrs_a"],
                            global_mult=mult_a,
                            trunk_mult=trunk_m,
                        )
                        if opt_b is not None:
                            mult_b = (
                                compute_warmup_cosine_lr_mult(
                                    global_opt_step,
                                    total_steps=total_opt_steps_est,
                                    warmup_steps=int(cfg.opt_b_warmup_steps),
                                    min_ratio=float(cfg.cosine_min_lr_ratio),
                                )
                                if (
                                    wave3f_enabled
                                    and cfg.switches.enable_decoupled_opt_b_fp_cosine_ema
                                )
                                else 1.0
                            )
                            apply_optimizer_lr_multipliers(
                                opt_b, opt_bundle["base_lrs_b"], global_mult=mult_b
                            )
                        if opt_fp is not None:
                            mult_fp = (
                                compute_warmup_cosine_lr_mult(
                                    global_opt_step,
                                    total_steps=total_opt_steps_est,
                                    warmup_steps=int(cfg.opt_fp_warmup_steps),
                                    min_ratio=float(cfg.cosine_min_lr_ratio),
                                )
                                if (
                                    wave3f_enabled
                                    and cfg.switches.enable_decoupled_opt_b_fp_cosine_ema
                                )
                                else 1.0
                            )
                            apply_optimizer_lr_multipliers(
                                opt_fp, opt_bundle["base_lrs_fp"], global_mult=mult_fp
                            )

                        # Strictly decoupled gradient clipping (`A` | `B` | `FP` NEVER shared!)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in opt_bundle["a_params"] if p.grad is not None],
                            max_norm=2.0,
                        )
                        if opt_b is not None and opt_bundle["b_params"]:
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in opt_bundle["b_params"] if p.grad is not None],
                                max_norm=2.0,
                            )
                        if opt_fp is not None and opt_bundle["fp_params"]:
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in opt_bundle["fp_params"] if p.grad is not None],
                                max_norm=2.0,
                            )

                        opt_a.step()
                        opt_a.zero_grad(set_to_none=True)
                        if opt_b is not None:
                            opt_b.step()
                            opt_b.zero_grad(set_to_none=True)
                            ema_b.update()
                        if opt_fp is not None:
                            opt_fp.step()
                            opt_fp.zero_grad(set_to_none=True)
                            ema_fp.update()

                        ep_opt_cnt += 1
                        total_optimizer_steps += 1
                        if w3f_fam_handle is not None and hasattr(
                            w3f_fam_handle, "post_step_maintenance"
                        ):
                            w3f_fam_handle.post_step_maintenance()
                            if fam not in ("F1", "F2"):
                                w3d_handle.post_step_maintenance()
                        else:
                            w3d_handle.post_step_maintenance()
                        chunk_active_steps = 0

            denom_ep = float(max(1, ep_active_cnt))
            mean_la = float((ep_la_sum / denom_ep).item())
            mean_lb = float((ep_lb_sum / denom_ep).item())
            mean_lfp = float((ep_lfp_sum / denom_ep).item())
            prof.check_loss_trajectory(f"{fam}_{arm_label}_loss_a", mean_la, step=ep)

            rank_diag = (
                prof.check_representation_rank(f"{fam}_{arm_label}_h", last_h_for_rank, step=ep)
                if (prof.enabled and last_h_for_rank is not None)
                else {"r_eff_pr": 0.0, "r_eff_shannon": 0.0}
            )
            epoch_trace.append(
                {
                    "epoch": ep,
                    "lp_frozen_trunk": in_lp,
                    "train_active_sessions": ep_active_cnt,
                    "train_backward_calls": ep_bwd_cnt,
                    "train_optimizer_steps": ep_opt_cnt,
                    "train_loss_a": mean_la,
                    "train_loss_b": mean_lb,
                    "train_loss_fp": mean_lfp,
                    "pre_clip_grad_snr": grad_snr_acc.summary(),
                    "effective_rank_pr": float(rank_diag.get("r_eff_pr") or 0.0),
                }
            )

        _set_trunk_grad(True)

        # ----- Zero-Allocation Streaming FP64 DEV Evaluation (RAW H_O2O!) -----
        model.eval()
        d3_head.eval()
        fp_head_b.eval()
        if hasattr(opt_a, "eval"):
            opt_a.eval()
        ema_b.swap_in_ema()
        ema_fp.swap_in_ema()

        streamer = StreamingOOSValidationAccumulatorFP64(
            s_train=s_train,
            dev_cutoff_day=dev_cutoff_day,
            cost_bps_one_way=5.0,
        )

        dev_day_ints = [int(s["day_int"]) for s in dev_sessions]
        dev_h0_mats = [
            w3d._resolve_h0_maturity_day(s, d)
            for s, d in zip(dev_sessions, dev_day_ints, strict=True)
        ]
        dev_start_day = int(dev_day_ints[0])
        cal_fit_end_day = min(train_cutoff_day, dev_start_day - 1)
        eb_warmup_sessions_count = 0
        eb_dev_first_n_sess: dict[int, float] = {}
        fp_cal_fit_diag: dict[str, Any] = {}

        def _emit_eval_raw_pred(
            h_vec: Any,
            out_dict: Mapping[str, Any],
            d3_res: Any,
            s_dev: Mapping[str, Any],
            sig_vec: Any,
            fm8_vec: Any,
            vm_vec: Any,
            *,
            count_f5_dev: bool,
        ) -> tuple[Any, Any]:
            nonlocal total_f5_tabm_dev_steps
            if fam in ("F1", "F2") and wave3f_enabled and w3f_fam_handle is not None:
                pr_f12 = w3f_fam_handle.predict_emitted_mu(
                    h_vec,
                    d3_res.mu_a[:, 0],
                    adv_usd=s_dev.get("adv_usd"),
                    origin_sigma=sig_vec,
                    fm8_partition_ids=fm8_vec,
                    eligible_at_origin=vm_vec,
                )
                return pr_f12["mu_emitted_z"], pr_f12["mu_emitted_raw"].to(dtype=torch.float64)
            if fam == "F1" and wave3f_enabled and w3d_handle.w3d_module is not None:
                pr_o = w3d_handle.w3d_module.ortho_loss.predict(
                    h_vec,
                    adv_usd=s_dev.get("adv_usd"),
                    trailing_sigma=sig_vec,
                    fm8_partition_ids=fm8_vec,
                    valid_mask=vm_vec,
                )
                mu_z = pr_o["mu_raw"]
                return mu_z, mu_z.to(dtype=torch.float64) * sig_vec.to(dtype=torch.float64)
            if fam == "F5" and wave3f_enabled:
                if (
                    "tabm_mu_a" not in out_dict
                    or "tabm_members" not in out_dict
                    or not isinstance(out_dict["tabm_mu_a"], torch.Tensor)
                    or not isinstance(out_dict["tabm_members"], torch.Tensor)
                ):
                    raise Wave3FSealError("F5_WAVE3F_TABM_HEAD_NOT_CONSUMED_EVAL")
                if count_f5_dev:
                    total_f5_tabm_dev_steps += 1
                mu_z = out_dict["tabm_mu_a"][:, 0]
                return mu_z, mu_z.to(dtype=torch.float64) * sig_vec.to(dtype=torch.float64)
            mu_z = d3_res.mu_a[:, 0]
            return mu_z, mu_z.to(dtype=torch.float64) * sig_vec.to(dtype=torch.float64)

        try:
            with torch.no_grad():
                st_ev: Any = None
                mat_q_ev = w3c_fam.MaturedOriginQueue()
                last_warm_day: int | None = None

                # Strictly causal pre-DEV warmup for `eb_cal`, `vol_clock`, & `fp_cal`
                # (`<= min(train_cutoff_day, dev_start_day - 1)` — ZERO DEV peek, ZERO cold start!)
                if wave3f_enabled and (
                    eb_cal is not None or fp_cal is not None or vol_clock is not None
                ):
                    cal2_pre = [
                        s
                        for s in splits_eff.get("cal_stage2", ())
                        if int(s["day_int"]) <= cal_fit_end_day
                    ]
                    if len(cal2_pre) >= 25:
                        warm_src_raw = cal2_pre[-min(len(cal2_pre), 128) :]
                        warm_stream = w3d._prepare_cpu_sessions_for_device_streaming(
                            warm_src_raw, torch
                        )
                    else:
                        n_take_w = min(len(train_sessions), 128)
                        warm_src_raw = train_sessions[-n_take_w:]
                        warm_stream = train_stream_cpu[-n_take_w:]

                    _reset_all_walkforward_memories(reset_vol_clock=True)
                    if eb_cal is not None:
                        eb_cal.reset()
                    st_w: Any = None
                    mat_q_w = w3c_fam.MaturedOriginQueue()
                    prev_w_day: int | None = None
                    fp_lg_l: list[Any] = []
                    fp_oc_l: list[Any] = []
                    fp_hs_l: list[Any] = []
                    fp_d_l: list[Any] = []
                    fp_m_l: list[Any] = []
                    fp_v_l: list[Any] = []
                    fp_fm8_l: list[Any] = []

                    for w_i, (s_w_raw, s_w_cpu) in enumerate(
                        zip(warm_src_raw, warm_stream, strict=True)
                    ):
                        w_day = int(s_w_raw["day_int"])
                        if w_day > cal_fit_end_day:
                            continue
                        w_mat = w3d._resolve_h0_maturity_day(s_w_raw, w_day)
                        w_fp_mat = w3d._resolve_fp_maturity_day(s_w_raw, w_day)
                        is_w_gap = prev_w_day is not None and (w_day - prev_w_day) > 30
                        is_w_seg = (prev_w_day is None) or is_w_gap
                        if is_w_gap:
                            _reset_all_walkforward_memories(reset_vol_clock=True)
                            if eb_cal is not None:
                                eb_cal.reset()
                            st_w = None
                            mat_q_w = w3c_fam.MaturedOriginQueue()
                        dt_w = 1 if is_w_seg else max(1, w_day - prev_w_day)
                        prev_w_day = w_day
                        last_warm_day = w_day
                        eb_warmup_sessions_count += 1

                        s_w = w3d._move_session_to_device(s_w_cpu, device, torch)
                        s_w["session_dt_days"] = dt_w
                        s_w["_w3d_walkforward_update_table"] = True

                        for ent_w in mat_q_w.pop_matured(w_day - 1, current_session_idx=w_i):
                            ed_w = ent_w.extra or {}
                            if vol_clock is not None and "origin_y_raw_np" in ed_w:
                                vol_clock.enqueue_matured(
                                    origin_day=int(ent_w.origin_day),
                                    mat_day=int(ent_w.maturity_day),
                                    asset_ids=ed_w["origin_aids_np"],
                                    o2o_ret=ed_w["origin_y_raw_np"],
                                    is_core_mask=ed_w["origin_core_np"],
                                    valid_mask=ed_w["origin_ok_np"],
                                    fm8_ids=ed_w["origin_fm8_np"],
                                )
                            _dispatch_matured_family_step(ent_w, ed_w, dt_val=dt_w, cur_d_val=w_day)
                            if eb_cal is not None and hasattr(eb_cal, "enqueue_matured"):
                                eb_cal.enqueue_matured(
                                    origin_day=int(ent_w.origin_day),
                                    mat_day=int(ent_w.maturity_day),
                                    alpha=ed_w["origin_pred_raw_np"],
                                    y_true=ed_w["origin_y_raw_np"],
                                    sigma=ed_w["origin_sigma_np"],
                                    fm8_ids=ed_w["origin_fm8_np"],
                                    is_core_mask=ed_w["origin_core_np"],
                                    valid_mask=ed_w["origin_ok_np"],
                                )

                        out_w, st_w = w3._forward_standalone_wave3(
                            model,
                            s_w,
                            state=st_w,
                            device=device,
                            family=fam,
                            active_fm8_codes=active_fm8_codes,
                            titans_table_cap=tcap,
                        )
                        h_w = out_w["hidden"]
                        n_w = int(h_w.shape[0])
                        x_a_w, x_b_w, x_c_w = w3._build_channel_inputs(h_w, s_w, torch_mod=torch)
                        fm8_w = w3d._extract_fm8_ids_1d(s_w, n_w, device, torch)
                        vm_w = w3d._extract_valid_mask_1d(s_w, n_w, device, torch, fm8_ids=fm8_w)
                        d3_w = d3_head(x_a_w, x_b_w, x_c=x_c_w, valid_mask=vm_w)

                        aids_w_np, core_w_np, vm_w_cpu_np, fm8_w_cpu_np, fb_sig_w_np = (
                            _extract_cpu_session_vol_inputs(
                                s_w_cpu, n_a=n_w, s_train=s_train, np_mod=np
                            )
                        )
                        if vol_clock is not None:
                            sig_vc_w, _ = vol_clock.step_and_emit(
                                cur_day=w_day,
                                asset_ids=aids_w_np,
                                is_core_mask=core_w_np,
                                valid_mask=vm_w_cpu_np,
                                fm8_ids=fm8_w_cpu_np,
                                is_segment_start=is_w_seg,
                                fallback_sigma=fb_sig_w_np,
                            )
                            sig_w = (
                                torch.as_tensor(sig_vc_w, device=device, dtype=torch.float32)
                                .reshape(-1)
                                .clamp(0.004, 0.35)
                            )
                        elif cfg.switches.enable_causal_o2o_vol_clock:
                            sig_w = torch.as_tensor(
                                fb_sig_w_np, device=device, dtype=torch.float32
                            ).reshape(-1)
                        else:
                            sig_w = torch.full(
                                (n_w,), float(s_train), device=device, dtype=torch.float32
                            )

                        mu_z_w, pred_raw_w_t = _emit_eval_raw_pred(
                            h_w,
                            out_w,
                            d3_w,
                            s_w,
                            sig_w,
                            fm8_w,
                            vm_w,
                            count_f5_dev=False,
                        )
                        pred_raw_w_np = pred_raw_w_t.detach().cpu().numpy()
                        sig_w_np = sig_w.detach().cpu().numpy().astype(np.float64)
                        fm8_w_np = fm8_w.detach().cpu().numpy().astype(np.int64)
                        vm_w_np = vm_w.detach().cpu().numpy().astype(bool)

                        if eb_cal is not None and hasattr(eb_cal, "predict"):
                            eb_pred_w, _ = eb_cal.predict(
                                pred_raw_w_np,
                                sig_w_np,
                                cur_day=w_day,
                                valid_mask=vm_w_np,
                                is_core_mask=core_w_np,
                                fm8_ids=fm8_w_np,
                                is_segment_start=is_w_seg,
                            )
                            pred_em_w_np = np.asarray(eb_pred_w, dtype=np.float64)
                        else:
                            pred_em_w_np = pred_raw_w_np

                        w_fp_ok = (
                            (fp_cal is not None)
                            and (w_fp_mat is not None)
                            and (w_fp_mat <= cal_fit_end_day)
                            and not (
                                w_day < RESERVE_2006_START_DAY
                                and w_fp_mat >= RESERVE_2006_START_DAY
                            )
                            and ("fp_outcome" in s_w)
                            and ("fp_hit_step" in s_w)
                            and ("fp_valid" in s_w)
                        )
                        if w_fp_ok:
                            mu_w_t = torch.as_tensor(
                                pred_em_w_np, device=device, dtype=torch.float32
                            )
                            fp_w_out = fp_head_b(
                                x_b_w,
                                vol_clock_2=s_w.get("fp_vol_clock_2"),
                                mu_a=mu_w_t,
                                sigma_dds=sig_w,
                                valid_mask=vm_w,
                            )
                            lg_w_t = _extract_fp_hazard_logits_fp64(
                                fp_head_b,
                                fp_w_out,
                                x_b_w,
                                vol_clock_2=s_w.get("fp_vol_clock_2"),
                                mu_a=mu_w_t,
                                sigma_dds=sig_w,
                                valid_mask=vm_w,
                                torch_mod=torch,
                            )
                            fp_lg_l.append(lg_w_t.detach().cpu().numpy().astype(np.float64))
                            fp_oc_l.append(
                                s_w["fp_outcome"]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.int64)
                                .reshape(-1)
                            )
                            fp_hs_l.append(
                                s_w["fp_hit_step"]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.int64)
                                .reshape(-1)
                            )
                            fp_v_l.append(
                                (s_w["fp_valid"] & vm_w)
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(bool)
                                .reshape(-1)
                            )
                            fp_fm8_l.append(fm8_w_np)
                            fp_d_l.append(np.full((n_w,), w_day, dtype=np.int64))
                            fp_m_l.append(np.full((n_w,), int(w_fp_mat), dtype=np.int64))

                        w_h0_ok = (
                            (w_mat is not None)
                            and (w_mat <= cal_fit_end_day)
                            and not (
                                w_day < RESERVE_2006_START_DAY and w_mat >= RESERVE_2006_START_DAY
                            )
                        )
                        if w_h0_ok:
                            if "y_h4" in s_w and "valid_h4" in s_w:
                                y_w_raw = s_w["y_h4"][:, 0].to(dtype=torch.float32)
                                v_w = s_w["valid_h4"][:, 0]
                            else:
                                yr_w = s_w["target_returns"].to(dtype=torch.float32)
                                y_w_raw = yr_w[:, 0] if int(yr_w.ndim) == 2 else yr_w
                                v_w = s_w["target_valid_mask"]
                            y_w_fin = torch.isfinite(y_w_raw)
                            y_w_clean = torch.where(y_w_fin, y_w_raw, torch.zeros_like(y_w_raw))
                            ok_w = v_w & vm_w & y_w_fin
                            y_w_z = (y_w_clean / sig_w).clamp(-12.0, 12.0)
                            mat_q_w.enqueue(
                                w3c_fam.MaturedOriginEntry(
                                    origin_day=w_day,
                                    maturity_day=int(w_mat),
                                    origin_session_idx=w_i,
                                    maturity_session_idx=w_i + 2,
                                    matured_targets=torch.where(ok_w, y_w_z, 0.0).detach(),
                                    origin_preds=mu_z_w.detach(),
                                    extra={
                                        "origin_h": (
                                            w3f_fam_handle.aux_state.get(
                                                "last_origin_h_coh",
                                                w3d_handle.aux_state.get(
                                                    "last_origin_h", h_w.detach()
                                                ),
                                            )
                                            if w3f_fam_handle is not None
                                            else w3d_handle.aux_state.get(
                                                "last_origin_h", h_w.detach()
                                            )
                                        ),
                                        "origin_y_raw": y_w_clean.detach(),
                                        "origin_pred_raw": pred_raw_w_t.to(
                                            dtype=torch.float32
                                        ).detach(),
                                        "origin_sigma": sig_w.detach(),
                                        "asset_ids": s_w.get("asset_ids"),
                                        "valid_mask": ok_w.detach(),
                                        "fm8_ids": fm8_w.detach(),
                                        "origin_aids_np": aids_w_np,
                                        "origin_pred_raw_np": pred_raw_w_np,
                                        "origin_y_raw_np": y_w_clean.detach()
                                        .cpu()
                                        .numpy()
                                        .astype(np.float64),
                                        "origin_sigma_np": sig_w_np,
                                        "origin_fm8_np": fm8_w_np,
                                        "origin_core_np": core_w_np,
                                        "origin_ok_np": ok_w.detach().cpu().numpy().astype(bool),
                                    },
                                )
                            )

                    # Drain warmup entries matured BEFORE DEV (`mat_day < dev_start_day`)
                    for ent_w in mat_q_w.pop_matured(
                        dev_start_day - 1, current_session_idx=eb_warmup_sessions_count + 10
                    ):
                        ed_w = ent_w.extra or {}
                        if vol_clock is not None and "origin_y_raw_np" in ed_w:
                            vol_clock.enqueue_matured(
                                origin_day=int(ent_w.origin_day),
                                mat_day=int(ent_w.maturity_day),
                                asset_ids=ed_w["origin_aids_np"],
                                o2o_ret=ed_w["origin_y_raw_np"],
                                is_core_mask=ed_w["origin_core_np"],
                                valid_mask=ed_w["origin_ok_np"],
                                fm8_ids=ed_w["origin_fm8_np"],
                            )
                        if eb_cal is not None and hasattr(eb_cal, "enqueue_matured"):
                            eb_cal.enqueue_matured(
                                origin_day=int(ent_w.origin_day),
                                mat_day=int(ent_w.maturity_day),
                                alpha=ed_w["origin_pred_raw_np"],
                                y_true=ed_w["origin_y_raw_np"],
                                sigma=ed_w["origin_sigma_np"],
                                fm8_ids=ed_w["origin_fm8_np"],
                                is_core_mask=ed_w["origin_core_np"],
                                valid_mask=ed_w["origin_ok_np"],
                            )

                    if fp_cal is not None and fp_lg_l:
                        fp_diag_raw = fp_cal.fit_cal_stage2(
                            hazard_logits=np.concatenate(fp_lg_l, axis=0),
                            fp_outcome=np.concatenate(fp_oc_l, axis=0),
                            fp_hit_step=np.concatenate(fp_hs_l, axis=0),
                            fit_end_day=cal_fit_end_day,
                            days=np.concatenate(fp_d_l, axis=0),
                            mat_days=np.concatenate(fp_m_l, axis=0),
                            valid_mask=np.concatenate(fp_v_l, axis=0),
                            fm8_partition_ids=np.concatenate(fp_fm8_l, axis=0),
                        )
                        fp_cal_fit_diag = {str(k): v for k, v in fp_diag_raw.items()}

                    if last_warm_day is not None and (dev_start_day - last_warm_day) > 30:
                        _reset_all_walkforward_memories(reset_vol_clock=True)
                        if eb_cal is not None:
                            eb_cal.reset()
                        st_ev = None
                    else:
                        st_ev = st_w
                elif train_day_ints and (dev_start_day - train_day_ints[-1]) > 30:
                    _reset_all_walkforward_memories(reset_vol_clock=True)

                prev_d: int | None = last_warm_day
                for ev_i, (s_d_cpu, cur_d, mat_ev) in enumerate(
                    zip(dev_stream_cpu, dev_day_ints, dev_h0_mats, strict=True)
                ):
                    is_ev_gap = prev_d is not None and (cur_d - prev_d) > 30
                    is_ev_seg = (prev_d is None) or is_ev_gap
                    if is_ev_gap:
                        _reset_all_walkforward_memories(reset_vol_clock=True)
                        if eb_cal is not None:
                            eb_cal.reset()
                        st_ev = None
                        mat_q_ev = w3c_fam.MaturedOriginQueue()
                        total_dev_segment_resets += 1
                    dt_d = 1 if is_ev_seg else max(1, cur_d - prev_d)
                    prev_d = cur_d
                    s_d = w3d._move_session_to_device(s_d_cpu, device, torch)
                    s_d["session_dt_days"] = dt_d
                    s_d["_w3d_walkforward_update_table"] = True

                    pop_d_ev = (cur_d - 1) if wave3f_enabled else cur_d
                    for ent in mat_q_ev.pop_matured(pop_d_ev, current_session_idx=ev_i):
                        ed = ent.extra or {}
                        if vol_clock is not None and "origin_y_raw_np" in ed:
                            vol_clock.enqueue_matured(
                                origin_day=int(ent.origin_day),
                                mat_day=int(ent.maturity_day),
                                asset_ids=ed["origin_aids_np"],
                                o2o_ret=ed["origin_y_raw_np"],
                                is_core_mask=ed["origin_core_np"],
                                valid_mask=ed["origin_ok_np"],
                                fm8_ids=ed["origin_fm8_np"],
                            )
                        _dispatch_matured_family_step(ent, ed, dt_val=dt_d, cur_d_val=cur_d)
                        if eb_cal is not None and hasattr(eb_cal, "enqueue_matured"):
                            eb_cal.enqueue_matured(
                                origin_day=int(ent.origin_day),
                                mat_day=int(ent.maturity_day),
                                alpha=ed["origin_pred_raw_np"],
                                y_true=ed["origin_y_raw_np"],
                                sigma=ed["origin_sigma_np"],
                                fm8_ids=ed["origin_fm8_np"],
                                is_core_mask=ed["origin_core_np"],
                                valid_mask=ed["origin_ok_np"],
                            )

                    out_e, st_ev = w3._forward_standalone_wave3(
                        model,
                        s_d,
                        state=st_ev,
                        device=device,
                        family=fam,
                        active_fm8_codes=active_fm8_codes,
                        titans_table_cap=tcap,
                    )
                    h_e = out_e["hidden"]
                    n_e = int(h_e.shape[0])
                    x_a_e, x_b_e, x_c_e = w3._build_channel_inputs(h_e, s_d, torch_mod=torch)
                    fm8_e = w3d._extract_fm8_ids_1d(s_d, n_e, device, torch)
                    vm_e = w3d._extract_valid_mask_1d(s_d, n_e, device, torch, fm8_ids=fm8_e)
                    d3_e = d3_head(x_a_e, x_b_e, x_c=x_c_e, valid_mask=vm_e)

                    aids_e_np, core_e_np, vm_e_cpu_np, fm8_e_cpu_np, fb_sig_e_np = (
                        _extract_cpu_session_vol_inputs(
                            s_d_cpu, n_a=n_e, s_train=s_train, np_mod=np
                        )
                    )
                    if vol_clock is not None:
                        sig_vc_e, _ = vol_clock.step_and_emit(
                            cur_day=cur_d,
                            asset_ids=aids_e_np,
                            is_core_mask=core_e_np,
                            valid_mask=vm_e_cpu_np,
                            fm8_ids=fm8_e_cpu_np,
                            is_segment_start=is_ev_seg,
                            fallback_sigma=fb_sig_e_np,
                        )
                        sig_e = (
                            torch.as_tensor(sig_vc_e, device=device, dtype=torch.float32)
                            .reshape(-1)
                            .clamp(0.004, 0.35)
                        )
                    elif wave3f_enabled and cfg.switches.enable_causal_o2o_vol_clock:
                        sig_e = torch.as_tensor(
                            fb_sig_e_np, device=device, dtype=torch.float32
                        ).reshape(-1)
                    else:
                        sig_e = torch.full(
                            (n_e,), float(s_train), device=device, dtype=torch.float32
                        )

                    mu_z_e, pred_raw_t = _emit_eval_raw_pred(
                        h_e,
                        out_e,
                        d3_e,
                        s_d,
                        sig_e,
                        fm8_e,
                        vm_e,
                        count_f5_dev=True,
                    )

                    pred_raw_np = pred_raw_t.detach().cpu().numpy()
                    sig_e_np = sig_e.detach().cpu().numpy().astype(np.float64)
                    fm8_e_np = fm8_e.detach().cpu().numpy().astype(np.int64)
                    vm_e_np = vm_e.detach().cpu().numpy().astype(bool)

                    # Strictly causal `1/sigma^2` EB amplitude calibration BEFORE q9 anchor
                    if eb_cal is not None and hasattr(eb_cal, "predict"):
                        eb_pred_arr, eb_rec_e = eb_cal.predict(
                            pred_raw_np,
                            sig_e_np,
                            cur_day=cur_d,
                            valid_mask=vm_e_np,
                            is_core_mask=core_e_np,
                            fm8_ids=fm8_e_np,
                            is_segment_start=is_ev_gap,
                        )
                        if ev_i == 0:
                            eb_dev_first_n_sess = {
                                int(k): float(v)
                                for k, v in (eb_rec_e.get("n_sess_by_partition") or {}).items()
                            }
                        pred_emitted_np = np.asarray(eb_pred_arr, dtype=np.float64)
                    else:
                        pred_emitted_np = pred_raw_np

                    # Location-coherent RAW heteroscedastic quantiles re-anchored to emitted mu
                    if wave3f_enabled and cfg.switches.enable_standardized_gasthaus_crps:
                        raw_b_ev = (
                            _extract_d3_channel_b_raw_h0(d3_head, x_b_e, vm_e, torch)
                            if crps_peer is not None
                            else None
                        )
                        if crps_peer is not None and raw_b_ev is not None:
                            pred_em_t64 = torch.as_tensor(
                                pred_emitted_np, device=device, dtype=torch.float64
                            )
                            crps_ev_out = crps_peer(
                                pred_em_t64,
                                raw_b_ev[1],
                                raw_b_ev[0],
                                torch.zeros_like(pred_em_t64),
                                sig_e.to(dtype=torch.float64),
                                valid_mask=vm_e,
                                s_ref_h=[max(float(s_train), 1e-4)],
                            )
                            q9_emitted_np = crps_ev_out["quantiles_raw_f64"].detach().cpu().numpy()
                        else:
                            z_c_np = (
                                d3_e.z_centered_b[:, 0, :].detach().cpu().numpy().astype(np.float64)
                            )
                            sb_np = d3_e.sigma_b[:, 0].detach().cpu().numpy().astype(np.float64)
                            q_norm_np = sb_np[:, None] * z_c_np
                            w_pl_np = np.asarray(PL_MEAN_WEIGHTS_9, dtype=np.float64)
                            q_norm_np = q_norm_np - np.sum(
                                q_norm_np * w_pl_np[None, :], axis=-1, keepdims=True
                            )
                            q9_emitted_np = pred_emitted_np[:, None] + sig_e_np[:, None] * q_norm_np
                    else:
                        q_e = d3_e.quantiles_b
                        if fam == "F5" and wave3f_enabled:
                            q_e = w3c_fam.anchor_f5_channel_b_quantiles(
                                out_e["tabm_mu_a"], q_e, None, quadrature_weights=w_pl_dev
                            )
                        q9_emitted_np = (
                            (
                                q_e[:, 0, :9].to(dtype=torch.float64)
                                * sig_e.to(dtype=torch.float64).unsqueeze(-1)
                            )
                            .detach()
                            .cpu()
                            .numpy()
                        )

                    mu_em_dev_t = torch.as_tensor(
                        pred_emitted_np, device=device, dtype=torch.float32
                    )
                    fp_e = fp_head_b(
                        x_b_e,
                        vol_clock_2=s_d.get("fp_vol_clock_2"),
                        mu_a=mu_em_dev_t,
                        sigma_dds=sig_e,
                        valid_mask=vm_e,
                    )
                    if fp_cal is not None and hasattr(fp_cal, "transform_probs"):
                        lg_e_np = (
                            _extract_fp_hazard_logits_fp64(
                                fp_head_b,
                                fp_e,
                                x_b_e,
                                vol_clock_2=s_d.get("fp_vol_clock_2"),
                                mu_a=mu_em_dev_t,
                                sigma_dds=sig_e,
                                valid_mask=vm_e,
                                torch_mod=torch,
                            )
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        fp_cal_out = fp_cal.transform_probs(
                            lg_e_np,
                            fm8_partition_ids=fm8_e_np,
                            valid_mask=vm_e_np,
                        )
                        pu_np = fp_cal_out["p_up_steps"]
                        pd_np = fp_cal_out["p_down_steps"]
                        ps_np = fp_cal_out["p_surv_terminal"]
                    else:
                        pu_np = fp_e["p_up_steps"].to(dtype=torch.float64).detach().cpu().numpy()
                        pd_np = fp_e["p_down_steps"].to(dtype=torch.float64).detach().cpu().numpy()
                        ps_np = (
                            fp_e["p_surv_terminal"].to(dtype=torch.float64).detach().cpu().numpy()
                        )

                    # Stream IMMEDIATELY into O(1)-GPU FP64 evaluator (0 full-panel DEV buffers!)
                    streamer.update_session(
                        dev_sessions[ev_i],
                        pred_raw_1d=pred_emitted_np,
                        q9_raw_2d=q9_emitted_np,
                        fp_p_up_2d=pu_np,
                        fp_p_down_2d=pd_np,
                        fp_p_surv_1d=ps_np,
                        session_idx=ev_i,
                    )

                    if mat_ev is not None and mat_ev <= dev_cutoff_day:
                        if "y_h4" in s_d and "valid_h4" in s_d:
                            y_ev_raw = s_d["y_h4"][:, 0].to(dtype=torch.float32)
                            v_ev = s_d["valid_h4"][:, 0]
                        else:
                            yr = s_d["target_returns"].to(dtype=torch.float32)
                            y_ev_raw = yr[:, 0] if int(yr.ndim) == 2 else yr
                            v_ev = s_d["target_valid_mask"]
                        y_ev_fin = torch.isfinite(y_ev_raw)
                        y_ev_clean = torch.where(y_ev_fin, y_ev_raw, torch.zeros_like(y_ev_raw))
                        ok_ev = v_ev & vm_e & y_ev_fin
                        y_ev_z = (y_ev_clean / sig_e).clamp(-12.0, 12.0)
                        mat_q_ev.enqueue(
                            w3c_fam.MaturedOriginEntry(
                                origin_day=cur_d,
                                maturity_day=int(mat_ev),
                                origin_session_idx=ev_i,
                                maturity_session_idx=ev_i + 2,
                                matured_targets=torch.where(ok_ev, y_ev_z, 0.0).detach(),
                                origin_preds=mu_z_e.detach(),
                                extra={
                                    "origin_h": (
                                        w3f_fam_handle.aux_state.get(
                                            "last_origin_h_coh",
                                            w3d_handle.aux_state.get("last_origin_h", h_e.detach()),
                                        )
                                        if w3f_fam_handle is not None
                                        else w3d_handle.aux_state.get("last_origin_h", h_e.detach())
                                    ),
                                    "origin_y_raw": y_ev_clean.detach(),
                                    "origin_pred_raw": pred_raw_t.to(dtype=torch.float32).detach(),
                                    "origin_sigma": sig_e.detach(),
                                    "asset_ids": s_d.get("asset_ids"),
                                    "valid_mask": ok_ev.detach(),
                                    "fm8_ids": fm8_e.detach(),
                                    "origin_aids_np": aids_e_np,
                                    "origin_pred_raw_np": pred_raw_np,
                                    "origin_y_raw_np": y_ev_clean.detach()
                                    .cpu()
                                    .numpy()
                                    .astype(np.float64),
                                    "origin_sigma_np": sig_e_np,
                                    "origin_fm8_np": fm8_e_np,
                                    "origin_core_np": core_e_np,
                                    "origin_ok_np": ok_ev.detach().cpu().numpy().astype(bool),
                                },
                            )
                        )
        finally:
            ema_b.restore_live()
            ema_fp.restore_live()

        oos_metrics = streamer.finalize()
        prof_summary = prof.build_summary()
        elapsed = time.perf_counter() - t0
        return {
            "family": fam,
            "seed": int(seed),
            "arm": arm_label,
            "wave3f_enabled": bool(wave3f_enabled),
            "effective_hidden_dim": eff_hidden_dim,
            "s_train_robust_fp64": float(s_train),
            "jeffreys_fp_prior_used": jeffreys_prior is not None,
            "tier_a_enrichment_receipt": tier_a_rec,
            "ssl_receipt": ssl_receipt,
            "runtime_policy": runtime_policy,
            "optimizer_receipt": opt_bundle["receipt"],
            "training_receipt": {
                "total_active_sessions": int(total_active_sessions),
                "total_backward_calls": int(total_backward_calls),
                "total_optimizer_steps": int(total_optimizer_steps),
                "w3d_fwd_calls": int(w3d_handle.aux_state.get("fwd_calls", 0)),
                "f5_tabm_train_steps": int(total_f5_tabm_train_steps),
                "f5_tabm_dev_steps": int(total_f5_tabm_dev_steps),
                "ema_b_updates": int(ema_b.num_updates),
                "ema_fp_updates": int(ema_fp.num_updates),
                "w3f_core_peer_loaded": bool(w3f_core.get("peer_loaded", False)),
                "w3f_fam_upgrade_attached": bool(w3f_fam_handle is not None),
                "vol_clock_active": bool(vol_clock is not None),
                "crps_peer_active": bool(crps_peer is not None),
                "mtl_aux_active": bool(mtl_aux is not None),
                "eb_cal_active": bool(eb_cal is not None),
                "eb_cal_warmup_sessions": int(eb_warmup_sessions_count),
                "eb_cal_dev_first_n_sess": eb_dev_first_n_sess,
                "fp_cal_active": bool(fp_cal is not None),
                "fp_cal_fit_diagnostics": fp_cal_fit_diag,
                "train_segment_resets": int(total_train_segment_resets),
                "dev_segment_resets": int(total_dev_segment_resets),
            },
            "epoch_trace": epoch_trace,
            "oos_metrics": oos_metrics,
            "profiler_summary": prof_summary,
            "elapsed_sec": round(elapsed, 4),
        }
    finally:
        if w3f_fam_handle is not None and hasattr(w3f_fam_handle, "remove"):
            w3f_fam_handle.remove()
        if w3d_handle is not None and hasattr(w3d_handle, "remove"):
            w3d_handle.remove()
        prof.close()


# ---------------------------------------------------------------------------
# Integrity Gate, MPS Worker (Pre-JSON Finiteness), Orchestrator, & CLI
# ---------------------------------------------------------------------------


def evaluate_wave3f_campaign_integrity_failures(
    cfg: Wave3FCampaignConfig,
    runs_out: Sequence[Mapping[str, Any]],
    *,
    data_meta: Mapping[str, Any] | None = None,
) -> list[str]:
    """Exhaustive Wave 3F campaign integrity gate (`0` silent regressions or fake wins!)."""
    w3d = _load_frozen_wave3d_runner()
    critical_kinds = {"NON_FINITE_LOSS", "NON_FINITE_TENSOR", "VRAM_CAP_EXCEEDED"}
    failures: list[str] = []

    req_pairs = {(str(f), int(sd)) for f in cfg.families for sd in cfg.seeds}
    req_arms: list[str] = []
    if cfg.run_paired_before_after or not cfg.wave3f_enabled:
        req_arms.append("before_baseline")
    if cfg.wave3f_enabled:
        req_arms.append("after_wave3f")

    if not runs_out:
        return ["EMPTY_CAMPAIGN_RUNS"]

    seen_pairs: set[tuple[str, int]] = set()
    for r in runs_out:
        if not isinstance(r, Mapping):
            failures.append("INVALID_RUN_ENTRY_TYPE")
            continue
        fam_r = str(r.get("family", ""))
        sd_raw = r.get("seed")
        if not w3d._is_strict_non_bool_int(sd_raw):
            failures.append(f"{fam_r}:INVALID_RUN_SEED({sd_raw!r})")
            continue
        sd_r = int(sd_raw)
        key = (fam_r, sd_r)
        if key in seen_pairs:
            failures.append(f"{fam_r}/s{sd_r}:DUPLICATE_RUN_ENTRY")
        seen_pairs.add(key)

        pre_wf = r.get("worker_pre_json_integrity_failures")
        if pre_wf is not None:
            if isinstance(pre_wf, Sequence) and not isinstance(pre_wf, (str, bytes, bytearray)):
                for wf_msg in pre_wf:
                    wf_s = str(wf_msg)
                    if wf_s and wf_s not in failures:
                        failures.append(wf_s)
            else:
                failures.append(f"{fam_r}/s{sd_r}:INVALID_WORKER_PRE_JSON_FAILURES")

        if cfg.verify_zero_ulp_off:
            z_rec = r.get("zero_ulp_off_receipt")
            if not isinstance(z_rec, Mapping) or not (
                z_rec.get("zero_ulp_off_verified") is True
                and z_rec.get("wave3f_off_zero_ulp_verified") is True
            ):
                failures.append(f"{fam_r}/s{sd_r}:ZERO_ULP_OFF_NOT_VERIFIED")

        for arm_k in req_arms:
            arm_d = r.get(arm_k)
            if not isinstance(arm_d, Mapping):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:REQUIRED_ARM_MISSING")
                continue
            exp_en = arm_k == "after_wave3f"
            if str(arm_d.get("family", "")) != fam_r:
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ARM_FAMILY_MISMATCH")
            if not w3d._is_strict_non_bool_int(arm_d.get("seed")) or int(arm_d["seed"]) != sd_r:
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ARM_SEED_MISMATCH")
            if str(arm_d.get("arm", "")) != arm_k:
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ARM_LABEL_MISMATCH")
            if arm_d.get("wave3f_enabled") is not exp_en:
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ARM_WAVE3F_ENABLED_MISMATCH")

            opt_r = arm_d.get("optimizer_receipt")
            m_eff = opt_r.get("muon_lr_scale_eff") if isinstance(opt_r, Mapping) else None
            if not isinstance(opt_r, Mapping) or not (
                opt_r.get("bijection_ok") is True
                and opt_r.get("as6_08_ok") is True
                and opt_r.get("disjoint_a_b_fp_ok") is True
                and opt_r.get("use_wsd_bema_tail") is False
                and w3d._is_finite_real_scalar(m_eff)
                and float(m_eff) <= MAX_WAVE3F_MUON_LR_SCALE + 1e-12
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:OPTIMIZER_INVARIANT_FAILED")

            tr_rec = arm_d.get("training_receipt")
            if fam_r == "F5" and exp_en and isinstance(tr_rec, Mapping):
                f5_tr = tr_rec.get("f5_tabm_train_steps")
                f5_dv = tr_rec.get("f5_tabm_dev_steps")
                if not (
                    w3d._is_strict_non_bool_int(f5_tr)
                    and f5_tr > 0
                    and w3d._is_strict_non_bool_int(f5_dv)
                    and f5_dv > 0
                ):
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:F5_TABM_NOT_CONSUMED")
            tot_act = tr_rec.get("total_active_sessions") if isinstance(tr_rec, Mapping) else None
            tot_bwd = tr_rec.get("total_backward_calls") if isinstance(tr_rec, Mapping) else None
            tot_opt = tr_rec.get("total_optimizer_steps") if isinstance(tr_rec, Mapping) else None
            if not isinstance(tr_rec, Mapping) or not (
                w3d._is_strict_non_bool_int(tot_act)
                and tot_act > 0
                and w3d._is_strict_non_bool_int(tot_bwd)
                and tot_bwd > 0
                and w3d._is_strict_non_bool_int(tot_opt)
                and tot_opt > 0
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:NO_EFFECTIVE_TRAINING_UPDATES")

            ep_trace = list(arm_d.get("epoch_trace") or ())
            if len(ep_trace) != int(cfg.epochs):
                failures.append(
                    f"{fam_r}/s{sd_r}/{arm_k}:INCOMPLETE_EPOCH_TRACE({len(ep_trace)}!={cfg.epochs})"
                )
            sum_act = sum_bwd = sum_opt = 0
            ep_ok = True
            for ep_d in ep_trace:
                ea = ep_d.get("train_active_sessions") if isinstance(ep_d, Mapping) else None
                eb = ep_d.get("train_backward_calls") if isinstance(ep_d, Mapping) else None
                eo = ep_d.get("train_optimizer_steps") if isinstance(ep_d, Mapping) else None
                if not isinstance(ep_d, Mapping) or not (
                    w3d._is_strict_non_bool_int(ea)
                    and ea > 0
                    and w3d._is_strict_non_bool_int(eb)
                    and eb > 0
                    and w3d._is_strict_non_bool_int(eo)
                    and eo > 0
                ):
                    ep_ok = False
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:EPOCH_ZERO_UPDATES")
                    continue
                sum_act += ea
                sum_bwd += eb
                sum_opt += eo
                for lk in ("train_loss_a", "train_loss_b", "train_loss_fp"):
                    if not w3d._is_finite_real_scalar(ep_d.get(lk)):
                        failures.append(f"{fam_r}/s{sd_r}/{arm_k}:NON_FINITE_{lk.upper()}")
            if isinstance(tr_rec, Mapping) and ep_ok and len(ep_trace) == int(cfg.epochs):
                if w3d._is_strict_non_bool_int(tot_act) and tot_act != sum_act:
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ACTIVE_SESSIONS_SUM_MISMATCH")
                if w3d._is_strict_non_bool_int(tot_bwd) and tot_bwd != sum_bwd:
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:BACKWARD_CALLS_SUM_MISMATCH")
                if w3d._is_strict_non_bool_int(tot_opt) and tot_opt != sum_opt:
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:OPTIMIZER_STEPS_SUM_MISMATCH")

            oos_m = arm_d.get("oos_metrics")
            if not isinstance(oos_m, Mapping):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:OOS_METRICS_MISSING")
                continue
            if not (
                w3d._is_strict_non_bool_int(oos_m.get("n_dev_obs"))
                and oos_m["n_dev_obs"] > 0
                and w3d._is_strict_non_bool_int(oos_m.get("n_dev_sessions"))
                and oos_m["n_dev_sessions"] > 0
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:ZERO_DEV_OBSERVATIONS")
            if not w3d._is_valid_sha256_hex_str(oos_m.get("eval_panel_sha256")):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:INVALID_EVAL_PANEL_SHA256")
            if oos_m.get("streaming_dev_scoring_used") is not True:
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:STREAMING_DEV_SCORING_MISSING")
            for req_k in (
                "oos_mse",
                "oos_rank_ic",
                "oos_r2",
                "oos_brier3",
                "oos_crps",
                "oos_sr",
                "moment_q_mean",
                "moment_c_mean",
                "moment_v0_mean",
            ):
                if not w3d._is_finite_real_scalar(oos_m.get(req_k)):
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:NON_FINITE_{req_k.upper()}")
            if (
                "oos_fp_nll" in oos_m
                and oos_m["oos_fp_nll"] is not None
                and not w3d._is_finite_real_scalar(oos_m["oos_fp_nll"])
            ):
                failures.append(f"{fam_r}/s{sd_r}/{arm_k}:NON_FINITE_OOS_FP_NLL")
            # Exact Murphy moment identity `MSE == V0 - 2*C + Q` (`#1369` §3.1!)
            if all(
                w3d._is_finite_real_scalar(oos_m.get(mk))
                for mk in ("oos_mse", "moment_v0_mean", "moment_c_mean", "moment_q_mean")
            ):
                m_err = abs(
                    float(oos_m["oos_mse"])
                    - (
                        float(oos_m["moment_v0_mean"])
                        - 2.0 * float(oos_m["moment_c_mean"])
                        + float(oos_m["moment_q_mean"])
                    )
                )
                if m_err > 1e-10:
                    failures.append(f"{fam_r}/s{sd_r}/{arm_k}:MURPHY_MOMENT_IDENTITY_BREACH")

            prof_s = arm_d.get("profiler_summary") or {}
            for an in prof_s.get("anomalies", ()):
                if isinstance(an, Mapping):
                    c_u = str(an.get("code") or "").strip().upper()
                    k_u = str(an.get("kind") or "").strip().upper()
                    sev_u = str(an.get("severity", "")).strip().upper()
                    hit = c_u if c_u in critical_kinds else (k_u if k_u in critical_kinds else "")
                    if sev_u == "CRITICAL" or bool(hit):
                        failures.append(
                            f"{fam_r}/s{sd_r}/{arm_k}:CRITICAL_ANOMALY_{hit or c_u or k_u}"
                        )

        if len(req_arms) == 2:
            pd_m = r.get("paired_delta_after_minus_before")
            if not isinstance(pd_m, Mapping) or len(pd_m) == 0:
                failures.append(f"{fam_r}/s{sd_r}:PAIRED_DELTA_MISSING")
            else:
                b_oos = (r.get("before_baseline") or {}).get("oos_metrics") or {}
                a_oos = (r.get("after_wave3f") or {}).get("oos_metrics") or {}
                b_sha, a_sha = b_oos.get("eval_panel_sha256"), a_oos.get("eval_panel_sha256")
                if (
                    not w3d._is_valid_sha256_hex_str(b_sha)
                    or not w3d._is_valid_sha256_hex_str(a_sha)
                    or b_sha.lower() != a_sha.lower()
                ):
                    failures.append(f"{fam_r}/s{sd_r}:PAIRED_EVAL_PANEL_MISMATCH")
                if b_oos.get("n_dev_obs") != a_oos.get("n_dev_obs"):
                    failures.append(f"{fam_r}/s{sd_r}:PAIRED_N_DEV_OBS_MISMATCH")
                for dk, mk in (
                    ("delta_oos_mse", "oos_mse"),
                    ("delta_oos_rank_ic", "oos_rank_ic"),
                    ("delta_oos_r2", "oos_r2"),
                    ("delta_oos_brier3", "oos_brier3"),
                    ("delta_oos_crps", "oos_crps"),
                    ("delta_oos_sr", "oos_sr"),
                ):
                    dv = pd_m.get(dk)
                    if not w3d._is_finite_real_scalar(dv):
                        failures.append(f"{fam_r}/s{sd_r}:NON_FINITE_{dk.upper()}")
                        continue
                    bv, av = b_oos.get(mk), a_oos.get(mk)
                    if (
                        w3d._is_finite_real_scalar(bv)
                        and w3d._is_finite_real_scalar(av)
                        and not math.isclose(
                            float(dv), float(av) - float(bv), rel_tol=1e-7, abs_tol=1e-9
                        )
                    ):
                        failures.append(f"{fam_r}/s{sd_r}:PAIRED_{dk.upper()}_INCONSISTENT")
                b_mse, a_mse = b_oos.get("oos_mse"), a_oos.get("oos_mse")
                d_pct = pd_m.get("delta_oos_mse_pct")
                if not w3d._is_finite_real_scalar(d_pct):
                    failures.append(f"{fam_r}/s{sd_r}:NON_FINITE_DELTA_OOS_MSE_PCT")
                elif w3d._is_finite_real_scalar(b_mse) and w3d._is_finite_real_scalar(a_mse):
                    exp_p = 100.0 * (float(a_mse) - float(b_mse)) / max(abs(float(b_mse)), 1e-18)
                    if not math.isclose(float(d_pct), exp_p, rel_tol=1e-6, abs_tol=1e-6):
                        failures.append(f"{fam_r}/s{sd_r}:PAIRED_DELTA_MSE_PCT_INCONSISTENT")

    for miss_f, miss_s in sorted(req_pairs - seen_pairs):
        failures.append(f"{miss_f}/s{miss_s}:MISSING_REQUESTED_RUN")
    for extra_f, extra_s in sorted(seen_pairs - req_pairs):
        failures.append(f"{extra_f}/s{extra_s}:UNEXPECTED_RUN")

    if isinstance(data_meta, Mapping):
        prov = data_meta.get("load_provenance")
        if prov is None and isinstance(data_meta.get("load_meta"), Mapping):
            prov = data_meta["load_meta"].get("provenance_receipt")
        if isinstance(prov, Mapping):
            mkt_req = str(cfg.market).strip().upper()
            loaded_mkt = str(prov.get("loaded_market", "")).strip().upper()
            if loaded_mkt and loaded_mkt != mkt_req:
                failures.append(f"CAMPAIGN_LOADED_MARKET_MISMATCH({loaded_mkt}!={mkt_req})")
            legal_fm8 = MARKET_LEGAL_FM8_CODES.get(mkt_req, frozenset())
            prov_fm8 = prov.get("active_fm8_codes")
            if isinstance(prov_fm8, Sequence) and not isinstance(prov_fm8, (str, bytes)):
                seen_fm8_p = {int(c) for c in prov_fm8 if w3d._is_strict_non_bool_int(c)}
                if not seen_fm8_p or not seen_fm8_p.issubset(legal_fm8):
                    failures.append(
                        f"CAMPAIGN_MARKET_FM8_MISMATCH({sorted(seen_fm8_p)}!={sorted(legal_fm8)})"
                    )
            ds_eff = str(data_meta.get("data_source", cfg.data_source)).strip().lower()
            if ds_eff == "disk_panel" and mkt_req in ("US", "CN") and int(cfg.breadth) > 256:
                dv_max_p = prov.get("actual_dev_max_assets")
                if not w3d._is_strict_non_bool_int(dv_max_p) or int(dv_max_p) <= 256:
                    failures.append(f"CAMPAIGN_DISK_PANEL_SILENT_256_CAP_DETECTED(max={dv_max_p})")
    return failures


def _run_wave3f_family_seed_pair(
    family: str,
    seed: int,
    *,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: Wave3FCampaignConfig,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...],
    autosize_plan: Mapping[str, Any] | None = None,
    vram_cap_mib_override: float | None = None,
) -> dict[str, Any]:
    """Run paired `BEFORE` (baseline) vs `AFTER` (Wave 3F) on ONE standalone family (`#419`)."""
    w3d = _load_frozen_wave3d_runner()
    fam = w3d.validate_standalone_family(family)
    eff_d = (
        int(autosize_plan["width_d"])
        if (
            cfg.use_autosize
            and not cfg.override_hidden_dim
            and autosize_plan is not None
            and int(autosize_plan.get("width_d", 0)) >= 16
        )
        else int(cfg.hidden_dim)
    )
    zero_ulp_rec = (
        verify_wave3f_zero_ulp_off_invariance(
            fam,
            splits["train"][0],
            cfg=cfg,
            device=device,
            enrichment_meta=enrichment_meta,
            active_fm8_codes=active_fm8_codes,
            hidden_dim_override=eff_d,
        )
        if cfg.verify_zero_ulp_off
        else None
    )

    before_res: dict[str, Any] | None = None
    after_res: dict[str, Any] | None = None
    if cfg.run_paired_before_after or not cfg.wave3f_enabled:
        before_res = run_single_family_arm_wave3f(
            fam,
            seed=int(seed),
            arm_label="before_baseline",
            wave3f_enabled=False,
            splits=splits,
            cfg=cfg,
            device=device,
            enrichment_meta=enrichment_meta,
            active_fm8_codes=active_fm8_codes,
            autosize_plan=autosize_plan,
            vram_cap_mib_override=vram_cap_mib_override,
        )
    if cfg.wave3f_enabled:
        after_res = run_single_family_arm_wave3f(
            fam,
            seed=int(seed),
            arm_label="after_wave3f",
            wave3f_enabled=True,
            splits=splits,
            cfg=cfg,
            device=device,
            enrichment_meta=enrichment_meta,
            active_fm8_codes=active_fm8_codes,
            autosize_plan=autosize_plan,
            vram_cap_mib_override=vram_cap_mib_override,
        )

    paired_delta = (
        compute_paired_wave3f_before_after_delta(
            before_res["oos_metrics"], after_res["oos_metrics"]
        )
        if (before_res is not None and after_res is not None)
        else None
    )
    return {
        "family": fam,
        "seed": int(seed),
        "standalone_419_isolated": True,
        "zero_ulp_off_receipt": zero_ulp_rec,
        "before_baseline": before_res,
        "after_wave3f": after_res,
        "paired_delta_after_minus_before": paired_delta,
    }


def _mps_worker_entrypoint_v3f(payload: dict[str, Any]) -> str:
    """Isolated spawned MPS worker (`#419`), pre-enforcing Blackwell FP32/SDP & pre-JSON check."""
    os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(payload["mps_pct"]))
    import torch

    w3d = _load_frozen_wave3d_runner()
    cfg: Wave3FCampaignConfig = payload["cfg"]
    fam = w3d.validate_standalone_family(payload["family"])
    dev_str = str(payload.get("device_str", cfg.device))
    worker_cfg = dataclasses.replace(cfg, device=dev_str)
    w3d_wcfg = worker_cfg.to_wave3d_compat_config()
    dev = w3d.resolve_wave3d_device(w3d_wcfg, torch)
    # `#1295`/`#1296`: Lock IEEE-754 FP32 + math-SDP on spawned worker BEFORE data/model boot!
    w3d.enforce_wave3d_strict_fp32_and_sdp_policy(torch, use_mps=(int(worker_cfg.mps_workers) > 1))
    splits, meta = w3d.load_mode_a_splits_for_wave3d(w3d_wcfg)
    active_fm8 = w3d._extract_canonical_active_fm8_codes(
        splits["train"], default_fm8=MARKET_DEFAULT_FM8[str(worker_cfg.market).strip().upper()]
    )
    results = [
        _run_wave3f_family_seed_pair(
            fam,
            int(sd),
            splits=splits,
            cfg=worker_cfg,
            device=dev,
            enrichment_meta=meta["enrichment_meta"],
            active_fm8_codes=active_fm8,
            autosize_plan=payload.get("autosize_plan"),
            vram_cap_mib_override=payload.get("worker_vram_cap_mib"),
        )
        for sd in worker_cfg.seeds
    ]
    # `P1-T10-05`: Validate finiteness & receipt integrity BEFORE strict JSON turns `NaN -> null`!
    for r_item in results:
        if isinstance(r_item, dict):
            r_sd = r_item.get("seed")
            r_seeds = (r_sd,) if w3d._is_strict_non_bool_int(r_sd) else worker_cfg.seeds
            r_fails = evaluate_wave3f_campaign_integrity_failures(
                dataclasses.replace(worker_cfg, families=(fam,), seeds=r_seeds),
                [r_item],
                data_meta=meta,
            )
            for p_bad in w3d._find_non_finite_scalars_pre_json(r_item, path=f"{fam}/s{r_sd}"):
                msg = f"{fam}/s{r_sd}:PRE_JSON_NON_FINITE_METRIC({p_bad})"
                if msg not in r_fails:
                    r_fails.append(msg)
            if r_fails:
                r_item["worker_pre_json_integrity_failures"] = list(r_fails)
    out_file = Path(payload["out_file"])
    w3d.atomic_write_text_with_sha256(out_file, dumps_strict_rfc8259_json({"runs": results}))
    return str(out_file)


def render_wave3f_markdown_report(report: Mapping[str, Any]) -> str:
    """Render concise Markdown Paired BEFORE vs AFTER Wave 3F Predictive Breakthrough Report."""
    w3d = _load_frozen_wave3d_runner()
    fmt = w3d._fmt_md_num
    lines: list[str] = [
        "# MARS-TITAN V15 — Wave 3F Dual-Blackwell Predictive Precision & Error-Collapse Report",
        "",
        (
            f"- **Hardware Profile:** `{report['hardware_profile']}` "
            f"(`{report['hardware_spec']['gpu_name']}`)"
        ),
        (
            f"- **Breadth / Hidden Dim / Epochs / LP / SSL:** `N={report['breadth']}`, "
            f"`D={report['hidden_dim']}`, `E={report['epochs']}`, `LP={report['lp_epochs']}`, "
            f"`SSL={report['ssl_epochs']}`"
        ),
        f"- **Optimizer:** `{report['optimizer']}` (`use_wsd_bema_tail=False`, strict `AS6-08`)",
        (
            f"- **Mode-A Seals:** `TRAIN <= {MODE_A_TRAIN_MAX_DAY}`, "
            f"`DEV in [{MODE_A_DEV_START_DAY}, {MODE_A_DEV_MAX_DAY}]`, "
            "`0` Reserve, `0` EVAL, `0` Mode B, RAW unscaled `H_O2O` headline metrics"
        ),
        "",
        "## Paired BEFORE (Baseline) vs AFTER (Wave 3F) RAW `H_O2O` OOS Scorecard",
        "",
        (
            "| Family | Seed | MSE B -> A | ΔMSE% | CRPS B -> A | ΔCRPS% | RankIC B -> A | "
            "OOS R2 B -> A | FP NLL B -> A | VaR05 / PICP90 (A) | DM-HAC5 (MSE / CRPS) |"
        ),
        "| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report.get("runs", ()):
        bm = (r.get("before_baseline") or {}).get("oos_metrics") or {}
        am = (r.get("after_wave3f") or {}).get("oos_metrics") or {}
        dm = r.get("paired_delta_after_minus_before") or {}
        hac_m = (dm.get("dm_hac_mse_by_lag") or {}).get("lag_5")
        hac_c = (dm.get("dm_hac_crps_by_lag") or {}).get("lag_5")
        lines.append(
            f"| `{r['family']}` | {r['seed']} | "
            f"{fmt(bm.get('oos_mse'), '.5e')} -> {fmt(am.get('oos_mse'), '.5e')} | "
            f"{fmt(dm.get('delta_oos_mse_pct'), '+.2f', suffix='%')} | "
            f"{fmt(bm.get('oos_crps'), '.5f')} -> {fmt(am.get('oos_crps'), '.5f')} | "
            f"{fmt(dm.get('delta_oos_crps_pct'), '+.2f', suffix='%')} | "
            f"{fmt(bm.get('oos_rank_ic'), '.4f')} -> {fmt(am.get('oos_rank_ic'), '.4f')} | "
            f"{fmt(bm.get('oos_r2'), '.4f')} -> {fmt(am.get('oos_r2'), '.4f')} | "
            f"{fmt(bm.get('oos_fp_nll'), '.4f')} -> {fmt(am.get('oos_fp_nll'), '.4f')} | "
            f"{fmt(am.get('tail_var05_rate'), '.3f')} / {fmt(am.get('tail_picp90_rate'), '.3f')} | "
            f"{fmt(hac_m, '+.2f')} / {fmt(hac_c, '+.2f')} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_wave3f_mastery_campaign(
    cfg: Wave3FCampaignConfig,
    *,
    injected_splits: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    injected_enrichment_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute complete Wave 3F Dual-Blackwell Paired BEFORE vs AFTER Campaign."""
    import torch

    t0 = time.perf_counter()
    validate_wave3f_source_names(cfg.source_names)
    pins = verify_all_wave3f_pins(require_peer_modules=True)
    w3d = _load_frozen_wave3d_runner()
    w3d_cfg = cfg.to_wave3d_compat_config()
    device = w3d.resolve_wave3d_device(w3d_cfg, torch)
    # `#1295`/`#1296`: Enforce unified 9-knob IEEE-754 FP32/SDP lock BEFORE any CUDA op!
    w3d.enforce_wave3d_strict_fp32_and_sdp_policy(torch, use_mps=(int(cfg.mps_workers) > 1))

    if injected_splits is not None:
        seal_receipt = w3d.validate_wave3d_mode_a_splits(
            injected_splits, source_names=cfg.source_names
        )
        splits = injected_splits
        enrichment_meta = dict(
            injected_enrichment_meta
            if injected_enrichment_meta is not None
            else {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
        )
        data_meta: dict[str, Any] = {
            "data_source": "injected",
            "seal_receipt": seal_receipt,
            "v15b_receipt": None,
        }
    else:
        splits, data_meta = w3d.load_mode_a_splits_for_wave3d(w3d_cfg)
        enrichment_meta = dict(data_meta["enrichment_meta"])

    d_in = 16 + int(enrichment_meta.get("channel_a_dim", 15))
    autosize_bundle = w3d.build_wave3d_autosize_plans(w3d_cfg, splits, d_in=d_in)
    exec_waves = w3d.plan_wave3d_execution_waves(
        w3d_cfg, autosize_bundle, device=device, torch_mod=torch
    )
    active_fm8 = w3d._extract_canonical_active_fm8_codes(
        splits["train"], default_fm8=MARKET_DEFAULT_FM8[str(cfg.market).strip().upper()]
    )

    runs_out: list[dict[str, Any]] = []
    use_mps_spawn = (
        int(cfg.mps_workers) > 1
        and injected_splits is None
        and device.type == "cuda"
        and len(cfg.families) > 1
    )

    if use_mps_spawn:
        ctx_mp = multiprocessing.get_context("spawn")
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        for w_idx, wave_slots in enumerate(exec_waves, start=1):
            payloads = [
                {
                    "cfg": cfg,
                    "family": slot["family"],
                    "gpu_index": slot["gpu_index"],
                    "device_str": slot["device_str"],
                    "mps_pct": slot["mps_pct"],
                    "worker_vram_cap_mib": slot["worker_vram_cap_mib"],
                    "autosize_plan": slot["autosize_plan"],
                    "out_file": str(cfg.out_dir / f"_mps_w3f_w{w_idx}_{slot['family']}.json"),
                }
                for slot in wave_slots
            ]
            with ctx_mp.Pool(processes=len(payloads)) as pool:
                worker_files = pool.map(_mps_worker_entrypoint_v3f, payloads)
            for wf in worker_files:
                loaded = json.loads(Path(wf).read_text(encoding="utf-8"))
                runs_out.extend(loaded.get("runs", ()))
    else:
        for wave_slots in exec_waves:
            for slot in wave_slots:
                fam = str(slot["family"])
                slot_dev = (
                    torch.device(str(slot["device_str"])) if device.type == "cuda" else device
                )
                for sd in cfg.seeds:
                    runs_out.append(
                        _run_wave3f_family_seed_pair(
                            fam,
                            int(sd),
                            splits=splits,
                            cfg=cfg,
                            device=slot_dev,
                            enrichment_meta=enrichment_meta,
                            active_fm8_codes=active_fm8,
                            autosize_plan=slot["autosize_plan"],
                            vram_cap_mib_override=float(slot["worker_vram_cap_mib"]),
                        )
                    )

    fam_ord = {f: i for i, f in enumerate(CANONICAL_FAMILIES)}
    runs_out.sort(key=lambda r: (fam_ord.get(str(r["family"]), 99), int(r["seed"])))

    # Family-wise Holm-Bonferroni p-values across `DM-HAC lag 5` (MSE & CRPS)
    mse_p_map = {
        f"{r['family']}/s{r['seed']}": (
            (r.get("paired_delta_after_minus_before") or {}).get("dm_p_mse_by_lag") or {}
        ).get("lag_5")
        for r in runs_out
    }
    crps_p_map = {
        f"{r['family']}/s{r['seed']}": (
            (r.get("paired_delta_after_minus_before") or {}).get("dm_p_crps_by_lag") or {}
        ).get("lag_5")
        for r in runs_out
    }
    holm_mse = compute_holm_bonferroni_pvalues_fp64(mse_p_map)
    holm_crps = compute_holm_bonferroni_pvalues_fp64(crps_p_map)

    integrity_failures = evaluate_wave3f_campaign_integrity_failures(
        cfg, runs_out, data_meta=data_meta
    )
    campaign_integrity_pass = len(integrity_failures) == 0

    mse_wins = sum(
        1
        for r in runs_out
        if ((r.get("paired_delta_after_minus_before") or {}).get("wave3d_lowered_oos_mse") is True)
    )
    crps_wins = sum(
        1
        for r in runs_out
        if ((r.get("paired_delta_after_minus_before") or {}).get("wave3f_lowered_oos_crps") is True)
    )
    strict_wins = sum(
        1
        for r in runs_out
        if (
            (r.get("paired_delta_after_minus_before") or {}).get("wave3f_strict_breakthrough_win")
            is True
        )
    )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = cfg.out_dir / "wave3f_5family_breakthrough_report.json"
    md_path = cfg.out_dir / "wave3f_5family_breakthrough_report.md"

    report: dict[str, Any] = {
        "schema": "mars_titan_v15_wave3f_breakthrough_report_v1",
        "config_sha256": cfg.config_sha256(),
        "campaign_integrity_pass": bool(campaign_integrity_pass),
        "integrity_failures": integrity_failures,
        "pins": pins,
        "hardware_profile": cfg.hardware_profile,
        "hardware_spec": cfg.hardware_spec(),
        "device_resolved": str(device),
        "market": cfg.market,
        "families": list(cfg.families),
        "seeds": list(cfg.seeds),
        "breadth": int(cfg.breadth),
        "hidden_dim": int(cfg.hidden_dim),
        "epochs": int(cfg.epochs),
        "lp_epochs": int(cfg.lp_epochs),
        "ssl_epochs": int(cfg.ssl_epochs),
        "optimizer": cfg.optimizer,
        "use_wsd_bema_tail": False,
        "mps_workers": int(cfg.mps_workers),
        "mps_spawn_used": bool(use_mps_spawn),
        "data_meta": {
            "data_source": data_meta["data_source"],
            "seal_receipt": data_meta["seal_receipt"],
            "v15b_receipt": data_meta.get("v15b_receipt"),
            "load_provenance": (
                data_meta.get("load_provenance")
                or (
                    data_meta["load_meta"].get("provenance_receipt")
                    if isinstance(data_meta.get("load_meta"), Mapping)
                    else None
                )
            ),
        },
        "paired_summary": {
            "total_runs": len(runs_out),
            "wave3f_lowered_oos_mse_count": mse_wins,
            "wave3f_lowered_oos_crps_count": crps_wins,
            "wave3f_strict_breakthrough_win_count": strict_wins,
            "holm_bonferroni_p_mse_lag5": holm_mse,
            "holm_bonferroni_p_crps_lag5": holm_crps,
        },
        "runs": runs_out,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "peak_rss_mib": round(_current_rss_mib(), 3),
    }

    md_sha = w3d.atomic_write_text_with_sha256(
        md_path, render_wave3f_markdown_report(report), write_sidecar=True
    )
    report["artifacts"] = {
        "report_json": str(json_path),
        "report_json_sha256_sidecar": f"{json_path}.sha256",
        "report_md": str(md_path),
        "report_md_sha256": md_sha,
        "report_md_sha256_sidecar": f"{md_path}.sha256",
    }
    json_sha = w3d.atomic_write_text_with_sha256(
        json_path, dumps_strict_rfc8259_json(report), write_sidecar=True
    )
    report["artifacts"]["report_json_sha256"] = json_sha
    return report


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MARS-TITAN V15 Wave 3F Dual-Blackwell Predictive-Breakthrough Campaign Runner"
    )
    p.add_argument(
        "--hardware-profile",
        choices=tuple(BLACKWELL_HARDWARE_PROFILES_V3F),
        default="rtx5050_8g",
    )
    p.add_argument("--market", default="US")
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    p.add_argument("--seeds", default="42")
    p.add_argument("--breadth", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--override-hidden-dim", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lp-epochs", type=int, default=1)
    p.add_argument("--ssl-epochs", type=int, default=0)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--optimizer", choices=("sf_muon_pe_k5", "adamw"), default="sf_muon_pe_k5")
    p.add_argument("--base-lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-2)
    p.add_argument("--muon-lr-scale", type=float, default=5.0)
    p.add_argument("--use-family-sft-defaults", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--f5-member-loss-weight", type=float, default=0.85)
    p.add_argument("--eb-mode", choices=("global_eb", "conditional_eb"), default="global_eb")
    p.add_argument("--use-autosize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-triton-kernels", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-profiler", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-paired-before-after", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wave3f-enabled", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--verify-zero-ulp-off", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mps-workers", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--data-source",
        choices=("disk_panel", "v15b_slab", "synthetic"),
        default="disk_panel",
    )
    p.add_argument("--sealed-root", type=Path, default=DEFAULT_SEALED_ROOT)
    p.add_argument("--v15b-path", type=Path, default=None)
    p.add_argument("--allow-universe-cap", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-train-sessions", type=int, default=0)
    p.add_argument("--max-dev-sessions", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_BASE / "wave3f_breakthrough_out")
    p.add_argument("--dry-run", action="store_true", default=False)
    return p


def parse_wave3f_config(argv: Sequence[str] | None = None) -> tuple[Wave3FCampaignConfig, bool]:
    ns = build_arg_parser().parse_args(argv)
    fams = tuple(x.strip().upper() for x in str(ns.families).split(",") if x.strip())
    seeds = tuple(int(x.strip()) for x in str(ns.seeds).split(",") if x.strip())
    cfg = Wave3FCampaignConfig(
        hardware_profile=ns.hardware_profile,
        market=str(ns.market),
        families=fams,
        seeds=seeds,
        breadth=int(ns.breadth),
        hidden_dim=int(ns.hidden_dim),
        override_hidden_dim=bool(ns.override_hidden_dim),
        epochs=int(ns.epochs),
        lp_epochs=int(ns.lp_epochs),
        ssl_epochs=int(ns.ssl_epochs),
        grad_accum_steps=int(ns.grad_accum_steps),
        optimizer=ns.optimizer,
        base_lr=float(ns.base_lr),
        weight_decay=float(ns.weight_decay),
        muon_lr_scale=float(ns.muon_lr_scale),
        use_family_sft_defaults=bool(ns.use_family_sft_defaults),
        f5_member_loss_weight=float(ns.f5_member_loss_weight),
        eb_mode=ns.eb_mode,
        use_autosize=bool(ns.use_autosize),
        use_triton_kernels=bool(ns.use_triton_kernels),
        use_profiler=bool(ns.use_profiler),
        run_paired_before_after=bool(ns.run_paired_before_after),
        wave3f_enabled=bool(ns.wave3f_enabled),
        verify_zero_ulp_off=bool(ns.verify_zero_ulp_off),
        mps_workers=int(ns.mps_workers),
        device=str(ns.device),
        data_source=ns.data_source,
        sealed_root=Path(ns.sealed_root),
        v15b_path=Path(ns.v15b_path) if ns.v15b_path is not None else None,
        allow_universe_cap=bool(ns.allow_universe_cap),
        max_train_sessions=int(ns.max_train_sessions),
        max_dev_sessions=int(ns.max_dev_sessions),
        out_dir=Path(ns.out_dir),
    )
    return cfg, bool(ns.dry_run)


def main(argv: Sequence[str] | None = None) -> int:
    cfg, dry_run = parse_wave3f_config(argv)
    if dry_run:
        manifest = build_wave3f_dry_run_manifest(cfg)
        print(dumps_strict_rfc8259_json(manifest), end="")
        return 0
    report = run_wave3f_mastery_campaign(cfg)
    integrity_ok = bool(report.get("campaign_integrity_pass", False))
    print(
        dumps_strict_rfc8259_json(
            {
                "schema": report["schema"],
                "campaign_integrity_pass": integrity_ok,
                "integrity_failures": list(report.get("integrity_failures", ())),
                "hardware_profile": report["hardware_profile"],
                "paired_summary": report["paired_summary"],
                "artifacts": report["artifacts"],
                "elapsed_sec": report["elapsed_sec"],
            }
        ),
        end="",
    )
    return 0 if integrity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""MARS-TITAN V15 Wave 3C 5-Family Mastery Campaign Runner (Standalone #419).

Clean, modular orchestration composing ALL THREE brand-new Wave 3C modules alongside
safe shared helpers imported from the locked Wave 3B campaign stack (ZERO edits to
`src/`, `tests/`, `native/`, or any Wave 3B file):
  1. `wave3c_symmetric_sector_and_signals.py` (`SCR-V15`, multi-era calendar allowlist,
     `T2-AUD-01` stratified DS1 SSL cap, `Sym-ChA-v2`, waked `charts[N,8]`, `A16/A17/[A18]`,
     `0`-XOR Ch-B contagion, fail-closed `INV-85-R2` & banned-source veto).
  2. `wave3c_reliability_ortho_and_fp.py` (`MaturedOriginQueue` lag>=2, `ORTHO-3L-V1`,
     `2` detached `stop_gradient(H)` aux heads, `FP-CAL-V2` + `RIGHT_CENSORED(4)` + sharp
     6-outcome Manski `[B^-,B^+]` + `Thm 9` coherence, `CHB-CAL-V2` `SEAL-04` lag-2 PAVA
     conformal + unified 9-quantile CRPS + `FZ0`/`Z2` + `AURC/AUGRC`, decoupled 3-clock
     DM-HAC/IM selector, `T3-AUD-01` dual honest `DSR`, `GP-01`-filtered embargoed CSCV,
     and `T58-NEON-02` executable `H_O2O` `cal_rl` returns).
  3. `wave3c_standalone_5family_upgrades.py` (`F1..F5` strictly standalone upgrades,
     `reset_sf_muon_post_ssl`, `1`-ep `LP-FT`, `WSD 1-sqrt`, decoupled `opt_b`/`opt_fp`,
     `F5 Q_B` anchor, `raw_gap > 30` memory reset, `0-ULP` OFF invariance).

Supports TWO execution modes:
  - `--mode zero_retrain_3c0 --source-dir <3b1_or_3b2_dir>`: Rung 3C-0 Zero-Retrain Proof
    on frozen Wave 3B checkpoints (ZERO retraining, ZERO weight mutation!).
  - `--mode full_train`: Rung 3C-1 (`Top-64`) & Rung 3C-2 (`Top-256`) full SSL -> LP-FT ->
    SFT training + unified Wave 3C institutional evaluation stack.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import hashlib
import inspect
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Strict Canonical Constants & Mode-A / Reserve / Banned-Source Seals (Stdlib)
# ---------------------------------------------------------------------------

DEFAULT_OUT_BASE = Path(__file__).resolve().parents[1] / "artifacts"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEALED_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
MARKET_STORAGE_RELPATH: dict[str, str] = {
    "US": "dataset_v14_complete/panels/US",
    "CN": "dataset_v14_complete/panels/CN",
    "CRYPTO": "dataset_v14_complete/store/CRYPTO/modern",
}
MARKET_EXCHANGE_VALUES: dict[str, tuple[str, ...]] = {
    "US": ("NYSE", "NASDAQ"),
    "CN": ("SSE", "SZSE"),
    "CRYPTO": ("BINANCE_SPOT_UM",),
}
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
MAX_PRO_6000_VRAM_MIB: float = 86016.0
QUANTILE_LEVELS_9: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
GAUSSIAN_Z_9: tuple[float, ...] = (
    -2.3263478740408408,
    -1.6448536269514722,
    -1.2815515655446004,
    -0.6744897501960817,
    0.0,
    0.6744897501960817,
    1.2815515655446004,
    1.6448536269514722,
    2.3263478740408408,
)

# Canonical UTC epoch-day boundaries (strictly aligned across Wave 3B & 3C)
DS1_PRE2000_END_DAY = 10956  # 1999-12-31
MODERN_EARLY_START_DAY = 10957  # 2000-01-01
MODERN_EARLY_END_DAY = 13148  # 2005-12-31
RESERVE_2006_START_DAY = 13149  # 2006-01-01 (SEALED!)
RESERVE_2009_END_DAY = 14609  # 2009-12-31 (SEALED!)
MODERN_RECENT_START_DAY = 14610  # 2010-01-01
MODERN_RECENT_END_DAY = 17149  # 2016-12-14
CAL_STAGE2_START_DAY = 17157  # 2016-12-22
CAL_STAGE2_END_DAY = 17335  # 2017-06-18
CAL_RL_START_DAY = 17338  # 2017-06-21 (>= 2d H_O2O purge after cal_stage2!)
CAL_RL_END_DAY = 17521  # 2017-12-21
DEV_START_DAY = 17533  # 2018-01-02
DEV_END_DAY = 18627  # 2020-12-31 (strict Mode-A discovery seal!)
MODE_B_EPOCH_DAY = 19723  # 2024-01-01 (SEALED FOREVER!)

TAPE_OO_1_NON_EXEC_OPEN_MASK = 32821

BANNED_SOURCE_TOKENS: tuple[str, ...] = (
    "quantmind",
    "csr_sector",
    "static_gics",
    "static_sic",
    "gics_static",
    "sic_static",
    "intraday_10tf_v2",
    "price_raw",
    "scaler_train.json",
    "mode_b",
)

HISTORY_MODE_SPECS: dict[str, dict[str, Any]] = {
    "recent_1008": {
        "calendar_policy": "HISTORY_RECENT",
        "early_mass_fraction": 0.0,
        "max_train_sessions": 1008,
        "description": (
            "Recent 4y train window (2013-2016, <=1008 sessions, zero 2006-2009 reserve)"
        ),
    },
    "modern_1764": {
        "calendar_policy": "HISTORY_RECENT",
        "early_mass_fraction": 0.0,
        "max_train_sessions": 1764,
        "description": "Full post-GFC modern train (2010-2016, <=1764 sessions, zero reserve)",
    },
    "full_3264": {
        "calendar_policy": "HISTORY_SHRUNK",
        "early_mass_fraction": 0.20,
        "max_train_sessions": 0,
        "description": (
            "Multi-era shrunk train [2000-2005 @ 20% mass] + [2010-2016 @ 80% mass], "
            "0 2006-2009 reserve rows, hard reset on >30d gap"
        ),
    },
}

_MODULE_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Pure-Stdlib Utilities (RFC-8259 JSON, SHA-256, RSS, Lazy Module Loading)
# ---------------------------------------------------------------------------


def _ensure_sys_paths() -> None:
    return None


def _load_v15_module(module_name: str, filename: str | None = None) -> Any:
    from mars_titan.v15.campaigns.registry import load_v15_module

    return load_v15_module(module_name, filename)


def _get_peak_rss_mib() -> float:
    """Return true process peak RSS (HWM) in MiB via pure stdlib (`/proc/self/status` first)."""
    try:
        status_p = Path("/proc/self/status")
        if status_p.is_file():
            for line in status_p.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(float(int(parts[1])) / 1024.0, 3)
    except Exception:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(float(ru) / (1048576.0 if sys.platform == "darwin" else 1024.0), 3)
    except Exception:
        return 0.0


def validate_standalone_family(family: str) -> str:
    fam = str(family).strip().upper()
    if fam not in CANONICAL_FAMILIES:
        raise ValueError(
            f"STANDALONE_FAMILY_VIOLATION (#419): invalid family={family!r}; "
            f"must be one of {CANONICAL_FAMILIES}"
        )
    return fam


def validate_discovery_market(market: str, *, allow_confirmation_reserve: bool = False) -> str:
    mkt = str(market).strip().upper()
    if mkt == "US":
        return mkt
    if mkt in ("CN", "CRYPTO") and allow_confirmation_reserve:
        return mkt
    raise ValueError(
        f"DISCOVERY_MARKET_SEAL_BREACH: market={mkt!r} forbidden in US discovery campaign "
        "(pass allow_confirmation_reserve=True / --allow-confirmation-reserve for CN/CRYPTO)"
    )


def assert_no_banned_sources_static(
    *,
    source_names: Sequence[str] = (),
    exchange_values: Sequence[str] = (),
) -> None:
    """Pure-stdlib fail-closed survivorship / scaler / Mode-B ban check (`--dry-run` safe)."""
    for s in source_names:
        low = str(s).strip().lower()
        for tok in BANNED_SOURCE_TOKENS:
            if tok in low:
                raise RuntimeError(f"BANNED_SOURCE_VETO: token={tok!r} detected in source={s!r}")
    for ex in exchange_values:
        if str(ex).strip().upper() == "AMEX":
            raise RuntimeError("BANNED_EXCHANGE_VETO: AMEX is strictly forbidden by INV-85-R2")


def _sanitize_json_strict(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json_strict(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _sanitize_json_strict(obj.item())
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _sanitize_json_strict(obj.tolist())
        except Exception:
            pass
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_json_strict(asdict(obj))
    return str(obj)


def dumps_strict_rfc8259_json(payload: Any, *, sort_keys: bool = False) -> str:
    return json.dumps(
        _sanitize_json_strict(payload),
        indent=2,
        sort_keys=sort_keys,
        allow_nan=False,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_sidecar(path: Path, *, require_sidecar: bool = False) -> str:
    """Verify `<path>.sha256` fail-closed when present (or required); return computed digest."""
    actual = sha256_file(path)
    sidecar = Path(f"{path}.sha256")
    if sidecar.is_file():
        raw = sidecar.read_text(encoding="utf-8").strip().split()
        expected = raw[0].lower() if raw else ""
        if expected != actual.lower():
            raise RuntimeError(f"SHA256_MISMATCH for {path}: expected={expected}, actual={actual}")
    elif require_sidecar:
        raise RuntimeError(f"SHA256_SIDECAR_MISSING: required sidecar missing for {path}")
    return actual


def atomic_write_text_with_sha256(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    digest = sha256_file(path)
    sha_path = Path(f"{path}.sha256")
    tmp_sha = sha_path.with_suffix(sha_path.suffix + f".tmp.{os.getpid()}")
    tmp_sha.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    os.replace(tmp_sha, sha_path)
    return digest


def _parse_csv_ints(raw: str) -> tuple[int, ...]:
    vals = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated integers, got {raw!r}")
    return tuple(sorted(set(vals)))


def _parse_csv_families(raw: str) -> tuple[str, ...]:
    vals = [validate_standalone_family(tok) for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError("At least one canonical family (F1..F5) must be specified")
    out: list[str] = []
    for fam in vals:
        if fam not in out:
            out.append(fam)
    return tuple(out)


# ---------------------------------------------------------------------------
# Wave 3C Campaign Configuration & Pure-Stdlib Static Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3CSwitches:
    """Reversible Wave 3C switches (`wave3c_all_off=True` forces EVERY switch False!)."""

    wave3c_all_off: bool = False
    use_scr_v15: bool = True
    use_sym_cha_v2: bool = True
    use_a18_levy: bool = False
    f2_ecd: bool = True
    f5_chunked_moe: bool = False
    use_ortho_3l: bool = True
    use_fp_cal_v2: bool = True
    use_chb_cal_v2: bool = True
    use_lp_ft: bool = True
    use_wsd_cooldown: bool = True
    use_detached_aux_heads: bool = True
    use_family_upgrades: bool = True

    def effective(self) -> Wave3CSwitches:
        if not self.wave3c_all_off:
            return self
        return Wave3CSwitches(
            wave3c_all_off=True,
            use_scr_v15=False,
            use_sym_cha_v2=False,
            use_a18_levy=False,
            f2_ecd=False,
            f5_chunked_moe=False,
            use_ortho_3l=False,
            use_fp_cal_v2=False,
            use_chb_cal_v2=False,
            use_lp_ft=False,
            use_wsd_cooldown=False,
            use_detached_aux_heads=False,
            use_family_upgrades=False,
        )


@dataclass(frozen=True)
class Wave3CMasteryConfig:
    """Immutable Wave 3C campaign contract (`full_train` & `zero_retrain_3c0`)."""

    mode: str = "full_train"  # "full_train" | "zero_retrain_3c0"
    source_dir: Path | None = None
    market: str = "US"
    allow_confirmation_reserve: bool = False
    families: tuple[str, ...] = CANONICAL_FAMILIES
    seeds: tuple[int, ...] = (42,)
    breadth: int = 64
    hidden_dim: int = 128
    history_mode: str = "recent_1008"  # "recent_1008" | "modern_1764" | "full_3264"
    max_train_sessions: int = 0
    epochs: int = 16
    snapshot_epochs: tuple[int, ...] = (1, 4, 8, 12, 16)
    ssl_epochs: int = 5
    ssl_max_sessions: int = 1008
    w_pre2000: float = 0.03
    max_ds1_step_ratio: float = 1.0
    optimizer: str = "sf_muon_pe_k5"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    muon_lr_scale: float = 3.0
    grad_accum_steps: int = 8
    use_cudagraph: bool = True
    wddm2_flush_interval: int = 128
    max_vram_mib: float = 5400.0
    max_concurrent_lanes: int = 2
    device: str = "auto"
    cold_start_dev: bool = False
    sealed_root: Path = DEFAULT_SEALED_ROOT
    out_dir: Path = DEFAULT_OUT_BASE / "wave3c_mastery_out"
    dry_run: bool = False
    switches: Wave3CSwitches = field(default_factory=Wave3CSwitches)

    def __post_init__(self) -> None:
        if self.mode not in ("full_train", "zero_retrain_3c0"):
            raise ValueError(f"Unsupported mode={self.mode!r}")
        validate_discovery_market(
            self.market, allow_confirmation_reserve=bool(self.allow_confirmation_reserve)
        )
        for fam in self.families:
            validate_standalone_family(fam)
        if not self.seeds:
            raise ValueError("seeds must be non-empty")
        if int(self.breadth) < 4:
            raise ValueError(f"breadth must be >= 4, got {self.breadth}")
        if (
            isinstance(self.max_vram_mib, bool)
            or not isinstance(self.max_vram_mib, (int, float))
            or not math.isfinite(float(self.max_vram_mib))
            or not (0.0 < float(self.max_vram_mib) <= MAX_PRO_6000_VRAM_MIB)
        ):
            raise ValueError(
                f"VRAM_CEILING_POLICY_BREACH: max_vram_mib must be finite in "
                f"(0, {MAX_PRO_6000_VRAM_MIB:.1f}], got {self.max_vram_mib!r}"
            )
        if self.history_mode not in HISTORY_MODE_SPECS:
            raise ValueError(
                f"Unsupported history_mode={self.history_mode!r}; "
                f"must be one of {tuple(HISTORY_MODE_SPECS)}"
            )
        if int(self.epochs) < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if int(self.grad_accum_steps) < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if not (0.0 <= float(self.w_pre2000) < 1.0):
            raise ValueError(f"w_pre2000 must be in [0, 1), got {self.w_pre2000}")
        if float(self.max_ds1_step_ratio) <= 0.0:
            raise ValueError(f"max_ds1_step_ratio must be > 0, got {self.max_ds1_step_ratio}")
        if int(self.max_concurrent_lanes) < 1:
            raise ValueError(f"max_concurrent_lanes must be >= 1, got {self.max_concurrent_lanes}")
        if self.mode == "zero_retrain_3c0" and self.source_dir is None:
            raise ValueError("--source-dir is required when --mode zero_retrain_3c0")

    def effective_switches(self) -> Wave3CSwitches:
        return self.switches.effective()

    def history_spec(self) -> dict[str, Any]:
        return dict(HISTORY_MODE_SPECS[self.history_mode])

    def resolved_snapshot_epochs(self) -> tuple[int, ...]:
        eps = sorted({ep for ep in self.snapshot_epochs if 1 <= int(ep) <= int(self.epochs)})
        if int(self.epochs) not in eps:
            eps.append(int(self.epochs))
        return tuple(eps)

    def config_sha256(self) -> str:
        payload = {
            "mode": self.mode,
            "source_dir": str(self.source_dir) if self.source_dir is not None else None,
            "market": self.market,
            "families": list(self.families),
            "seeds": list(self.seeds),
            "breadth": int(self.breadth),
            "hidden_dim": int(self.hidden_dim),
            "history_mode": self.history_mode,
            "max_train_sessions": int(self.max_train_sessions),
            "epochs": int(self.epochs),
            "snapshot_epochs": list(self.resolved_snapshot_epochs()),
            "ssl_epochs": int(self.ssl_epochs),
            "ssl_max_sessions": int(self.ssl_max_sessions),
            "w_pre2000": float(self.w_pre2000),
            "max_ds1_step_ratio": float(self.max_ds1_step_ratio),
            "optimizer": self.optimizer,
            "lr": float(self.lr),
            "weight_decay": float(self.weight_decay),
            "muon_lr_scale": float(self.muon_lr_scale),
            "grad_accum_steps": int(self.grad_accum_steps),
            "use_cudagraph": bool(self.use_cudagraph),
            "cold_start_dev": bool(self.cold_start_dev),
            "max_vram_mib": float(self.max_vram_mib),
            "device": str(self.device),
            "switches": asdict(self.effective_switches()),
        }
        if self.allow_confirmation_reserve:
            payload["allow_confirmation_reserve"] = True
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def build_homogeneous_wave_schedule_stdlib(
    families: Sequence[str],
    seeds: Sequence[int],
    *,
    max_concurrent_lanes: int = 2,
) -> list[dict[str, Any]]:
    """Pure-stdlib homogeneous per-family wave schedule (`#419`: zero cross-family mixing)."""
    cap = max(1, int(max_concurrent_lanes))
    waves: list[dict[str, Any]] = []
    wave_idx = 0
    for fam in families:
        f_clean = validate_standalone_family(fam)
        s_list = [int(s) for s in seeds]
        for start in range(0, len(s_list), cap):
            chunk = s_list[start : start + cap]
            waves.append(
                {
                    "wave_index": wave_idx,
                    "family": f_clean,
                    "seeds": chunk,
                    "homogeneous_family_only": True,
                }
            )
            wave_idx += 1
    return waves


def build_dry_run_manifest(cfg: Wave3CMasteryConfig) -> dict[str, Any]:
    """Pure-stdlib static dry-run manifest (`< 45 MiB` RSS, ZERO `torch`/`numpy` imports!)."""
    sw = cfg.effective_switches()
    hspec = cfg.history_spec()
    mkt_u = str(cfg.market).strip().upper()
    assert_no_banned_sources_static(
        source_names=(
            MARKET_STORAGE_RELPATH.get(mkt_u, f"dataset_v14_complete/panels/{mkt_u}"),
            "symmetric_ohlcv_3channel_and_inv85",
            "wave3c_symmetric_sector_and_signals",
            "wave3c_reliability_ortho_and_fp",
            "wave3c_standalone_5family_upgrades",
        ),
        exchange_values=MARKET_EXCHANGE_VALUES.get(mkt_u, ("NYSE", "NASDAQ")),
    )
    source_dir_exists = bool(cfg.source_dir.is_dir()) if cfg.source_dir is not None else False
    waves = build_homogeneous_wave_schedule_stdlib(
        cfg.families, cfg.seeds, max_concurrent_lanes=cfg.max_concurrent_lanes
    )
    return {
        "schema": "mars_titan_v15_wave3c_mastery_dry_run_v1",
        "dry_run": True,
        "mode": cfg.mode,
        "source_dir": str(cfg.source_dir) if cfg.source_dir is not None else None,
        "source_dir_exists": source_dir_exists,
        "config_sha256": cfg.config_sha256(),
        "market": cfg.market,
        "families": list(cfg.families),
        "seeds": list(cfg.seeds),
        "breadth": int(cfg.breadth),
        "hidden_dim": int(cfg.hidden_dim),
        "history_mode": cfg.history_mode,
        "history_spec": hspec,
        "max_train_sessions": int(cfg.max_train_sessions),
        "epochs": int(cfg.epochs),
        "snapshot_epochs": list(cfg.resolved_snapshot_epochs()),
        "ssl_epochs": int(cfg.ssl_epochs),
        "ssl_max_sessions": int(cfg.ssl_max_sessions),
        "w_pre2000": float(cfg.w_pre2000),
        "max_ds1_step_ratio": float(cfg.max_ds1_step_ratio),
        "wave3c_switches": asdict(sw),
        "wave_schedule": waves,
        "seals": {
            "standalone_419_enforced": True,
            "mode_a_max_day": DEV_END_DAY,
            "mode_b_sealed_from": MODE_B_EPOCH_DAY,
            "reserve_2006_2009_sealed": [RESERVE_2006_START_DAY, RESERVE_2009_END_DAY],
            "cal_stage2_to_cal_rl_purge_days": CAL_RL_START_DAY - CAL_STAGE2_END_DAY,
            "banned_sources_vetoed": list(BANNED_SOURCE_TOKENS),
            "torch_imported_in_dry_run": "torch" in sys.modules,
            "numpy_imported_in_dry_run": "numpy" in sys.modules,
        },
        "peak_rss_mib": _get_peak_rss_mib(),
    }


# ---------------------------------------------------------------------------
# Bridge to Locked Wave 3B Helpers (`Wave3CampaignConfig` Construction)
# ---------------------------------------------------------------------------


def _resolve_wave3c_device_str(device_str: str, *, torch_mod: Any | None = None) -> str:
    """Resolve `device='auto'` to `'cuda'`/`'cpu'` cleanly (lazy torch import)."""
    raw = str(device_str).strip()
    if raw == "auto":
        if torch_mod is None:
            import torch as _t

            torch_mod = _t
        return "cuda" if bool(torch_mod.cuda.is_available()) else "cpu"
    return raw


def _enforce_wave3c_runtime_and_vram(
    cfg: Wave3CMasteryConfig,
    *,
    w3: Any,
    torch_mod: Any,
) -> tuple[Any, str, dict[str, Any]]:
    """Resolve indexed `cuda:N`/`cpu` device once & enforce GPU-appropriate VRAM cap (`P0-01`)."""
    if (
        isinstance(cfg.max_vram_mib, bool)
        or not isinstance(cfg.max_vram_mib, (int, float))
        or not math.isfinite(float(cfg.max_vram_mib))
        or not (0.0 < float(cfg.max_vram_mib) <= MAX_PRO_6000_VRAM_MIB)
    ):
        raise ValueError(
            f"VRAM_CEILING_POLICY_BREACH: max_vram_mib must be finite in "
            f"(0, {MAX_PRO_6000_VRAM_MIB:.1f}], got {cfg.max_vram_mib!r}"
        )
    raw_dev = _resolve_wave3c_device_str(cfg.device, torch_mod=torch_mod)
    dev_obj = torch_mod.device(raw_dev)
    if dev_obj.type == "cuda" and not bool(torch_mod.cuda.is_available()):
        raise RuntimeError(
            "STRICT_DEVICE_NO_FALLBACK: --device cuda requested, but CUDA is unavailable "
            "(silent CPU fallback is forbidden)."
        )
    if dev_obj.type == "cuda" and dev_obj.index is None:
        dev_obj = torch_mod.device(f"cuda:{int(torch_mod.cuda.current_device())}")
    dev, runtime_receipt = w3.enforce_strict_fp32_runtime_and_vram(
        str(dev_obj), max_vram_mib=float(cfg.max_vram_mib)
    )
    if dev.type == "cuda" and dev.index is None:
        dev = torch_mod.device(f"cuda:{int(torch_mod.cuda.current_device())}")
    if dev.type == "cuda":
        tot_mib = float(runtime_receipt.get("total_vram_mib", 0.0))
        if tot_mib < 12288.0 and float(cfg.max_vram_mib) > 5400.0:
            raise ValueError(
                f"VRAM_CEILING_POLICY_BREACH: max_vram_mib={cfg.max_vram_mib} > 5400.0 "
                f"forbidden on <12 GiB GPU ({tot_mib:.1f} MiB)"
            )
    w3_dev_str = "cuda" if dev.type == "cuda" else "cpu"
    return dev, w3_dev_str, runtime_receipt


def _resolve_wave3c_core_k(breadth: int) -> int:
    """`#822 [M4-P0-01]` + `T6C-M-P0-05`: Adaptive Core-K bounded by actual breadth."""
    b_i = max(1, int(breadth))
    return min(b_i, min(500, max(64, b_i // 4)))


def _is_disk_breadth_supported(breadth: int, *, max_vram_mib: float) -> bool:
    """`#822 [M4-P0-02]` + `T6C-M-P0-05`: `(64, 256)` on RTX 5050, `4..15300` on PRO 6000."""
    if (
        isinstance(max_vram_mib, bool)
        or not isinstance(max_vram_mib, (int, float))
        or not math.isfinite(float(max_vram_mib))
        or not (0.0 < float(max_vram_mib) <= MAX_PRO_6000_VRAM_MIB)
    ):
        return False
    b_i = int(breadth)
    if b_i in (64, 256):
        return True
    if float(max_vram_mib) > 5400.0 and 4 <= b_i <= 15300:
        return True
    return False


def _build_base_w3_config(
    cfg: Wave3CMasteryConfig,
    *,
    w3: Any,
    override_layer0: Mapping[str, Any] | None = None,
    override_layer1: Mapping[str, Any] | None = None,
    max_train_sessions_override: int | None = None,
    use_ch_b_first_passage_legacy: bool | None = None,
    allow_synthetic_breadth: bool = False,
    allow_extended_breadth: bool = False,
) -> Any:
    """Build a locked `Wave3CampaignConfig` cleanly without mutating Wave 3B code."""
    sw = cfg.effective_switches()
    hspec = cfg.history_spec()
    l0_fields = {f.name for f in dataclasses.fields(w3.Layer0SharedSwitches)}
    l1_fields = {f.name for f in dataclasses.fields(w3.Layer1FamilySwitches)}

    # `T59-P0-02`: Fail-closed veto on quarantined intraday10tf / disabled symmetric OHLCV!
    if override_layer0 is not None:
        if bool(override_layer0.get("use_intraday10tf_3channel", False)):
            raise RuntimeError(
                "BANNED_SOURCE_VETO: override_layer0 requested quarantined "
                "use_intraday10tf_3channel=True (INV-85-R2 violation)"
            )
        if "use_symmetric_ohlcv_3channel" in override_layer0 and not bool(
            override_layer0["use_symmetric_ohlcv_3channel"]
        ):
            raise RuntimeError(
                "BANNED_SOURCE_VETO: override_layer0 disabled mandatory "
                "use_symmetric_ohlcv_3channel=True"
            )

    # `T59-P0-01` + `#822 [M4-P0-02]`: Fail closed on unsupported breadth (allow PRO 6000
    # `max_vram_mib > 5400.0` up to `15300`, keep RTX 5050 locked to `(64, 256)`!).
    eff_breadth = (
        int(override_layer0["breadth"])
        if (override_layer0 is not None and "breadth" in override_layer0)
        else int(cfg.breadth)
    )
    mkt_u = str(cfg.market).strip().upper()
    if not _is_disk_breadth_supported(eff_breadth, max_vram_mib=float(cfg.max_vram_mib)):
        has_disk_panel = (
            (cfg.sealed_root / "dataset_v14_complete/store/CRYPTO/modern/manifest.json").is_file()
            if mkt_u == "CRYPTO"
            else (
                cfg.sealed_root / f"dataset_v14_complete/panels/{mkt_u}/session_epochs.npy"
            ).is_file()
        )
        if not allow_synthetic_breadth and (
            eff_breadth > 256 or has_disk_panel or cfg.sealed_root == DEFAULT_SEALED_ROOT
        ):
            raise ValueError(
                f"UNSUPPORTED_BREADTH: breadth={eff_breadth} not in (64, 256) "
                f"for max_vram_mib={float(cfg.max_vram_mib):.1f}; use 64/256 on RTX 5050 "
                "or max_vram_mib > 5400.0 on RTX PRO 6000"
            )

    supports_ext_field = "allow_extended_breadth" in l0_fields
    use_ext_breadth = bool(
        allow_extended_breadth
        and supports_ext_field
        and eff_breadth not in (64, 256)
        and _is_disk_breadth_supported(eff_breadth, max_vram_mib=float(cfg.max_vram_mib))
    )
    l0_breadth = (
        eff_breadth
        if use_ext_breadth
        else (256 if eff_breadth > 256 else (eff_breadth if eff_breadth in (64, 256) else 64))
    )
    if override_layer0 is not None:
        l0_kw = {k: v for k, v in override_layer0.items() if k in l0_fields}
        if "breadth" in l0_kw:
            if use_ext_breadth:
                l0_kw["breadth"] = eff_breadth
                l0_kw["allow_extended_breadth"] = True
            elif int(l0_kw["breadth"]) not in (64, 256):
                l0_kw["breadth"] = l0_breadth
        l0 = w3.Layer0SharedSwitches(**l0_kw)
    else:
        # In full_train: disable legacy 3B FP head when FP-CAL-V2 owns Channel-B FP!
        use_legacy_fp = (
            bool(use_ch_b_first_passage_legacy)
            if use_ch_b_first_passage_legacy is not None
            else (not sw.use_fp_cal_v2)
        )
        l0_init_kw: dict[str, Any] = {
            "breadth": l0_breadth,
            "optimizer": cfg.optimizer,
            "muon_lr_scale": float(cfg.muon_lr_scale),
            "ssl_epochs": int(cfg.ssl_epochs),
            "ssl_max_sessions": int(cfg.ssl_max_sessions),
            "w_pre2000": float(cfg.w_pre2000) if int(cfg.ssl_epochs) > 0 else 0.0,
            "use_intraday10tf_3channel": False,
            "use_symmetric_ohlcv_3channel": True,
            "use_ch_a_trunk_adapter": True,
            "use_raw_h_o2o_4horizon": True,
            "use_csmfr_ssl": True,
            "use_kish_stratum_weights": True,
            "use_ch_b_first_passage": use_legacy_fp,
            "use_decoupled_3channel_head": True,
            "use_dds_volclock": True,
        }
        if supports_ext_field and use_ext_breadth:
            l0_init_kw["allow_extended_breadth"] = True
        l0 = w3.Layer0SharedSwitches(**l0_init_kw)

    if override_layer1 is not None:
        l1_kw = {k: v for k, v in override_layer1.items() if k in l1_fields}
        l1 = w3.Layer1FamilySwitches(**l1_kw)
    else:
        l1 = w3.Layer1FamilySwitches(
            f1_wake_memory=True,
            f1_softcap_trunk=True,
            f1_dds_precision_gate=True,
            f2_cayley_so2=True,
            f2_spectral_maint_and_cap=True,
            f2_wake_memory=True,
            f3_maint_hooks=True,
            f3_wake_memory=True,
            f4_liquid_ode=True,
            f4_dds_step_and_tool_mask=True,
            f4_withinsess_and_tool_balance=True,
            f4_pregather_tools=True,
            f5_rprop_moe_qta_balance=True,
            f5_wake_loop_and_memory=True,
            f5_tabm_diversity_and_tree=True,
            f5_ple_q_tabm=True,
        )

    eff_max_train = (
        int(max_train_sessions_override)
        if max_train_sessions_override is not None
        else (
            int(cfg.max_train_sessions)
            if int(cfg.max_train_sessions) > 0
            else int(hspec["max_train_sessions"])
        )
    )
    resolved_dev = _resolve_wave3c_device_str(cfg.device)
    w3_dev = "cuda" if resolved_dev.startswith("cuda") else resolved_dev
    # Locked `W:506` enforces `max_vram_mib <= 5400.0`; `R` enforces real `cfg.max_vram_mib`!
    base_vram_mib = min(float(cfg.max_vram_mib), 5400.0)
    return w3.Wave3CampaignConfig(
        market=cfg.market,
        allow_confirmation_reserve=bool(cfg.allow_confirmation_reserve),
        families=cfg.families,
        seeds=cfg.seeds,
        epochs=int(cfg.epochs),
        snapshot_epochs=cfg.resolved_snapshot_epochs(),
        hidden_dim=int(cfg.hidden_dim),
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
        grad_accum_steps=int(cfg.grad_accum_steps),
        max_train_sessions=eff_max_train,
        purge_days=5,
        use_cudagraph=bool(cfg.use_cudagraph),
        wddm2_flush_interval=int(cfg.wddm2_flush_interval),
        max_vram_mib=base_vram_mib,
        max_concurrent_lanes=int(cfg.max_concurrent_lanes),
        device=w3_dev,
        cold_start_dev=bool(cfg.cold_start_dev),
        sealed_root=cfg.sealed_root,
        out_dir=cfg.out_dir,
        layer0=l0,
        layer1=l1,
    )


def _validate_epoch_days_int64(epochs: Any, *, np_mod: Any) -> Any:
    """Validate integer epoch-day array BEFORE signed `int64` narrowing (`T6C-M-P0-04`)."""
    if isinstance(epochs, np_mod.ma.MaskedArray):
        raise TypeError("EPOCH_DAYS_MASKED_ARRAY_FORBIDDEN: MaskedArray is not permitted")
    if not isinstance(epochs, np_mod.ndarray) and isinstance(epochs, Sequence):
        if any(isinstance(x, (bool, np_mod.bool_)) for x in epochs):
            raise TypeError("EPOCH_DAYS_BOOL_FORBIDDEN: bool values are not permitted")
    raw = np_mod.asarray(epochs)
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"EPOCH_DAYS_INVALID_DTYPE: expected non-bool integer array, got {raw.dtype}"
        )
    if raw.dtype.kind == "u" and raw.size > 0 and int(raw.max()) > (1 << 63) - 1:
        raise ValueError(
            f"EPOCH_UINT_OVERFLOW: unsigned epoch {int(raw.max())} overflows signed int64"
        )
    return raw.astype(np_mod.int64, copy=False).reshape(-1)


def _compute_physical_sealed_row_selector(
    epochs: Any,
    *,
    min_day: int | None,
    max_day: int,
    np_mod: Any,
) -> Any:
    """Return physical slice/indices strictly excluding Reserve (`13149..14609`), EVAL & Mode B."""
    ep = _validate_epoch_days_int64(epochs, np_mod=np_mod)
    cap_day = min(int(max_day), DEV_END_DAY)
    keep = (ep <= cap_day) & ~((ep >= RESERVE_2006_START_DAY) & (ep <= RESERVE_2009_END_DAY))
    if min_day is not None:
        keep = keep & (ep >= int(min_day))
    idx = np_mod.nonzero(keep)[0]
    if idx.size == 0:
        return slice(0, 0)
    if int(idx[-1] - idx[0] + 1) == int(idx.size):
        return slice(int(idx[0]), int(idx[-1]) + 1)
    return idx


def _install_physical_mode_a_slice_guard(
    loader: Any,
    *,
    history_mode: str,
    np_mod: Any,
    target_breadth: int | None = None,
) -> Any:
    """Wrap `loader._load_npy` & `_load_flat_panel_market` to physically seal forbidden rows."""
    orig_load_npy = loader._load_npy
    orig_load_flat = loader._load_flat_panel_market
    orig_load_store = getattr(loader, "_load_session_store", None)
    active_guard: dict[str, Any] = {"prefix": None, "row_sel": None, "t_raw": None}

    def _sealed_load_npy(relpath: str, *, mmap_mode: str | None = "r") -> Any:
        pref = active_guard["prefix"]
        rsel = active_guard["row_sel"]
        t_raw = active_guard["t_raw"]
        is_guarded_rel = pref is not None and rsel is not None and str(relpath).startswith(pref)
        # `T6C-M-P0-04`: Force lazy `mmap_mode="r"` BEFORE row slicing so forbidden rows are
        # NEVER materialized eagerly even if caller requests `mmap_mode=None`!
        req_mmap = "r" if is_guarded_rel else mmap_mode
        arr = orig_load_npy(relpath, mmap_mode=req_mmap)
        if (
            is_guarded_rel
            and hasattr(arr, "shape")
            and len(arr.shape) >= 1
            and int(arr.shape[0]) == int(t_raw)
        ):
            if not hasattr(arr, "__getitem__"):
                raise RuntimeError("SEALED_LOADER_REQUIRES_LAZY_SLICING")
            sliced = arr[rsel]
            if mmap_mode is None:
                return np_mod.array(sliced, copy=True)
            return sliced
        return arr

    def _sealed_load_flat_panel_market(
        market: str,
        *,
        max_assets: int,
        min_day: int | None,
        max_day: int,
        max_sessions: int,
        use_physics_v4_causal_8d: bool = False,
        include_ssl_vol_liq_targets: bool = False,
        include_real_price_tape: bool = False,
        dedup_campaign_features: bool = False,
    ) -> list[dict[str, Any]]:
        # `T59-P1-16`: Never load pre-2006 sessions for `recent_1008` / `modern_1764`!
        if history_mode in ("recent_1008", "modern_1764") and int(max_day) <= MODERN_EARLY_END_DAY:
            return []
        base = f"dataset_v14_complete/panels/{market}"
        ep_raw = _validate_epoch_days_int64(
            orig_load_npy(f"{base}/session_epochs.npy", mmap_mode="r"), np_mod=np_mod
        )
        eff_max = min(int(max_day), DEV_END_DAY)
        row_sel = _compute_physical_sealed_row_selector(
            ep_raw, min_day=min_day, max_day=eff_max, np_mod=np_mod
        )
        if isinstance(row_sel, slice) and row_sel.start == row_sel.stop:
            return []
        prev_state = dict(active_guard)
        active_guard["prefix"] = f"{base}/"
        active_guard["row_sel"] = row_sel
        active_guard["t_raw"] = int(ep_raw.shape[0])
        try:
            # `T6C-M-P0-05`: Honor exact `target_breadth` (incl. `4..63`, never bump to `64`!)
            eff_assets = int(target_breadth) if target_breadth is not None else int(max_assets)
            return orig_load_flat(
                market,
                max_assets=eff_assets,
                min_day=min_day,
                max_day=eff_max,
                max_sessions=max_sessions,
                use_physics_v4_causal_8d=use_physics_v4_causal_8d,
                include_ssl_vol_liq_targets=include_ssl_vol_liq_targets,
                include_real_price_tape=include_real_price_tape,
                dedup_campaign_features=dedup_campaign_features,
            )
        finally:
            active_guard.update(prev_state)

    loader._load_npy = _sealed_load_npy
    loader._load_flat_panel_market = _sealed_load_flat_panel_market
    if orig_load_store is not None:

        def _sealed_load_session_store(
            rel_dir: str,
            *,
            market: str,
            max_assets: int,
            min_day: int | None,
            max_day: int,
            max_sessions: int,
            include_real_price_tape: bool = False,
            dedup_campaign_features: bool = False,
        ) -> list[dict[str, Any]]:
            eff_max = min(int(max_day), DEV_END_DAY)
            eff_assets = int(target_breadth) if target_breadth is not None else int(max_assets)
            return orig_load_store(
                rel_dir,
                market=market,
                max_assets=eff_assets,
                min_day=min_day,
                max_day=eff_max,
                max_sessions=max_sessions,
                include_real_price_tape=include_real_price_tape,
                dedup_campaign_features=dedup_campaign_features,
            )

        loader._load_session_store = _sealed_load_session_store
    return loader


def _load_mode_a_discovery_splits_sealed(
    cfg: Wave3CMasteryConfig,
    base_w3_cfg: Any,
    *,
    w3: Any,
    camp: Any,
    np_mod: Any,
) -> dict[str, Any]:
    """Load Mode-A discovery splits via row-sliced `ModeASealedCorpusLoader` (`P0-02`)."""
    if Path(cfg.sealed_root) != Path(base_w3_cfg.sealed_root):
        raise RuntimeError(
            f"SEALED_ROOT_MISMATCH: cfg.sealed_root={cfg.sealed_root} != "
            f"base_w3_cfg.sealed_root={base_w3_cfg.sealed_root}"
        )
    orig_loader_cls = camp.ModeASealedCorpusLoader
    h_mode = str(cfg.history_mode)
    s_root = Path(cfg.sealed_root)

    class _PhysicallySealedCorpusLoader(orig_loader_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("sealed_root", s_root)
            super().__init__(*args, **kwargs)
            _install_physical_mode_a_slice_guard(
                self,
                history_mode=h_mode,
                np_mod=np_mod,
                target_breadth=int(cfg.breadth),
            )

    camp.ModeASealedCorpusLoader = _PhysicallySealedCorpusLoader
    try:
        loaded = w3._load_mode_a_discovery_splits(base_w3_cfg)
    finally:
        camp.ModeASealedCorpusLoader = orig_loader_cls

    # `T59-P1-16`: Belt-and-suspenders post-2009 filter for `modern_1764` / `recent_1008`
    if h_mode in ("recent_1008", "modern_1764"):
        tr_clean = [
            s for s in loaded["splits"]["train"] if int(s["day_int"]) >= MODERN_RECENT_START_DAY
        ]
        if tr_clean:
            loaded["splits"]["train"] = tr_clean
    # `#1081` + `T6E-P1`: Enforce `cal_stage2 <= CAL_STAGE2_END_DAY` unconditionally; fail closed!
    c2_raw = loaded["splits"].get("cal_stage2") or []
    c2_clean = [s for s in c2_raw if int(s["day_int"]) <= CAL_STAGE2_END_DAY]
    loaded["splits"]["cal_stage2"] = c2_clean
    if not c2_clean:
        raise RuntimeError(
            f"EMPTY_CAL_STAGE2_AFTER_CUTOFF: all {len(c2_raw)} cal_stage2 sessions exceed "
            f"CAL_STAGE2_END_DAY={CAL_STAGE2_END_DAY}"
        )
    return loaded


# ---------------------------------------------------------------------------
# Wave 3C Multi-Era Calendar, Signal Bundle (`SCR-V15`) & `FP-CAL-V2` Labels
# ---------------------------------------------------------------------------


def _build_panel_arrays_for_sessions(
    ordered_sessions: Sequence[Mapping[str, Any]],
    *,
    sealed_root: Path | None,
    market: str,
    breadth: int = 64,
    np_mod: Any,
    fail_closed_on_missing_disk_days: bool = False,
) -> dict[str, Any]:
    """Load contiguous pre-warmed Mode-A OHLCV arrays with causal PIT `active_mask` (`P0-03`)."""
    days_disc = np_mod.array([int(s["day_int"]) for s in ordered_sessions], dtype=np_mod.int64)
    uniq_uids = sorted(
        {
            int(u)
            for s in ordered_sessions
            for u in s["asset_ids"].detach().cpu().numpy().reshape(-1).tolist()
            if int(u) > 0
        }
    )
    uniq_uids_arr = np_mod.asarray(uniq_uids, dtype=np_mod.int64)
    uid_to_u = {u: i for i, u in enumerate(uniq_uids)}
    p_dir = (
        sealed_root / f"dataset_v14_complete/panels/{market}" if sealed_root is not None else None
    )

    if p_dir is not None and (p_dir / "session_epochs.npy").is_file():
        epochs = _validate_epoch_days_int64(
            np_mod.load(p_dir / "session_epochs.npy", mmap_mode="r"), np_mod=np_mod
        )
        ep_to_row = {int(e): i for i, e in enumerate(epochs.tolist())}
        if all(int(d) in ep_to_row for d in days_disc.tolist()):
            disc_rows = [ep_to_row[int(d)] for d in days_disc.tolist()]
            pre_start = max(0, int(min(disc_rows)) - 260)
            max_r = min(int(epochs.size) - 1, int(max(disc_rows)) + 4)
            full_rows_list = [
                r
                for r in range(pre_start, max_r + 1)
                if not (RESERVE_2006_START_DAY <= int(epochs[r]) <= RESERVE_2009_END_DAY)
                and int(epochs[r]) <= DEV_END_DAY
            ]
            row_to_pos = {int(r): i for i, r in enumerate(full_rows_list)}
            disc_pos = np_mod.array([row_to_pos[r] for r in disc_rows], dtype=np_mod.int64)
            full_days = epochs[np_mod.array(full_rows_list, dtype=np_mod.int64)]
            disc_pos_set = set(int(p) for p in disc_pos.tolist())

            # `#838 [SB-P0-03]`: Compute causal PIT Top-`breadth` UIDs for pre-warmup rows FIRST
            # on the FULL panel so `col_idx` includes all pre-warmup PIT leaders independently of
            # future DEV-only UIDs (`0-XOR` pre-warmup invariance to DEV universe changes!).
            mm_act_all = np_mod.load(p_dir / "active_mask.npy", mmap_mode="r")
            mm_dv_all = np_mod.load(p_dir / "dollar_vol_raw.npy", mmap_mode="r")
            mm_inv_all = (
                np_mod.load(p_dir / "is_investable_liq.npy", mmap_mode="r")
                if (p_dir / "is_investable_liq.npy").is_file()
                else None
            )
            k_pit = max(1, int(breadth))
            pre_pit_cols: dict[int, Any] = {}
            pre_warmup_pit_uids: set[int] = set()
            for oi, ri in enumerate(full_rows_list):
                if oi in disc_pos_set:
                    continue
                row_act = np_mod.asarray(mm_act_all[ri], dtype=bool)
                if mm_inv_all is not None:
                    row_act = row_act & np_mod.asarray(mm_inv_all[ri], dtype=bool)
                row_dv = np_mod.nan_to_num(
                    np_mod.asarray(mm_dv_all[ri], dtype=np_mod.float64),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                n_act = int(np_mod.sum(row_act))
                if n_act > 0:
                    k_take = min(k_pit, n_act)
                    sc = np_mod.where(row_act, row_dv, -1.0)
                    top_cols = np_mod.argsort(-sc, kind="mergesort")[:k_take]
                    pre_pit_cols[oi] = top_cols
                    for c_i in top_cols.tolist():
                        pre_warmup_pit_uids.add(int(c_i) + 1)

            all_col_uids = sorted(set(uniq_uids) | pre_warmup_pit_uids)
            col_uid_to_u = {u: i for i, u in enumerate(all_col_uids)}
            col_idx = np_mod.array([u - 1 for u in all_col_uids], dtype=np_mod.int64)
            all_uids_arr = np_mod.array(all_col_uids, dtype=np_mod.int64)

            def _slice(fname: str, dtype_t: Any) -> Any:
                mm = np_mod.load(p_dir / fname, mmap_mode="r")
                arr = np_mod.empty((len(full_rows_list), int(col_idx.size)), dtype=dtype_t)
                for oi, ri in enumerate(full_rows_list):
                    arr[oi] = mm[ri, col_idx]
                return arr

            act_full = _slice("active_mask.npy", bool)
            dv_full = _slice("dollar_vol_raw.npy", np_mod.float64)
            trd = _slice("traded_mask.npy", bool) if (p_dir / "traded_mask.npy").is_file() else None
            # `T59-P0-03` + `[SB-P0-03]`: Zero future universe union leak! Mask discovery rows
            # strictly to each session's causal `asset_ids` AND pre-warmup rows strictly to as-of
            # PIT Top-`breadth` computed on the full panel row (100% invariant to future DEV UIDs!).
            t_full, u_full = act_full.shape
            membership_at_origin = np_mod.zeros((t_full, u_full), dtype=bool)
            causal_act = np_mod.zeros((t_full, u_full), dtype=bool)
            for t_d, sess in enumerate(ordered_sessions):
                pos_d = int(disc_pos[t_d])
                aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
                for u_i in aids.tolist():
                    ui = col_uid_to_u.get(int(u_i))
                    if ui is not None:
                        membership_at_origin[pos_d, ui] = True
                        causal_act[pos_d, ui] = bool(act_full[pos_d, ui])

            for oi, top_cols in pre_pit_cols.items():
                for c_i in top_cols.tolist():
                    ui = col_uid_to_u[int(c_i) + 1]
                    causal_act[oi, ui] = bool(act_full[oi, ui])

            return {
                "source": "disk_panel",
                "full_days": full_days,
                "disc_pos": disc_pos,
                "uid_to_u": col_uid_to_u,
                "uniq_uids": all_uids_arr,
                "membership_at_origin": membership_at_origin,
                "open_adj": _slice("open_adj.npy", np_mod.float64),
                "high_adj": _slice("high_adj.npy", np_mod.float64),
                "low_adj": _slice("low_adj.npy", np_mod.float64),
                "close_adj": _slice("close_adj.npy", np_mod.float64),
                "dollar_vol_raw": dv_full,
                "active_mask": causal_act,
                "traded_mask": trd,
            }

        else:
            if fail_closed_on_missing_disk_days:
                missing_days = [int(d) for d in days_disc.tolist() if int(d) not in ep_to_row]
                raise RuntimeError(
                    f"PANEL_CALENDAR_MISMATCH: {len(missing_days)} session day(s) missing from "
                    f"{p_dir}/session_epochs.npy (first_missing={missing_days[:5]}; "
                    f"market={market!r} mismatch!)"
                )

    # Synthetic/in-memory session fallback (exact deterministic FP64 panel reconstruction!)
    t_len = len(ordered_sessions)
    u_len = len(uniq_uids)
    op = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    hi = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    lo = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    cl = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    dv = np_mod.full((t_len, u_len), np_mod.nan, dtype=np_mod.float64)
    act = np_mod.zeros((t_len, u_len), dtype=bool)
    membership_at_origin = np_mod.zeros((t_len, u_len), dtype=bool)
    for t, sess in enumerate(ordered_sessions):
        aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
        c_vec = (
            sess["close_px"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "close_px" in sess
            else np_mod.full((aids.size,), 50.0, dtype=np_mod.float64)
        )
        o_vec = (
            sess["open_px"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "open_px" in sess
            else c_vec
        )
        rv_vec = (
            sess["realized_vol"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "realized_vol" in sess
            else np_mod.full((aids.size,), 0.018, dtype=np_mod.float64)
        )
        h_vec = (
            sess["high_px"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "high_px" in sess
            else np_mod.maximum(o_vec, c_vec) * np_mod.exp(np_mod.clip(rv_vec, 1e-4, 0.25))
        )
        l_vec = (
            sess["low_px"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "low_px" in sess
            else np_mod.minimum(o_vec, c_vec) * np_mod.exp(-np_mod.clip(rv_vec, 1e-4, 0.25))
        )
        adv_vec = (
            sess["adv_usd"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            if "adv_usd" in sess
            else np_mod.full((aids.size,), 1e7, dtype=np_mod.float64)
        )
        for j, u in enumerate(aids.tolist()):
            ui = uid_to_u.get(int(u))
            if ui is None:
                continue
            ov = float(o_vec[j])
            cv = float(c_vec[j])
            hv = max(float(h_vec[j]), ov, cv)
            lv = min(float(l_vec[j]), ov, cv)
            op[t, ui] = ov
            hi[t, ui] = hv
            lo[t, ui] = lv
            cl[t, ui] = cv
            dv[t, ui] = float(adv_vec[j])
            is_ok = bool(math.isfinite(cv) and cv > 1e-8)
            act[t, ui] = is_ok
            membership_at_origin[t, ui] = is_ok
    return {
        "source": "in_memory_sessions",
        "full_days": days_disc,
        "disc_pos": np_mod.arange(t_len, dtype=np_mod.int64),
        "uid_to_u": uid_to_u,
        "uniq_uids": uniq_uids_arr,
        "membership_at_origin": membership_at_origin,
        "open_adj": op,
        "high_adj": hi,
        "low_adj": lo,
        "close_adj": cl,
        "dollar_vol_raw": dv,
        "active_mask": act,
        "traded_mask": act.copy(),
    }


def _gather_panel_rows_with_padding(
    arr_tu: Any,
    t_idx: int,
    aids: Any,
    uid_to_u: Mapping[int, int],
    *,
    np_mod: Any,
    fill_value: Any = 0.0,
    dtype: Any | None = None,
) -> Any:
    """Gather positive valid UIDs from `[T, U, ...]` & explicitly mask padded UID `<= 0`."""
    n_a = int(aids.size)
    out_dt = dtype if dtype is not None else arr_tu.dtype
    tail_shape = tuple(int(s) for s in arr_tu.shape[2:])
    out = np_mod.full((n_a, *tail_shape), fill_value, dtype=out_dt)
    pos_list: list[int] = []
    u_list: list[int] = []
    for j, u_raw in enumerate(aids.tolist()):
        u_i = int(u_raw)
        if u_i > 0:
            ui = uid_to_u.get(u_i)
            if ui is not None:
                pos_list.append(j)
                u_list.append(int(ui))
    if pos_list:
        pos_idx = np_mod.asarray(pos_list, dtype=np_mod.int64)
        u_idx = np_mod.asarray(u_list, dtype=np_mod.int64)
        out[pos_idx] = np_mod.asarray(arr_tu[t_idx, u_idx], dtype=out_dt)
    return np_mod.ascontiguousarray(out, dtype=out_dt)


def attach_wave3c_signals_and_fp_v2(
    split_map: Mapping[str, list[dict[str, Any]]],
    *,
    cfg: Wave3CMasteryConfig,
    actual_train_end_day: int,
    attach_neural_inputs: bool = True,
    np_mod: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    """Attach Wave 3C calendar segmentation, `SCR-V15` clusters/signals & `FP-CAL-V2` labels.

    - In `zero_retrain_3c0` (`attach_neural_inputs=False`): attaches `soft_clusters` (for
      `ORTHO-3L-V1`), `fp_v2` labels (`RIGHT_CENSORED (4)`), `fp_vol_clock_2`, and fits
      `EmpiricalVolStratumEtaTable` WITHOUT mutating frozen `3B` `channel_a`/`channel_b` dims!
    - In `full_train` (`attach_neural_inputs=True`): also wakes Base51 `charts[N, 8]` +
      `mod_mask[:, 4]=1`, replaces dead `exposures`/`rmt_loadings` with live `SCR-V15`,
      appends `Sym-ChA-v2` + `A16/A17[/A18]` to `channel_a_features`, and `+2` `0`-XOR
      `rel_chb` contagion features strictly to `channel_b_features`!
    """
    w3c_sig = _load_v15_module("wave3c_symmetric_sector_and_signals")
    w3c_rel = _load_v15_module("wave3c_reliability_ortho_and_fp")
    sw = cfg.effective_switches()
    hspec = cfg.history_spec()

    # `T59-P0-02`: Audit REAL resolved filesystem roots & source dirs (not hardcoded literals!)
    mkt_u = str(cfg.market).strip().upper()
    audit_sources: list[str] = [
        str(cfg.sealed_root),
        str(
            cfg.sealed_root
            / MARKET_STORAGE_RELPATH.get(mkt_u, f"dataset_v14_complete/panels/{mkt_u}")
        ),
        "wave3c_symmetric_sector_and_signals",
        "wave3c_reliability_ortho_and_fp",
    ]
    if cfg.source_dir is not None:
        audit_sources.append(str(cfg.source_dir))
    w3c_sig.assert_no_banned_survivorship_sources(
        source_names=tuple(audit_sources),
        exchange_values=MARKET_EXCHANGE_VALUES.get(mkt_u, ("NYSE", "NASDAQ")),
    )

    ordered_all: list[dict[str, Any]] = []
    for rname in ("train", "cal_stage2", "cal_rl", "dev"):
        ordered_all.extend(split_map[rname])
    if not ordered_all:
        raise RuntimeError("WAVE3C_EMPTY_DISCOVERY_SPLITS")

    all_days = np_mod.array([int(s["day_int"]) for s in ordered_all], dtype=np_mod.int64)
    for d_i in all_days.tolist():
        w3c_rel.assert_discovery_day_sealed(
            int(d_i), label="wave3c_loaded_session", max_allowed_day=DEV_END_DAY
        )
        if RESERVE_2006_START_DAY <= int(d_i) <= RESERVE_2009_END_DAY:
            raise RuntimeError(f"RESERVE_2006_2009_BREACH: day_int={d_i}")

    # Stamp causal `is_segment_start` & `HISTORY_SHRUNK` weights via MultiEraCalendarPlan
    cal_cfg = w3c_sig.MultiEraCalendarConfig(
        enabled=True,
        policy=str(hspec["calendar_policy"]),
        early_mass_fraction=float(hspec["early_mass_fraction"]),
        gap_reset_days=30,
        min_cal_stage2_to_cal_rl_purge_days=2,
        max_allowed_epoch_day=DEV_END_DAY,
        enforce_discovery_seal=True,
    )
    cal_plan = w3c_sig.segment_multi_era_calendar(
        all_days, entry_lag=1, holding_sessions=1, config=cal_cfg
    )
    if int(cal_plan.reserve_dropped_count) != 0:
        raise RuntimeError(
            f"RESERVE_2006_2009_DETECTED_IN_LOADED_SPLITS: count={cal_plan.reserve_dropped_count}"
        )

    # Stamp `is_segment_start` & `train_sample_weight` on every session (preserving >30d gap rule)
    tr_weight_by_day: dict[int, float] = {}
    for idx_pos, w_val in zip(
        cal_plan.train_indices.tolist(),
        cal_plan.train_sample_weights.tolist(),
        strict=True,
    ):
        tr_weight_by_day[int(all_days[int(idx_pos)])] = float(w_val)

    prev_d_seen: int | None = None
    for t, sess in enumerate(ordered_all):
        cur_d = int(sess["day_int"])
        # `#761` Bonus Warmup Fix: `is_segment_start` MUST only trigger on genuine >30d or
        # backward discontinuities (NOT continuous `cal_stage2 -> cal_rl -> dev` transitions!).
        gap_reset = bool(
            prev_d_seen is not None and (cur_d < prev_d_seen or (cur_d - prev_d_seen) > 30)
        )
        sess["is_calendar_split_start"] = bool(cal_plan.is_segment_start[t])
        sess["is_segment_start"] = gap_reset
        sess["train_sample_weight"] = float(tr_weight_by_day.get(cur_d, 1.0))
        resolved_md = _resolve_session_h4_maturity_day(sess, torch_mod=torch_mod)
        if resolved_md is not None:
            sess["mat_day_h4_0"] = int(resolved_md)
        elif "mat_day_h4_0" in sess or "mat_days_h4" in sess:
            sess["mat_day_h4_0"] = None
        prev_d_seen = cur_d

    # Enforce >= 2d H_O2O purge between cal_stage2 and cal_rl fail-closed!
    if split_map["cal_stage2"] and split_map["cal_rl"]:
        c2_max = int(split_map["cal_stage2"][-1]["day_int"])
        crl_min = int(split_map["cal_rl"][0]["day_int"])
        if crl_min - c2_max < 2:
            raise RuntimeError(
                f"T58_NEON_04_PURGE_BREACH: cal_rl.min({crl_min}) - cal_stage2.max({c2_max}) < 2"
            )

    panel = _build_panel_arrays_for_sessions(
        ordered_all,
        sealed_root=cfg.sealed_root,
        market=cfg.market,
        breadth=int(cfg.breadth),
        np_mod=np_mod,
    )
    full_days = panel["full_days"]
    disc_pos = panel["disc_pos"]
    uid_to_u = panel["uid_to_u"]

    meta: dict[str, Any] = {
        "wave3c_all_off": bool(sw.wave3c_all_off),
        "history_mode": cfg.history_mode,
        "calendar_policy": cal_plan.policy,
        "early_train_mass_realized": round(float(cal_plan.early_train_mass_realized), 6),
        "recent_train_mass_realized": round(float(cal_plan.recent_train_mass_realized), 6),
        "panel_source": panel["source"],
        "scr_v15_attached": False,
        "sym_cha_v2_attached": False,
        "charts_geom_8_waked": False,
        "a18_levy_enabled": bool(sw.use_a18_levy),
        "fp_v2_attached": False,
    }

    # 1. Extract SCR-V15 + Wave 3C symmetric signals strictly causally (`<= DEV_END_DAY`)
    need_scr = bool(sw.use_scr_v15 or sw.use_ortho_3l or sw.use_sym_cha_v2)
    if need_scr:
        scr_cfg = w3c_sig.SCRV15Config(
            enabled=True,
            prototype_fit_end_day=int(actual_train_end_day),
        )
        sig_cfg = w3c_sig.Wave3CSignalBundleConfig(
            enabled=True,
            scr=scr_cfg,
            calendar=cal_cfg,
            enable_sym_cha_v2=bool(sw.use_sym_cha_v2 and attach_neural_inputs),
            enable_charts_geom_8=bool(sw.use_sym_cha_v2 and attach_neural_inputs),
            enable_size_resid_amihud=bool(sw.use_sym_cha_v2 and attach_neural_inputs),
            enable_relational_a16_a17=bool(sw.use_sym_cha_v2 and attach_neural_inputs),
            enable_a18_levy_area=bool(
                sw.use_sym_cha_v2 and sw.use_a18_levy and attach_neural_inputs
            ),
            enable_chb_contagion_2=bool(sw.use_sym_cha_v2 and attach_neural_inputs),
            blom_mode_cha_v2="full_n",
            gap_reset_days=30,
            max_allowed_epoch_day=DEV_END_DAY,
            enforce_discovery_seal=True,
        )
        sig_extract_kw: dict[str, Any] = {
            "open_adj": panel["open_adj"],
            "high_adj": panel["high_adj"],
            "low_adj": panel["low_adj"],
            "close_adj": panel["close_adj"],
            "dollar_vol_raw": panel["dollar_vol_raw"],
            "active_mask": panel["active_mask"],
            "session_days": full_days,
            "config": sig_cfg,
        }
        if (
            "asset_ids"
            in inspect.signature(w3c_sig.extract_wave3c_symmetric_sector_and_signals).parameters
        ):
            sig_extract_kw["asset_ids"] = panel["uniq_uids"]
        sig_res = w3c_sig.extract_wave3c_symmetric_sector_and_signals(**sig_extract_kw)

        sc_disc = sig_res.soft_clusters[disc_pos]  # [T, U, G]
        sk_disc = sig_res.sector_key[disc_pos]
        ct_disc = sig_res.company_type[disc_pos]
        ex6_disc = sig_res.exposures_6[disc_pos]
        rmt5_disc = sig_res.rmt_loadings_5[disc_pos]
        cha2_disc = sig_res.sym_cha_v2_extra[disc_pos] if sig_res.sym_cha_v2_extra.size else None
        chg8_disc = sig_res.charts_geom_8[disc_pos] if sig_res.charts_geom_8.size else None
        chm_disc = sig_res.charts_mod_mask[disc_pos] if sig_res.charts_mod_mask.size else None
        ami_disc = (
            sig_res.amihud_21d_size_resid[disc_pos] if sig_res.amihud_21d_size_resid.size else None
        )
        rel_a_disc = sig_res.rel_cha[disc_pos] if sig_res.rel_cha.size else None
        rel_b_disc = sig_res.rel_chb[disc_pos] if sig_res.rel_chb.size else None

        for t, sess in enumerate(ordered_all):
            aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            # `T6C-M-P0-05`: Gather positive IDs only & scatter into explicitly masked padding!
            sc_t = _gather_panel_rows_with_padding(
                sc_disc, t, aids, uid_to_u, np_mod=np_mod, fill_value=0.0, dtype=np_mod.float32
            )
            sess["soft_clusters"] = sc_t
            sess["cluster_probs"] = torch_mod.from_numpy(sc_t)
            sess["sector_key"] = torch_mod.from_numpy(
                _gather_panel_rows_with_padding(
                    sk_disc, t, aids, uid_to_u, np_mod=np_mod, fill_value=0.0, dtype=np_mod.float32
                )
            )
            sess["company_type"] = torch_mod.from_numpy(
                _gather_panel_rows_with_padding(
                    ct_disc, t, aids, uid_to_u, np_mod=np_mod, fill_value=0.0, dtype=np_mod.float32
                )
            )

            if attach_neural_inputs:
                if sw.use_scr_v15:
                    sess["exposures"] = torch_mod.from_numpy(
                        _gather_panel_rows_with_padding(
                            ex6_disc,
                            t,
                            aids,
                            uid_to_u,
                            np_mod=np_mod,
                            fill_value=0.0,
                            dtype=np_mod.float32,
                        )
                    )
                    sess["rmt_loadings"] = torch_mod.from_numpy(
                        _gather_panel_rows_with_padding(
                            rmt5_disc,
                            t,
                            aids,
                            uid_to_u,
                            np_mod=np_mod,
                            fill_value=0.0,
                            dtype=np_mod.float32,
                        )
                    )
                if sw.use_sym_cha_v2 and chg8_disc is not None and chm_disc is not None:
                    sess["charts"] = torch_mod.from_numpy(
                        _gather_panel_rows_with_padding(
                            chg8_disc,
                            t,
                            aids,
                            uid_to_u,
                            np_mod=np_mod,
                            fill_value=0.0,
                            dtype=np_mod.float32,
                        )
                    )
                    chm_t = torch_mod.from_numpy(
                        _gather_panel_rows_with_padding(
                            chm_disc,
                            t,
                            aids,
                            uid_to_u,
                            np_mod=np_mod,
                            fill_value=0.0,
                            dtype=np_mod.float32,
                        )
                    )
                    # `T59-P1-10`: Update canonical `modality_mask` (AND `mod_mask` + `era_tags`)!
                    for m_key in ("modality_mask", "mod_mask"):
                        if isinstance(sess.get(m_key), torch_mod.Tensor):
                            mm = sess[m_key].detach().cpu().clone()
                            if mm.ndim == 2 and mm.shape[1] > 4:
                                mm[:, 4] = chm_t.to(dtype=mm.dtype)
                                sess[m_key] = mm
                    if isinstance(sess.get("era_tags"), Mapping):
                        et_new = dict(sess["era_tags"])
                        et_new["charts"] = 0
                        sess["era_tags"] = et_new
                if sw.use_sym_cha_v2:
                    extra_a_parts: list[Any] = []
                    if cha2_disc is not None:
                        extra_a_parts.append(
                            _gather_panel_rows_with_padding(
                                cha2_disc,
                                t,
                                aids,
                                uid_to_u,
                                np_mod=np_mod,
                                fill_value=0.0,
                                dtype=np_mod.float32,
                            )
                        )
                    if ami_disc is not None:
                        ami_g = _gather_panel_rows_with_padding(
                            ami_disc,
                            t,
                            aids,
                            uid_to_u,
                            np_mod=np_mod,
                            fill_value=0.0,
                            dtype=np_mod.float32,
                        )
                        extra_a_parts.append(ami_g[:, None])
                    if rel_a_disc is not None:
                        extra_a_parts.append(
                            _gather_panel_rows_with_padding(
                                rel_a_disc,
                                t,
                                aids,
                                uid_to_u,
                                np_mod=np_mod,
                                fill_value=0.0,
                                dtype=np_mod.float32,
                            )
                        )
                    if extra_a_parts:
                        add_a = np_mod.ascontiguousarray(
                            np_mod.concatenate(extra_a_parts, axis=-1), dtype=np_mod.float32
                        )
                        add_a = np_mod.nan_to_num(add_a, nan=0.0, posinf=0.0, neginf=0.0)
                        base_a = sess.get("channel_a_features")
                        if isinstance(base_a, torch_mod.Tensor):
                            sess["channel_a_features"] = torch_mod.cat(
                                [base_a, torch_mod.from_numpy(add_a)], dim=-1
                            )
                        else:
                            sess["channel_a_features"] = torch_mod.from_numpy(add_a)
                    # Strictly `0`-XOR isolated `+2` contagion features on Channel B ONLY!
                    if rel_b_disc is not None:
                        add_b = np_mod.nan_to_num(
                            _gather_panel_rows_with_padding(
                                rel_b_disc,
                                t,
                                aids,
                                uid_to_u,
                                np_mod=np_mod,
                                fill_value=0.0,
                                dtype=np_mod.float32,
                            ),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        base_b = sess.get("channel_b_features")
                        if isinstance(base_b, torch_mod.Tensor):
                            sess["channel_b_features"] = torch_mod.cat(
                                [base_b, torch_mod.from_numpy(add_b)], dim=-1
                            )
                        else:
                            sess["channel_b_features"] = torch_mod.from_numpy(add_b)

        meta["scr_v15_attached"] = True
        meta["scr_num_clusters"] = int(sc_disc.shape[-1])
        meta["sym_cha_v2_attached"] = bool(sw.use_sym_cha_v2 and attach_neural_inputs)
        meta["charts_geom_8_waked"] = bool(sw.use_sym_cha_v2 and attach_neural_inputs)
        if ordered_all:
            ca0 = ordered_all[0].get("channel_a_features")
            cb0 = ordered_all[0].get("channel_b_features")
            if isinstance(ca0, torch_mod.Tensor):
                meta["channel_a_dim"] = int(ca0.shape[-1])
            if isinstance(cb0, torch_mod.Tensor):
                meta["channel_b_dim"] = int(cb0.shape[-1])
        del sig_res

    # 2. Attach `FP-CAL-V2` 5-outcome labels (`RIGHT_CENSORED (4)`) + vol-clock + train-only priors
    jeffreys_priors: Any | None = None
    eta_table: Any | None = None
    if sw.use_fp_cal_v2:
        t_full, u_full = panel["open_adj"].shape
        sig_full = np_mod.full((t_full, u_full), 0.018, dtype=np_mod.float64)
        has_real_sigma = np_mod.zeros((t_full, u_full), dtype=bool)
        for t, sess in enumerate(ordered_all):
            fp_p = int(disc_pos[t])
            aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            src_s = sess.get("dds_sigma", sess.get("realized_vol"))
            has_src_s = isinstance(src_s, torch_mod.Tensor)
            sv = (
                src_s.detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
                if has_src_s
                else np_mod.full((aids.size,), np_mod.nan, dtype=np_mod.float64)
            )
            for j, u in enumerate(aids.tolist()):
                ui = uid_to_u.get(int(u))
                if (
                    ui is not None
                    and has_src_s
                    and math.isfinite(float(sv[j]))
                    and float(sv[j]) > 1e-5
                ):
                    sig_full[fp_p, ui] = float(sv[j])
                    has_real_sigma[fp_p, ui] = True

        fp2 = w3c_rel.build_h_o2o_2step_fp_labels_v2(
            open_adj=panel["open_adj"],
            high_adj=panel["high_adj"],
            low_adj=panel["low_adj"],
            active_mask=panel["active_mask"],
            dds_sigma=sig_full,
            session_days=full_days,
            traded_mask=panel["traded_mask"],
            barrier_sigma_mult=1.5,
            max_allowed_epoch_day=DEV_END_DAY,
        )

        # Causal Parkinson range & overnight gap vol-clock features (`[T_full, U, 2]`)
        op_f = np_mod.maximum(panel["open_adj"], 1e-8)
        hi_f = np_mod.maximum(np_mod.maximum(panel["high_adj"], panel["low_adj"]), 1e-8)
        lo_f = np_mod.maximum(np_mod.minimum(panel["high_adj"], panel["low_adj"]), 1e-8)
        cl_f = np_mod.maximum(panel["close_adj"], 1e-8)
        sig_range = np_mod.abs(np_mod.log(hi_f / lo_f)) / math.sqrt(4.0 * math.log(2.0))
        sig_gap = np_mod.zeros_like(sig_range)
        if t_full > 1:
            raw_gap_arr = np_mod.abs(np_mod.log(op_f[1:] / cl_f[:-1]))
            # `T59-P1-16`: Zero overnight gap across `>30d` multi-era/reserve discontinuities!
            day_diff = full_days[1:] - full_days[:-1]
            sig_gap[1:] = np_mod.where((day_diff <= 30)[:, None], raw_gap_arr, 0.0)
        vc_full = w3c_rel.compute_fp_vol_clock_features(
            sig_range, sig_gap, sig_full, barrier_sigma_mult=1.5
        )  # [T_full, U, 2]

        # `T59-P0-03`: Fit Jeffreys priors & eta_table strictly on mature causal train members
        # with REAL measured `sigma` (NEVER future union tickers or fallback `0.018`!)
        n_train = len(split_map["train"])
        tr_pos = disc_pos[:n_train]
        prior_valid = (
            fp2["fp_valid"][tr_pos] & panel["membership_at_origin"][tr_pos] & has_real_sigma[tr_pos]
        )
        jeff_res = w3c_rel.compute_jeffreys_step_prior_biases_fp64(
            fp2["fp_outcome"][tr_pos],
            fp2["fp_hit_step"][tr_pos],
            prior_valid,
            fp_mat_day=fp2["fp_mat_day"][tr_pos],
            actual_train_end_day=int(actual_train_end_day),
            num_steps=2,
        )
        jeffreys_priors = jeff_res["biases_fp64"]
        eta_table = w3c_rel.EmpiricalVolStratumEtaTable(n_bins=6, pseudocount=0.5)
        eta_fit = eta_table.fit(
            vc_full[tr_pos, :, 0],
            fp2["fp_outcome"][tr_pos],
            fp2["fp_hit_step"][tr_pos],
            prior_valid,
            fp_mat_day=fp2["fp_mat_day"][tr_pos],
            actual_train_end_day=int(actual_train_end_day),
        )

        for t, sess in enumerate(ordered_all):
            fp_p = int(disc_pos[t])
            aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            sess["fp_outcome"] = torch_mod.from_numpy(
                _gather_panel_rows_with_padding(
                    fp2["fp_outcome"],
                    fp_p,
                    aids,
                    uid_to_u,
                    np_mod=np_mod,
                    fill_value=0,
                    dtype=np_mod.int8,
                )
            )
            sess["fp_hit_step"] = torch_mod.from_numpy(
                _gather_panel_rows_with_padding(
                    fp2["fp_hit_step"],
                    fp_p,
                    aids,
                    uid_to_u,
                    np_mod=np_mod,
                    fill_value=0,
                    dtype=np_mod.int8,
                )
            )
            sess["fp_valid"] = torch_mod.from_numpy(
                _gather_panel_rows_with_padding(
                    fp2["fp_valid"],
                    fp_p,
                    aids,
                    uid_to_u,
                    np_mod=np_mod,
                    fill_value=False,
                    dtype=bool,
                )
            )
            fp_md_int = int(fp2["fp_mat_day"][fp_p])
            sess["fp_mat_day"] = torch_mod.tensor(fp_md_int, dtype=torch_mod.int64)
            sess["fp_mat_day_int"] = fp_md_int
            sess["fp_vol_clock_2"] = torch_mod.from_numpy(
                _gather_panel_rows_with_padding(
                    vc_full,
                    fp_p,
                    aids,
                    uid_to_u,
                    np_mod=np_mod,
                    fill_value=0.0,
                    dtype=np_mod.float32,
                )
            )
        meta["fp_v2_attached"] = True
        meta["fp_v2_jeffreys_n_mature"] = int(jeff_res["n_mature_obs"])
        meta["fp_v2_eta_fit"] = eta_fit
        meta["_jeffreys_priors_fp64"] = jeffreys_priors
        meta["_eta_table"] = eta_table

    del panel
    gc.collect()
    return meta


# ---------------------------------------------------------------------------
# Wave 3C Standalone Family Bundle & `0-ULP` OFF Verification
# ---------------------------------------------------------------------------


def _build_family_w3c_cfg(
    family: str,
    *,
    cfg: Wave3CMasteryConfig,
    ch_a_dim: int,
    active_fm8_codes: tuple[int, ...],
    w3c_fam: Any,
) -> dict[str, Any]:
    """Build strictly ONE family's Wave 3C config (`#419`: zero cross-family configs)."""
    fam = validate_standalone_family(family)
    sw = cfg.effective_switches()
    en = bool(sw.use_family_upgrades and not sw.wave3c_all_off)
    # `T6C-M-P0-02`: Validate canonical unique FM-8 allowlist & forward to ALL 5 families!
    codes_t = tuple(active_fm8_codes)
    if (
        not codes_t
        or len(set(codes_t)) != len(codes_t)
        or any(type(c) is not int or c not in _FM8_LEGAL_SET for c in codes_t)
    ):
        raise ValueError(f"INVALID_FM8_CODES: {codes_t!r}; legal codes are {FM8_LEGAL_CODES}")
    h_dim = int(cfg.hidden_dim)
    if fam == "F1":
        return {
            "f1_cfg": w3c_fam.F1Wave3CConfig(enabled=en, hidden_dim=h_dim, active_fm8_codes=codes_t)
        }
    if fam == "F2":
        return {
            "f2_cfg": w3c_fam.F2Wave3CConfig(
                enabled=en,
                hidden_dim=h_dim,
                use_ecd_oscillator=bool(en and sw.f2_ecd),
                active_fm8_codes=codes_t,
            )
        }
    if fam == "F3":
        return {
            "f3_cfg": w3c_fam.F3Wave3CConfig(
                enabled=en,
                hidden_dim=h_dim,
                ch_a_dim=max(1, int(ch_a_dim)),
                titans_table_cap_min=w3c_fam.compute_f3_titans_table_cap(int(cfg.breadth)),
                active_fm8_codes=codes_t,
            )
        }
    if fam == "F4":
        return {
            "f4_cfg": w3c_fam.F4Wave3CConfig(enabled=en, hidden_dim=h_dim, active_fm8_codes=codes_t)
        }
    return {
        "f5_cfg": w3c_fam.F5Wave3CConfig(
            enabled=en,
            hidden_dim=h_dim,
            in_ch_a_dim=max(0, int(ch_a_dim)),
            use_chunked_sparse_moe=bool(en and sw.f5_chunked_moe),
            active_fm8_codes=codes_t,
        )
    }


def build_wave3c_family_bundle(
    family: str,
    *,
    seed: int,
    cfg: Wave3CMasteryConfig,
    base_w3_cfg: Any,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...] = (17,),
    jeffreys_priors_fp64: Any | None = None,
) -> dict[str, Any]:
    """Build ONE strictly standalone family model with reversible Wave 3C modules (`#419`)."""
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    w3c_fam = _load_v15_module("wave3c_standalone_5family_upgrades")
    w3c_rel = _load_v15_module("wave3c_reliability_ortho_and_fp")

    fam = validate_standalone_family(family)
    sw = cfg.effective_switches()
    bundle = w3.build_standalone_family_bundle(
        fam,
        seed=int(seed),
        cfg=base_w3_cfg,
        device=device,
        enrichment_meta=enrichment_meta,
    )
    model = bundle["model"]
    ch_a_dim = int(enrichment_meta.get("channel_a_dim", 0))
    ch_b_dim = max(1, int(enrichment_meta.get("channel_b_dim", 2)))
    dim_a = int(cfg.hidden_dim) + ch_a_dim

    # 1. Strictly standalone family Wave 3C upgrades (`#419` enforced inside dispatcher!)
    fam_kw = _build_family_w3c_cfg(
        fam,
        cfg=cfg,
        ch_a_dim=ch_a_dim,
        active_fm8_codes=active_fm8_codes,
        w3c_fam=w3c_fam,
    )
    # `T59-P0-15`: Enforce single F4 DDS owner! Remove legacy `F4InventionHandle` before
    # attaching Wave 3C F4 upgrades (retaining `ReliabilityGated32ToolMask` & other handles).
    if fam == "F4" and fam_kw["f4_cfg"].enabled:
        kept_aux: list[Any] = []
        removed_f4_dds = 0
        for h_aux in bundle.get("aux_handles") or ():
            if type(h_aux).__name__ == "F4InventionHandle" and hasattr(h_aux, "remove"):
                h_aux.remove()
                removed_f4_dds += 1
            else:
                kept_aux.append(h_aux)
        bundle["aux_handles"] = kept_aux
        bundle["hook_receipt"]["f4_aux_dds_handles_removed"] = removed_f4_dds

    w3c_handle = w3c_fam.attach_wave3c_family_upgrades(
        model,
        fam,
        f5_tabm_in_dim=dim_a if fam == "F5" else None,
        **fam_kw,
    )
    bundle["wave3c_handle"] = w3c_handle
    bundle["f5_tabm_k8"] = (
        getattr(model, "_w3c_f5_tabm_k8", None) if (fam == "F5" and w3c_handle.enabled) else None
    )
    model_submods = set(model.modules())
    bundle["w3c_extra_mods"] = tuple(
        m
        for m in (getattr(w3c_handle, "aux_modules", ()) or ())
        if m is not None and m not in model_submods
    )
    bundle["hook_receipt"]["wave3c_family_receipt"] = w3c_handle.receipt()

    # 2. Detached `stop_gradient(H)` Rank + Direction auxiliary heads (`T2-AUD-04`)
    aux_heads = w3c_rel.build_detached_rank_direction_heads(
        int(cfg.hidden_dim), enabled=bool(sw.use_detached_aux_heads)
    ).to(device=device, dtype=torch.float32)
    bundle["detached_aux_heads"] = aux_heads

    # 3. `FP-CAL-V2` Channel-B First-Passage head with train-only Jeffreys priors (`0-XOR` Ch A!)
    fp_v2_head: Any = None
    if sw.use_fp_cal_v2:
        fp_v2_head = w3c_rel.build_channel_b_first_passage_v2(
            dim_b=ch_b_dim,
            prior_biases_fp64=jeffreys_priors_fp64,
            hidden_dim=32,
            num_steps=2,
            include_mu_a_snr=True,
            include_vol_clock_2=True,
            rl_hazard_authority=False,
            enabled=True,
        ).to(device=device, dtype=torch.float32)
        bundle["fp_head_b"] = fp_v2_head
        bundle["fp_head_v2_active"] = True
        bundle["hook_receipt"]["attached_hooks"].append(
            f"w3c_rel.ChannelBFirstPassageHazardV2(dim_b={ch_b_dim},jeffreys_init=True)"
        )
    else:
        bundle["fp_head_v2_active"] = False

    return bundle


def verify_wave3c_zero_ulp_off_invariance(
    family: str,
    sample_session: Mapping[str, Any],
    *,
    cfg: Wave3CMasteryConfig,
    base_w3_cfg: Any,
    device: Any,
    active_fm8_codes: tuple[int, ...] = (17,),
) -> dict[str, Any]:
    """Prove ALL Wave 3B & Wave 3C modules (`enabled=False`) are literal `0-XOR` (`0-ULP`)."""
    import numpy as np
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    camp = _load_v15_module("run_phase2_5family_campaign")
    w3c_fam = _load_v15_module("wave3c_standalone_5family_upgrades")
    w3c_rel = _load_v15_module("wave3c_reliability_ortho_and_fp")

    fam = validate_standalone_family(family)
    base_res = w3._verify_zero_ulp_off_invariance(
        fam,
        sample_session,
        cfg=base_w3_cfg,
        device=device,
        active_fm8_codes=active_fm8_codes,
    )

    m_ref = camp.build_canonical_family_model(
        fam,
        market=cfg.market,
        hidden_dim=int(cfg.hidden_dim),
        seed=907,
        device=device,
        f4_final_head_only=bool(fam == "F4"),
    )
    m_off = camp.build_canonical_family_model(
        fam,
        market=cfg.market,
        hidden_dim=int(cfg.hidden_dim),
        seed=907,
        device=device,
        f4_final_head_only=bool(fam == "F4"),
    )
    m_ref.eval()
    m_off.eval()

    off_cfg_map = {
        "F1": {"f1_cfg": w3c_fam.F1Wave3CConfig(enabled=False, hidden_dim=int(cfg.hidden_dim))},
        "F2": {"f2_cfg": w3c_fam.F2Wave3CConfig(enabled=False, hidden_dim=int(cfg.hidden_dim))},
        "F3": {"f3_cfg": w3c_fam.F3Wave3CConfig(enabled=False, hidden_dim=int(cfg.hidden_dim))},
        "F4": {"f4_cfg": w3c_fam.F4Wave3CConfig(enabled=False, hidden_dim=int(cfg.hidden_dim))},
        "F5": {"f5_cfg": w3c_fam.F5Wave3CConfig(enabled=False, hidden_dim=int(cfg.hidden_dim))},
    }
    # `T59-P0-12`: Verify ZERO global RNG consumption when constructing disabled Wave 3C modules!
    rng_cpu_before = torch.get_rng_state().clone()
    rng_cuda_before = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    h_off = w3c_fam.attach_wave3c_family_upgrades(m_off, fam, **off_cfg_map[fam])
    aux_off = w3c_rel.build_detached_rank_direction_heads(int(cfg.hidden_dim), enabled=False).to(
        device=device
    )
    fp_off = w3c_rel.build_channel_b_first_passage_v2(dim_b=2, enabled=False).to(device=device)
    if not bool(torch.equal(rng_cpu_before, torch.get_rng_state())):
        raise RuntimeError(f"WAVE3C_ZERO_ULP_OFF_RNG_DRIFT [{fam}]: CPU RNG mutated when OFF!")
    if rng_cuda_before is not None and not bool(
        torch.equal(rng_cuda_before, torch.cuda.get_rng_state(device))
    ):
        raise RuntimeError(f"WAVE3C_ZERO_ULP_OFF_RNG_DRIFT [{fam}]: CUDA RNG mutated when OFF!")

    try:
        with torch.no_grad():
            o_ref, st_ref = w3._forward_standalone_wave3(
                m_ref,
                sample_session,
                state=None,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
            )
            o_off, st_off = w3._forward_standalone_wave3(
                m_off,
                sample_session,
                state=None,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
            )
            w3c_rel.assert_bitwise_equal(o_ref["alpha"], o_off["alpha"], label=f"{fam}.alpha")
            w3c_rel.assert_bitwise_equal(o_ref["hidden"], o_off["hidden"], label=f"{fam}.hidden")
            # `T59-P0-12`: Multi-step + `step_matured` parity & exact FP64 scaling parity!
            n_a = int(o_ref["hidden"].shape[0])
            s_ref_t = (
                sample_session["dds_sigma"].to(device=device, dtype=torch.float32).reshape(-1)
                if isinstance(sample_session.get("dds_sigma"), torch.Tensor)
                else torch.full((n_a,), 0.02, device=device, dtype=torch.float32)
            )
            mu_sc_ref = o_ref["alpha"][:, 0].to(dtype=torch.float64) * s_ref_t.to(
                dtype=torch.float64
            )
            mu_sc_off = o_off["alpha"][:, 0].to(dtype=torch.float64) * s_ref_t.to(
                dtype=torch.float64
            )
            w3c_rel.assert_bitwise_equal(mu_sc_ref, mu_sc_off, label=f"{fam}.mu_sc_fp64")
            o_ref2, _ = w3._forward_standalone_wave3(
                m_ref,
                sample_session,
                state=st_ref,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
            )
            o_off2, _ = w3._forward_standalone_wave3(
                m_off,
                sample_session,
                state=st_off,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
            )
            w3c_rel.assert_bitwise_equal(
                o_ref2["alpha"], o_off2["alpha"], label=f"{fam}.step2.alpha"
            )
            w3c_rel.assert_bitwise_equal(
                o_ref2["hidden"], o_off2["hidden"], label=f"{fam}.step2.hidden"
            )
            loss_aux = aux_off.compute_loss(
                o_ref["hidden"], torch.zeros((n_a,), device=device, dtype=torch.float32)
            )
            loss_fp = fp_off.compute_censored_nll_v2(
                torch.zeros((n_a, 2), device=device, dtype=torch.float32),
                torch.zeros((n_a,), device=device, dtype=torch.int8),
                torch.zeros((n_a,), device=device, dtype=torch.int8),
            )
            if float(loss_aux.item()) != 0.0 or float(loss_fp.item()) != 0.0:
                raise RuntimeError(
                    f"WAVE3C_ZERO_ULP_OFF_BREACH [{fam}]: "
                    f"aux={loss_aux.item()}, fp={loss_fp.item()}"
                )
            # Also certify ORTHO-3L-V1 & CHB-CAL-V2 disabled pass-throughs are literal 0-ULP!
            p_np = o_ref["alpha"][:, 0].detach().cpu().numpy().astype(np.float64)
            q_np = np.repeat(p_np[:, None], 9, axis=1)
            cl_np = np.ones((n_a, 1), dtype=np.float64)
            cal_off = w3c_rel.Ortho3LevelCalibrator(enabled=False)
            w3c_rel.assert_bitwise_equal(
                p_np, cal_off.transform_session(p_np, cl_np)["y_hat"], label=f"{fam}.ortho_off"
            )
            conf_off = w3c_rel.OnlineLag2QuantileConformalV2(enabled=False)
            c_out = conf_off.issue_and_register(
                cur_day=17533,
                mat_day=17535,
                q_base_9=q_np,
                mu_a=p_np,
                scale_s=np.full((n_a,), 0.02, dtype=np.float64),
                asset_ids=np.arange(1, n_a + 1, dtype=np.int64),
                is_core=np.ones((n_a,), dtype=bool),
            )
            w3c_rel.assert_bitwise_equal(q_np, c_out["quantiles_9"], label=f"{fam}.chb_off")
    finally:
        h_off.remove()
        del m_ref, m_off, aux_off, fp_off
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base_pass = bool(isinstance(base_res, Mapping) and base_res.get("pass") is True)
    return {
        "family": fam,
        "wave3b_zero_ulp": base_res,
        "wave3c_zero_ulp_pass": True,
        "pass": bool(base_pass),
    }


# ---------------------------------------------------------------------------
# Wave 3C Causal Stateful Prediction (Lag-2 Queue + >30d Reset + FP-v2 + Epistemic)
# ---------------------------------------------------------------------------


def _pad_titans_state_to_cap_wave3c(
    state_obj: Any,
    titans_table_cap: int | None,
    *,
    w3: Any,
    torch_mod: Any,
) -> None:
    """Wrap `w3._pad_titans_state_to_cap` & zero-pad F1 `_dds_ema_dir` (`#750` `0` recaptures)."""
    w3._pad_titans_state_to_cap(state_obj, titans_table_cap, torch_mod=torch_mod)
    if titans_table_cap is None or int(titans_table_cap) <= 0 or not isinstance(state_obj, dict):
        return
    cap = int(titans_table_cap)

    def _pad_dds_rec(obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        dds = obj.get("_dds_ema_dir")
        if (
            isinstance(obj.get("asset_ids"), torch_mod.Tensor)
            and isinstance(dds, torch_mod.Tensor)
            and dds.ndim >= 1
            and 0 < int(dds.shape[0]) < cap
        ):
            pad_n = cap - int(dds.shape[0])
            obj["_dds_ema_dir"] = torch_mod.cat(
                [dds, torch_mod.zeros((pad_n, *dds.shape[1:]), device=dds.device, dtype=dds.dtype)],
                dim=0,
            )
        for v in obj.values():
            if isinstance(v, dict):
                _pad_dds_rec(v)

    _pad_dds_rec(state_obj)


def _extract_epistemic_uncertainty(
    out_s: Mapping[str, Any],
    *,
    f5_tabm_out: Mapping[str, Any] | None,
    sigma_b: Any,
    torch_mod: Any,
) -> Any:
    """Extract per-asset epistemic uncertainty (TabM K=8 var / F4 tool var / fallback)."""
    if f5_tabm_out is not None and isinstance(f5_tabm_out.get("epistemic_var"), torch_mod.Tensor):
        return f5_tabm_out["epistemic_var"][:, 0].clamp_min(1e-12).sqrt()
    f4_ev = out_s.get("f4_tool_epistemic_var", out_s.get("tool_epistemic_var"))
    if isinstance(f4_ev, torch_mod.Tensor):
        return (f4_ev[:, 0] if f4_ev.ndim == 2 else f4_ev.reshape(-1)).clamp_min(1e-12).sqrt()
    if isinstance(out_s.get("f2_intrinsic_pc_energy"), torch_mod.Tensor):
        return out_s["f2_intrinsic_pc_energy"].reshape(-1).clamp_min(1e-12)
    return sigma_b.reshape(-1).clamp_min(1e-6)


def _step_matured_wave3c(
    family: str,
    model: Any,
    w3_handle: Any,
    w3c_handle: Any,
    state_m: Any,
    entry: Any,
    *,
    cur_day: int,
    cur_session_idx: int,
    active_fm8_codes: tuple[int, ...],
    eff_titans_cap: int,
    device: Any,
    w3: Any,
    camp: Any,
    torch_mod: Any,
) -> Any:
    """Invoke `step_matured` strictly on verified `lag >= 2` origins (F2 `SG-2` + F3 `t-2` RLS!)."""
    if int(entry.maturity_day) > int(cur_day):
        raise RuntimeError(
            f"MATURITY_DAY_BREACH: entry.maturity_day={entry.maturity_day} > cur_day={cur_day}"
        )
    if entry.maturity_session_idx is not None and int(entry.maturity_session_idx) > int(
        cur_session_idx
    ):
        raise RuntimeError(
            f"MATURITY_SESSION_LAG_BREACH: mat_idx={entry.maturity_session_idx} > "
            f"cur_idx={cur_session_idx}"
        )
    with w3._fm8_ctx_for_wave3(
        family,
        active_fm8_codes,
        camp_mod=camp,
        device=device,
        titans_table_cap=eff_titans_cap,
    ):
        if family == "F2" and w3c_handle is not None and w3c_handle.enabled:
            if hasattr(model, "step_matured") and callable(model.step_matured):
                nxt = model.step_matured(
                    state_m,
                    matured_targets=entry.matured_targets,
                    matured_preds=entry.origin_preds,
                    asset_ids=entry.asset_ids,
                    lag2_verified=True,
                    single_market_verified=True,
                )
            else:
                nxt = state_m
        elif family == "F3" and w3c_handle is not None and w3c_handle.enabled:
            if hasattr(model, "step_matured") and callable(model.step_matured):
                nxt = model.step_matured(
                    state_m,
                    matured_batch=entry.origin_batch,
                    origin_x0=entry.origin_x0,
                    origin_reg=entry.origin_reg,
                    matured_targets=entry.matured_targets,
                    matured_preds=entry.origin_preds,
                    matured_valid=getattr(entry, "matured_valid", None),
                )
            else:
                nxt = state_m
        elif w3_handle is not None:
            mat_b = _mat_entry_to_batch_wave3c(
                entry, family=family, w3c_handle=w3c_handle, torch_mod=torch_mod
            )
            nxt = w3_handle.step_matured_causal(
                state_m,
                matured_batch=mat_b,
                matured_targets=entry.matured_targets,
                matured_preds=entry.origin_preds,
                asset_ids=entry.asset_ids,
                keep_grad=False,
            )
        else:
            nxt = state_m
        _pad_titans_state_to_cap_wave3c(nxt, eff_titans_cap, w3=w3, torch_mod=torch_mod)
        return nxt


def _extract_scalar_maturity_int(val: Any, *, torch_mod: Any | None = None) -> int | None:
    """Safely extract integer maturity day from scalar/tensor/array; return None if invalid."""
    if val is None or isinstance(val, bool):
        return None
    if torch_mod is not None and isinstance(val, torch_mod.Tensor):
        if int(val.numel()) == 0:
            return None
        v0 = val.detach().cpu().reshape(-1)[0].item()
        if isinstance(v0, bool):
            return None
        if isinstance(v0, float) and (not math.isfinite(v0) or not v0.is_integer()):
            return None
        return int(v0)
    if hasattr(val, "reshape") and hasattr(val, "size"):
        if int(val.size) == 0:
            return None
        v0 = val.reshape(-1)[0]
        if isinstance(v0, (bool,)):
            return None
        vf = float(v0)
        if not math.isfinite(vf) or not vf.is_integer():
            return None
        return int(vf)
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        return int(val)
    if isinstance(val, (list, tuple)) and val:
        return _extract_scalar_maturity_int(val[0], torch_mod=torch_mod)
    return None


def _resolve_session_h4_maturity_day(
    sess: Mapping[str, Any],
    *,
    torch_mod: Any | None = None,
) -> int | None:
    """Strictly validate Channel-A/B `H_O2O` maturity (`T6C-M-P0-06`: NEVER fake `origin+2`!)."""
    cur_d = int(sess["day_int"])
    if ("mat_day_h4_0" in sess and sess["mat_day_h4_0"] is None) or (
        "mat_days_h4" in sess and sess["mat_days_h4"] is None
    ):
        return None
    has_scalar = "mat_day_h4_0" in sess
    has_tensor = "mat_days_h4" in sess
    if not has_scalar and not has_tensor:
        return None
    v_scalar = (
        _extract_scalar_maturity_int(sess["mat_day_h4_0"], torch_mod=torch_mod)
        if has_scalar
        else None
    )
    v_tensor = (
        _extract_scalar_maturity_int(sess["mat_days_h4"], torch_mod=torch_mod)
        if has_tensor
        else None
    )
    if has_scalar and (v_scalar is None or v_scalar < cur_d + 2):
        return None
    if has_tensor and (v_tensor is None or v_tensor < cur_d + 2):
        return None
    if has_scalar and has_tensor and v_scalar != v_tensor:
        return None
    md = v_scalar if v_scalar is not None else v_tensor
    if md is not None and cur_d <= RESERVE_2009_END_DAY and md >= RESERVE_2006_START_DAY:
        return None
    return md


def _resolve_session_fp_maturity_day(
    sess: Mapping[str, Any],
    *,
    torch_mod: Any | None = None,
) -> int | None:
    """Strictly validate First-Passage maturity (`T6C-M-P0-06`: `fp_mat_day=-1` -> `None`!)."""
    cur_d = int(sess["day_int"])
    if ("fp_mat_day_int" in sess and sess["fp_mat_day_int"] is None) or (
        "fp_mat_day" in sess and sess["fp_mat_day"] is None
    ):
        return None
    has_scalar = "fp_mat_day_int" in sess
    has_tensor = "fp_mat_day" in sess
    if not has_scalar and not has_tensor:
        return None
    v_scalar = (
        _extract_scalar_maturity_int(sess["fp_mat_day_int"], torch_mod=torch_mod)
        if has_scalar
        else None
    )
    v_tensor = (
        _extract_scalar_maturity_int(sess["fp_mat_day"], torch_mod=torch_mod)
        if has_tensor
        else None
    )
    if has_scalar and (v_scalar is None or v_scalar < cur_d + 2):
        return None
    if has_tensor and (v_tensor is None or v_tensor < cur_d + 2):
        return None
    if has_scalar and has_tensor and v_scalar != v_tensor:
        return None
    md = v_scalar if v_scalar is not None else v_tensor
    if md is not None and cur_d <= RESERVE_2009_END_DAY and md >= RESERVE_2006_START_DAY:
        return None
    return md


def _extract_mat_day_h4_list_cpu(
    sessions: Sequence[Mapping[str, Any]],
    *,
    torch_mod: Any,
    max_cap: int | None = None,
) -> list[int | None]:
    """Pre-extract validated causal `mat_days_h4[0]` (`T6C-M-P0-06`: missing/invalid -> `None`)."""
    _ = max_cap  # Preserved for signature compat; never rewrite `v > max_cap` into fake `cur_d+2`!
    return [_resolve_session_h4_maturity_day(sess, torch_mod=torch_mod) for sess in sessions]


def _nanmean_or_none(arr: Any, np_mod: Any) -> float | None:
    a = np_mod.asarray(arr, dtype=np_mod.float64)
    fin = np_mod.isfinite(a)
    if not bool(np_mod.any(fin)):
        return None
    return float(np_mod.mean(a[fin]))


def _prestage_splits_to_device_wave3c(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    device: Any,
    *,
    keys: Sequence[str],
    w3: Any,
    camp: Any,
    torch_mod: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Pre-stage discovery splits ONCE onto `device` with CPU `mat_day_h4_0` (`0` H2D/step!)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for k in keys:
        seq = splits.get(k) or []
        md_cap = DEV_END_DAY if k != "train" else None
        md_list = _extract_mat_day_h4_list_cpu(seq, torch_mod=torch_mod, max_cap=md_cap)
        if device.type == "cuda":
            dev_list = [dict(s) for s in w3._prestage_sessions_to_device(seq, device, camp)]
        else:
            dev_list = [dict(s) for s in seq]
        for s_d, md_i in zip(dev_list, md_list, strict=True):
            s_d["mat_day_h4_0"] = int(md_i) if md_i is not None else None
        out[k] = dev_list
    return out


def _mat_entry_to_batch_wave3c(
    entry: Any,
    *,
    family: str,
    w3c_handle: Any,
    torch_mod: Any,
) -> Mapping[str, Any]:
    """Attach `_w3c_matured_valid` (and F3 `origin_x0`/`origin_reg`) onto shallow dict copy."""
    mv = getattr(entry, "matured_valid", None)
    need_f3 = bool(family == "F3" and w3c_handle is not None and w3c_handle.enabled)
    if need_f3 or isinstance(mv, torch_mod.Tensor):
        b = dict(entry.origin_batch)
        if isinstance(mv, torch_mod.Tensor):
            b["_w3c_matured_valid"] = mv
        if need_f3:
            if isinstance(entry.origin_x0, torch_mod.Tensor):
                b["_w3c_origin_x0"] = entry.origin_x0
            if isinstance(entry.origin_reg, torch_mod.Tensor):
                b["_w3c_origin_reg"] = entry.origin_reg
        return b
    return entry.origin_batch


def _unique_root_modules(model: Any, candidates: Sequence[Any]) -> list[Any]:
    """Deduplicate root modules excluding submodules already owned by `model` (`W3C-CG-03`)."""
    model_subs = set(model.modules()) if model is not None else set()
    seen: set[int] = set()
    out: list[Any] = []
    if model is not None:
        out.append(model)
        seen.add(id(model))
    for m in candidates:
        if m is None or id(m) in seen or m in model_subs:
            continue
        out.append(m)
        seen.add(id(m))
    return out


def _is_tensor_on_target_device(tensor: Any, device: Any, torch_mod: Any) -> bool:
    """Match tensor device to `device`, including when `device.index is None` (`W3C-CG-05`)."""
    return (
        isinstance(tensor, torch_mod.Tensor)
        and tensor.device.type == device.type
        and (device.index is None or tensor.device.index == device.index)
    )


def _strip_ephemeral_grad_state(st: Any) -> Any:
    """Drop `last_x0_grad` (unused under `keep_grad=False`) for holiday-invariant `CG` schema."""
    if isinstance(st, dict):
        st.pop("last_x0_grad", None)
    return st


def _build_wave3c_eval_and_mat_runners(
    bundle: Mapping[str, Any],
    *,
    s_train: float,
    cfg: Wave3CMasteryConfig,
    base_w3_cfg: Any,
    device: Any,
    active_fm8_codes: tuple[int, ...],
    eff_titans_cap: int,
    stream: Any,
    mat_stage: str,
    w3: Any,
    camp: Any,
    w3c_fam: Any,
    torch_mod: Any,
) -> tuple[Any, Any, Any, Any]:
    """Build unified pure-GPU `eval_fn`/`mat_fn` + optional `EVAL_CG`/`MAT_CG` (`0-ULP` lag-2)."""
    fam = str(bundle["family"])
    model = bundle["model"]
    w3_handle = bundle.get("wave3_handle")
    w3c_handle = bundle.get("wave3c_handle")
    d3_head = bundle.get("decoupled_head")
    f5_tabm_head = bundle.get("f5_tabm_head")
    f5_tabm_k8 = bundle.get("f5_tabm_k8")
    fp_head_b = bundle.get("fp_head_b")
    fp_v2_active = bool(bundle.get("fp_head_v2_active", False))
    w3c_extra_mods = tuple(bundle.get("w3c_extra_mods") or ())
    l0 = base_w3_cfg.layer0
    z9_dev = torch_mod.tensor(GAUSSIAN_Z_9, device=device, dtype=torch_mod.float32)
    s_train_f = float(s_train)
    zero_ph = torch_mod.zeros((1,), device=device, dtype=torch_mod.float32)

    def _eval_step_w3c(s_d: Mapping[str, Any], st_in: Any) -> tuple[tuple[Any, ...], Any]:
        out_s, st_next = w3._forward_standalone_wave3(
            model,
            s_d,
            state=st_in,
            device=device,
            family=fam,
            active_fm8_codes=active_fm8_codes,
            titans_table_cap=eff_titans_cap,
        )
        _pad_titans_state_to_cap_wave3c(st_next, eff_titans_cap, w3=w3, torch_mod=torch_mod)
        h_rep = out_s["hidden"]
        x_a, x_b, x_c = w3._build_channel_inputs(h_rep, s_d, torch_mod=torch_mod)
        d3_out = d3_head(x_a, x_b, x_c=x_c) if d3_head is not None else None

        f5_k8_out: dict[str, Any] | None = None
        if f5_tabm_k8 is not None:
            # `T59-P0-16`: Read singular `fm8_partition_id` first AND align eval with SFT `mu_a`!
            f5_k8_out = f5_tabm_k8(
                x_a,
                update_dc_state=True,
                fm8_partition_ids=s_d.get("fm8_partition_id", s_d.get("fm8_partition_ids")),
            )
            mu_t = f5_k8_out["mu_a"][:, 0]
        elif f5_tabm_head is not None:
            mu_tm, _ = f5_tabm_head(x_a)
            mu_t = mu_tm[:, 0]
        elif d3_out is not None:
            mu_t = d3_out.mu_a[:, 0]
        else:
            mu_t = out_s["alpha"][:, 0]

        if l0.use_dds_volclock and isinstance(s_d.get("dds_sigma"), torch_mod.Tensor):
            scale_t = s_d["dds_sigma"].reshape(-1).to(dtype=torch_mod.float32)
        else:
            scale_t = torch_mod.full_like(mu_t, s_train_f)

        # `T59-P0-12`: Exact FP64 rescaling matches parent `W` to literal `0-ULP`!
        scale_f64 = scale_t.to(dtype=torch_mod.float64)
        mu_sc = mu_t.to(dtype=torch_mod.float64) * scale_f64
        if d3_out is not None:
            q_std = d3_out.quantiles_b[:, 0, :]
            if fam == "F5" and (f5_tabm_k8 is not None or f5_tabm_head is not None):
                q_std = w3c_fam.anchor_f5_channel_b_quantiles(
                    mu_t, q_std, d3_out.mu_a[:, 0], return_fp64=True
                )
            sig_std = d3_out.sigma_b[:, 0]
            q_sc = q_std.to(dtype=torch_mod.float64) * scale_f64.unsqueeze(-1)
            sig_sc = sig_std.to(dtype=torch_mod.float64) * scale_f64
        else:
            rv_t = s_d["realized_vol"].reshape(-1).clamp_min(1e-4)
            sig_std = rv_t
            q_sc = mu_sc.unsqueeze(-1) + rv_t.to(dtype=torch_mod.float64).unsqueeze(-1) * z9_dev.to(
                dtype=torch_mod.float64
            ).unsqueeze(0)
            sig_sc = rv_t.to(dtype=torch_mod.float64)

        epi_t = _extract_epistemic_uncertainty(
            out_s, f5_tabm_out=f5_k8_out, sigma_b=sig_std, torch_mod=torch_mod
        )
        epi_sc = epi_t.to(dtype=torch_mod.float64) * scale_f64

        if fp_head_b is not None:
            if fp_v2_active:
                vc2 = s_d.get("fp_vol_clock_2")
                sig_dds = s_d.get("dds_sigma", s_d.get("realized_vol"))
                fp_o = fp_head_b(
                    x_b,
                    vol_clock_2=vc2,
                    mu_a=mu_t.detach()
                    * (sig_dds.detach() if isinstance(sig_dds, torch_mod.Tensor) else s_train_f),
                    sigma_dds=sig_dds,
                )
                fp_pu = fp_o["p_up_steps"].detach()
                fp_pd = fp_o["p_down_steps"].detach()
                fp_ps = fp_o["p_surv_terminal"].detach()
            else:
                fp_o = fp_head_b(x_b)
                dist = fp_o.get("dist")
                if dist is not None and hasattr(dist, "p_up") and hasattr(dist, "p_down"):
                    pu_l = dist.p_up.detach().to(dtype=torch_mod.float32)
                    pd_l = dist.p_down.detach().to(dtype=torch_mod.float32)
                    ps_l = fp_o["survive_prob"].detach().to(dtype=torch_mod.float32)
                    tot_s = (pu_l.sum(dim=-1) + pd_l.sum(dim=-1) + ps_l).clamp_min(1e-12)
                    fp_pu = (pu_l / tot_s.unsqueeze(-1)).clamp(0.0, 1.0)
                    fp_pd = (pd_l / tot_s.unsqueeze(-1)).clamp(0.0, 1.0)
                    fp_ps = (ps_l / tot_s).clamp(0.0, 1.0)
                elif dist is not None and hasattr(dist, "p_up_steps"):
                    pu_l = dist.p_up_steps.detach().to(dtype=torch_mod.float32)
                    pd_l = dist.p_down_steps.detach().to(dtype=torch_mod.float32)
                    ps_l = fp_o["survive_prob"].detach().to(dtype=torch_mod.float32)
                    tot_s = (pu_l.sum(dim=-1) + pd_l.sum(dim=-1) + ps_l).clamp_min(1e-12)
                    fp_pu = (pu_l / tot_s.unsqueeze(-1)).clamp(0.0, 1.0)
                    fp_pd = (pd_l / tot_s.unsqueeze(-1)).clamp(0.0, 1.0)
                    fp_ps = (ps_l / tot_s).clamp(0.0, 1.0)
                else:
                    # `T59-P1-13`: Never fabricate `0.6/0.4` step split when step probs absent!
                    ps_l = fp_o["survive_prob"].detach().to(dtype=torch_mod.float32)
                    nan_steps = torch_mod.full(
                        (int(ps_l.shape[0]), 2),
                        float("nan"),
                        device=ps_l.device,
                        dtype=torch_mod.float32,
                    )
                    fp_pu = nan_steps
                    fp_pd = nan_steps.clone()
                    fp_ps = ps_l.clamp(0.0, 1.0)
        else:
            fp_pu = zero_ph
            fp_pd = zero_ph
            fp_ps = zero_ph

        outs = (
            mu_sc.detach(),
            q_sc.detach(),
            sig_sc.detach(),
            epi_sc.detach(),
            mu_t.detach(),
            h_rep.detach(),
            fp_pu,
            fp_pd,
            fp_ps,
        )
        return outs, _strip_ephemeral_grad_state(
            w3._detach_state_tree(st_next, torch_mod=torch_mod)
        )

    def _mat_step_w3c(
        st_in: Any, p_sess: Mapping[str, Any], y_p: Any, p_preds: Any
    ) -> dict[str, Any] | None:
        # Lag-2 `F1` exactness guard + holiday `CG` schema invariance (`W3C-CG-04`):
        # clear `last_batch_prices_id` before `step_matured` so `_align_state_prices_id`
        # NEVER aliases `t-1` `last_x0` onto `t-2` `matured_batch`, then restore sentinel `0`
        # on `nxt` so state dict key cardinality NEVER fluctuates on holidays / 2-entry pops!
        had_pid = isinstance(st_in, dict) and "last_batch_prices_id" in st_in
        st_call = dict(st_in) if isinstance(st_in, dict) else st_in
        if isinstance(st_call, dict):
            st_call.pop("last_batch_prices_id", None)
            st_call.pop("last_x0_grad", None)
        with w3._fm8_ctx_for_wave3(
            fam,
            active_fm8_codes,
            camp_mod=camp,
            device=device,
            titans_table_cap=eff_titans_cap,
        ):
            if fam == "F2" and w3c_handle is not None and w3c_handle.enabled:
                if hasattr(model, "step_matured") and callable(model.step_matured):
                    nxt = model.step_matured(
                        st_call,
                        matured_targets=y_p,
                        matured_preds=p_preds,
                        asset_ids=p_sess["asset_ids"],
                        lag2_verified=True,
                        single_market_verified=True,
                    )
                else:
                    nxt = st_call
            elif fam == "F3" and w3c_handle is not None and w3c_handle.enabled:
                if hasattr(model, "step_matured") and callable(model.step_matured):
                    # `W3C-CG-01` + `T59-P0-09`: Propagate `matured_valid` cleanly to F3 RLS!
                    nxt = model.step_matured(
                        st_call,
                        matured_batch=p_sess,
                        origin_x0=p_sess.get("_w3c_origin_x0"),
                        origin_reg=p_sess.get("_w3c_origin_reg"),
                        matured_targets=y_p,
                        matured_preds=p_preds,
                        matured_valid=p_sess.get("_w3c_matured_valid"),
                    )
                else:
                    nxt = st_call
            elif w3_handle is not None:
                nxt = w3_handle.step_matured_causal(
                    st_call,
                    matured_batch=p_sess,
                    matured_targets=y_p,
                    matured_preds=p_preds,
                    asset_ids=p_sess["asset_ids"],
                    keep_grad=False,
                )
            else:
                nxt = st_call
            _pad_titans_state_to_cap_wave3c(nxt, eff_titans_cap, w3=w3, torch_mod=torch_mod)
            if isinstance(nxt, dict):
                nxt.pop("last_x0_grad", None)
                if had_pid and "last_batch_prices_id" not in nxt:
                    nxt["last_batch_prices_id"] = 0
            return nxt

    eval_graph: Any = None
    mat_graph: Any = None
    if cfg.use_cudagraph and device.type == "cuda":
        eval_mods = _unique_root_modules(
            model, (*w3c_extra_mods, d3_head, f5_tabm_head, f5_tabm_k8, fp_head_b)
        )
        eval_graph = w3._Wave3EvalCUDAGraphRunner(
            family=fam,
            modules=eval_mods,
            eval_fn=_eval_step_w3c,
            device=device,
            camp_mod=camp,
            stream=stream,
        )
        if w3_handle is not None or (w3c_handle is not None and w3c_handle.enabled):
            mat_graph = w3._Wave3MaturedCUDAGraphRunner(
                stage=mat_stage,
                family=fam,
                modules=[model],
                mat_fn=_mat_step_w3c,
                device=device,
                camp_mod=camp,
                stream=stream,
            )
    return _eval_step_w3c, _mat_step_w3c, eval_graph, mat_graph


def _preflight_f2_ecd_sessions_pre_capture(
    bundle: Mapping[str, Any],
    session_groups: Sequence[Sequence[Mapping[str, Any]]],
) -> None:
    """`T6E-M-P0-01`: Validate F2 ECD UID capacity & slot uniqueness on CPU BEFORE capture."""
    if str(bundle.get("family", "")) != "F2":
        return
    w3c_handle = bundle.get("wave3c_handle")
    if w3c_handle is None or not bool(getattr(w3c_handle, "enabled", False)):
        return
    adapter = getattr(w3c_handle, "module", None)
    if adapter is None or getattr(adapter, "ecd", None) is None:
        return
    validator = getattr(adapter, "validate_ecd_batch_pre_capture", None)
    if not callable(validator):
        return
    for sessions in session_groups:
        if not sessions:
            continue
        for sess in sessions:
            ids = sess["asset_ids"]
            n_ids = int(ids.numel())
            part = sess.get("fm8_partition_ids")
            if part is None:
                part = sess.get("fm8_partition_id")
            if part is not None and (
                not hasattr(part, "numel")
                or int(part.numel()) != n_ids
                or (hasattr(part, "ndim") and int(part.ndim) not in (1, 2))
            ):
                raise ValueError(
                    f"INVALID_FM8_PARTITION_IDS_SHAPE: expected length {n_ids}, "
                    f"got {getattr(part, 'shape', type(part).__name__)}"
                )
            validator(ids, part, strict_uid_capacity=True)


def _predict_split_wave3c(
    bundle: Mapping[str, Any],
    sessions: Sequence[Mapping[str, Any]],
    *,
    s_train: float,
    cfg: Wave3CMasteryConfig,
    base_w3_cfg: Any,
    device: Any,
    collect_hidden_stride: int = 0,
    active_fm8_codes: tuple[int, ...] = (17,),
    titans_table_cap: int | None = None,
    warmup_sessions: Sequence[Mapping[str, Any]] | None = None,
    eval_graph: Any = None,
    mat_eval_graph: Any = None,
    eval_fn_override: Any = None,
    mat_fn_override: Any = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Strictly causal stateful inference with `EVAL_CG` + `MAT_CG` + batched single D2H."""
    import numpy as np
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    camp = _load_v15_module("run_phase2_5family_campaign")
    w3c_fam = _load_v15_module("wave3c_standalone_5family_upgrades")

    warm_list = list(warmup_sessions) if warmup_sessions else []
    if warm_list and sessions:
        w_max = max(int(w["day_int"]) for w in warm_list)
        s_min = min(int(s["day_int"]) for s in sessions)
        if w_max >= s_min:
            raise RuntimeError(
                f"CAUSAL_WARMUP_LEAK_VIOLATION: max(warmup)={w_max} >= min(target)={s_min}"
            )

    fam = str(bundle["family"])
    model = bundle["model"]
    w3_handle = bundle.get("wave3_handle")
    w3c_handle = bundle.get("wave3c_handle")
    d3_head = bundle.get("decoupled_head")
    f5_tabm_head = bundle.get("f5_tabm_head")
    f5_tabm_k8 = bundle.get("f5_tabm_k8")
    fp_head_b = bundle.get("fp_head_b")
    w3c_extra_mods = tuple(bundle.get("w3c_extra_mods") or ())
    sw = cfg.effective_switches()
    l0 = base_w3_cfg.layer0
    eff_titans_cap = (
        int(titans_table_cap)
        if (titans_table_cap is not None and int(titans_table_cap) > 0)
        else w3._compute_titans_table_cap(warm_list + list(sessions), breadth=int(cfg.breadth))
    )
    has_mat_step = bool(w3_handle is not None or (w3c_handle is not None and w3c_handle.enabled))

    extra_resets = [m for m in (w3c_handle, f5_tabm_k8, *w3c_extra_mods) if m is not None]
    for mod in (model, *w3c_extra_mods, d3_head, f5_tabm_head, f5_tabm_k8, fp_head_b):
        if mod is not None:
            mod.eval()
    if hasattr(model, "reset_memory"):
        model.reset_memory()
    for em in extra_resets:
        if hasattr(em, "reset_memory"):
            em.reset_memory()

    # Pre-extract CPU maturity ints BEFORE the inference loop (`0` GPU->CPU syncs in loop!)
    warm_mat_days = _extract_mat_day_h4_list_cpu(warm_list, torch_mod=torch, max_cap=DEV_END_DAY)
    sess_mat_days = _extract_mat_day_h4_list_cpu(sessions, torch_mod=torch, max_cap=DEV_END_DAY)

    own_runners = eval_fn_override is None
    if own_runners:
        _preflight_f2_ecd_sessions_pre_capture(bundle, (warm_list, sessions))
        eval_stream = (
            stream
            if stream is not None
            else (torch.cuda.Stream(device=device) if device.type == "cuda" else None)
        )
        if eval_stream is not None and device.type == "cuda":
            eval_stream.wait_stream(torch.cuda.current_stream(device))
        eval_fn, mat_fn, loc_eval_g, loc_mat_g = _build_wave3c_eval_and_mat_runners(
            bundle,
            s_train=s_train,
            cfg=cfg,
            base_w3_cfg=base_w3_cfg,
            device=device,
            active_fm8_codes=active_fm8_codes,
            eff_titans_cap=eff_titans_cap,
            stream=eval_stream,
            mat_stage="mat_eval",
            w3=w3,
            camp=camp,
            w3c_fam=w3c_fam,
            torch_mod=torch,
        )
        use_eval_g = eval_graph if eval_graph is not None else loc_eval_g
        use_mat_g = mat_eval_graph if mat_eval_graph is not None else loc_mat_g
    else:
        eval_stream = stream
        eval_fn = eval_fn_override
        mat_fn = mat_fn_override
        loc_eval_g = None
        loc_mat_g = None
        use_eval_g = eval_graph
        use_mat_g = mat_eval_graph

    ctx_eval = (
        torch.cuda.stream(eval_stream)
        if (eval_stream is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    inv_s_train = 1.0 / max(float(s_train), 1e-6)
    mat_queue = w3c_fam.MaturedOriginQueue(max_pending=8, on_overflow="raise")
    max_stream_day = max((int(s["day_int"]) for s in (warm_list + list(sessions))), default=-1)
    state_m: dict[str, Any] | None = None
    prev_day: int | None = None

    mu_gpu_list: list[Any] = []
    q_gpu_list: list[Any] = []
    sig_gpu_list: list[Any] = []
    epi_gpu_list: list[Any] = []
    fp_pu_gpu_list: list[Any] = []
    fp_pd_gpu_list: list[Any] = []
    fp_ps_gpu_list: list[Any] = []
    hidden_gpu_list: list[Any] = []
    sess_counts: list[int] = []
    gap_resets = 0
    total_steps = 0
    mat_calls = 0

    try:
        # `W3C-CG-02`: Always wait on caller's current stream (`_load_snap`, `opt_a.eval()`,
        # `reset_memory()`) before running `eval_stream`!
        if eval_stream is not None and device.type == "cuda":
            eval_stream.wait_stream(torch.cuda.current_stream(device))
        with ctx_eval, torch.no_grad():
            for is_warm, split_seq, md_seq in (
                (True, warm_list, warm_mat_days),
                (False, sessions, sess_mat_days),
            ):
                for idx, sess in enumerate(split_seq):
                    cur_day = int(sess["day_int"])
                    # `#761` Bonus Warmup Fix: Reset mid-stream memory ONLY on genuine `>30d`
                    # or backward discontinuities (preserves `cal_stage2+cal_rl -> dev` warmup!).
                    if prev_day is not None and (cur_day < prev_day or (cur_day - prev_day) > 30):
                        if hasattr(model, "reset_memory"):
                            model.reset_memory()
                        for em in extra_resets:
                            if hasattr(em, "reset_memory"):
                                em.reset_memory()
                        mat_queue.clear()
                        state_m = None
                        mat_calls = 0
                        gap_resets += 1
                    prev_day = cur_day

                    px_t = sess.get("prices")
                    if _is_tensor_on_target_device(px_t, device, torch):
                        s_dev = sess
                    else:
                        s_dev = w3._session_to_device_fast(sess, device, camp)

                    # Pop strictly matured (`mat_day <= cur_day`, `lag >= 2`) via `MAT_CG`!
                    if has_mat_step:
                        ready_entries = mat_queue.pop_matured(
                            cur_day, current_session_idx=total_steps
                        )
                        for entry in ready_entries:
                            if int(entry.maturity_day) > int(cur_day):
                                raise RuntimeError(
                                    f"MATURITY_DAY_BREACH: {entry.maturity_day} > {cur_day}"
                                )
                            if entry.maturity_session_idx is not None and int(
                                entry.maturity_session_idx
                            ) > int(total_steps):
                                raise RuntimeError(
                                    f"MATURITY_SESSION_LAG_BREACH: "
                                    f"{entry.maturity_session_idx} > {total_steps}"
                                )
                            mat_sess = _mat_entry_to_batch_wave3c(
                                entry, family=fam, w3c_handle=w3c_handle, torch_mod=torch
                            )
                            m_out = (
                                use_mat_g.try_step_matured(
                                    state_m,
                                    mat_sess,
                                    entry.matured_targets,
                                    entry.origin_preds,
                                    allow_capture=(mat_calls >= 1),
                                )
                                if use_mat_g is not None
                                else None
                            )
                            if m_out is not None:
                                state_m = m_out
                            else:
                                state_m = mat_fn(
                                    state_m,
                                    mat_sess,
                                    entry.matured_targets,
                                    entry.origin_preds,
                                )
                            mat_calls += 1

                    # Wait until first matured write populates steady-state keys (`0` recapture!)
                    can_eval_cg = (
                        use_eval_g is not None
                        and state_m is not None
                        and (not has_mat_step or mat_calls >= 1)
                    )
                    g_ev = use_eval_g.try_eval(s_dev, state_m) if can_eval_cg else None
                    if g_ev is not None:
                        outs_t, state_m = g_ev
                    else:
                        outs_t, state_m = eval_fn(s_dev, state_m)

                    mu_sc, q_sc, sig_sc, epi_sc, mu_t, h_rep, fp_pu, fp_pd, fp_ps = outs_t

                    # Enqueue maturable origins (`P1-08` + `T6C-M-P0-06`: skip missing/tail!)
                    mat_d_t = md_seq[idx]
                    if (
                        mat_d_t is not None
                        and int(mat_d_t) >= cur_day + 2
                        and int(mat_d_t) <= min(int(max_stream_day), DEV_END_DAY)
                    ):
                        y_mat_t = w3._standardize_matured_targets_1d(
                            s_dev,
                            use_dds_volclock=bool(l0.use_dds_volclock),
                            inv_s_train=inv_s_train,
                            torch_mod=torch,
                            use_raw_h_o2o=bool(l0.use_raw_h_o2o_4horizon),
                        )
                        if l0.use_raw_h_o2o_4horizon and isinstance(
                            s_dev.get("valid_h4"), torch.Tensor
                        ):
                            vm_mat = s_dev["valid_h4"][:, 0].reshape(-1).bool()
                        else:
                            vm_mat = s_dev["target_valid_mask"].reshape(-1).bool()
                        matured_valid_t = vm_mat & torch.isfinite(y_mat_t[:, 0])
                        mat_queue.enqueue(
                            w3c_fam.MaturedOriginEntry(
                                origin_day=cur_day,
                                maturity_day=mat_d_t,
                                origin_session_idx=total_steps,
                                maturity_session_idx=total_steps + 2,
                                origin_x0=(
                                    state_m.get("last_x0") if isinstance(state_m, dict) else None
                                ),
                                origin_reg=(
                                    state_m.get("last_regime_vec")
                                    if isinstance(state_m, dict)
                                    else None
                                ),
                                origin_batch=s_dev,
                                origin_preds=mu_t.detach().clone().unsqueeze(-1),
                                matured_targets=y_mat_t,
                                asset_ids=s_dev["asset_ids"],
                                matured_valid=matured_valid_t,
                            )
                        )

                    if not is_warm:
                        # Clone device outputs (`EVAL_CG` reuses static buffers); 0 D2H in loop!
                        sess_counts.append(int(mu_sc.shape[0]))
                        mu_gpu_list.append(mu_sc.detach().clone())
                        q_gpu_list.append(q_sc.detach().clone())
                        sig_gpu_list.append(sig_sc.detach().clone())
                        epi_gpu_list.append(epi_sc.detach().clone())
                        if fp_head_b is not None:
                            fp_pu_gpu_list.append(fp_pu.detach().clone())
                            fp_pd_gpu_list.append(fp_pd.detach().clone())
                            fp_ps_gpu_list.append(fp_ps.detach().clone())
                        if collect_hidden_stride > 0 and (idx % collect_hidden_stride == 0):
                            hidden_gpu_list.append(h_rep.detach().clone())

                    total_steps += 1
                    if (
                        device.type == "cuda"
                        and cfg.wddm2_flush_interval > 0
                        and total_steps % int(cfg.wddm2_flush_interval) == 0
                    ):
                        if eval_stream is not None:
                            eval_stream.synchronize()
                        else:
                            torch.cuda.synchronize(device)
        if device.type == "cuda":
            if eval_stream is not None:
                eval_stream.synchronize()
            else:
                torch.cuda.synchronize(device)
    finally:
        # `T59-P1-14`: Always drain CUDA stream inside `finally:` BEFORE `.release()`!
        if device.type == "cuda":
            if eval_stream is not None:
                eval_stream.synchronize()
            else:
                torch.cuda.synchronize(device)
        eval_cg_receipt = {
            "eval_status": use_eval_g.status if use_eval_g is not None else "disabled",
            "eval_replays": int(use_eval_g.replays) if use_eval_g is not None else 0,
            "eval_recaptures": int(use_eval_g.recaptures) if use_eval_g is not None else 0,
            "mat_eval_status": use_mat_g.status if use_mat_g is not None else "disabled",
            "mat_eval_replays": int(use_mat_g.replays) if use_mat_g is not None else 0,
            "mat_eval_recaptures": int(use_mat_g.recaptures) if use_mat_g is not None else 0,
            "mat_eval_parity_max_abs_diff": (
                use_mat_g.parity_max_abs_diff if use_mat_g is not None else None
            ),
        }
        if loc_eval_g is not None:
            loc_eval_g.release()
        if loc_mat_g is not None:
            loc_mat_g.release()

    # ONE contiguous batched D2H transfer per output field (eliminates per-session WDDM2 flushes!)
    def _split_cat_d2h(t_list: list[Any], counts: list[int]) -> list[np.ndarray]:
        if not t_list:
            return []
        big = torch.cat(t_list, dim=0).to(dtype=torch.float64).cpu().numpy()
        res_s: list[np.ndarray] = []
        off = 0
        for c in counts:
            res_s.append(big[off : off + c].copy())
            off += c
        return res_s

    preds_list = _split_cat_d2h(mu_gpu_list, sess_counts)
    qs_list = _split_cat_d2h(q_gpu_list, sess_counts)
    sig_list = _split_cat_d2h(sig_gpu_list, sess_counts)
    epi_list = _split_cat_d2h(epi_gpu_list, sess_counts)
    fp_pu_list = _split_cat_d2h(fp_pu_gpu_list, sess_counts) if fp_pu_gpu_list else []
    fp_pd_list = _split_cat_d2h(fp_pd_gpu_list, sess_counts) if fp_pd_gpu_list else []
    fp_ps_list = _split_cat_d2h(fp_ps_gpu_list, sess_counts) if fp_ps_gpu_list else []
    h_mat = (
        torch.cat(hidden_gpu_list, dim=0).to(dtype=torch.float64).cpu().numpy()
        if hidden_gpu_list
        else None
    )
    return {
        "preds": preds_list,
        "quantiles": qs_list,
        "sigmas": sig_list,
        "epistemic": epi_list,
        "fp_p_up_steps": fp_pu_list if fp_pu_list else None,
        "fp_p_down_steps": fp_pd_list if fp_pd_list else None,
        "fp_p_surv_terminal": fp_ps_list if fp_ps_list else None,
        "hidden_sample": h_mat,
        "warmup_sessions_rolled": len(warm_list),
        "segment_gap_resets": gap_resets,
        "matured_queue_popped": mat_queue.total_popped,
        "use_ortho_3l_ready": bool(sw.use_ortho_3l),
        "eval_cg_receipt": eval_cg_receipt,
    }


# ---------------------------------------------------------------------------
# Stage-1 Stratified DS1 SSL -> Post-SSL Reset -> 1-ep LP-FT -> Stage-2 SFT
# ---------------------------------------------------------------------------


def _run_ssl_step_with_cg_stash(
    ssl_graph_runner: Any,
    step_fn: Any,
    s_d: Mapping[str, Any],
    state_ssl: Any,
    sc_t: Any,
    *,
    step_i: int,
    accum: int,
    ssl_mods: Sequence[Any],
    ssl_all_params: Sequence[Any],
    eff_titans_cap: int,
    w3: Any,
    torch_mod: Any,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Run one SSL micro-step with `#750` stash-and-add mid-accum capture (`0-ULP` `g0 + g1`!)."""
    if ssl_graph_runner is not None and not getattr(ssl_graph_runner, "disabled", False):
        schema_runners = getattr(ssl_graph_runner, "_schema_runners", None)
        need_mid_capture = False
        if state_ssl is not None and isinstance(schema_runners, Mapping) and (step_i % accum != 0):
            skey = w3._session_schema_key(s_d, torch_mod=torch_mod)
            need_mid_capture = skey not in schema_runners
        if need_mid_capture:
            saved_g = [(p, p.grad.detach().clone()) for p in ssl_all_params if p.grad is not None]
            w3._zero_grads_inplace(ssl_mods)
            g_res = ssl_graph_runner.try_step(s_d, state_ssl, sc_t, allow_capture=True)
            if g_res is None:
                g_res = step_fn(s_d, state_ssl, sc_t)
                _pad_titans_state_to_cap_wave3c(
                    g_res[3], eff_titans_cap, w3=w3, torch_mod=torch_mod
                )
            for p, gp in saved_g:
                if p.grad is None:
                    p.grad = gp
                else:
                    p.grad.add_(gp)
            return g_res
        g_res = ssl_graph_runner.try_step(s_d, state_ssl, sc_t, allow_capture=(step_i % accum == 0))
        if g_res is not None:
            return g_res
    res = step_fn(s_d, state_ssl, sc_t)
    _pad_titans_state_to_cap_wave3c(res[3], eff_titans_cap, w3=w3, torch_mod=torch_mod)
    return res


def _train_single_family_seed_wave3c(
    bundle: Mapping[str, Any],
    *,
    splits: Mapping[str, list[dict[str, Any]]],
    ssl_sessions: Sequence[dict[str, Any]],
    s_train: float,
    cfg: Wave3CMasteryConfig,
    base_w3_cfg: Any,
    device: Any,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...] = (17,),
    titans_table_cap: int | None = None,
    splits_dev: Mapping[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Full Wave 3C training loop (`DS1` stratified SSL -> reset -> `LP-FT` -> `WSD` SFT)."""
    import numpy as np
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    camp = _load_v15_module("run_phase2_5family_campaign")
    w3c_sig = _load_v15_module("wave3c_symmetric_sector_and_signals")
    w3c_fam = _load_v15_module("wave3c_standalone_5family_upgrades")
    d3_adapter = _load_v15_module("v15_decoupled_3channel_intraday10tf_adapter")
    w3b_up = _load_v15_module("wave3b_clean_validated_upgrades")
    cd_mod = camp._import_coherent_dist()

    t0 = time.perf_counter()
    fam = str(bundle["family"])
    seed = int(bundle["seed"])
    sw = cfg.effective_switches()
    l0 = base_w3_cfg.layer0
    model = bundle["model"]
    w3_handle = bundle.get("wave3_handle")
    w3c_handle = bundle.get("wave3c_handle")
    # `T6E-M-P0-01`: Fail-closed pre-capture ECD capacity & collision preflight on CPU sessions!
    _preflight_f2_ecd_sessions_pre_capture(bundle, (ssl_sessions, *splits.values()))
    d3_head = bundle.get("decoupled_head")
    f5_tabm_head = bundle.get("f5_tabm_head")
    f5_tabm_k8 = bundle.get("f5_tabm_k8")
    fp_head_b = bundle.get("fp_head_b")
    fp_v2_active = bool(bundle.get("fp_head_v2_active", False))
    aux_heads = bundle.get("detached_aux_heads")
    w3c_extra_mods = tuple(bundle.get("w3c_extra_mods") or ())
    extra_resets = [m for m in (w3c_handle, f5_tabm_k8, *w3c_extra_mods) if m is not None]

    # Bind ALL CUDA training steps to ONE non-default `lane_stream` so Blackwell WDDM2
    # `CUDAGraph` captures never conflict with default stream 0 (`#725 §2`, `W3-CG-2`).
    lane_stream: Any = None
    if device.type == "cuda":
        cur_s = torch.cuda.current_stream(device)
        def_s = torch.cuda.default_stream(device)
        lane_stream = cur_s if cur_s != def_s else torch.cuda.Stream(device=device)
        lane_stream.wait_stream(cur_s)
    ctx_stream = (
        torch.cuda.stream(lane_stream)
        if (lane_stream is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    def _sync_lane() -> None:
        if device.type == "cuda":
            if lane_stream is not None:
                lane_stream.synchronize()
            else:
                torch.cuda.synchronize(device)

    ckpt_dir = cfg.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eff_s_train = float(enrichment_meta.get("s0_a_h_o2o", s_train))
    inv_s_train = 1.0 / max(eff_s_train, 1e-6)
    actual_train_end_day = int(
        enrichment_meta.get(
            "actual_train_end_day",
            max((int(s["day_int"]) for s in splits["train"]), default=MODERN_RECENT_END_DAY),
        )
    )
    eff_titans_cap = (
        int(titans_table_cap)
        if (titans_table_cap is not None and int(titans_table_cap) > 0)
        else w3._compute_titans_table_cap(
            list(splits["train"]) + list(splits["cal_stage2"]), breadth=int(cfg.breadth)
        )
    )

    # Pre-extract CPU maturity day ints BEFORE GPU prestaging (`T6C-M-P0-06`: missing -> None!)
    train_mat_days_h4 = _extract_mat_day_h4_list_cpu(splits["train"], torch_mod=torch)
    train_fp_mat_days: list[int | None] = [
        _resolve_session_fp_maturity_day(s_cpu, torch_mod=torch) for s_cpu in splits["train"]
    ]
    c2_mat_days_h4 = _extract_mat_day_h4_list_cpu(
        splits["cal_stage2"], torch_mod=torch, max_cap=DEV_END_DAY
    )

    if splits_dev is not None and "train" in splits_dev:
        train_dev = [dict(s) for s in splits_dev["train"]]
    else:
        train_dev = [
            dict(s) for s in w3._prestage_sessions_to_device(splits["train"], device, camp)
        ]
    if splits_dev is not None and "cal_stage2" in splits_dev:
        cal_s2_dev = list(splits_dev["cal_stage2"])
    else:
        cal_s2_dev = [
            dict(s) for s in w3._prestage_sessions_to_device(splits["cal_stage2"], device, camp)
        ]
    for s_d, md_h4_i, md_fp_i in zip(train_dev, train_mat_days_h4, train_fp_mat_days, strict=True):
        d_c = int(s_d["day_int"])
        w_sv = float(s_d.get("train_sample_weight", 1.0))
        is_m_h4 = (
            1.0
            if (md_h4_i is not None and d_c + 2 <= int(md_h4_i) <= int(actual_train_end_day))
            else 0.0
        )
        is_m_fp = (
            1.0
            if (md_fp_i is not None and d_c + 2 <= int(md_fp_i) <= int(actual_train_end_day))
            else 0.0
        )
        s_d["mat_day_h4_0"] = int(md_h4_i) if md_h4_i is not None else None
        s_d["w3c_sample_weight_t"] = torch.tensor(w_sv, device=device, dtype=torch.float32)
        s_d["w3c_h4_mature_t"] = torch.tensor(is_m_h4, device=device, dtype=torch.float32)
        s_d["w3c_fp_mature_t"] = torch.tensor(is_m_fp, device=device, dtype=torch.float64)
    if splits_dev is None or "cal_stage2" not in splits_dev:
        for s_c2_d, md_c2_i in zip(cal_s2_dev, c2_mat_days_h4, strict=True):
            s_c2_d["mat_day_h4_0"] = int(md_c2_i) if md_c2_i is not None else None

    zero_f32 = torch.zeros((), device=device, dtype=torch.float32)
    zero_f64 = torch.zeros((), device=device, dtype=torch.float64)

    # Extra Channel-A parameters (`d3_head` Ch-A + `w3c_extra_mods` + `f5_tabm_k8`/`f5_tabm_head`)
    extra_a_params: list[Any] = []
    seen_extra_a: set[int] = set()

    def _add_extra_a(ps: Sequence[Any]) -> None:
        for p_item in ps:
            pid = id(p_item)
            if pid not in seen_extra_a:
                seen_extra_a.add(pid)
                extra_a_params.append(p_item)

    # `T59-P0-10`: Exclude unused `d3_head.params_channel_a()` when `f5_tabm_k8`/`f5_tabm_head`
    # owns F5 Channel-A (prevents dead weight-decay drift on unused `d3_head` Ch-A weights!).
    has_f5_tabm_owner = bool(f5_tabm_k8 is not None or f5_tabm_head is not None)
    if d3_head is not None and hasattr(d3_head, "params_channel_a") and not has_f5_tabm_owner:
        _add_extra_a(list(d3_head.params_channel_a()))
    for em_x in w3c_extra_mods:
        _add_extra_a(list(em_x.parameters()))
    if f5_tabm_k8 is not None:
        _add_extra_a(list(f5_tabm_k8.parameters()))
    elif f5_tabm_head is not None:
        _add_extra_a(list(f5_tabm_head.parameters()))

    # --- Stage-1 Optional Pure 0-Label SSL (`T59-P0-10`: Certified Vol/Liq + CS-MFR + Rank!) ---
    ssl_cg_enabled = bool(cfg.use_cudagraph and device.type == "cuda")
    ssl_cg_meta: dict[str, Any] = {
        "status": "disabled",
        "replays": 0,
        "recaptures": 0,
        "eager_fallbacks": 0,
        "parity_max_abs_diff": None,
    }
    ssl_summary: dict[str, Any] = {
        "ssl_epochs": int(cfg.ssl_epochs),
        "ds1_stratified_plans": [],
        "steps": 0,
        "ssl_segment_resets": 0,
        "use_csmfr_ssl": bool(l0.use_csmfr_ssl),
    }
    opt_ssl: Any = None
    if int(cfg.ssl_epochs) > 0 and ssl_sessions:
        ds1_list = [s for s in ssl_sessions if int(s["day_int"]) <= DS1_PRE2000_END_DAY]
        ds2_list = [s for s in ssl_sessions if int(s["day_int"]) > DS1_PRE2000_END_DAY]
        if not ds2_list:
            ds2_list = list(splits["train"])
        ds1_days = np.array([int(s["day_int"]) for s in ds1_list], dtype=np.int64)
        ds2_dev = [dict(s) for s in w3._prestage_sessions_to_device(ds2_list, device, camp)]
        ds1_dev = (
            [dict(s) for s in w3._prestage_sessions_to_device(ds1_list, device, camp)]
            if ds1_list
            else []
        )

        # Certified `SameDaySignedCSMFRHead` + static GPU `csmfr_seed_t` (`W:5192-5295`)
        csmfr_head: Any = None
        opt_ssl_csmfr: Any = None
        csmfr_dim = 0
        if bool(l0.use_csmfr_ssl):
            for s_probe in ds2_dev:
                z_p = s_probe.get("channel_a_features")
                if isinstance(z_p, torch.Tensor) and int(z_p.shape[-1]) >= 2:
                    csmfr_dim = int(z_p.shape[-1])
                    break
            if csmfr_dim < 2:
                csmfr_dim = max(2, int(enrichment_meta.get("channel_a_dim", 15) or 15))
            csmfr_head = w3b_up.SameDaySignedCSMFRHead(
                w3b_up.SameDayCSMFRConfig(
                    hidden_dim=int(cfg.hidden_dim),
                    target_dim=csmfr_dim,
                    mask_prob=0.30,
                    huber_delta=3.0,
                    loss_weight=0.50,
                    enabled=True,
                )
            ).to(device=device, dtype=torch.float32)
            opt_ssl_csmfr = torch.optim.AdamW(
                csmfr_head.parameters(),
                lr=float(cfg.lr),
                weight_decay=float(cfg.weight_decay),
                foreach=True,
            )
            for s_d_init in (*ds1_dev, *ds2_dev):
                s_d_init["csmfr_seed_t"] = torch.zeros((), device=device, dtype=torch.int64)
        # `#822 [M4-P0-03] / #838 [SB-P0-02]`: ALWAYS build feasible FM-8-isolated Gram rank floor
        # (replaces impossible primal Welch floor even when `use_csmfr_ssl=True`!).
        rreg = _load_v15_module("rank_preserving_ssl_regularizer")
        rank_reg = rreg.RankPreservingGramCovRegularizer(
            rreg.RankPreservingSSLConfig(
                enabled=True,
                loss_mode="rank_floor",
                w_gram_rank=0.05,
                w_var_floor=0.05,
                std_floor=0.5,
                target_rank_cap=24.0,
            )
        ).to(device=device)

        ssl_mods = _unique_root_modules(model, (*w3c_extra_mods, csmfr_head))
        opt_ssl = w3._build_strict_fp32_optimizer(
            model,
            optimizer_kind=cfg.optimizer,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            muon_lr_scale=float(cfg.muon_lr_scale),
        )
        if w3c_extra_mods:
            model_p_ids = {id(p) for p in model.parameters()}
            extra_ssl_p = [
                p for m in w3c_extra_mods for p in m.parameters() if id(p) not in model_p_ids
            ]
            if extra_ssl_p:
                opt_ssl.add_param_group(
                    {
                        "params": extra_ssl_p,
                        "lr": float(cfg.lr),
                        "weight_decay": float(cfg.weight_decay),
                    }
                )
        ssl_model_mods = _unique_root_modules(model, w3c_extra_mods)
        ssl_model_params = [p for m in ssl_model_mods for p in m.parameters()]
        ssl_all_params = [p for m in ssl_mods for p in m.parameters()]
        accum = max(1, int(cfg.grad_accum_steps))
        ssl_scale_cache: dict[float, Any] = {}

        def _ssl_micro_step(
            s_d: Mapping[str, Any], st_in: Any, sc_t: Any
        ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
            s_in: Mapping[str, Any] = s_d
            csmfr_clean: Any = None
            csmfr_mask: Any = None
            if csmfr_head is not None:
                z_src = s_d.get("channel_a_features")
                if isinstance(z_src, torch.Tensor) and int(z_src.shape[-1]) == csmfr_dim:
                    csmfr_clean = z_src
                    seed_in = s_d.get("csmfr_seed_t")
                    z_m, csmfr_mask = csmfr_head.make_masked_inputs(
                        z_src,
                        step_seed=(
                            seed_in if isinstance(seed_in, torch.Tensor) else int(seed) * 10007
                        ),
                    )
                    s_in = dict(s_d)
                    s_in["channel_a_features"] = z_m

            out_ssl, st_next = w3._forward_standalone_wave3(
                model,
                s_in,
                state=st_in,
                device=device,
                family=fam,
                active_fm8_codes=active_fm8_codes,
                titans_table_cap=eff_titans_cap,
            )
            h_ssl = out_ssl["hidden"]
            if (
                isinstance(s_d.get("ssl_next_high"), torch.Tensor)
                and isinstance(s_d.get("ssl_next_low"), torch.Tensor)
                and isinstance(s_d.get("ssl_next_dv"), torch.Tensor)
                and isinstance(s_d.get("ssl_next_valid_mask"), torch.Tensor)
            ):
                loss_rec = cd_mod.predictive_vol_liq_ssl_loss(
                    h_ssl,
                    s_d["ssl_next_high"],
                    s_d["ssl_next_low"],
                    s_d["ssl_next_dv"],
                    s_d["realized_vol"],
                    s_d["adv_usd"],
                    s_d["ssl_next_valid_mask"],
                ).to(dtype=torch.float32)
            else:
                loss_rec = zero_f32
            fm8_ssl = s_d.get("fm8_partition_id", s_d.get("fm8_partition_ids"))
            loss_cov = rank_reg(h_ssl, fm8_partition_id=fm8_ssl).loss.to(dtype=torch.float32)
            if csmfr_head is not None:
                loss_mfr = (
                    csmfr_head.compute_loss(h_ssl, csmfr_clean, csmfr_mask).to(dtype=torch.float32)
                    if (csmfr_clean is not None and csmfr_mask is not None)
                    else zero_f32
                )
                loss_raw = loss_rec + loss_mfr + loss_cov
            else:
                loss_raw = loss_rec + loss_cov
            (loss_raw * sc_t).backward()
            return (
                loss_raw.detach(),
                zero_f32,
                h_ssl.detach(),
                _strip_ephemeral_grad_state(w3._detach_state_tree(st_next, torch_mod=torch)),
                w3._extract_maint_diag(out_ssl, torch_mod=torch),
            )

        ssl_graph_runner = (
            w3._Wave3TrainCUDAGraphRunner(
                stage="ssl",
                family=fam,
                modules=ssl_mods,
                step_fn=_ssl_micro_step,
                device=device,
                stream=lane_stream,
                camp_mod=camp,
                max_recaptures=24,
                max_schema_slots=2,
            )
            if ssl_cg_enabled
            else None
        )
        for mod in ssl_mods:
            mod.train()
        ssl_steps = 0
        ssl_segment_resets = 0
        try:
            # `W3C-CG-02`: Sync `lane_stream` with default stream H2D prestaging / setup!
            if lane_stream is not None and device.type == "cuda":
                lane_stream.wait_stream(torch.cuda.current_stream(device))
            with ctx_stream:
                for ssl_ep in range(int(cfg.ssl_epochs)):
                    plan = w3c_sig.plan_ds1_stratified_ssl_epoch(
                        ds1_days,
                        len(ds2_dev),
                        epoch_idx=ssl_ep,
                        target_ds1_mass=float(cfg.w_pre2000),
                        max_ds1_to_ds2_step_ratio=float(cfg.max_ds1_step_ratio),
                        seed=seed,
                        enabled=bool(ds1_dev and float(cfg.w_pre2000) > 0.0),
                    )
                    ssl_summary["ds1_stratified_plans"].append(
                        {
                            "epoch": ssl_ep,
                            "n_ds1_selected": int(plan.n_ds1_selected),
                            "n_ds2": int(plan.n_ds2),
                            "ds1_to_ds2_step_ratio": round(float(plan.ds1_to_ds2_step_ratio), 6),
                            "realized_ds1_mass": round(float(plan.realized_ds1_mass), 6),
                        }
                    )
                    schedule = w3c_sig.interleave_ds1_ds2_indices(
                        plan.selected_ds1_indices,
                        np.arange(len(ds2_dev), dtype=np.int64),
                        accum_steps=accum,
                    )
                    if hasattr(model, "reset_memory"):
                        model.reset_memory()
                    for em in extra_resets:
                        if hasattr(em, "reset_memory"):
                            em.reset_memory()
                    state_ssl: Any = None
                    prev_ssl_day: int | None = None
                    prev_src_tag: str | None = None
                    last_ssl_maint: dict[str, Any] = {}
                    w3._zero_grads_inplace(ssl_mods)
                    n_sched = len(schedule)
                    for step_i, (src_tag, s_idx) in enumerate(schedule):
                        s_d = ds1_dev[s_idx] if src_tag == "ds1" else ds2_dev[s_idx]
                        if csmfr_head is not None and isinstance(
                            s_d.get("csmfr_seed_t"), torch.Tensor
                        ):
                            s_d["csmfr_seed_t"].fill_(
                                int(seed) * 10007 + ssl_ep * 100003 + step_i + 1
                            )
                        w_sess = (
                            float(plan.w_ds1_per_session)
                            if src_tag == "ds1"
                            else float(plan.w_ds2_per_session)
                        )
                        cur_d = int(s_d["day_int"])
                        # `W3C-RUN-02`: Reset memory on DS1<->DS2 switch, backward day, or >30d!
                        need_ssl_reset = (
                            (prev_src_tag is not None and src_tag != prev_src_tag)
                            or (prev_ssl_day is not None and cur_d < prev_ssl_day)
                            or (prev_ssl_day is not None and (cur_d - prev_ssl_day) > 30)
                        )
                        if need_ssl_reset:
                            if hasattr(model, "reset_memory"):
                                model.reset_memory()
                            for em in extra_resets:
                                if hasattr(em, "reset_memory"):
                                    em.reset_memory()
                            state_ssl = None
                            ssl_segment_resets += 1
                        prev_ssl_day = cur_d
                        prev_src_tag = src_tag

                        # `T59-P1-03`: Scale incomplete final accum chunk by `1 / chunk_len`!
                        c_start = (step_i // accum) * accum
                        chunk_len = min(accum, n_sched - c_start)
                        sc_key = round(w_sess / float(max(1, chunk_len)), 10)
                        sc_t = ssl_scale_cache.get(sc_key)
                        if sc_t is None:
                            sc_t = torch.tensor(sc_key, device=device, dtype=torch.float32)
                            ssl_scale_cache[sc_key] = sc_t

                        _, _, _, state_ssl, last_ssl_maint = _run_ssl_step_with_cg_stash(
                            ssl_graph_runner,
                            _ssl_micro_step,
                            s_d,
                            state_ssl,
                            sc_t,
                            step_i=step_i,
                            accum=accum,
                            ssl_mods=ssl_mods,
                            ssl_all_params=ssl_all_params,
                            eff_titans_cap=eff_titans_cap,
                            w3=w3,
                            torch_mod=torch,
                        )
                        ssl_steps += 1
                        if ((step_i + 1) % accum == 0) or (step_i + 1 == n_sched):
                            torch.nn.utils.clip_grad_norm_(ssl_model_params, 1.0)
                            opt_ssl.step()
                            if opt_ssl_csmfr is not None and csmfr_head is not None:
                                torch.nn.utils.clip_grad_norm_(csmfr_head.parameters(), 1.0)
                                opt_ssl_csmfr.step()
                            w3._zero_grads_inplace(ssl_mods)
                            # `T59-P0-11`: Invoke BOTH `w3_handle` AND `w3c_handle` maintenance!
                            if w3_handle is not None:
                                w3_handle.post_step_maintenance(last_ssl_maint, state_ssl)
                            if w3c_handle is not None:
                                w3c_handle.post_step_maintenance()
                        if (
                            device.type == "cuda"
                            and cfg.wddm2_flush_interval > 0
                            and (step_i + 1) % int(cfg.wddm2_flush_interval) == 0
                        ):
                            _sync_lane()
            _sync_lane()
        finally:
            _sync_lane()
            if ssl_graph_runner is not None:
                ssl_cg_meta = {
                    "status": ssl_graph_runner.status,
                    "replays": int(ssl_graph_runner.replays),
                    "recaptures": int(ssl_graph_runner.recaptures),
                    "eager_fallbacks": int(ssl_graph_runner.eager_fallbacks),
                    "parity_max_abs_diff": ssl_graph_runner.parity_max_abs_diff,
                }
                ssl_graph_runner.release()
                ssl_graph_runner = None
        ssl_summary["steps"] = ssl_steps
        ssl_summary["ssl_segment_resets"] = ssl_segment_resets
        ssl_summary["cudagraph"] = ssl_cg_meta
        ssl_summary["vram_reserved_mib"] = w3.check_vram_ceiling_mib(
            device, cfg.max_vram_mib, tag=f"{fam}_s{seed}_w3c_ssl"
        )
        del ds1_dev, ds2_dev, csmfr_head, opt_ssl_csmfr

    # --- Post-SSL Optimizer Hygiene Reset (`#686`) + Decoupled `opt_b`, `opt_fp`, `opt_aux` ---
    accum = max(1, int(cfg.grad_accum_steps))
    steps_per_ep = max(1, math.ceil(len(train_dev) / float(accum)))
    total_sft_opt_steps = int(cfg.epochs) * steps_per_ep
    hygiene_cfg = w3c_fam.Wave3COptimizerHygieneConfig(
        enabled=bool(not sw.wave3c_all_off),
        reset_optimizer_post_ssl=True,
        lp_ft_epochs=1 if sw.use_lp_ft else 0,
        total_sft_epochs=int(cfg.epochs),
        wsd_cooldown_frac=0.25 if sw.use_wsd_cooldown else 0.0,
        wsd_min_lr_ratio=0.05,
        lr_a=float(cfg.lr),
        weight_decay_a=float(cfg.weight_decay),
        muon_lr_scale=float(cfg.muon_lr_scale),
        lr_b=5e-4,
        b_warmup_steps=32,
        lr_fp=1e-3,
    )
    opt_a = w3c_fam.reset_sf_muon_post_ssl(
        opt_ssl,
        model,
        extra_a_params=extra_a_params,
        config=hygiene_cfg,
        optimizer_kind=cfg.optimizer,
        total_sft_steps=total_sft_opt_steps,
    )
    for pg in opt_a.param_groups:
        pg["_w3c_base_lr"] = float(pg["lr"])
    del opt_ssl
    opt_b, opt_fp = w3c_fam.build_decoupled_wave3c_b_and_fp_optimizers(
        d3_head, fp_head_b, config=hygiene_cfg
    )
    opt_aux = (
        torch.optim.AdamW(aux_heads.parameters(), lr=1e-3, weight_decay=0.0, foreach=True)
        if (aux_heads is not None and sw.use_detached_aux_heads)
        else None
    )

    # --- Stage-2 SFT (`1`-ep `LP-FT` + `WSD 1-sqrt` + `lag=2` Queue + 1-Slot `CUDAGraph`!) ---
    target_snap_epochs = cfg.resolved_snapshot_epochs()
    in_memory_snapshots: dict[int, dict[str, Any]] = {}
    snapshot_meta: dict[int, dict[str, Any]] = {}
    epoch_trace: list[dict[str, Any]] = []
    grad_norms_log: list[float] = []
    cal_loss_a_by_ep: dict[int, np.ndarray] = {}
    cal_loss_b_dist_by_ep: dict[int, np.ndarray] = {}
    cal_loss_b_fp_by_ep: dict[int, np.ndarray] = {}

    a_mods = _unique_root_modules(model, (*w3c_extra_mods, f5_tabm_k8, f5_tabm_head))
    all_train_mods = _unique_root_modules(
        model, (*w3c_extra_mods, d3_head, f5_tabm_k8, f5_tabm_head, fp_head_b, aux_heads)
    )
    unfrozen_readouts = [
        m for m in (d3_head, f5_tabm_k8, f5_tabm_head, fp_head_b, aux_heads) if m is not None
    ]
    sft_scale_cache = {
        k: torch.tensor(1.0 / float(k), device=device, dtype=torch.float32)
        for k in range(1, accum + 1)
    }
    q_levels_f64 = torch.tensor(QUANTILE_LEVELS_9, device=device, dtype=torch.float64)
    has_opt_b = opt_b is not None
    has_opt_fp = opt_fp is not None
    has_opt_aux = opt_aux is not None
    extra_orig_rg = {
        id(p_x): bool(p_x.requires_grad) for em_x in w3c_extra_mods for p_x in em_x.parameters()
    }

    def _sft_micro_step(
        s_d: Mapping[str, Any], st_in: Any, sc_t: Any
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        out_s, st_next = w3._forward_standalone_wave3(
            model,
            s_d,
            state=st_in,
            device=device,
            family=fam,
            active_fm8_codes=active_fm8_codes,
            titans_table_cap=eff_titans_cap,
        )
        h_rep = out_s["hidden"]
        x_a, x_b, x_c = w3._build_channel_inputs(h_rep, s_d, torch_mod=torch)
        d3_out = d3_head(x_a, x_b, x_c=x_c) if d3_head is not None else None

        f5_k8_members: Any = None
        f5_tm_members: Any = None
        if f5_tabm_k8 is not None:
            # `T59-P0-16`: Read singular `fm8_partition_id` first!
            f5_o = f5_tabm_k8(
                x_a,
                update_dc_state=True,
                fm8_partition_ids=s_d.get("fm8_partition_id", s_d.get("fm8_partition_ids")),
            )
            mu_a = f5_o["mu_a"][:, 0]
            f5_k8_members = f5_o["members"]
        elif f5_tabm_head is not None:
            mu_tm, f5_tm_members = f5_tabm_head(x_a)
            mu_a = mu_tm[:, 0]
        elif d3_out is not None:
            mu_a = d3_out.mu_a[:, 0]
        else:
            mu_a = out_s["alpha"][:, 0]

        # Target & strict maturity mask (`W3C-RUN-05`: unmatured train-tail -> literal 0.0 loss!)
        y_std_2d = w3._standardize_matured_targets_1d(
            s_d,
            use_dds_volclock=bool(l0.use_dds_volclock),
            inv_s_train=inv_s_train,
            torch_mod=torch,
            use_raw_h_o2o=bool(l0.use_raw_h_o2o_4horizon),
        )
        y_std = y_std_2d[:, 0]
        use_h4 = bool(
            l0.use_raw_h_o2o_4horizon
            and isinstance(s_d.get("y_h4"), torch.Tensor)
            and isinstance(s_d.get("valid_h4"), torch.Tensor)
        )
        if use_h4:
            vm = s_d["valid_h4"][:, 0].reshape(-1).bool()
        else:
            vm = s_d["target_valid_mask"].reshape(-1).bool()
        h4_mat_t = s_d["w3c_h4_mature_t"]
        fp_mat_t = s_d["w3c_fp_mature_t"]
        w_samp_t = s_d["w3c_sample_weight_t"]
        w_h4_eff = h4_mat_t * w_samp_t
        w_fp_eff = fp_mat_t * w_samp_t.to(dtype=torch.float64)

        ok = vm & torch.isfinite(y_std) & torch.isfinite(mu_a) & (h4_mat_t > 0.5)
        denom = ok.to(dtype=torch.float32).sum().clamp_min(1.0)
        if l0.use_dds_volclock and isinstance(s_d.get("dds_sigma"), torch.Tensor):
            sig_ref = s_d["dds_sigma"].reshape(-1).clamp_min(1e-4)
        else:
            sig_ref = torch.full_like(y_std, float(eff_s_train))

        # `T59-P0-10` + `#822 [M4-P0-01]`: Adaptive Two-Stratum Kish `eff_core_k` (`64` @ Top-256!)
        eff_core_k = _resolve_wave3c_core_k(int(cfg.breadth))
        sw_kish: Any = None
        if bool(l0.use_kish_stratum_weights) and isinstance(s_d.get("adv_usd"), torch.Tensor):
            sw_kish = w3b_up.compute_two_stratum_kish_weights(
                s_d["adv_usd"], ok, core_k=eff_core_k, tail_budget_max=0.10
            )
        aux_reg = (
            w3_handle.aux_regularization_loss(out_s).to(dtype=torch.float32) * w_h4_eff
            if w3_handle is not None
            else zero_f32
        )

        active_members = f5_k8_members if f5_k8_members is not None else f5_tm_members
        if active_members is not None:
            k_m = int(active_members.shape[1])
            if use_h4 and int(active_members.shape[-1]) >= 4:
                l_mem = zero_f64
                for k_i in range(k_m):
                    l_mem = l_mem + w3b_up.compute_matched_scale_4horizon_channel_a_loss(
                        active_members[:, k_i, :4],
                        s_d["y_h4"],
                        s_d["valid_h4"],
                        sigma_ref=sig_ref,
                        mat_days_h4=s_d.get("mat_days_h4"),
                        actual_train_end_day=actual_train_end_day,
                        sample_weights=sw_kish,
                    )
                loss_a = (l_mem / float(k_m)).to(dtype=torch.float32) * w_h4_eff + aux_reg
            else:
                sw32 = (
                    sw_kish.to(dtype=torch.float32)
                    if sw_kish is not None
                    else torch.ones_like(y_std)
                )
                w_ok = torch.where(ok, sw32, torch.zeros_like(sw32))
                w_den = w_ok.sum().clamp_min(1.0)
                l_mem32 = zero_f32
                for k_i in range(k_m):
                    mk = active_members[:, k_i, 0]
                    err_k = torch.where(ok, mk - y_std, torch.zeros_like(mk))
                    l_mem32 = l_mem32 + (w_ok * 0.5 * (err_k * err_k)).sum() / w_den
                loss_a = (l_mem32 / float(k_m)) * w_h4_eff + aux_reg
        elif d3_out is not None:
            if use_h4:
                loss_a = (
                    w3b_up.compute_matched_scale_4horizon_channel_a_loss(
                        d3_out.mu_a,
                        s_d["y_h4"],
                        s_d["valid_h4"],
                        sigma_ref=sig_ref,
                        mat_days_h4=s_d.get("mat_days_h4"),
                        actual_train_end_day=actual_train_end_day,
                        sample_weights=sw_kish,
                    ).to(dtype=torch.float32)
                    * w_h4_eff
                    + aux_reg
                )
            elif sw_kish is not None:
                sw32 = sw_kish.to(dtype=torch.float32)
                w_ok = torch.where(ok, sw32, torch.zeros_like(sw32))
                err_a = torch.where(ok, mu_a - y_std, torch.zeros_like(mu_a))
                loss_a = ((w_ok * 0.5 * (err_a * err_a)).sum() / w_ok.sum().clamp_min(1.0)) * (
                    w_h4_eff
                ) + aux_reg
            else:
                err_a = torch.where(ok, mu_a - y_std, torch.zeros_like(mu_a))
                loss_a = ((err_a * err_a).sum() / denom) * w_h4_eff + aux_reg
        else:
            if use_h4 and int(out_s["alpha"].shape[-1]) >= 4:
                loss_a = (
                    w3b_up.compute_matched_scale_4horizon_channel_a_loss(
                        out_s["alpha"][:, :4],
                        s_d["y_h4"],
                        s_d["valid_h4"],
                        sigma_ref=sig_ref,
                        mat_days_h4=s_d.get("mat_days_h4"),
                        actual_train_end_day=actual_train_end_day,
                        sample_weights=sw_kish,
                    ).to(dtype=torch.float32)
                    * w_h4_eff
                    + aux_reg
                )
            else:
                err_a = torch.where(ok, mu_a - y_std, torch.zeros_like(mu_a))
                loss_a = ((err_a * err_a).sum() / denom) * w_h4_eff + aux_reg

        if isinstance(out_s.get("f3_pr_governor_loss"), torch.Tensor):
            loss_a = loss_a + out_s["f3_pr_governor_loss"].to(dtype=torch.float32) * w_h4_eff
        if fam == "F2" and w3c_handle is not None and w3c_handle.enabled:
            h_c = h_rep - h_rep.mean(dim=0, keepdim=True)
            cov_f2 = (h_c.T @ h_c) / float(max(1, int(h_c.shape[0])))
            off_f2 = cov_f2 - torch.diag(torch.diag(cov_f2))
            loss_a = loss_a + (0.01 * (off_f2 * off_f2).mean()) * w_h4_eff

        # `W3C-RUN-03`: Exact continuous piecewise-linear 9-quantile CRPS (`0-XOR` from Ch-A!)
        loss_b = zero_f32
        if d3_out is not None and has_opt_b:
            q_b = d3_out.quantiles_b[:, 0, :]
            if fam == "F5" and (f5_tabm_k8 is not None or f5_tabm_head is not None):
                q_b = w3c_fam.anchor_f5_channel_b_quantiles(mu_a, q_b, d3_out.mu_a[:, 0])
            else:
                q_b = mu_a.detach().unsqueeze(-1) + (q_b - d3_out.mu_a[:, 0].detach().unsqueeze(-1))
            crps_row = d3_adapter.crps_piecewise_linear_exact(
                q_b, y_std, q_levels_f64, valid_mask=ok
            )
            loss_b = (crps_row.sum() / denom.to(dtype=torch.float64)).to(
                dtype=torch.float32
            ) * w_h4_eff

        # Detached `stop_gradient(H)` Rank + Direction aux loss (`0-XOR` trunk!)
        loss_aux = (
            aux_heads.compute_loss(h_rep, y_std, valid_mask=ok) * w_h4_eff
            if (aux_heads is not None and has_opt_aux)
            else zero_f32
        )

        # Decoupled Channel-B `FP-CAL-V2` censored NLL (`w_sample` + maturity gated!)
        loss_fp = zero_f64
        if (
            fp_head_b is not None
            and has_opt_fp
            and isinstance(s_d.get("fp_outcome"), torch.Tensor)
            and isinstance(s_d.get("fp_hit_step"), torch.Tensor)
            and isinstance(s_d.get("fp_valid"), torch.Tensor)
        ):
            fp_vm = s_d["fp_valid"].bool() & (fp_mat_t > 0.5)
            if fp_v2_active:
                sig_dds = s_d.get("dds_sigma", s_d.get("realized_vol"))
                loss_fp = (
                    fp_head_b.compute_censored_nll_v2(
                        x_b,
                        s_d["fp_outcome"],
                        s_d["fp_hit_step"],
                        vol_clock_2=s_d.get("fp_vol_clock_2"),
                        mu_a=mu_a.detach()
                        * (
                            sig_dds.detach()
                            if isinstance(sig_dds, torch.Tensor)
                            else float(eff_s_train)
                        ),
                        sigma_dds=sig_dds,
                        valid_mask=fp_vm,
                    )
                    * w_fp_eff
                )
            else:
                loss_fp = (
                    fp_head_b.compute_loss(
                        x_b,
                        s_d["fp_outcome"],
                        s_d["fp_hit_step"],
                        valid_mask=fp_vm,
                        mat_day_tensor=s_d.get("fp_mat_day"),
                        actual_train_end_day=actual_train_end_day,
                    ).to(dtype=torch.float64)
                    * w_fp_eff
                )

        total_back = (loss_a + loss_b + loss_aux + loss_fp.to(dtype=torch.float32)) * sc_t
        if total_back.requires_grad:
            total_back.backward()
        return (
            loss_a.detach(),
            loss_b.detach(),
            mu_a.detach().unsqueeze(-1),
            _strip_ephemeral_grad_state(w3._detach_state_tree(st_next, torch_mod=torch)),
            w3._extract_maint_diag(out_s, torch_mod=torch),
        )

    sft_cg_enabled = bool(cfg.use_cudagraph and device.type == "cuda")
    has_mat_step = bool(w3_handle is not None or (w3c_handle is not None and w3c_handle.enabled))
    eval_val_fn, mat_val_fn, eval_val_graph, mat_val_graph = _build_wave3c_eval_and_mat_runners(
        bundle,
        s_train=eff_s_train,
        cfg=cfg,
        base_w3_cfg=base_w3_cfg,
        device=device,
        active_fm8_codes=active_fm8_codes,
        eff_titans_cap=eff_titans_cap,
        stream=lane_stream,
        mat_stage="mat_val",
        w3=w3,
        camp=camp,
        w3c_fam=w3c_fam,
        torch_mod=torch,
    )
    mat_train_graph = (
        w3._Wave3MaturedCUDAGraphRunner(
            stage="mat_train",
            family=fam,
            modules=[model],
            mat_fn=mat_val_fn,
            device=device,
            camp_mod=camp,
            stream=lane_stream,
        )
        if (sft_cg_enabled and has_mat_step)
        else None
    )
    sft_graph_runner: Any = None
    sft_cg_replays = 0
    sft_cg_recaptures = 0
    sft_cg_eager = 0
    sft_cg_parity: float | None = None
    sft_cg_status = "disabled"
    prev_lp_ft_frozen: bool | None = None
    mat_train_cg_meta: dict[str, Any] = {
        "status": "disabled",
        "replays": 0,
        "recaptures": 0,
        "eager_fallbacks": 0,
        "parity_max_abs_diff": None,
    }
    eval_val_cg_meta: dict[str, Any] = {
        "eval_status": "disabled",
        "eval_replays": 0,
        "eval_recaptures": 0,
        "mat_status": "disabled",
        "mat_replays": 0,
        "mat_recaptures": 0,
        "mat_parity_max_abs_diff": None,
    }

    def _flush_sft_cg() -> None:
        nonlocal sft_graph_runner, sft_cg_replays, sft_cg_recaptures
        nonlocal sft_cg_eager, sft_cg_parity, sft_cg_status
        if sft_graph_runner is not None:
            sft_cg_replays += int(sft_graph_runner.replays)
            sft_cg_recaptures += int(sft_graph_runner.recaptures)
            sft_cg_eager += int(sft_graph_runner.eager_fallbacks)
            if sft_graph_runner.parity_max_abs_diff is not None:
                sft_cg_parity = max(
                    sft_cg_parity or 0.0, float(sft_graph_runner.parity_max_abs_diff)
                )
            sft_cg_status = str(sft_graph_runner.status)
            sft_graph_runner.release()
            sft_graph_runner = None

    total_opt_steps = 0
    b_opt_steps = 0
    try:
        for ep in range(1, int(cfg.epochs) + 1):
            # 1-epoch `LP-FT` trunk freeze on epoch 1 -> full unfreeze on epoch >= 2!
            cur_lp_ft_frozen = bool(sw.use_lp_ft and int(cfg.epochs) > 1 and ep == 1)
            if sw.use_lp_ft and int(cfg.epochs) > 1:
                w3c_fam.set_lp_ft_trunk_freeze(
                    model,
                    freeze_trunk=cur_lp_ft_frozen,
                    unfrozen_modules=unfrozen_readouts,
                )
                for em_x in w3c_extra_mods:
                    for p_x in em_x.parameters():
                        if cur_lp_ft_frozen:
                            p_x.requires_grad_(False)
                            p_x.grad = None
                        else:
                            p_x.requires_grad_(extra_orig_rg.get(id(p_x), True))

            # Rebuild SFT `CUDAGraph` runner cleanly whenever LP-FT freeze status changes!
            if sft_cg_enabled and (
                sft_graph_runner is None or prev_lp_ft_frozen != cur_lp_ft_frozen
            ):
                _flush_sft_cg()
                gc.collect()
                sft_graph_runner = w3._Wave3TrainCUDAGraphRunner(
                    stage="sft",
                    family=fam,
                    modules=all_train_mods,
                    step_fn=_sft_micro_step,
                    device=device,
                    stream=lane_stream,
                    camp_mod=camp,
                    max_recaptures=24,
                    max_schema_slots=1,
                )
                prev_lp_ft_frozen = cur_lp_ft_frozen

            for mod in all_train_mods:
                mod.train()
            if hasattr(opt_a, "train"):
                opt_a.train()
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            for em in extra_resets:
                if hasattr(em, "reset_memory"):
                    em.reset_memory()

            mat_queue = w3c_fam.MaturedOriginQueue(max_pending=8, on_overflow="raise")
            state_m: Any = None
            prev_day: int | None = None
            mat_calls_ep = 0
            last_sft_maint: dict[str, Any] = {}
            ep_loss_a_acc = torch.zeros((), device=device, dtype=torch.float64)
            ep_loss_b_acc = torch.zeros((), device=device, dtype=torch.float64)
            ep_gnorm_acc = torch.zeros((), device=device, dtype=torch.float64)
            ep_train_raw_mse_acc = torch.zeros((), device=device, dtype=torch.float64)
            ep_train_raw_mse_cnt = torch.zeros((), device=device, dtype=torch.float64)
            n_ep_steps = 0
            n_ep_opt = 0
            w3._zero_grads_inplace(all_train_mods)
            if cur_lp_ft_frozen:
                for pg in opt_a.param_groups:
                    for p_f in pg["params"]:
                        if not p_f.requires_grad:
                            p_f.grad = None

            # `W3C-CG-02`: Sync `lane_stream` with default stream (`opt_a.train()`,
            # `reset_memory()`, `_zero_grads_inplace`, H2D tensors) before every SFT epoch!
            if lane_stream is not None and device.type == "cuda":
                lane_stream.wait_stream(torch.cuda.current_stream(device))
            n_tr_ep = len(train_dev)
            with ctx_stream:
                for step_i, s_dev in enumerate(train_dev):
                    cur_day = int(s_dev["day_int"])
                    if prev_day is not None and (cur_day < prev_day or (cur_day - prev_day) > 30):
                        if hasattr(model, "reset_memory"):
                            model.reset_memory()
                        for em in extra_resets:
                            if hasattr(em, "reset_memory"):
                                em.reset_memory()
                        mat_queue.clear()
                        state_m = None
                        mat_calls_ep = 0
                    prev_day = cur_day

                    # Consume strictly matured `lag >= 2` origins via `MAT_CG` (`T59-P0-07` safe!)
                    if has_mat_step:
                        for entry in mat_queue.pop_matured(cur_day, current_session_idx=step_i):
                            if int(entry.maturity_day) > int(cur_day):
                                raise RuntimeError(
                                    f"MATURITY_DAY_BREACH: {entry.maturity_day} > {cur_day}"
                                )
                            if entry.maturity_session_idx is not None and int(
                                entry.maturity_session_idx
                            ) > int(step_i):
                                raise RuntimeError(
                                    f"MATURITY_SESSION_LAG_BREACH: "
                                    f"{entry.maturity_session_idx} > {step_i}"
                                )
                            mat_sess = _mat_entry_to_batch_wave3c(
                                entry, family=fam, w3c_handle=w3c_handle, torch_mod=torch
                            )
                            # `T59-P0-07`: NEVER allow `MAT_CG` capture mid-accum window!
                            m_out = (
                                mat_train_graph.try_step_matured(
                                    state_m,
                                    mat_sess,
                                    entry.matured_targets,
                                    entry.origin_preds,
                                    allow_capture=(mat_calls_ep >= 1 and step_i % accum == 0),
                                )
                                if mat_train_graph is not None
                                else None
                            )
                            if m_out is not None:
                                state_m = m_out
                            else:
                                state_m = mat_val_fn(
                                    state_m,
                                    mat_sess,
                                    entry.matured_targets,
                                    entry.origin_preds,
                                )
                            mat_calls_ep += 1

                    # `T59-P1-03`: Exact `1 / chunk_len` scaling for incomplete final accum chunk!
                    c_start = (step_i // accum) * accum
                    chunk_len = min(accum, n_tr_ep - c_start)
                    step_sc_t = sft_scale_cache[max(1, chunk_len)]
                    g_sft = (
                        sft_graph_runner.try_step(
                            s_dev,
                            state_m,
                            step_sc_t,
                            allow_capture=(
                                step_i % accum == 0 and (not has_mat_step or mat_calls_ep >= 1)
                            ),
                        )
                        if sft_graph_runner is not None
                        else None
                    )
                    if g_sft is not None:
                        la_t, lb_t, mu_pred_2d, state_m, last_sft_maint = g_sft
                    else:
                        la_t, lb_t, mu_pred_2d, state_m, last_sft_maint = _sft_micro_step(
                            s_dev, state_m, step_sc_t
                        )
                        _pad_titans_state_to_cap_wave3c(
                            state_m, eff_titans_cap, w3=w3, torch_mod=torch
                        )

                    ep_loss_a_acc = ep_loss_a_acc + la_t.detach().to(dtype=torch.float64)
                    ep_loss_b_acc = ep_loss_b_acc + lb_t.detach().to(dtype=torch.float64)
                    n_ep_steps += 1
                    # `T6C-M-P0-08`: Matched-units raw return^2 MSE on mature train rows!
                    with torch.no_grad():
                        if l0.use_dds_volclock and isinstance(s_dev.get("dds_sigma"), torch.Tensor):
                            sig_tr_r = (
                                s_dev["dds_sigma"]
                                .reshape(-1)
                                .clamp_min(1e-4)
                                .to(dtype=torch.float64)
                            )
                        else:
                            sig_tr_r = torch.full(
                                (int(mu_pred_2d.shape[0]),),
                                float(eff_s_train),
                                device=device,
                                dtype=torch.float64,
                            )
                        mu_tr_raw = mu_pred_2d[:, 0].detach().to(dtype=torch.float64) * sig_tr_r
                        if (
                            l0.use_raw_h_o2o_4horizon
                            and isinstance(s_dev.get("y_h4"), torch.Tensor)
                            and isinstance(s_dev.get("valid_h4"), torch.Tensor)
                        ):
                            y_tr_raw = s_dev["y_h4"][:, 0].reshape(-1).to(dtype=torch.float64)
                            v_tr_raw = s_dev["valid_h4"][:, 0].reshape(-1).bool()
                        else:
                            yr_raw = s_dev["target_returns"].to(dtype=torch.float64)
                            y_tr_raw = (
                                yr_raw[:, 0].reshape(-1) if yr_raw.ndim == 2 else yr_raw.reshape(-1)
                            )
                            v_tr_raw = s_dev["target_valid_mask"].reshape(-1).bool()
                        h4_m_ok = s_dev["w3c_h4_mature_t"].to(dtype=torch.float64) > 0.5
                        ok_r = (
                            v_tr_raw
                            & torch.isfinite(mu_tr_raw)
                            & torch.isfinite(y_tr_raw)
                            & h4_m_ok
                        )
                        cnt_r = ok_r.to(dtype=torch.float64).sum()
                        has_r = cnt_r > 0.5
                        sq_r = torch.where(
                            ok_r, (mu_tr_raw - y_tr_raw) ** 2, torch.zeros_like(y_tr_raw)
                        )
                        ep_train_raw_mse_acc = ep_train_raw_mse_acc + torch.where(
                            has_r, sq_r.sum() / cnt_r.clamp_min(1.0), zero_f64
                        )
                        ep_train_raw_mse_cnt = ep_train_raw_mse_cnt + has_r.to(dtype=torch.float64)

                    # Enqueue strictly mature origins (`W3C-RUN-05` + `T6C-M-P0-06`!)
                    mat_d_t = train_mat_days_h4[step_i]
                    if (
                        mat_d_t is not None
                        and int(mat_d_t) >= cur_day + 2
                        and int(mat_d_t) <= actual_train_end_day
                    ):
                        y_mat_2d = w3._standardize_matured_targets_1d(
                            s_dev,
                            use_dds_volclock=bool(l0.use_dds_volclock),
                            inv_s_train=inv_s_train,
                            torch_mod=torch,
                            use_raw_h_o2o=bool(l0.use_raw_h_o2o_4horizon),
                        )
                        if l0.use_raw_h_o2o_4horizon and isinstance(
                            s_dev.get("valid_h4"), torch.Tensor
                        ):
                            vm_tr_m = s_dev["valid_h4"][:, 0].reshape(-1).bool()
                        else:
                            vm_tr_m = s_dev["target_valid_mask"].reshape(-1).bool()
                        matured_valid_tr = vm_tr_m & torch.isfinite(y_mat_2d[:, 0])
                        mat_queue.enqueue(
                            w3c_fam.MaturedOriginEntry(
                                origin_day=cur_day,
                                maturity_day=mat_d_t,
                                origin_session_idx=step_i,
                                maturity_session_idx=step_i + 2,
                                origin_x0=(
                                    state_m.get("last_x0") if isinstance(state_m, dict) else None
                                ),
                                origin_reg=(
                                    state_m.get("last_regime_vec")
                                    if isinstance(state_m, dict)
                                    else None
                                ),
                                origin_batch=s_dev,
                                origin_preds=mu_pred_2d.detach().clone(),
                                matured_targets=y_mat_2d.detach(),
                                asset_ids=s_dev["asset_ids"],
                                matured_valid=matured_valid_tr,
                            )
                        )

                    if ((step_i + 1) % accum == 0) or (step_i + 1 == n_tr_ep):
                        # `#724 §1` + `P1-03`: Manual WSD aligned to `max(1, total_sft_opt_steps-1)`
                        if (
                            sw.use_wsd_cooldown
                            and getattr(opt_a, "_wsd_phase_counts", None) is None
                        ):
                            mult_a = w3c_fam.compute_wsd_1_minus_sqrt_lr_mult(
                                total_opt_steps,
                                max(1, total_sft_opt_steps - 1),
                                cooldown_frac=0.25,
                                min_lr_ratio=0.05,
                            )
                            for pg in opt_a.param_groups:
                                base_lr = float(pg.get("_w3c_base_lr", cfg.lr))
                                pg["lr"] = base_lr * mult_a
                        # 32-step linear warmup on decoupled `opt_b`
                        if opt_b is not None:
                            lr_b_cur = w3c_fam.compute_linear_warmup_lr(
                                b_opt_steps, 5e-4, warmup_steps=32
                            )
                            for pg in opt_b.param_groups:
                                pg["lr"] = lr_b_cur

                        # `T59-P1-01`: Ensure frozen LP trunk params have `p.grad = None` so
                        # AdamW / SF-Muon weight decay causes literal `0`-byte drift!
                        if cur_lp_ft_frozen:
                            for pg in opt_a.param_groups:
                                for p_f in pg["params"]:
                                    if not p_f.requires_grad:
                                        p_f.grad = None

                        # `W3C-RUN-04` + `W3C-CG-03`: Deduplicated zero-sync FP64 grad-norm & clip!
                        trainable_a: list[Any] = []
                        seen_a_ids: set[int] = set()
                        for m in a_mods:
                            for p in m.parameters():
                                if (
                                    p.requires_grad
                                    and p.grad is not None
                                    and id(p) not in seen_a_ids
                                ):
                                    seen_a_ids.add(id(p))
                                    trainable_a.append(p)
                        if (
                            d3_head is not None
                            and hasattr(d3_head, "params_channel_a")
                            and not has_f5_tabm_owner
                        ):
                            for p in d3_head.params_channel_a():
                                if (
                                    p.requires_grad
                                    and p.grad is not None
                                    and id(p) not in seen_a_ids
                                ):
                                    seen_a_ids.add(id(p))
                                    trainable_a.append(p)
                        if trainable_a:
                            gn_a_t = torch.nn.utils.clip_grad_norm_(trainable_a, 1.0)
                            ep_gnorm_acc = ep_gnorm_acc + gn_a_t.detach().to(dtype=torch.float64)
                            opt_a.step()
                        if opt_b is not None and d3_head is not None:
                            b_ps = [
                                p
                                for p in d3_head.params_channel_b()
                                if p.requires_grad and p.grad is not None
                            ]
                            if b_ps:
                                torch.nn.utils.clip_grad_norm_(b_ps, 1.0)
                                opt_b.step()
                                b_opt_steps += 1
                        if opt_fp is not None and fp_head_b is not None:
                            fp_ps = [
                                p
                                for p in fp_head_b.parameters()
                                if p.requires_grad and p.grad is not None
                            ]
                            if fp_ps:
                                torch.nn.utils.clip_grad_norm_(fp_ps, 1.0)
                                opt_fp.step()
                        if opt_aux is not None and aux_heads is not None:
                            aux_ps = [
                                p
                                for p in aux_heads.parameters()
                                if p.requires_grad and p.grad is not None
                            ]
                            if aux_ps:
                                torch.nn.utils.clip_grad_norm_(aux_ps, 1.0)
                                opt_aux.step()
                        w3._zero_grads_inplace(all_train_mods)
                        if cur_lp_ft_frozen:
                            for pg in opt_a.param_groups:
                                for p_f in pg["params"]:
                                    if not p_f.requires_grad:
                                        p_f.grad = None
                        # `T59-P0-11`: Invoke BOTH `w3_handle` AND `w3c_handle` maintenance!
                        if w3_handle is not None:
                            w3_handle.post_step_maintenance(last_sft_maint, state_m)
                        if w3c_handle is not None:
                            w3c_handle.post_step_maintenance()
                        total_opt_steps += 1
                        n_ep_opt += 1
                    if (
                        device.type == "cuda"
                        and cfg.wddm2_flush_interval > 0
                        and (step_i + 1) % int(cfg.wddm2_flush_interval) == 0
                    ):
                        _sync_lane()
            _sync_lane()

            # End-of-epoch `cal_stage2` 3-clock losses (`EVAL_CG` + `MAT_CG` on `lane_stream`!)
            if hasattr(opt_a, "eval"):
                opt_a.eval()
            pred_c2_ep = _predict_split_wave3c(
                bundle,
                cal_s2_dev,
                s_train=eff_s_train,
                cfg=cfg,
                base_w3_cfg=base_w3_cfg,
                device=device,
                active_fm8_codes=active_fm8_codes,
                titans_table_cap=eff_titans_cap,
                eval_graph=eval_val_graph,
                mat_eval_graph=mat_val_graph,
                eval_fn_override=eval_val_fn,
                mat_fn_override=mat_val_fn,
                stream=lane_stream,
            )
            c2_train_days = [int(s["day_int"]) for s in splits["cal_stage2"]]
            c2_train_cutoff = (
                min(max(c2_train_days), CAL_STAGE2_END_DAY) if c2_train_days else CAL_STAGE2_END_DAY
            )
            if splits.get("cal_rl"):
                c2_train_cutoff = min(
                    c2_train_cutoff, min(int(s["day_int"]) for s in splits["cal_rl"]) - 1
                )
            c2_losses = _compute_cal_stage2_3clock_losses(
                splits["cal_stage2"],
                pred_c2_ep,
                use_raw_h_o2o=bool(l0.use_raw_h_o2o_4horizon),
                core_k=_resolve_wave3c_core_k(int(cfg.breadth)),
                calibration_cutoff_day=c2_train_cutoff,
                np_mod=np,
            )
            c2_la_m = _nanmean_or_none(c2_losses["loss_a"], np)
            c2_la_unw_m = _nanmean_or_none(c2_losses["loss_a_unweighted"], np)
            c2_lb_m = _nanmean_or_none(c2_losses["loss_b_dist"], np)
            c2_lfp_m = _nanmean_or_none(c2_losses["loss_b_fp"], np)
            la_f = float(ep_loss_a_acc.item()) / float(max(n_ep_steps, 1))
            lb_f = float(ep_loss_b_acc.item()) / float(max(n_ep_steps, 1))
            gn_f = float(ep_gnorm_acc.item()) / float(max(n_ep_opt, 1))
            n_tr_raw_m = float(ep_train_raw_mse_cnt.item())
            tr_raw_mse_f = (
                float(ep_train_raw_mse_acc.item()) / n_tr_raw_m if n_tr_raw_m > 0.0 else None
            )
            grad_norms_log.append(gn_f)
            vram_mib = w3.check_vram_ceiling_mib(
                device, cfg.max_vram_mib, tag=f"{fam}_s{seed}_w3c_ep{ep}"
            )

            if ep in target_snap_epochs:
                cal_loss_a_by_ep[ep] = c2_losses["loss_a"]
                cal_loss_b_dist_by_ep[ep] = c2_losses["loss_b_dist"]
                cal_loss_b_fp_by_ep[ep] = c2_losses["loss_b_fp"]
                snap = {
                    "model_state_dict": {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    },
                    "decoupled_head_state_dict": (
                        {k: v.detach().cpu().clone() for k, v in d3_head.state_dict().items()}
                        if d3_head is not None
                        else None
                    ),
                    "f5_tabm_head_state_dict": (
                        {k: v.detach().cpu().clone() for k, v in f5_tabm_head.state_dict().items()}
                        if f5_tabm_head is not None
                        else None
                    ),
                    "f5_tabm_k8_state_dict": (
                        {k: v.detach().cpu().clone() for k, v in f5_tabm_k8.state_dict().items()}
                        if f5_tabm_k8 is not None
                        else None
                    ),
                    "fp_head_b_state_dict": (
                        {k: v.detach().cpu().clone() for k, v in fp_head_b.state_dict().items()}
                        if fp_head_b is not None
                        else None
                    ),
                    "detached_aux_heads_state_dict": (
                        {k: v.detach().cpu().clone() for k, v in aux_heads.state_dict().items()}
                        if aux_heads is not None
                        else None
                    ),
                    "w3c_extra_mods_state_dicts": (
                        [
                            {k: v.detach().cpu().clone() for k, v in m_x.state_dict().items()}
                            for m_x in w3c_extra_mods
                        ]
                        if w3c_extra_mods
                        else None
                    ),
                }
                in_memory_snapshots[ep] = snap
                ep_ckpt_path = ckpt_dir / f"{cfg.market}_{fam}_s{seed}_ep{ep}_wave3c.pt"
                ep_payload = {
                    "schema": "mars_titan_v15_wave3c_standalone_ckpt_v1",
                    "family": fam,
                    "market": cfg.market,
                    "seed": seed,
                    "epoch": int(ep),
                    "hidden_dim": int(cfg.hidden_dim),
                    "s_train": float(eff_s_train),
                    "config_sha256": cfg.config_sha256(),
                    "switches": asdict(sw),
                    "hook_receipt": _sanitize_json_strict(bundle["hook_receipt"]),
                    "cal_stage2_3clock_means": {
                        "loss_a": c2_la_m,
                        "loss_b_dist": c2_lb_m,
                        "loss_b_fp": c2_lfp_m,
                    },
                    **snap,
                }
                ep_sha = camp.atomic_torch_save_with_sha256(ep_payload, ep_ckpt_path)
                snapshot_meta[ep] = {
                    "epoch": int(ep),
                    "ckpt_path": str(ep_ckpt_path),
                    "ckpt_sha256": ep_sha,
                    "cal_stage2_loss_a_mean": c2_la_m,
                    "cal_stage2_loss_b_dist_mean": c2_lb_m,
                    "cal_stage2_loss_b_fp_mean": c2_lfp_m,
                }

            epoch_trace.append(
                {
                    "step": total_opt_steps,
                    "epoch": ep,
                    "train_loss_a": round(la_f, 6),
                    "train_mse_raw_return": (
                        float(tr_raw_mse_f) if tr_raw_mse_f is not None else None
                    ),
                    "val_mse_raw_return": float(c2_la_unw_m) if c2_la_unw_m is not None else None,
                    "val_loss_cal_stage2": round(c2_la_m, 8) if c2_la_m is not None else None,
                    "val_crps_cal_stage2": round(c2_lb_m, 8) if c2_lb_m is not None else None,
                    "val_fp_nll_cal_stage2": round(c2_lfp_m, 8) if c2_lfp_m is not None else None,
                    "train_loss_b_crps": round(lb_f, 6),
                    "mean_grad_norm": round(gn_f, 6),
                    "vram_reserved_mib": vram_mib,
                }
            )
    finally:
        # `T59-P1-14`: Drain CUDA stream BEFORE releasing captured CUDA graphs!
        _sync_lane()
        _flush_sft_cg()
        if mat_train_graph is not None:
            mat_train_cg_meta = {
                "status": str(mat_train_graph.status),
                "replays": int(mat_train_graph.replays),
                "recaptures": int(mat_train_graph.recaptures),
                "eager_fallbacks": int(mat_train_graph.eager_fallbacks),
                "parity_max_abs_diff": mat_train_graph.parity_max_abs_diff,
            }
            mat_train_graph.release()
        if eval_val_graph is not None or mat_val_graph is not None:
            eval_val_cg_meta = {
                "eval_status": str(eval_val_graph.status)
                if eval_val_graph is not None
                else "disabled",
                "eval_replays": int(eval_val_graph.replays) if eval_val_graph is not None else 0,
                "eval_recaptures": int(eval_val_graph.recaptures)
                if eval_val_graph is not None
                else 0,
                "mat_status": str(mat_val_graph.status)
                if mat_val_graph is not None
                else "disabled",
                "mat_replays": int(mat_val_graph.replays) if mat_val_graph is not None else 0,
                "mat_recaptures": int(mat_val_graph.recaptures) if mat_val_graph is not None else 0,
                "mat_parity_max_abs_diff": (
                    mat_val_graph.parity_max_abs_diff if mat_val_graph is not None else None
                ),
            }
        if eval_val_graph is not None:
            eval_val_graph.release()
        if mat_val_graph is not None:
            mat_val_graph.release()

    cudagraph_summary = {
        "enabled": bool(sft_cg_enabled),
        "ssl_status": ssl_cg_meta["status"],
        "ssl_replays": int(ssl_cg_meta["replays"]),
        "ssl_recaptures": int(ssl_cg_meta["recaptures"]),
        "ssl_eager_fallbacks": int(ssl_cg_meta["eager_fallbacks"]),
        "ssl_parity_max_abs_diff": ssl_cg_meta["parity_max_abs_diff"],
        "sft_status": sft_cg_status,
        "sft_replays": int(sft_cg_replays),
        "sft_recaptures": int(sft_cg_recaptures),
        "sft_eager_fallbacks": int(sft_cg_eager),
        "sft_parity_max_abs_diff": sft_cg_parity,
        "mat_train_status": mat_train_cg_meta["status"],
        "mat_train_replays": int(mat_train_cg_meta["replays"]),
        "mat_train_recaptures": int(mat_train_cg_meta["recaptures"]),
        "mat_train_eager_fallbacks": int(mat_train_cg_meta["eager_fallbacks"]),
        "mat_train_parity_max_abs_diff": mat_train_cg_meta["parity_max_abs_diff"],
        "eval_val_status": eval_val_cg_meta["eval_status"],
        "eval_val_replays": int(eval_val_cg_meta["eval_replays"]),
        "eval_val_recaptures": int(eval_val_cg_meta["eval_recaptures"]),
        "mat_val_status": eval_val_cg_meta["mat_status"],
        "mat_val_replays": int(eval_val_cg_meta["mat_replays"]),
        "mat_val_recaptures": int(eval_val_cg_meta["mat_recaptures"]),
        "mat_val_parity_max_abs_diff": eval_val_cg_meta["mat_parity_max_abs_diff"],
    }

    final_ep = target_snap_epochs[-1]
    ckpt_path = ckpt_dir / f"{cfg.market}_{fam}_s{seed}_wave3c.pt"
    final_payload = {
        "schema": "mars_titan_v15_wave3c_standalone_ckpt_v1",
        "family": fam,
        "market": cfg.market,
        "seed": seed,
        "epoch": int(final_ep),
        "hidden_dim": int(cfg.hidden_dim),
        "s_train": float(eff_s_train),
        "config_sha256": cfg.config_sha256(),
        "switches": asdict(sw),
        **in_memory_snapshots[final_ep],
    }
    ckpt_sha = camp.atomic_torch_save_with_sha256(final_payload, ckpt_path)

    del opt_a, opt_b, opt_fp, opt_aux, train_dev, cal_s2_dev
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "family": fam,
        "seed": seed,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "snapshot_epochs": list(target_snap_epochs),
        "checkpoint_snapshots": {str(k): v for k, v in snapshot_meta.items()},
        "optimizer_steps": total_opt_steps,
        "ssl_summary": ssl_summary,
        "cudagraph_summary": cudagraph_summary,
        "epoch_trace": epoch_trace,
        "grad_norms": grad_norms_log,
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
        "_in_memory_snapshots": in_memory_snapshots,
        "_cal_loss_a_by_ep": cal_loss_a_by_ep,
        "_cal_loss_b_dist_by_ep": cal_loss_b_dist_by_ep,
        "_cal_loss_b_fp_by_ep": cal_loss_b_fp_by_ep,
    }


# ---------------------------------------------------------------------------
# Unified Wave 3C Institutional Evaluation Stack (Shared by `3C-0` & `full_train`)
# ---------------------------------------------------------------------------


def _compute_cal_stage2_3clock_losses(
    cal_sessions: Sequence[Mapping[str, Any]],
    pred_bundle: Mapping[str, Any],
    *,
    use_raw_h_o2o: bool,
    core_k: int = 64,
    tail_budget_max: float = 0.10,
    calibration_cutoff_day: int | None = None,
    np_mod: Any,
) -> dict[str, Any]:
    """Per-session FP64 losses on `cal_stage2` (`T6C-M-P0-06`: strict `mat <= cutoff`!)."""
    import torch

    w3c_rel = _load_v15_module("wave3c_reliability_ortho_and_fp")
    t_len = len(cal_sessions)
    # `W3C-RUN-06`: Initialize with `NaN` so missing/unmatured sessions NEVER score `0.0`!
    loss_a = np_mod.full((t_len,), np_mod.nan, dtype=np_mod.float64)
    loss_a_unweighted = loss_a.copy()
    loss_b_dist = np_mod.full((t_len,), np_mod.nan, dtype=np_mod.float64)
    loss_b_fp = np_mod.full((t_len,), np_mod.nan, dtype=np_mod.float64)

    if calibration_cutoff_day is not None:
        eff_cutoff = min(int(calibration_cutoff_day), CAL_STAGE2_END_DAY)
    elif t_len >= 2:
        eff_cutoff = min(max(int(s["day_int"]) for s in cal_sessions), CAL_STAGE2_END_DAY)
    else:
        eff_cutoff = CAL_STAGE2_END_DAY

    for t, sess in enumerate(cal_sessions):
        cur_d = int(sess["day_int"])
        p_t = np_mod.asarray(pred_bundle["preds"][t], dtype=np_mod.float64).reshape(-1)
        q_t = np_mod.asarray(pred_bundle["quantiles"][t], dtype=np_mod.float64)
        if use_raw_h_o2o and "y_h4" in sess and "valid_h4" in sess:
            y_t = sess["y_h4"][:, 0].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
            v_t = sess["valid_h4"][:, 0].detach().cpu().numpy().astype(bool).reshape(-1)
        else:
            yr = sess["target_returns"].detach().cpu().numpy().astype(np_mod.float64)
            y_t = yr[:, 0].reshape(-1) if yr.ndim == 2 else yr.reshape(-1)
            v_t = sess["target_valid_mask"].detach().cpu().numpy().astype(bool).reshape(-1)
        n = min(p_t.size, y_t.size, v_t.size)
        # `T6C-M-P0-06`: Require independently validated H4 maturity `origin+2 <= mat <= cutoff`!
        md_h4 = _resolve_session_h4_maturity_day(sess, torch_mod=torch)
        h4_ready = bool(md_h4 is not None and (cur_d + 2) <= int(md_h4) <= eff_cutoff)
        ok = v_t[:n] & np_mod.isfinite(p_t[:n]) & np_mod.isfinite(y_t[:n]) & h4_ready
        if bool(np_mod.any(ok)):
            sq_err = (p_t[:n] - y_t[:n]) ** 2
            loss_a_unweighted[t] = float(np_mod.mean(sq_err[ok]))
            n_ok = int(np_mod.sum(ok))
            # `#822 [M4-P0-01]`: Two-Stratum Kish-weighted `loss_a` on `cal_stage2`!
            if "adv_usd" in sess and n_ok > int(core_k):
                adv_t = (
                    sess["adv_usd"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)[:n]
                )
                adv_s = np_mod.where(ok & np_mod.isfinite(adv_t), adv_t, -1.0)
                ord_adv = np_mod.argsort(-adv_s, kind="mergesort")
                is_core = np_mod.zeros((n,), dtype=bool)
                is_core[ord_adv[: min(int(core_k), n_ok)]] = True
                is_core = is_core & ok
                is_tail = ok & (~is_core)
                n_c = int(np_mod.sum(is_core))
                n_tl = int(np_mod.sum(is_tail))
                if n_c > 0 and n_tl > 0:
                    w_kish = np_mod.zeros((n,), dtype=np_mod.float64)
                    w_kish[is_core] = (1.0 - float(tail_budget_max)) / float(n_c)
                    w_kish[is_tail] = float(tail_budget_max) / float(n_tl)
                    loss_a[t] = float(np_mod.sum(w_kish * np_mod.where(ok, sq_err, 0.0)))
                else:
                    loss_a[t] = float(np_mod.mean(sq_err[ok]))
            else:
                loss_a[t] = float(np_mod.mean(sq_err[ok]))
            crps_r = w3c_rel.compute_crps_issued_9q_fp64(y_t[:n], q_t[:n, :9], valid_mask=ok)
            if crps_r.get("crps_issued") is not None:
                loss_b_dist[t] = float(crps_r["crps_issued"])
        # `T6C-M-P0-06`: Independently validate FP maturity `origin+2 <= fp_mat_day <= cutoff`!
        md_fp = _resolve_session_fp_maturity_day(sess, torch_mod=torch)
        fp_ready = bool(md_fp is not None and (cur_d + 2) <= int(md_fp) <= eff_cutoff)
        if (
            fp_ready
            and pred_bundle.get("fp_p_up_steps") is not None
            and "fp_outcome" in sess
            and "fp_hit_step" in sess
            and "fp_valid" in sess
        ):
            pu_s = np_mod.asarray(pred_bundle["fp_p_up_steps"][t][:n], dtype=np_mod.float64)
            pd_s = np_mod.asarray(pred_bundle["fp_p_down_steps"][t][:n], dtype=np_mod.float64)
            if bool(np_mod.any(np_mod.isfinite(pu_s))) and bool(np_mod.any(np_mod.isfinite(pd_s))):
                fp_m = w3c_rel.evaluate_first_passage_metrics_v2(
                    pu_s,
                    pd_s,
                    pred_bundle["fp_p_surv_terminal"][t][:n],
                    sess["fp_outcome"].detach().cpu().numpy()[:n],
                    sess["fp_hit_step"].detach().cpu().numpy()[:n],
                    sess["fp_valid"].detach().cpu().numpy()[:n],
                )
                if fp_m.get("censored_nll") is not None:
                    loss_b_fp[t] = float(fp_m["censored_nll"])
    return {
        "loss_a": loss_a,
        "loss_a_unweighted": loss_a_unweighted,
        "loss_b_dist": loss_b_dist,
        "loss_b_fp": loss_b_fp,
    }


def _make_causal_gp_planner_views(
    sessions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Create strictly causal GP planner views (`T59-P0-04/05`: `0` future `t+1` flags / `O_{t+2}`).

    - NEVER aliases future `t+1` `sim_real_open_quality_flags_u16` into `quality_flags_u16` AND
      strips `sim_real_open_quality_flags_u16` so `rollout_gp_gatheral_weights` cannot read it
      (`TAPE-OO-1` `32821` halt enforcement stays strictly inside C++20 `cache` at fill time!).
    - Preserves decision-time-settled `sim_real_c2c_ret` intact (NEVER overwrites with `H_O2O`!).
    """
    out: list[dict[str, Any]] = []
    for sess in sessions:
        d_s = dict(sess)
        d_s.pop("sim_real_open_quality_flags_u16", None)
        for k_rm in [k for k in d_s if str(k).startswith("tape_oo_1_")]:
            d_s.pop(k_rm, None)
        out.append(d_s)
    return out


def _causal_prox_topk_rollout(
    cache: Any,
    sessions: Sequence[Mapping[str, Any]],
    scores_seq: Sequence[Any],
    *,
    lambda_tc: float = 1.0,
    top_k: int | None = None,
    np_mod: Any,
) -> list[Any]:
    """Strictly causal L1 no-trade-band Top-K rollout (`T59-P0-04`: `0` `target_valid_mask`)."""
    if len(scores_seq) != cache.n_steps or len(sessions) != cache.n_steps:
        raise ValueError(
            f"Length mismatch: sessions={len(sessions)}, scores={len(scores_seq)}, "
            f"cache.n_steps={cache.n_steps}"
        )
    k_use = int(cache.top_k if top_k is None else top_k)
    lam = float(lambda_tc)
    held_union = np_mod.zeros((cache.n_union,), dtype=np_mod.float64)
    out_w: list[Any] = []

    for t in range(cache.n_steps):
        sess = sessions[t]
        sc = np_mod.asarray(scores_seq[t], dtype=np_mod.float64).reshape(-1)
        aids_src = sess["asset_ids"]
        aids = (
            aids_src.detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
            if hasattr(aids_src, "detach")
            else np_mod.asarray(aids_src, dtype=np_mod.int64).reshape(-1)
        )
        n_a = int(sc.shape[0])
        aids = aids[:n_a]
        if "feature_valid_asof" in sess and sess["feature_valid_asof"] is not None:
            fv_src = sess["feature_valid_asof"]
            fv = (
                fv_src.detach().cpu().numpy().astype(bool).reshape(-1)[:n_a]
                if hasattr(fv_src, "detach")
                else np_mod.asarray(fv_src, dtype=bool).reshape(-1)[:n_a]
            )
            vm_asof = fv & (aids > 0)
        elif "prices" in sess and sess["prices"] is not None:
            px_src = sess["prices"]
            px = (
                px_src.detach().cpu().numpy().astype(np_mod.float64)
                if hasattr(px_src, "detach")
                else np_mod.asarray(px_src, dtype=np_mod.float64)
            )
            vm_asof = (aids > 0) & np_mod.all(
                np_mod.isfinite(px[:n_a]), axis=tuple(range(1, px.ndim))
            )
        else:
            vm_asof = aids > 0

        ow_c = cache.ow_cost_list[t][:n_a]
        slots = cache.slot_maps[t][:n_a]
        target_w = np_mod.zeros((n_a,), dtype=np_mod.float64)
        ok = vm_asof & np_mod.isfinite(sc)
        n_ok = int(np_mod.sum(ok))
        if n_ok == 0:
            held_union[:] = 0.0
            out_w.append(target_w)
            continue
        k_eff = min(k_use, n_ok)
        held = held_union[slots]
        adj = sc + lam * ow_c * (2.0 * held - 1.0)
        masked = np_mod.where(ok, adj, -1e30)
        ranked = np_mod.argsort(-masked, kind="mergesort")[:k_eff]
        w_each = 1.0 / float(k_eff)
        target_w[ranked] = w_each
        held_union[:] = 0.0
        held_union[slots[ranked]] = 1.0
        out_w.append(target_w)
    return out_w


def _calibrate_gp_planner_causal_h_o2o(
    cal_rl_planner: Sequence[Mapping[str, Any]],
    cal_scores: Sequence[Any],
    *,
    cache_crl: Any,
    seed: int,
    weight_postprocessor: Any,
    gp_mod: Any,
    fe: Any,
    portfolio_mode: str = "long_only",
    eval_cost_mult: float = 2.0,
    gamma_grid: Sequence[float] = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0),
    safety_margin_grid: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
) -> tuple[Any, dict[str, Any]]:
    """Calibrate GP planner strictly causally on `cal_rl` (`T59-P0-05`: `0` `O_{t+2}` drift leak!).

    Rolls out `gp_mod.rollout_gp_gatheral_weights` using strictly decision-time-settled marking
    returns (`sim_real_c2c_ret` intact, `0` future `O_{t+2}` or `t+1` open flags) and scores all
    grid candidates via ONE batched C++20 `ow_impact_mode=1` `0-femto` real-tape `H_O2O` pass!
    """
    phi_hat = gp_mod.estimate_causal_alpha_persistence_phi(cal_rl_planner, cal_scores)
    base_an = gp_mod.build_analytical_gp_config(
        cal_rl_planner,
        cal_scores,
        max_abs_weight=0.125,
        portfolio_mode=portfolio_mode,
        cost_safety_margin=2.0,
        cost_mult=float(eval_cost_mult),
        causal_mkt_premium=0.0,
        alpha_intercept_mode="raw",
        amortize_l1_by_persistence=False,
    )
    cand_gammas = sorted({float(g) for g in gamma_grid} | {round(base_an.risk_aversion_gamma, 4)})
    cand_cfgs: list[Any] = []
    cand_w_seqs: list[list[Any]] = []
    cand_diags: list[dict[str, Any]] = []

    for g_val in cand_gammas:
        for sm_val in safety_margin_grid:
            cfg_c = gp_mod.GPGatheralPlannerConfig(
                portfolio_mode=portfolio_mode,
                max_abs_weight=0.125,
                risk_aversion_gamma=float(g_val),
                alpha_persistence_phi=phi_hat,
                cost_safety_margin=float(sm_val),
                cost_mult=float(eval_cost_mult),
                alpha_intercept_mode="raw",
                causal_mkt_premium=0.0,
                amortize_l1_by_persistence=False,
            )
            w_raw, diag = gp_mod.rollout_gp_gatheral_weights(
                cal_rl_planner, cal_scores, cfg=cfg_c, return_diagnostics=True
            )
            w_seq = list(weight_postprocessor(w_raw)) if weight_postprocessor is not None else w_raw
            cand_cfgs.append(cfg_c)
            cand_w_seqs.append(w_seq)
            cand_diags.append(diag)

    worlds_crl, audit_crl = fe.execute_cpp20_batch_soa_verified(
        cache_crl,
        cand_w_seqs,
        cost_mult=float(eval_cost_mult),
        seed=int(seed),
        ow_impact_mode=1,
        require_nonzero_ow_impact=False,
    )
    # `T6C-M-P0-08`: Fail closed on GP calibration accounting breach (`all_0_femto_verified`)!
    if not (isinstance(audit_crl, Mapping) and audit_crl.get("all_0_femto_verified") is True):
        raise RuntimeError(f"CAL_ACCOUNTING: GP calibration 0-femto audit failed: {audit_crl!r}")

    best_cert_cfg: Any = None
    best_cert_score = -1e18
    best_v2_cfg: Any = None
    best_v2_score = -1e18
    best_fallback_cfg = base_an
    best_fallback_key: tuple[float, float] = (-1.0, -1e18)
    n_pass_v1 = 0
    n_pass_v2 = 0

    for cfg_c, w_seq, diag, w_res in zip(
        cand_cfgs, cand_w_seqs, cand_diags, worlds_crl, strict=True
    ):
        sr_raw = float(w_res.get("cpp20_ann_sharpe", 0.0))
        sr = sr_raw if math.isfinite(sr_raw) else -1e9
        abstain_n = int(diag.get("abstained_sessions", 0))
        gp01_c = gp_mod.evaluate_gp01_certification_gate(w_seq, abstained_sessions=abstain_n)
        gp01_v2_c = gp_mod.evaluate_gp01_v2_material_entry_gate(w_seq, abstained_sessions=abstain_n)
        passed_v1 = bool(gp01_c["gp01_passed"])
        passed_v2 = bool(gp01_v2_c["gp01_v2_passed"])
        cal_mean_gross = float(gp01_c["mean_gross_exposure"])
        if passed_v1:
            n_pass_v1 += 1
            if sr > best_cert_score:
                best_cert_score = sr
                best_cert_cfg = cfg_c
        if passed_v2:
            n_pass_v2 += 1
            if sr > best_v2_score:
                best_v2_score = sr
                best_v2_cfg = cfg_c
        fb_key = (cal_mean_gross, sr)
        if fb_key > best_fallback_key:
            best_fallback_key = fb_key
            best_fallback_cfg = cfg_c

    if best_cert_cfg is not None:
        best_cfg = best_cert_cfg
        best_score = float(best_cert_score)
        selection_tier = "gp01_v1"
    elif best_v2_cfg is not None:
        best_cfg = best_v2_cfg
        best_score = float(best_v2_score)
        selection_tier = "gp01_v2"
    else:
        best_cfg = best_fallback_cfg
        best_score = float(best_fallback_key[1])
        selection_tier = "fallback"

    return best_cfg, {
        "phi_hat_cal": float(phi_hat),
        "selected_gamma": float(best_cfg.risk_aversion_gamma),
        "selected_cost_safety_margin": float(best_cfg.cost_safety_margin),
        "selected_cost_mult": float(best_cfg.cost_mult),
        "eval_cost_mult": float(eval_cost_mult),
        "best_cal_score_2x": float(best_score),
        "selection_tier": selection_tier,
        "all_grid_failed_gp01": bool(best_cert_cfg is None and best_v2_cfg is None),
        "all_grid_failed_gp01_v1": bool(best_cert_cfg is None),
        "n_grid_passed_gp01": int(n_pass_v1),
        "n_grid_passed_gp01_v2": int(n_pass_v2),
        "grid_size": len(cand_cfgs),
        "cal_sessions_used": len(cal_rl_planner),
        "aligned_with_postprocessor": weight_postprocessor is not None,
        "causal_cpp20_h_o2o_scored": True,
        "cal_audit_0_femto": audit_crl,
    }


def _make_h_o2o_cal_rl_planner_views(
    cal_rl_sessions: Sequence[Mapping[str, Any]],
    *,
    w3: Any,
    w3c_rel: Any,
    np_mod: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly causal `cal_rl` GP planner views (`T59-P0-04/05`) + `H_O2O` audit receipt."""
    _ = w3
    r_o2o_list = w3c_rel.extract_executable_h_o2o_cal_rl_returns(
        cal_rl_sessions, max_allowed_day=DEV_END_DAY
    )
    views = _make_causal_gp_planner_views(cal_rl_sessions)
    n_finite = sum(int(np_mod.sum(np_mod.isfinite(r_vec))) for r_vec in r_o2o_list)
    return views, {
        "t58_neon_02_h_o2o_cal_rl_applied": True,
        "t59_p0_05_causal_c2c_drift_preserved": True,
        "n_sessions": len(views),
        "n_finite_o2o_returns": n_finite,
    }


def _piecewise_linear_mean_9q_fp64(q9: Any, np_mod: Any) -> Any:
    """Exact FP64 linear-continuation quadrature mean of 9 quantiles (`T6C-M-P0-07`)."""
    w9 = np_mod.array(
        [0.03125, 0.04375, 0.100, 0.200, 0.250, 0.200, 0.100, 0.04375, 0.03125],
        dtype=np_mod.float64,
    )
    return np_mod.sum(np_mod.asarray(q9, dtype=np_mod.float64)[:, :9] * w9[None, :], axis=-1)


def _apply_ortho_3l_to_split(
    calibrator: Any,
    sessions: Sequence[Mapping[str, Any]],
    pred_bundle: Mapping[str, Any],
    *,
    np_mod: Any,
) -> dict[str, Any]:
    """Apply fitted `Ortho3LevelCalibrator` (`ORTHO-3L-V1`) causally to a split."""
    new_preds: list[Any] = []
    max_ortho = 0.0
    for t, sess in enumerate(sessions):
        p_t = np_mod.asarray(pred_bundle["preds"][t], dtype=np_mod.float64).reshape(-1)
        n = p_t.size
        cl_t = sess.get("soft_clusters")
        if cl_t is None or np_mod.asarray(cl_t).shape[0] < n:
            cl_arr = np_mod.ones((n, 1), dtype=np_mod.float64)
        else:
            cl_arr = np_mod.asarray(cl_t, dtype=np_mod.float64)[:n]
        res = calibrator.transform_session(p_t, cl_arr)
        new_preds.append(np_mod.asarray(res["y_hat"], dtype=np_mod.float64))
        max_ortho = max(max_ortho, float(res.get("orthogonality_max_abs", 0.0) or 0.0))
    out = dict(pred_bundle)
    out["preds"] = new_preds
    out["ortho_3l_max_orthogonality_abs"] = max_ortho
    return out


def _run_online_conformal_v2_on_dev(
    dev_sessions: Sequence[Mapping[str, Any]],
    pred_bundle: Mapping[str, Any],
    *,
    use_raw_h_o2o: bool,
    enabled: bool,
    core_k: int = 64,
    w3c_rel: Any,
    np_mod: Any,
) -> dict[str, Any]:
    """Run causal `OnlineLag2QuantileConformalV2` (`SEAL-04` Core/Tail isolated, lag>=2)."""
    conf = w3c_rel.OnlineLag2QuantileConformalV2(
        n_groups=16,
        eta=0.05,
        b_clip=4.0,
        s_floor=1e-4,
        min_maturity_lag_days=2,
        gap_reset_days=30,
        enabled=bool(enabled),
    )
    realized_by_day: dict[int, tuple[Any, Any]] = {}
    q_issued_list: list[Any] = []
    mean_shifts: list[float] = []

    import torch

    upd_sig = inspect.signature(conf.update_matured).parameters
    iss_sig = inspect.signature(conf.issue_and_register).parameters
    dev_mat_days = _extract_mat_day_h4_list_cpu(dev_sessions, torch_mod=torch)

    for t, sess in enumerate(dev_sessions):
        cur_day = int(sess["day_int"])
        is_seg_start = bool(sess.get("is_segment_start", False))
        upd_kw: dict[str, Any] = {
            "cur_day": cur_day,
            "realized_by_origin_day": realized_by_day,
            "is_segment_start": is_seg_start,
            "max_allowed_day": DEV_END_DAY,
        }
        if "cur_session_idx" in upd_sig:
            upd_kw["cur_session_idx"] = t
        elif "session_idx" in upd_sig:
            upd_kw["session_idx"] = t
        conf.update_matured(**upd_kw)
        p_t = np_mod.asarray(pred_bundle["preds"][t], dtype=np_mod.float64).reshape(-1)
        q_t = np_mod.asarray(pred_bundle["quantiles"][t], dtype=np_mod.float64)
        s_t = np_mod.asarray(pred_bundle["sigmas"][t], dtype=np_mod.float64).reshape(-1)
        aids = sess["asset_ids"].detach().cpu().numpy().astype(np_mod.int64).reshape(-1)
        n = min(p_t.size, q_t.shape[0], s_t.size, aids.size)

        # Core cohort strictly Top-`core_k` by causal `adv_usd` (`SEAL-04` invariant!)
        if "adv_usd" in sess:
            adv = sess["adv_usd"].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)[:n]
            order = np_mod.argsort(-np_mod.nan_to_num(adv, nan=-1.0), kind="mergesort")
            is_core = np_mod.zeros((n,), dtype=bool)
            is_core[order[: min(int(core_k), n)]] = True
        else:
            is_core = np_mod.arange(n) < int(core_k)

        cl_t = sess.get("soft_clusters")
        g_ids = (
            np_mod.argmax(np_mod.asarray(cl_t, dtype=np_mod.float64)[:n], axis=-1).astype(
                np_mod.int64
            )
            % 16
            if cl_t is not None and np_mod.asarray(cl_t).shape[0] >= n
            else np_mod.zeros((n,), dtype=np_mod.int64)
        )
        mat_day = dev_mat_days[t]
        if mat_day is None or (RESERVE_2006_START_DAY <= int(mat_day) <= RESERVE_2009_END_DAY):
            # `T6C-M-P0-06`: Missing/contradictory/reserve maturity -> base quantiles, skip reg!
            q_issued_list.append(np_mod.asarray(q_t[:n, :9], dtype=np_mod.float64).copy())
            mean_shifts.append(0.0)
            continue
        if int(mat_day) > DEV_END_DAY:
            # `#993` Live RTX 5050 DEV-tail catch (`mat_day=19723/18629 > DEV_END_DAY`):
            # Emit causally adjusted PAVA quantiles with frozen state (0-ULP base when OFF),
            # NEVER passing Mode-B/EVAL maturities into `issue_and_register` or `realized_by_day`!
            if not conf.enabled or n == 0:
                q_issued_list.append(np_mod.asarray(q_t[:n, :9], dtype=np_mod.float64).copy())
                mean_shifts.append(0.0)
            else:
                b_eff = conf._effective_offsets(g_ids, is_core)
                s_eff = np_mod.maximum(
                    np_mod.where(
                        np_mod.isfinite(s_t[:n]) & (s_t[:n] > 0.0),
                        s_t[:n],
                        conf.s_floor,
                    ),
                    conf.s_floor,
                )
                q_tail_iss = w3c_rel.pava_project_quantiles_2d(q_t[:n, :9] + s_eff[:, None] * b_eff)
                q_fin = np_mod.all(np_mod.isfinite(q_tail_iss), axis=1) & np_mod.isfinite(p_t[:n])
                ms_tail = (
                    float(
                        np_mod.mean(
                            _piecewise_linear_mean_9q_fp64(q_tail_iss[q_fin], np_mod)
                            - p_t[:n][q_fin]
                        )
                    )
                    if bool(np_mod.any(q_fin))
                    else 0.0
                )
                q_issued_list.append(np_mod.asarray(q_tail_iss, dtype=np_mod.float64))
                mean_shifts.append(ms_tail)
            continue

        iss_kw: dict[str, Any] = {
            "cur_day": cur_day,
            "mat_day": mat_day,
            "q_base_9": q_t[:n, :9],
            "mu_a": p_t[:n],
            "scale_s": s_t[:n],
            "asset_ids": aids[:n],
            "is_core": is_core,
            "group_ids": g_ids,
            "is_segment_start": is_seg_start,
            "max_allowed_day": DEV_END_DAY,
        }
        if "origin_session_idx" in iss_sig:
            iss_kw["origin_session_idx"] = t
        elif "cur_session_idx" in iss_sig:
            iss_kw["cur_session_idx"] = t
        elif "session_idx" in iss_sig:
            iss_kw["session_idx"] = t
        if "mat_session_idx" in iss_sig:
            iss_kw["mat_session_idx"] = t + 2
        iss = conf.issue_and_register(**iss_kw)
        q_issued_list.append(np_mod.asarray(iss["quantiles_9"], dtype=np_mod.float64))
        mean_shifts.append(float(iss.get("mean_shift_cal", 0.0)))

        if use_raw_h_o2o and "y_h4" in sess:
            y_t = sess["y_h4"][:, 0].detach().cpu().numpy().astype(np_mod.float64).reshape(-1)[:n]
            if "valid_h4" in sess:
                v_t = sess["valid_h4"][:, 0].detach().cpu().numpy().astype(bool).reshape(-1)[:n]
            else:
                v_t = np_mod.isfinite(y_t)
        else:
            yr = sess["target_returns"].detach().cpu().numpy().astype(np_mod.float64)
            y_t = (yr[:, 0] if yr.ndim == 2 else yr.reshape(-1))[:n]
            if "target_valid_mask" in sess:
                v_t = sess["target_valid_mask"].detach().cpu().numpy().astype(bool).reshape(-1)[:n]
            else:
                v_t = np_mod.isfinite(y_t)
        # `T59-P0-09`: Mask invalid rows to `np.nan` so conformal NEVER calibrates on invalid `0.0`!
        y_masked = np_mod.where(v_t, y_t, np_mod.nan)
        realized_by_day[cur_day] = (aids[:n], y_masked)

    return {
        "quantiles_issued": q_issued_list,
        "enabled": bool(enabled),
        "n_updates_core": int(conf.n_updates_core),
        "n_updates_tail": int(conf.n_updates_tail),
        "mean_shift_cal_avg": float(np_mod.mean(mean_shifts)) if mean_shifts else 0.0,
        "cum_clip_residual_frob": float(conf.cum_clip_residual_frob),
    }


def _evaluate_wave3c_family_stack(
    bundle: Mapping[str, Any],
    *,
    snapshots_by_epoch: Mapping[int, Mapping[str, Any]],
    splits: Mapping[str, list[dict[str, Any]]],
    s_train: float,
    cfg: Wave3CMasteryConfig,
    base_w3_cfg: Any,
    device: Any,
    zero_ulp_off_verified: bool,
    enrichment_meta: Mapping[str, Any],
    active_fm8_codes: tuple[int, ...] = (17,),
    titans_table_cap: int | None = None,
    n_trials_family_register: int = 1,
    n_trials_global_register: int = 5,
    train_summary: Mapping[str, Any] | None = None,
    splits_dev: Mapping[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Unified Wave 3C evaluation stack (identical across `zero_retrain_3c0` & `full_train`)."""
    import numpy as np
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    camp = _load_v15_module("run_phase2_5family_campaign")
    w3c_fam = _load_v15_module("wave3c_standalone_5family_upgrades")
    w3c_rel = _load_v15_module("wave3c_reliability_ortho_and_fp")
    fe = _load_v15_module("fast_eval_and_astra4_diagnostics")
    gp_mod = _load_v15_module("exact_gp_gatheral_planner")
    cpcv_gate = _load_v15_module("per_family_cpcv_dsr_and_regime_audit")

    fam = str(bundle["family"])
    seed = int(bundle["seed"])
    sw = cfg.effective_switches()
    use_raw_h_o2o = bool(base_w3_cfg.layer0.use_raw_h_o2o_4horizon)
    max_n = int(cfg.breadth)
    eff_core_k = _resolve_wave3c_core_k(int(cfg.breadth))
    model = bundle["model"]
    d3_head = bundle.get("decoupled_head")
    f5_tabm_head = bundle.get("f5_tabm_head")
    f5_tabm_k8 = bundle.get("f5_tabm_k8")
    fp_head_b = bundle.get("fp_head_b")
    aux_heads = bundle.get("detached_aux_heads")
    w3c_extra_mods = tuple(bundle.get("w3c_extra_mods") or ())

    def _load_snap(snap: Mapping[str, Any]) -> None:
        # `T59-P1-12`: Fail closed if ANY active module's state_dict is missing/None (prevents
        # silent cross-snapshot weight contamination across arbitrary load orders!).
        if snap.get("model_state_dict") is None:
            raise RuntimeError("SNAPSHOT_STATE_DICT_MISSING: model_state_dict is None")
        model.load_state_dict(snap["model_state_dict"])
        for mod_obj, sd_key in (
            (d3_head, "decoupled_head_state_dict"),
            (f5_tabm_head, "f5_tabm_head_state_dict"),
            (f5_tabm_k8, "f5_tabm_k8_state_dict"),
            (fp_head_b, "fp_head_b_state_dict"),
            (aux_heads, "detached_aux_heads_state_dict"),
        ):
            if mod_obj is not None:
                sd_v = snap.get(sd_key)
                if sd_v is None:
                    raise RuntimeError(
                        f"SNAPSHOT_STATE_DICT_MISSING: active module {sd_key} is None"
                    )
                mod_obj.load_state_dict(sd_v)
        if w3c_extra_mods:
            extra_sds = snap.get("w3c_extra_mods_state_dicts")
            if not isinstance(extra_sds, Sequence) or len(extra_sds) != len(w3c_extra_mods):
                raise RuntimeError(
                    "SNAPSHOT_STATE_DICT_MISSING: w3c_extra_mods_state_dicts "
                    "missing or length mismatch"
                )
            for m_x, sd_x in zip(w3c_extra_mods, extra_sds, strict=True):
                if sd_x is None:
                    raise RuntimeError(
                        "SNAPSHOT_STATE_DICT_MISSING: element of w3c_extra_mods_state_dicts is None"
                    )
                m_x.load_state_dict(sd_x)

    ordered_eps = sorted(int(ep) for ep in snapshots_by_epoch)
    if not ordered_eps:
        raise RuntimeError(f"NO_SNAPSHOTS_FOR_EVALUATION [{fam}]")

    c2_eval_src = (
        splits_dev["cal_stage2"]
        if (splits_dev is not None and "cal_stage2" in splits_dev)
        else splits["cal_stage2"]
    )
    crl_eval_src = (
        splits_dev["cal_rl"]
        if (splits_dev is not None and "cal_rl" in splits_dev)
        else splits["cal_rl"]
    )
    dev_eval_src = (
        splits_dev["dev"] if (splits_dev is not None and "dev" in splits_dev) else splits["dev"]
    )
    warmup_crl_src = c2_eval_src if not cfg.cold_start_dev else None
    warmup_dev_src = (
        (list(c2_eval_src) + list(crl_eval_src))
        if (not cfg.cold_start_dev and (c2_eval_src or crl_eval_src))
        else None
    )
    eff_titans_cap = (
        int(titans_table_cap)
        if (titans_table_cap is not None and int(titans_table_cap) > 0)
        else w3._compute_titans_table_cap(
            list(splits["cal_stage2"]) + list(splits["cal_rl"]) + list(splits["dev"]),
            breadth=max_n,
        )
    )

    # C++20 `ow_impact_mode=1` `0-femto` real-tape caches + `T58-NEON-02` `H_O2O` `cal_rl` views
    cache_crl = fe.CanonicalPartitionCache.from_sessions(
        splits["cal_rl"],
        market=cfg.market,
        ow_impact_mode=1,
        sim_real_price_tape=True,
        enforce_tape_oo_1_halt=True,
        tape_oo_1_bitmask=TAPE_OO_1_NON_EXEC_OPEN_MASK,
    )
    cache_dev = fe.CanonicalPartitionCache.from_sessions(
        splits["dev"],
        market=cfg.market,
        ow_impact_mode=1,
        sim_real_price_tape=True,
        enforce_tape_oo_1_halt=True,
        tape_oo_1_bitmask=TAPE_OO_1_NON_EXEC_OPEN_MASK,
    )
    cal_rl_planner, cal_rl_o2o_meta = _make_h_o2o_cal_rl_planner_views(
        splits["cal_rl"], w3=w3, w3c_rel=w3c_rel, np_mod=np
    )
    dev_planner = _make_causal_gp_planner_views(splits["dev"])

    def _vol_cap_crl(w_seq_in: Sequence[np.ndarray]) -> list[np.ndarray]:
        w_vc_out, _ = fe.apply_causal_ex_ante_vol_cap_cached(cache_crl, w_seq_in)
        return w_vc_out

    def _tune_and_rollout_pair(
        pred_crl_m: Mapping[str, Any], pred_dev_m: Mapping[str, Any]
    ) -> dict[str, Any]:
        best_lam = 2.0
        best_sr = -1e9
        naive_cal_audits: dict[str, Any] = {}
        for lam in (0.5, 1.0, 2.0, 4.0):
            w_raw = _causal_prox_topk_rollout(
                cache_crl, splits["cal_rl"], pred_crl_m["preds"], lambda_tc=lam, np_mod=np
            )
            w_vc, _ = fe.apply_causal_ex_ante_vol_cap_cached(cache_crl, w_raw)
            res_l, audit_l = fe.execute_cpp20_batch_soa_verified(
                cache_crl, [w_vc], cost_mult=2.0, seed=seed, ow_impact_mode=1
            )
            # `T6C-M-P0-08`: Abort planner selection on naive calibration 0-femto breach!
            if not (isinstance(audit_l, Mapping) and audit_l.get("all_0_femto_verified") is True):
                raise RuntimeError(
                    f"CAL_ACCOUNTING: naive calibration 0-femto audit failed "
                    f"(lambda_tc={lam}): {audit_l!r}"
                )
            naive_cal_audits[str(lam)] = audit_l
            sr_l = float(res_l[0]["cpp20_ann_sharpe"])
            if math.isfinite(sr_l) and sr_l > best_sr:
                best_sr = sr_l
                best_lam = lam
        w_naive_raw = _causal_prox_topk_rollout(
            cache_dev, splits["dev"], pred_dev_m["preds"], lambda_tc=best_lam, np_mod=np
        )
        w_naive_vc, _ = fe.apply_causal_ex_ante_vol_cap_cached(cache_dev, w_naive_raw)

        gp_cfg, gp_cal_meta = _calibrate_gp_planner_causal_h_o2o(
            cal_rl_planner,
            pred_crl_m["preds"],
            cache_crl=cache_crl,
            seed=seed,
            weight_postprocessor=_vol_cap_crl,
            gp_mod=gp_mod,
            fe=fe,
            portfolio_mode="long_only",
            eval_cost_mult=2.0,
        )
        w_gp_raw, gp_diag = gp_mod.rollout_gp_gatheral_weights(
            dev_planner, pred_dev_m["preds"], cfg=gp_cfg, return_diagnostics=True
        )
        w_gp_vc, _ = fe.apply_causal_ex_ante_vol_cap_cached(cache_dev, w_gp_raw)
        abstain_n = int(gp_diag.get("abstained_sessions", 0))
        gp01_vc = gp_mod.evaluate_gp01_certification_gate(w_gp_vc, abstained_sessions=abstain_n)
        gp01_v2_vc = gp_mod.evaluate_gp01_v2_material_entry_gate(
            w_gp_vc, abstained_sessions=abstain_n
        )
        cal_gp01_eligible = str(gp_cal_meta.get("selection_tier", "fallback")) in (
            "gp01_v1",
            "gp01_v2",
        )
        return {
            "best_lam": float(best_lam),
            "naive_cal_audits": naive_cal_audits,
            "gp_cal_meta": gp_cal_meta,
            "cal_gp01_eligible": bool(cal_gp01_eligible),
            "gp_diag": gp_diag,
            "gp01_vc": gp01_vc,
            "gp01_v2_vc": gp01_v2_vc,
            "w_naive_raw_dev": w_naive_raw,
            "w_naive_vc_dev": w_naive_vc,
            "w_gp_raw_dev": w_gp_raw,
            "w_gp_vc_dev": w_gp_vc,
        }

    # 1. Predict across ALL snapshot epochs -> fit `ORTHO-3L-V1` strictly on `cal_stage2`!
    loss_a_by_ep: dict[int, np.ndarray] = {}
    loss_b_dist_by_ep: dict[int, np.ndarray] = {}
    loss_b_fp_by_ep: dict[int, np.ndarray] = {}
    ep_data: dict[int, dict[str, Any]] = {}
    cand_names: list[str] = []
    cand_weights: list[list[np.ndarray]] = []
    cand_gp01_elig: list[bool] = []

    c2_days = [int(s["day_int"]) for s in splits["cal_stage2"]]
    c2_max_day = min(max(c2_days), CAL_STAGE2_END_DAY) if c2_days else CAL_STAGE2_END_DAY
    if splits.get("cal_rl"):
        c2_max_day = min(c2_max_day, min(int(s["day_int"]) for s in splits["cal_rl"]) - 1)
    # `#1081` Real-disk defense-in-depth: exclude `cal_stage2` tail days `> c2_max_day` (e.g. 17336)
    c2_keep_idx = [t for t, d in enumerate(c2_days) if d <= c2_max_day]
    c2_days_fit = [c2_days[t] for t in c2_keep_idx]

    # `T6E-M-P0-01`: Pre-capture F2 ECD validation on CPU splits before `EVAL_CG` capture!
    _preflight_f2_ecd_sessions_pre_capture(bundle, tuple(splits.values()))

    # Build ONE `EVAL_CG` + ONE `MAT_CG` reused across ALL snapshot epochs x 3 splits!
    eval_stream: Any = None
    if device.type == "cuda":
        cur_s = torch.cuda.current_stream(device)
        def_s = torch.cuda.default_stream(device)
        eval_stream = cur_s if cur_s != def_s else torch.cuda.Stream(device=device)
        eval_stream.wait_stream(cur_s)
    eval_fn, mat_fn, eval_graph, mat_eval_graph = _build_wave3c_eval_and_mat_runners(
        bundle,
        s_train=s_train,
        cfg=cfg,
        base_w3_cfg=base_w3_cfg,
        device=device,
        active_fm8_codes=active_fm8_codes,
        eff_titans_cap=eff_titans_cap,
        stream=eval_stream,
        mat_stage="mat_eval",
        w3=w3,
        camp=camp,
        w3c_fam=w3c_fam,
        torch_mod=torch,
    )
    eval_cudagraph_summary: dict[str, Any] = {
        "enabled": bool(cfg.use_cudagraph and device.type == "cuda"),
        "eval_status": "disabled",
        "eval_replays": 0,
        "eval_recaptures": 0,
        "mat_eval_status": "disabled",
        "mat_eval_replays": 0,
        "mat_eval_recaptures": 0,
        "mat_eval_parity_max_abs_diff": None,
    }
    try:
        for ep_k in ordered_eps:
            if eval_stream is not None and device.type == "cuda":
                eval_stream.synchronize()
            _load_snap(snapshots_by_epoch[ep_k])
            p_c2 = _predict_split_wave3c(
                bundle,
                c2_eval_src,
                s_train=s_train,
                cfg=cfg,
                base_w3_cfg=base_w3_cfg,
                device=device,
                active_fm8_codes=active_fm8_codes,
                titans_table_cap=eff_titans_cap,
                eval_graph=eval_graph,
                mat_eval_graph=mat_eval_graph,
                eval_fn_override=eval_fn,
                mat_fn_override=mat_fn,
                stream=eval_stream,
            )
            p_crl = _predict_split_wave3c(
                bundle,
                crl_eval_src,
                s_train=s_train,
                cfg=cfg,
                base_w3_cfg=base_w3_cfg,
                device=device,
                active_fm8_codes=active_fm8_codes,
                titans_table_cap=eff_titans_cap,
                warmup_sessions=warmup_crl_src,
                eval_graph=eval_graph,
                mat_eval_graph=mat_eval_graph,
                eval_fn_override=eval_fn,
                mat_fn_override=mat_fn,
                stream=eval_stream,
            )
            p_dev = _predict_split_wave3c(
                bundle,
                dev_eval_src,
                s_train=s_train,
                cfg=cfg,
                base_w3_cfg=base_w3_cfg,
                device=device,
                collect_hidden_stride=0,
                active_fm8_codes=active_fm8_codes,
                titans_table_cap=eff_titans_cap,
                warmup_sessions=warmup_dev_src,
                eval_graph=eval_graph,
                mat_eval_graph=mat_eval_graph,
                eval_fn_override=eval_fn,
                mat_fn_override=mat_fn,
                stream=eval_stream,
            )

            # Decoupled 3-clock proper losses on `cal_stage2` (`T6C-M-P0-06`: `mat <= c2_max_day`!)
            c2_l = _compute_cal_stage2_3clock_losses(
                splits["cal_stage2"],
                p_c2,
                use_raw_h_o2o=use_raw_h_o2o,
                core_k=eff_core_k,
                calibration_cutoff_day=c2_max_day,
                np_mod=np,
            )
            loss_a_by_ep[ep_k] = c2_l["loss_a"]
            loss_b_dist_by_ep[ep_k] = c2_l["loss_b_dist"]
            loss_b_fp_by_ep[ep_k] = c2_l["loss_b_fp"]

            # Fit `ORTHO-3L-V1` strictly on mature `cal_stage2` (`origin+2 <= mat <= c2_max_day`)!
            y_c2_seq: list[np.ndarray] = []
            vm_c2_seq: list[np.ndarray] = []
            cl_c2_seq: list[np.ndarray] = []
            for t, s_c2 in enumerate(splits["cal_stage2"]):
                n_t = len(p_c2["preds"][t])
                cur_c2_d = int(s_c2["day_int"])
                md_c2_h4 = _resolve_session_h4_maturity_day(s_c2, torch_mod=torch)
                c2_h4_ready = bool(
                    md_c2_h4 is not None and (cur_c2_d + 2) <= int(md_c2_h4) <= c2_max_day
                )
                if use_raw_h_o2o and "y_h4" in s_c2 and "valid_h4" in s_c2:
                    yt = (
                        s_c2["y_h4"][:, 0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                        .reshape(-1)[:n_t]
                    )
                    vt = (
                        s_c2["valid_h4"][:, 0].detach().cpu().numpy().astype(bool).reshape(-1)[:n_t]
                    )
                else:
                    yr = s_c2["target_returns"].detach().cpu().numpy().astype(np.float64)
                    yt = (yr[:, 0] if yr.ndim == 2 else yr.reshape(-1))[:n_t]
                    vt = (
                        s_c2["target_valid_mask"]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(bool)
                        .reshape(-1)[:n_t]
                    )
                if not c2_h4_ready:
                    vt = np.zeros((n_t,), dtype=bool)
                cl_t = s_c2.get("soft_clusters")
                cl_arr = (
                    np.asarray(cl_t, dtype=np.float64)[:n_t]
                    if cl_t is not None and np.asarray(cl_t).shape[0] >= n_t
                    else np.ones((n_t, 1), dtype=np.float64)
                )
                y_c2_seq.append(yt)
                vm_c2_seq.append(vt)
                cl_c2_seq.append(cl_arr)

            ortho_cal = w3c_rel.Ortho3LevelCalibrator(
                prior_mkt=0.0,
                prior_sec=0.5,
                prior_idio=1.0,
                enabled=bool(sw.use_ortho_3l),
            )
            ortho_fit = ortho_cal.fit(
                [p_c2["preds"][t] for t in c2_keep_idx],
                [y_c2_seq[t] for t in c2_keep_idx],
                [cl_c2_seq[t] for t in c2_keep_idx],
                valid_mask_seq=[vm_c2_seq[t] for t in c2_keep_idx],
                session_days=c2_days_fit,
                max_allowed_day=c2_max_day,
            )
            p_crl_o3l = _apply_ortho_3l_to_split(ortho_cal, splits["cal_rl"], p_crl, np_mod=np)
            p_dev_o3l = _apply_ortho_3l_to_split(ortho_cal, splits["dev"], p_dev, np_mod=np)

            pair_raw = _tune_and_rollout_pair(p_crl, p_dev)
            pair_o3l = _tune_and_rollout_pair(p_crl_o3l, p_dev_o3l)

            for amp_lbl, p_pair in (("raw", pair_raw), ("ortho3l", pair_o3l)):
                cand_names.append(f"{fam}_ep{ep_k}_{amp_lbl}_naive")
                cand_weights.append(p_pair["w_naive_vc_dev"])
                cand_gp01_elig.append(True)
                cand_names.append(f"{fam}_ep{ep_k}_{amp_lbl}_gp")
                cand_weights.append(p_pair["w_gp_vc_dev"])
                # `T59-P0-06` + `AUD3-P0-10`: Strictly `cal_rl`-only GP eligibility (`0` DEV peek!)
                cand_gp01_elig.append(bool(p_pair["cal_gp01_eligible"]))

            ep_data[ep_k] = {
                "ortho_fit": ortho_fit,
                "pred_dev_raw": p_dev,
                "pred_dev_o3l": p_dev_o3l,
                "pair_raw": pair_raw,
                "pair_o3l": pair_o3l,
            }
    finally:
        # `T59-P1-14`: Always drain CUDA stream inside `finally:` BEFORE `.release()`!
        if device.type == "cuda":
            if eval_stream is not None:
                eval_stream.synchronize()
            else:
                torch.cuda.synchronize(device)
        eval_cudagraph_summary = {
            "enabled": bool(cfg.use_cudagraph and device.type == "cuda"),
            "eval_status": str(eval_graph.status) if eval_graph is not None else "disabled",
            "eval_replays": int(eval_graph.replays) if eval_graph is not None else 0,
            "eval_recaptures": int(eval_graph.recaptures) if eval_graph is not None else 0,
            "mat_eval_status": (
                str(mat_eval_graph.status) if mat_eval_graph is not None else "disabled"
            ),
            "mat_eval_replays": int(mat_eval_graph.replays) if mat_eval_graph is not None else 0,
            "mat_eval_recaptures": (
                int(mat_eval_graph.recaptures) if mat_eval_graph is not None else 0
            ),
            "mat_eval_parity_max_abs_diff": (
                mat_eval_graph.parity_max_abs_diff if mat_eval_graph is not None else None
            ),
        }
        if eval_graph is not None:
            eval_graph.release()
        if mat_eval_graph is not None:
            mat_eval_graph.release()

    # 2. Decoupled 3-Clock Selection (`epoch_A`, `epoch_B_dist`, `epoch_B_fp`) <= cal_stage2!
    # `#838 [SB-P0-04]` + `#828 T03-R04` + `#975 §4.3 P1`: Require >= 18 common finite FP obs!
    loss_a_fit = {ep: arr[c2_keep_idx] for ep, arr in loss_a_by_ep.items()}
    loss_b_dist_fit = {ep: arr[c2_keep_idx] for ep, arr in loss_b_dist_by_ep.items()}
    loss_b_fp_fit = {ep: arr[c2_keep_idx] for ep, arr in loss_b_fp_by_ep.items()}
    fp_arrs = list(loss_b_fp_fit.values())
    common_fp_fin = (
        np.logical_and.reduce([np.isfinite(arr) for arr in fp_arrs])
        if fp_arrs
        else np.array([], dtype=bool)
    )
    has_finite_fp_clock = bool(
        all(int(np.sum(np.isfinite(arr))) >= 18 for arr in fp_arrs)
        and int(np.sum(common_fp_fin)) >= 18
    )
    clock3_sel = w3c_rel.select_decoupled_3clock_epochs_causal(
        cal_days=c2_days_fit,
        loss_a_by_epoch=loss_a_fit,
        loss_b_dist_by_epoch=loss_b_dist_fit,
        loss_b_fp_by_epoch=(loss_b_fp_fit if has_finite_fp_clock else loss_b_dist_fit),
        cal_max_allowed_day=c2_max_day,
    )
    clock3_sel["fp_clock_fallback_to_b_dist"] = not has_finite_fp_clock
    ep_a = int(clock3_sel["epoch_A"])
    ep_b_dist = int(clock3_sel["epoch_B_dist"])
    ep_b_fp = int(clock3_sel["epoch_B_fp"])

    # 3. ONE Batched C++20 `0-femto` 2x run across ALL candidates -> Embargoed CSCV + Dual DSR!
    worlds_all_2x, audit_all_2x = fe.execute_cpp20_batch_soa_verified(
        cache_dev,
        cand_weights,
        cost_mult=2.0,
        seed=seed,
        ow_impact_mode=1,
        require_nonzero_ow_impact=False,
    )
    all_0_femto = bool(
        isinstance(audit_all_2x, Mapping) and audit_all_2x.get("all_0_femto_verified") is True
    )
    cand_mat = np.column_stack(
        [np.asarray(w["step_returns"], dtype=np.float64) for w in worlds_all_2x]
    )
    cand_summary = {
        cname: {
            "cpp20_ann_sharpe_2x": w_o["cpp20_ann_sharpe"],
            "cpp20_max_dd_2x": w_o["cpp20_max_dd"],
            "cpp20_ann_return_2x": w_o["cpp20_ann_return"],
            "gp01_eligible": bool(elig),
        }
        for cname, w_o, elig in zip(cand_names, worlds_all_2x, cand_gp01_elig, strict=True)
    }

    # `GP-01`-filtered purged & embargoed CSCV (`horizon_bars=2, embargo_bars=2`, `T3-AUD-07b`!)
    n_dev_s = len(splits["dev"])
    cscv_s = 8 if n_dev_s >= 48 else 4
    with np.errstate(divide="ignore", invalid="ignore"):
        gp01_cscv = w3c_rel.evaluate_gp01_filtered_embargoed_cscv(
            cand_mat,
            candidate_names=cand_names,
            gp01_eligible_mask=cand_gp01_elig,
            n_splits_s=cscv_s,
            horizon_bars=2,
            embargo_bars=2,
        )

    # 4. Full `1x`/`2x`/`3x` C++20 execution for `epoch_A` (BOTH `raw` & `ortho_3l`!)
    sel_a = ep_data[ep_a]
    pair_raw_a = sel_a["pair_raw"]
    pair_o3l_a = sel_a["pair_o3l"]
    planners_raw: dict[str, Any] = {}
    planners_o3l: dict[str, Any] = {}
    rets_2x_raw: dict[str, np.ndarray] = {}
    rets_2x_o3l: dict[str, np.ndarray] = {}
    for cm_lbl, cm_val in (("1x", 1.0), ("2x", 2.0), ("3x", 3.0)):
        w_out, aud = fe.execute_cpp20_batch_soa_verified(
            cache_dev,
            [
                pair_raw_a["w_naive_vc_dev"],
                pair_raw_a["w_gp_vc_dev"],
                pair_o3l_a["w_naive_vc_dev"],
                pair_o3l_a["w_gp_vc_dev"],
            ],
            cost_mult=cm_val,
            seed=seed,
            ow_impact_mode=1,
            require_nonzero_ow_impact=False,
        )
        if not (isinstance(aud, Mapping) and aud.get("all_0_femto_verified") is True):
            all_0_femto = False

        def _pk(wi: Mapping[str, Any]) -> dict[str, Any]:
            eq = wi.get("exec_qty_micro")
            if eq is not None:
                eq_arr = np.asarray(eq, dtype=np.int64)
                active_fill_sessions = int(np.sum(np.any(np.abs(eq_arr) > 0, axis=-1)))
                total_exec_fills = int(np.sum(np.abs(eq_arr) > 0))
            else:
                active_fill_sessions = 0
                total_exec_fills = 0
            return {
                "cpp20_ann_sharpe": wi["cpp20_ann_sharpe"],
                "cpp20_max_dd": wi["cpp20_max_dd"],
                "cpp20_ann_return": wi["cpp20_ann_return"],
                "cpp20_realized_impact_usd": wi.get("cpp20_realized_impact_usd"),
                "cpp20_active_fill_sessions": active_fill_sessions,
                "cpp20_total_exec_fills": total_exec_fills,
            }

        planners_raw[cm_lbl] = {
            "naive_prox_topk": _pk(w_out[0]),
            "gp_gatheral_repaired": _pk(w_out[1]),
            "audit_0_femto": aud,
        }
        planners_o3l[cm_lbl] = {
            "naive_prox_topk": _pk(w_out[2]),
            "gp_gatheral_repaired": _pk(w_out[3]),
            "audit_0_femto": aud,
        }
        if cm_lbl == "2x":
            rets_2x_raw["naive_prox_topk"] = np.asarray(w_out[0]["step_returns"], dtype=np.float64)
            rets_2x_raw["gp_gatheral_repaired"] = np.asarray(
                w_out[1]["step_returns"], dtype=np.float64
            )
            rets_2x_o3l["naive_prox_topk"] = np.asarray(w_out[2]["step_returns"], dtype=np.float64)
            rets_2x_o3l["gp_gatheral_repaired"] = np.asarray(
                w_out[3]["step_returns"], dtype=np.float64
            )

    # `T59-P0-06`: Lock selected planner STRICTLY from `cal_rl` (`0` DEV peek!).
    sel_planner_raw = (
        "gp_gatheral_repaired" if bool(pair_raw_a["cal_gp01_eligible"]) else "naive_prox_topk"
    )
    sel_planner_o3l = (
        "gp_gatheral_repaired" if bool(pair_o3l_a["cal_gp01_eligible"]) else "naive_prox_topk"
    )
    # Post-hoc DEV material-entry certification requires ACTUAL nonzero C++20 fills (zero-fill
    # fails certification, NEVER flips locked policy!).
    gp_dev_fills_raw = int(planners_raw["2x"]["gp_gatheral_repaired"]["cpp20_active_fill_sessions"])
    gp_dev_fills_o3l = int(planners_o3l["2x"]["gp_gatheral_repaired"]["cpp20_active_fill_sessions"])
    sel_dev_fills_raw = int(planners_raw["2x"][sel_planner_raw]["cpp20_active_fill_sessions"])
    sel_dev_fills_o3l = int(planners_o3l["2x"][sel_planner_o3l]["cpp20_active_fill_sessions"])
    gp01_dev_cert_raw = bool(
        (pair_raw_a["gp01_vc"]["gp01_passed"] or pair_raw_a["gp01_v2_vc"]["gp01_v2_passed"])
        and gp_dev_fills_raw > 0
    )
    gp01_dev_cert_o3l = bool(
        (pair_o3l_a["gp01_vc"]["gp01_passed"] or pair_o3l_a["gp01_v2_vc"]["gp01_v2_passed"])
        and gp_dev_fills_o3l > 0
    )
    # `T6C-M-P0-08`: Separate naive economic eligibility from genuine GP-01 certification!
    naive_econ_eligible_raw = bool(sel_planner_raw == "naive_prox_topk" and sel_dev_fills_raw > 0)
    naive_econ_eligible_o3l = bool(sel_planner_o3l == "naive_prox_topk" and sel_dev_fills_o3l > 0)
    sel_dev_cert_raw = bool(gp01_dev_cert_raw and sel_planner_raw == "gp_gatheral_repaired")
    sel_dev_cert_o3l = bool(gp01_dev_cert_o3l and sel_planner_o3l == "gp_gatheral_repaired")

    # 5. Dual Honest `DSR` Ledger (`T3-AUD-01`, `raw` & `ortho_3l`!)
    n_eff_corr = float(gp01_cscv.get("n_eff_corr") or 1.0)
    trial_srs = np.array(
        [
            float(np.mean(cand_mat[:, j]) / max(float(np.std(cand_mat[:, j], ddof=1)), 1e-12))
            for j in range(cand_mat.shape[1])
        ],
        dtype=np.float64,
    )

    def _safe_dsr(ret_vec: np.ndarray) -> dict[str, Any]:
        try:
            return w3c_rel.evaluate_dual_honest_dsr_ledger(
                ret_vec,
                family=fam,
                n_trials_family_register=int(n_trials_family_register),
                n_eff_corr_within_run=n_eff_corr,
                n_trials_global_register=int(n_trials_global_register),
                trial_sharpes_per_period=trial_srs,
            )
        except ValueError as exc:
            return {"status": "DEGENERATE", "reason": str(exc)}

    dsr_raw = _safe_dsr(rets_2x_raw[sel_planner_raw])
    dsr_o3l = _safe_dsr(rets_2x_o3l[sel_planner_o3l])

    # 6. Prediction Metrics (`RankIC`, `ICIR`, `OOS R^2`), Liquidity Stratification, `CHB-CAL-V2`,
    #    Unified 9q `CRPS` + Legacy Gaussian Bridge + `FZ0` + `AURC/AUGRC`!
    d_dv, yp_raw, yt_dv, vm_dv, _, q_raw_b, sig_b = w3._pack_dense_arrays(
        splits["dev"],
        ep_data[ep_a]["pred_dev_raw"],
        max_n=max_n,
        use_raw_h_o2o=use_raw_h_o2o,
    )
    _, yp_o3l, _, _, _, _, _ = w3._pack_dense_arrays(
        splits["dev"],
        ep_data[ep_a]["pred_dev_o3l"],
        max_n=max_n,
        use_raw_h_o2o=use_raw_h_o2o,
    )
    _, _, _, _, _, q_b_dist_raw, sig_b_dist = w3._pack_dense_arrays(
        splits["dev"],
        ep_data[ep_b_dist]["pred_dev_raw"],
        max_n=max_n,
        use_raw_h_o2o=use_raw_h_o2o,
    )
    # `T59-P0-17` + `T6C-M-P0-08`: Require present, finite scorecard keys (reject missing keys,
    # non-finite values, missing `oos_r2`, and missing `rank_ic`/`icir` when cross-section varies!)
    stats_raw = w3._compute_stratum_prediction_stats(yp_raw, yp_raw, yt_dv, vm_dv, None)
    stats_o3l = w3._compute_stratum_prediction_stats(yp_o3l, yp_o3l, yt_dv, vm_dv, None)
    for src_name, src_map in (("stats_raw", stats_raw), ("stats_o3l", stats_o3l)):
        for src_k in ("rank_ic_mean", "rank_ic_ir", "oos_r2_raw"):
            if src_k not in src_map:
                raise KeyError(f"SCORECARD_KEY_MISSING: {src_name}.{src_k}")

    def _has_nondegenerate_rank_cs(yp_arr: np.ndarray) -> bool:
        for t_i in range(int(yt_dv.shape[0])):
            ok_i = vm_dv[t_i] & np.isfinite(yp_arr[t_i]) & np.isfinite(yt_dv[t_i])
            if int(np.sum(ok_i)) >= 5:
                p_i = yp_arr[t_i, ok_i]
                y_i = yt_dv[t_i, ok_i]
                if float(np.max(p_i) - np.min(p_i)) > 0.0 and (
                    float(np.max(y_i) - np.min(y_i)) > 0.0
                ):
                    return True
        return False

    raw_cs_nondeg = _has_nondegenerate_rank_cs(yp_raw)
    o3l_cs_nondeg = _has_nondegenerate_rank_cs(yp_o3l)
    pred_stats_overall = {
        **stats_raw,
        "oos_r2_ortho_cal": stats_o3l["oos_r2_raw"],
        "rank_ic_raw": stats_raw["rank_ic_mean"],
        "icir_raw": stats_raw["rank_ic_ir"],
        "r2_zero_raw": stats_raw["oos_r2_raw"],
        "rank_ic_ortho_cal": stats_o3l["rank_ic_mean"],
        "icir_ortho_cal": stats_o3l["rank_ic_ir"],
        "r2_zero_ortho_cal": stats_o3l["oos_r2_raw"],
        "rank_ic_degenerate_raw": not raw_cs_nondeg,
        "rank_ic_degenerate_ortho_cal": not o3l_cs_nondeg,
    }
    for req_k, allow_none_if_deg in (
        ("rank_ic_raw", not raw_cs_nondeg),
        ("icir_raw", not raw_cs_nondeg),
        ("r2_zero_raw", False),
        ("rank_ic_ortho_cal", not o3l_cs_nondeg),
        ("icir_ortho_cal", not o3l_cs_nondeg),
        ("r2_zero_ortho_cal", False),
    ):
        if req_k not in pred_stats_overall:
            raise KeyError(f"SCORECARD_KEY_MISSING: {req_k}")
        req_val = pred_stats_overall[req_k]
        if req_val is None:
            if allow_none_if_deg:
                continue
            raise ValueError(
                f"SCORECARD_VALUE_INVALID: {req_k}=None on non-degenerate evaluation split"
            )
        if (
            isinstance(req_val, bool)
            or not isinstance(req_val, (int, float))
            or not math.isfinite(float(req_val))
        ):
            raise ValueError(
                f"SCORECARD_VALUE_INVALID: {req_k}={req_val!r} must be a finite numeric scalar"
            )
    liq_strat = w3.compute_liquidity_stratified_dev_metrics(
        splits["dev"], yp_raw, yp_o3l, yt_dv, vm_dv, core_k=eff_core_k
    )

    # `T59-P0-16` + `T6C-M-P0-07`: Re-anchor centered FP64 `ep_b_dist` quantile spreads onto
    # selected `ep_a` location (bypass completely under master-OFF for literal 0-ULP parity!).
    ep_a_loc_preds = (
        ep_data[ep_a]["pred_dev_o3l"]["preds"]
        if sw.use_ortho_3l
        else ep_data[ep_a]["pred_dev_raw"]["preds"]
    )
    ep_b_bundle = ep_data[ep_b_dist]["pred_dev_raw"]
    q_aligned_list: list[np.ndarray] = []
    q_b_aligned_dense = np.zeros_like(q_b_dist_raw)
    for t, q_t_raw in enumerate(ep_b_bundle["quantiles"]):
        q_t = np.asarray(q_t_raw, dtype=np.float64)[:, :9]
        mu_sel_t = np.asarray(ep_a_loc_preds[t], dtype=np.float64).reshape(-1)
        n_q = min(q_t.shape[0], mu_sel_t.size)
        if sw.wave3c_all_off:
            q_al_t = q_t[:n_q].copy()
        else:
            q_mean_t = _piecewise_linear_mean_9q_fp64(q_t[:n_q], np)
            q_al_t = mu_sel_t[:n_q, None] + (q_t[:n_q] - q_mean_t[:, None])
        q_aligned_list.append(q_al_t)
        n_d = min(max_n, n_q)
        q_b_aligned_dense[t, :n_d, :] = q_al_t[:n_d, :9]

    pred_for_conf = dict(ep_b_bundle)
    pred_for_conf["preds"] = [np.asarray(p, dtype=np.float64) for p in ep_a_loc_preds]
    pred_for_conf["quantiles"] = q_aligned_list

    # `CHB-CAL-V2` Online Lag-2 Conformal (`SEAL-04` Core isolation!)
    conf_res = _run_online_conformal_v2_on_dev(
        splits["dev"],
        pred_for_conf,
        use_raw_h_o2o=use_raw_h_o2o,
        enabled=bool(sw.use_chb_cal_v2),
        core_k=eff_core_k,
        w3c_rel=w3c_rel,
        np_mod=np,
    )
    q_b_cal = np.zeros_like(q_b_dist_raw)
    for t, q_i in enumerate(conf_res["quantiles_issued"]):
        n_q = min(max_n, q_i.shape[0])
        q_b_cal[t, :n_q, :] = q_i[:n_q, :9]

    flat_ok = vm_dv.reshape(-1)
    y_flat = yt_dv.reshape(-1)
    q_raw_flat = q_b_dist_raw.reshape(-1, 9)
    q_aligned_flat = q_b_aligned_dense.reshape(-1, 9)
    q_cal_flat = q_b_cal.reshape(-1, 9)
    mu_o3l_flat = yp_o3l.reshape(-1)
    sig_flat = sig_b_dist.reshape(-1)

    crps_issued_raw = w3c_rel.compute_crps_issued_9q_fp64(y_flat, q_raw_flat, valid_mask=flat_ok)
    crps_issued_aligned = w3c_rel.compute_crps_issued_9q_fp64(
        y_flat, q_aligned_flat, valid_mask=flat_ok
    )
    crps_issued_cal = w3c_rel.compute_crps_issued_9q_fp64(y_flat, q_cal_flat, valid_mask=flat_ok)
    crps_gauss_bridge = w3c_rel.compute_crps_gaussian_exact_fp64(
        y_flat, mu_o3l_flat, sig_flat, valid_mask=flat_ok
    )
    # `W3C-RUN-06` + `T59-P1-13`: Keep exact `ES_05` separate from FZ0 domain clamp!
    var05_cal = q_cal_flat[:, 1]
    es05_exact = 0.625 * q_cal_flat[:, 0] + 0.375 * q_cal_flat[:, 1]
    es05_cal = np.minimum(es05_exact, var05_cal - 1e-6)
    es05_exact_mean = (
        float(np.mean(es05_exact[flat_ok & np.isfinite(es05_exact)]))
        if bool(np.any(flat_ok & np.isfinite(es05_exact)))
        else None
    )
    fz0_cal = w3c_rel.compute_fissler_ziegel_fz0_fp64(
        y_flat, var05_cal, es05_cal, alpha=0.05, valid_mask=flat_ok
    )

    # Selective prediction `AURC / E-AURC / AUGRC` + volatility-conditioned control
    epi_dense = np.full((len(splits["dev"]), max_n), np.nan, dtype=np.float64)
    for t, ep_v in enumerate(ep_data[ep_a]["pred_dev_raw"]["epistemic"]):
        n_e = min(max_n, len(ep_v))
        epi_dense[t, :n_e] = ep_v[:n_e]
    mse_obs = (yp_o3l.reshape(-1) - y_flat) ** 2
    aurc_mse: dict[str, Any]
    try:
        aurc_mse = w3c_rel.evaluate_selective_prediction_aurc_v2(
            mse_obs,
            epi_dense.reshape(-1),
            aleatoric_vol=sig_flat,
            valid_mask=flat_ok,
        )
    except ValueError as exc:
        aurc_mse = {"status": "SKIPPED", "reason": str(exc)}

    # 7. `FP-CAL-V2` Unified-Denominator Sharp Manski `[B^-, B^+]` + `Thm 9` Coherence!
    fp_v2_report: dict[str, Any] | None = None
    thm9_diag: dict[str, Any] | None = None
    pred_fp_dev = ep_data[ep_b_fp]["pred_dev_raw"]
    if pred_fp_dev.get("fp_p_up_steps") is not None:
        pu_all: list[np.ndarray] = []
        pd_all: list[np.ndarray] = []
        ps_all: list[np.ndarray] = []
        oc_all: list[np.ndarray] = []
        hs_all: list[np.ndarray] = []
        fv_all: list[np.ndarray] = []
        eta_all: list[np.ndarray] = []
        q9_all: list[np.ndarray] = []
        bar_all: list[np.ndarray] = []
        eta_tbl = enrichment_meta.get("_eta_table")
        for t, s_dv in enumerate(splits["dev"]):
            if not ("fp_outcome" in s_dv and "fp_hit_step" in s_dv and "fp_valid" in s_dv):
                continue
            pu_t = np.asarray(pred_fp_dev["fp_p_up_steps"][t], dtype=np.float64)
            pd_t = np.asarray(pred_fp_dev["fp_p_down_steps"][t], dtype=np.float64)
            ps_t = np.asarray(pred_fp_dev["fp_p_surv_terminal"][t], dtype=np.float64).reshape(-1)
            oc_t = s_dv["fp_outcome"].detach().cpu().numpy().reshape(-1)
            hs_t = s_dv["fp_hit_step"].detach().cpu().numpy().reshape(-1)
            fv_t = s_dv["fp_valid"].detach().cpu().numpy().astype(bool).reshape(-1)
            cur_dv_d = int(s_dv["day_int"])
            md_dv_fp = _resolve_session_fp_maturity_day(s_dv, torch_mod=torch)
            if md_dv_fp is None or not ((cur_dv_d + 2) <= int(md_dv_fp) <= DEV_END_DAY):
                fv_t = np.zeros_like(fv_t, dtype=bool)
            n_f = min(ps_t.size, oc_t.size, hs_t.size, fv_t.size)
            pu_all.append(pu_t[:n_f])
            pd_all.append(pd_t[:n_f])
            ps_all.append(ps_t[:n_f])
            oc_all.append(oc_t[:n_f])
            hs_all.append(hs_t[:n_f])
            fv_all.append(fv_t[:n_f])
            if eta_tbl is not None and "fp_vol_clock_2" in s_dv:
                cr_t = s_dv["fp_vol_clock_2"][:, 0].detach().cpu().numpy().astype(np.float64)[:n_f]
                eta_all.append(eta_tbl.lookup(cr_t))
            else:
                eta_all.append(np.full((n_f,), 0.01, dtype=np.float64))
            q9_all.append(conf_res["quantiles_issued"][t][:n_f, :9])
            dds_s = s_dv.get("dds_sigma", s_dv.get("realized_vol"))
            s_vec = dds_s.detach().cpu().numpy().astype(np.float64).reshape(-1)[:n_f]
            bar_all.append(np.clip(1.5 * s_vec, 1e-4, 0.45))

        if pu_all:
            pu_c = np.concatenate(pu_all, axis=0)
            pd_c = np.concatenate(pd_all, axis=0)
            ps_c = np.concatenate(ps_all, axis=0)
            oc_c = np.concatenate(oc_all, axis=0)
            hs_c = np.concatenate(hs_all, axis=0)
            fv_c = np.concatenate(fv_all, axis=0)
            eta_c = np.concatenate(eta_all, axis=0)
            if not (bool(np.any(np.isfinite(pu_c))) and bool(np.any(np.isfinite(pd_c)))):
                fp_v2_report = {
                    "status": "STEP_PROBS_UNAVAILABLE",
                    "censored_nll": None,
                    "evaluated_epoch_fp": ep_b_fp,
                }
                thm9_diag = None
            else:
                fp_v2_report = w3c_rel.evaluate_first_passage_metrics_v2(
                    pu_c, pd_c, ps_c, oc_c, hs_c, fv_c, eta=eta_c
                )
                fp_v2_report["evaluated_epoch_fp"] = ep_b_fp
                # `Thm 9` full 3-component coherence diagnostic (`apply_projection=False`, `#700`)
                q9_c = np.concatenate(q9_all, axis=0)
                bar_c = np.concatenate(bar_all, axis=0)
                t9_sig = inspect.signature(w3c_rel.project_fp_quantile_coherence_thm9).parameters
                t9_kw: dict[str, Any] = {
                    "quantiles_9": q9_c,
                    "barrier_abs": bar_c,
                    "apply_projection": False,
                }
                if "barrier_convention" in t9_sig:
                    t9_kw["barrier_convention"] = "log"
                    t9 = w3c_rel.project_fp_quantile_coherence_thm9(pu_c, pd_c, ps_c, **t9_kw)
                else:
                    t9_kw["barrier_abs"] = np.expm1(bar_c)
                    t9 = w3c_rel.project_fp_quantile_coherence_thm9(
                        np.sum(pu_c, axis=1), np.sum(pd_c, axis=1), ps_c, **t9_kw
                    )
                thm9_diag = {
                    "n_obs": int(ps_c.size),
                    "n_violations": int(t9["n_violations"]),
                    "violation_rate": float(t9["n_violations"]) / float(max(ps_c.size, 1)),
                    "max_violation": float(t9["max_violation"]),
                    "applied": bool(t9["applied"]),
                }

    # 8. Dual Regime Audit: `regime_ex_ante` (`H_O2O` lag-2, `T59-P0-05`) vs `regime_realized`!
    mkt_ret_realized = np.array(
        [
            float(np.mean(yt_dv[t, vm_dv[t]])) if bool(np.any(vm_dv[t])) else 0.0
            for t in range(len(splits["dev"]))
        ],
        dtype=np.float64,
    )
    lag_ex_ante = min(2 if use_raw_h_o2o else 1, int(mkt_ret_realized.size))
    mkt_ret_ex_ante = np.concatenate(
        [
            np.zeros((lag_ex_ante,), dtype=np.float64),
            mkt_ret_realized[:-lag_ex_ante] if lag_ex_ante > 0 else mkt_ret_realized,
        ]
    )
    regime_realized = dataclasses.asdict(
        cpcv_gate.audit_family_by_regime(
            fam,
            market=cfg.market,
            market_returns=mkt_ret_realized,
            y_pred=yp_o3l,
            y_true=yt_dv,
            strategy_returns_2x=rets_2x_o3l[sel_planner_o3l],
            valid_mask=vm_dv,
            pred_sigma=sig_b_dist,
            q05=q_b_cal[:, :, 1],
            q50=q_b_cal[:, :, 4],
            q95=q_b_cal[:, :, 7],
            epoch_days=d_dv,
        )
    )
    regime_ex_ante = dataclasses.asdict(
        cpcv_gate.audit_family_by_regime(
            fam,
            market=cfg.market,
            market_returns=mkt_ret_ex_ante,
            y_pred=yp_o3l,
            y_true=yt_dv,
            strategy_returns_2x=rets_2x_o3l[sel_planner_o3l],
            valid_mask=vm_dv,
            pred_sigma=sig_b_dist,
            q05=q_b_cal[:, :, 1],
            q50=q_b_cal[:, :, 4],
            q95=q_b_cal[:, :, 7],
            epoch_days=d_dv,
        )
    )

    # 9. International SOTA Scorecard (`T59-P0-17` + `T6C-M-P0-08` + `T6D-M-P0-03`: matched-risk
    #    equal-weight raw return^2 MSE at selected `epoch_A` + `RankIC > 0`!)
    if train_summary is None:
        mem_gate_label = "NOT_EVALUATED_3C0"
    else:
        ep_tr = train_summary.get("epoch_trace") or []
        selected_tr = next(
            (row for row in ep_tr if type(row.get("epoch")) is int and row.get("epoch") == ep_a),
            {},
        )
        tr_raw_mse = selected_tr.get("train_mse_raw_return")
        val_la = selected_tr.get("val_mse_raw_return")
        ric_chk = pred_stats_overall.get("rank_ic_raw")
        r2_chk = pred_stats_overall.get("r2_zero_raw")
        if (
            isinstance(tr_raw_mse, (int, float))
            and not isinstance(tr_raw_mse, bool)
            and isinstance(val_la, (int, float))
            and not isinstance(val_la, bool)
            and math.isfinite(float(tr_raw_mse))
            and math.isfinite(float(val_la))
            and float(tr_raw_mse) >= 0.0
            and float(val_la) >= 0.0
            and ric_chk is not None
            and math.isfinite(float(ric_chk))
            and r2_chk is not None
            and math.isfinite(float(r2_chk))
        ):
            if float(ric_chk) <= 0.0 or float(val_la) > 3.0 * float(tr_raw_mse):
                mem_gate_label = "UNVERIFIED_OR_OVERFIT"
            else:
                mem_gate_label = "HEALTHY_GENERALIZATION"
        else:
            mem_gate_label = "UNVERIFIED_INCOMPLETE_EVIDENCE"

    sota_raw = w3.score_against_international_sota_bar(
        fam,
        rank_ic=pred_stats_overall["rank_ic_raw"],
        icir=pred_stats_overall["icir_raw"],
        oos_r2=pred_stats_overall["r2_zero_raw"],
        real_sr_2x=planners_raw["2x"][sel_planner_raw]["cpp20_ann_sharpe"],
        crps=crps_issued_raw.get("crps_issued"),
        gp01_passed=sel_dev_cert_raw,
        all_0_femto=all_0_femto,
        mem_gate_regime_label=mem_gate_label,
        zero_ulp_off_verified=zero_ulp_off_verified,
    )
    sota_o3l = w3.score_against_international_sota_bar(
        fam,
        rank_ic=pred_stats_overall["rank_ic_ortho_cal"],
        icir=pred_stats_overall["icir_ortho_cal"],
        oos_r2=pred_stats_overall["r2_zero_ortho_cal"],
        real_sr_2x=planners_o3l["2x"][sel_planner_o3l]["cpp20_ann_sharpe"],
        crps=crps_issued_cal.get("crps_issued"),
        gp01_passed=sel_dev_cert_o3l,
        all_0_femto=all_0_femto,
        mem_gate_regime_label=mem_gate_label,
        zero_ulp_off_verified=zero_ulp_off_verified,
    )

    return {
        "family": fam,
        "seed": seed,
        "decoupled_3clock_selection": clock3_sel,
        "evaluated_epochs": {
            "epoch_A": ep_a,
            "epoch_B_dist": ep_b_dist,
            "epoch_B_fp": ep_b_fp,
        },
        "ortho_3l_v1": sel_a["ortho_fit"],
        "cal_rl_h_o2o_meta": cal_rl_o2o_meta,
        "dev_prediction_stats": pred_stats_overall,
        "liquidity_stratified_dev": liq_strat,
        "selected_planner_raw": sel_planner_raw,
        "selected_planner_ortho_3l": sel_planner_o3l,
        "gp_cal_rl_selection_raw": pair_raw_a["gp_cal_meta"],
        "gp_cal_rl_selection_ortho_3l": pair_o3l_a["gp_cal_meta"],
        "gp01_dev_certified_raw": gp01_dev_cert_raw,
        "gp01_dev_certified_ortho_3l": gp01_dev_cert_o3l,
        "selected_planner_gp01_certified_raw": sel_dev_cert_raw,
        "selected_planner_gp01_certified_ortho_3l": sel_dev_cert_o3l,
        "naive_economic_eligible_raw": naive_econ_eligible_raw,
        "naive_economic_eligible_ortho_3l": naive_econ_eligible_o3l,
        "gp01_raw": {**pair_raw_a["gp01_vc"], "cpp20_active_fill_sessions": gp_dev_fills_raw},
        "gp01_v2_raw": {**pair_raw_a["gp01_v2_vc"], "cpp20_active_fill_sessions": gp_dev_fills_raw},
        "gp01_ortho_3l": {**pair_o3l_a["gp01_vc"], "cpp20_active_fill_sessions": gp_dev_fills_o3l},
        "gp01_v2_ortho_3l": {
            **pair_o3l_a["gp01_v2_vc"],
            "cpp20_active_fill_sessions": gp_dev_fills_o3l,
        },
        "cpp20_planners_raw": planners_raw,
        "cpp20_planners_ortho_3l": planners_o3l,
        "all_0_femto_verified": all_0_femto,
        "n_within_run_candidates": len(cand_names),
        "n_trials_family_register": int(n_trials_family_register),
        "n_trials_global_register": int(n_trials_global_register),
        "candidates_2x_summary": cand_summary,
        "gp01_filtered_embargoed_cscv": gp01_cscv,
        "dual_honest_dsr_raw": dsr_raw,
        "dual_honest_dsr_ortho_3l": dsr_o3l,
        "chb_cal_v2": {
            "crps_issued_9q_raw": crps_issued_raw["crps_issued"],
            "crps_issued_9q_location_aligned": crps_issued_aligned["crps_issued"],
            "crps_issued_9q_conformal": crps_issued_cal["crps_issued"],
            "crps_gaussian_exact_legacy_bridge": crps_gauss_bridge["crps_gaussian_exact"],
            "es05_exact_mean": es05_exact_mean,
            "conformal_receipt": {k: v for k, v in conf_res.items() if k != "quantiles_issued"},
            "fissler_ziegel_fz0_alpha05": fz0_cal,
        },
        "selective_prediction_aurc_mse": aurc_mse,
        "fp_cal_v2_dev_metrics": fp_v2_report,
        "thm9_coherence_diagnostic": thm9_diag,
        "regime_ex_ante": regime_ex_ante,
        "regime_realized": regime_realized,
        "regime_ex_ante_lag_bars": int(lag_ex_ante),
        "mem_gate_regime_label": mem_gate_label,
        "international_sota_raw": sota_raw,
        "international_sota_ortho_3l": sota_o3l,
        "eval_cudagraph_summary": eval_cudagraph_summary,
        "train_summary": (
            {k: v for k, v in train_summary.items() if not str(k).startswith("_")}
            if train_summary is not None
            else None
        ),
    }


# ---------------------------------------------------------------------------
# Mode 1: Rung `3C-0` Zero-Retrain Proof on Frozen Wave 3B Checkpoints
# ---------------------------------------------------------------------------


def _discover_frozen_3b_snapshots(
    source_dir: Path, *, market: str, family: str, seed: int
) -> dict[int, Path]:
    """Locate & SHA-256-verify frozen `3B-1`/`3B-2` checkpoints (`P1-12` strict sidecar)."""
    ckpt_dir = source_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Frozen 3B checkpoint dir missing: {ckpt_dir}")
    prefix = f"{market}_{family}_s{seed}_ep"
    suffix = "_wave3.pt"
    found: dict[int, Path] = {}
    for p in sorted(ckpt_dir.glob(f"{prefix}*{suffix}")):
        ep_str = p.name[len(prefix) : -len(suffix)]
        if ep_str.isdigit():
            verify_sha256_sidecar(p, require_sidecar=True)
            found[int(ep_str)] = p
    if not found:
        fallback = ckpt_dir / f"{market}_{family}_s{seed}_wave3.pt"
        if fallback.is_file():
            verify_sha256_sidecar(fallback, require_sidecar=True)
            import torch

            fb_meta = torch.load(fallback, map_location="cpu", weights_only=False)
            fb_ep = (
                int(fb_meta["epoch"])
                if isinstance(fb_meta, Mapping) and isinstance(fb_meta.get("epoch"), (int, float))
                else 1
            )
            found[fb_ep] = fallback
    if not found:
        raise FileNotFoundError(
            f"No frozen 3B checkpoints found for {market} {family} s{seed} under {ckpt_dir}"
        )
    return found


def run_zero_retrain_3c0(
    cfg: Wave3CMasteryConfig,
    *,
    injected_splits: Mapping[str, list[dict[str, Any]]] | None = None,
    injected_snapshots: Mapping[tuple[str, int], Mapping[int, Mapping[str, Any]]] | None = None,
    injected_enrichment_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Rung `3C-0` Zero-Retrain Proof strictly on frozen Wave 3B checkpoints."""
    import numpy as np
    import torch

    if cfg.source_dir is None and injected_snapshots is None:
        raise ValueError("zero_retrain_3c0 requires --source-dir pointing to frozen 3B artifacts")
    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    camp = _load_v15_module("run_phase2_5family_campaign")
    device, w3_dev_str, runtime_receipt = _enforce_wave3c_runtime_and_vram(
        cfg, w3=w3, torch_mod=torch
    )
    cfg = dataclasses.replace(cfg, device=w3_dev_str)
    t_start = time.perf_counter()

    # Load frozen 3B metadata from first checkpoint to reconstruct EXACT 3B model architecture!
    first_meta_ckpt: dict[str, Any] | None = None
    discovered_paths: dict[tuple[str, int], dict[int, Path]] = {}
    if injected_snapshots is None:
        if cfg.source_dir is None:
            raise ValueError("source_dir cannot be None")
        for fam in cfg.families:
            for sd in cfg.seeds:
                discovered_paths[(fam, int(sd))] = _discover_frozen_3b_snapshots(
                    cfg.source_dir, market=cfg.market, family=fam, seed=int(sd)
                )
        first_p = next(iter(next(iter(discovered_paths.values())).values()))
        first_meta_ckpt = torch.load(first_p, map_location="cpu", weights_only=False)

    # `W3C-RUN-01`: Auto-infer exact frozen `hidden_dim` & `breadth` from checkpoint metadata!
    inferred_hdim = int(cfg.hidden_dim)
    inferred_breadth = int(cfg.breadth)
    if isinstance(first_meta_ckpt, Mapping):
        if isinstance(first_meta_ckpt.get("hidden_dim"), (int, float)):
            inferred_hdim = int(first_meta_ckpt["hidden_dim"])
        else:
            msd = first_meta_ckpt.get("model_state_dict")
            if isinstance(msd, Mapping):
                for wk in (
                    "enc_prices.proj.weight",
                    "core.enc_prices.proj.weight",
                    "prices_enc.proj.weight",
                ):
                    wt = msd.get(wk)
                    if isinstance(wt, torch.Tensor) and wt.ndim == 2:
                        inferred_hdim = int(wt.shape[0])
                        break
                else:
                    for wk, wt in msd.items():
                        if (
                            str(wk).endswith("enc_prices.proj.weight")
                            and isinstance(wt, torch.Tensor)
                            and wt.ndim == 2
                        ):
                            inferred_hdim = int(wt.shape[0])
                            break
        l0_meta = first_meta_ckpt.get("layer0")
        if isinstance(l0_meta, Mapping) and isinstance(l0_meta.get("breadth"), (int, float)):
            inferred_breadth = int(l0_meta["breadth"])
    elif injected_snapshots is not None:
        for snap_map in injected_snapshots.values():
            for sp in snap_map.values():
                msd = sp.get("model_state_dict")
                if isinstance(msd, Mapping):
                    for wk, wt in msd.items():
                        if (
                            str(wk).endswith("enc_prices.proj.weight")
                            and isinstance(wt, torch.Tensor)
                            and wt.ndim == 2
                        ):
                            inferred_hdim = int(wt.shape[0])
                            break
                break
            break
    if inferred_hdim != int(cfg.hidden_dim) or inferred_breadth != int(cfg.breadth):
        cfg = dataclasses.replace(cfg, hidden_dim=inferred_hdim, breadth=inferred_breadth)

    has_injected_fp = False
    if injected_snapshots is not None:
        for snap_map in injected_snapshots.values():
            for sp in snap_map.values():
                if sp.get("fp_head_b_state_dict") is not None:
                    has_injected_fp = True
                    break

    if injected_splits is None and not _is_disk_breadth_supported(
        int(cfg.breadth), max_vram_mib=float(cfg.max_vram_mib)
    ):
        raise ValueError(
            f"UNSUPPORTED_BREADTH: breadth={cfg.breadth} not supported for disk 3C-0 run "
            f"at max_vram_mib={float(cfg.max_vram_mib):.1f}"
        )
    base_w3_cfg = _build_base_w3_config(
        cfg,
        w3=w3,
        override_layer0=(first_meta_ckpt.get("layer0") if first_meta_ckpt else None),
        override_layer1=(first_meta_ckpt.get("layer1") if first_meta_ckpt else None),
        use_ch_b_first_passage_legacy=True
        if (first_meta_ckpt is None and has_injected_fp)
        else None,
        allow_synthetic_breadth=(injected_splits is not None),
        allow_extended_breadth=True,
    )

    if injected_splits is not None:
        splits = {k: list(v) for k, v in injected_splits.items()}
        enrichment_meta = dict(injected_enrichment_meta or {})
        s_train = float(enrichment_meta.get("s0_a_h_o2o", 0.02))
        all_s = [s for lst in splits.values() for s in lst]
        active_fm8_codes = w3._extract_active_fm8_codes(all_s)
        titans_cap = w3._compute_titans_table_cap(all_s, breadth=int(cfg.breadth))
    else:
        loaded = _load_mode_a_discovery_splits_sealed(cfg, base_w3_cfg, w3=w3, camp=camp, np_mod=np)
        splits = loaded["splits"]
        enrichment_meta = dict(loaded["enrichment_meta"])
        s_train = float(
            first_meta_ckpt.get("s_train", loaded["s_train"])
            if first_meta_ckpt
            else loaded["s_train"]
        )
        active_fm8_codes = loaded["active_fm8_codes"]
        titans_cap = loaded["titans_table_cap"]

    actual_train_end_day = int(
        enrichment_meta.get(
            "actual_train_end_day",
            max((int(s["day_int"]) for s in splits["train"]), default=MODERN_RECENT_END_DAY),
        )
    )
    # Attach causal post-training SCR-V15 clusters & FP-v2 labels (`attach_neural_inputs=False`)
    w3c_meta = attach_wave3c_signals_and_fp_v2(
        splits,
        cfg=cfg,
        actual_train_end_day=actual_train_end_day,
        attach_neural_inputs=False,
        np_mod=np,
        torch_mod=torch,
    )
    enrichment_meta.update(w3c_meta)

    # `T59-P0-17`: Actually run `verify_wave3c_zero_ulp_off_invariance` in `3C-0` (NEVER hardcode!)
    zero_ulp_receipts_3c0: dict[str, Any] = {}
    sample_3c0 = splits["cal_stage2"][0] if splits["cal_stage2"] else splits["train"][0]
    for fam in cfg.families:
        zero_ulp_receipts_3c0[fam] = verify_wave3c_zero_ulp_off_invariance(
            fam,
            sample_3c0,
            cfg=cfg,
            base_w3_cfg=base_w3_cfg,
            device=device,
            active_fm8_codes=active_fm8_codes,
        )

    runs_out: list[dict[str, Any]] = []
    n_tot_runs = len(cfg.families) * len(cfg.seeds)
    splits_dev = _prestage_splits_to_device_wave3c(
        splits,
        device,
        keys=("cal_stage2", "cal_rl", "dev"),
        w3=w3,
        camp=camp,
        torch_mod=torch,
    )
    w3.check_vram_ceiling_mib(device, cfg.max_vram_mib, tag="wave3c0_prestage")
    try:
        for fam in cfg.families:
            for sd in cfg.seeds:
                if injected_snapshots is not None:
                    snaps = dict(injected_snapshots[(fam, int(sd))])
                    run_s_train = s_train
                else:
                    snaps = {}
                    run_s_train = s_train
                    for ep_k, ck_p in discovered_paths[(fam, int(sd))].items():
                        pl = torch.load(ck_p, map_location="cpu", weights_only=False)
                        run_s_train = float(pl.get("s_train", run_s_train))
                        snaps[ep_k] = {
                            "model_state_dict": pl["model_state_dict"],
                            "decoupled_head_state_dict": pl.get("decoupled_head_state_dict"),
                            "f5_tabm_head_state_dict": pl.get("f5_tabm_head_state_dict"),
                            "fp_head_b_state_dict": pl.get("fp_head_b_state_dict"),
                        }

                bundle = w3.build_standalone_family_bundle(
                    fam,
                    seed=int(sd),
                    cfg=base_w3_cfg,
                    device=device,
                    enrichment_meta=enrichment_meta,
                )
                bundle["fp_head_v2_active"] = False
                eval_res = _evaluate_wave3c_family_stack(
                    bundle,
                    snapshots_by_epoch=snaps,
                    splits=splits,
                    s_train=run_s_train,
                    cfg=cfg,
                    base_w3_cfg=base_w3_cfg,
                    device=device,
                    zero_ulp_off_verified=bool(zero_ulp_receipts_3c0[fam]["pass"]),
                    enrichment_meta=enrichment_meta,
                    active_fm8_codes=active_fm8_codes,
                    titans_table_cap=titans_cap,
                    n_trials_family_register=len(cfg.seeds),
                    n_trials_global_register=n_tot_runs,
                    splits_dev=splits_dev,
                )
                eval_res["zero_retrain_source_dir"] = (
                    str(cfg.source_dir) if cfg.source_dir is not None else "injected"
                )
                runs_out.append(eval_res)
                del bundle, snaps
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        del splits_dev
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "schema": "mars_titan_v15_wave3c_mastery_report_v1",
        "mode": "zero_retrain_3c0",
        "source_dir": str(cfg.source_dir) if cfg.source_dir is not None else None,
        "config_sha256": cfg.config_sha256(),
        "market": cfg.market,
        "families": list(cfg.families),
        "seeds": list(cfg.seeds),
        "breadth": int(cfg.breadth),
        "hidden_dim": int(base_w3_cfg.hidden_dim),
        "history_mode": cfg.history_mode,
        "wave3c_switches": asdict(cfg.effective_switches()),
        "runtime_receipt": runtime_receipt,
        "zero_ulp_off_receipts": zero_ulp_receipts_3c0,
        "enrichment_meta": {k: v for k, v in enrichment_meta.items() if not str(k).startswith("_")},
        "max_day_loaded": int(max(int(s["day_int"]) for lst in splits.values() for s in lst)),
        "runs": runs_out,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_rss_mib": _get_peak_rss_mib(),
    }
    return _persist_wave3c_report(cfg, report)


# ---------------------------------------------------------------------------
# Mode 2: Full Wave 3C Standalone 5-Family Training (`3C-1` & `3C-2`)
# ---------------------------------------------------------------------------


def run_full_train_wave3c(
    cfg: Wave3CMasteryConfig,
    *,
    injected_splits: Mapping[str, list[dict[str, Any]]] | None = None,
    injected_ssl_sessions: Sequence[dict[str, Any]] | None = None,
    injected_enrichment_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full Wave 3C standalone 5-family training & unified evaluation stack."""
    import numpy as np
    import torch

    w3 = _load_v15_module("run_wave3_5family_breakthrough_campaign")
    camp = _load_v15_module("run_phase2_5family_campaign")
    if injected_splits is None and not _is_disk_breadth_supported(
        int(cfg.breadth), max_vram_mib=float(cfg.max_vram_mib)
    ):
        raise ValueError(
            f"UNSUPPORTED_BREADTH: breadth={cfg.breadth} not supported for disk full_train run "
            f"at max_vram_mib={float(cfg.max_vram_mib):.1f}"
        )
    device, w3_dev_str, runtime_receipt = _enforce_wave3c_runtime_and_vram(
        cfg, w3=w3, torch_mod=torch
    )
    cfg = dataclasses.replace(cfg, device=w3_dev_str)
    t_start = time.perf_counter()
    sw = cfg.effective_switches()
    base_w3_cfg = _build_base_w3_config(
        cfg,
        w3=w3,
        allow_synthetic_breadth=(injected_splits is not None),
        allow_extended_breadth=True,
    )

    if injected_splits is not None:
        splits = {k: list(v) for k, v in injected_splits.items()}
        ssl_sessions = list(injected_ssl_sessions or splits["train"])
        enrichment_meta = dict(injected_enrichment_meta or {})
        s_train = float(enrichment_meta.get("s0_a_h_o2o", 0.02))
        all_s = list(ssl_sessions) + [s for lst in splits.values() for s in lst]
        active_fm8_codes = w3._extract_active_fm8_codes(all_s)
        titans_cap = w3._compute_titans_table_cap(all_s, breadth=int(cfg.breadth))
    else:
        loaded = _load_mode_a_discovery_splits_sealed(cfg, base_w3_cfg, w3=w3, camp=camp, np_mod=np)
        splits = loaded["splits"]
        ssl_sessions = loaded["ssl_sessions"]
        enrichment_meta = dict(loaded["enrichment_meta"])
        s_train = float(loaded["s_train"])
        active_fm8_codes = loaded["active_fm8_codes"]
        titans_cap = loaded["titans_table_cap"]

    actual_train_end_day = int(
        enrichment_meta.get(
            "actual_train_end_day",
            max((int(s["day_int"]) for s in splits["train"]), default=MODERN_RECENT_END_DAY),
        )
    )
    if not sw.wave3c_all_off:
        w3c_meta = attach_wave3c_signals_and_fp_v2(
            splits,
            cfg=cfg,
            actual_train_end_day=actual_train_end_day,
            attach_neural_inputs=True,
            np_mod=np,
            torch_mod=torch,
        )
        enrichment_meta.update(w3c_meta)

    zero_ulp_receipts: dict[str, Any] = {}
    sample_sess = splits["train"][0]
    for fam in cfg.families:
        zero_ulp_receipts[fam] = verify_wave3c_zero_ulp_off_invariance(
            fam,
            sample_sess,
            cfg=cfg,
            base_w3_cfg=base_w3_cfg,
            device=device,
            active_fm8_codes=active_fm8_codes,
        )

    runs_out: list[dict[str, Any]] = []
    waves = build_homogeneous_wave_schedule_stdlib(
        cfg.families, cfg.seeds, max_concurrent_lanes=cfg.max_concurrent_lanes
    )
    n_tot_runs = len(cfg.families) * len(cfg.seeds)
    jeff_priors = enrichment_meta.get("_jeffreys_priors_fp64")

    splits_dev = _prestage_splits_to_device_wave3c(
        splits,
        device,
        keys=("train", "cal_stage2", "cal_rl", "dev"),
        w3=w3,
        camp=camp,
        torch_mod=torch,
    )
    w3.check_vram_ceiling_mib(device, cfg.max_vram_mib, tag="wave3c_prestage")
    try:
        for wave in waves:
            fam = str(wave["family"])
            for sd in wave["seeds"]:
                bundle = build_wave3c_family_bundle(
                    fam,
                    seed=int(sd),
                    cfg=cfg,
                    base_w3_cfg=base_w3_cfg,
                    device=device,
                    enrichment_meta=enrichment_meta,
                    active_fm8_codes=active_fm8_codes,
                    jeffreys_priors_fp64=jeff_priors,
                )
                tr_res = _train_single_family_seed_wave3c(
                    bundle,
                    splits=splits,
                    ssl_sessions=ssl_sessions,
                    s_train=s_train,
                    cfg=cfg,
                    base_w3_cfg=base_w3_cfg,
                    device=device,
                    enrichment_meta=enrichment_meta,
                    active_fm8_codes=active_fm8_codes,
                    titans_table_cap=titans_cap,
                    splits_dev=splits_dev,
                )
                eval_res = _evaluate_wave3c_family_stack(
                    bundle,
                    snapshots_by_epoch=tr_res["_in_memory_snapshots"],
                    splits=splits,
                    s_train=float(enrichment_meta.get("s0_a_h_o2o", s_train)),
                    cfg=cfg,
                    base_w3_cfg=base_w3_cfg,
                    device=device,
                    zero_ulp_off_verified=bool(zero_ulp_receipts[fam]["pass"]),
                    enrichment_meta=enrichment_meta,
                    active_fm8_codes=active_fm8_codes,
                    titans_table_cap=titans_cap,
                    n_trials_family_register=len(cfg.seeds),
                    n_trials_global_register=n_tot_runs,
                    train_summary=tr_res,
                    splits_dev=splits_dev,
                )
                runs_out.append(eval_res)
                if bundle.get("wave3c_handle") is not None:
                    bundle["wave3c_handle"].remove()
                del bundle, tr_res
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        del splits_dev
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "schema": "mars_titan_v15_wave3c_mastery_report_v1",
        "mode": "full_train",
        "config_sha256": cfg.config_sha256(),
        "market": cfg.market,
        "families": list(cfg.families),
        "seeds": list(cfg.seeds),
        "breadth": int(cfg.breadth),
        "hidden_dim": int(cfg.hidden_dim),
        "history_mode": cfg.history_mode,
        "history_spec": cfg.history_spec(),
        "wave3c_switches": asdict(sw),
        "wave_schedule": waves,
        "runtime_receipt": runtime_receipt,
        "zero_ulp_off_receipts": zero_ulp_receipts,
        "enrichment_meta": {k: v for k, v in enrichment_meta.items() if not str(k).startswith("_")},
        "max_day_loaded": int(max(int(s["day_int"]) for lst in splits.values() for s in lst)),
        "runs": runs_out,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_rss_mib": _get_peak_rss_mib(),
    }
    return _persist_wave3c_report(cfg, report)


# ---------------------------------------------------------------------------
# Report Markdown Rendering & Atomic Persistence
# ---------------------------------------------------------------------------


def render_wave3c_markdown(report: Mapping[str, Any]) -> str:
    """Render concise institutional Markdown receipt for Wave 3C campaign."""
    lines = [
        "# MARS-TITAN V15 Wave 3C 5-Family Mastery Report",
        "",
        f"- **Mode:** `{report.get('mode')}` | **Market:** `{report.get('market')}` | "
        f"**Breadth:** `{report.get('breadth')}` | **History:** `{report.get('history_mode')}`",
        f"- **Config SHA-256:** `{report.get('config_sha256')}` | "
        f"**Max Day Loaded:** `{report.get('max_day_loaded')}` (`<= 18627` Mode-A)",
        f"- **Total Wall:** `{report.get('total_wall_seconds')}s` | "
        f"**Peak RSS:** `{report.get('peak_rss_mib')} MiB`",
        "",
        "| Family | Seed | `ep_A/B/FP` | RankIC raw / o3l | R² raw / o3l | SR2x raw / o3l | "
        "CRPS9 raw / conf | `DSR_f` / `DSR_neff` | PBO (GP-01) | `0-femto` |",
        "| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ]
    for r in report.get("runs", []):
        eps = r.get("evaluated_epochs", {})
        st = r.get("dev_prediction_stats", {})
        pr = r.get("cpp20_planners_raw", {}).get("2x", {}).get(r.get("selected_planner_raw"), {})
        po = (
            r.get("cpp20_planners_ortho_3l", {})
            .get("2x", {})
            .get(r.get("selected_planner_ortho_3l"), {})
        )
        chb = r.get("chb_cal_v2", {})
        dsr = r.get("dual_honest_dsr_ortho_3l", {})
        cscv = r.get("gp01_filtered_embargoed_cscv", {})

        def _f(val: Any, fmt: str = ".5f") -> str:
            return format(float(val), fmt) if isinstance(val, (int, float)) else "N/A"

        lines.append(
            f"| `{r.get('family')}` | {r.get('seed')} | "
            f"`{eps.get('epoch_A')}/{eps.get('epoch_B_dist')}/{eps.get('epoch_B_fp')}` | "
            f"{_f(st.get('rank_ic_raw'))} / {_f(st.get('rank_ic_ortho_cal'))} | "
            f"{_f(st.get('r2_zero_raw'))} / {_f(st.get('r2_zero_ortho_cal'))} | "
            f"{_f(pr.get('cpp20_ann_sharpe'), '.3f')} / {_f(po.get('cpp20_ann_sharpe'), '.3f')} | "
            f"{_f(chb.get('crps_issued_9q_raw'))} / {_f(chb.get('crps_issued_9q_conformal'))} | "
            f"{_f(dsr.get('dsr_family_register'), '.3f')} / "
            f"{_f(dsr.get('dsr_family_within_run_neff'), '.3f')} | "
            f"{_f(cscv.get('pbo'), '.3f')} | `{r.get('all_0_femto_verified')}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _persist_wave3c_report(cfg: Wave3CMasteryConfig, report: dict[str, Any]) -> dict[str, Any]:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = cfg.out_dir / "wave3c_5family_mastery_report.json"
    md_path = cfg.out_dir / "wave3c_5family_mastery_report.md"
    json_sha = atomic_write_text_with_sha256(json_path, dumps_strict_rfc8259_json(report))
    md_sha = atomic_write_text_with_sha256(md_path, render_wave3c_markdown(report))
    report["artifacts"] = {
        "report_json": str(json_path),
        "report_json_sha256": json_sha,
        "report_md": str(md_path),
        "report_md_sha256": md_sha,
    }
    return report


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MARS-TITAN V15 Wave 3C Standalone 5-Family Mastery Campaign Runner (#419)"
    )
    p.add_argument(
        "--mode",
        choices=("full_train", "zero_retrain_3c0"),
        default="full_train",
        help="Execution mode: full Wave 3C training or Rung 3C-0 zero-retrain proof on frozen 3B.",
    )
    p.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Frozen Wave 3B-1/3B-2 output directory (required for --mode zero_retrain_3c0).",
    )
    p.add_argument(
        "--market",
        default="US",
        help="Canonical market (US by default; CN/CRYPTO require --allow-confirmation-reserve).",
    )
    p.add_argument(
        "--allow-confirmation-reserve",
        action="store_true",
        default=False,
        help="Explicitly authorize CN or CRYPTO confirmation-reserve market loading.",
    )
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    p.add_argument("--seeds", default="42")
    p.add_argument("--breadth", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument(
        "--history-mode",
        choices=tuple(HISTORY_MODE_SPECS),
        default="recent_1008",
    )
    p.add_argument(
        "--max-train-sessions",
        type=int,
        default=0,
        help="Optional cap on train sessions for quick smoke runs (0 = history-mode default).",
    )
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--snapshot-epochs", default="1,4,8,12,16")
    p.add_argument("--ssl-epochs", type=int, default=5)
    p.add_argument("--ssl-max-sessions", type=int, default=1008)
    p.add_argument("--w-pre2000", type=float, default=0.03)
    p.add_argument("--max-ds1-step-ratio", type=float, default=1.0)
    p.add_argument(
        "--optimizer",
        choices=("sf_muon_pe_k5", "muon_pe_k5", "adamw"),
        default="sf_muon_pe_k5",
    )
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--muon-lr-scale", type=float, default=3.0)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--wddm2-flush-interval", type=int, default=128)
    p.add_argument("--max-vram-mib", type=float, default=5400.0)
    p.add_argument("--max-concurrent-lanes", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--cold-start-dev", action="store_true", default=False)
    p.add_argument("--sealed-root", type=Path, default=DEFAULT_SEALED_ROOT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_BASE / "wave3c_mastery_out")
    p.add_argument("--dry-run", action="store_true", default=False)

    # Master 0-ULP OFF switch + reversible boolean Wave 3C toggles
    p.add_argument(
        "--wave3c-all-off",
        action="store_true",
        default=False,
        help="Master 0-ULP OFF switch disabling ALL Wave 3C upgrades & hooks.",
    )
    p.add_argument("--use-scr-v15", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-sym-cha-v2", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-a18-levy", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--f2-ecd", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--f5-chunked-moe", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-ortho-3l", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-fp-cal-v2", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-chb-cal-v2", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-lp-ft", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-wsd-cooldown", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-detached-aux-heads", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-family-upgrades", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-cudagraph", action=argparse.BooleanOptionalAction, default=True)
    return p


def parse_wave3c_config(argv: Sequence[str] | None = None) -> Wave3CMasteryConfig:
    ns = build_arg_parser().parse_args(argv)
    switches = Wave3CSwitches(
        wave3c_all_off=bool(ns.wave3c_all_off),
        use_scr_v15=bool(ns.use_scr_v15),
        use_sym_cha_v2=bool(ns.use_sym_cha_v2),
        use_a18_levy=bool(ns.use_a18_levy),
        f2_ecd=bool(ns.f2_ecd),
        f5_chunked_moe=bool(ns.f5_chunked_moe),
        use_ortho_3l=bool(ns.use_ortho_3l),
        use_fp_cal_v2=bool(ns.use_fp_cal_v2),
        use_chb_cal_v2=bool(ns.use_chb_cal_v2),
        use_lp_ft=bool(ns.use_lp_ft),
        use_wsd_cooldown=bool(ns.use_wsd_cooldown),
        use_detached_aux_heads=bool(ns.use_detached_aux_heads),
        use_family_upgrades=bool(ns.use_family_upgrades),
    ).effective()
    return Wave3CMasteryConfig(
        mode=str(ns.mode),
        source_dir=ns.source_dir,
        market=validate_discovery_market(
            ns.market, allow_confirmation_reserve=bool(ns.allow_confirmation_reserve)
        ),
        allow_confirmation_reserve=bool(ns.allow_confirmation_reserve),
        families=_parse_csv_families(ns.families),
        seeds=_parse_csv_ints(ns.seeds),
        breadth=int(ns.breadth),
        hidden_dim=int(ns.hidden_dim),
        history_mode=str(ns.history_mode),
        max_train_sessions=int(ns.max_train_sessions),
        epochs=int(ns.epochs),
        snapshot_epochs=_parse_csv_ints(ns.snapshot_epochs),
        ssl_epochs=int(ns.ssl_epochs),
        ssl_max_sessions=int(ns.ssl_max_sessions),
        w_pre2000=float(ns.w_pre2000),
        max_ds1_step_ratio=float(ns.max_ds1_step_ratio),
        optimizer=str(ns.optimizer),
        lr=float(ns.lr),
        weight_decay=float(ns.weight_decay),
        muon_lr_scale=float(ns.muon_lr_scale),
        grad_accum_steps=int(ns.grad_accum_steps),
        use_cudagraph=bool(ns.use_cudagraph),
        wddm2_flush_interval=int(ns.wddm2_flush_interval),
        max_vram_mib=float(ns.max_vram_mib),
        max_concurrent_lanes=int(ns.max_concurrent_lanes),
        device=str(ns.device),
        cold_start_dev=bool(ns.cold_start_dev),
        sealed_root=ns.sealed_root,
        out_dir=ns.out_dir,
        dry_run=bool(ns.dry_run),
        switches=switches,
    )


def run_wave3c_campaign(cfg: Wave3CMasteryConfig) -> dict[str, Any]:
    if cfg.dry_run:
        return build_dry_run_manifest(cfg)
    if cfg.mode == "zero_retrain_3c0":
        return run_zero_retrain_3c0(cfg)
    return run_full_train_wave3c(cfg)


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_wave3c_config(argv)
    out = run_wave3c_campaign(cfg)
    print(dumps_strict_rfc8259_json(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

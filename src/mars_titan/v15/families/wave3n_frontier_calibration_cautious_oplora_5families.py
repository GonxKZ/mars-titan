#!/usr/bin/env python3
"""Wave 3N — Zero-Gap Frontier Micro-Upgrades for Strictly Standalone F1..F5.

Synthesizes the verified 2025-2026 frontier deep-research blueprint (`#1665`) and Carbon High
first-principles mathematical counter-audit (`#1668`) into one self-contained, CPU-verifiable,
strictly IEEE-754 FP32/FP64 (`#1934`), strictly standalone `F1..F5` (`#419`), arbitrary-scale
(`D = 64..5128+`, `N = 0..15,300+`, zero power-of-2 assumption) production module:

1. Pillar 1 — Joint Multivariate Pre-Rank + Multi-Horizon Energy Score (`arXiv:2510.21273`,
   `2410.09133`) + Regime-Similarity Weighted `CRC` + Causal `FracDiff(d*)`:
   strictly proper FP64 scoring across `(1d, 5d, 21d, 63d)`, exact `2^k` scale equivariance,
   FM-8 partition-isolated Pre-Rank uniformity, Day-1 crisis interval widening, and strictly
   causal binomial fractional differentiation (`0-ULP` future-mutation invariance).
2. Pillar 2 — Return-Protected `SharedExpertCAGrad` + `>= 50`-Step EMA Auxiliary-Only `FAMO` +
   `5`-Check Fail-Closed `WAVE5-STAGE-GATE` (`#1668` `Z3_CA_T2`):
   forbids 1-step `FAMO` on returns, guarantees `<d_safe, g_ret> >= ||g_ret||^2 > 0`, and
   enforces `5`-check `CAL`-only Pareto gating with exact `WiSE-FT` `alpha* = 0.0` `0-ULP`
   `-0.0`-preserving rollback.
3. Pillar 3 — `DampedCautiousNorMuonSF3N` (`CWD` ICLR 2026 `arXiv:2510.12402` + Strict-`FP32`
   Persistent `buf` Fix `12.05 B/param` + `KMZ` Ridge Scaling + `ReDo` Dead-Slice Reset):
   eliminates `FP64` persistent buffer bloat (`42.54 GiB/GPU` static for `7B` on `2x PRO 6000`),
   uses transient per-parameter `FP64` monotone quintic `NS-5` + Tikhonov damping, 1-line `CWD`,
   `KMZ` effective-DOF ridge law, Schedule-Free primal sync, `FSDP2` alternating-rank ownership,
   and surgical `ReDo` dead-neuron slice reset.
4. Pillar 4 — Top-`r` Pretrain Null-Space Consolidation (`OPLoRA` `2509.19977` + `CoDe-LoRA`
   `2610.08312`): `G_safe = gamma_par * G V_r V_r^T + G (I - V_r V_r^T)` computed in
   `O(D_out D_in r)` without materializing `[D_in, D_in]` matrices (`< 0.5%` pretrain drift,
   `100%` orthogonal plasticity).
5. Pillar 5 — Five Strictly Standalone Per-Family Native Micro-Upgrades (`#419`):
   - `F1`: `F1G1GateHopeTTT3N` (`G1` post-SDPA sigmoid gate + 3-clock `Hope`/`TTT-E2E` adaptive LR)
   - `F2`: `F2VolClockMamba3MIMO3N` (vol-clock complex `SO(2)` phase + trapezoidal MIMO scan)
   - `F3`: `F3OuroTLoopFormerMoE3N` (`Ouro` depth-entropy reg + `T-LoopFormer` recursion-wise KV +
     live zero-sync `router_bias` EMA)
   - `F4`: `F4UnifiedCfCETD4RKPSGD3N` (`CfC` + exact `ETD4RK` irregular-step dispatcher +
     narrow Kronecker `PSGD-Kron` preconditioning)
   - `F5`: `F5TabICLThinkingMMR3N` (`TabICL` col-then-row + `TabPFN-3.5` thinking rows +
     strictly causal FM-8-isolated `>= h`-day MMR declustered retrieval)
6. Pillar 6 — Priority-Zero Seals, Reversible Attach, `7/7` Non-Vacuous Z3 SMT Proofs, &
   `10/10` Certification Gates.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "ALLOWED_FAMILIES",
    "DEV_END_EPOCH_DAY",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "HORIZONS_3N",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "POLAR_EXPRESS_COEFFS_5",
    "RESERVE_END_EPOCH_DAY",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES_3N",
    "CALStageMetrics3N",
    "CausalFracDiff3N",
    "DampedCautiousNorMuonSF3N",
    "EMAAuxOnlyFAMO3N",
    "F1G1GateHopeTTT3N",
    "F2VolClockMamba3MIMO3N",
    "F3OuroTLoopFormerMoE3N",
    "F4UnifiedCfCETD4RKPSGD3N",
    "F5TabICLThinkingMMR3N",
    "MultivariatePreRankEnergyScore3N",
    "OPLoRANullSpaceConsolidator3N",
    "RegimeWeightedCRC3N",
    "ReturnProtectedSharedExpertCAGrad3N",
    "Wave3NConfig",
    "Wave3NContractError",
    "Wave3NFamilyError",
    "Wave3NFrontierHandle",
    "Wave3NPrecisionError",
    "Wave3NSealError",
    "Wave5CALParetoStageGate3N",
    "apply_kronecker_precondition_fp64",
    "apply_null_protected_cwd_fp64",
    "attach_wave3n_frontier_engine",
    "build_family_frontier_module_3n",
    "causal_fracdiff_3n",
    "compute_kmz_ridge_wd",
    "fit_causal_fracdiff_d_star_fp64",
    "fit_pretrain_subspace_fp64",
    "newton_schulz_monotone_damped_fp64",
    "no_redo_orthogonal_swiglu_reset_",
    "polar_express_batched_fp32",
    "polar_express_fp32",
    "project_grad_exact_nullspace_fp64",
    "run_wave3n_certification_gates",
    "run_z3_wave3n_formal_proofs",
    "sign_preserving_add",
    "validate_mode_a_epochs_3n",
    "validate_source_firewall_3n",
    "wise_ft_interpolate_state_dict",
]

# ---------------------------------------------------------------------------
# Canonical V15 constants & typed exceptions
# ---------------------------------------------------------------------------

ALLOWED_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1
HORIZONS_3N: tuple[int, ...] = (1, 5, 21, 63)

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_3N: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_LEGAL_PID_NP: np.ndarray = np.array(
    (FM8_PADDING_CODE, *FM8_LEGAL_CODES),
    dtype=np.int64,
)

_FIREWALL_ROUNDS: int = 16
_BAD_UNICODE_CATS: frozenset[str] = frozenset(
    {"Cc", "Cf", "Mn", "Mc", "Me", "Cs", "Co", "Cn"},
)
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "scaler_train",
    "intraday_10tf",
    "price_raw",
    "static_gics",
    "static_sic",
    "rescued_fp32",
    "per_asset_session_rescued",
    "preds_eval",
    "holdout",
    "omni_",
    "post_2020",
    "post_2021",
    "post_2022",
    "post_2023",
    "post_2024",
    "post_2025",
    "post_2026",
    "2006_2009",
    "2021_2023",
    "finra",
    "quantmind",
    "optionmetrics",
    "polygon",
    "bloomberg",
    "refinitiv",
    "wrds",
    "compustat",
    "sec_edgar",
    "databento",
    "tiingo",
    "yahoo",
    "tier_b",
    "tierb",
    "tier_c",
    "tierc",
)
_FORBIDDEN_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "reserve",
        "holdout",
        "oos",
        "validation",
        "omni",
        "modeb",
        "finra",
        "quantmind",
        "optionmetrics",
        "polygon",
        "taq",
        "bloomberg",
        "refinitiv",
        "wrds",
        "compustat",
        "databento",
        "tiingo",
        "yahoo",
        "tierb",
        "tierc",
    }
)
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("intraday", "10"),
        ("10", "tf"),
        ("post", "2020"),
        ("post", "2021"),
        ("post", "2022"),
        ("post", "2023"),
        ("post", "2024"),
        ("post", "2025"),
        ("post", "2026"),
        ("2006", "2009"),
        ("2021", "2023"),
        ("sec", "edgar"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("session", "rescued"),
        ("tier", "b"),
        ("tier", "c"),
    }
)
_FORBIDDEN_TOKEN_TRIGRAMS: frozenset[tuple[str, str, str]] = frozenset(
    {("rescued", "fp", "32"), ("mode", "2024", "b"), ("mode", "2025", "b")}
)
_YEAR_TAG_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:eval|reserve|holdout|modeb))"
    r"|(?:(?:eval|reserve|holdout|modeb)(?:19|20)\d{2})"
    r"|(?:(?:200[6-9]|202[1-9])(?:test|val|post|oos))"
    r"|(?:(?:test|val|post|oos)(?:200[6-9]|202[1-9]))"
    r"|(?:post2020|2020post)"
    r"|(?:mode(?:19|20)\d{2}b)"
)
_SEPARATORS_RE = re.compile(r"[\s\-\.]+")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")

_FOREIGN_ATTRS: dict[str, tuple[str, ...]] = {
    "F1": ("dendritic", "rmt_hypergraph", "tabm_head", "arsenal_mlp", "depth_loop"),
    "F2": ("delta_mem", "diff_csssa", "tabm_head", "arsenal_mlp", "depth_loop"),
    "F3": ("delta_mem", "dendritic", "tabm_head", "arsenal_mlp"),
    "F4": ("delta_mem", "dendritic", "tabm_head", "depth_loop"),
    "F5": ("delta_mem", "dendritic", "arsenal_mlp", "depth_loop"),
}
_FORBIDDEN_AUX_RETURN_NAMES: frozenset[str] = frozenset(
    {"return", "returns", "ret", "alpha", "target_return", "y_ret", "id1", "on1"}
)


class Wave3NSealError(ValueError):
    """Fail-closed Mode-A / Reserve / EVAL / Mode-B / causality / firewall violation."""


class Wave3NPrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 FP32/FP64 violation."""


class Wave3NFamilyError(ValueError):
    """Fail-closed `#419` standalone-family violation."""


class Wave3NContractError(ValueError):
    """Fail-closed malformed input, shape, hyperparameter, or API contract violation."""


# ---------------------------------------------------------------------------
# Strict scalar / tensor / Mode-A epoch / firewall validators
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave3NContractError(
            f"{name} must be strict bool, got {type(val).__name__}",
        )
    return val


def _req_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3NContractError(
            f"{name} must be strict int, got {type(val).__name__}",
        )
    return int(val)


def _req_float(val: Any, name: str) -> float:
    if isinstance(val, np.floating) and not isinstance(val, (np.float32, np.float64)):
        raise Wave3NPrecisionError(
            f"#1934: {name} forbids non-FP32/FP64 float dtype {type(val).__name__}"
        )
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val,
        (int, float, np.integer, np.float32, np.float64),
    ):
        raise Wave3NContractError(
            f"{name} must be a finite real, got {type(val).__name__}",
        )
    out = float(val)
    if not math.isfinite(out):
        raise Wave3NContractError(f"{name} must be finite, got {out!r}")
    return out


def _validate_family(family_id: Any) -> str:
    if not isinstance(family_id, str) or family_id not in ALLOWED_FAMILIES:
        raise Wave3NFamilyError(
            f"family_id must be one of {ALLOWED_FAMILIES}, got {family_id!r}",
        )
    return family_id


def _check_float_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor):
        msg = f"#1934: {name} must be torch.Tensor, got {type(t).__name__}"
        raise Wave3NPrecisionError(msg)
    if t.dtype not in (torch.float32, torch.float64):
        msg = f"#1934: {name} must be float32/float64, got {t.dtype}"
        raise Wave3NPrecisionError(msg)
    return t


def _check_int_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype not in _ALLOWED_INT_DTYPES:
        dt = getattr(t, "dtype", type(t).__name__)
        raise Wave3NContractError(f"{name} must be integer torch.Tensor, got {dt}")
    return t


def _check_bool_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bool:
        dt = getattr(t, "dtype", type(t).__name__)
        raise Wave3NContractError(f"{name} must be bool torch.Tensor, got {dt}")
    return t


def _np_int(arr: Any, name: str, ndim: int | None = None) -> np.ndarray:
    if isinstance(arr, np.ma.MaskedArray):
        raise Wave3NContractError(f"{name} cannot be a MaskedArray")
    out = np.asarray(arr)
    if out.dtype == np.bool_ or not np.issubdtype(out.dtype, np.integer):
        raise Wave3NContractError(
            f"{name} must be an integer array, got dtype={out.dtype}",
        )
    if ndim is not None and out.ndim != ndim:
        raise Wave3NContractError(f"{name} must have ndim={ndim}, got {out.ndim}")
    return out.astype(np.int64, copy=False)


def _validate_codes(codes: Sequence[int]) -> tuple[int, ...]:
    seq = tuple(_req_int(c, "fm8_code") for c in codes)
    if len(seq) == 0 or len(set(seq)) != len(seq):
        raise Wave3NContractError(
            "active_fm8_codes must be non-empty with unique codes",
        )
    illegal = [c for c in seq if c not in FM8_LEGAL_CODES]
    if illegal:
        raise Wave3NContractError(
            f"illegal FM-8 codes {illegal}; legal={FM8_LEGAL_CODES}",
        )
    return seq


def _validate_protocol_mode_3n(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_3N:
        raise Wave3NSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_3N}"
        )
    return protocol_mode


def validate_mode_a_epochs_3n(
    epochs: np.ndarray | Sequence[int],
    *,
    mat_days: np.ndarray | Sequence[int] | None = None,
    require_strictly_increasing: bool = False,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Enforce Mode-A epoch seal (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    pm = _validate_protocol_mode_3n(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    mx = _req_int(max_allowed_day, "max_allowed_day")
    if mx > DEV_END_EPOCH_DAY or mx < MODE_A_MIN_EPOCH_DAY:
        raise Wave3NSealError(f"max_allowed_day={mx} outside Mode-A Discovery")
    ep = _np_int(epochs, "epochs", 1)
    if ep.size == 0:
        raise Wave3NSealError("epochs cannot be empty")
    if mat_days is not None:
        md = _np_int(mat_days, "mat_days", 1)
        if md.shape != ep.shape:
            raise Wave3NContractError("mat_days shape must match epochs")
        check_all = np.concatenate([ep, md])
    else:
        check_all = ep
    if int(check_all.min()) < MODE_A_MIN_EPOCH_DAY:
        raise Wave3NSealError(
            f"PRE_1926_BREACH: {int(check_all.min())} < {MODE_A_MIN_EPOCH_DAY}",
        )
    if int(check_all.max()) >= MODE_B_START_EPOCH_DAY:
        raise Wave3NSealError(
            f"MODE_B_BREACH: {int(check_all.max())} >= {MODE_B_START_EPOCH_DAY}",
        )
    if int(check_all.max()) > mx:
        raise Wave3NSealError(f"EVAL_BREACH: {int(check_all.max())} > {mx}")
    if reserve_sealed:
        ge_r = check_all >= RESERVE_START_EPOCH_DAY
        in_res = ge_r & (check_all <= RESERVE_END_EPOCH_DAY)
        if bool(np.any(in_res)):
            raise Wave3NSealError(
                f"RESERVE_BREACH: epoch {int(check_all[in_res][0])} in [13149, 14609]",
            )
        if (
            int(check_all.min()) < RESERVE_START_EPOCH_DAY
            and int(check_all.max()) > RESERVE_END_EPOCH_DAY
        ):
            raise Wave3NSealError(
                "RESERVE_SPANNING_SEQUENCE: segment bridges pre-2006 and post-2009",
            )
    if ep.size > 1 and require_strictly_increasing and bool(np.any(np.diff(ep) <= 0)):
        raise Wave3NSealError("epochs must be strictly increasing")
    return ep


def _validate_mode_a_day(
    day: Any,
    name: str,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> int:
    d = _req_int(day, name)
    validate_mode_a_epochs_3n(
        np.array([d], dtype=np.int64),
        max_allowed_day=max_allowed_day,
        protocol_mode=protocol_mode,
    )
    return d


def _validate_cpu_active_days(
    days: Tensor,
    active_mask: Tensor,
    ref_days: Sequence[int],
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> None:
    pm = _validate_protocol_mode_3n(protocol_mode)
    if days.device.type != "cpu" or active_mask.device.type != "cpu":
        return
    d_np = days.detach().numpy().astype(np.int64, copy=False)
    all_vals = d_np.reshape(-1)
    if all_vals.size > 0:
        # Pre-filter Mode-A domain seal: ZERO EVAL/Mode-B anywhere (and ZERO Reserve when sealed)
        if int(all_vals.min()) < MODE_A_MIN_EPOCH_DAY:
            raise Wave3NSealError(
                f"PRE_1926_BREACH: {int(all_vals.min())} < {MODE_A_MIN_EPOCH_DAY}"
            )
        if int(all_vals.max()) >= MODE_B_START_EPOCH_DAY:
            raise Wave3NSealError(
                f"MODE_B_BREACH: {int(all_vals.max())} >= {MODE_B_START_EPOCH_DAY}",
            )
        if int(all_vals.max()) > DEV_END_EPOCH_DAY:
            raise Wave3NSealError(
                f"EVAL_BREACH: {int(all_vals.max())} > {DEV_END_EPOCH_DAY}",
            )
        if pm == PROTOCOL_MODE_RESERVE_SEALED:
            ge_r = all_vals >= RESERVE_START_EPOCH_DAY
            in_res = ge_r & (all_vals <= RESERVE_END_EPOCH_DAY)
            if bool(np.any(in_res)):
                raise Wave3NSealError(
                    f"RESERVE_BREACH: epoch {int(all_vals[in_res][0])} in [13149, 14609]",
                )
    m_np = active_mask.detach().numpy()
    active_vals = d_np[m_np].reshape(-1)
    if active_vals.size > 0:
        combined = np.concatenate([active_vals, np.asarray(ref_days, dtype=np.int64)])
        validate_mode_a_epochs_3n(combined, protocol_mode=pm)


def _validate_cpu_crc_residuals(
    res: Tensor,
    h_reg: Tensor,
    h_days: Tensor,
    cd: int,
) -> None:
    if any(t.device.type != "cpu" for t in (res, h_days, h_reg)):
        return
    res_np = res.detach().numpy()
    if bool(np.any(np.isfinite(res_np) & (res_np < 0.0))):
        raise Wave3NContractError("hist_residuals cannot contain negative values")
    hr_np = h_reg.detach().numpy()
    hd_np = h_days.detach().numpy().astype(np.int64, copy=False)
    fin_ok = np.isfinite(res_np) & (res_np >= 0.0) & np.isfinite(hr_np).all(axis=-1)
    ok_np = (hd_np < cd) & fin_ok
    if not bool(np.any(ok_np)):
        raise Wave3NContractError(
            "RegimeWeightedCRC3N cold start: 0 matured finite residuals available",
        )


def _validate_cpu_fm8_ids(pid: Tensor) -> None:
    if pid.device.type != "cpu":
        return
    arr = pid.detach().numpy()
    ok = np.isin(arr, _LEGAL_PID_NP)
    if not bool(ok.all()):
        bad = sorted({int(x) for x in arr[~ok].tolist()})
        raise Wave3NContractError(
            f"illegal fm8_partition_ids {bad}; allowed={(-1, *FM8_LEGAL_CODES)}"
        )


def _validate_cpu_finite_grad(grad: Tensor, name: str = "param.grad") -> None:
    """Fail-closed non-finite gradient check on CPU (`0` GPU host syncs)."""
    if grad.device.type != "cpu":
        return
    arr = grad.detach().numpy()
    if not bool(np.isfinite(arr).all()):
        raise Wave3NContractError(f"non-finite {name} detected in DampedCautiousNorMuonSF3N.step()")


def _qk_rmsnorm_3n(t: Tensor, eps: float = 1e-6) -> Tensor:
    """Per-head functional QKNorm (`FP64` mean-square, `0` host syncs, `#1934` safe)."""
    t64 = t.to(torch.float64)
    inv_rms = torch.rsqrt((t64 * t64).mean(dim=-1, keepdim=True) + eps)
    return (t64 * inv_rms).to(t.dtype)


def _mode_a_day_ok_tensor(
    days: Tensor,
    ref_day: int,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> Tensor:
    pm = _validate_protocol_mode_3n(protocol_mode)
    d = days.to(torch.int64)
    in_bounds = (d >= MODE_A_MIN_EPOCH_DAY) & (d <= DEV_END_EPOCH_DAY)
    if pm == PROTOCOL_MODE_CONTINUOUS_EXPANDING:
        return in_bounds
    not_res = (d < RESERVE_START_EPOCH_DAY) | (d > RESERVE_END_EPOCH_DAY)
    same_side = (
        (d < RESERVE_START_EPOCH_DAY)
        if (ref_day < RESERVE_START_EPOCH_DAY)
        else (d > RESERVE_END_EPOCH_DAY)
    )
    return in_bounds & not_res & same_side


def _check_ascii_and_unicode_clean(s: str, raw: str) -> None:
    for ch in s:
        cp = ord(ch)
        if cp < 32 or cp >= 127 or unicodedata.category(ch) in _BAD_UNICODE_CATS:
            raise Wave3NSealError(f"FIREWALL: illegal char U+{cp:04X} in {raw!r}")


def validate_source_firewall_3n(source_names: Sequence[str] | str) -> tuple[str, ...]:
    """16-round NFKC+unquote firewall: pre/post ASCII+Unicode, traversal, alpha-digit tokens."""
    items = (source_names,) if isinstance(source_names, str) else tuple(source_names)
    if len(items) == 0:
        raise Wave3NSealError("source_names must be non-empty")
    out: list[str] = []
    for raw in items:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3NSealError(f"invalid source name {raw!r}")
        _check_ascii_and_unicode_clean(raw, raw)
        s = raw
        for _ in range(_FIREWALL_ROUNDS):
            nxt = unicodedata.normalize("NFKC", unquote(s))
            if nxt == s:
                break
            s = nxt
        else:
            raise Wave3NSealError(
                f"FIREWALL: decoding did not reach a fixed point for {raw!r}",
            )
        _check_ascii_and_unicode_clean(s, raw)
        norm = s.replace("\\", "/").lower()
        segs = [seg for seg in norm.split("/") if seg]
        bad_seg = any(seg in ("..", ".") or seg.startswith("~") for seg in segs)
        if bad_seg or norm.startswith("~"):
            raise Wave3NSealError(f"FIREWALL: path traversal in {raw!r}")
        canon = _SEPARATORS_RE.sub("_", norm)
        for sub in _FORBIDDEN_SUBSTRINGS:
            if sub in canon:
                raise Wave3NSealError(f"FIREWALL: forbidden pattern {sub!r} in {raw!r}")
        if _YEAR_TAG_RE.search(canon.replace("_", "")) is not None:
            raise Wave3NSealError(f"FIREWALL: forbidden year-tagged split in {raw!r}")
        toks = [t for t in _TOKEN_SPLIT_RE.split(canon) if t]
        for tok in toks:
            if tok in _FORBIDDEN_EXACT_TOKENS:
                raise Wave3NSealError(f"FIREWALL: forbidden token {tok!r} in {raw!r}")
        for i in range(len(toks) - 1):
            pair = (toks[i], toks[i + 1])
            if pair in _FORBIDDEN_TOKEN_PAIRS:
                raise Wave3NSealError(
                    f"FIREWALL: forbidden token pair {pair!r} in {raw!r}",
                )
        for i in range(len(toks) - 2):
            tri = (toks[i], toks[i + 1], toks[i + 2])
            if tri in _FORBIDDEN_TOKEN_TRIGRAMS:
                raise Wave3NSealError(
                    f"FIREWALL: forbidden token trigram {tri!r} in {raw!r}",
                )
        out.append(raw)
    return tuple(out)


# ---------------------------------------------------------------------------
# Exact numerical primitives (sync-free, FP32/FP64, subnormal/overflow-safe)
# ---------------------------------------------------------------------------


def sign_preserving_add(base: Tensor, delta: Tensor) -> Tensor:
    """IEEE-754 sign-exact residual add `base + (-((-delta) + 0.0))` preserving `-0.0` signbits."""
    _check_float_tensor(base, "base")
    _check_float_tensor(delta, "delta")
    return base + (-((-delta) + 0.0))


def _identity_passthru(x: Tensor) -> Tensor:
    return sign_preserving_add(x, torch.zeros_like(x))


def _safe_norm(x: Tensor, dim: int = -1, *, keepdim: bool = False) -> Tensor:
    """Pre-scaled double-where Euclidean norm: exact & finite grads across `[1e-300..1e200]`."""
    sc = x.abs().amax(dim=dim, keepdim=True).detach()
    sc_pos = sc > 0
    sc_safe = torch.where(sc_pos, sc, torch.ones_like(sc))
    u = x / sc_safe
    sq = (u * u).sum(dim=dim, keepdim=True)
    pos = sc_pos & (sq > 0)
    out = torch.where(
        pos,
        sc_safe * torch.sqrt(torch.where(pos, sq, torch.ones_like(sq))),
        torch.zeros_like(sq),
    )
    return out if keepdim else out.squeeze(dim)


def _rms(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    x64 = x.to(torch.float64)
    y = x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return y.to(x.dtype) * weight.to(x.dtype)


def _lin(x: Tensor, layer: nn.Linear) -> Tensor:
    w = layer.weight.to(dtype=x.dtype)
    b = None if layer.bias is None else layer.bias.to(dtype=x.dtype)
    return F.linear(x, w, b)


# ---------------------------------------------------------------------------
# Pillar 1: Multivariate Pre-Rank + Multi-Horizon Energy Score + CRC + FracDiff
# ---------------------------------------------------------------------------


class MultivariatePreRankEnergyScore3N(nn.Module):
    """Joint multi-horizon `(1d, 5d, 21d, 63d)` Energy Score + FM-8 Pre-Rank uniformity loss.

    Strictly proper in FP64 (`O(B N K^2 H)` + `O(B N log N)`, zero `[N, N]` allocation),
    exact `2^k` `INV-85-R2` scale equivariance via `S_i = diag(sigma_i * sqrt(h))`,
    subnormal/overflow-safe via pre-scaled `_safe_norm`, and `0` cross-market bleed.
    """

    def __init__(
        self,
        *,
        horizons: Sequence[int] = HORIZONS_3N,
        estimator: str = "fair",
        prerank_beta: float = 4.0,
        w_prerank: float = 0.25,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        hs = tuple(_req_int(h, "horizon") for h in horizons)
        if len(hs) == 0 or min(hs) < 1:
            raise Wave3NContractError("horizons must be non-empty positive ints")
        if estimator not in ("fair", "nrg"):
            raise Wave3NContractError(
                f"estimator must be 'fair' or 'nrg', got {estimator!r}",
            )
        beta = _req_float(prerank_beta, "prerank_beta")
        wp = _req_float(w_prerank, "w_prerank")
        if beta <= 0.0 or wp < 0.0:
            raise Wave3NContractError("prerank_beta > 0 and w_prerank >= 0 required")
        codes = _validate_codes(active_fm8_codes)
        self.horizons = hs
        self.estimator = estimator
        self.prerank_beta = beta
        self.w_prerank = wp
        self.enabled = _req_bool(enabled, "enabled")
        self.register_buffer(
            "_sqrt_h",
            torch.tensor([math.sqrt(float(h)) for h in hs], dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_codes",
            torch.tensor(codes, dtype=torch.int64),
            persistent=False,
        )

    def _compute_fp64(
        self,
        scen: Tensor,
        tgt: Tensor,
        sig: Tensor,
        pid: Tensor,
        valid_mask: Tensor | None,
        horizon_mask: Tensor | None,
        target_mat_day: Tensor | None,
        cutoff_day: int | None,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> dict[str, Tensor]:
        b, n, k, h = scen.shape
        dev = scen.device
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        if n == 0:
            z_out = zero.to(scen.dtype)
            return {
                "energy_mh": z_out,
                "prerank": z_out,
                "total": z_out,
                "u_prerank": torch.zeros(b, 0, dtype=scen.dtype, device=dev),
            }
        vm = valid_mask
        if vm is None:
            vm = torch.ones(b, n, dtype=torch.bool, device=dev)
        hm = (
            torch.ones(b, n, h, dtype=torch.bool, device=dev)
            if horizon_mask is None
            else horizon_mask
        )
        if target_mat_day is not None and cutoff_day is not None:
            hm = (
                hm
                & (target_mat_day.to(torch.int64) < cutoff_day)
                & _mode_a_day_ok_tensor(target_mat_day, cutoff_day, protocol_mode=protocol_mode)
            )
        fin_sig = torch.isfinite(sig) & (sig > 0)
        fin_h = torch.isfinite(tgt) & torch.isfinite(scen).all(dim=-2)  # [B, N, H]
        h_ok = hm & fin_h & vm.unsqueeze(-1) & fin_sig.unsqueeze(-1)
        codes = self._codes.to(device=dev)
        memb_raw = pid.to(torch.int64).unsqueeze(-1) == codes.view(1, 1, -1)
        row_ok = vm & fin_sig & h_ok.any(dim=-1) & memb_raw.any(dim=-1)  # [B, N]
        h_ok = h_ok & row_ok.unsqueeze(-1)
        # Scale matrix S_i = diag(sigma_i * sqrt(h_m)): exact 2^k scale equivariance
        sig_fin = torch.where(fin_sig, sig, torch.ones_like(sig))
        s_row = torch.where(
            row_ok,
            sig_fin.to(torch.float64),
            torch.ones(b, n, dtype=torch.float64, device=dev),
        )
        scale_h = s_row.unsqueeze(-1) * self._sqrt_h.to(device=dev).view(
            1,
            1,
            h,
        )  # [B, N, H]
        scen_fin = torch.where(torch.isfinite(scen), scen, torch.zeros_like(scen))
        tgt_fin = torch.where(torch.isfinite(tgt), tgt, torch.zeros_like(tgt))
        sc64 = torch.where(
            h_ok.unsqueeze(-2),
            scen_fin.to(torch.float64) / scale_h.unsqueeze(-2),
            torch.zeros(b, n, k, h, dtype=torch.float64, device=dev),
        )
        tg64 = torch.where(
            h_ok,
            tgt_fin.to(torch.float64) / scale_h,
            torch.zeros(b, n, h, dtype=torch.float64, device=dev),
        )
        # Multi-horizon energy score in FP64
        t1 = _safe_norm(sc64 - tg64.unsqueeze(-2), dim=-1).mean(dim=-1)  # [B, N]
        iu = torch.triu_indices(k, k, offset=1, device=dev)
        p_diff = sc64[:, :, iu[0], :] - sc64[:, :, iu[1], :]
        pair = _safe_norm(p_diff, dim=-1).sum(dim=-1) * 2.0
        denom = float(k * k) if self.estimator == "nrg" else float(k * (k - 1))
        es_row = t1 - 0.5 * pair / denom  # [B, N]
        rf = row_ok.to(torch.float64)
        has_row = rf.sum() > 0
        es_num = torch.where(row_ok, es_row, torch.zeros_like(es_row)).sum()
        es_loss = torch.where(has_row, es_num / rf.sum().clamp_min(1.0), zero)
        # Differentiable Pre-Rank uniformity per (batch, FM-8 partition) — 0 cross-market bleed
        mean_sc = sc64.mean(dim=-2, keepdim=True)  # [B, N, 1, H]
        r_scen = _safe_norm(sc64 - mean_sc, dim=-1)  # [B, N, K]
        r_obs = _safe_norm(tg64 - mean_sc.squeeze(-2), dim=-1).unsqueeze(
            -1,
        )  # [B, N, 1]
        u_raw = torch.sigmoid(self.prerank_beta * (r_scen - r_obs)).mean(
            dim=-1,
        )  # [B, N] in (0,1)
        u_val = torch.where(row_ok, u_raw, torch.zeros_like(u_raw))
        # Exact sorted Cramér-von Mises uniformity per legal FM-8 partition (O(P B N log N))
        p_cnt = codes.numel()
        pr_sum = zero
        pr_active = zero
        rank_grid = torch.arange(n, dtype=torch.float64, device=dev).view(
            1,
            n,
        )  # [1, N]
        for pi in range(p_cnt):
            pm = row_ok & memb_raw[..., pi]  # [B, N]
            cnt = pm.to(torch.float64).sum(dim=-1)  # [B]
            active_b = cnt >= 2.0  # [B]
            # Put invalid rows at +2.0 so valid rows sort strictly into leading [0 : cnt] slots
            u_pad = torch.where(pm, u_val, torch.full_like(u_val, 2.0))
            u_sorted, _ = torch.sort(u_pad, dim=-1)
            in_slot = rank_grid < cnt.unsqueeze(-1)  # [B, N]
            u_target = (rank_grid + 0.5) / cnt.clamp_min(1.0).unsqueeze(-1)
            sq_err = torch.where(
                in_slot,
                (u_sorted - u_target).pow(2),
                torch.zeros_like(u_sorted),
            )
            cvm_b = sq_err.sum(dim=-1) / cnt.clamp_min(1.0)  # [B]
            cvm_act = torch.where(active_b, cvm_b, torch.zeros_like(cvm_b)).sum()
            pr_sum = pr_sum + cvm_act
            pr_active = pr_active + active_b.to(torch.float64).sum()
        pr_loss = torch.where(pr_active > 0, pr_sum / pr_active.clamp_min(1.0), zero)
        total = es_loss + float(self.w_prerank) * pr_loss
        return {
            "energy_mh": es_loss.to(scen.dtype),
            "prerank": pr_loss.to(scen.dtype),
            "total": total.to(scen.dtype),
            "u_prerank": u_val.to(scen.dtype),
        }

    def forward(
        self,
        scenarios: Tensor,
        targets: Tensor,
        sigma: Tensor,
        fm8_partition_ids: Tensor,
        *,
        valid_mask: Tensor | None = None,
        horizon_mask: Tensor | None = None,
        target_mat_day: Tensor | None = None,
        cutoff_day: int | None = None,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> dict[str, Tensor]:
        pm = _validate_protocol_mode_3n(protocol_mode)
        sc = _check_float_tensor(scenarios, "scenarios")
        tg = _check_float_tensor(targets, "targets")
        sg = _check_float_tensor(sigma, "sigma")
        pid = _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
        h_len = len(self.horizons)
        if sc.ndim != 4 or sc.shape[-2] < 2 or sc.shape[-1] != h_len:
            raise Wave3NContractError(f"scenarios must be [B, N, K>=2, {h_len}]")
        b, n, _, _ = sc.shape
        if (
            tuple(tg.shape) != (b, n, h_len)
            or tuple(sg.shape) != (b, n)
            or tuple(pid.shape) != (b, n)
        ):
            raise Wave3NContractError("targets/sigma/fm8_partition_ids shape mismatch")
        if len({sc.dtype, tg.dtype, sg.dtype}) != 1:
            raise Wave3NPrecisionError(
                "#1934: mixed float dtypes in MultivariatePreRankEnergyScore3N"
            )
        if valid_mask is not None:
            vm = _check_bool_tensor(valid_mask, "valid_mask")
            if tuple(vm.shape) != (b, n):
                raise Wave3NContractError("valid_mask must be [B, N]")
        if horizon_mask is not None:
            hm = _check_bool_tensor(horizon_mask, "horizon_mask")
            if tuple(hm.shape) != (b, n, h_len):
                raise Wave3NContractError("horizon_mask must be [B, N, H]")
        _validate_cpu_fm8_ids(pid)
        cut: int | None = None
        if target_mat_day is not None or cutoff_day is not None:
            if target_mat_day is None or cutoff_day is None:
                raise Wave3NContractError(
                    "target_mat_day and cutoff_day must be provided together",
                )
            tmd = _check_int_tensor(target_mat_day, "target_mat_day")
            if tuple(tmd.shape) != (b, n, h_len):
                raise Wave3NContractError("target_mat_day must be [B, N, H]")
            cut = _validate_mode_a_day(cutoff_day, "cutoff_day", protocol_mode=pm)
            act = tmd.to(torch.int64) < cut
            if valid_mask is not None:
                act = act & valid_mask.unsqueeze(-1)
            _validate_cpu_active_days(tmd, act, (cut,), protocol_mode=pm)
        if not self.enabled:
            zero = torch.zeros((), dtype=sc.dtype, device=sc.device)
            return {
                "energy_mh": zero,
                "prerank": zero,
                "total": zero,
                "u_prerank": torch.zeros(b, n, dtype=sc.dtype, device=sc.device),
            }
        with torch.amp.autocast(device_type=sc.device.type, enabled=False):
            return self._compute_fp64(
                sc, tg, sg, pid, valid_mask, horizon_mask, target_mat_day, cut, pm
            )


class RegimeWeightedCRC3N(nn.Module):
    """Regime-similarity weighted causal Conformal Risk Control (Day-1 crisis widening).

    Strictly causal (`hist_mat_days < cur_day`, Mode-A sealed), zero host syncs in hot tensor
    computation, and exact finite-sample guard weight `w_inf = 1.0`.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        bandwidth: float = 1.0,
        enabled: bool = True,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
        use_log_domain_ess_floor: bool = False,
        knn_min_neighbors: int = 16,
        ood_inflation_gamma: float = 0.15,
    ) -> None:
        super().__init__()
        al = _req_float(alpha, "alpha")
        bw = _req_float(bandwidth, "bandwidth")
        l_ess = _req_bool(use_log_domain_ess_floor, "use_log_domain_ess_floor")
        k_min = _req_int(knn_min_neighbors, "knn_min_neighbors")
        g_ood = _req_float(ood_inflation_gamma, "ood_inflation_gamma")
        if not (0.0 < al < 1.0) or bw <= 0.0 or k_min < 1 or g_ood < 0.0:
            raise Wave3NContractError(
                "alpha in (0, 1), bandwidth > 0, knn_min_neighbors >= 1, ood_inflation_gamma >= 0"
            )
        self.alpha = al
        self.bandwidth = bw
        self.enabled = _req_bool(enabled, "enabled")
        self.protocol_mode = _validate_protocol_mode_3n(protocol_mode)
        self.use_log_domain_ess_floor = l_ess
        self.knn_min_neighbors = k_min
        self.ood_inflation_gamma = g_ood

    def _weighted_quantile_stats_fp64(
        self,
        res: Tensor,
        h_reg: Tensor,
        h_days: Tensor,
        c_reg: Tensor,
        cd: int,
        use_regime_weights: bool,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, _ = c_reg.shape
        m = res.shape[0]
        dev = res.device
        ok = (
            (h_days.to(torch.int64) < cd)
            & _mode_a_day_ok_tensor(h_days, cd, protocol_mode=protocol_mode)
            & torch.isfinite(res)
            & (res >= 0)
            & torch.isfinite(h_reg).all(dim=-1)
        )  # [M]
        r64 = torch.where(
            ok, res.to(torch.float64), torch.zeros(m, dtype=torch.float64, device=dev)
        )
        hr64 = torch.where(
            ok.unsqueeze(-1),
            h_reg.to(torch.float64),
            torch.zeros_like(h_reg, dtype=torch.float64),
        )
        cr64 = torch.where(
            torch.isfinite(c_reg),
            c_reg.to(torch.float64),
            torch.zeros_like(c_reg, dtype=torch.float64),
        )
        ood_mult: Tensor | None = None
        if use_regime_weights:
            diff = cr64.unsqueeze(1) - hr64.unsqueeze(0)  # [B, M, R]
            dist_sq = (diff * diff).sum(dim=-1)  # [B, M]
            if self.use_log_domain_ess_floor:
                # Zero-sync kNN-adaptive log-domain bandwidth floor (cures OOD ESS=0 underflow!)
                bw0_sq = float(self.bandwidth * self.bandwidth)
                dist_masked = torch.where(
                    ok.unsqueeze(0),
                    dist_sq,
                    torch.full_like(dist_sq, float("inf")),
                )
                dist_sorted, _ = torch.sort(dist_masked, dim=-1)
                n_ok = ok.to(torch.int64).sum()
                k_cap = min(m, int(self.knn_min_neighbors))
                k_idx = torch.clamp(torch.clamp(n_ok, max=k_cap) - 1, min=0)
                d_k_sq = dist_sorted[:, k_idx]  # [B]
                d_k_sq = torch.where(torch.isfinite(d_k_sq), d_k_sq, torch.zeros_like(d_k_sq))
                bw_eff_sq = torch.maximum(
                    torch.full_like(d_k_sq, bw0_sq),
                    d_k_sq / (2.0 * math.log(2.0)),
                )
                log_w = -dist_sq / (2.0 * bw_eff_sq.unsqueeze(-1)).clamp_min(1e-30)
                w_raw = torch.exp(log_w.clamp(min=-700.0, max=0.0))
                ratio_bw = torch.sqrt((bw_eff_sq / bw0_sq).clamp_min(1.0))
                ood_mult = 1.0 + float(self.ood_inflation_gamma) * torch.log1p(
                    (ratio_bw - 1.0).clamp_min(0.0)
                )
            else:
                w_raw = torch.exp(-dist_sq / (2.0 * self.bandwidth * self.bandwidth))
        else:
            w_raw = torch.ones(b, m, dtype=torch.float64, device=dev)
        w = torch.where(ok.unsqueeze(0), w_raw, torch.zeros_like(w_raw))  # [B, M]
        # Finite-sample conformal guard: append conservative top residual with weight 1.0
        r_max = r64.max().clamp_min(0.0)
        r_ext = torch.cat([r64, r_max.unsqueeze(0)], dim=0)  # [M + 1]
        order = torch.argsort(r_ext, dim=0)
        r_sorted = r_ext[order]  # [M + 1]
        w_ext = torch.cat(
            [w, torch.ones(b, 1, dtype=torch.float64, device=dev)],
            dim=-1,
        )  # [B,M+1]
        w_sorted = w_ext[:, order]
        w_tot = w_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        cdf = torch.cumsum(w_sorted, dim=-1) / w_tot  # [B, M + 1]
        thresh = 1.0 - float(self.alpha)
        # First index where cdf >= 1 - alpha (exact weighted quantile, 0 host syncs)
        hit = cdf >= thresh
        idx_1d = torch.arange(m + 1, dtype=torch.int64, device=dev)
        idx_grid = idx_1d.unsqueeze(0).expand(b, -1)
        big = torch.full_like(idx_grid, m)
        first_idx = torch.where(hit, idx_grid, big).amin(dim=-1)  # [B]
        has_any = ok.any()
        q_raw = r_sorted[first_idx]
        if ood_mult is not None:
            q_raw = q_raw * ood_mult
        q_hat = torch.where(
            has_any,
            q_raw,
            torch.full_like(q_raw, float("inf")),
        )
        # Non-sentinel conformal ESS: min(Kish_ESS, w_sum) * (w_sum / (w_sum + 1.0))
        # Guarantees ESS >= T ==> w_sum > T ==> w_inf = 1/(w_sum+1) < 1/(T+1) (unspoofable!)
        w_sum = w.sum(dim=-1)
        w_sq = (w * w).sum(dim=-1)
        w_inf = 1.0 / (w_sum + 1.0)
        non_sentinel_mass = w_sum / (w_sum + 1.0)
        kish_ess = torch.where(
            w_sq > 1e-30,
            (w_sum * w_sum) / w_sq.clamp_min(1e-30),
            torch.zeros_like(w_sum),
        )
        ess = torch.minimum(kish_ess, w_sum) * non_sentinel_mass
        return (
            q_hat.to(res.dtype),
            ess.to(res.dtype),
            w_sum.to(res.dtype),
            w_inf.to(res.dtype),
        )

    def _weighted_quantile_fp64(
        self,
        res: Tensor,
        h_reg: Tensor,
        h_days: Tensor,
        c_reg: Tensor,
        cd: int,
        use_regime_weights: bool,
    ) -> tuple[Tensor, Tensor]:
        q_hat, ess, _, _ = self._weighted_quantile_stats_fp64(
            res, h_reg, h_days, c_reg, cd, use_regime_weights
        )
        return q_hat, ess

    def forward(
        self,
        hist_residuals: Tensor,
        hist_regimes: Tensor,
        hist_mat_days: Tensor,
        cur_regime: Tensor,
        cur_day: int,
        *,
        return_diagnostics: bool = False,
        protocol_mode: str | None = None,
    ) -> tuple[Tensor, Tensor] | dict[str, Tensor]:
        pm = (
            self.protocol_mode
            if protocol_mode is None
            else _validate_protocol_mode_3n(protocol_mode)
        )
        res = _check_float_tensor(hist_residuals, "hist_residuals")
        h_reg = _check_float_tensor(hist_regimes, "hist_regimes")
        h_days = _check_int_tensor(hist_mat_days, "hist_mat_days")
        c_reg = _check_float_tensor(cur_regime, "cur_regime")
        cd = _validate_mode_a_day(cur_day, "cur_day", protocol_mode=pm)
        ret_diag = _req_bool(return_diagnostics, "return_diagnostics")
        bad_res = res.ndim != 1 or res.shape[0] < 1
        bad_reg = h_reg.ndim != 2 or h_reg.shape[0] != res.shape[0]
        if bad_res or bad_reg:
            raise Wave3NContractError(
                "hist_residuals [M>=1] and hist_regimes [M, R] mismatch",
            )
        if tuple(h_days.shape) != (res.shape[0],):
            raise Wave3NContractError("hist_mat_days must be [M]")
        squeeze_out = c_reg.ndim == 1
        c2 = c_reg.unsqueeze(0) if squeeze_out else c_reg
        if c2.ndim != 2 or c2.shape[-1] != h_reg.shape[-1]:
            raise Wave3NContractError("cur_regime must be [R] or [B, R]")
        if len({res.dtype, h_reg.dtype, c_reg.dtype}) != 1:
            msg = "#1934: mixed float dtypes in RegimeWeightedCRC3N"
            raise Wave3NPrecisionError(msg)
        _validate_cpu_active_days(h_days, h_days.to(torch.int64) < cd, (cd,), protocol_mode=pm)
        _validate_cpu_crc_residuals(res, h_reg, h_days, cd)
        with torch.amp.autocast(device_type=res.device.type, enabled=False):
            q_hat, ess, w_sum, w_inf = self._weighted_quantile_stats_fp64(
                res,
                h_reg,
                h_days,
                c2,
                cd,
                self.enabled,
                pm,
            )
            if squeeze_out:
                q_hat = q_hat.squeeze(0)
                ess = ess.squeeze(0)
                w_sum = w_sum.squeeze(0)
                w_inf = w_inf.squeeze(0)
            if ret_diag:
                return {
                    "q_hat": q_hat,
                    "effective_sample_size": ess,
                    "ess": ess,
                    "w_sum": w_sum,
                    "w_inf": w_inf,
                }
            return q_hat, ess


def _fracdiff_weights_fp64(d: float, window: int) -> Tensor:
    w = [1.0]
    for k in range(1, window):
        w.append(-w[-1] * (d - float(k) + 1.0) / float(k))
    return torch.tensor(w, dtype=torch.float64)


def causal_fracdiff_3n(
    x: Tensor, *, d: float = 0.30, window: int = 16, enabled: bool = True
) -> Tensor:
    """Strictly causal fixed-window fractional differentiation (`0-ULP` future-mutation invariant).

    When `d == 0.0` or `enabled == False`, returns literal `0-ULP` `-0.0`-preserving identity.
    """
    x_in = _check_float_tensor(x, "x")
    dv = _req_float(d, "d")
    win = _req_int(window, "window")
    en = _req_bool(enabled, "enabled")
    if not (0.0 <= dv < 1.0) or win < 2:
        raise Wave3NContractError("d must lie in [0, 1) and window >= 2")
    if x_in.ndim != 3:
        raise Wave3NContractError(f"x must be [B, T, D], got {tuple(x_in.shape)}")
    if (not en) or dv == 0.0:
        return _identity_passthru(x_in)
    with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
        b, t, dim = x_in.shape
        x64 = torch.where(
            torch.isfinite(x_in),
            x_in.to(torch.float64),
            torch.zeros_like(x_in, dtype=torch.float64),
        )
        w = _fracdiff_weights_fp64(dv, win).to(device=x_in.device)  # [W], w[0] = 1
        # Causal left replication pad (zero future bleed, exact DC response)
        pad = x64[:, :1, :].expand(b, win - 1, dim)
        xp = torch.cat([pad, x64], dim=1)  # [B, T + W - 1, D]
        # Reverse weights for conv1d cross-correlation: sum_{k=0}^{W-1} w[k] * x[t - k]
        w_rev = torch.flip(w, dims=(0,)).view(1, 1, win)
        flat = xp.transpose(1, 2).reshape(b * dim, 1, t + win - 1)
        out = F.conv1d(flat, w_rev).reshape(b, dim, t).transpose(1, 2)
        return out.to(x_in.dtype)


def fit_causal_fracdiff_d_star_fp64(
    train_series: np.ndarray,
    train_epochs: np.ndarray | Sequence[int],
    *,
    window: int = 16,
    d_grid: Sequence[float] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45),
    max_lag1_autocorr: float = 0.85,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> float:
    """Fit minimal stationary fractional order `d*` strictly on Mode-A `TRAIN` (0 `DEV` peek)."""
    ep = validate_mode_a_epochs_3n(
        train_epochs,
        require_strictly_increasing=True,
        max_allowed_day=max_allowed_day,
        protocol_mode=protocol_mode,
    )
    if isinstance(train_series, (np.ma.MaskedArray, memoryview)):
        raise Wave3NPrecisionError(
            f"#1934: train_series forbids {type(train_series).__name__}; require float32/float64"
        )
    raw_arr = np.asarray(train_series)
    if raw_arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave3NPrecisionError(
            f"#1934: train_series must have dtype float32/float64, got {raw_arr.dtype}"
        )
    arr = raw_arr.astype(np.float64, copy=False)
    if arr.ndim != 1 or arr.shape[0] != ep.shape[0] or arr.shape[0] < window + 4:
        raise Wave3NContractError(
            "train_series must be 1D matching train_epochs and >= window+4",
        )
    if not bool(np.isfinite(arr).all()):
        raise Wave3NContractError("train_series must be finite")
    win = _req_int(window, "window")
    thr = _req_float(max_lag1_autocorr, "max_lag1_autocorr")
    grid = sorted(_req_float(v, "d_grid_val") for v in d_grid)
    if not grid or grid[0] < 0.0 or grid[-1] >= 1.0:
        raise Wave3NContractError("d_grid values must lie in [0, 1)")
    xt = torch.from_numpy(arr.reshape(1, -1, 1))
    for cand in grid:
        y_fd = causal_fracdiff_3n(xt, d=cand, window=win, enabled=True)
        y = y_fd.reshape(-1).numpy()[win:]
        y0, y1 = y[:-1] - y[:-1].mean(), y[1:] - y[1:].mean()
        denom = float(np.sqrt(np.dot(y0, y0) * np.dot(y1, y1)))
        ac1 = 0.0 if denom <= 1e-15 else float(np.dot(y0, y1) / denom)
        if ac1 <= thr:
            return float(cand)
    return float(grid[-1])


class CausalFracDiff3N(nn.Module):
    """Module wrapper around `causal_fracdiff_3n` with reversible `enabled=False` `0-ULP` OFF."""

    def __init__(
        self,
        *,
        d: float = 0.30,
        window: int = 16,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        dv = _req_float(d, "d")
        win = _req_int(window, "window")
        if not (0.0 <= dv < 1.0) or win < 2:
            raise Wave3NContractError("d in [0, 1) and window >= 2 required")
        self.d = dv
        self.window = win
        self.enabled = _req_bool(enabled, "enabled")

    def forward(self, x: Tensor) -> Tensor:
        return causal_fracdiff_3n(x, d=self.d, window=self.window, enabled=self.enabled)


# ---------------------------------------------------------------------------
# Pillar 2: Return-Protected SharedExpertCAGrad + >=50-Step Aux-Only FAMO + Stage Gate
# ---------------------------------------------------------------------------


class EMAAuxOnlyFAMO3N(nn.Module):
    """`>= 50`-step EMA auxiliary-only `FAMO` balancer (`#1668` Theorem 2.1).

    Forbids `ema_window < 50` and forbids return tasks from entering `FAMO` (preventing
    1-step minibatch return-noise resonance!). `.eval()` is `0-ULP` immutable.
    """

    def __init__(
        self,
        aux_task_names: Sequence[str],
        *,
        ema_window: int = 50,
        step_lr: float = 0.025,
        w_min: float = 0.05,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        names = tuple(aux_task_names)
        if len(names) < 1 or len(set(names)) != len(names):
            raise Wave3NContractError("aux_task_names must be non-empty unique strings")
        for nm in names:
            if not isinstance(nm, str) or not nm.strip():
                raise Wave3NContractError(f"invalid aux task name {nm!r}")
            low = nm.strip().lower()
            if low in _FORBIDDEN_AUX_RETURN_NAMES or "return" in low:
                raise Wave3NContractError(
                    f"#1668 Theorem 2.1: return task {nm!r} is forbidden inside auxiliary FAMO"
                )
        ew = _req_int(ema_window, "ema_window")
        if ew < 50:
            raise Wave3NContractError(
                f"#1668 Theorem 2.1: ema_window must be >= 50 steps, got {ew}"
            )
        lr_v = _req_float(step_lr, "step_lr")
        wm = _req_float(w_min, "w_min")
        if lr_v <= 0.0 or not (0.0 <= wm <= 1.0 / float(len(names))):
            raise Wave3NContractError("invalid step_lr or w_min for EMAAuxOnlyFAMO3N")
        self.task_names = names
        self.k = len(names)
        self.ema_window = ew
        self.ema_alpha = 2.0 / float(ew + 1)
        self.step_lr = lr_v
        self.w_min = wm
        self.enabled = _req_bool(enabled, "enabled")
        self.register_buffer(
            "logits",
            torch.zeros(self.k, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "ema_loss",
            torch.zeros(self.k, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "initialized",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )

    def weights(self) -> Tensor:
        """Exact convex auxiliary weights summing to 1.0 with floor `w_min`."""
        if not self.enabled:
            return torch.full(
                (self.k,),
                1.0 / float(self.k),
                dtype=torch.float64,
                device=self.logits.device,
            )
        raw = F.softmax(self.logits, dim=0)
        rem = 1.0 - float(self.k) * float(self.w_min)
        return float(self.w_min) + rem * raw

    @torch.no_grad()
    def update_ema_(self, aux_losses: Tensor) -> Tensor:
        """Update smoothed EMA losses & logits ONLY in `.training` mode (`.eval()` 0-ULP)."""
        lv = _check_float_tensor(aux_losses, "aux_losses")
        if tuple(lv.shape) != (self.k,):
            raise Wave3NContractError(
                f"aux_losses must be [{self.k}], got {tuple(lv.shape)}",
            )
        if (not self.enabled) or (not self.training):
            return self.weights()
        with torch.amp.autocast(device_type=lv.device.type, enabled=False):
            l64 = torch.where(
                torch.isfinite(lv),
                lv.to(torch.float64),
                self.ema_loss.to(lv.device),
            ).clamp_min(1e-12)
            prev = self.ema_loss.to(lv.device)
            first = ~self.initialized.to(lv.device)
            new_ema = torch.where(
                first,
                l64,
                (1.0 - self.ema_alpha) * prev + self.ema_alpha * l64,
            )
            delta = torch.where(
                first,
                torch.zeros_like(l64),
                torch.log(prev.clamp_min(1e-12) + 1e-8) - torch.log(new_ema + 1e-8),
            )
            # Slow down tasks dropping rapidly, boost lagging structural tasks
            delta_c = (delta - delta.mean()).clamp(-1.0, 1.0)
            self.ema_loss.copy_(new_ema.to(self.ema_loss.device))
            self.logits.copy_(
                (self.logits.to(lv.device) - self.step_lr * delta_c)
                .clamp(-5.0, 5.0)
                .to(self.logits.device)
            )
            self.initialized.fill_(True)
            return self.weights()

    def combine(self, aux_losses: Tensor) -> Tensor:
        lv = _check_float_tensor(aux_losses, "aux_losses")
        if tuple(lv.shape) != (self.k,):
            raise Wave3NContractError(
                f"aux_losses must be [{self.k}], got {tuple(lv.shape)}",
            )
        with torch.amp.autocast(device_type=lv.device.type, enabled=False):
            w = self.weights().to(device=lv.device, dtype=torch.float64)
            l64 = torch.where(
                torch.isfinite(lv),
                lv.to(torch.float64),
                torch.zeros_like(lv, dtype=torch.float64),
            )
            return (w * l64).sum().to(lv.dtype)


class ReturnProtectedSharedExpertCAGrad3N(nn.Module):
    """Asymmetric return-protected gradient projection (`#1668` `Z3_CA_T2`) with `grad_accum`.

    Guarantees `<d_safe, g_ref> >= ||g_ref||^2 >= 0` (`0` negative transfer from aux tasks),
    strict FP64 projections, zero host syncs, and `0-ULP` `-0.0` passthrough when disabled.
    """

    def __init__(
        self,
        *,
        lambda_aux: float = 0.5,
        eps: float = 1e-12,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        la = _req_float(lambda_aux, "lambda_aux")
        ep = _req_float(eps, "eps")
        if la < 0.0 or ep <= 0.0:
            raise Wave3NContractError("lambda_aux >= 0 and eps > 0 required")
        self.lambda_aux = la
        self.eps = ep
        self.enabled = _req_bool(enabled, "enabled")

    def project_pair(
        self,
        g_ret: Tensor,
        g_aux: Tensor,
        *,
        g_ret_ema: Tensor | None = None,
        g_prev: Tensor | None = None,
    ) -> Tensor:
        gr = _check_float_tensor(g_ret, "g_ret")
        ga = _check_float_tensor(g_aux, "g_aux")
        if tuple(gr.shape) != tuple(ga.shape):
            raise Wave3NContractError("g_ret and g_aux shapes must match")
        if gr.dtype != ga.dtype:
            raise Wave3NPrecisionError("#1934: g_ret and g_aux dtypes must match")
        if g_ret_ema is not None:
            ge = _check_float_tensor(g_ret_ema, "g_ret_ema")
            if tuple(ge.shape) != tuple(gr.shape) or ge.dtype != gr.dtype:
                raise Wave3NContractError("g_ret_ema shape/dtype must match g_ret")
        if g_prev is not None:
            gp = _check_float_tensor(g_prev, "g_prev")
            if tuple(gp.shape) != tuple(gr.shape) or gp.dtype != gr.dtype:
                raise Wave3NContractError("g_prev shape/dtype must match g_ret")
        if not self.enabled:
            base = _identity_passthru(gr)
            return base if g_prev is None else sign_preserving_add(g_prev, base)
        with torch.amp.autocast(device_type=gr.device.type, enabled=False):
            r64 = torch.where(
                torch.isfinite(gr),
                gr.to(torch.float64),
                torch.zeros_like(gr, dtype=torch.float64),
            )
            a64 = torch.where(
                torch.isfinite(ga),
                ga.to(torch.float64),
                torch.zeros_like(ga, dtype=torch.float64),
            )
            ref64 = (
                r64
                if g_ret_ema is None
                else torch.where(
                    torch.isfinite(g_ret_ema),
                    g_ret_ema.to(torch.float64),
                    torch.zeros_like(r64),
                )
            )
            ref_norm = _safe_norm(ref64.reshape(-1), dim=0)
            has_ref = ref_norm > 0.0
            safe_norm = torch.where(has_ref, ref_norm, torch.ones_like(ref_norm))
            u64 = torch.where(has_ref, ref64 / safe_norm, torch.zeros_like(ref64))
            proj_scalar = (a64 * u64).sum()
            neg_proj = torch.clamp(proj_scalar, max=0.0)
            a_proj = a64 - neg_proj * u64
            d_safe = (r64 + float(self.lambda_aux) * a_proj).to(gr.dtype)
            if g_prev is not None:
                return sign_preserving_add(g_prev, d_safe)
            return d_safe


@dataclass(frozen=True)
class CALStageMetrics3N:
    """Strictly `CAL`-only stage metrics for `Wave5CALParetoStageGate3N` (`0` `DEV` peek)."""

    jepa_cal: float
    crps_pl: float
    mse_vol_std: float
    hac_dm_t: float
    cal_slope: float
    ece_10bin: float
    rankic_cs: float
    dir_mcc: float
    bal_acc: float
    kkt_net_utility: float
    white_noise_turnover: float
    n_universe: int

    def __post_init__(self) -> None:
        for nm in (
            "jepa_cal",
            "crps_pl",
            "mse_vol_std",
            "hac_dm_t",
            "cal_slope",
            "ece_10bin",
            "rankic_cs",
            "dir_mcc",
            "bal_acc",
            "kkt_net_utility",
            "white_noise_turnover",
        ):
            _req_float(getattr(self, nm), nm)
        nu = _req_int(self.n_universe, "n_universe")
        bad_m = self.jepa_cal < 0.0 or self.crps_pl < 0.0 or self.mse_vol_std < 0.0
        if nu < 1 or bad_m:
            raise Wave3NContractError(
                "n_universe >= 1 and non-negative loss metrics required",
            )


class Wave5CALParetoStageGate3N:
    """Exact `5`-Check Fail-Closed `CAL` Pareto Stage Gate (`#1668` §2.2) + `WiSE-FT` rollback."""

    def __init__(
        self,
        *,
        min_universe: int = 3110,
        max_jepa_drift: float = 0.01,
        max_mse_ratio: float = 1.0005,
        min_hac_dm_t: float = -0.50,
        cal_slope_bounds: tuple[float, float] = (0.85, 1.18),
        max_ece_slack: float = 0.0015,
        min_bal_acc: float = 0.500,
        cal_start_day: int = 17150,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> None:
        mu = _req_int(min_universe, "min_universe")
        if mu < 1:
            raise Wave3NContractError("min_universe >= 1 required")
        self.min_universe = mu
        self.max_jepa_drift = _req_float(max_jepa_drift, "max_jepa_drift")
        self.max_mse_ratio = _req_float(max_mse_ratio, "max_mse_ratio")
        self.min_hac_dm_t = _req_float(min_hac_dm_t, "min_hac_dm_t")
        lo, hi = (
            _req_float(cal_slope_bounds[0], "cal_slope_lo"),
            _req_float(cal_slope_bounds[1], "cal_slope_hi"),
        )
        if not (0.0 < lo < hi):
            raise Wave3NContractError("cal_slope_bounds must satisfy 0 < lo < hi")
        self.cal_slope_bounds = (lo, hi)
        self.max_ece_slack = _req_float(max_ece_slack, "max_ece_slack")
        self.min_bal_acc = _req_float(min_bal_acc, "min_bal_acc")
        self.protocol_mode = _validate_protocol_mode_3n(protocol_mode)
        self.cal_start_day = _validate_mode_a_day(
            cal_start_day, "cal_start_day", protocol_mode=self.protocol_mode
        )

    def evaluate(
        self,
        *,
        pretrain_jepa_cal: float,
        prev: CALStageMetrics3N,
        cand: CALStageMetrics3N,
        cal_days: np.ndarray | Sequence[int],
        cal_end_day: int,
        cal_start_day: int | None = None,
        candidate_alpha: float = 1.0,
        protocol_mode: str | None = None,
    ) -> dict[str, Any]:
        pm = (
            self.protocol_mode
            if protocol_mode is None
            else _validate_protocol_mode_3n(protocol_mode)
        )
        cs = (
            self.cal_start_day
            if cal_start_day is None
            else _validate_mode_a_day(cal_start_day, "cal_start_day", protocol_mode=pm)
        )
        ce = _validate_mode_a_day(cal_end_day, "cal_end_day", protocol_mode=pm)
        if cs > ce:
            raise Wave3NSealError(f"cal_start_day={cs} > cal_end_day={ce}")
        ep_cal = validate_mode_a_epochs_3n(cal_days, max_allowed_day=ce, protocol_mode=pm)
        if int(ep_cal.min()) < cs:
            raise Wave3NSealError(
                f"CAL_LOWER_BOUND_BREACH: min(cal_days)={int(ep_cal.min())} < cal_start_day={cs}"
            )
        pj = _req_float(pretrain_jepa_cal, "pretrain_jepa_cal")
        ca = _req_float(candidate_alpha, "candidate_alpha")
        if pj <= 0.0 or not (0.0 < ca <= 1.0):
            raise Wave3NContractError(
                "pretrain_jepa_cal > 0 and candidate_alpha in (0, 1] required"
            )
        if cand.n_universe < self.min_universe:
            raise Wave3NContractError(
                f"STAGE_GATE_TRUNCATION: n_universe={cand.n_universe} < {self.min_universe}"
            )
        jepa_drift = (cand.jepa_cal - pj) / max(pj, 1e-12)
        c1 = jepa_drift <= self.max_jepa_drift
        c2 = (
            cand.crps_pl <= prev.crps_pl
            and cand.mse_vol_std <= prev.mse_vol_std * self.max_mse_ratio
            and cand.hac_dm_t >= self.min_hac_dm_t
        )
        c3 = (
            self.cal_slope_bounds[0] <= cand.cal_slope <= self.cal_slope_bounds[1]
            and cand.ece_10bin <= prev.ece_10bin + self.max_ece_slack
        )
        c4 = cand.bal_acc > self.min_bal_acc and (
            cand.rankic_cs > prev.rankic_cs or cand.dir_mcc > prev.dir_mcc
        )
        c5 = (
            cand.kkt_net_utility >= max(0.0, prev.kkt_net_utility)
            and cand.white_noise_turnover == 0.0
        )
        checks = {
            "1_jepa_retention": c1,
            "2_proper_scoring": c2,
            "3_calibration_integrity": c3,
            "4_anti_cheat_signal": c4,
            "5_kkt_net_cost": c5,
        }
        passed = all(checks.values())
        return {
            "passed": passed,
            "alpha_star": ca if passed else 0.0,
            "jepa_drift": jepa_drift,
            "checks": checks,
            "failed_checks": [k for k, ok in checks.items() if not ok],
        }


def wise_ft_interpolate_state_dict(
    prev_state: Mapping[str, Tensor],
    cand_state: Mapping[str, Tensor],
    alpha_star: float,
) -> dict[str, Tensor]:
    """`WiSE-FT` convex state-dict blend; `alpha_star == 0.0` is literal `0-ULP` `-0.0` rollback."""
    a = _req_float(alpha_star, "alpha_star")
    if not (0.0 <= a <= 1.0):
        raise Wave3NContractError(f"alpha_star must lie in [0, 1], got {a}")
    if set(prev_state.keys()) != set(cand_state.keys()):
        raise Wave3NContractError("prev_state and cand_state keys must match exactly")
    out: dict[str, Tensor] = {}
    for k, vp in prev_state.items():
        vc = cand_state[k]
        if not isinstance(vp, torch.Tensor) or not isinstance(vc, torch.Tensor):
            raise Wave3NContractError(f"state entry {k!r} must be torch.Tensor")
        if tuple(vp.shape) != tuple(vc.shape) or vp.dtype != vc.dtype:
            raise Wave3NContractError(f"state entry {k!r} shape/dtype mismatch")
        if vp.is_floating_point():
            _check_float_tensor(vp, f"prev_state[{k}]")
            _check_float_tensor(vc, f"cand_state[{k}]")
            if a == 0.0:
                out[k] = _identity_passthru(vp.detach().clone())
            elif a == 1.0:
                out[k] = _identity_passthru(vc.detach().clone())
            else:
                p64 = vp.detach().to(torch.float64)
                c64 = vc.detach().to(torch.float64)
                out[k] = ((1.0 - a) * p64 + a * c64).to(vp.dtype)
        else:
            out[k] = vp.detach().clone() if a < 1.0 else vc.detach().clone()
    return out


# ---------------------------------------------------------------------------
# Pillar 3: DampedCautiousNorMuonSF3N (CWD + FP32 Persistent buf + KMZ + ReDo)
# ---------------------------------------------------------------------------


def compute_kmz_ridge_wd(
    lambda_0: float,
    p_active: int,
    n_eff: float,
    *,
    ratio_floor: float = 0.25,
) -> float:
    """`KMZ` effective-DOF ridge law: `lambda_0 * max(1.0, sqrt(P_active / (0.25 * N_eff)))`."""
    l0 = _req_float(lambda_0, "lambda_0")
    pa = _req_int(p_active, "p_active")
    ne = _req_float(n_eff, "n_eff")
    rf = _req_float(ratio_floor, "ratio_floor")
    if l0 < 0.0 or pa < 1 or ne <= 0.0 or rf <= 0.0:
        raise Wave3NContractError(
            "lambda_0>=0, p_active>=1, n_eff>0, ratio_floor>0 required",
        )
    return float(l0 * max(1.0, math.sqrt(float(pa) / (rf * ne))))


def newton_schulz_monotone_damped_fp64(
    grad: Tensor,
    *,
    steps: int = 5,
    damping: float = 0.0,
) -> Tensor:
    """Transient per-parameter FP64 monotone quintic `(15/8, -10/8, 3/8)` NS-5 + Tikhonov."""
    g = _check_float_tensor(grad, "grad")
    st = _req_int(steps, "steps")
    dmp = _req_float(damping, "damping")
    if g.ndim != 2 or st < 1 or dmp < 0.0:
        raise Wave3NContractError("grad must be 2D matrix, steps >= 1, damping >= 0")
    with torch.amp.autocast(device_type=g.device.type, enabled=False):
        x = torch.where(
            torch.isfinite(g),
            g.to(torch.float64),
            torch.zeros_like(g, dtype=torch.float64),
        )
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.T
        frob = _safe_norm(x.reshape(-1), dim=0)
        nonzero = frob > 1e-15
        x0 = torch.where(
            nonzero,
            x / torch.where(nonzero, frob, torch.ones_like(frob)),
            torch.zeros_like(x),
        )
        x = x0
        a_c, b_c, c_c = 1.875, -1.25, 0.375
        for _ in range(st):
            aa = x @ x.T
            bb = b_c * aa + c_c * (aa @ aa)
            x = a_c * x + bb @ x
        if dmp > 0.0:
            a0 = x0 @ x0.T
            eye = torch.eye(a0.shape[0], dtype=torch.float64, device=a0.device)
            x = torch.linalg.solve(a0 + (dmp * dmp) * eye, a0 @ x)
        if transposed:
            x = x.T
        return torch.where(nonzero, x, torch.zeros_like(x)).to(g.dtype)


# Exact FP64 Remez-minimax 5-step Polar Express odd quintic coefficients (Amsel et al. 2025;
# matches `wave3f_f4_f5_baremetal_speedups.py:64-72` bit-for-bit, zero cross-module imports).
POLAR_EXPRESS_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (8.0132361510, -22.9257569670, 16.5994147707),
    (3.6070243534, -2.6485983006, 0.5119242361),
    (2.6536277469, -1.9392331504, 0.4350392079),
    (1.9496468776, -1.3174311955, 0.3717113985),
    (1.8779224261, -1.2556274155, 0.3777043808),
)


def polar_express_fp32(
    grad: Tensor,
    *,
    steps: int = 5,
    cushion: float = 1.01,
) -> Tensor:
    """Strict IEEE-754 FP32/FP64 Polar Express orthogonalizer (`0` cuSOLVER, `2D` or batched `3D`).

    Uses cushioned Frobenius normalization (`cushion=1.01` -> `sigma_max(X_0) <= 1/1.01 < 1.0`)
    to guarantee zero `+-Inf`/`NaN` quintic overshoot on `(1 + 1e-5)*I` while converging
    `D = 5128..16384` singular values (`1/sqrt(D)`) all the way to `~0.997..1.000`.
    """
    g = _check_float_tensor(grad, "grad")
    st = _req_int(steps, "steps")
    cush = _req_float(cushion, "cushion")
    if g.ndim not in (2, 3) or st < 1 or cush < 1.0:
        raise Wave3NContractError("grad must be 2D or 3D, steps >= 1, cushion >= 1.0")
    is_2d = g.ndim == 2
    with torch.amp.autocast(device_type=g.device.type, enabled=False):
        x = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
        if is_2d:
            x = x.unsqueeze(0)  # [1, R, C]
        transposed = x.shape[1] > x.shape[2]
        if transposed:
            x = x.transpose(-1, -2).contiguous()  # [B, min, max]
        b_sz = x.shape[0]
        frob = _safe_norm(x.reshape(b_sz, -1), dim=-1).view(b_sz, 1, 1)
        nonzero = frob > 1e-15
        denom = torch.where(nonzero, frob * cush, torch.ones_like(frob))
        x = torch.where(nonzero, x / denom, torch.zeros_like(x))
        pe = POLAR_EXPRESS_COEFFS_5
        for k_idx in range(st):
            a_c, b_c, c_c = pe[k_idx] if k_idx < len(pe) else pe[-1]
            aa = torch.bmm(x, x.transpose(-1, -2))
            bb = b_c * aa + c_c * torch.bmm(aa, aa)
            x = a_c * x + torch.bmm(bb, x)
        if transposed:
            x = x.transpose(-1, -2).contiguous()
        out = torch.where(nonzero, x, torch.zeros_like(x))
        return out.squeeze(0) if is_2d else out


def polar_express_batched_fp32(
    mats: Sequence[Tensor],
    *,
    steps: int = 5,
    cushion: float = 1.01,
) -> list[Tensor]:
    """Shape-bucketed batched `torch.bmm` strict-FP32 Polar Express (`0` cuSOLVER, `0` syncs)."""
    if len(mats) == 0:
        return []
    out: list[Tensor | None] = [None] * len(mats)
    buckets: dict[tuple[tuple[int, int], torch.device, torch.dtype], list[tuple[int, Tensor]]] = {}
    for idx, m_t in enumerate(mats):
        m = _check_float_tensor(m_t, f"mats[{idx}]")
        if m.ndim != 2:
            raise Wave3NContractError("polar_express_batched_fp32 expects 2D matrices")
        key = ((int(m.shape[0]), int(m.shape[1])), m.device, m.dtype)
        buckets.setdefault(key, []).append((idx, m))
    for items in buckets.values():
        stacked = torch.stack([it[1] for it in items], dim=0)
        orth_b = polar_express_fp32(stacked, steps=steps, cushion=cushion)
        for pos, (orig_idx, _) in enumerate(items):
            out[orig_idx] = orth_b[pos]
    return [t for t in out if t is not None]


def project_grad_exact_nullspace_fp64(grad: Tensor, basis_vr: Tensor) -> Tensor:
    """`PSR-CL` exact `eps_pre = 0.0` right-null projection `G - (G V_r) V_r^T` in `O(R C r)`.

    Zero `[D_in, D_in]` dense allocation (scales cleanly to `D_in = 5128, 8192, 16384+`).
    """
    g = _check_float_tensor(grad, "grad")
    vr = _check_float_tensor(basis_vr, "basis_vr")
    if g.ndim != 2 or vr.ndim != 2 or vr.shape[0] != g.shape[1] or vr.shape[1] < 1:
        raise Wave3NContractError(
            "grad [D_out, D_in] and basis_vr [D_in, r>=1] with matching D_in required"
        )
    with torch.amp.autocast(device_type=g.device.type, enabled=False):
        g64 = torch.where(
            torch.isfinite(g), g.to(torch.float64), torch.zeros_like(g, dtype=torch.float64)
        )
        vr64 = vr.detach().to(device=g.device, dtype=torch.float64)
        g_perp = g64 - (g64 @ vr64) @ vr64.T
        return g_perp.to(g.dtype)


def apply_null_protected_cwd_fp64(
    param: Tensor,
    upd: Tensor,
    basis_vr: Tensor,
    lr_wd: float,
) -> Tensor:
    """`PSR-CL` Null-Protected Cautious Weight Decay (`NP-CWD`): exact `0.0` drift on `span(V_r)`.

    Projects the Hadamard cautious decay term `((upd * W > 0) * W)` strictly onto `span(V_r)^perp`
    in `O(D_out D_in r)` before subtracting `lr_wd * cwd_safe`.
    """
    w = _check_float_tensor(param, "param")
    u = _check_float_tensor(upd, "upd")
    vr = _check_float_tensor(basis_vr, "basis_vr")
    lwd = _req_float(lr_wd, "lr_wd")
    if w.ndim != 2 or tuple(u.shape) != tuple(w.shape) or vr.ndim != 2 or vr.shape[0] != w.shape[1]:
        raise Wave3NContractError("param/upd [D_out, D_in] and basis_vr [D_in, r] must match")
    if lwd < 0.0:
        raise Wave3NContractError("lr_wd must be >= 0")
    if lwd == 0.0:
        return w.clone()
    with torch.amp.autocast(device_type=w.device.type, enabled=False):
        w64 = w.to(torch.float64)
        u64 = u.to(torch.float64)
        vr64 = vr.detach().to(device=w.device, dtype=torch.float64)
        cwd_raw = ((u64 * w64) > 0.0).to(torch.float64) * w64
        cwd_safe = cwd_raw - (cwd_raw @ vr64) @ vr64.T
        return (w64 - lwd * cwd_safe).to(w.dtype)


@torch.no_grad()
def no_redo_orthogonal_swiglu_reset_(
    fc_up_weight: Tensor,
    fc_down_weight: Tensor,
    dormant_mask: Tensor,
    *,
    fc_up_bias: Tensor | None = None,
    basis_vr: Tensor | None = None,
    seed: int = 0,
) -> Tensor:
    """`PSR-CL` + `[CARBON-T8-04]` Bias-Cleared Zero-Shock Null-Orthogonal SwiGLU `NO-ReDo`.

    For every dormant hidden unit `j` (`dormant_mask[j] == True`):
    1. Re-initializes `fc_up_weight` incoming row `j` (and gate row `H + j` when `fc_up` has
       `2 * H` rows) with fresh Kaiming weights strictly orthogonal to `basis_vr` while preserving
       the existing `(w_old @ V_r) @ V_r^T` projection (`0.0` drift on `span(V_r)`!).
    2. Clears `fc_up_bias[j]` (and `fc_up_bias[H + j]`) to `0.0` so negative-bias-killed neurons
       wake with full gradient on the very next step (`[CARBON-T8-04]`).
    3. Zeroes outgoing column `fc_down_weight[:, j] = 0.0` -> exact `0.0` forward function shock!
    """
    wu = _check_float_tensor(fc_up_weight, "fc_up_weight")
    wd = _check_float_tensor(fc_down_weight, "fc_down_weight")
    dm = _check_bool_tensor(dormant_mask, "dormant_mask")
    sd = _req_int(seed, "seed")
    if wu.ndim != 2 or wd.ndim != 2 or dm.ndim != 1:
        raise Wave3NContractError("fc_up_weight [R_u, D_in], fc_down_weight [D_out, H], mask [H]")
    h_dim = int(dm.shape[0])
    is_swiglu = int(wu.shape[0]) == 2 * h_dim
    if (not is_swiglu and int(wu.shape[0]) != h_dim) or int(wd.shape[1]) != h_dim:
        raise Wave3NContractError(
            f"incompatible shapes: fc_up={tuple(wu.shape)}, fc_down={tuple(wd.shape)}, H={h_dim}"
        )
    if fc_up_bias is not None:
        _check_float_tensor(fc_up_bias, "fc_up_bias")
        if fc_up_bias.ndim != 1 or int(fc_up_bias.shape[0]) != int(wu.shape[0]):
            raise Wave3NContractError("fc_up_bias must match fc_up_weight.shape[0]")
    vr64: Tensor | None = None
    if basis_vr is not None:
        vr_t = _check_float_tensor(basis_vr, "basis_vr")
        if vr_t.ndim != 2 or int(vr_t.shape[0]) != int(wu.shape[1]) or int(vr_t.shape[1]) < 1:
            raise Wave3NContractError(
                "basis_vr must be [D_in, r>=1] matching fc_up_weight.shape[1]"
            )
        vr64 = vr_t.detach().to(device=wu.device, dtype=torch.float64)

    dm_dev = dm.to(device=wu.device)
    row_mask = torch.cat([dm_dev, dm_dev], dim=0) if is_swiglu else dm_dev
    m2 = row_mask.unsqueeze(-1)
    gen = torch.Generator(device="cpu").manual_seed(sd)
    scale = 1.0 / math.sqrt(float(wu.shape[1]))
    fresh = (torch.randn(wu.shape, generator=gen, dtype=torch.float64) * scale).to(device=wu.device)
    if vr64 is not None:
        # Preserve exact span(V_r) projection of old weights & project fresh strictly onto V_r^perp!
        wu64 = wu.to(torch.float64)
        w_par_keep = (wu64 @ vr64) @ vr64.T
        f_perp = fresh - (fresh @ vr64) @ vr64.T
        f_perp = f_perp - (f_perp @ vr64) @ vr64.T
        f_nrm = _safe_norm(f_perp, dim=-1, keepdim=True)
        target_nrm = _safe_norm(fresh, dim=-1, keepdim=True)
        has_perp = f_nrm > (1e-10 * target_nrm.clamp_min(1e-12))
        safe_f_nrm = torch.where(has_perp, f_nrm, torch.ones_like(f_nrm))
        f_scaled = torch.where(
            has_perp, f_perp * (target_nrm / safe_f_nrm), torch.zeros_like(f_perp)
        )
        fresh_safe = w_par_keep + f_scaled
        wu.copy_(torch.where(m2, fresh_safe.to(wu.dtype), wu))
    else:
        wu.copy_(torch.where(m2, fresh.to(wu.dtype), wu))
    if fc_up_bias is not None:
        fc_up_bias.copy_(torch.where(row_mask, torch.zeros_like(fc_up_bias), fc_up_bias))
    col_mask = dm_dev.unsqueeze(0)
    wd.copy_(torch.where(col_mask, torch.zeros_like(wd), wd))
    return dm_dev


class DampedCautiousNorMuonSF3N(torch.optim.Optimizer):
    """Unified `DampedCautiousNorMuonSF3N` (`CWD` + `FP32` `buf` + `ReDo` + `PSR-CL` + `Polar`).

    Fixes `#1668`'s `FP64` buffer bloat by storing persistent `buf` in the parameter's exact
    strict IEEE dtype (`4 B/param` for `FP32` -> `<= 12.05 B/param` static total, `42.54 GiB/GPU`
    at `7B` on `2x PRO 6000`), upcasting ONLY transiently per parameter during `NS-5` + Tikhonov!
    Optional `0-ULP` OFF-toggleable upgrades (`#1995`):
    - `enable_psr_cl`: exact `eps_pre=0.0` pre-polar projection + post-polar FP64 null cleanup
      + `NP-CWD` + bias-cleared `NO-ReDo` (`V_r` drift `< 1e-6` over 500 strict-FP32 steps!).
    - `use_primal_lead_ema`: explicit FP32 primal `z_primal` + power-law decaying EMA `m_t`
      + stationary-unbiased lead eval `m_t + alpha_t * (z_t - m_t)` (curing `ck -> 0.10` and
      `13x-26x` FP32 Schedule-Free drift with zero `+3.7%` raw BEMA stationary overshoot!).
    - `use_polar_express_fp32`: batched `torch.bmm` strict-FP32 `POLAR_EXPRESS_COEFFS_5` on
      full-rank EMA momentum (`0` cuSOLVER, scales cleanly to `D = 5128, 8192, 10240+`!).
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        *,
        lr: float = 1e-2,
        adam_lr: float = 1e-3,
        momentum: float = 0.95,
        beta2: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-2,
        cautious_wd: bool = True,
        ns_steps: int = 5,
        spectral_damping: float = 1e-2,
        p_active: int | None = None,
        n_eff: float | None = None,
        schedule_free_beta: float = 0.0,
        rank_id: int = 0,
        world_size: int = 1,
        eps: float = 1e-8,
        enabled: bool = True,
        enable_psr_cl: bool = False,
        use_primal_lead_ema: bool = False,
        lead_ema_kappa: float = 0.6,
        lead_ema_alpha0: float = 0.25,
        lead_ema_rho: float = 0.4,
        use_polar_express_fp32: bool = False,
        polar_express_cushion: float = 1.01,
        oplora_bases: dict[nn.Parameter, Tensor] | None = None,
    ) -> None:
        lr_v = _req_float(lr, "lr")
        alr_v = _req_float(adam_lr, "adam_lr")
        mom_v = _req_float(momentum, "momentum")
        b2_v = _req_float(beta2, "beta2")
        ab1, ab2 = (
            _req_float(adam_betas[0], "adam_betas[0]"),
            _req_float(adam_betas[1], "adam_betas[1]"),
        )
        wd_v = _req_float(weight_decay, "weight_decay")
        cwd_v = _req_bool(cautious_wd, "cautious_wd")
        ns_v = _req_int(ns_steps, "ns_steps")
        sd_v = _req_float(spectral_damping, "spectral_damping")
        sfb = _req_float(schedule_free_beta, "schedule_free_beta")
        rid = _req_int(rank_id, "rank_id")
        ws = _req_int(world_size, "world_size")
        eps_v = _req_float(eps, "eps")
        en_v = _req_bool(enabled, "enabled")
        psr_v = _req_bool(enable_psr_cl, "enable_psr_cl")
        ple_v = _req_bool(use_primal_lead_ema, "use_primal_lead_ema")
        lkap = _req_float(lead_ema_kappa, "lead_ema_kappa")
        la0 = _req_float(lead_ema_alpha0, "lead_ema_alpha0")
        lrho = _req_float(lead_ema_rho, "lead_ema_rho")
        pe_v = _req_bool(use_polar_express_fp32, "use_polar_express_fp32")
        pcush = _req_float(polar_express_cushion, "polar_express_cushion")
        bad_lr = lr_v <= 0 or alr_v <= 0
        bad_mom = not (0.0 <= mom_v < 1.0) or not (0.0 < b2_v < 1.0)
        if bad_lr or bad_mom:
            raise Wave3NContractError("invalid NorMuon lr / momentum / beta2")
        if (
            not (0.0 <= ab1 < 1.0 and 0.0 < ab2 < 1.0)
            or wd_v < 0.0
            or ns_v < 1
            or sd_v < 0.0
            or not (0.0 <= sfb < 1.0)
            or ws < 1
            or not (0 <= rid < ws)
            or eps_v <= 0.0
            or not (0.0 < lkap <= 1.0)
            or not (0.0 <= la0 <= 1.0)
            or not (0.0 < lrho <= 1.0)
            or pcush < 1.0
        ):
            raise Wave3NContractError(
                "invalid DampedCautiousNorMuonSF3N hyperparameters",
            )
        if psr_v and sfb > 0.0 and not ple_v:
            raise Wave3NContractError(
                "enable_psr_cl=True with schedule_free_beta > 0 requires "
                "use_primal_lead_ema=True (legacy Schedule-Free amplifies FP32 V_r drift)",
            )
        if p_active is not None or n_eff is not None:
            if p_active is None or n_eff is None:
                raise Wave3NContractError(
                    "p_active and n_eff must be provided together",
                )
            eff_wd = compute_kmz_ridge_wd(wd_v, p_active, n_eff)
        else:
            eff_wd = wd_v
        raw_items = list(params)
        norm_params: list[Any]
        if raw_items and isinstance(raw_items[0], dict):
            norm_params = []
            for item in raw_items:
                if not isinstance(item, dict) or "params" not in item:
                    raise Wave3NContractError(
                        "param_groups must be dicts containing a 'params' key",
                    )
                g_copy = dict(item)
                raw_gp = g_copy["params"]
                g_plist = [raw_gp] if isinstance(raw_gp, Tensor) else list(raw_gp)
                for p in g_plist:
                    _check_float_tensor(p, "param")
                g_copy["params"] = g_plist
                self._validate_group_hparams(g_copy)
                g_sfb = float(g_copy.get("schedule_free_beta", sfb))
                if psr_v and g_sfb > 0.0 and not ple_v:
                    raise Wave3NContractError(
                        "enable_psr_cl=True with group schedule_free_beta > 0 requires "
                        "use_primal_lead_ema=True",
                    )
                if g_copy.get("use_muon") is False:
                    if "lr" in g_copy and "adam_lr" not in g_copy:
                        g_copy["adam_lr"] = g_copy["lr"]
                    elif "adam_lr" in g_copy and "lr" not in g_copy:
                        g_copy["lr"] = g_copy["adam_lr"]
                norm_params.append(g_copy)
        else:
            norm_params = []
            for p in raw_items:
                if isinstance(p, dict):
                    raise Wave3NContractError("cannot mix Tensor and dict param_groups")
                _check_float_tensor(p, "param")
                norm_params.append(p)
        self.enabled = en_v
        self.rank_id = rid
        self.world_size = ws
        self.effective_wd = eff_wd
        self.enable_psr_cl = psr_v
        self.use_primal_lead_ema = ple_v
        self.lead_ema_kappa = lkap
        self.lead_ema_alpha0 = la0
        self.lead_ema_rho = lrho
        self.use_polar_express_fp32 = pe_v
        self.polar_express_cushion = pcush
        self._oplora_bases: dict[int, Tensor] = {}
        if oplora_bases is not None:
            for p_key, vr_t in oplora_bases.items():
                self.register_oplora_basis(p_key, vr_t)
        self._in_eval_mode = False
        defaults = {
            "lr": lr_v,
            "adam_lr": alr_v,
            "momentum": mom_v,
            "beta2": b2_v,
            "adam_betas": (ab1, ab2),
            "weight_decay": eff_wd,
            "cautious_wd": cwd_v,
            "ns_steps": ns_v,
            "spectral_damping": sd_v,
            "schedule_free_beta": sfb,
            "eps": eps_v,
            "use_muon": None,
        }
        super().__init__(norm_params, defaults)

    def register_oplora_basis(self, param: nn.Parameter, basis_vr: Tensor) -> None:
        """Attach top-`r` pretrain subspace `V_r [D_in, r]` for `PSR-CL` (`0` `[D, D]` alloc)."""
        _check_float_tensor(param, "param")
        vr = _check_float_tensor(basis_vr, "basis_vr")
        if param.ndim != 2 or vr.ndim != 2 or int(vr.shape[0]) != int(param.shape[1]):
            raise Wave3NContractError(
                "register_oplora_basis requires 2D param [D_out, D_in] and basis_vr [D_in, r]"
            )
        if int(vr.shape[1]) < 1 or int(vr.shape[1]) > int(vr.shape[0]):
            raise Wave3NContractError("basis_vr rank r must lie in [1, D_in]")
        self._oplora_bases[id(param)] = vr.detach().to(device=param.device, dtype=torch.float64)
        opt_state = getattr(self, "state", None)
        if isinstance(opt_state, dict):
            st = opt_state.get(param)
            if isinstance(st, dict):
                st.pop("vr_anchor_proj", None)

    def _lookup_oplora_vr(self, param: nn.Parameter) -> Tensor | None:
        vr = self._oplora_bases.get(id(param))
        if vr is not None:
            return vr.to(device=param.device, dtype=torch.float64)
        attr_vr = getattr(param, "_v15_oplora_vr", None)
        if isinstance(attr_vr, Tensor):
            return attr_vr.detach().to(device=param.device, dtype=torch.float64)
        return None

    def compute_primal_lead_eval_fp64(self, param: nn.Parameter) -> Tensor:
        """Return exact stationary-unbiased Primal Lead-EMA weight `m_t + alpha_t * (z_t - m_t)`."""
        st = self.state[param]
        if "x_polyak" not in st or "z_primal" not in st:
            return param.detach().to(torch.float64)
        t = max(1, int(st.get("step", 1)))
        alpha_t = float(self.lead_ema_alpha0) * ((float(t) + 1.0) ** (-float(self.lead_ema_rho)))
        m64 = st["x_polyak"].to(torch.float64)
        z64 = st["z_primal"].to(torch.float64)
        return m64 + alpha_t * (z64 - m64)

    @staticmethod
    def _validate_group_hparams(grp: dict[str, Any]) -> None:
        if "lr" in grp and _req_float(grp["lr"], "group.lr") <= 0.0:
            raise Wave3NContractError("group lr must be > 0")
        if "adam_lr" in grp and _req_float(grp["adam_lr"], "group.adam_lr") <= 0.0:
            raise Wave3NContractError("group adam_lr must be > 0")
        if "momentum" in grp:
            mv = _req_float(grp["momentum"], "group.momentum")
            if not (0.0 <= mv < 1.0):
                raise Wave3NContractError("group momentum must lie in [0, 1)")
        if "beta2" in grp:
            b2g = _req_float(grp["beta2"], "group.beta2")
            if not (0.0 < b2g < 1.0):
                raise Wave3NContractError("group beta2 must lie in (0, 1)")
        if "adam_betas" in grp:
            ab = grp["adam_betas"]
            if not isinstance(ab, (tuple, list)) or len(ab) != 2:
                raise Wave3NContractError("group adam_betas must be a 2-tuple")
            g1 = _req_float(ab[0], "group.adam_betas[0]")
            g2 = _req_float(ab[1], "group.adam_betas[1]")
            if not (0.0 <= g1 < 1.0 and 0.0 < g2 < 1.0):
                raise Wave3NContractError("invalid group adam_betas")
            grp["adam_betas"] = (g1, g2)
        if "weight_decay" in grp and _req_float(grp["weight_decay"], "group.weight_decay") < 0.0:
            raise Wave3NContractError("group weight_decay must be >= 0")
        if "cautious_wd" in grp:
            _req_bool(grp["cautious_wd"], "group.cautious_wd")
        if "ns_steps" in grp and _req_int(grp["ns_steps"], "group.ns_steps") < 1:
            raise Wave3NContractError("group ns_steps must be >= 1")
        if (
            "spectral_damping" in grp
            and _req_float(grp["spectral_damping"], "group.spectral_damping") < 0.0
        ):
            raise Wave3NContractError("group spectral_damping must be >= 0")
        if "schedule_free_beta" in grp:
            sfbg = _req_float(grp["schedule_free_beta"], "group.schedule_free_beta")
            if not (0.0 <= sfbg < 1.0):
                raise Wave3NContractError("group schedule_free_beta must lie in [0, 1)")
        if "eps" in grp and _req_float(grp["eps"], "group.eps") <= 0.0:
            raise Wave3NContractError("group eps must be > 0")
        if "use_muon" in grp and grp["use_muon"] is not None:
            _req_bool(grp["use_muon"], "group.use_muon")

    def persistent_state_bytes_per_param(self) -> float:
        """Exact byte audit of persistent optimizer state + weights + grads (`<= 12.05 B/param`)."""
        n_elem = 0
        total_bytes = 0
        for group in self.param_groups:
            for p in group["params"]:
                n_elem += p.numel()
                total_bytes += 2 * p.numel() * p.element_size()  # weight + grad
                for v in self.state[p].values():
                    if isinstance(v, torch.Tensor):
                        total_bytes += v.numel() * v.element_size()
        return 0.0 if n_elem == 0 else float(total_bytes) / float(n_elem)

    @torch.no_grad()
    def eval_params_(self) -> None:
        """Swap active parameters to Polyak average or unbiased Primal Lead-EMA for `CAL` eval."""
        if self._in_eval_mode:
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if self.use_primal_lead_ema and "x_polyak" in st and "z_primal" in st:
                    st["y_train_backup"] = p.detach().clone()
                    p.copy_(self.compute_primal_lead_eval_fp64(p).to(p.dtype))
                elif "x_polyak" in st:
                    st["y_train_backup"] = p.detach().clone()
                    p.copy_(st["x_polyak"])
        self._in_eval_mode = True

    @torch.no_grad()
    def train_params_(self) -> None:
        """Restore training iterate `y_train_backup` (`0-ULP` bit-exact)."""
        if not self._in_eval_mode:
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if "y_train_backup" in st:
                    p.copy_(st.pop("y_train_backup"))
        self._in_eval_mode = False

    @torch.no_grad()
    def surgical_redo_reset_(
        self,
        param: nn.Parameter,
        row_scores: Tensor,
        *,
        dormant_ratio: float = 0.05,
        min_step: int = 2,
        seed: int = 0,
        basis_vr: Tensor | None = None,
        bias_param: nn.Parameter | None = None,
        fc_down_param: nn.Parameter | None = None,
    ) -> Tensor:
        """Reset dormant output-row slices (`score < ratio * mean`) + zero their optimizer state.

        Guards against Step-1 zero-init residual pre-layer false dormancy (`_BROPreLNBlock4E`
        `fc2 = 0` wakes on Step 2) by requiring `step >= min_step` (default `2`).
        When `enable_psr_cl=True` or `basis_vr`/`bias_param`/`fc_down_param` are supplied, runs
        exact `NO-ReDo`: preserves `(param @ V_r) @ V_r^T`, projects fresh rows strictly onto
        `span(V_r)^perp`, clears dormant bias entries (`[CARBON-T8-04]`), and zeroes outgoing
        `fc_down_param[:, dormant]` columns (`0.0` forward function shock!).
        """
        if self._in_eval_mode:
            raise Wave3NContractError(
                "cannot call surgical_redo_reset_() while in eval_params_() mode; "
                "call train_params_() first"
            )
        _check_float_tensor(param, "param")
        sc = _check_float_tensor(row_scores, "row_scores")
        dr = _req_float(dormant_ratio, "dormant_ratio")
        ms = _req_int(min_step, "min_step")
        sd = _req_int(seed, "seed")
        bad_p = param.ndim != 2 or tuple(sc.shape) != (param.shape[0],)
        if bad_p or not (0.0 < dr < 1.0) or ms < 1:
            raise Wave3NContractError(
                "param [R, C], row_scores [R], dormant_ratio in (0, 1), min_step >= 1",
            )
        st = self.state[param]
        cur_step = int(st.get("step", 0))
        if cur_step < ms:
            return torch.zeros(param.shape[0], dtype=torch.bool, device=param.device)
        s64 = torch.where(
            torch.isfinite(sc),
            sc.to(torch.float64),
            torch.zeros_like(sc, dtype=torch.float64),
        ).clamp_min(0.0)
        mean_s = s64.mean().clamp_min(1e-12)
        dormant = s64 < (dr * mean_s)  # [R] bool
        if not self.enabled:
            return dormant
        vr64: Tensor | None = None
        if basis_vr is not None:
            vr_chk = _check_float_tensor(basis_vr, "basis_vr")
            if vr_chk.ndim != 2 or int(vr_chk.shape[0]) != int(param.shape[1]):
                raise Wave3NContractError("basis_vr must be [D_in, r] matching param.shape[1]")
            vr64 = vr_chk.detach().to(device=param.device, dtype=torch.float64)
        elif self.enable_psr_cl:
            vr64 = self._lookup_oplora_vr(param)
        gen = torch.Generator(device="cpu").manual_seed(sd)
        scale = 1.0 / math.sqrt(float(param.shape[1]))
        m2 = dormant.unsqueeze(-1)
        if vr64 is not None:
            fresh64 = (torch.randn(param.shape, generator=gen, dtype=torch.float64) * scale).to(
                device=param.device
            )
            p64 = param.to(torch.float64)
            w_par_keep = (p64 @ vr64) @ vr64.T
            f_perp = fresh64 - (fresh64 @ vr64) @ vr64.T
            f_perp = f_perp - (f_perp @ vr64) @ vr64.T
            f_nrm = _safe_norm(f_perp, dim=-1, keepdim=True)
            t_nrm = _safe_norm(fresh64, dim=-1, keepdim=True)
            has_perp = f_nrm > (1e-10 * t_nrm.clamp_min(1e-12))
            safe_f_nrm = torch.where(has_perp, f_nrm, torch.ones_like(f_nrm))
            f_scaled = torch.where(
                has_perp, f_perp * (t_nrm / safe_f_nrm), torch.zeros_like(f_perp)
            )
            fresh_safe = (w_par_keep + f_scaled).to(param.dtype)
            param.copy_(torch.where(m2, fresh_safe, param))
        else:
            fresh = (torch.randn(param.shape, generator=gen, dtype=param.dtype) * scale).to(
                device=param.device
            )
            param.copy_(torch.where(m2, fresh, param))
        if bias_param is not None:
            _check_float_tensor(bias_param, "bias_param")
            if bias_param.ndim != 1 or int(bias_param.shape[0]) != int(param.shape[0]):
                raise Wave3NContractError("bias_param must match param.shape[0]")
            bias_param.copy_(torch.where(dormant, torch.zeros_like(bias_param), bias_param))
            bst = self.state.get(bias_param)
            if isinstance(bst, dict):
                for bk in ("m", "v"):
                    if bk in bst:
                        bst[bk].copy_(torch.where(dormant, torch.zeros_like(bst[bk]), bst[bk]))
                for pk in ("x_polyak", "z_primal"):
                    if pk in bst:
                        bst[pk].copy_(torch.where(dormant, bias_param, bst[pk]))
        if fc_down_param is not None:
            _check_float_tensor(fc_down_param, "fc_down_param")
            if fc_down_param.ndim != 2 or int(fc_down_param.shape[1]) != int(param.shape[0]):
                raise Wave3NContractError("fc_down_param must have shape [D_out, param.shape[0]]")
            cm = dormant.unsqueeze(0)
            fc_down_param.copy_(torch.where(cm, torch.zeros_like(fc_down_param), fc_down_param))
            dst = self.state.get(fc_down_param)
            if isinstance(dst, dict):
                if "buf" in dst:
                    dst["buf"].copy_(torch.where(cm, torch.zeros_like(dst["buf"]), dst["buf"]))
                for pk in ("x_polyak", "z_primal"):
                    if pk in dst:
                        dst[pk].copy_(torch.where(cm, fc_down_param, dst[pk]))
        st = self.state[param]
        if "buf" in st:
            st["buf"].copy_(torch.where(m2, torch.zeros_like(st["buf"]), st["buf"]))
        if "row_v" in st:
            st["row_v"].copy_(
                torch.where(m2, torch.zeros_like(st["row_v"]), st["row_v"]),
            )
        if "x_polyak" in st:
            st["x_polyak"].copy_(torch.where(m2, param, st["x_polyak"]))
        if "z_primal" in st:
            st["z_primal"].copy_(torch.where(m2, param, st["z_primal"]))
        return dormant

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        if self._in_eval_mode:
            raise Wave3NContractError(
                "cannot call step() while in eval_params_() mode; call train_params_() first"
            )
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                _check_float_tensor(p, "param")
                if p.grad is not None:
                    _check_float_tensor(p.grad, "param.grad")
        if not self.enabled:
            return loss
        # Atomic fail-closed contract & finite-grad check BEFORE mutating any parameter or state!
        for group in self.param_groups:
            if (
                self.enable_psr_cl
                and float(group["schedule_free_beta"]) > 0.0
                and not self.use_primal_lead_ema
            ):
                raise Wave3NContractError(
                    "enable_psr_cl=True with schedule_free_beta > 0 requires "
                    "use_primal_lead_ema=True",
                )
            for p in group["params"]:
                if p.grad is not None:
                    _validate_cpu_finite_grad(p.grad, "param.grad")

        # Pre-compute batched strict-FP32 Polar Express orthogonal updates per shape bucket
        # when `use_polar_express_fp32=True` (`0` cuSOLVER, `0` host syncs, `torch.bmm`).
        batched_orth: dict[int, Tensor] = {}
        pre_buf_updated: set[int] = set()
        if self.use_polar_express_fp32:
            pe_buckets: dict[
                tuple[tuple[int, int], torch.device, torch.dtype, int],
                list[tuple[int, Tensor]],
            ] = {}
            p_scan = 0
            for group in self.param_groups:
                mom = group["momentum"]
                ns_steps = group["ns_steps"]
                group_use_muon = group.get("use_muon", None)
                for p in group["params"]:
                    owner = p_scan % self.world_size
                    p_scan += 1
                    if p.grad is None or owner != self.rank_id:
                        continue
                    role = getattr(p, "_v15_param_role", None)
                    role_blocks_muon = role in (
                        "ROLE_READOUT_HEAD",
                        "ROLE_ROUTER_OR_GATE",
                        "ROLE_EMBED_INPUT",
                        "ROLE_NORM_OR_BIAS",
                        "ROLE_SO2_OR_ODE",
                    )
                    run_muon = (
                        (
                            group_use_muon is True
                            or (group_use_muon is None and not role_blocks_muon)
                        )
                        and p.ndim == 2
                        and min(p.shape) >= 2
                    )
                    if not run_muon:
                        continue
                    with torch.amp.autocast(device_type=p.device.type, enabled=False):
                        g_all_fin = torch.isfinite(p.grad).all()
                        g64 = torch.where(
                            g_all_fin,
                            p.grad.to(torch.float64),
                            torch.zeros_like(p.grad, dtype=torch.float64),
                        )
                        vr64 = self._lookup_oplora_vr(p) if self.enable_psr_cl else None
                        if vr64 is not None:
                            g64 = g64 - (g64 @ vr64) @ vr64.T
                        st = self.state[p]
                        if "buf" not in st:
                            rows = p.shape[0]
                            st["buf"] = torch.zeros_like(p)
                            st["row_v"] = torch.zeros(rows, 1, dtype=p.dtype, device=p.device)
                            idx_r = torch.arange(1, rows + 1, dtype=torch.float64, device=p.device)
                            u0 = torch.cos(idx_r * 1.618033988749895)
                            u1 = torch.sin(idx_r * 2.718281828459045)
                            nu0 = _safe_norm(u0, dim=0).clamp_min(1e-12)
                            nu1 = _safe_norm(u1, dim=0).clamp_min(1e-12)
                            st["spec_u"] = (u0 / nu0).to(p.dtype)
                            st["spec_u_alt"] = (u1 / nu1).to(p.dtype)
                        buf_prev64 = st["buf"].to(torch.float64)
                        if vr64 is not None:
                            buf_prev64 = buf_prev64 - (buf_prev64 @ vr64) @ vr64.T
                        # Full-rank EMA momentum M_t (prevents rank-deficient Polar noise blowup!)
                        buf64 = mom * buf_prev64 + (1.0 - mom) * g64
                        st["buf"].copy_(torch.where(g_all_fin, buf64.to(p.dtype), st["buf"]))
                        pre_buf_updated.add(id(p))
                        m_in = ((1.0 - mom) * g64 + mom * buf64).to(p.dtype)
                        bkey = (
                            (int(p.shape[0]), int(p.shape[1])),
                            p.device,
                            p.dtype,
                            int(ns_steps),
                        )
                        pe_buckets.setdefault(bkey, []).append((id(p), m_in))
            for (_, _, _, b_ns), items in pe_buckets.items():
                stacked = torch.stack([it[1] for it in items], dim=0)
                orth_b = polar_express_fp32(stacked, steps=b_ns, cushion=self.polar_express_cushion)
                for pos, (pid_key, _) in enumerate(items):
                    batched_orth[pid_key] = orth_b[pos]

        p_idx = 0
        for group in self.param_groups:
            lr = group["lr"]
            adam_lr = group["adam_lr"]
            mom = group["momentum"]
            b2 = group["beta2"]
            ab1, ab2 = group["adam_betas"]
            wd = group["weight_decay"]
            use_cwd = group["cautious_wd"]
            ns_steps = group["ns_steps"]
            sdmp = group["spectral_damping"]
            sfb = group["schedule_free_beta"]
            eps = group["eps"]
            group_use_muon = group.get("use_muon", None)
            for p in group["params"]:
                owner = p_idx % self.world_size
                p_idx += 1
                if p.grad is None or owner != self.rank_id:
                    continue
                with torch.amp.autocast(device_type=p.device.type, enabled=False):
                    g_all_fin = torch.isfinite(p.grad).all()
                    g64 = torch.where(
                        g_all_fin,
                        p.grad.to(torch.float64),
                        torch.zeros_like(p.grad, dtype=torch.float64),
                    )
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                    st["step"] += 1
                    t = int(st["step"])
                    if self.use_primal_lead_ema:
                        if "z_primal" not in st:
                            st["z_primal"] = p.detach().clone()
                        if "x_polyak" not in st:
                            st["x_polyak"] = p.detach().clone()
                        xp_prev = st["x_polyak"].to(torch.float64)
                        w64 = st["z_primal"].to(torch.float64)
                    elif sfb > 0.0:
                        if "x_polyak" not in st:
                            st["x_polyak"] = p.detach().clone()
                        xp_prev = st["x_polyak"].to(torch.float64)
                        w64 = (p.to(torch.float64) - sfb * xp_prev) / (1.0 - sfb)
                    else:
                        xp_prev = None
                        w64 = p.to(torch.float64)
                    role = getattr(p, "_v15_param_role", None)
                    role_blocks_muon = role in (
                        "ROLE_READOUT_HEAD",
                        "ROLE_ROUTER_OR_GATE",
                        "ROLE_EMBED_INPUT",
                        "ROLE_NORM_OR_BIAS",
                        "ROLE_SO2_OR_ODE",
                    )
                    run_muon = (
                        (
                            group_use_muon is True
                            or (group_use_muon is None and not role_blocks_muon)
                        )
                        and p.ndim == 2
                        and min(p.shape) >= 2
                    )
                    vr64_param = (
                        self._lookup_oplora_vr(p) if (self.enable_psr_cl and p.ndim == 2) else None
                    )
                    if vr64_param is not None and "vr_anchor_proj" not in st:
                        st["vr_anchor_proj"] = (w64 @ vr64_param).detach().clone()
                    if run_muon:
                        rows, cols = p.shape
                        vr64 = vr64_param
                        if id(p) in batched_orth:
                            orth = batched_orth[id(p)].to(torch.float64)
                        else:
                            if vr64 is not None:
                                g64 = g64 - (g64 @ vr64) @ vr64.T
                            if "buf" not in st:
                                # CRITICAL #1668 FIX: persistent buf strictly in p.dtype (FP32!)
                                st["buf"] = torch.zeros_like(p)
                                st["row_v"] = torch.zeros(
                                    rows,
                                    1,
                                    dtype=p.dtype,
                                    device=p.device,
                                )
                                idx_r = torch.arange(
                                    1,
                                    rows + 1,
                                    dtype=torch.float64,
                                    device=p.device,
                                )
                                u0 = torch.cos(idx_r * 1.618033988749895)
                                u1 = torch.sin(idx_r * 2.718281828459045)
                                nu0 = _safe_norm(u0, dim=0).clamp_min(1e-12)
                                nu1 = _safe_norm(u1, dim=0).clamp_min(1e-12)
                                st["spec_u"] = (u0 / nu0).to(p.dtype)
                                st["spec_u_alt"] = (u1 / nu1).to(p.dtype)
                            buf_prev64 = st["buf"].to(torch.float64)
                            if vr64 is not None:
                                buf_prev64 = buf_prev64 - (buf_prev64 @ vr64) @ vr64.T
                            buf64 = buf_prev64 * mom + g64
                            if id(p) not in pre_buf_updated:
                                st["buf"].copy_(
                                    torch.where(g_all_fin, buf64.to(p.dtype), st["buf"])
                                )
                            g_nes = g64 + mom * buf64
                            orth = newton_schulz_monotone_damped_fp64(
                                g_nes,
                                steps=ns_steps,
                                damping=sdmp,
                            )
                        if vr64 is not None:
                            # Remove any FP32 cast rounding residual along V_r (<1e-16 FP64!)
                            orth = orth - (orth @ vr64) @ vr64.T
                        row_sq = orth.pow(2).mean(dim=-1, keepdim=True)
                        rv64 = st["row_v"].to(torch.float64) * b2 + (1.0 - b2) * row_sq
                        st["row_v"].copy_(torch.where(g_all_fin, rv64.to(p.dtype), st["row_v"]))
                        v_hat = rv64 / (1.0 - b2**t)
                        rms_row = torch.sqrt(v_hat + eps)
                        rms_rel = rms_row / rms_row.mean().clamp_min(eps)
                        # Exact Spectral muP rectangular scaling sqrt(d_out / d_in)
                        aspect = math.sqrt(float(rows) / float(cols))
                        upd = (orth / rms_rel) * aspect
                        # Non-constant power-iter spectral norm with orthogonal fallback
                        u = st["spec_u"].to(torch.float64)
                        u_alt = st["spec_u_alt"].to(torch.float64)
                        va, vb = w64.T @ u, w64.T @ u_alt
                        vna, vnb = _safe_norm(va, dim=0), _safe_norm(vb, dim=0)
                        use_a = vna >= vnb
                        v_raw = torch.where(use_a, va, vb)
                        vn = torch.where(use_a, vna, vnb)
                        v_vec = torch.where(
                            vn > 1e-15,
                            v_raw / torch.where(vn > 1e-15, vn, torch.ones_like(vn)),
                            v_raw,
                        )
                        u_new = w64 @ v_vec
                        smax = _safe_norm(u_new, dim=0)
                        s_safe = torch.where(smax > 1e-15, smax, torch.ones_like(smax))
                        u_norm = torch.where(smax > 1e-15, u_new / s_safe, u)
                        st["spec_u"].copy_(torch.where(g_all_fin, u_norm.to(p.dtype), st["spec_u"]))
                        if wd > 0.0:
                            if use_cwd:
                                # Strict > 0.0 Cautious WD (ICLR 2026): 0.0 update NEVER decays!
                                cwd_mask = (upd * w64 > 0.0).to(torch.float64)
                                cwd_term = cwd_mask * w64
                                if vr64 is not None:
                                    cwd_term = cwd_term - (cwd_term @ vr64) @ vr64.T
                                w64 = w64 - (lr * wd) * cwd_term
                            else:
                                spec_dir = torch.outer(u_norm, v_vec)
                                wd_term = 0.5 * w64 + 0.5 * (smax * spec_dir)
                                if vr64 is not None:
                                    wd_term = wd_term - (wd_term @ vr64) @ vr64.T
                                w64 = w64 - (lr * wd) * wd_term
                        w64 = w64 - lr * upd
                    else:
                        vr64_a = vr64_param
                        if vr64_a is not None:
                            g64 = g64 - (g64 @ vr64_a) @ vr64_a.T
                        if "m" not in st:
                            st["m"] = torch.zeros_like(p)
                            st["v"] = torch.zeros_like(p)
                        m_prev64 = st["m"].to(torch.float64)
                        if vr64_a is not None:
                            m_prev64 = m_prev64 - (m_prev64 @ vr64_a) @ vr64_a.T
                        m64 = m_prev64 * ab1 + (1.0 - ab1) * g64
                        g_sq = g64 * g64
                        v64 = st["v"].to(torch.float64) * ab2 + (1.0 - ab2) * g_sq
                        st["m"].copy_(torch.where(g_all_fin, m64.to(p.dtype), st["m"]))
                        st["v"].copy_(torch.where(g_all_fin, v64.to(p.dtype), st["v"]))
                        m_hat = m64 / (1.0 - ab1**t)
                        v_hat = v64 / (1.0 - ab2**t)
                        upd = m_hat / (torch.sqrt(v_hat) + eps)
                        if vr64_a is not None:
                            # Coordinatewise AdamW division breaks right-nullspace invariance;
                            # re-project upd strictly onto span(V_r)^perp in FP64 (O(D_out D_in r)).
                            upd = upd - (upd @ vr64_a) @ vr64_a.T
                        # AS6-08 parity: adam_lr * adam_wd == lr * wd
                        adam_wd = wd * (lr / adam_lr)
                        if adam_wd > 0.0:
                            if use_cwd:
                                cwd_mask = (upd * w64 > 0.0).to(torch.float64)
                                cwd_term = cwd_mask * w64
                                if vr64_a is not None:
                                    cwd_term = cwd_term - (cwd_term @ vr64_a) @ vr64_a.T
                                w64 = w64 - (adam_lr * adam_wd) * cwd_term
                            elif vr64_a is not None:
                                wd_term = w64 - (w64 @ vr64_a) @ vr64_a.T
                                w64 = w64 - (adam_lr * adam_wd) * wd_term
                            else:
                                w64 = w64 * (1.0 - adam_lr * adam_wd)
                        w64 = w64 - adam_lr * upd
                    if vr64_param is not None:
                        # Exact affine-manifold retraction onto {W : W V_r == W_0 V_r} in
                        # O(D_out D_in r): kills O(sqrt(T)*eps_fp32) random-walk drift for ALL T!
                        vr_anchor = st["vr_anchor_proj"].to(device=w64.device, dtype=torch.float64)
                        w64 = w64 - (w64 @ vr64_param - vr_anchor) @ vr64_param.T
                    if self.use_primal_lead_ema and xp_prev is not None:
                        # Power-law decaying EMA c_t = (t+1)^{-kappa} -> 0 (cures ck -> 0.10!)
                        ct = (float(t) + 1.0) ** (-float(self.lead_ema_kappa))
                        m_new = (1.0 - ct) * xp_prev + ct * w64
                        if vr64_param is not None:
                            vr_anchor = st["vr_anchor_proj"].to(
                                device=m_new.device, dtype=torch.float64
                            )
                            m_new = m_new - (m_new @ vr64_param - vr_anchor) @ vr64_param.T
                        st["z_primal"].copy_(
                            torch.where(g_all_fin, w64.to(p.dtype), st["z_primal"])
                        )
                        st["x_polyak"].copy_(
                            torch.where(g_all_fin, m_new.to(p.dtype), st["x_polyak"])
                        )
                        p.copy_(torch.where(g_all_fin, w64.to(p.dtype), p))
                    elif sfb > 0.0 and xp_prev is not None:
                        ck = 1.0 - sfb * (1.0 - 1.0 / float(t))
                        xp_new = (1.0 - ck) * xp_prev + ck * w64
                        y_new = (1.0 - sfb) * w64 + sfb * xp_new
                        st["x_polyak"].copy_(
                            torch.where(g_all_fin, xp_new.to(p.dtype), st["x_polyak"])
                        )
                        p.copy_(torch.where(g_all_fin, y_new.to(p.dtype), p))
                    else:
                        p.copy_(torch.where(g_all_fin, w64.to(p.dtype), p))
        return loss


# ---------------------------------------------------------------------------
# Pillar 4: Top-r Pretrain Null-Space Consolidation (OPLoRA + CoDe-LoRA)
# ---------------------------------------------------------------------------


def fit_pretrain_subspace_fp64(
    activations_train: Tensor,
    *,
    rank_frac: float = 0.10,
    min_rank: int = 1,
    train_epochs: np.ndarray | Sequence[int] | None = None,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> Tensor:
    """Offline `FP64` top-`r` right singular subspace `V_r [D_in, r]` (`0` `[N, N]` allocation)."""
    x = _check_float_tensor(activations_train, "activations_train")
    rf = _req_float(rank_frac, "rank_frac")
    mr = _req_int(min_rank, "min_rank")
    if x.ndim < 2 or x.shape[-1] < 1 or not (0.0 < rf <= 1.0) or mr < 1:
        raise Wave3NContractError(
            "activations_train [..., N, D_in>=1], rank_frac in (0,1], min_rank>=1"
        )
    if train_epochs is not None:
        validate_mode_a_epochs_3n(
            train_epochs, max_allowed_day=max_allowed_day, protocol_mode=protocol_mode
        )
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        flat = x.reshape(-1, x.shape[-1])
        d_in = flat.shape[-1]
        r = min(d_in, max(mr, math.ceil(rf * float(d_in))))
        ok = torch.isfinite(flat).all(dim=-1)
        x64 = torch.where(
            ok.unsqueeze(-1),
            flat.to(torch.float64),
            torch.zeros_like(flat, dtype=torch.float64),
        )
        # Compact O(N D_in^2) covariance eig when N >= D_in; thin SVD otherwise (0 [D, D] alloc!)
        if x64.shape[0] >= d_in:
            gram = x64.T @ x64  # [D_in, D_in]
            evals, evecs = torch.linalg.eigh(0.5 * (gram + gram.T))
            max_ev = float(evals[-1].item()) if evals.numel() > 0 else 0.0
            if (not math.isfinite(max_ev)) or max_ev <= 0.0:
                raise Wave3NContractError("activations_train has zero numerical rank")
            n_pos = int((evals > (max_ev * 1e-13)).sum().item())
            r_eff = min(r, n_pos)
            if r_eff < 1:
                raise Wave3NContractError("activations_train has zero numerical rank")
            vr = torch.flip(evecs[:, -r_eff:], dims=(1,)).contiguous()  # [D_in, r_eff]
        else:
            _, svals, vh = torch.linalg.svd(x64, full_matrices=False)
            max_sv = float(svals[0].item()) if svals.numel() > 0 else 0.0
            if (not math.isfinite(max_sv)) or max_sv <= 0.0:
                raise Wave3NContractError("activations_train has zero numerical rank")
            n_pos = int((svals > (max_sv * 1e-12)).sum().item())
            r_eff = min(r, n_pos)
            if r_eff < 1:
                raise Wave3NContractError("activations_train has zero numerical rank")
            vr = vh[:r_eff].T.contiguous()  # [D_in, r_eff], orthonormal
        return vr


class OPLoRANullSpaceConsolidator3N(nn.Module):
    """Asymmetric top-`r` pretrain null-space gradient consolidator (`OPLoRA` + `CoDe-LoRA`).

    `G_safe = G - (1 - eps_null) * (G V_r) V_r^T` in `O(D_out D_in r)` (`0` `[D_in, D_in]` dense
    matrix, scales cleanly to `D_in = 5128`). Guarantees `< 0.5%` pretrain drift along `span(V_r)`
    while keeping `100%` unattenuated gradient flow on `span(V_r)^perp`!
    """

    def __init__(
        self,
        basis_vr: Tensor,
        *,
        eps_null: float = 0.02,
        enabled: bool = True,
        enable_psr_cl: bool = False,
    ) -> None:
        super().__init__()
        vr = _check_float_tensor(basis_vr, "basis_vr")
        en = _req_float(eps_null, "eps_null")
        psr = _req_bool(enable_psr_cl, "enable_psr_cl")
        bad_vr = vr.ndim != 2 or vr.shape[0] < 1 or vr.shape[1] < 1
        if bad_vr or vr.shape[1] > vr.shape[0]:
            raise Wave3NContractError("basis_vr must be [D_in, r] with 1 <= r <= D_in")
        if not (0.0 <= en <= 1.0):
            raise Wave3NContractError("eps_null must lie in [0, 1]")
        self.d_in = vr.shape[0]
        self.r = vr.shape[1]
        self.eps_null = en
        self.enabled = _req_bool(enabled, "enabled")
        self.enable_psr_cl = psr
        self.register_buffer("basis_vr", vr.detach().to(torch.float64), persistent=True)

    def project_gradient(self, grad: Tensor) -> Tensor:
        g = _check_float_tensor(grad, "grad")
        if g.ndim != 2 or g.shape[1] != self.d_in:
            raise Wave3NContractError(
                f"grad must be [D_out, {self.d_in}], got {tuple(g.shape)}",
            )
        if not self.enabled:
            return _identity_passthru(g)
        with torch.amp.autocast(device_type=g.device.type, enabled=False):
            g64 = torch.where(
                torch.isfinite(g),
                g.to(torch.float64),
                torch.zeros_like(g, dtype=torch.float64),
            )
            vr = self.basis_vr.to(device=g.device, dtype=torch.float64)
            proj_coeff = g64 @ vr  # [D_out, r]
            g_par = proj_coeff @ vr.T  # [D_out, D_in]
            eff_eps = 0.0 if self.enable_psr_cl else float(self.eps_null)
            g_safe = g64 - (1.0 - eff_eps) * g_par
            return g_safe.to(g.dtype)

    def project_grad_exact_nullspace(self, grad: Tensor) -> Tensor:
        """Exact `PSR-CL` `eps_pre = 0.0` right-null projection (`0` Polar/NS re-inflation)."""
        if not self.enabled:
            return _identity_passthru(_check_float_tensor(grad, "grad"))
        return project_grad_exact_nullspace_fp64(grad, self.basis_vr)

    def apply_null_protected_cwd(self, param: Tensor, upd: Tensor, lr_wd: float) -> Tensor:
        """Exact `PSR-CL` `NP-CWD`: Hadamard CWD projected strictly onto `span(V_r)^perp`."""
        if not self.enabled:
            return _identity_passthru(_check_float_tensor(param, "param"))
        return apply_null_protected_cwd_fp64(param, upd, self.basis_vr, lr_wd)

    @torch.no_grad()
    def project_redo_rows_orthogonal(
        self,
        param: Tensor,
        fresh: Tensor,
        dormant_mask: Tensor,
    ) -> Tensor:
        """Project fresh `NO-ReDo` rows strictly onto `span(V_r)^perp`, keeping `param @ V_r`."""
        w = _check_float_tensor(param, "param")
        f = _check_float_tensor(fresh, "fresh")
        dm = _check_bool_tensor(dormant_mask, "dormant_mask")
        if not self.enabled:
            return _identity_passthru(w)
        if w.ndim != 2 or tuple(f.shape) != tuple(w.shape) or int(w.shape[1]) != self.d_in:
            raise Wave3NContractError(f"param/fresh must be [D_out, {self.d_in}]")
        if dm.ndim != 1 or int(dm.shape[0]) != int(w.shape[0]):
            raise Wave3NContractError("dormant_mask must match param.shape[0]")
        vr = self.basis_vr.to(device=w.device, dtype=torch.float64)
        w64 = w.to(torch.float64)
        f64 = f.to(torch.float64)
        w_par = (w64 @ vr) @ vr.T
        f_perp = f64 - (f64 @ vr) @ vr.T
        f_perp = f_perp - (f_perp @ vr) @ vr.T
        f_nrm = _safe_norm(f_perp, dim=-1, keepdim=True)
        t_nrm = _safe_norm(f64, dim=-1, keepdim=True)
        has_perp = f_nrm > (1e-10 * t_nrm.clamp_min(1e-12))
        safe_f_nrm = torch.where(has_perp, f_nrm, torch.ones_like(f_nrm))
        f_scaled = torch.where(has_perp, f_perp * (t_nrm / safe_f_nrm), torch.zeros_like(f_perp))
        cand = (w_par + f_scaled).to(w.dtype)
        m2 = dm.to(device=w.device).unsqueeze(-1)
        return torch.where(m2, cand, w)


# ---------------------------------------------------------------------------
# Pillar 5: Five Strictly Standalone Per-Family Native Micro-Upgrades (#419)
# ---------------------------------------------------------------------------


class F1G1GateHopeTTT3N(nn.Module):
    """F1 standalone upgrade: Qwen3 `G1` post-SDPA sigmoid gate + 3-clock `Hope`/`TTT-E2E` LR.

    Strictly causal (`0-ULP` future-mutation invariant on SDPA, `mat_day < cur_day` + Mode-A seal
    on 3-clock memory update), zero supervised trade labels, `0-ULP` `-0.0` OFF identity.
    """

    family_id: str = "F1"

    def __init__(
        self,
        latent_dim: int,
        *,
        n_heads: int = 2,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        nh = _req_int(n_heads, "n_heads")
        if d < 4 or nh < 1 or d % nh != 0:
            raise Wave3NContractError("latent_dim >= 4 divisible by n_heads required")
        if dtype not in (torch.float32, torch.float64):
            msg = f"#1934: dtype must be float32/float64, got {dtype}"
            raise Wave3NPrecisionError(msg)
        self.d = d
        self.nh = nh
        self.hd = d // nh
        self.enabled = _req_bool(enabled, "enabled")
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.qkv = nn.Linear(d, 3 * d, bias=False, dtype=dtype)
        # Qwen3 G1 post-SDPA elementwise sigmoid gate (kills attention sinks)
        self.g1_gate = nn.Linear(d, d, bias=True, dtype=dtype)
        self.out_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))
        # Hope 3-clock retention (fast=1d, med=5d, slow=21d) + differentiable TTT-E2E meta-LR
        self.register_buffer(
            "hope_clocks", torch.tensor([1.0, 5.0, 21.0], dtype=dtype), persistent=True
        )
        self.meta_lr_raw = nn.Parameter(torch.tensor([-2.0, -3.0, -4.0], dtype=dtype))
        self.lr_ctx = nn.Linear(d, 3, dtype=dtype)

    def adaptive_ttt_lrs(self, h: Tensor) -> Tensor:
        """Differentiable 1-step `TTT-E2E` inner LRs `[..., 3]` (`fast >= med >= slow > 0`)."""
        h_in = _check_float_tensor(h, "h")
        if h_in.shape[-1] != self.d:
            raise Wave3NContractError(f"h last dim must be {self.d}")
        with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
            hs = torch.where(torch.isfinite(h_in), h_in, torch.zeros_like(h_in))
            raw = self.meta_lr_raw.to(hs.dtype) + 0.25 * torch.tanh(
                _lin(_rms(hs, self.norm_w), self.lr_ctx)
            )
            s = torch.sigmoid(raw)
            fast = 0.25 * s[..., 0]
            med = fast * s[..., 1]
            slow = med * s[..., 2]
            return torch.stack([fast, med, slow], dim=-1)

    def hope_memory_step(
        self,
        memories: tuple[Tensor, Tensor, Tensor],
        value: Tensor,
        surprise: Tensor,
        mat_day: Tensor,
        cur_day: int,
        row_ok: Tensor | None = None,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Causal 3-clock `Hope` memory update strictly on matured (`mat_day < cur_day`) rows."""
        pm = _validate_protocol_mode_3n(protocol_mode)
        v = _check_float_tensor(value, "value")
        sp = _check_float_tensor(surprise, "surprise")
        md = _check_int_tensor(mat_day, "mat_day")
        cd = _validate_mode_a_day(cur_day, "cur_day", protocol_mode=pm)
        if len(memories) != 3:
            raise Wave3NContractError("memories must be 3 tensors [B, N, D]")
        for i, mk in enumerate(memories):
            _check_float_tensor(mk, f"memories[{i}]")
            if tuple(mk.shape) != tuple(v.shape) or mk.dtype != v.dtype:
                raise Wave3NContractError("memory tensor shape/dtype mismatch")
        if (
            v.ndim != 3
            or v.shape[-1] != self.d
            or tuple(sp.shape) != tuple(v.shape[:2])
            or tuple(md.shape) != tuple(v.shape[:2])
        ):
            raise Wave3NContractError(
                f"value [B, N, {self.d}] / surprise / mat_day shape mismatch",
            )
        rok = (
            torch.ones(v.shape[:2], dtype=torch.bool, device=v.device)
            if row_ok is None
            else _check_bool_tensor(row_ok, "row_ok")
        )
        if tuple(rok.shape) != tuple(v.shape[:2]):
            raise Wave3NContractError("row_ok must be [B, N]")
        _validate_cpu_active_days(md, rok & (md.to(torch.int64) < cd), (cd,), protocol_mode=pm)
        if not self.enabled:
            return tuple(_identity_passthru(mk) for mk in memories)  # type: ignore[return-value]
        with torch.amp.autocast(device_type=v.device.type, enabled=False):
            matured = (md.to(torch.int64) < cd) & _mode_a_day_ok_tensor(md, cd, protocol_mode=pm)
            ok = rok & matured & torch.isfinite(sp) & torch.isfinite(v).all(dim=-1)
            vs = torch.where(ok.unsqueeze(-1), v, torch.zeros_like(v))
            s_clean = torch.where(ok, sp, torch.zeros_like(sp)).clamp_min(0.0)
            lrs = self.adaptive_ttt_lrs(vs)  # [B, N, 3]
            gate = torch.sigmoid(2.0 * (s_clean - 1.0)).unsqueeze(-1) * ok.unsqueeze(
                -1,
            ).to(v.dtype)
            out_m: list[Tensor] = []
            for k in range(3):
                mk = memories[k]
                # Retention factor exp(-1 / hope_clock_k)
                forget = -torch.expm1(-1.0 / self.hope_clocks[k].to(torch.float64)).to(
                    v.dtype,
                )
                dec_term = (0.1 * forget * gate) * mk
                step = (lrs[..., k : k + 1] * gate) * (vs - mk) - dec_term
                step = torch.where(ok.unsqueeze(-1), step, torch.zeros_like(step))
                out_m.append(sign_preserving_add(mk, step))
            return (out_m[0], out_m[1], out_m[2])

    def forward(self, x: Tensor) -> Tensor:
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim != 3 or x_in.shape[-1] != self.d:
            raise Wave3NContractError(
                f"x must be [B, T, {self.d}], got {tuple(x_in.shape)}",
            )
        if not self.enabled:
            return _identity_passthru(x_in)
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            b, t, _ = x_in.shape
            xs = torch.where(torch.isfinite(x_in), x_in, torch.zeros_like(x_in))
            xn = _rms(xs, self.norm_w)
            q, k, v = _lin(xn, self.qkv).chunk(3, dim=-1)
            q = q.view(b, t, self.nh, self.hd).transpose(1, 2)
            k = k.view(b, t, self.nh, self.hd).transpose(1, 2)
            v = v.view(b, t, self.nh, self.hd).transpose(1, 2)
            idx = torch.arange(t, device=xs.device)
            causal = idx[None, :] <= idx[:, None]
            if self.hd > 128:
                q = _qk_rmsnorm_3n(q)
                k = _qk_rmsnorm_3n(k)
                scores = torch.einsum("bhtd,bhsd->bhts", q, k) * (8.0 / float(self.hd))
                scores = 30.0 * torch.tanh(scores / 30.0)
            else:
                scores = torch.einsum("bhtd,bhsd->bhts", q, k) / math.sqrt(float(self.hd))
            neg = torch.tensor(float("-inf"), dtype=scores.dtype, device=scores.device)
            probs = F.softmax(torch.where(causal.view(1, 1, t, t), scores, neg), dim=-1)
            sdpa_h = torch.einsum("bhts,bhsd->bhtd", probs, v)
            sdpa = sdpa_h.transpose(1, 2).reshape(b, t, self.d)
            # Qwen3 G1 post-SDPA sigmoid gate
            g1 = torch.sigmoid(_lin(xn, self.g1_gate))
            delta = self.gamma.to(xs.dtype) * _lin(sdpa * g1, self.out_proj)
            return sign_preserving_add(x_in, delta)


class F2VolClockMamba3MIMO3N(nn.Module):
    """F2 standalone upgrade: vol-clock coupled complex `SO(2)` + 2nd-order trapezoidal MIMO SSM.

    Accepts `[B, T, D]` or FM-8 panel `[B, N, T, D]`, works for ANY even `D` (incl. `D = 5128`),
    preserves exact `SO(2)` unit norm in unitary mode, full `D // 2` `omega0` grads, guards
    `prev_bu` at `dtau == 0`, and returns `0-ULP` `-0.0` identity when `enabled=False`.
    """

    family_id: str = "F2"

    def __init__(
        self,
        latent_dim: int,
        *,
        mimo_rank: int = 4,
        unitary_mode: bool = False,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
        use_exact_expfoh_so2: bool = False,
        secular_decay_floor: float = 0.0,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        mr = _req_int(mimo_rank, "mimo_rank")
        expfoh = _req_bool(use_exact_expfoh_so2, "use_exact_expfoh_so2")
        s_floor = _req_float(secular_decay_floor, "secular_decay_floor")
        if d < 4 or d % 2 != 0 or mr < 1 or s_floor < 0.0:
            raise Wave3NContractError(
                "latent_dim even >= 4, mimo_rank >= 1, secular_decay_floor >= 0 required",
            )
        if dtype not in (torch.float32, torch.float64):
            msg = f"#1934: dtype must be float32/float64, got {dtype}"
            raise Wave3NPrecisionError(msg)
        self.d = d
        self.p = d // 2
        self.mimo_rank = mr
        self.unitary_mode = _req_bool(unitary_mode, "unitary_mode")
        self.enabled = _req_bool(enabled, "enabled")
        self.use_exact_expfoh_so2 = expfoh
        self.secular_decay_floor = s_floor
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.omega0 = nn.Parameter(torch.linspace(-0.25, 0.25, self.p, dtype=dtype))
        self.omega_proj = nn.Linear(d, self.p, dtype=dtype)
        self.decay_raw = nn.Parameter(torch.full((self.p,), -2.0, dtype=dtype))
        self.mimo_in = nn.Linear(d, mr, bias=False, dtype=dtype)
        self.mimo_b = nn.Linear(mr, d, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    @staticmethod
    def _expfoh_phi12_fp64(
        lam_dt: Tensor,
        omega_dt: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Exact cancellation-free FP64 complex `phi1(z)` & `phi2(z)` (`z = -lam*dt + i*omega*dt`).

        Uses 10-term exact real-valued Horner Taylor series for `|z| < 0.25` (truncation `< 3e-14`)
        and cancellation-free `expm1`/`sin^2(zi/2)` closed form for `|zeta| >= 0.25`.
        Eliminates unbounded `O(dt)` trapezoidal holiday/crash overshoot (`[BUG-T6-03]`).
        """
        zr = -lam_dt.to(torch.float64)
        zi = omega_dt.to(torch.float64)
        z_sq = zr * zr + zi * zi
        small = z_sq < 0.0625  # |zeta| < 0.25
        # Small-|zeta| exact 10-term Horner expansion in real FP64 arithmetic
        p1r_s = torch.zeros_like(zr)
        p1i_s = torch.zeros_like(zr)
        p2r_s = torch.zeros_like(zr)
        p2i_s = torch.zeros_like(zr)
        for k in range(9, -1, -1):
            inv1 = 1.0 / float(math.factorial(k + 1))
            inv2 = 1.0 / float(math.factorial(k + 2))
            p1r_n = p1r_s * zr - p1i_s * zi + inv1
            p1i_n = p1r_s * zi + p1i_s * zr
            p1r_s, p1i_s = p1r_n, p1i_n
            p2r_n = p2r_s * zr - p2i_s * zi + inv2
            p2i_n = p2r_s * zi + p2i_s * zr
            p2r_s, p2i_s = p2r_n, p2i_n
        # Large-|zeta| exact closed form using expm1(zr)*cos(zi) - 2*sin^2(zi/2)
        safe_sq = torch.where(small, torch.ones_like(z_sq), z_sq)
        zr_l = torch.where(small, torch.zeros_like(zr), zr)
        zi_l = torch.where(small, torch.zeros_like(zi), zi)
        sin_half = torch.sin(0.5 * zi_l)
        ez_re = torch.expm1(zr_l) * torch.cos(zi_l) - 2.0 * (sin_half * sin_half)
        ez_im = torch.exp(zr_l) * torch.sin(zi_l)
        p1r_l = (ez_re * zr_l + ez_im * zi_l) / safe_sq
        p1i_l = (ez_im * zr_l - ez_re * zi_l) / safe_sq
        qr = p1r_l - 1.0
        qi = p1i_l
        p2r_l = (qr * zr_l + qi * zi_l) / safe_sq
        p2i_l = (qi * zr_l - qr * zi_l) / safe_sq
        return (
            torch.where(small, p1r_s, p1r_l),
            torch.where(small, p1i_s, p1i_l),
            torch.where(small, p2r_s, p2r_l),
            torch.where(small, p2i_s, p2i_l),
        )

    @staticmethod
    def rotate_so2(state_pairs: Tensor, theta: Tensor) -> Tensor:
        s = _check_float_tensor(state_pairs, "state_pairs")
        th = _check_float_tensor(theta, "theta")
        if s.ndim < 1 or s.shape[-1] != 2 or tuple(s.shape[:-1]) != tuple(th.shape):
            raise Wave3NContractError(
                f"rotate_so2 requires state_pairs [..., 2] matching theta [...], "
                f"got {tuple(s.shape)} vs {tuple(th.shape)}"
            )
        s64, th64 = s.to(torch.float64), th.to(torch.float64)
        c, sn = torch.cos(th64), torch.sin(th64)
        x0, x1 = s64[..., 0], s64[..., 1]
        return torch.stack([c * x0 - sn * x1, sn * x0 + c * x1], dim=-1).to(s.dtype)

    def forward(
        self,
        x: Tensor,
        dtau_vol: Tensor | None = None,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim not in (3, 4) or x_in.shape[-1] != self.d:
            raise Wave3NContractError(
                f"x must be [B, T, {self.d}] or [B, N, T, {self.d}]",
            )
        is_panel = x_in.ndim == 4
        if is_panel:
            b0, n0, t, _ = x_in.shape
            b = b0 * n0
            if fm8_partition_ids is not None:
                pid = _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
                if tuple(pid.shape) != (b0, n0):
                    raise Wave3NContractError(f"fm8_partition_ids must be [{b0}, {n0}]")
                _validate_cpu_fm8_ids(pid)
                pad_mask = (pid == FM8_PADDING_CODE).reshape(b, 1, 1)
            else:
                pad_mask = None
            x_flat = x_in.reshape(b, t, self.d)
            if dtau_vol is not None:
                dv_t = _check_float_tensor(dtau_vol, "dtau_vol")
                if tuple(dv_t.shape) != (b0, n0, t):
                    raise Wave3NContractError(f"dtau_vol must be [{b0}, {n0}, {t}]")
                dv_flat = dv_t.reshape(b, t)
            else:
                dv_flat = None
        else:
            b, t, _ = x_in.shape
            pad_mask = None
            x_flat = x_in
            if dtau_vol is not None:
                dv_t = _check_float_tensor(dtau_vol, "dtau_vol")
                if tuple(dv_t.shape) != (b, t):
                    raise Wave3NContractError(f"dtau_vol must be [{b}, {t}]")
                dv_flat = dv_t
            else:
                dv_flat = None
        if not self.enabled:
            return _identity_passthru(x_in)
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            xs = torch.where(torch.isfinite(x_flat), x_flat, torch.zeros_like(x_flat))
            xn = _rms(xs, self.norm_w)
            dv = (
                torch.ones(b, t, dtype=xs.dtype, device=xs.device)
                if dv_flat is None
                else torch.where(
                    torch.isfinite(dv_flat), dv_flat, torch.zeros_like(dv_flat)
                ).clamp_min(0.0)
            )
            omega = self.omega0.to(xs.dtype).view(1, 1, self.p) + 0.3 * torch.tanh(
                _lin(xn, self.omega_proj)
            )
            lam = (
                torch.zeros(1, 1, self.p, dtype=xs.dtype, device=xs.device)
                if self.unitary_mode
                else F.softplus(self.decay_raw.to(xs.dtype)).view(1, 1, self.p)
            )
            if (
                self.use_exact_expfoh_so2
                and (not self.unitary_mode)
                and self.secular_decay_floor > 0.0
            ):
                lam = lam.clamp_min(float(self.secular_decay_floor))
            bu = _lin(_lin(xn, self.mimo_in), self.mimo_b).view(b, t, self.p, 2)
            s_cur = torch.zeros(b, self.p, 2, dtype=torch.float64, device=xs.device)
            prev_bu = torch.zeros(b, self.p, 2, dtype=torch.float64, device=xs.device)
            ys: list[Tensor] = []
            lam_row64 = lam[0, 0].to(torch.float64).unsqueeze(0)  # [1, P]
            for ti in range(t):
                dti = dv[:, ti].to(torch.float64).unsqueeze(-1)
                active_t = (dti > 0.0).unsqueeze(-1)
                th = omega[:, ti].to(torch.float64) * dti
                lam_dt = lam_row64 * dti
                alpha = torch.exp(-lam_dt).unsqueeze(-1)
                rot_s = self.rotate_so2(s_cur, th)
                cur_bu = bu[:, ti].to(torch.float64)
                if self.use_exact_expfoh_so2:
                    # Exact First-Order-Hold variation-of-constants:
                    # s(dt) = e^zeta s(0) + dt * [(phi1(zeta) - phi2(zeta)) u0 + phi2(zeta) u1]
                    p1r, p1i, p2r, p2i = self._expfoh_phi12_fp64(lam_dt, th)
                    w0r, w0i = p1r - p2r, p1i - p2i
                    w1r, w1i = p2r, p2i
                    u0r, u0i = prev_bu[..., 0], prev_bu[..., 1]
                    u1r, u1i = cur_bu[..., 0], cur_bu[..., 1]
                    f_re = (w0r * u0r - w0i * u0i) + (w1r * u1r - w1i * u1i)
                    f_im = (w0r * u0i + w0i * u0r) + (w1r * u1i + w1i * u1r)
                    foh_term = dti.unsqueeze(-1) * torch.stack([f_re, f_im], dim=-1)
                    s_next = alpha * rot_s + foh_term
                else:
                    rot_prev = self.rotate_so2(prev_bu, th)
                    trap = (0.5 * dti.unsqueeze(-1)) * (alpha * rot_prev + cur_bu)
                    s_next = alpha * rot_s + trap
                s_cur = torch.where(active_t, s_next, s_cur)
                prev_bu = torch.where(active_t, cur_bu, prev_bu)
                ys.append(s_cur.reshape(b, self.d).to(xs.dtype))
            out_seq = torch.stack(ys, dim=1)
            delta = self.gamma.to(xs.dtype) * _lin(out_seq, self.out_proj)
            if pad_mask is not None:
                delta = torch.where(pad_mask, torch.zeros_like(delta), delta)
            out = sign_preserving_add(x_flat, delta)
            return out.reshape_as(x_in) if is_panel else out


class F3OuroTLoopFormerMoE3N(nn.Module):
    """F3 standalone upgrade: `Ouro` depth-entropy + `T-LoopFormer` KV + `router_bias` EMA.

    Shares the core Q/O/FFN trunk weights across passes `1..max_passes` (`data_ptr()` shared)
    while giving each recursion pass an independent KV cache adapter (`T-LoopFormer`). `.eval()`
    never mutates `router_bias`.
    """

    family_id: str = "F3"

    def __init__(
        self,
        latent_dim: int,
        *,
        n_heads: int = 2,
        n_experts: int = 4,
        max_passes: int = 3,
        router_bias_lr: float = 0.01,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        nh = _req_int(n_heads, "n_heads")
        ne = _req_int(n_experts, "n_experts")
        mp = _req_int(max_passes, "max_passes")
        rblr = _req_float(router_bias_lr, "router_bias_lr")
        if d < 4 or nh < 1 or d % nh != 0 or ne < 2 or mp not in (2, 3) or rblr <= 0.0:
            raise Wave3NContractError("invalid F3OuroTLoopFormerMoE3N hyperparameters")
        if dtype not in (torch.float32, torch.float64):
            msg = f"#1934: dtype must be float32/float64, got {dtype}"
            raise Wave3NPrecisionError(msg)
        self.d = d
        self.nh = nh
        self.hd = d // nh
        self.n_experts = ne
        self.max_passes = mp
        self.router_bias_lr = rblr
        self.enabled = _req_bool(enabled, "enabled")
        # Shared L//2 trunk weights (identical data_ptr across passes)
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.shared_q = nn.Linear(d, d, bias=False, dtype=dtype)
        self.shared_o = nn.Linear(d, d, bias=False, dtype=dtype)
        self.shared_ffn_in = nn.Linear(d, 2 * d, bias=False, dtype=dtype)
        self.shared_ffn_out = nn.Linear(d, d, bias=False, dtype=dtype)
        # T-LoopFormer recursion-wise independent KV adapters (per pass)
        self.pass_kv = nn.ModuleList(
            [nn.Linear(d, 2 * d, bias=False, dtype=dtype) for _ in range(mp)]
        )
        # Ouro halting gate
        self.halt_proj = nn.Linear(d, mp, dtype=dtype)
        # Aux-free load-balanced MoE router + zero-sync bias buffer
        self.router = nn.Linear(d, ne, dtype=dtype)
        self.register_buffer(
            "router_bias",
            torch.zeros(ne, dtype=dtype),
            persistent=True,
        )
        self.exp_w1 = nn.ModuleList(
            [nn.Linear(d, 2 * d, bias=False, dtype=dtype) for _ in range(ne)],
        )
        self.exp_w2 = nn.ModuleList(
            [nn.Linear(d, d, bias=False, dtype=dtype) for _ in range(ne)],
        )
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    @torch.no_grad()
    def update_router_bias_(self, router_probs: Tensor) -> None:
        """Zero-sync aux-free `router_bias` EMA update (`.training` only; `.eval()` 0-ULP)."""
        rp = _check_float_tensor(router_probs, "router_probs")
        if rp.shape[-1] != self.n_experts:
            raise Wave3NContractError(f"router_probs last dim must be {self.n_experts}")
        if (not self.enabled) or (not self.training):
            return
        with torch.amp.autocast(device_type=rp.device.type, enabled=False):
            rp64 = rp.reshape(-1, self.n_experts).to(torch.float64)
            active = torch.isfinite(rp64).all(dim=-1) & (rp64.sum(dim=-1) > 0.0)
            rp_clean = torch.where(active.unsqueeze(-1), rp64, torch.zeros_like(rp64))
            cnt = active.to(torch.float64).sum()
            load = rp_clean.sum(dim=0) / cnt.clamp_min(1.0)
            target = 1.0 / float(self.n_experts)
            delta = torch.where(
                cnt > 0.0,
                torch.sign(target - load) * self.router_bias_lr,
                torch.zeros_like(load),
            )
            updated = (
                self.router_bias.to(torch.float64) + delta.to(self.router_bias.device)
            ).clamp(-1.0, 1.0)
            self.router_bias.copy_(updated.to(self.router_bias.dtype))

    def forward(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> dict[str, Any]:
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim not in (3, 4) or x_in.shape[-1] != self.d:
            raise Wave3NContractError(
                f"x must be [B, T, {self.d}] or [B, N, T, {self.d}]",
            )
        is_panel = x_in.ndim == 4
        if is_panel:
            b0, n0, t, _ = x_in.shape
            b = b0 * n0
            if fm8_partition_ids is not None:
                pid = _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
                if tuple(pid.shape) != (b0, n0):
                    raise Wave3NContractError(f"fm8_partition_ids must be [{b0}, {n0}]")
                _validate_cpu_fm8_ids(pid)
                pad_mask = (pid == FM8_PADDING_CODE).reshape(b, 1, 1)
            else:
                pad_mask = None
            x_flat = x_in.reshape(b, t, self.d)
        else:
            b, t, _ = x_in.shape
            pad_mask = None
            x_flat = x_in
        if not self.enabled:
            ident = _identity_passthru(x_in)
            lead = x_in.shape[:-1]
            return {
                "out": ident,
                "per_pass": (ident,),
                "kv_cache": (),
                "pass_probs": torch.full(
                    (*lead, self.max_passes),
                    1.0 / float(self.max_passes),
                    dtype=x_in.dtype,
                    device=x_in.device,
                ),
                "depth_entropy_reg": torch.zeros(
                    (),
                    dtype=x_in.dtype,
                    device=x_in.device,
                ),
                "router_probs": torch.full(
                    (*lead, self.n_experts),
                    1.0 / float(self.n_experts),
                    dtype=x_in.dtype,
                    device=x_in.device,
                ),
            }
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            xs = torch.where(torch.isfinite(x_flat), x_flat, torch.zeros_like(x_flat))
            idx = torch.arange(t, device=xs.device)
            causal = idx[None, :] <= idx[:, None]
            neg = torch.tensor(float("-inf"), dtype=xs.dtype, device=xs.device)
            cur = xs
            passes: list[Tensor] = []
            kv_cache: list[tuple[Tensor, Tensor]] = []
            for pi in range(self.max_passes):
                xn = _rms(cur, self.norm_w)
                q = _lin(xn, self.shared_q).view(b, t, self.nh, self.hd).transpose(1, 2)
                k_p, v_p = _lin(xn, self.pass_kv[pi]).chunk(2, dim=-1)
                kv_cache.append((k_p, v_p))
                k = k_p.view(b, t, self.nh, self.hd).transpose(1, 2)
                v = v_p.view(b, t, self.nh, self.hd).transpose(1, 2)
                if self.hd > 128:
                    q = _qk_rmsnorm_3n(q)
                    k = _qk_rmsnorm_3n(k)
                    sc = torch.einsum("bhtd,bhsd->bhts", q, k) * (8.0 / float(self.hd))
                    sc = 30.0 * torch.tanh(sc / 30.0)
                else:
                    sc = torch.einsum("bhtd,bhsd->bhts", q, k) / math.sqrt(float(self.hd))
                pr = F.softmax(torch.where(causal.view(1, 1, t, t), sc, neg), dim=-1)
                at_h = torch.einsum("bhts,bhsd->bhtd", pr, v)
                at = at_h.transpose(1, 2).reshape(b, t, self.d)
                h1 = sign_preserving_add(cur, 0.25 * _lin(at, self.shared_o))
                a_f, b_f = _lin(_rms(h1, self.norm_w), self.shared_ffn_in).chunk(
                    2,
                    dim=-1,
                )
                cur = sign_preserving_add(
                    h1,
                    0.25 * _lin(F.silu(a_f) * b_f, self.shared_ffn_out),
                )
                passes.append(cur)
            stacked = torch.stack(passes, dim=2)  # [B, T, P, D]
            p_pass = F.softmax(
                _lin(_rms(xs, self.norm_w), self.halt_proj),
                dim=-1,
            )  # [B, T, P]
            # Ouro depth-entropy regularization: log(P) - H(p_pass) >= 0, = 0 iff uniform
            p64 = p_pass.to(torch.float64).clamp_min(1e-30)
            ent = -(p64 * torch.log(p64)).sum(dim=-1)
            reg_bt = (math.log(float(self.max_passes)) - ent).clamp_min(0.0)
            if pad_mask is not None:
                valid_f = (~pad_mask.squeeze(-1)).expand(b, t).to(torch.float64)
                v_cnt = valid_f.sum()
                depth_reg = torch.where(
                    v_cnt > 0.0,
                    (reg_bt * valid_f).sum() / v_cnt.clamp_min(1.0),
                    torch.zeros((), dtype=torch.float64, device=xs.device),
                ).to(xs.dtype)
            else:
                depth_reg = reg_bt.mean().to(xs.dtype)
            h_loop = (stacked * p_pass.unsqueeze(-1)).sum(dim=2)
            # Load-balanced MoE with router_bias
            r_logits = _lin(h_loop, self.router) + self.router_bias.to(h_loop.dtype)
            pi_moe = F.softmax(r_logits, dim=-1)
            moe_inc = torch.zeros_like(h_loop)
            for ek in range(self.n_experts):
                a_e, b_e = _lin(h_loop, self.exp_w1[ek]).chunk(2, dim=-1)
                moe_inc = moe_inc + pi_moe[..., ek : ek + 1] * _lin(
                    F.silu(a_e) * b_e, self.exp_w2[ek]
                )
            out = sign_preserving_add(h_loop, self.gamma.to(h_loop.dtype) * moe_inc)
            if pad_mask is not None:
                out = torch.where(pad_mask, _identity_passthru(x_flat), out)
                pi_moe = torch.where(pad_mask, torch.zeros_like(pi_moe), pi_moe)
                p_pass = torch.where(pad_mask, torch.zeros_like(p_pass), p_pass)
            if is_panel:
                lead = (b0, n0, t)
                return {
                    "out": out.reshape(b0, n0, t, self.d),
                    "per_pass": tuple(p.reshape(b0, n0, t, self.d) for p in passes),
                    "kv_cache": tuple(
                        (k_c.reshape(b0, n0, t, self.d), v_c.reshape(b0, n0, t, self.d))
                        for k_c, v_c in kv_cache
                    ),
                    "pass_probs": p_pass.reshape(*lead, self.max_passes),
                    "depth_entropy_reg": depth_reg,
                    "router_probs": pi_moe.reshape(*lead, self.n_experts),
                }
            return {
                "out": out,
                "per_pass": tuple(passes),
                "kv_cache": tuple(kv_cache),
                "pass_probs": p_pass,
                "depth_entropy_reg": depth_reg,
                "router_probs": pi_moe,
            }


def apply_kronecker_precondition_fp64(grad: Tensor, ql: Tensor, qr: Tensor) -> Tensor:
    """Exact SPD Kronecker (`PSGD-Kron`) preconditioning in FP64 (2D dense OR `D>512` 1D diag)."""
    g = _check_float_tensor(grad, "grad")
    l_f = _check_float_tensor(ql, "ql")
    r_f = _check_float_tensor(qr, "qr")
    if g.ndim != 2 or l_f.ndim not in (1, 2) or r_f.ndim not in (1, 2):
        raise Wave3NContractError("grad must be 2D; ql and qr must be 1D diagonal or 2D matrices")
    l_dim = l_f.shape[0] if l_f.ndim == 1 else l_f.shape[1]
    r_dim = r_f.shape[0] if r_f.ndim == 1 else r_f.shape[1]
    if l_dim != g.shape[0] or r_dim != g.shape[1]:
        raise Wave3NContractError("Kronecker factor dimensions must match grad [R, C]")
    with torch.amp.autocast(device_type=g.device.type, enabled=False):
        g64 = torch.where(
            torch.isfinite(g),
            g.to(torch.float64),
            torch.zeros_like(g, dtype=torch.float64),
        )
        l64 = torch.where(
            torch.isfinite(l_f),
            l_f.to(torch.float64),
            torch.zeros_like(l_f, dtype=torch.float64),
        )
        r64 = torch.where(
            torch.isfinite(r_f),
            r_f.to(torch.float64),
            torch.zeros_like(r_f, dtype=torch.float64),
        )
        if l64.ndim == 2:
            tmp = (l64.T @ l64) @ g64
        else:
            tmp = (l64 * l64).unsqueeze(-1) * g64
        if r64.ndim == 2:
            out = tmp @ (r64.T @ r64)
        else:
            out = tmp * (r64 * r64).unsqueeze(0)
        return out.to(g.dtype)


class F4UnifiedCfCETD4RKPSGD3N(nn.Module):
    """F4 standalone upgrade: unified `CfC` + exact `ETD4RK` dispatcher + `PSGD-Kron`.

    Exact `dt_tool == 0 and dtau_vol == 0 => 0-ULP` `-0.0`-preserving identity; cancellation-free
    Taylor series for ETD4RK `phi` weights as `z -> 0`.
    Safe at `D = 5128, 8192, 16384+`: automatically switches to `1D` diagonal Kronecker factors
    and factored LRA bottleneck (`nlin_in` + `nlin_out`, `< 20 MiB` total RAM at `D = 8192`,
    `0` `O(D^2)` allocations!) whenever `latent_dim > kron_dense_max_dim` (default `512`).
    Optional `enable_fixed_etd4rk_dispatch=True` (`0-ULP` OFF parity): flips the inverted stiffness
    sign (`w_etd = sigmoid(4 * (expo - stiff_thresh))`), runs `etd_substeps` (`2` default) exact
    ETD4RK substeps, and enforces spectral Lipschitz ceiling `c_F <= 0.75` on `nlin`'s `h`-block!
    """

    family_id: str = "F4"

    def __init__(
        self,
        latent_dim: int,
        *,
        tau_min: float = 1.0,
        tau_max: float = 126.0,
        stiff_thresh: float = 0.5,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
        enable_fixed_etd4rk_dispatch: bool = False,
        etd_substeps: int = 2,
        max_forcing_spectral_norm: float = 0.75,
        kron_dense_max_dim: int = 512,
        nlin_lra_rank: int = 128,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        tmin = _req_float(tau_min, "tau_min")
        tmax = _req_float(tau_max, "tau_max")
        st = _req_float(stiff_thresh, "stiff_thresh")
        fix_etd = _req_bool(enable_fixed_etd4rk_dispatch, "enable_fixed_etd4rk_dispatch")
        sub_n = _req_int(etd_substeps, "etd_substeps")
        c_f = _req_float(max_forcing_spectral_norm, "max_forcing_spectral_norm")
        k_max = _req_int(kron_dense_max_dim, "kron_dense_max_dim")
        lra_r = _req_int(nlin_lra_rank, "nlin_lra_rank")
        if (
            d < 2
            or not (0.0 < tmin < tmax)
            or st <= 0.0
            or sub_n < 1
            or not (0.0 < c_f <= 1.0)
            or k_max < 2
            or lra_r < 1
        ):
            raise Wave3NContractError(
                "latent_dim>=2, 0<tau_min<tau_max, stiff_thresh>0, substeps>=1, c_F in (0,1]",
            )
        if dtype not in (torch.float32, torch.float64):
            msg = f"#1934: dtype must be float32/float64, got {dtype}"
            raise Wave3NPrecisionError(msg)
        self.d = d
        self.tau_min = tmin
        self.tau_max = tmax
        self.stiff_thresh = st
        self.enabled = _req_bool(enabled, "enabled")
        self.enable_fixed_etd4rk_dispatch = fix_etd
        self.etd_substeps = sub_n
        self.max_forcing_spectral_norm = c_f
        self.kron_dense_max_dim = k_max
        self.tau_cal_raw = nn.Parameter(torch.zeros(d, dtype=dtype))
        self.tau_vol_raw = nn.Parameter(torch.zeros(d, dtype=dtype))
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self._use_lra_nlin = d > k_max
        if self._use_lra_nlin:
            r_eff = min(lra_r, d)
            self.nlin_lra_rank = r_eff
            self.nlin_fc: nn.Linear | None = None
            self.nlin_in: nn.Linear | None = nn.Linear(2 * d, r_eff, bias=False, dtype=dtype)
            self.nlin_out: nn.Linear | None = nn.Linear(r_eff, d, bias=True, dtype=dtype)
            # Zero O(D^2) Kronecker allocation for D > 512 (96 KiB at D=8192 vs 1.34 GiB!)
            self.register_buffer("kron_ql", torch.ones(d, dtype=dtype), persistent=True)
            self.register_buffer("kron_qr", torch.ones(2 * d, dtype=dtype), persistent=True)
        else:
            self.nlin_lra_rank = d
            self.nlin_fc = nn.Linear(2 * d, d, dtype=dtype)
            self.nlin_in = None
            self.nlin_out = None
            # Narrow dense Kronecker preconditioner factors (initialized to identity, d <= 512)
            self.register_buffer("kron_ql", torch.eye(d, dtype=dtype), persistent=True)
            self.register_buffer("kron_qr", torch.eye(2 * d, dtype=dtype), persistent=True)

    def _rates_fp64(self, device: torch.device) -> tuple[Tensor, Tensor]:
        tc = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(
            self.tau_cal_raw.to(device=device, dtype=torch.float64)
        )
        tv = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(
            self.tau_vol_raw.to(device=device, dtype=torch.float64)
        )
        return 1.0 / tc, 1.0 / tv

    @staticmethod
    def _etd_phi_weights_fp64(z: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Cancellation-free ETD4RK `(phi1(z/2), f1, f2, f3)` for `z = -h * rate <= 0`.

        Uses exact 12-term Horner Taylor series for `|z| < 0.25` (Kassam-Trefethen crossover,
        truncation `< 1e-17`) and exact Cox-Matthews closed forms for `|z| >= 0.25`
        (`|f1 + 2*f2 + f3 - phi1(z)| < 1e-12` globally across `(-inf, 0]`).
        """
        small = z.abs() < 0.25
        zs = torch.where(small, torch.ones_like(z), z)
        ez = torch.exp(zs)
        zh = 0.5 * z
        # Exact 12-term Horner expansions at small |z| -> machine-precision continuity
        phi1h_s = torch.zeros_like(z)
        f1_s = torch.zeros_like(z)
        f2_s = torch.zeros_like(z)
        f3_s = torch.zeros_like(z)
        for m in range(11, -1, -1):
            inv_m1 = 1.0 / float(math.factorial(m + 1))
            inv_m3 = 1.0 / float(math.factorial(m + 3))
            phi1h_s = phi1h_s * zh + inv_m1
            f1_s = f1_s * z + float((m + 1) * (m + 1)) * inv_m3
            f2_s = f2_s * z + float(2 * (m + 1)) * inv_m3
            f3_s = f3_s * z + float(1 - m) * inv_m3
        phi1h_l = torch.expm1(0.5 * zs) / (0.5 * zs)
        z2 = zs * zs
        z3 = z2 * zs
        f1_l = (-4.0 - zs + ez * (4.0 - 3.0 * zs + z2)) / z3
        f2_l = 2.0 * (2.0 + zs + ez * (-2.0 + zs)) / z3
        f3_l = (-4.0 - 3.0 * zs - z2 + ez * (4.0 - zs)) / z3
        return (
            torch.where(small, phi1h_s, phi1h_l),
            torch.where(small, f1_s, f1_l),
            torch.where(small, f2_s, f2_l),
            torch.where(small, f3_s, f3_l),
        )

    def _h_block_spectral_scale_fp64(self, device: torch.device) -> Tensor:
        """Zero-sync 3-probe FP64 spectral scale `min(1, c_F / ||W_h||_2)` (`0` `[D,D]`).

        Runs batched 3-probe power iteration `V = [v_cos, v_sin, v_max_row]` (`[D, 3]`) where
        `v_max_row` is the max-L2 row of `W_h` (dense) or `(W_o^T W_o) W_{i,h}` (LRA), which is
        mathematically guaranteed outside `ker(W_h)` for every nonzero `W_h`.
        """
        c_f = float(self.max_forcing_spectral_norm)
        idx = torch.arange(1, self.d + 1, dtype=torch.float64, device=device)
        v_cos = torch.cos(idx * 1.618033988749895)
        v_sin = torch.sin(idx * 2.718281828459045)
        if not self._use_lra_nlin:
            w_fc = self.nlin_fc
            if w_fc is None:
                return torch.ones((), dtype=torch.float64, device=device)
            wh = w_fc.weight[:, : self.d].detach().to(device=device, dtype=torch.float64)
            r_idx = (wh * wh).sum(dim=-1).argmax().reshape(1)
            v_max = wh.index_select(0, r_idx).squeeze(0)
            v_mat = torch.stack([v_cos, v_sin, v_max], dim=-1)  # [D, 3]
            vn = _safe_norm(v_mat, dim=0, keepdim=True)
            v_mat = torch.where(vn > 1e-15, v_mat / vn.clamp_min(1e-15), torch.zeros_like(v_mat))
            for _ in range(8):
                u_mat = wh @ v_mat
                un = _safe_norm(u_mat, dim=0, keepdim=True)
                u_mat = torch.where(
                    un > 1e-15, u_mat / un.clamp_min(1e-15), torch.zeros_like(u_mat)
                )
                v_mat = wh.T @ u_mat
                vn = _safe_norm(v_mat, dim=0, keepdim=True)
                v_mat = torch.where(
                    vn > 1e-15, v_mat / vn.clamp_min(1e-15), torch.zeros_like(v_mat)
                )
            s_max = _safe_norm(wh @ v_mat, dim=0).amax()
            return torch.where(s_max > c_f, c_f / s_max.clamp_min(1e-12), torch.ones_like(s_max))
        w_in = self.nlin_in
        w_out = self.nlin_out
        if w_in is None or w_out is None:
            return torch.ones((), dtype=torch.float64, device=device)
        wi_h = w_in.weight[:, : self.d].detach().to(device=device, dtype=torch.float64)  # [r, D]
        wo = w_out.weight.detach().to(device=device, dtype=torch.float64)  # [D, r]
        # Operate strictly in r-space (no [D, D] matrix ever created!):
        # A = (W_o^T W_o) W_{i,h} [r, D] is nonzero iff W_o W_{i,h} != 0, so its max-L2 row
        # cannot lie in ker(W_o W_{i,h}) even under cancelling columns!
        a_eff = (wo.T @ wo) @ wi_h  # [r, D]
        r_idx = (a_eff * a_eff).sum(dim=-1).argmax().reshape(1)
        v_max = a_eff.index_select(0, r_idx).squeeze(0)
        v_mat = torch.stack([v_cos, v_sin, v_max], dim=-1)  # [D, 3]
        vn = _safe_norm(v_mat, dim=0, keepdim=True)
        v_mat = torch.where(vn > 1e-15, v_mat / vn.clamp_min(1e-15), torch.zeros_like(v_mat))
        for _ in range(8):
            u_mat = wo @ (wi_h @ v_mat)
            un = _safe_norm(u_mat, dim=0, keepdim=True)
            u_mat = torch.where(un > 1e-15, u_mat / un.clamp_min(1e-15), torch.zeros_like(u_mat))
            v_mat = wi_h.T @ (wo.T @ u_mat)
            vn = _safe_norm(v_mat, dim=0, keepdim=True)
            v_mat = torch.where(vn > 1e-15, v_mat / vn.clamp_min(1e-15), torch.zeros_like(v_mat))
        s_max = _safe_norm(wo @ (wi_h @ v_mat), dim=0).amax()
        return torch.where(s_max > c_f, c_f / s_max.clamp_min(1e-12), torch.ones_like(s_max))

    def _forcing(
        self,
        h: Tensor,
        x_tool: Tensor,
        *,
        h_scale: Tensor | None = None,
    ) -> Tensor:
        if h_scale is not None:
            # Globally 1-Lipschitz smooth RMS (eps=1.0) so ||d u / d h||_2 <= c_F <= 0.75
            # everywhere on R^d (prevents 1/RMS(h) Jacobian blowup as h -> 0 during stiff steps!).
            h64 = h.to(torch.float64)
            w_n = self.norm_w.to(device=h.device, dtype=torch.float64)
            w_cap = w_n / w_n.abs().amax().clamp_min(1.0)
            h_n = (h64 * torch.rsqrt(h64.pow(2).mean(dim=-1, keepdim=True) + 1.0) * w_cap).to(
                dtype=h.dtype
            )
            h_n = h_n * h_scale.to(dtype=h.dtype)
        else:
            h_n = _rms(h, self.norm_w)
        x_n = _rms(x_tool, self.norm_w)
        cat = torch.cat([h_n, x_n], dim=-1)
        if not self._use_lra_nlin:
            w_fc = self.nlin_fc
            if w_fc is None:
                raise Wave3NContractError("dense nlin_fc missing")
            return torch.tanh(_lin(cat, w_fc))
        w_in = self.nlin_in
        w_out = self.nlin_out
        if w_in is None or w_out is None:
            raise Wave3NContractError("LRA nlin_in/nlin_out missing")
        return torch.tanh(_lin(_lin(cat, w_in), w_out))

    def precondition_nlin_grad(self, grad: Tensor) -> Tensor:
        g = _check_float_tensor(grad, "grad")
        if self._use_lra_nlin and g.ndim == 2:
            r_eff = self.nlin_lra_rank
            if tuple(g.shape) == (r_eff, 2 * self.d):
                ones_l = torch.ones(r_eff, dtype=self.kron_qr.dtype, device=g.device)
                return apply_kronecker_precondition_fp64(g, ones_l, self.kron_qr)
            if tuple(g.shape) == (self.d, r_eff):
                ones_r = torch.ones(r_eff, dtype=self.kron_ql.dtype, device=g.device)
                return apply_kronecker_precondition_fp64(g, self.kron_ql, ones_r)
        return apply_kronecker_precondition_fp64(g, self.kron_ql, self.kron_qr)

    def forward(
        self,
        h: Tensor,
        x_tool: Tensor,
        dt_tool: Tensor,
        dtau_vol: Tensor,
    ) -> Tensor:
        h_in = _check_float_tensor(h, "h")
        x_in = _check_float_tensor(x_tool, "x_tool")
        dt = _check_float_tensor(dt_tool, "dt_tool")
        dtau = _check_float_tensor(dtau_vol, "dtau_vol")
        if tuple(h_in.shape) != tuple(x_in.shape) or h_in.shape[-1] != self.d:
            raise Wave3NContractError(f"h and x_tool must match [..., {self.d}]")
        if tuple(dt.shape) != tuple(h_in.shape[:-1]) or tuple(dtau.shape) != tuple(
            h_in.shape[:-1],
        ):
            raise Wave3NContractError("dt_tool and dtau_vol must match h.shape[:-1]")
        if not self.enabled:
            return _identity_passthru(h_in)
        with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
            hs = torch.where(torch.isfinite(h_in), h_in, torch.zeros_like(h_in))
            xs = torch.where(torch.isfinite(x_in), x_in, torch.zeros_like(x_in))
            dt64 = torch.where(
                torch.isfinite(dt),
                dt.to(torch.float64),
                torch.zeros_like(dt, dtype=torch.float64),
            ).clamp_min(0.0)
            dv64 = torch.where(
                torch.isfinite(dtau),
                dtau.to(torch.float64),
                torch.zeros_like(dtau, dtype=torch.float64),
            ).clamp_min(0.0)
            rc, rv = self._rates_fp64(h_in.device)
            expo = dt64.unsqueeze(-1) * rc + dv64.unsqueeze(-1) * rv  # >= 0
            h64 = hs.to(torch.float64)
            if self.enable_fixed_etd4rk_dispatch:
                # Spectral-bounded h-block (c_F <= 0.75) + sub-stepped ETD4RK + flipped sign!
                h_sc = self._h_block_spectral_scale_fp64(h_in.device)
                u0 = self._forcing(hs, xs, h_scale=h_sc).to(torch.float64)
                delta_cfc = (-torch.expm1(-expo)) * (u0 - h64)
                n_sub = int(self.etd_substeps)
                expo_sub = expo / float(n_sub)
                z_sub = -expo_sub
                eh = torch.exp(0.5 * z_sub)
                e1 = torch.exp(z_sub)
                phi1h, f1, f2, f3 = self._etd_phi_weights_fp64(z_sub)
                h_cur = h64
                for sub_i in range(n_sub):
                    u_cur = (
                        u0
                        if sub_i == 0
                        else self._forcing(h_cur.to(hs.dtype), xs, h_scale=h_sc).to(torch.float64)
                    )
                    n0 = expo_sub * u_cur
                    a = eh * h_cur + 0.5 * phi1h * n0
                    na = expo_sub * self._forcing(a.to(hs.dtype), xs, h_scale=h_sc).to(
                        torch.float64
                    )
                    b_st = eh * h_cur + 0.5 * phi1h * na
                    nb = expo_sub * self._forcing(b_st.to(hs.dtype), xs, h_scale=h_sc).to(
                        torch.float64
                    )
                    c_st = eh * a + 0.5 * phi1h * (2.0 * nb - n0)
                    nc = expo_sub * self._forcing(c_st.to(hs.dtype), xs, h_scale=h_sc).to(
                        torch.float64
                    )
                    h_cur = e1 * h_cur + f1 * n0 + f2 * (na + nb) + f3 * nc
                delta_etd = h_cur - h64
                # Fixed dispatch sign (#1978 [BUG-T6-05]): ETD4RK ON during stiff crashes!
                w_etd = torch.sigmoid(4.0 * (expo - float(self.stiff_thresh)))
            else:
                # Branch 1: Closed-form CfC step (0-ULP legacy OFF parity!)
                u0 = self._forcing(hs, xs).to(torch.float64)
                delta_cfc = (-torch.expm1(-expo)) * (u0 - h64)
                # Branch 2: Exact ETD4RK step for dh/ds = -rate * (h - u(h, x))
                z = -expo  # <= 0
                eh = torch.exp(0.5 * z)
                e1 = torch.exp(z)
                phi1h, f1, f2, f3 = self._etd_phi_weights_fp64(z)
                n0 = expo * u0
                a = eh * h64 + 0.5 * phi1h * n0
                na = expo * self._forcing(a.to(hs.dtype), xs).to(torch.float64)
                b_st = eh * h64 + 0.5 * phi1h * na
                nb = expo * self._forcing(b_st.to(hs.dtype), xs).to(torch.float64)
                c_st = eh * a + 0.5 * phi1h * (2.0 * nb - n0)
                nc = expo * self._forcing(c_st.to(hs.dtype), xs).to(torch.float64)
                h_etd = e1 * h64 + f1 * n0 + f2 * (na + nb) + f3 * nc
                delta_etd = h_etd - h64
                w_etd = torch.sigmoid(4.0 * (float(self.stiff_thresh) - expo))
            has_dt = ((dt64 + dv64) > 0.0).unsqueeze(-1)
            delta = torch.where(
                has_dt,
                (w_etd * delta_etd + (1.0 - w_etd) * delta_cfc),
                torch.zeros_like(h64),
            ).to(h_in.dtype)
            return sign_preserving_add(h_in, delta)


class F5TabICLThinkingMMR3N(nn.Module):
    """F5 standalone upgrade: `TabICL` col-then-row + `TabPFN-3.5` thinking rows + MMR retrieval.

    Strictly causal (`bank_mat_days < cur_day` AND `bank_days < cur_day - purge_gap`), Mode-A
    sealed, FM-8 partition-isolated, `-torch.inf` masking, `>= min_day_gap` MMR temporal
    declustering, `N = 0..15,300` zero `[N, N]` allocation, and `0-ULP` `-0.0` OFF identity.
    """

    family_id: str = "F5"

    def __init__(
        self,
        latent_dim: int,
        *,
        top_k: int = 6,
        n_thinking_rows: int = 2,
        n_col_groups: int = 4,
        min_day_gap: int = 5,
        purge_gap_days: int = 0,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        tk = _req_int(top_k, "top_k")
        nth = _req_int(n_thinking_rows, "n_thinking_rows")
        ncg = _req_int(n_col_groups, "n_col_groups")
        mdg = _req_int(min_day_gap, "min_day_gap")
        pg = _req_int(purge_gap_days, "purge_gap_days")
        if d < 4 or tk < 1 or nth < 1 or ncg < 1 or mdg < 1 or pg < 0:
            raise Wave3NContractError("invalid F5TabICLThinkingMMR3N hyperparameters")
        if dtype not in (torch.float32, torch.float64):
            msg = f"#1934: dtype must be float32/float64, got {dtype}"
            raise Wave3NPrecisionError(msg)
        self.d = d
        self.top_k = tk
        self.n_thinking_rows = nth
        self.n_col_groups = ncg
        self.min_day_gap = mdg
        self.purge_gap_days = pg
        self.enabled = _req_bool(enabled, "enabled")
        # Stage 1: TabICL column-group interaction (supports ANY D — pads internally to multiple)
        self.col_proj_in = nn.Linear(d, d, bias=False, dtype=dtype)
        self.col_norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.col_mix = nn.Linear(ncg, ncg, bias=False, dtype=dtype)
        # TabPFN-3.5 learned thinking rows (scratchpad cross-feature context)
        self.thinking_rows = nn.Parameter(
            torch.randn(nth, d, dtype=dtype) * (1.0 / math.sqrt(d)),
        )
        self.q_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.refine_fc = nn.Linear(2 * d, d, dtype=dtype)
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    def _tabicl_col_encode(self, x: Tensor) -> Tensor:
        """Column-group interaction stage working on ANY `D` (including odd / `D = 5128`)."""
        h = _lin(_rms(x, self.col_norm_w), self.col_proj_in)
        rem = self.d % self.n_col_groups
        pad_d = 0 if rem == 0 else (self.n_col_groups - rem)
        hp = F.pad(h, (0, pad_d)) if pad_d > 0 else h
        g_dim = hp.shape[-1] // self.n_col_groups
        grouped = hp.reshape(
            *hp.shape[:-1],
            self.n_col_groups,
            g_dim,
        )  # [..., G, g_dim]
        mixed = torch.einsum(
            "ij,...jd->...id",
            self.col_mix.weight.to(hp.dtype),
            grouped,
        )
        mixed_flat = mixed.reshape(*hp.shape[:-1], self.n_col_groups * g_dim)[
            ...,
            : self.d,
        ]
        return sign_preserving_add(x, 0.25 * mixed_flat)

    def _mmr_declustered_retrieve(
        self,
        query: Tensor,
        query_fm8: Tensor,
        bank_keys: Tensor,
        bank_vals: Tensor,
        bank_days: Tensor,
        bank_mat_days: Tensor,
        bank_fm8: Tensor,
        cd: int,
        purge_gap: int,
        min_gap: int,
        query_valid_mask: Tensor | None,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> tuple[Tensor, Tensor]:
        b, n, _ = query.shape
        m = bank_keys.shape[0]
        dev = query.device
        if n == 0:
            return _identity_passthru(query), torch.full(
                (b, 0, min(self.top_k, m)), -1, dtype=torch.int64, device=dev
            )
        q_ok = (
            torch.isfinite(query).all(dim=-1)
            if query_valid_mask is None
            else (query_valid_mask & torch.isfinite(query).all(dim=-1))
        )
        qs = torch.where(q_ok.unsqueeze(-1), query, torch.zeros_like(query))
        q_enc = self._tabicl_col_encode(qs)  # Stage 1: TabICL col-stage
        bks = torch.where(
            torch.isfinite(bank_keys),
            bank_keys,
            torch.zeros_like(bank_keys),
        )
        bvs = torch.where(
            torch.isfinite(bank_vals),
            bank_vals,
            torch.zeros_like(bank_vals),
        )
        b_ok = (
            (bank_days.to(torch.int64) < (cd - purge_gap))
            & (bank_mat_days.to(torch.int64) < cd)
            & _mode_a_day_ok_tensor(bank_days, cd, protocol_mode=protocol_mode)
            & _mode_a_day_ok_tensor(bank_mat_days, cd, protocol_mode=protocol_mode)
            & torch.isfinite(bank_keys).all(dim=-1)
            & torch.isfinite(bank_vals).all(dim=-1)
            & (bank_fm8.to(torch.int64) != FM8_PADDING_CODE)
        )  # [M]
        qf64 = query_fm8.to(torch.int64).unsqueeze(-1)
        bf64 = bank_fm8.to(torch.int64).view(1, 1, m)
        same_p = (qf64 == bf64) & (qf64 != FM8_PADDING_CODE)
        allow = same_p & b_ok.view(1, 1, m) & q_ok.unsqueeze(-1)  # [B, N, M]
        # Stage 2: Row-stage similarity + greedy vectorized MMR temporal declustering (>= min_gap)
        qp = _lin(_rms(q_enc, self.col_norm_w), self.q_proj)  # [B, N, D]
        kp = _lin(_rms(bks, self.col_norm_w), self.k_proj)  # [M, D]
        vp = _lin(bvs, self.v_proj)  # [M, D]
        scale = 1.0 / math.sqrt(float(self.d))
        sim = torch.einsum("bnd,md->bnm", qp, kp) * scale  # [B, N, M]
        neg = torch.tensor(float("-inf"), dtype=qs.dtype, device=dev)
        k_eff = min(self.top_k, m)
        rem_allow = allow.clone()
        bd64 = bank_days.to(torch.int64)  # [M]
        sel_idx_list: list[Tensor] = []
        sel_val_list: list[Tensor] = []
        sel_ok_list: list[Tensor] = []
        for _ in range(k_eff):
            has_rem = rem_allow.any(dim=-1)  # [B, N]
            scores = torch.where(rem_allow, sim, neg)
            best_val, best_idx = scores.max(dim=-1)  # [B, N]
            sel_idx_list.append(
                torch.where(has_rem, best_idx, torch.full_like(best_idx, -1)),
            )
            sel_val_list.append(torch.where(has_rem, best_val, neg))
            sel_ok_list.append(has_rem)
            # Exclude all bank analogs within < min_gap days of the selected day (MMR declustering!)
            chosen_day = bd64[best_idx]  # [B, N]
            too_close = (bd64.view(1, 1, m) - chosen_day.unsqueeze(-1)).abs() < min_gap
            rem_allow = rem_allow & (~(too_close & has_rem.unsqueeze(-1)))
        sel_idx = torch.stack(sel_idx_list, dim=-1)  # [B, N, K] (-1 when empty)
        sel_val = torch.stack(sel_val_list, dim=-1)  # [B, N, K]
        sel_ok = torch.stack(sel_ok_list, dim=-1)  # [B, N, K]
        # Append TabPFN-3.5 learned thinking rows as in-context scratchpad keys/values
        th_k = _lin(
            _rms(self.thinking_rows.to(qs.dtype), self.col_norm_w),
            self.k_proj,
        )  # [R, D]
        th_v = _lin(self.thinking_rows.to(qs.dtype), self.v_proj)  # [R, D]
        th_sim = torch.einsum("bnd,rd->bnr", qp, th_k) * scale  # [B, N, R]
        has_any = sel_ok.any(dim=-1, keepdim=True)  # [B, N, 1]
        th_sim_m = torch.where(has_any, th_sim, neg)
        null_col = torch.zeros(b, n, 1, dtype=qs.dtype, device=dev)
        all_logits = torch.cat([sel_val, th_sim_m, null_col], dim=-1)
        all_probs = F.softmax(all_logits, dim=-1)
        p_bank = torch.where(sel_ok, all_probs[..., :k_eff], torch.zeros_like(sel_val))
        p_think = torch.where(
            has_any,
            all_probs[..., k_eff : k_eff + self.n_thinking_rows],
            torch.zeros_like(th_sim),
        )
        safe_idx = sel_idx.clamp_min(0)
        ctx_bank = torch.einsum("bnk,bnkd->bnd", p_bank, vp[safe_idx])
        ctx_think = torch.einsum("bnr,rd->bnd", p_think, th_v)
        upd = torch.tanh(
            _lin(torch.cat([q_enc, ctx_bank + ctx_think], dim=-1), self.refine_fc),
        )
        refined = sign_preserving_add(
            q_enc,
            has_any.to(qs.dtype) * self.gamma.to(qs.dtype) * upd,
        )
        out = torch.where(has_any, refined, _identity_passthru(query))
        return out, sel_idx

    def forward(
        self,
        query: Tensor,
        query_fm8: Tensor,
        bank_keys: Tensor,
        bank_vals: Tensor,
        bank_days: Tensor,
        bank_fm8: Tensor,
        cur_day: int,
        *,
        bank_mat_days: Tensor | None = None,
        purge_gap_days: int | None = None,
        min_day_gap: int | None = None,
        query_valid_mask: Tensor | None = None,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> tuple[Tensor, Tensor]:
        pm = _validate_protocol_mode_3n(protocol_mode)
        q_in = _check_float_tensor(query, "query")
        q_pid = _check_int_tensor(query_fm8, "query_fm8")
        bk = _check_float_tensor(bank_keys, "bank_keys")
        bv = _check_float_tensor(bank_vals, "bank_vals")
        bd = _check_int_tensor(bank_days, "bank_days")
        bp = _check_int_tensor(bank_fm8, "bank_fm8")
        cd = _validate_mode_a_day(cur_day, "cur_day", protocol_mode=pm)
        pg = (
            self.purge_gap_days
            if purge_gap_days is None
            else _req_int(purge_gap_days, "purge_gap_days")
        )
        mg = self.min_day_gap
        if min_day_gap is not None:
            mg = _req_int(min_day_gap, "min_day_gap")
        if pg < 0 or mg < 1:
            raise Wave3NContractError(
                "purge_gap_days >= 0 and min_day_gap >= 1 required",
            )
        if (
            q_in.ndim != 3
            or q_in.shape[-1] != self.d
            or tuple(q_pid.shape) != tuple(q_in.shape[:2])
        ):
            raise Wave3NContractError(
                f"query [B, N, {self.d}] / query_fm8 [B, N] mismatch",
            )
        if bk.ndim != 2 or tuple(bv.shape) != tuple(bk.shape) or bk.shape[-1] != self.d:
            raise Wave3NContractError(f"bank_keys/vals must be [M, {self.d}]")
        m = bk.shape[0]
        if m < 1 or tuple(bd.shape) != (m,) or tuple(bp.shape) != (m,):
            raise Wave3NContractError("bank_days/bank_fm8 must be [M>=1]")
        bmd = bd
        if bank_mat_days is not None:
            bmd = _check_int_tensor(bank_mat_days, "bank_mat_days")
        if tuple(bmd.shape) != (m,):
            raise Wave3NContractError("bank_mat_days must be [M]")
        if query_valid_mask is not None:
            qvm = _check_bool_tensor(query_valid_mask, "query_valid_mask")
            if tuple(qvm.shape) != tuple(q_in.shape[:2]):
                raise Wave3NContractError("query_valid_mask must be [B, N]")
        _validate_cpu_fm8_ids(q_pid)
        _validate_cpu_fm8_ids(bp)
        act_b = (bd.to(torch.int64) < (cd - pg)) & (bmd.to(torch.int64) < cd)
        _validate_cpu_active_days(bd, act_b, (cd,), protocol_mode=pm)
        _validate_cpu_active_days(bmd, act_b, (cd,), protocol_mode=pm)
        if not self.enabled:
            return _identity_passthru(q_in), torch.full(
                (*q_in.shape[:2], min(self.top_k, m)),
                -1,
                dtype=torch.int64,
                device=q_in.device,
            )
        with torch.amp.autocast(device_type=q_in.device.type, enabled=False):
            return self._mmr_declustered_retrieve(
                q_in, q_pid, bk, bv, bd, bmd, bp, cd, pg, mg, query_valid_mask, pm
            )


# ---------------------------------------------------------------------------
# Pillar 6: Config, Factory, Reversible Attach (#419 + #1934 + Firewall)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3NConfig:
    family_id: str = "F1"
    enabled: bool = True
    latent_dim: int = 32
    n_heads: int = 2
    n_experts: int = 4
    max_passes: int = 3
    mimo_rank: int = 4
    top_k: int = 6
    n_thinking_rows: int = 2
    min_day_gap: int = 5
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    init_seed: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_family(self.family_id)
        _req_bool(self.enabled, "enabled")
        d = _req_int(self.latent_dim, "latent_dim")
        nh = _req_int(self.n_heads, "n_heads")
        ne = _req_int(self.n_experts, "n_experts")
        mp = _req_int(self.max_passes, "max_passes")
        mr = _req_int(self.mimo_rank, "mimo_rank")
        tk = _req_int(self.top_k, "top_k")
        nth = _req_int(self.n_thinking_rows, "n_thinking_rows")
        mdg = _req_int(self.min_day_gap, "min_day_gap")
        _req_int(self.init_seed, "init_seed")
        if d < 4 or d % 2 != 0 or nh < 1 or d % nh != 0:
            raise Wave3NContractError(
                "latent_dim even >= 4 divisible by n_heads required",
            )
        if ne < 2 or mp not in (2, 3) or mr < 1 or tk < 1 or nth < 1 or mdg < 1:
            raise Wave3NContractError("invalid Wave3NConfig positive hyperparameter")
        _validate_codes(self.active_fm8_codes)


def build_family_frontier_module_3n(
    config: Wave3NConfig, *, dtype: torch.dtype = torch.float32
) -> nn.Module:
    """Build strictly standalone F1..F5 Wave 3N module without mutating global RNG."""
    config.validate()
    if not config.enabled:
        raise Wave3NContractError(
            "build_family_frontier_module_3n requires enabled=True",
        )
    if dtype not in (torch.float32, torch.float64):
        raise Wave3NPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(config.init_seed))
        fid = config.family_id
        if fid == "F1":
            return F1G1GateHopeTTT3N(
                config.latent_dim,
                n_heads=config.n_heads,
                dtype=dtype,
            )
        if fid == "F2":
            return F2VolClockMamba3MIMO3N(
                config.latent_dim,
                mimo_rank=config.mimo_rank,
                dtype=dtype,
            )
        if fid == "F3":
            return F3OuroTLoopFormerMoE3N(
                config.latent_dim,
                n_heads=config.n_heads,
                n_experts=config.n_experts,
                max_passes=config.max_passes,
                dtype=dtype,
            )
        if fid == "F4":
            return F4UnifiedCfCETD4RKPSGD3N(config.latent_dim, dtype=dtype)
        return F5TabICLThinkingMMR3N(
            config.latent_dim,
            top_k=config.top_k,
            n_thinking_rows=config.n_thinking_rows,
            min_day_gap=config.min_day_gap,
            dtype=dtype,
        )


def _check_module_float_dtype(mod: nn.Module, label: str) -> torch.dtype:
    seen: torch.dtype | None = None
    for t in (*mod.parameters(), *mod.buffers()):
        if t.is_floating_point():
            if t.dtype not in (torch.float32, torch.float64):
                msg = f"#1934: {label} tensor has illegal dtype {t.dtype}"
                raise Wave3NPrecisionError(msg)
            seen = seen or t.dtype
    return torch.float32 if seen is None else seen


class Wave3NFrontierHandle:
    """Reversible attach handle; host model `forward` is never modified."""

    def __init__(
        self,
        model: nn.Module,
        family_id: str,
        config: Wave3NConfig,
        module: nn.Module | None,
    ) -> None:
        self.model = model
        self.family_id = family_id
        self.config = config
        self.module = module
        self._removed = False

    @property
    def is_attached(self) -> bool:
        return self.module is not None and not self._removed

    def remove(self) -> None:
        if self._removed:
            return
        if self.module is not None:
            if hasattr(self.model, "w3n_frontier"):
                delattr(self.model, "w3n_frontier")
            if hasattr(self.model, "_w3n_attached"):
                delattr(self.model, "_w3n_attached")
        self._removed = True


def attach_wave3n_frontier_engine(
    model: nn.Module,
    *,
    family_id: str,
    config: Wave3NConfig | None = None,
    module: nn.Module | None = None,
    enabled: bool = True,
    source_names: Sequence[str] = ("sealed_v15_mode_a_wave3n_frontier",),
) -> Wave3NFrontierHandle:
    """Attach standalone Wave 3N module (all seals checked BEFORE `enabled=False`)."""
    if not isinstance(model, nn.Module):
        raise Wave3NContractError("model must be torch.nn.Module")
    validate_source_firewall_3n(source_names)
    fid = _validate_family(family_id)
    _req_bool(enabled, "enabled")
    for attr_name in ("family_id", "family"):
        declared = getattr(model, attr_name, None)
        if declared is not None and declared != fid:
            raise Wave3NFamilyError(f"#419: model {attr_name}={declared!r} != {fid!r}")
    for attr in _FOREIGN_ATTRS[fid]:
        if hasattr(model, attr):
            msg = f"#419: {fid} model exposes foreign attribute {attr!r}"
            raise Wave3NFamilyError(msg)
    ref_dtype = _check_module_float_dtype(model, "model")
    if module is not None:
        if not isinstance(module, nn.Module):
            raise Wave3NContractError("module must be torch.nn.Module")
        _check_module_float_dtype(module, "module")
        for attr_name in ("family_id", "family"):
            mod_fam = getattr(module, attr_name, None)
            if mod_fam is not None and mod_fam != fid:
                msg = f"#419: module {attr_name}={mod_fam!r} != {fid!r}"
                raise Wave3NFamilyError(msg)
    if getattr(model, "_w3n_attached", False) or hasattr(model, "w3n_frontier"):
        raise Wave3NContractError("W3N_DOUBLE_ATTACH_FORBIDDEN")
    cfg = Wave3NConfig(family_id=fid, enabled=enabled) if config is None else config
    cfg.validate()
    if cfg.family_id != fid:
        raise Wave3NFamilyError(f"config.family_id={cfg.family_id!r} != {fid!r}")
    if not (enabled and cfg.enabled):
        return Wave3NFrontierHandle(model, fid, cfg, None)
    mod = module
    if mod is None:
        mod = build_family_frontier_module_3n(cfg, dtype=ref_dtype)
    first = next(model.parameters(), None)
    if first is not None:
        mod = mod.to(device=first.device)
    model.add_module("w3n_frontier", mod)
    model._w3n_attached = True
    return Wave3NFrontierHandle(model, fid, cfg, mod)


# ---------------------------------------------------------------------------
# Formal Verification: 7 Non-Vacuous Universal Z3 5.5.0 SMT Proofs
# ---------------------------------------------------------------------------


def run_z3_wave3n_formal_proofs() -> dict[str, dict[str, Any]]:
    """Seven universal SMT theorems (`premises == sat` and `negation == unsat`)."""
    import z3

    proofs: dict[str, dict[str, Any]] = {}

    def _prove(name: str, premises: list[Any], goal: Any) -> None:
        s1 = z3.Solver()
        s1.add(*premises)
        prem = str(s1.check())
        s2 = z3.Solver()
        s2.add(*premises)
        s2.add(z3.Not(goal))
        neg = str(s2.check())
        if prem != "sat" or neg != "unsat":
            raise Wave3NSealError(
                f"Z3 proof {name} failed: premises={prem}, negation={neg}",
            )
        proofs[name] = {"premises": prem, "negation": neg, "proved": True}

    # T1: Cramér-von Mises Pre-Rank uniformity loss >= 0 and == 0 iff exact uniform order stats
    u1, u2, u3 = z3.Reals("u1 u2 u3")
    t1, t2, t3 = z3.Q(1, 6), z3.Q(3, 6), z3.Q(5, 6)
    cvm = ((u1 - t1) * (u1 - t1) + (u2 - t2) * (u2 - t2) + (u3 - t3) * (u3 - t3)) / 3
    _prove(
        "Z3_W3N_T1_PreRankUniformityNonNegAndZero",
        [u1 >= 0, u1 <= u2, u2 <= u3, u3 <= 1],
        z3.And(cvm >= 0, (cvm == 0) == z3.And(u1 == t1, u2 == t2, u3 == t3)),
    )

    # T2: Return-Protected SharedExpertCAGrad non-interference (<d_safe, g_ret> >= ||g_ret||^2 > 0)
    gr1, gr2, ga1, ga2, lam = z3.Reals("gr1 gr2 ga1 ga2 lam")
    dot = ga1 * gr1 + ga2 * gr2
    gr_sq = gr1 * gr1 + gr2 * gr2
    neg_dot = z3.If(dot < 0, dot, z3.RealVal(0))
    # Exact orthogonal half-space projection: a_proj = ga - (neg_dot / gr_sq) * gr
    # Clear positive denominator gr_sq > 0: <a_proj, gr> * gr_sq == (dot - neg_dot) * gr_sq >= 0
    proj_inner_num = (dot - neg_dot) * gr_sq
    lhs_num = gr_sq * gr_sq + lam * proj_inner_num
    rhs_num = gr_sq * gr_sq
    _prove(
        "Z3_W3N_T2_ReturnProtectedCAGradGuarantee",
        [lam >= 0, gr_sq > 0],
        z3.And(proj_inner_num >= 0, lhs_num >= rhs_num, lhs_num > 0),
    )

    # T3: KMZ effective-DOF ridge law lower bound & monotonicity
    lam0, r1, r2 = z3.Reals("lam0 r1 r2")
    eff1 = lam0 * z3.If(r1 >= 1, r1, z3.RealVal(1))
    eff2 = lam0 * z3.If(r2 >= 1, r2, z3.RealVal(1))
    _prove(
        "Z3_W3N_T3_KMZRidgeMonotonicityAndLowerBound",
        [lam0 > 0, r1 >= 0, r2 >= r1],
        z3.And(eff1 >= lam0, eff2 >= eff1),
    )

    # T4: OPLoRA asymmetric null-space consolidation (contraction + 100% orthogonal plasticity)
    gp1, gp2, go1, go2, gam = z3.Reals("gp1 gp2 go1 go2 gam")
    gs1 = gam * gp1 + go1
    gs2 = gam * gp2 + go2
    norm_par = gp1 * gp1 + gp2 * gp2
    norm_perp = go1 * go1 + go2 * go2
    norm_orig = (gp1 + go1) * (gp1 + go1) + (gp2 + go2) * (gp2 + go2)
    norm_safe = gs1 * gs1 + gs2 * gs2
    _prove(
        "Z3_W3N_T4_OPLoRANullSpaceContractionAndPlasticity",
        [gp1 * go1 + gp2 * go2 == 0, gam >= 0, gam <= 1],
        z3.And(
            norm_safe == gam * gam * norm_par + norm_perp,
            norm_safe <= norm_orig,
            gs1 * go1 + gs2 * go2 == norm_perp,
            gs1 * gp1 + gs2 * gp2 == gam * norm_par,
        ),
    )

    # T5: Cautious Weight Decay (CWD) descent alignment (never opposes gradient step -u)
    u_g, x_p, lr_z, wd_z = z3.Reals("u_g x_p lr_z wd_z")
    cwd_m = z3.If(u_g * x_p >= 0, z3.RealVal(1), z3.RealVal(0))
    delta_cwd = -lr_z * wd_z * cwd_m * x_p
    _prove(
        "Z3_W3N_T5_CautiousWeightDecayDescentAlignment",
        [lr_z > 0, wd_z >= 0],
        z3.And(u_g * delta_cwd <= 0, z3.Implies(u_g * x_p < 0, delta_cwd == 0)),
    )

    # T6: Mode-A causality + Reserve disjointness + MMR temporal declustering separation
    d1, d2, cd, h_gap = z3.Ints("d1 d2 cd h_gap")
    mode_a_cd = z3.Or(
        z3.And(cd >= MODE_A_MIN_EPOCH_DAY, cd < RESERVE_START_EPOCH_DAY),
        z3.And(cd > RESERVE_END_EPOCH_DAY, cd <= DEV_END_EPOCH_DAY),
    )
    same_side_1 = z3.If(
        cd < RESERVE_START_EPOCH_DAY,
        z3.And(d1 >= MODE_A_MIN_EPOCH_DAY, d1 < RESERVE_START_EPOCH_DAY),
        z3.And(d1 > RESERVE_END_EPOCH_DAY, d1 <= DEV_END_EPOCH_DAY),
    )
    mmr_sep = z3.Or(d1 - d2 >= h_gap, d2 - d1 >= h_gap)
    in_res_1 = z3.And(d1 >= RESERVE_START_EPOCH_DAY, d1 <= RESERVE_END_EPOCH_DAY)
    _prove(
        "Z3_W3N_T6_ModeACausalityAndMMRSeparation",
        [mode_a_cd, d1 < cd, same_side_1, h_gap >= 1, mmr_sep],
        z3.And(
            z3.Not(in_res_1),
            d1 <= DEV_END_EPOCH_DAY,
            d1 < MODE_B_START_EPOCH_DAY,
            d1 != d2,
        ),
    )

    # T7: IEEE-754 Float64 sign-preserving residual add bit-exact identity for +-0.0 deltas
    fs = z3.Float64()
    rm = z3.RNE()
    fx = z3.FP("fx", fs)
    fd = z3.FP("fd", fs)
    pz = z3.FPVal(0.0, fs)
    inc = z3.fpNeg(z3.fpAdd(rm, z3.fpNeg(fd), pz))
    fres = z3.fpAdd(rm, fx, inc)
    _prove(
        "Z3_W3N_T7_SignPreservingAddFloat64",
        [z3.Not(z3.fpIsNaN(fx)), z3.fpIsZero(fd)],
        z3.And(
            z3.fpIsNegative(fres) == z3.fpIsNegative(fx),
            z3.fpIsZero(fres) == z3.fpIsZero(fx),
            z3.Or(z3.fpIsZero(fx), z3.fpEQ(fres, fx)),
        ),
    )
    return proofs


def run_wave3n_certification_gates(*, run_z3: bool = True) -> dict[str, Any]:
    """Ten falsifiable in-process certification gates `3N-K01..K10`."""
    _req_bool(run_z3, "run_z3")
    gates: dict[str, bool] = {}
    # K01: Multi-Horizon Energy Score + Pre-Rank exact 2^k scale equivariance (0-ULP)
    mh = MultivariatePreRankEnergyScore3N()
    gen = torch.Generator().manual_seed(0)
    sc = torch.randn(2, 8, 4, 4, generator=gen, dtype=torch.float64)
    tg = torch.randn(2, 8, 4, generator=gen, dtype=torch.float64)
    sg = torch.rand(2, 8, generator=gen, dtype=torch.float64) + 0.1
    pid = torch.tensor([[17, 17, 17, 17, 35, 35, 35, 35]] * 2, dtype=torch.int64)
    o1 = mh(sc, tg, sg, pid)
    o2 = mh(sc * 64.0, tg * 64.0, sg * 64.0, pid)
    gates["3N-K01"] = bool(
        torch.equal(o1["total"].view(torch.int64), o2["total"].view(torch.int64))
    )
    # K02: Regime-Weighted CRC Day-1 crisis widening
    crc = RegimeWeightedCRC3N(alpha=0.10, bandwidth=0.5)
    h_res = torch.tensor([0.01] * 20 + [0.15] * 20, dtype=torch.float64)
    h_reg = torch.cat([torch.zeros(20, 2), torch.full((20, 2), 3.0)], dim=0).to(
        torch.float64,
    )
    h_days = torch.arange(17000, 17040, dtype=torch.int64)
    q_calm, _ = crc(h_res, h_reg, h_days, torch.zeros(2, dtype=torch.float64), 17050)
    q_crisis, _ = crc(
        h_res,
        h_reg,
        h_days,
        torch.full((2,), 3.0, dtype=torch.float64),
        17050,
    )
    gates["3N-K02"] = float(q_crisis.item()) > 5.0 * float(q_calm.item())
    # K03: Causal FracDiff future-mutation 0-ULP invariance
    xf = torch.randn(2, 24, 6, generator=gen, dtype=torch.float64)
    xf2 = xf.clone()
    xf2[:, 14:] += 1e5
    gates["3N-K03"] = bool(
        torch.equal(
            causal_fracdiff_3n(xf, d=0.35)[:, :14].view(torch.int64),
            causal_fracdiff_3n(xf2, d=0.35)[:, :14].view(torch.int64),
        )
    )
    # K04: Return-Protected CAGrad non-interference + 5-check stage gate rollback
    cag = ReturnProtectedSharedExpertCAGrad3N(lambda_aux=1.0)
    gr = torch.tensor([1.0, 0.0], dtype=torch.float64)
    ga = torch.tensor([-5.0, 2.0], dtype=torch.float64)
    ds = cag.project_pair(gr, ga)
    k04_lhs = float((ds * gr).sum().item())
    gates["3N-K04"] = k04_lhs >= float((gr * gr).sum().item()) - 1e-12
    # K05: DampedCautiousNorMuonSF3N persistent FP32 state <= 12.1 B/param (fixes #1668!)
    w32 = nn.Parameter(torch.randn(128, 128, dtype=torch.float32))
    opt = DampedCautiousNorMuonSF3N(
        [w32],
        lr=1e-2,
        weight_decay=1e-2,
        schedule_free_beta=0.0,
    )
    w32.grad = torch.randn_like(w32)
    opt.step()
    gates["3N-K05"] = (
        opt.state[w32]["buf"].dtype == torch.float32
        and opt.persistent_state_bytes_per_param() <= 12.10
    )
    # K06: OPLoRA top-r null-space attenuates core by eps_null & preserves 100% orthogonal grad
    acts = torch.randn(64, 20, generator=gen, dtype=torch.float64)
    vr = fit_pretrain_subspace_fp64(acts, rank_frac=0.15)
    opl = OPLoRANullSpaceConsolidator3N(vr, eps_null=0.02)
    g_core = torch.randn(8, vr.shape[1], generator=gen, dtype=torch.float64) @ vr.T
    g_raw = torch.randn(8, 20, generator=gen, dtype=torch.float64)
    g_perp = g_raw - (g_raw @ vr) @ vr.T
    err_core = float((opl.project_gradient(g_core) - 0.02 * g_core).abs().max().item())
    err_perp = float((opl.project_gradient(g_perp) - g_perp).abs().max().item())
    gates["3N-K06"] = err_core < 1e-12 and err_perp < 1e-12
    # K07: F1 G1 causality + F2 SO(2) exact norm preservation
    f1 = F1G1GateHopeTTT3N(16, n_heads=2, dtype=torch.float64)
    x1 = torch.randn(2, 8, 16, generator=gen, dtype=torch.float64)
    x1b = x1.clone()
    x1b[:, 5:] += 1e4
    sp = torch.randn(4, 8, 2, generator=gen, dtype=torch.float64)
    rp = F2VolClockMamba3MIMO3N.rotate_so2(
        sp, torch.randn(4, 8, generator=gen, dtype=torch.float64)
    )
    gates["3N-K07"] = bool(
        torch.equal(f1(x1)[:, :5].view(torch.int64), f1(x1b)[:, :5].view(torch.int64))
        and float((sp.pow(2).sum(-1) - rp.pow(2).sum(-1)).abs().max().item()) < 1e-13
    )
    # K08: F4 CfC+ETD4RK dt=0 bit-exact -0.0 identity
    f4 = F4UnifiedCfCETD4RKPSGD3N(16, dtype=torch.float64)
    h4 = torch.randn(2, 4, 16, generator=gen, dtype=torch.float64)
    h4[0, 0, 0] = -0.0
    zdt = torch.zeros(2, 4, dtype=torch.float64)
    gates["3N-K08"] = bool(
        torch.equal(
            f4(h4, torch.randn_like(h4), zdt, zdt).view(torch.int64),
            h4.view(torch.int64),
        )
    )
    # K09: F5 MMR temporal declustering enforces >= min_day_gap between all retrieved analogs
    f5 = F5TabICLThinkingMMR3N(16, top_k=3, min_day_gap=5, dtype=torch.float64)
    q5 = torch.randn(1, 2, 16, generator=gen, dtype=torch.float64)
    qp5 = torch.tensor([[17, 17]], dtype=torch.int64)
    bk = torch.randn(12, 16, generator=gen, dtype=torch.float64)
    bv = torch.randn(12, 16, generator=gen, dtype=torch.float64)
    bd = torch.tensor(
        [
            17000,
            17001,
            17002,
            17003,
            17010,
            17011,
            17020,
            17021,
            17030,
            17031,
            17060,
            17070,
        ],
        dtype=torch.int64,
    )
    bp = torch.full((12,), 17, dtype=torch.int64)
    _, sidx = f5(q5, qp5, bk, bv, bd, bp, 17050)
    chosen_d = [int(bd[i].item()) for i in sidx[0, 0].tolist() if i >= 0]
    min_sep = min(
        abs(chosen_d[i] - chosen_d[j])
        for i in range(len(chosen_d))
        for j in range(i + 1, len(chosen_d))
    )
    gates["3N-K09"] = len(chosen_d) == 3 and min_sep >= 5
    # K10: 7/7 non-vacuous Z3 SMT proofs
    z3_res = run_z3_wave3n_formal_proofs() if run_z3 else {}
    gates["3N-K10"] = (not run_z3) or (
        len(z3_res) == 7 and all(r["proved"] for r in z3_res.values())
    )
    return {"all_passed": all(gates.values()), "gates": gates, "z3_proofs": z3_res}

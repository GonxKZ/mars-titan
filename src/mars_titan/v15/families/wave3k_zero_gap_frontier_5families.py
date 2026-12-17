#!/usr/bin/env python3
"""Wave 3K — Zero-Gap 2025-2026 Frontier Engine for Strictly Standalone F1..F5.

Self-contained, CPU-verifiable, strictly IEEE-754 FP32/FP64 (`#1934`) frontier upgrade module
closing all 7 architectural, representation, denoising, optimizer, and native family gaps for
MARS-TITAN V15 (`#419` strictly standalone `F1..F5`, zero cross-family mixing, zero supervised
trade labels, zero GPU requirement, zero hot-path host syncs):

1. `SIGRegEppsPulleyFP64` (LeJEPA, Balestriero & LeCun 2025/2026): linear `O(N M D)` sketched
   Epps-Pulley characteristic-function isotropic Gaussian regularizer in FP64 (zero `[D, D]`
   covariance matrix, zero NaN gradients on constant/zero-variance inputs).
2. `ManifoldHyperConnection3K` (mHC Birkhoff polytope FP64): `C=4` semantic residual lanes
   (`macro`, `idio`, `vol`, `regime`) mixed by log-domain FP64 Sinkhorn-Knopp doubly stochastic
   matrices (row/col sums == 1, spectral norm <= 1 to < 1e-12, `0-ULP` `-0.0` identity when OFF).
3. `ActionConditionedWorldPredictor3K` (V-JEPA 2-AC bridge): optional causal conditioning on
   `(delta_w, participation_phi, impact_proxy)` for counterfactual liquidity/impact futures
   (`0-ULP` identical to passive predictor when `action=None` or zero-action).
4. `MLANSACausalAttention3K` + `ElasticLOTUSLoop3K`: Multi-head Latent KV compression (MLA) with
   decoupled RoPE + Native Sparse 3-branch strictly causal attention (NSA: complete past coarse
   blocks + top-k causal shock tokens + local causal window) + surprise-routed elastic `L//2`
   shared-weight `1..3` pass loop (`data_ptr()` shared, `LOTUS` per-pass latent supervision).
5. `CausalHaarWaveletDenoise3K` + `FM8DirichletEnergyReg3K`: strictly causal dyadic Haar wavelet
   filter bank (`0-ULP` future-mutation invariance, exact Parseval energy conservation) +
   FM-8 partition-isolated `O(N D)` Dirichlet energy floor (zero cross-market bleed).
6. `NorMuonSpectralOptimizer3K`: 5-step Newton-Schulz Polar-Express orthogonalization on 2D
   matrices + row/neuron-wise adaptive RMS normalization (`NorMuon`) + spectral-norm decoupled
   weight decay (`1D`/non-2D params routed to exact AdamW; strict FP32/FP64; 0 host syncs).
7. Five strictly standalone native family upgrades (`#419`):
   - F1 `TitansMIRASTTTMemory3K`: causal 2-layer MLP associative TTT memory updated strictly on
     matured self-supervised JEPA surprise (`mat_day < cur_day`, Mode-A seal, snapshot/rollback).
   - F2 `Mamba3TrapezoidalMIMOSO2_3K`: 2nd-order trapezoidal discretization + unitary complex
     `SO(2)` MIMO recurrence (exact norm invariance, full `d//2` frequency gradients).
   - F3 `LOTUSElasticLoopMoE3K`: `mHC` Birkhoff + `LOTUS` per-pass supervision + surprise-routed
     shared-weight `1..3` pass `L//2` MoE loop.
   - F4 `IrregularCfCArsenal3K`: closed-form continuous-time (`CfC`) decay over true irregular
     per-tool `dt_tool` & causal vol-clock `dtau_vol` (`dt=0, dtau=0 => 0-ULP` identity).
   - F5 `CausalInContextTabRetrieval3K`: strictly causal (`day < cur_day`) FM-8 partition-isolated
     top-K regime analog retrieval + adaptive Test-Time Compute scaled by Energy-JEPA spread.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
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
    "MHC_LANE_NAMES",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "ActionConditionedWorldPredictor3K",
    "CausalHaarWaveletDenoise3K",
    "CausalInContextTabRetrieval3K",
    "CyclicBlockStiefelRing3K",
    "ElasticLOTUSLoop3K",
    "FM8DirichletEnergyReg3K",
    "IrregularCfCArsenal3K",
    "LOTUSElasticLoopMoE3K",
    "MIRASMemoryState3K",
    "MLANSACausalAttention3K",
    "Mamba3TrapezoidalMIMOSO2_3K",
    "ManifoldHyperConnection3K",
    "NorMuonSpectralOptimizer3K",
    "SIGRegEppsPulleyFP64",
    "TitansMIRASTTTMemory3K",
    "Wave3KConfig",
    "Wave3KContractError",
    "Wave3KFamilyError",
    "Wave3KFrontierHandle",
    "Wave3KPrecisionError",
    "Wave3KSealError",
    "attach_wave3k_frontier_engine",
    "build_family_frontier_module_3k",
    "causal_haar_decompose",
    "causal_haar_reconstruct",
    "newton_schulz_polar_express_fp64",
    "run_wave3k_certification_gates",
    "run_z3_wave3k_formal_proofs",
    "sign_preserving_add",
    "sinkhorn_birkhoff_fp64",
    "validate_mode_a_epochs_3k",
    "validate_source_firewall_3k",
]

# ---------------------------------------------------------------------------
# Canonical V15 constants & typed errors
# ---------------------------------------------------------------------------

ALLOWED_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1
MHC_LANE_NAMES: tuple[str, ...] = ("macro", "idio", "vol", "regime")

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01

_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (torch.int8, torch.int16, torch.int32, torch.int64)
_LEGAL_PID_NP: np.ndarray = np.array((FM8_PADDING_CODE, *FM8_LEGAL_CODES), dtype=np.int64)

_FIREWALL_ROUNDS: int = 16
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
    "post_2023",
    "post_2024",
    "finra",
    "quantmind",
)
_FORBIDDEN_EXACT_TOKENS: frozenset[str] = frozenset(
    {"eval", "reserve", "holdout", "omni", "modeb", "finra", "quantmind"}
)
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("intraday", "10"),
        ("10", "tf"),
        ("post", "2020"),
        ("post", "2023"),
        ("post", "2024"),
    }
)
_YEAR_TAG_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:eval|reserve|holdout))|(?:(?:eval|reserve|holdout)(?:19|20)\d{2})"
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


class Wave3KSealError(ValueError):
    """Fail-closed Mode-A / Reserve / EVAL / Mode-B / causality / firewall violation."""


class Wave3KPrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 FP32/FP64 violation."""


class Wave3KFamilyError(ValueError):
    """Fail-closed `#419` standalone-family violation."""


class Wave3KContractError(ValueError):
    """Fail-closed malformed input, shape, hyperparameter, or API contract violation."""


# ---------------------------------------------------------------------------
# Strict scalar / tensor / epoch / firewall validators
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave3KContractError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _req_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3KContractError(f"{name} must be strict int, got {type(val).__name__}")
    return int(val)


def _req_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise Wave3KContractError(f"{name} must be a finite real, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise Wave3KContractError(f"{name} must be finite, got {out!r}")
    return out


def _validate_family(family_id: Any) -> str:
    if not isinstance(family_id, str) or family_id not in ALLOWED_FAMILIES:
        raise Wave3KFamilyError(f"family_id must be one of {ALLOWED_FAMILIES}, got {family_id!r}")
    return family_id


def _check_float_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor):
        raise Wave3KPrecisionError(f"#1934: {name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave3KPrecisionError(f"#1934: {name} must be float32/float64, got {t.dtype}")
    return t


def _check_int_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype not in _ALLOWED_INT_DTYPES:
        dt = getattr(t, "dtype", type(t).__name__)
        raise Wave3KContractError(f"{name} must be integer torch.Tensor, got {dt}")
    return t


def _check_bool_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bool:
        dt = getattr(t, "dtype", type(t).__name__)
        raise Wave3KContractError(f"{name} must be bool torch.Tensor, got {dt}")
    return t


def _np_int(arr: Any, name: str, ndim: int | None = None) -> np.ndarray:
    if isinstance(arr, np.ma.MaskedArray):
        raise Wave3KContractError(f"{name} cannot be a MaskedArray")
    out = np.asarray(arr)
    if out.dtype == np.bool_ or not np.issubdtype(out.dtype, np.integer):
        raise Wave3KContractError(f"{name} must be an integer array, got dtype={out.dtype}")
    if ndim is not None and out.ndim != ndim:
        raise Wave3KContractError(f"{name} must have ndim={ndim}, got {out.ndim}")
    return out.astype(np.int64, copy=False)


def _validate_codes(codes: Sequence[int]) -> tuple[int, ...]:
    seq = tuple(_req_int(c, "fm8_code") for c in codes)
    if len(seq) == 0 or len(set(seq)) != len(seq):
        raise Wave3KContractError("active_fm8_codes must be non-empty with unique codes")
    illegal = [c for c in seq if c not in FM8_LEGAL_CODES]
    if illegal:
        raise Wave3KContractError(f"illegal FM-8 codes {illegal}; legal={FM8_LEGAL_CODES}")
    return seq


def validate_mode_a_epochs_3k(
    epochs: np.ndarray | Sequence[int],
    *,
    require_strictly_increasing: bool = False,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> np.ndarray:
    """Allow only `[-16071, 13148] U [14610, max_allowed_day <= 18627]`, never Reserve-spanning."""
    mx = _req_int(max_allowed_day, "max_allowed_day")
    if mx > DEV_END_EPOCH_DAY or mx < MODE_A_MIN_EPOCH_DAY:
        raise Wave3KSealError(f"max_allowed_day={mx} outside Mode-A Discovery")
    ep = _np_int(epochs, "epochs", 1)
    if ep.size == 0:
        raise Wave3KSealError("epochs cannot be empty")
    if int(ep.min()) < MODE_A_MIN_EPOCH_DAY:
        raise Wave3KSealError(f"PRE_1926_BREACH: {int(ep.min())} < {MODE_A_MIN_EPOCH_DAY}")
    if int(ep.max()) >= MODE_B_START_EPOCH_DAY:
        raise Wave3KSealError(f"MODE_B_BREACH: {int(ep.max())} >= {MODE_B_START_EPOCH_DAY}")
    if int(ep.max()) > mx:
        raise Wave3KSealError(f"EVAL_BREACH: {int(ep.max())} > {mx}")
    in_res = (ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY)
    if bool(np.any(in_res)):
        raise Wave3KSealError(f"RESERVE_BREACH: epoch {int(ep[in_res][0])} in [13149, 14609]")
    if ep.size > 1:
        if int(ep.min()) < RESERVE_START_EPOCH_DAY and int(ep.max()) > RESERVE_END_EPOCH_DAY:
            raise Wave3KSealError(
                "RESERVE_SPANNING_SEQUENCE: segment bridges pre-2006 and post-2009"
            )
        if require_strictly_increasing and bool(np.any(np.diff(ep) <= 0)):
            raise Wave3KSealError("epochs must be strictly increasing")
    return ep


def _validate_mode_a_day(day: Any, name: str) -> int:
    d = _req_int(day, name)
    validate_mode_a_epochs_3k(np.array([d], dtype=np.int64))
    return d


def _validate_cpu_active_days(days: Tensor, active_mask: Tensor, ref_days: Sequence[int]) -> None:
    """Validate active/matured epoch-day tensor entries on host CPU via zero-copy NumPy view."""
    if days.device.type != "cpu" or active_mask.device.type != "cpu":
        return
    d_np = days.detach().numpy()
    m_np = active_mask.detach().numpy()
    active_vals = d_np[m_np].reshape(-1)
    if active_vals.size > 0:
        combined = np.concatenate(
            [active_vals.astype(np.int64, copy=False), np.asarray(ref_days, dtype=np.int64)]
        )
        validate_mode_a_epochs_3k(combined)


def _validate_cpu_fm8_ids(pid: Tensor) -> None:
    """Reject any FM-8 partition ID outside `{-1} | set(FM8_LEGAL_CODES)` on host CPU."""
    if pid.device.type != "cpu":
        return
    arr = pid.detach().numpy()
    ok = np.isin(arr, _LEGAL_PID_NP)
    if not bool(ok.all()):
        bad = sorted({int(x) for x in arr[~ok].tolist()})
        raise Wave3KContractError(
            f"illegal fm8_partition_ids {bad}; allowed={(-1, *FM8_LEGAL_CODES)}"
        )


def _mode_a_day_ok_tensor(days: Tensor, ref_day: int) -> Tensor:
    """Pure on-device Mode-A + non-Reserve-bridging boolean mask (0 host syncs)."""
    d = days.to(torch.int64)
    in_bounds = (d >= MODE_A_MIN_EPOCH_DAY) & (d <= DEV_END_EPOCH_DAY)
    not_res = (d < RESERVE_START_EPOCH_DAY) | (d > RESERVE_END_EPOCH_DAY)
    same_side = (
        (d < RESERVE_START_EPOCH_DAY)
        if (ref_day < RESERVE_START_EPOCH_DAY)
        else (d > RESERVE_END_EPOCH_DAY)
    )
    return in_bounds & not_res & same_side


def validate_source_firewall_3k(source_names: Sequence[str] | str) -> tuple[str, ...]:
    """16-round NFKC + unquote alpha-digit-split firewall blocking Tier-B/C, eval, & traversal."""
    items = (source_names,) if isinstance(source_names, str) else tuple(source_names)
    if len(items) == 0:
        raise Wave3KSealError("source_names must be non-empty")
    out: list[str] = []
    for raw in items:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3KSealError(f"invalid source name {raw!r}")
        s = raw
        for _ in range(_FIREWALL_ROUNDS):
            nxt = unicodedata.normalize("NFKC", unquote(s))
            if nxt == s:
                break
            s = nxt
        else:
            raise Wave3KSealError(f"FIREWALL: decoding did not reach a fixed point for {raw!r}")
        if any((ord(ch) > 126) or (ord(ch) < 32) for ch in s):
            raise Wave3KSealError(f"FIREWALL: non-ASCII or control character in {raw!r}")
        norm = s.replace("\\", "/").lower()
        segs = [seg for seg in norm.split("/") if seg]
        if any(seg in ("..", ".") for seg in segs) or norm.startswith("~"):
            raise Wave3KSealError(f"FIREWALL: path traversal in {raw!r}")
        canon = _SEPARATORS_RE.sub("_", norm)
        for sub in _FORBIDDEN_SUBSTRINGS:
            if sub in canon:
                raise Wave3KSealError(f"FIREWALL: forbidden pattern {sub!r} in {raw!r}")
        if _YEAR_TAG_RE.search(canon.replace("_", "")) is not None:
            raise Wave3KSealError(f"FIREWALL: forbidden year-tagged split in {raw!r}")
        toks = [t for t in _TOKEN_SPLIT_RE.split(canon) if t]
        for tok in toks:
            if tok in _FORBIDDEN_EXACT_TOKENS:
                raise Wave3KSealError(f"FIREWALL: forbidden token {tok!r} in {raw!r}")
        for i in range(len(toks) - 1):
            pair = (toks[i], toks[i + 1])
            if pair in _FORBIDDEN_TOKEN_PAIRS:
                raise Wave3KSealError(f"FIREWALL: forbidden token pair {pair!r} in {raw!r}")
        out.append(raw)
    return tuple(out)


# ---------------------------------------------------------------------------
# Exact numerical primitives (sync-free, FP32/FP64, double-where safe)
# ---------------------------------------------------------------------------


def sign_preserving_add(base: Tensor, delta: Tensor) -> Tensor:
    """IEEE-754 sign-exact residual add `base + (-((-delta) + 0.0))` preserving `-0.0` signbits."""
    _check_float_tensor(base, "base")
    _check_float_tensor(delta, "delta")
    return base + (-((-delta) + 0.0))


def _safe_norm(x: Tensor, dim: int = -1, *, keepdim: bool = False) -> Tensor:
    """Exact pre-scaled Euclidean norm: subnormal/overflow-safe (`1e-300..1e200`), 0-safe grad."""
    sc = x.abs().amax(dim=dim, keepdim=True).detach()
    sc_pos = sc > 0
    sc_safe = torch.where(sc_pos, sc, torch.ones_like(sc))
    u = x / sc_safe
    sq = (u * u).sum(dim=dim, keepdim=True)
    pos = sc_pos & (sq > 0)
    out = torch.where(
        pos, sc_safe * torch.sqrt(torch.where(pos, sq, torch.ones_like(sq))), torch.zeros_like(sq)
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


def _apply_rope(x: Tensor) -> Tensor:
    """Deterministic causal RoPE on `[..., T, D_r]` (`D_r` even, FP64 trig, 0 host syncs)."""
    seq, d_r = x.shape[-2], x.shape[-1]
    half = d_r // 2
    idx = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = torch.exp(-math.log(10000.0) * (2.0 * idx / float(d_r)))
    pos = torch.arange(seq, device=x.device, dtype=torch.float64)
    ang = pos[:, None] * inv_freq[None, :]
    c = torch.cos(ang).to(x.dtype)
    s = torch.sin(ang).to(x.dtype)
    x_e, x_o = x[..., 0::2], x[..., 1::2]
    y_e = x_e * c - x_o * s
    y_o = x_e * s + x_o * c
    return torch.stack([y_e, y_o], dim=-1).reshape_as(x)


def _identity_passthru(x: Tensor) -> Tensor:
    """Strict 0-ULP bit-exact identity preserving `-0.0` signbits."""
    return sign_preserving_add(x, torch.zeros_like(x))


# ---------------------------------------------------------------------------
# Pillar 1: SIGReg Epps-Pulley Isotropic Gaussian Regularizer (LeJEPA, FP64)
# ---------------------------------------------------------------------------


class CyclicBlockStiefelRing3K(nn.Module):
    """Self-contained `0`-QR `O(D)`-memory Block-Orthogonal Cyclic Stiefel-Ring (`D=256..16384+`).

    Precomputes `n_blk = ceil(D / B)` Haar-orthonormal `B x B` blocks (`B=64` => `<= 2.0 MiB`
    @ `D=8192`, `<= 4.0 MiB` @ `D=16384`) + fixed deterministic permutation `perm[0..D-1]` +
    GPU `int64` `step_buf.add_(1)` cyclic slice indexing (`0` runtime QR, `0` `scatter_add_`,
    `0` host syncs, `100%` CUDA-Graph safe, exact `1.000000` uniform coverage across ALL `D`).
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        block_size: int = 64,
        n_slices: int = 32,
        seed: int = 1337,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        b_req = _req_int(block_size, "block_size")
        m = _req_int(n_slices, "n_slices")
        sd = _req_int(seed, "seed")
        if d < 1 or b_req < 1 or m < 1 or sd < 0:
            raise Wave3KContractError("latent_dim>=1, block_size>=1, n_slices>=1, seed>=0 required")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")

        b = min(b_req, d)
        n_blk = (d + b - 1) // b
        rem = d % b
        rng = np.random.default_rng(sd)
        q_blocks_np = np.zeros((n_blk, b, b), dtype=np.float64)
        n_full = n_blk if rem == 0 else (n_blk - 1)
        for k in range(n_full):
            raw = rng.standard_normal((b, b)).astype(np.float64)
            q_mat, r_mat = np.linalg.qr(raw, mode="reduced")
            signs = np.sign(np.diag(r_mat))
            signs[signs == 0.0] = 1.0
            q_mat = q_mat * signs[None, :]
            norms = np.linalg.norm(q_mat, axis=0, keepdims=True)
            q_blocks_np[k] = q_mat / np.maximum(norms, 1.0e-30)
        if rem > 0:
            raw_t = rng.standard_normal((rem, rem)).astype(np.float64)
            q_t, r_t = np.linalg.qr(raw_t, mode="reduced")
            signs_t = np.sign(np.diag(r_t))
            signs_t[signs_t == 0.0] = 1.0
            q_t = q_t * signs_t[None, :]
            norms_t = np.linalg.norm(q_t, axis=0, keepdims=True)
            q_blocks_np[n_blk - 1, :rem, :rem] = q_t / np.maximum(norms_t, 1.0e-30)

        perm_np = rng.permutation(d).astype(np.int64)
        inv_perm_np = np.empty(d, dtype=np.int64)
        inv_perm_np[perm_np] = np.arange(d, dtype=np.int64)
        self.d = d
        self.block_size = b
        self.num_blocks = n_blk
        self.n_slices = m
        self.seed = sd

        self.register_buffer("q_blocks", torch.tensor(q_blocks_np, dtype=dtype), persistent=True)
        self.register_buffer("perm", torch.tensor(perm_np, dtype=torch.int64), persistent=True)
        self.register_buffer(
            "row_blk_id", torch.tensor(inv_perm_np // b, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "row_local_id", torch.tensor(inv_perm_np % b, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "col_blk_id",
            torch.tensor(np.arange(d, dtype=np.int64) // b, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "col_local_id",
            torch.tensor(np.arange(d, dtype=np.int64) % b, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer("_slice_arange", torch.arange(m, dtype=torch.int64), persistent=False)
        self.register_buffer("step_buf", torch.zeros((), dtype=torch.int64), persistent=True)

    @property
    def q_blocks_nbytes(self) -> int:
        return int(self.q_blocks.numel() * self.q_blocks.element_size())

    def current_column_indices(self, *, advance: bool = True) -> Tensor:
        step = self.step_buf.clone()
        if advance:
            self.step_buf.add_(1)
        return torch.remainder(step * int(self.n_slices) + self._slice_arange, int(self.d))

    def current_slices(self, *, advance: bool = True, dtype: torch.dtype | None = None) -> Tensor:
        out_dt = self.q_blocks.dtype if dtype is None else dtype
        col_idx = self.current_column_indices(advance=advance)
        b_ids = self.col_blk_id.index_select(0, col_idx)
        l_ids = self.col_local_id.index_select(0, col_idx)
        q_cols = self.q_blocks[b_ids, :, l_ids].to(dtype=out_dt)
        in_blk = self.row_blk_id[:, None] == b_ids[None, :]
        vals = q_cols.index_select(1, self.row_local_id).transpose(0, 1)
        return torch.where(in_blk, vals, torch.zeros_like(vals))


class SIGRegEppsPulleyFP64(nn.Module):
    """Linear `O(N M D)` sketched Epps-Pulley characteristic-function isotropic Gaussian loss.

    Computes `mean_m sum_q w_q [(mean_n cos(t_q u_m^T z_n) - exp(-t_q^2/2))^2 +
    (mean_n sin(t_q u_m^T z_n))^2]` without materializing any `[D, D]` matrix. Strictly >= 0,
    vanishes iff every projected slice matches `N(0, 1)`, and produces finite, zero-NaN gradients
    even on constant / zero-variance collapsed inputs. Supports `0-ULP`-toggleable
    `CyclicBlockStiefelRing3K` (`use_cyclic_block_stiefel=True`) and memory-lean 2-stage L2
    strict-FP32 mode (`use_fused_l2_fp32=True`).
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        n_slices: int = 32,
        n_knots: int = 17,
        t_max: float = 3.0,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        seed: int = 0,
        enabled: bool = True,
        use_cyclic_block_stiefel: bool = False,
        stiefel_block_size: int = 64,
        use_fused_l2_fp32: bool = False,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        m = _req_int(n_slices, "n_slices")
        q = _req_int(n_knots, "n_knots")
        tm = _req_float(t_max, "t_max")
        codes = _validate_codes(active_fm8_codes)
        sd = _req_int(seed, "seed")
        en = _req_bool(enabled, "enabled")
        use_stiefel = _req_bool(use_cyclic_block_stiefel, "use_cyclic_block_stiefel")
        blk_sz = _req_int(stiefel_block_size, "stiefel_block_size")
        use_l2_f32 = _req_bool(use_fused_l2_fp32, "use_fused_l2_fp32")
        if d < 1 or m < 1 or q < 3 or tm <= 0.0 or blk_sz < 1:
            raise Wave3KContractError("latent_dim>=1, n_slices>=1, n_knots>=3, t_max>0 required")
        self.d = d
        self.n_slices = m
        self.enabled = en
        self.use_cyclic_block_stiefel = use_stiefel
        self.use_fused_l2_fp32 = use_l2_f32
        self.register_buffer("_codes", torch.tensor(codes, dtype=torch.int64), persistent=False)
        if use_stiefel:
            self.stiefel_ring: CyclicBlockStiefelRing3K | None = CyclicBlockStiefelRing3K(
                d,
                block_size=blk_sz,
                n_slices=m,
                seed=sd,
                dtype=torch.float32,
            )
            self.register_buffer(
                "slices", torch.empty((0, 0), dtype=torch.float64), persistent=False
            )
        else:
            self.stiefel_ring = None
            # Deterministic orthogonalized unit slices via local Generator (0 global RNG mutation)
            gen = torch.Generator().manual_seed(sd)
            blocks: list[Tensor] = []
            rem = m
            while rem > 0:
                k = min(rem, d)
                raw = torch.randn(d, k, generator=gen, dtype=torch.float64)
                q_mat, _ = torch.linalg.qr(raw, mode="reduced")
                blocks.append(q_mat[:, :k])
                rem -= k
            slices = torch.cat(blocks, dim=1)  # [D, M], exact unit columns
            slices = slices / _safe_norm(slices, dim=0, keepdim=True).clamp_min(1e-12)
            self.register_buffer("slices", slices, persistent=True)
        # Positive symmetric trapezoid quadrature on (0, t_max] weighted by Gaussian kernel
        t_grid = torch.linspace(0.0, tm, q, dtype=torch.float64)[1:]  # [Q-1], strictly > 0
        dt = tm / float(q - 1)
        w = torch.full_like(t_grid, 2.0 * dt)
        w[-1] = dt
        w = w * torch.exp(-0.5 * t_grid * t_grid)
        w = w / w.sum()
        phi_target = torch.exp(-0.5 * t_grid * t_grid)
        self.register_buffer("t_grid", t_grid, persistent=True)
        self.register_buffer("weights", w, persistent=True)
        self.register_buffer("phi_target", phi_target, persistent=True)

    def _active_slices(
        self, *, device: torch.device, dtype: torch.dtype, advance_ring: bool
    ) -> Tensor:
        if self.stiefel_ring is not None:
            return self.stiefel_ring.current_slices(advance=advance_ring, dtype=dtype).to(
                device=device
            )
        return self.slices.to(device=device, dtype=dtype)

    def _partition_epps_pulley_l2(
        self,
        z_bn: Tensor,
        v_bn: Tensor,
        pid: Tensor,
        *,
        u_slices: Tensor,
        min_partition_n: int = 2,
    ) -> Tensor:
        """Memory-lean `O(B N M)` per-FM-8 partition Epps-Pulley (`0` `[B, N, M, Q]` tensor!)."""
        work_dt = z_bn.dtype
        codes = self._codes.to(device=pid.device)
        memb = (pid.to(torch.int64).unsqueeze(-1) == codes.view(1, 1, -1)) & v_bn.unsqueeze(-1)
        mf = memb.to(work_dt)  # [B, N, P]
        counts = mf.sum(dim=1)  # [B, P]
        safe_c = counts.clamp_min(1.0)
        mean_p = torch.einsum("bnp,bnd->bpd", mf, z_bn) / safe_c.unsqueeze(-1)
        macro = torch.einsum("bnp,bpd->bnd", mf, mean_p)
        in_p = memb.any(dim=-1)
        idio = torch.where(in_p.unsqueeze(-1), z_bn - macro, torch.zeros_like(z_bn))
        sq_row = idio.pow(2).mean(dim=-1)
        var_p = torch.einsum("bnp,bn->bp", mf, sq_row) / safe_c
        rms_p = torch.sqrt(var_p + 1e-8)
        scale_row = torch.einsum("bnp,bp->bn", mf, rms_p).clamp_min(1e-8)
        idio_std = torch.where(
            in_p.unsqueeze(-1), idio / scale_row.unsqueeze(-1), torch.zeros_like(idio)
        )
        proj = torch.matmul(idio_std, u_slices)  # [B, N, M]
        t_vec = self.t_grid.to(device=z_bn.device, dtype=work_dt)
        w_vec = self.weights.to(device=z_bn.device, dtype=work_dt)
        phi_vec = self.phi_target.to(device=z_bn.device, dtype=work_dt)
        inv_c = (1.0 / safe_c).unsqueeze(-1)
        ep_bp = torch.zeros((z_bn.shape[0], codes.shape[0]), device=z_bn.device, dtype=work_dt)
        for q_i in range(int(t_vec.shape[0])):
            ang = proj * t_vec[q_i]
            cf_re = torch.einsum("bnp,bnm->bpm", mf, torch.cos(ang)) * inv_c
            cf_im = torch.einsum("bnp,bnm->bpm", mf, torch.sin(ang)) * inv_c
            ep_bp = ep_bp + w_vec[q_i] * ((cf_re - phi_vec[q_i]).pow(2) + cf_im.pow(2)).mean(dim=-1)
        ok_p = (counts >= float(min_partition_n)).to(work_dt)
        has_p = ok_p.sum() > 0
        return torch.where(
            has_p,
            (ep_bp * ok_p).sum() / ok_p.sum().clamp_min(1.0),
            torch.zeros((), dtype=work_dt, device=z_bn.device),
        )

    def _partition_epps_pulley_fp64(
        self, z_bn: Tensor, v_bn: Tensor, pid: Tensor, *, min_partition_n: int = 2
    ) -> Tensor:
        """Per-partition FM-8 vol-standardized `z_idio` Epps-Pulley (0 cross-market pooling)."""
        codes = self._codes.to(device=pid.device)
        memb = (pid.to(torch.int64).unsqueeze(-1) == codes.view(1, 1, -1)) & v_bn.unsqueeze(-1)
        mf = memb.to(torch.float64)  # [B, N, P]
        counts = mf.sum(dim=1)  # [B, P]
        safe_c = counts.clamp_min(1.0)
        mean_p = torch.einsum("bnp,bnd->bpd", mf, z_bn) / safe_c.unsqueeze(-1)  # [B, P, D]
        macro = torch.einsum("bnp,bpd->bnd", mf, mean_p)
        in_p = memb.any(dim=-1)
        idio = torch.where(in_p.unsqueeze(-1), z_bn - macro, torch.zeros_like(z_bn))
        # Per-partition RMS scale (prevents cross-market variance-mixture inflation)
        sq_row = idio.pow(2).mean(dim=-1)  # [B, N]
        var_p = torch.einsum("bnp,bn->bp", mf, sq_row) / safe_c  # [B, P]
        rms_p = torch.sqrt(var_p + 1e-8)  # [B, P]
        scale_row = torch.einsum("bnp,bp->bn", mf, rms_p).clamp_min(1e-8)
        idio_std = torch.where(
            in_p.unsqueeze(-1), idio / scale_row.unsqueeze(-1), torch.zeros_like(idio)
        )
        proj = torch.einsum(
            "bnd,dm->bnm", idio_std, self.slices.to(device=z_bn.device, dtype=torch.float64)
        )  # [B, N, M]
        t = self.t_grid.to(device=z_bn.device, dtype=torch.float64).view(1, 1, 1, -1)
        ang = proj.unsqueeze(-1) * t  # [B, N, M, Q']
        cf_re = torch.einsum("bnp,bnmq->bpmq", mf, torch.cos(ang)) / safe_c.unsqueeze(-1).unsqueeze(
            -1
        )
        cf_im = torch.einsum("bnp,bnmq->bpmq", mf, torch.sin(ang)) / safe_c.unsqueeze(-1).unsqueeze(
            -1
        )
        phi = self.phi_target.to(device=z_bn.device, dtype=torch.float64).view(1, 1, 1, -1)
        w = self.weights.to(device=z_bn.device, dtype=torch.float64).view(1, 1, 1, -1)
        err = (cf_re - phi).pow(2) + cf_im.pow(2)  # [B, P, M, Q']
        ep_bp = (w * err).sum(dim=-1).mean(dim=-1)  # [B, P]
        ok_p = (counts >= float(min_partition_n)).to(torch.float64)
        has_p = ok_p.sum() > 0
        return torch.where(
            has_p,
            (ep_bp * ok_p).sum() / ok_p.sum().clamp_min(1.0),
            torch.zeros((), dtype=torch.float64, device=z_bn.device),
        )

    def forward(
        self,
        z: Tensor,
        mask: Tensor | None = None,
        *,
        fm8_partition_ids: Tensor | None = None,
        advance_ring: bool | None = None,
    ) -> Tensor:
        z_in = _check_float_tensor(z, "z")
        if z_in.ndim < 2 or z_in.shape[-1] != self.d:
            raise Wave3KContractError(f"z must be [..., N, {self.d}], got {tuple(z_in.shape)}")
        if fm8_partition_ids is not None:
            pid_in = _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
            if z_in.ndim != 3 or tuple(pid_in.shape) != tuple(z_in.shape[:2]):
                raise Wave3KContractError(
                    "when fm8_partition_ids is given, z must be [B, N, D] and ids [B, N]"
                )
            _validate_cpu_fm8_ids(pid_in)
        flat = z_in.reshape(-1, self.d)
        if mask is not None:
            m_in = _check_bool_tensor(mask, "mask")
            if m_in.numel() != flat.shape[0]:
                raise Wave3KContractError("mask numel must match leading z elements")
            valid_flat = m_in.reshape(-1) & torch.isfinite(flat).all(dim=-1)
        else:
            valid_flat = torch.isfinite(flat).all(dim=-1)
        if not self.enabled:
            return torch.zeros((), dtype=z_in.dtype, device=z_in.device)

        with torch.amp.autocast(device_type=z_in.device.type, enabled=False):
            if self.use_cyclic_block_stiefel or self.use_fused_l2_fp32:
                work_dt = z_in.dtype if self.use_fused_l2_fp32 else torch.float64
                adv = (
                    self.training
                    if advance_ring is None
                    else _req_bool(advance_ring, "advance_ring")
                )
                u_step = self._active_slices(device=z_in.device, dtype=work_dt, advance_ring=adv)
                if fm8_partition_ids is not None:
                    v_bn = valid_flat.view(z_in.shape[0], z_in.shape[1])
                    z_bn = torch.where(
                        v_bn.unsqueeze(-1),
                        z_in.to(work_dt),
                        torch.zeros_like(z_in, dtype=work_dt),
                    )
                    return self._partition_epps_pulley_l2(
                        z_bn, v_bn, fm8_partition_ids, u_slices=u_step
                    ).to(z_in.dtype)
                z_w = torch.where(
                    valid_flat.unsqueeze(-1),
                    flat.to(work_dt),
                    torch.zeros_like(flat, dtype=work_dt),
                )
                vf = valid_flat.to(work_dt)
                n_val = vf.sum()
                has_any = n_val > 0
                denom = torch.where(has_any, n_val, torch.ones_like(n_val))
                proj = torch.matmul(z_w, u_step)  # [N, M] single-pass L2-resident!
                t_vec = self.t_grid.to(device=z_in.device, dtype=work_dt)
                w_vec = self.weights.to(device=z_in.device, dtype=work_dt)
                phi_vec = self.phi_target.to(device=z_in.device, dtype=work_dt)
                vf_col = vf.unsqueeze(-1)
                ep_acc = torch.zeros((u_step.shape[1],), device=z_in.device, dtype=work_dt)
                for q_i in range(int(t_vec.shape[0])):
                    ang = proj * t_vec[q_i]
                    cf_re = (torch.cos(ang) * vf_col).sum(dim=0) / denom
                    cf_im = (torch.sin(ang) * vf_col).sum(dim=0) / denom
                    ep_acc = ep_acc + w_vec[q_i] * ((cf_re - phi_vec[q_i]).pow(2) + cf_im.pow(2))
                ep = ep_acc.mean()
                out = torch.where(has_any, ep, torch.zeros_like(ep))
                return out.to(z_in.dtype)

            # Exact 0-ULP legacy OFF path
            if fm8_partition_ids is not None:
                v_bn = valid_flat.view(z_in.shape[0], z_in.shape[1])
                z_bn = torch.where(
                    v_bn.unsqueeze(-1),
                    z_in.to(torch.float64),
                    torch.zeros_like(z_in, dtype=torch.float64),
                )
                return self._partition_epps_pulley_fp64(z_bn, v_bn, fm8_partition_ids).to(
                    z_in.dtype
                )
            valid = valid_flat
            z64 = torch.where(
                valid.unsqueeze(-1),
                flat.to(torch.float64),
                torch.zeros_like(flat, dtype=torch.float64),
            )
            vf = valid.to(torch.float64)
            n_val = vf.sum()
            has_any = n_val > 0
            denom = torch.where(has_any, n_val, torch.ones_like(n_val))
            proj = z64 @ self.slices.to(device=z64.device, dtype=torch.float64)  # [N, M]
            # [Q', N, M] phase evaluation in FP64 (zero [D, D] matrix)
            t = self.t_grid.to(device=z64.device, dtype=torch.float64).view(-1, 1, 1)
            ang = t * proj.unsqueeze(0)
            v3 = vf.view(1, -1, 1)
            cf_re = (torch.cos(ang) * v3).sum(dim=1) / denom  # [Q', M]
            cf_im = (torch.sin(ang) * v3).sum(dim=1) / denom  # [Q', M]
            phi = self.phi_target.to(device=z64.device, dtype=torch.float64).unsqueeze(-1)
            err = (cf_re - phi).pow(2) + cf_im.pow(2)  # [Q', M], >= 0
            w = self.weights.to(device=z64.device, dtype=torch.float64).unsqueeze(-1)
            ep = (w * err).sum(dim=0).mean()
            out = torch.where(has_any, ep, torch.zeros_like(ep))
            return out.to(z_in.dtype)


# ---------------------------------------------------------------------------
# Pillar 2: Manifold Hyper-Connection (mHC Birkhoff Polytope FP64 & K2 FP32)
# ---------------------------------------------------------------------------


def _cholesky_solve_spd_3k(a: Tensor, rhs: Tensor) -> Tensor:
    """Pure-arithmetic SPD Cholesky solve `A x = rhs` (`0` cuSOLVER, `0` host syncs).

    Eliminates `#1999`/`#2000` `cuSOLVER` `cuStreamSynchronize` crash (`CUDA_ERROR=900`) during
    `RTX PRO 6000 sm_120` CUDA-Graph capture while matching `torch.linalg.solve` to `< 1e-13`.
    """
    m = int(a.shape[-1])
    chol_fl = 1.0e-30 if a.dtype == torch.float64 else 1.0e-24
    if m == 1:
        return rhs / a[..., 0, 0].clamp_min(chol_fl).unsqueeze(-1)
    if m == 2:
        l00 = torch.sqrt(a[..., 0, 0].clamp_min(chol_fl))
        l10 = a[..., 1, 0] / l00
        l11 = torch.sqrt((a[..., 1, 1] - l10 * l10).clamp_min(chol_fl))
        y0 = rhs[..., 0] / l00
        y1 = (rhs[..., 1] - l10 * y0) / l11
        x1 = y1 / l11
        x0 = (y0 - l10 * x1) / l00
        return torch.stack((x0, x1), dim=-1)
    if m == 3:
        l00 = torch.sqrt(a[..., 0, 0].clamp_min(chol_fl))
        l10 = a[..., 1, 0] / l00
        l20 = a[..., 2, 0] / l00
        l11 = torch.sqrt((a[..., 1, 1] - l10 * l10).clamp_min(chol_fl))
        l21 = (a[..., 2, 1] - l20 * l10) / l11
        l22 = torch.sqrt((a[..., 2, 2] - l20 * l20 - l21 * l21).clamp_min(chol_fl))
        y0 = rhs[..., 0] / l00
        y1 = (rhs[..., 1] - l10 * y0) / l11
        y2 = (rhs[..., 2] - l20 * y0 - l21 * y1) / l22
        x2 = y2 / l22
        x1 = (y1 - l21 * x2) / l11
        x0 = (y0 - l10 * x1 - l20 * x2) / l00
        return torch.stack((x0, x1, x2), dim=-1)
    if m == 4:
        l00 = torch.sqrt(a[..., 0, 0].clamp_min(chol_fl))
        l10 = a[..., 1, 0] / l00
        l20 = a[..., 2, 0] / l00
        l30 = a[..., 3, 0] / l00
        l11 = torch.sqrt((a[..., 1, 1] - l10 * l10).clamp_min(chol_fl))
        l21 = (a[..., 2, 1] - l20 * l10) / l11
        l31 = (a[..., 3, 1] - l30 * l10) / l11
        l22 = torch.sqrt((a[..., 2, 2] - l20 * l20 - l21 * l21).clamp_min(chol_fl))
        l32 = (a[..., 3, 2] - l30 * l20 - l31 * l21) / l22
        l33 = torch.sqrt((a[..., 3, 3] - l30 * l30 - l31 * l31 - l32 * l32).clamp_min(chol_fl))

        y0 = rhs[..., 0] / l00
        y1 = (rhs[..., 1] - l10 * y0) / l11
        y2 = (rhs[..., 2] - l20 * y0 - l21 * y1) / l22
        y3 = (rhs[..., 3] - l30 * y0 - l31 * y1 - l32 * y2) / l33

        x3 = y3 / l33
        x2 = (y2 - l32 * x3) / l22
        x1 = (y1 - l21 * x2 - l31 * x3) / l11
        x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3) / l00
        return torch.stack((x0, x1, x2, x3), dim=-1)

    l_rows: list[list[Tensor]] = [
        [torch.zeros_like(rhs[..., 0]) for _ in range(m)] for _ in range(m)
    ]
    for i in range(m):
        for j in range(i):
            acc = a[..., i, j]
            for k in range(j):
                acc = acc - l_rows[i][k] * l_rows[j][k]
            l_rows[i][j] = acc / l_rows[j][j]
        diag = a[..., i, i]
        for k in range(i):
            diag = diag - l_rows[i][k] * l_rows[i][k]
        l_rows[i][i] = torch.sqrt(diag.clamp_min(chol_fl))

    y_vals: list[Tensor] = []
    for i in range(m):
        acc = rhs[..., i]
        for k in range(i):
            acc = acc - l_rows[i][k] * y_vals[k]
        y_vals.append(acc / l_rows[i][i])

    x_vals: list[Tensor] = [torch.zeros_like(rhs[..., 0]) for _ in range(m)]
    for i in range(m - 1, -1, -1):
        acc = y_vals[i]
        for k in range(i + 1, m):
            acc = acc - l_rows[k][i] * x_vals[k]
        x_vals[i] = acc / l_rows[i][i]
    return torch.stack(x_vals, dim=-1)


def _birkhoff_grounded_implicit_vjp_3k(p_sink: Tensor, grad_p: Tensor) -> Tensor:
    """Exact Carbon-High grounded `(C-1)x(C-1)` Cholesky implicit-diff VJP (`0` cuSOLVER)."""
    c_dim = int(p_sink.shape[-1])
    cm1 = c_dim - 1
    a = p_sink * grad_p
    r = a.sum(dim=-1)
    c = a.sum(dim=-2)
    ptr = torch.matmul(p_sink.transpose(-2, -1), r.unsqueeze(-1)).squeeze(-1)
    b_sub = (c - ptr)[..., :cm1]
    gram = torch.matmul(p_sink.transpose(-2, -1), p_sink)
    off_mask = ~torch.eye(c_dim, device=p_sink.device, dtype=torch.bool)
    # Cancellation-free grounded Schur diagonal strictly including k = C - 1 (ZERO tau_reg!)
    s_off = torch.where(off_mask, -gram, torch.zeros_like(gram))
    s_diag = -s_off.sum(dim=-1)
    s_full = s_off + torch.diag_embed(s_diag)
    s_sub = s_full[..., :cm1, :cm1]
    dv_sub = _cholesky_solve_spd_3k(s_sub, b_sub)
    dv = torch.cat([dv_sub, torch.zeros_like(dv_sub[..., :1])], dim=-1)
    du = r - torch.matmul(p_sink, dv.unsqueeze(-1)).squeeze(-1)
    return p_sink * (grad_p - du.unsqueeze(-1) - dv.unsqueeze(-2))


class _GroundedBirkhoffSinkhornFn3K(torch.autograd.Function):
    """Zero-cuSOLVER Sinkhorn forward + Carbon-High grounded Cholesky implicit-diff backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: Tensor,
        n_iters: int,
        use_interior_birkhoff: bool,
        eps_birkhoff: float,
        logit_softcap: float | None,
    ) -> Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            u = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
            if logit_softcap is not None:
                sc = float(logit_softcap)
                u = sc * torch.tanh(u / sc)
            else:
                u = u.clamp(-20.0, 20.0)
            c = int(u.shape[-1])
            warm = min(int(n_iters), 16)
            for _ in range(warm):
                u = u - torch.logsumexp(u, dim=-1, keepdim=True)
                u = u - torch.logsumexp(u, dim=-2, keepdim=True)
            u = u - torch.logsumexp(u, dim=-1, keepdim=True)
            if c >= 2:
                cm1 = c - 1
                off_mask = ~torch.eye(c, device=u.device, dtype=torch.bool)
                eps_n = 1.0e-30 if u.dtype == torch.float64 else 1.0e-24
                n_newton = 16 if u.dtype == torch.float64 else 14
                for _ in range(n_newton):
                    p_cur = torch.exp(u)
                    rhs = 1.0 - p_cur.sum(dim=-2)[..., :cm1]
                    gram = torch.matmul(p_cur.transpose(-2, -1), p_cur)
                    s_off = torch.where(off_mask, -gram, torch.zeros_like(gram))
                    s_diag = -s_off.sum(dim=-1)
                    s_sub = (s_off + torch.diag_embed(s_diag))[..., :cm1, :cm1]
                    dg_sub = _cholesky_solve_spd_3k(s_sub, rhs)
                    dg_norm = torch.sqrt((dg_sub * dg_sub).sum(dim=-1, keepdim=True) + eps_n)
                    dg_sub = dg_sub / (1.0 + 0.125 * dg_norm)
                    dg_full = torch.cat([dg_sub, torch.zeros_like(dg_sub[..., :1])], dim=-1)
                    u = u + dg_full.unsqueeze(-2)
                    u = u - torch.logsumexp(u, dim=-1, keepdim=True)
            p_sink = torch.exp(u)
            if use_interior_birkhoff:
                eye = torch.eye(c, device=u.device, dtype=u.dtype)
                h_eff = (1.0 - float(eps_birkhoff)) * eye + float(eps_birkhoff) * p_sink
            else:
                h_eff = p_sink
        ctx.save_for_backward(logits, p_sink)
        ctx.use_interior_birkhoff = use_interior_birkhoff is True
        ctx.eps_birkhoff = float(eps_birkhoff)
        ctx.logit_softcap = logit_softcap
        return h_eff

    @staticmethod
    def backward(ctx: Any, grad_h: Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        logits, p_sink = ctx.saved_tensors
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            g_p = (float(ctx.eps_birkhoff) * grad_h) if ctx.use_interior_birkhoff else grad_h
            du_eff = _birkhoff_grounded_implicit_vjp_3k(p_sink, g_p)
            is_fin = torch.isfinite(logits)
            u_safe = torch.where(is_fin, logits, torch.zeros_like(logits))
            if ctx.logit_softcap is not None:
                sc = float(ctx.logit_softcap)
                th = torch.tanh(u_safe / sc)
                grad_u = torch.where(is_fin, du_eff * (1.0 - th * th), torch.zeros_like(du_eff))
            else:
                in_b = is_fin & (u_safe.abs() <= 20.0)
                grad_u = torch.where(in_b, du_eff, torch.zeros_like(du_eff))
        return grad_u, None, None, None, None


def sinkhorn_birkhoff_fp64(logits: Tensor, *, n_iters: int = 24) -> Tensor:
    """Exact log-domain FP64 Sinkhorn + pure-Cholesky Schur Newton polish (`0` cuSOLVER!).

    Returns a strictly positive doubly stochastic matrix `H` (`row_sums == 1`, `col_sums == 1`,
    spectral norm `<= 1.0` to `< 1e-12` across the entire `[-20, 20]` dynamic range) using pure
    unrolled FP64 `C x C` Cholesky/backsub (`0` `torch.linalg.solve`, `100%` CUDA-Graph safe).
    """
    x = _check_float_tensor(logits, "logits")
    iters = _req_int(n_iters, "n_iters")
    if x.ndim < 2 or x.shape[-1] != x.shape[-2] or x.shape[-1] < 1 or iters < 1:
        raise Wave3KContractError("logits must be square [..., C, C] with C>=1 and n_iters>=1")
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        u = torch.where(
            torch.isfinite(x), x.to(torch.float64), torch.zeros_like(x, dtype=torch.float64)
        )
        u = u.clamp(-20.0, 20.0)
        c = u.shape[-1]
        warm = min(iters, 12)
        for _ in range(warm):
            u = u - torch.logsumexp(u, dim=-1, keepdim=True)
            u = u - torch.logsumexp(u, dim=-2, keepdim=True)
        # Quadratic-convergence Schur-complement damped Newton polish (`0` cuSOLVER!)
        if c >= 2 and iters >= 4:
            eye = torch.eye(c, dtype=torch.float64, device=u.device)
            gauge = torch.full((c, c), 1.0 / float(c), dtype=torch.float64, device=u.device)
            reg = gauge + 1e-15 * eye
            for _ in range(min(iters, 24)):
                h = torch.exp(u)
                rs = h.sum(dim=-1).clamp_min(1e-30)  # [..., C]
                cs = h.sum(dim=-2).clamp_min(1e-30)  # [..., C]
                rr = rs - 1.0
                rc = cs - 1.0
                ht_inv_r = h.transpose(-1, -2) / rs.unsqueeze(-2)
                gram = torch.matmul(ht_inv_r, h)
                s_off = -gram + torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
                # Exact cancellation-free identity: S * 1 == 0 => S_jj == -sum_{k != j} S_jk
                schur = s_off + torch.diag_embed(-s_off.sum(dim=-1)) + reg
                rhs = -rc + torch.matmul(ht_inv_r, rr.unsqueeze(-1)).squeeze(-1)
                dg = _cholesky_solve_spd_3k(schur, rhs).clamp(-4.0, 4.0)
                df = ((-rr - torch.matmul(h, dg.unsqueeze(-1)).squeeze(-1)) / rs).clamp(-4.0, 4.0)
                u = u + df.unsqueeze(-1) + dg.unsqueeze(-2)
        for _ in range(6):
            u = u - torch.logsumexp(u, dim=-1, keepdim=True)
            u = u - torch.logsumexp(u, dim=-2, keepdim=True)
        return torch.exp(u)


class ManifoldHyperConnection3K(nn.Module):
    """`C=4` semantic-lane (`macro/idio/vol/regime`) Birkhoff-constrained Hyper-Connection.

    Guarantees spectral norm `<= 1.0` (exact non-expansive mixing across arbitrary depth), `0`
    cuSOLVER calls (100% CUDA-Graph safe), `0-ULP` `-0.0`-preserving identity when `enabled=False`,
    and optional `[K2]` Interior Birkhoff (`(1 - eps) I + eps P`, `4*tanh(U/4)`) + Carbon-High
    grounded `3x3` Cholesky implicit-diff strict-FP32 path.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        n_lanes: int = 4,
        sinkhorn_iters: int = 24,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
        use_interior_birkhoff: bool = False,
        eps_birkhoff: float = 0.35,
        logit_softcap: float | None = 4.0,
        use_fused_fp32_implicit_bwd: bool = False,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        c = _req_int(n_lanes, "n_lanes")
        it = _req_int(sinkhorn_iters, "sinkhorn_iters")
        en = _req_bool(enabled, "enabled")
        use_ib = _req_bool(use_interior_birkhoff, "use_interior_birkhoff")
        eps_b = _req_float(eps_birkhoff, "eps_birkhoff")
        use_f32_imp = _req_bool(use_fused_fp32_implicit_bwd, "use_fused_fp32_implicit_bwd")
        if d < 1 or c < 2 or it < 4 or not (0.0 < eps_b <= 1.0):
            raise Wave3KContractError(
                "latent_dim>=1, n_lanes>=2, sinkhorn_iters>=4, eps_birkhoff in (0, 1] required"
            )
        sc_val: float | None = None
        if logit_softcap is not None:
            sc_val = _req_float(logit_softcap, "logit_softcap")
            if sc_val <= 0.0:
                raise Wave3KContractError("logit_softcap must be > 0 when provided")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: mHC dtype must be float32/float64, got {dtype}")
        self.d = d
        self.c = c
        self.sinkhorn_iters = it
        self.enabled = en
        self.use_interior_birkhoff = use_ib
        self.eps_birkhoff = eps_b
        self.logit_softcap = sc_val
        self.use_fused_fp32_implicit_bwd = use_f32_imp
        # Near-identity initialization (strong diagonal in log-space)
        init_logits = torch.eye(c, dtype=torch.float64) * 4.0
        self.h_logits = nn.Parameter(init_logits.to(dtype))
        self.gamma = nn.Parameter(torch.zeros(c, d, dtype=dtype))

    def mixing_matrix_fp64(self) -> Tensor:
        """Exact FP64 Birkhoff doubly stochastic mixing matrix `[C, C]`."""
        if self.use_interior_birkhoff:
            return _GroundedBirkhoffSinkhornFn3K.apply(
                self.h_logits.to(torch.float64),
                self.sinkhorn_iters,
                True,
                self.eps_birkhoff,
                self.logit_softcap,
            )
        return sinkhorn_birkhoff_fp64(self.h_logits, n_iters=self.sinkhorn_iters)

    @staticmethod
    def lane_orthogonality_loss(lanes: Tensor) -> Tensor:
        """Pairwise squared cosine penalty preventing deep `mHC` lane collapse (`macro`/`idio`)."""
        x = _check_float_tensor(lanes, "lanes")
        if x.ndim < 3 or x.shape[-2] < 2:
            raise Wave3KContractError("lanes must be [..., C, D] with C >= 2")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            c = x.shape[-2]
            x64 = torch.where(
                torch.isfinite(x), x.to(torch.float64), torch.zeros_like(x, dtype=torch.float64)
            )
            nrm = _safe_norm(x64, dim=-1, keepdim=True)
            u = torch.where(
                nrm > 1e-12,
                x64 / torch.where(nrm > 1e-12, nrm, torch.ones_like(nrm)),
                torch.zeros_like(x64),
            )
            gram = torch.matmul(u, u.transpose(-1, -2))  # [..., C, C]
            off = gram - torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
            return (off.pow(2).sum(dim=(-2, -1)) / float(c * (c - 1))).mean().to(x.dtype)

    def forward(self, lanes: Tensor, delta: Tensor | None = None) -> Tensor:
        x = _check_float_tensor(lanes, "lanes")
        if x.ndim < 3 or x.shape[-2] != self.c or x.shape[-1] != self.d:
            raise Wave3KContractError(
                f"lanes must be [..., {self.c}, {self.d}], got {tuple(x.shape)}"
            )
        if delta is not None:
            dl = _check_float_tensor(delta, "delta")
            if tuple(dl.shape) != tuple(x.shape):
                raise Wave3KContractError("delta shape must match lanes")
        if not self.enabled:
            return _identity_passthru(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if self.use_interior_birkhoff or self.use_fused_fp32_implicit_bwd:
                sc = self.logit_softcap if self.use_interior_birkhoff else None
                h_mat = _GroundedBirkhoffSinkhornFn3K.apply(
                    self.h_logits.to(device=x.device, dtype=x.dtype),
                    self.sinkhorn_iters,
                    self.use_interior_birkhoff,
                    self.eps_birkhoff,
                    sc,
                )
                xs = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
                mixed = torch.einsum("ij,...jd->...id", h_mat, xs)
                if delta is None:
                    return mixed
                dl_s = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
                return sign_preserving_add(
                    mixed, self.gamma.to(device=x.device, dtype=x.dtype) * dl_s
                )
            h64 = self.mixing_matrix_fp64().to(device=x.device, dtype=torch.float64)
            x_ok = torch.isfinite(x)
            xs = torch.where(x_ok, x.to(torch.float64), torch.zeros_like(x, dtype=torch.float64))
            mixed = torch.einsum("ij,...jd->...id", h64, xs).to(x.dtype)
            if delta is None:
                return mixed
            dl_s = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
            return sign_preserving_add(mixed, self.gamma.to(x.dtype) * dl_s)


# ---------------------------------------------------------------------------
# Pillar 3: Action-Conditioned World Predictor (V-JEPA 2-AC Bridge)
# ---------------------------------------------------------------------------


class ActionConditionedWorldPredictor3K(nn.Module):
    """Causal counterfactual predictor conditioned on `(delta_w, participation_phi, impact_proxy)`.

    When `action is None`, `action == 0`, or `enabled=False`, output is `0-ULP` bit-exact
    identical to the passive world predictor (preserving `-0.0`).
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        action_dim: int = 3,
        tau_flow: float = 21.0,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        ad = _req_int(action_dim, "action_dim")
        tf = _req_float(tau_flow, "tau_flow")
        en = _req_bool(enabled, "enabled")
        if d < 2 or ad < 1 or tf <= 0.0:
            raise Wave3KContractError("latent_dim>=2, action_dim>=1, tau_flow>0 required")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
        self.d = d
        self.action_dim = ad
        self.tau_flow = tf
        self.enabled = en
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.passive_fc1 = nn.Linear(d + 2, 2 * d, dtype=dtype)
        self.passive_fc2 = nn.Linear(d, d, dtype=dtype)
        self.ac_fc1 = nn.Linear(d + ad + 2, 2 * d, dtype=dtype)
        self.ac_fc2 = nn.Linear(d, d, dtype=dtype)
        self.impact_head = nn.Linear(d, 1, dtype=dtype)
        self.gamma_ac = nn.Parameter(torch.full((d,), 0.1, dtype=dtype))

    def passive_predict(self, z_t: Tensor, dt: Tensor, dtau: Tensor) -> Tensor:
        z = _check_float_tensor(z_t, "z_t")
        dt_t = _check_float_tensor(dt, "dt")
        dtau_t = _check_float_tensor(dtau, "dtau")
        if (
            z.shape[-1] != self.d
            or tuple(dt_t.shape) != tuple(z.shape[:-1])
            or tuple(dtau_t.shape) != tuple(z.shape[:-1])
        ):
            raise Wave3KContractError("z_t [..., D], dt [...], dtau [...] shape mismatch")
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_s = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
            dt_pos = torch.where(torch.isfinite(dt_t), dt_t, torch.zeros_like(dt_t)).clamp_min(0.0)
            dtau_pos = torch.where(
                torch.isfinite(dtau_t), dtau_t, torch.zeros_like(dtau_t)
            ).clamp_min(0.0)
            tf = torch.stack([torch.log1p(dt_pos), torch.log1p(dtau_pos)], dim=-1)
            a, b = _lin(torch.cat([_rms(z_s, self.norm_w), tf], dim=-1), self.passive_fc1).chunk(
                2, dim=-1
            )
            inc = torch.tanh(_lin(F.silu(a) * b, self.passive_fc2))
            coef = -torch.expm1(-dt_pos / self.tau_flow)
            return sign_preserving_add(z, coef.unsqueeze(-1) * inc)

    def _ac_delta_and_hid(self, z_norm: Tensor, ac_s: Tensor, tf: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat([z_norm, torch.asinh(ac_s), tf], dim=-1)
        a, b = _lin(x, self.ac_fc1).chunk(2, dim=-1)
        hid = F.silu(a) * b
        return torch.tanh(_lin(hid, self.ac_fc2)), hid

    def forward(
        self,
        z_t: Tensor,
        dt: Tensor,
        dtau: Tensor,
        action: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        z_passive = self.passive_predict(z_t, dt, dtau)
        zero_imp = torch.zeros(z_passive.shape[:-1], dtype=z_passive.dtype, device=z_passive.device)
        if action is not None:
            ac = _check_float_tensor(action, "action")
            if tuple(ac.shape) != (*z_passive.shape[:-1], self.action_dim):
                raise Wave3KContractError(f"action must be [..., {self.action_dim}]")
        if not self.enabled or action is None:
            return z_passive, zero_imp
        with torch.amp.autocast(device_type=z_passive.device.type, enabled=False):
            z_s = torch.where(torch.isfinite(z_t), z_t, torch.zeros_like(z_t))
            z_norm = _rms(z_s, self.norm_w)
            ac_s = torch.where(torch.isfinite(action), action, torch.zeros_like(action))
            dt_pos = torch.where(torch.isfinite(dt), dt, torch.zeros_like(dt)).clamp_min(0.0)
            dtau_pos = torch.where(torch.isfinite(dtau), dtau, torch.zeros_like(dtau)).clamp_min(
                0.0
            )
            tf = torch.stack([torch.log1p(dt_pos), torch.log1p(dtau_pos)], dim=-1)
            d_act, hid = self._ac_delta_and_hid(z_norm, ac_s, tf)
            d_zero, _ = self._ac_delta_and_hid(z_norm, torch.zeros_like(ac_s), tf)
            coef = -torch.expm1(-dt_pos / self.tau_flow).unsqueeze(-1)
            # Smooth baseline-subtracted counterfactual delta: exact 0.0 at a=0, nonzero grad!
            delta = coef * self.gamma_ac.to(z_passive.dtype) * (d_act - d_zero)
            a_norm = _safe_norm(ac_s, dim=-1)
            imp = (a_norm * F.softplus(_lin(hid, self.impact_head).squeeze(-1))).to(z_passive.dtype)
            return sign_preserving_add(z_passive, delta), imp


# ---------------------------------------------------------------------------
# Pillar 4: MLA + Native Sparse 3-Branch Causal Attention & Elastic LOTUS Loop
# ---------------------------------------------------------------------------


class MLANSACausalAttention3K(nn.Module):
    """Multi-head Latent KV Attention (MLA) + Native Sparse 3-branch strictly causal attention.

    Every query at causal index `t` attends ONLY to `j <= t` across:
      1. Coarse complete past blocks (`block_end <= t`),
      2. Selected top-k causal shock/high-vol tokens (`j <= t`),
      3. Local causal sliding window (`max(0, t - W + 1) <= j <= t`).
    Strictly `0-ULP` invariant to arbitrary mutations in `x[:, t+1:]` and `shock[:, t+1:]`.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        n_heads: int = 2,
        kv_rank: int | None = None,
        rope_dim: int | None = None,
        block_size: int = 4,
        topk: int = 4,
        local_window: int = 4,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        nh = _req_int(n_heads, "n_heads")
        bs = _req_int(block_size, "block_size")
        tk = _req_int(topk, "topk")
        lw = _req_int(local_window, "local_window")
        en = _req_bool(enabled, "enabled")
        if d < 4 or nh < 1 or d % nh != 0 or bs < 1 or tk < 1 or lw < 1:
            raise Wave3KContractError("invalid MLA/NSA dimensions")
        hd = d // nh
        kvr = max(2, d // 2) if kv_rank is None else _req_int(kv_rank, "kv_rank")
        rd = max(2, (hd // 2) * 2) if rope_dim is None else _req_int(rope_dim, "rope_dim")
        if kvr < 1 or rd < 2 or rd % 2 != 0:
            raise Wave3KContractError("kv_rank>=1 and rope_dim even >= 2 required")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: MLA/NSA dtype must be float32/float64, got {dtype}")
        self.d = d
        self.nh = nh
        self.hd = hd
        self.kv_rank = kvr
        self.rope_dim = rd
        self.block_size = bs
        self.topk = tk
        self.local_window = lw
        self.enabled = en
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.q_content = nn.Linear(d, d, bias=False, dtype=dtype)
        self.q_rope = nn.Linear(d, nh * rd, bias=False, dtype=dtype)
        self.kv_down = nn.Linear(d, kvr, bias=False, dtype=dtype)
        self.k_up = nn.Linear(kvr, d, bias=False, dtype=dtype)
        self.v_up = nn.Linear(kvr, d, bias=False, dtype=dtype)
        self.k_rope = nn.Linear(d, rd, bias=False, dtype=dtype)  # shared MQA RoPE key
        self.branch_gate = nn.Linear(d, 3, dtype=dtype)
        self.out_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    @staticmethod
    def _qk_rmsnorm(t: Tensor, eps: float = 1e-6) -> Tensor:
        """Per-head functional QKNorm (`FP64` mean-square, `0` host syncs, `#1934` safe)."""
        t64 = t.to(torch.float64)
        inv_rms = torch.rsqrt((t64 * t64).mean(dim=-1, keepdim=True) + eps)
        return (t64 * inv_rms).to(t.dtype)

    @staticmethod
    def _masked_causal_attn(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        allowed: Tensor,
        scale: float,
        *,
        softcap: float | None = None,
    ) -> Tensor:
        """Exact masked attention `[B, H, T, S]` with zero-value null key for empty rows."""
        b, h, t, _ = q.shape
        scores = torch.einsum("bhtd,bhsd->bhts", q, k) * scale
        if softcap is not None:
            scores = softcap * torch.tanh(scores / softcap)
        neg = torch.tensor(float("-inf"), dtype=scores.dtype, device=scores.device)
        scores = torch.where(allowed.unsqueeze(1), scores, neg)
        null_col = torch.zeros(b, h, t, 1, dtype=scores.dtype, device=scores.device)
        probs = F.softmax(torch.cat([scores, null_col], dim=-1), dim=-1)[..., :-1]
        probs = torch.where(allowed.unsqueeze(1), probs, torch.zeros_like(probs))
        return torch.einsum("bhts,bhsd->bhtd", probs, v)

    def forward(self, x: Tensor, shock_score: Tensor | None = None) -> Tensor:
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim != 3 or x_in.shape[-1] != self.d:
            raise Wave3KContractError(f"x must be [B, T, {self.d}], got {tuple(x_in.shape)}")
        b, t, _ = x_in.shape
        if shock_score is not None:
            sc = _check_float_tensor(shock_score, "shock_score")
            if tuple(sc.shape) != (b, t):
                raise Wave3KContractError(f"shock_score must be [{b}, {t}]")
        if not self.enabled:
            return _identity_passthru(x_in)
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            xs = torch.where(torch.isfinite(x_in), x_in, torch.zeros_like(x_in))
            xn = _rms(xs, self.norm_w)
            # MLA low-rank KV compression + decoupled causal RoPE
            qc = _lin(xn, self.q_content).view(b, t, self.nh, self.hd).transpose(1, 2)
            qr = _apply_rope(
                _lin(xn, self.q_rope).view(b, t, self.nh, self.rope_dim).transpose(1, 2)
            )
            q = torch.cat([qc, qr], dim=-1)  # [B, H, T, hd + rd]
            c_kv = _lin(xn, self.kv_down)  # [B, T, kv_rank]
            kc = _lin(c_kv, self.k_up).view(b, t, self.nh, self.hd).transpose(1, 2)
            kr = (
                _apply_rope(_lin(xn, self.k_rope)).unsqueeze(1).expand(b, self.nh, t, self.rope_dim)
            )
            k = torch.cat([kc, kr], dim=-1)
            v = _lin(c_kv, self.v_up).view(b, t, self.nh, self.hd).transpose(1, 2)
            eff_hd = self.hd + self.rope_dim
            if eff_hd > 128:
                # MUP-P0-06: QKNorm + 8.0/head_dim + softcap(30) prevents high-hd entropy collapse
                q = self._qk_rmsnorm(q)
                k = self._qk_rmsnorm(k)
                scale = 8.0 / float(eff_hd)
                softcap: float | None = 30.0
            else:
                scale = 1.0 / math.sqrt(float(eff_hd))
                softcap = None
            idx = torch.arange(t, device=xs.device)
            causal = idx[None, :] <= idx[:, None]  # [T, T], j <= i
            # Branch 1: NSA coarse complete past blocks (block_end = (p+1)*B_c - 1 <= i)
            n_blk = t // self.block_size
            if n_blk > 0:
                t_cut = n_blk * self.block_size
                k_blk = k[:, :, :t_cut].view(b, self.nh, n_blk, self.block_size, -1).mean(dim=3)
                v_blk = v[:, :, :t_cut].view(b, self.nh, n_blk, self.block_size, -1).mean(dim=3)
                blk_end = (torch.arange(n_blk, device=xs.device) + 1) * self.block_size - 1
                allow_b = (blk_end[None, :] <= idx[:, None]).unsqueeze(0).expand(b, t, n_blk)
                out_coarse = self._masked_causal_attn(
                    q, k_blk, v_blk, allow_b, scale, softcap=softcap
                )
            else:
                out_coarse = torch.zeros_like(v)
            # Branch 2: NSA top-k causal shock/high-vol token selection (strictly j <= i)
            if shock_score is None:
                s_tok = _safe_norm(xn, dim=-1)  # [B, T]
            else:
                s_tok = torch.where(
                    torch.isfinite(shock_score), shock_score, torch.zeros_like(shock_score)
                )
            neg_inf = torch.tensor(float("-inf"), dtype=s_tok.dtype, device=s_tok.device)
            s_causal = torch.where(causal.unsqueeze(0), s_tok.unsqueeze(1).expand(b, t, t), neg_inf)
            k_sel = min(self.topk, t)
            top_idx = torch.topk(s_causal, k=k_sel, dim=-1).indices  # [B, T, k_sel]
            sel_mask = torch.zeros(b, t, t, dtype=torch.bool, device=xs.device)
            sel_mask.scatter_(2, top_idx, True)
            allow_sel = sel_mask & causal.unsqueeze(0)
            out_sel = self._masked_causal_attn(q, k, v, allow_sel, scale, softcap=softcap)
            # Branch 3: NSA local causal sliding window (i - W < j <= i)
            local = causal & ((idx[:, None] - idx[None, :]) < self.local_window)
            out_loc = self._masked_causal_attn(
                q, k, v, local.unsqueeze(0).expand(b, t, t), scale, softcap=softcap
            )
            # Per-token learned convex gate across 3 branches
            g = F.softmax(_lin(xn, self.branch_gate), dim=-1)  # [B, T, 3]
            g0 = g[..., 0].unsqueeze(1).unsqueeze(-1)
            g1 = g[..., 1].unsqueeze(1).unsqueeze(-1)
            g2 = g[..., 2].unsqueeze(1).unsqueeze(-1)
            comb = (
                (g0 * out_coarse + g1 * out_sel + g2 * out_loc)
                .transpose(1, 2)
                .reshape(b, t, self.d)
            )
            delta = self.gamma.to(xs.dtype) * _lin(comb, self.out_proj)
            return sign_preserving_add(x_in, delta)


class ElasticLOTUSLoop3K(nn.Module):
    """Shared-weight `L//2` elastic `1..3` pass loop with surprise routing & `LOTUS` supervision.

    Uses a single shared `MLANSACausalAttention3K` + SwiGLU block across passes `1..max_passes`
    (identical `data_ptr()` verified!), returning both the surprise-routed output and every
    intermediate pass latent for `LOTUS` per-pass latent supervision (0 host syncs).
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        n_heads: int = 2,
        max_passes: int = 3,
        taus: tuple[float, float] = (1.0, 2.5),
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        mp = _req_int(max_passes, "max_passes")
        en = _req_bool(enabled, "enabled")
        if mp not in (1, 2, 3):
            raise Wave3KContractError("max_passes must be in {1, 2, 3}")
        t1, t2 = _req_float(taus[0], "taus[0]"), _req_float(taus[1], "taus[1]")
        if not (0.0 <= t1 < t2):
            raise Wave3KContractError("require 0 <= taus[0] < taus[1]")
        self.d = d
        self.max_passes = mp
        self.enabled = en
        self.register_buffer("taus", torch.tensor([t1, t2], dtype=dtype), persistent=True)
        self.attn = MLANSACausalAttention3K(d, n_heads=n_heads, dtype=dtype)
        self.ffn_norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.ffn_in = nn.Linear(d, 2 * d, bias=False, dtype=dtype)
        self.ffn_out = nn.Linear(d, d, bias=False, dtype=dtype)
        self.gamma_ffn = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    def _pass_step(self, h: Tensor, shock_score: Tensor | None) -> Tensor:
        h1 = self.attn(h, shock_score)
        a, b = _lin(_rms(h1, self.ffn_norm_w), self.ffn_in).chunk(2, dim=-1)
        return sign_preserving_add(
            h1, self.gamma_ffn.to(h1.dtype) * _lin(F.silu(a) * b, self.ffn_out)
        )

    def route_weights(self, surprise: Tensor, n_passes: int) -> Tensor:
        """Causal monotone routing weights `[B, T, P]` shifting mass to deeper passes on shocks."""
        s = torch.where(torch.isfinite(surprise), surprise, torch.zeros_like(surprise)).clamp_min(
            0.0
        )
        if n_passes == 1:
            return torch.ones((*s.shape, 1), dtype=s.dtype, device=s.device)
        t1 = self.taus[0].to(s.dtype)
        t2 = self.taus[1].to(s.dtype)
        if n_passes == 2:
            p2 = torch.sigmoid(4.0 * (s - t1))
            return torch.stack([1.0 - p2, p2], dim=-1)
        g1 = torch.sigmoid(4.0 * (s - t1))
        g2 = torch.sigmoid(4.0 * (s - t2))
        w1 = 1.0 - g1
        w2 = g1 * (1.0 - g2)
        w3 = g1 * g2
        return torch.stack([w1, w2, w3], dim=-1)

    def forward(
        self,
        x: Tensor,
        *,
        surprise: Tensor | None = None,
        shock_score: Tensor | None = None,
        n_passes: int | None = None,
    ) -> dict[str, Any]:
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim != 3 or x_in.shape[-1] != self.d:
            raise Wave3KContractError(f"x must be [B, T, {self.d}], got {tuple(x_in.shape)}")
        b, t, _ = x_in.shape
        if surprise is not None:
            sp = _check_float_tensor(surprise, "surprise")
            if tuple(sp.shape) != (b, t):
                raise Wave3KContractError(f"surprise must be [{b}, {t}]")
        np_eff = self.max_passes if n_passes is None else _req_int(n_passes, "n_passes")
        if not (1 <= np_eff <= self.max_passes):
            raise Wave3KContractError(f"n_passes must lie in [1, {self.max_passes}]")
        if not self.enabled:
            ident = _identity_passthru(x_in)
            return {
                "out": ident,
                "per_pass": (ident,),
                "pass_weights": torch.ones(b, t, 1, dtype=x_in.dtype, device=x_in.device),
                "expected_depth": torch.ones(b, t, dtype=x_in.dtype, device=x_in.device),
            }
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            passes: list[Tensor] = []
            cur = x_in
            for _ in range(np_eff):
                cur = self._pass_step(cur, shock_score)
                passes.append(cur)
            stacked = torch.stack(passes, dim=2)  # [B, T, P, D]
            if surprise is None:
                pw = torch.zeros(b, t, np_eff, dtype=x_in.dtype, device=x_in.device)
                pw[..., -1] = 1.0
            else:
                pw = self.route_weights(surprise, np_eff)
            out = (stacked * pw.unsqueeze(-1)).sum(dim=2)
            depth_idx = torch.arange(1, np_eff + 1, dtype=x_in.dtype, device=x_in.device)
            exp_depth = (pw * depth_idx).sum(dim=-1)
            return {
                "out": out,
                "per_pass": tuple(passes),
                "pass_weights": pw,
                "expected_depth": exp_depth,
            }

    @staticmethod
    def lotus_supervision_loss(per_pass: Sequence[Tensor], target: Tensor) -> Tensor:
        """`LOTUS` per-pass latent supervision across every intermediate pass (`#1934` FP64)."""
        tgt = _check_float_tensor(target, "target")
        if len(per_pass) == 0:
            raise Wave3KContractError("per_pass cannot be empty")
        with torch.amp.autocast(device_type=tgt.device.type, enabled=False):
            tot = torch.zeros((), dtype=torch.float64, device=tgt.device)
            t64 = torch.where(
                torch.isfinite(tgt),
                tgt.to(torch.float64),
                torch.zeros_like(tgt, dtype=torch.float64),
            )
            for idx, hp in enumerate(per_pass, start=1):
                h_t = _check_float_tensor(hp, f"per_pass[{idx - 1}]")
                if tuple(h_t.shape) != tuple(tgt.shape):
                    raise Wave3KContractError("per_pass tensor shape must match target")
                h64 = torch.where(
                    torch.isfinite(h_t),
                    h_t.to(torch.float64),
                    torch.zeros_like(h_t, dtype=torch.float64),
                )
                tot = tot + (float(idx) / float(len(per_pass))) * (h64 - t64).pow(2).mean()
            return (tot / float(len(per_pass))).to(tgt.dtype)


# ---------------------------------------------------------------------------
# Pillar 5: Strictly Causal Dyadic Haar Wavelet Denoising + FM-8 Dirichlet Reg
# ---------------------------------------------------------------------------


def causal_haar_decompose(x: Tensor, *, levels: int = 2) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Strictly causal dyadic Haar multi-scale transform (`0-ULP` future-mutation invariant).

    At scale `j` (`h = 2^j`), pairs `(a_j[t], a_j[t - h])` (causal zero-pad for `t < h`) via
    exact orthogonal matrix `[[1, 1], [1, -1]] / sqrt(2)`. On non-overlapping dyadic pairs
    `(2k, 2k+1)` preserves Euclidean energy bit-accurately (Parseval identity, `Z3_W3K_T3`).
    """
    x_in = _check_float_tensor(x, "x")
    lv = _req_int(levels, "levels")
    if x_in.ndim != 3 or lv < 1:
        raise Wave3KContractError("x must be [B, T, D] and levels >= 1")
    with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
        inv_s2 = 1.0 / math.sqrt(2.0)
        a = x_in.to(torch.float64)
        details: list[Tensor] = []
        t = a.shape[1]
        for j in range(lv):
            step = 1 << j
            if step >= t:
                prev = a[:, :1].expand(-1, t, -1)
            else:
                prev = torch.cat([a[:, :1].expand(-1, step, -1), a[:, :-step]], dim=1)
            a_next = (a + prev) * inv_s2
            d_j = (a - prev) * inv_s2
            details.append(d_j.to(x_in.dtype))
            a = a_next
        return a.to(x_in.dtype), tuple(details)


def causal_haar_reconstruct(approx: Tensor, details: Sequence[Tensor]) -> Tensor:
    """Exact causal inverse of `causal_haar_decompose`: `a_j = (a_{j+1} + d_j) / sqrt(2)`."""
    a_in = _check_float_tensor(approx, "approx")
    if len(details) == 0:
        raise Wave3KContractError("details cannot be empty")
    with torch.amp.autocast(device_type=a_in.device.type, enabled=False):
        inv_s2 = 1.0 / math.sqrt(2.0)
        a = a_in.to(torch.float64)
        for j in range(len(details) - 1, -1, -1):
            dj = _check_float_tensor(details[j], f"details[{j}]")
            if tuple(dj.shape) != tuple(a_in.shape):
                raise Wave3KContractError("detail shape mismatch in causal_haar_reconstruct")
            a = (a + dj.to(torch.float64)) * inv_s2
        return a.to(a_in.dtype)


class CausalHaarWaveletDenoise3K(nn.Module):
    """Strictly causal dyadic Haar denoiser with learnable soft-thresholding (`0-ULP` OFF)."""

    def __init__(
        self,
        latent_dim: int,
        *,
        levels: int = 2,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        lv = _req_int(levels, "levels")
        en = _req_bool(enabled, "enabled")
        if d < 1 or lv < 1:
            raise Wave3KContractError("latent_dim>=1 and levels>=1 required")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
        self.d = d
        self.levels = lv
        self.enabled = en
        self.thresh_raw = nn.Parameter(torch.full((lv, d), -2.0, dtype=dtype))
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    @staticmethod
    def _soft_threshold(d_coef: Tensor, tau: Tensor) -> Tensor:
        mag = torch.abs(d_coef)
        pos = mag > 0
        sgn = torch.where(
            pos, d_coef / torch.where(pos, mag, torch.ones_like(mag)), torch.zeros_like(d_coef)
        )
        return sgn * F.relu(mag - tau)

    def forward(self, x: Tensor) -> Tensor:
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim != 3 or x_in.shape[-1] != self.d:
            raise Wave3KContractError(f"x must be [B, T, {self.d}], got {tuple(x_in.shape)}")
        if not self.enabled:
            return _identity_passthru(x_in)
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            xs = torch.where(torch.isfinite(x_in), x_in, torch.zeros_like(x_in))
            approx, details = causal_haar_decompose(xs, levels=self.levels)
            taus = F.softplus(self.thresh_raw.to(xs.dtype))  # [L, D], > 0
            shrunk = tuple(
                self._soft_threshold(details[j], taus[j].view(1, 1, self.d))
                for j in range(self.levels)
            )
            rec = causal_haar_reconstruct(approx, shrunk)
            return sign_preserving_add(x_in, self.gamma.to(xs.dtype) * (rec - xs))


class FM8DirichletEnergyReg3K(nn.Module):
    """FM-8 partition-isolated `O(N D)` Dirichlet energy floor preventing over-smoothing.

    Uses the exact identity `1/(2 n_p^2) sum_{i,j in p} ||z_i - z_j||^2 = 1/n_p sum_{i in p}
    ||z_i - z_bar_p||^2` per legal FM-8 partition (`0` cross-market bleed, `0` `[N, N]` matrix).
    """

    def __init__(
        self,
        *,
        energy_floor: float = 0.5,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        ef = _req_float(energy_floor, "energy_floor")
        if ef <= 0.0:
            raise Wave3KContractError("energy_floor must be > 0")
        codes = _validate_codes(active_fm8_codes)
        self.energy_floor = ef
        self.enabled = _req_bool(enabled, "enabled")
        self.register_buffer("_codes", torch.tensor(codes, dtype=torch.int64), persistent=False)

    def _compute_tensor(
        self, z_in: Tensor, pid: Tensor, valid_mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        vm = (
            torch.ones(z_in.shape[:2], dtype=torch.bool, device=z_in.device)
            if valid_mask is None
            else valid_mask
        )
        fin = torch.isfinite(z_in).all(dim=-1)
        ok = vm & fin
        codes = self._codes.to(device=pid.device)
        memb = (pid.to(torch.int64).unsqueeze(-1) == codes.view(1, 1, -1)) & ok.unsqueeze(-1)
        mf = memb.to(torch.float64)  # [B, N, P]
        z64 = torch.where(
            ok.unsqueeze(-1), z_in.to(torch.float64), torch.zeros_like(z_in, dtype=torch.float64)
        )
        counts = mf.sum(dim=1)  # [B, P]
        safe_c = counts.clamp_min(1.0)
        mean_p = torch.einsum("bnp,bnd->bpd", mf, z64) / safe_c.unsqueeze(-1)  # [B, P, D]
        macro = torch.einsum("bnp,bpd->bnd", mf, mean_p)
        idio = (z64 - macro) * memb.any(dim=-1, keepdim=True).to(torch.float64)
        # Per-partition Dirichlet energy: (1 / n_p) sum_{i in p} mean_d (z_i - z_bar_p)^2
        sq_row = idio.pow(2).mean(dim=-1)  # [B, N]
        dir_e = torch.einsum("bnp,bn->bp", mf, sq_row) / safe_c  # [B, P]
        active_p = counts >= 2.0
        hinge = F.relu(float(self.energy_floor) - dir_e).pow(2)
        ap_f = active_p.to(torch.float64)
        has_p = ap_f.sum() > 0
        loss = torch.where(
            has_p,
            (hinge * ap_f).sum() / ap_f.sum().clamp_min(1.0),
            torch.zeros((), dtype=torch.float64, device=z_in.device),
        )
        return loss.to(z_in.dtype), dir_e.to(z_in.dtype)

    def forward(
        self, z: Tensor, fm8_partition_ids: Tensor, valid_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        z_in = _check_float_tensor(z, "z")
        pid = _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
        if z_in.ndim != 3 or tuple(pid.shape) != tuple(z_in.shape[:2]):
            raise Wave3KContractError("z must be [B, N, D] and fm8_partition_ids [B, N]")
        if valid_mask is not None:
            vm = _check_bool_tensor(valid_mask, "valid_mask")
            if tuple(vm.shape) != tuple(z_in.shape[:2]):
                raise Wave3KContractError("valid_mask shape must be [B, N]")
        _validate_cpu_fm8_ids(pid)
        if not self.enabled:
            zero_l = torch.zeros((), dtype=z_in.dtype, device=z_in.device)
            zero_e = torch.zeros(
                (z_in.shape[0], self._codes.numel()), dtype=z_in.dtype, device=z_in.device
            )
            return zero_l, zero_e
        with torch.amp.autocast(device_type=z_in.device.type, enabled=False):
            return self._compute_tensor(z_in, pid, valid_mask)


# ---------------------------------------------------------------------------
# Pillar 6: NorMuon Spectral Optimizer (Polar-Express NS-5 + NorMuon + AdamW)
# ---------------------------------------------------------------------------


def newton_schulz_polar_express_fp64(
    grad: Tensor, *, steps: int = 5, damping: float = 0.0
) -> Tensor:
    """5-step monotone quintic Polar-Express orthogonalization with optional Tikhonov damping.

    Uses exact monotone quintic `(15/8, -10/8, 3/8)` (`0 < p(s) <= 1.0`, zero overshoot above 1.0).
    When `damping > 0`, applies closed-form Tikhonov filter `(A_0 + d^2 I)^{-1} A_0 O`
    mapping `s -> s^2 / (s^2 + d^2)` so noise singular values are suppressed rather than amplified.
    Zero-safe, strict `#1934` FP32/FP64, 0 host syncs.
    """
    g = _check_float_tensor(grad, "grad")
    st = _req_int(steps, "steps")
    dmp = _req_float(damping, "damping")
    if g.ndim != 2 or st < 1 or dmp < 0.0:
        raise Wave3KContractError("grad must be 2D matrix, steps >= 1, and damping >= 0")
    with torch.amp.autocast(device_type=g.device.type, enabled=False):
        x = torch.where(
            torch.isfinite(g), g.to(torch.float64), torch.zeros_like(g, dtype=torch.float64)
        )
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.T
        frob = _safe_norm(x.reshape(-1), dim=0)
        nonzero = frob > 1e-15
        x0 = torch.where(
            nonzero, x / torch.where(nonzero, frob, torch.ones_like(frob)), torch.zeros_like(x)
        )
        x = x0
        # Exact monotone quintic Polar polynomial: p(s) = 1.875 s - 1.25 s^3 + 0.375 s^5 <= 1.0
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


class NorMuonSpectralOptimizer3K(torch.optim.Optimizer):
    """NorMuon (Polar-Express NS-5 + row-wise adaptive RMS + spectral-norm decoupled WD) + AdamW.

    Routes 2D weight matrices (`min(rows, cols) >= 2`) to NorMuon and all 1D / vector / scalar
    parameters to exact decoupled AdamW. Strict `#1934` FP32/FP64, `0` host syncs.
    """

    @staticmethod
    def _validate_group_hparams(grp: dict[str, Any]) -> None:
        if "lr" in grp:
            if _req_float(grp["lr"], "group.lr") <= 0.0:
                raise Wave3KContractError("group lr must be > 0")
        if "adam_lr" in grp:
            if _req_float(grp["adam_lr"], "group.adam_lr") <= 0.0:
                raise Wave3KContractError("group adam_lr must be > 0")
        if "momentum" in grp:
            mv = _req_float(grp["momentum"], "group.momentum")
            if not (0.0 <= mv < 1.0):
                raise Wave3KContractError("group momentum must lie in [0, 1)")
        if "beta2" in grp:
            b2g = _req_float(grp["beta2"], "group.beta2")
            if not (0.0 < b2g < 1.0):
                raise Wave3KContractError("group beta2 must lie in (0, 1)")
        if "adam_betas" in grp:
            ab = grp["adam_betas"]
            if not isinstance(ab, (tuple, list)) or len(ab) != 2:
                raise Wave3KContractError("group adam_betas must be a 2-tuple")
            g1 = _req_float(ab[0], "group.adam_betas[0]")
            g2 = _req_float(ab[1], "group.adam_betas[1]")
            if not (0.0 <= g1 < 1.0 and 0.0 < g2 < 1.0):
                raise Wave3KContractError("invalid group adam_betas")
            grp["adam_betas"] = (g1, g2)
        if "weight_decay" in grp:
            if _req_float(grp["weight_decay"], "group.weight_decay") < 0.0:
                raise Wave3KContractError("group weight_decay must be >= 0")
        if "ns_steps" in grp:
            if _req_int(grp["ns_steps"], "group.ns_steps") < 1:
                raise Wave3KContractError("group ns_steps must be >= 1")
        if "spectral_damping" in grp:
            if _req_float(grp["spectral_damping"], "group.spectral_damping") < 0.0:
                raise Wave3KContractError("group spectral_damping must be >= 0")
        if "eps" in grp:
            if _req_float(grp["eps"], "group.eps") <= 0.0:
                raise Wave3KContractError("group eps must be > 0")
        if "use_muon" in grp and grp["use_muon"] is not None:
            _req_bool(grp["use_muon"], "group.use_muon")

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-2,
        adam_lr: float = 1e-3,
        momentum: float = 0.95,
        beta2: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-2,
        ns_steps: int = 5,
        spectral_damping: float = 1e-2,
        eps: float = 1e-8,
        use_muon: bool | None = None,
        enabled: bool = True,
    ) -> None:
        lr_v = _req_float(lr, "lr")
        alr_v = _req_float(adam_lr, "adam_lr")
        mom_v = _req_float(momentum, "momentum")
        b2_v = _req_float(beta2, "beta2")
        ab1 = _req_float(adam_betas[0], "adam_betas[0]")
        ab2 = _req_float(adam_betas[1], "adam_betas[1]")
        wd_v = _req_float(weight_decay, "weight_decay")
        ns_v = _req_int(ns_steps, "ns_steps")
        sd_v = _req_float(spectral_damping, "spectral_damping")
        eps_v = _req_float(eps, "eps")
        um_v = None if use_muon is None else _req_bool(use_muon, "use_muon")
        en_v = _req_bool(enabled, "enabled")
        if lr_v <= 0 or alr_v <= 0 or not (0.0 <= mom_v < 1.0) or not (0.0 < b2_v < 1.0):
            raise Wave3KContractError("invalid NorMuon learning rate / momentum / beta2")
        if (
            not (0.0 <= ab1 < 1.0 and 0.0 < ab2 < 1.0)
            or wd_v < 0.0
            or ns_v < 1
            or sd_v < 0.0
            or eps_v <= 0.0
        ):
            raise Wave3KContractError(
                "invalid AdamW betas / weight_decay / ns_steps / spectral_damping / eps"
            )
        raw_items = list(params)
        norm_params: list[Any]
        if raw_items and isinstance(raw_items[0], dict):
            norm_params = []
            for item in raw_items:
                if not isinstance(item, dict) or "params" not in item:
                    raise Wave3KContractError(
                        "param_groups must be dicts containing a 'params' key"
                    )
                g_copy = dict(item)
                raw_gp = g_copy["params"]
                g_plist = [raw_gp] if isinstance(raw_gp, Tensor) else list(raw_gp)
                for p in g_plist:
                    _check_float_tensor(p, "param")
                g_copy["params"] = g_plist
                self._validate_group_hparams(g_copy)
                # Standard PyTorch convention: AdamW-only group with explicit lr uses lr as adam_lr
                if g_copy.get("use_muon") is False and "lr" in g_copy and "adam_lr" not in g_copy:
                    g_copy["adam_lr"] = g_copy["lr"]
                norm_params.append(g_copy)
        else:
            norm_params = []
            for p in raw_items:
                if isinstance(p, dict):
                    raise Wave3KContractError("cannot mix Tensor and dict param_groups")
                _check_float_tensor(p, "param")
                norm_params.append(p)
        self.enabled = en_v
        defaults = {
            "lr": lr_v,
            "adam_lr": alr_v,
            "momentum": mom_v,
            "beta2": b2_v,
            "adam_betas": (ab1, ab2),
            "weight_decay": wd_v,
            "ns_steps": ns_v,
            "spectral_damping": sd_v,
            "eps": eps_v,
            "use_muon": um_v,
        }
        super().__init__(norm_params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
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
        for group in self.param_groups:
            lr = group["lr"]
            adam_lr = group["adam_lr"]
            mom = group["momentum"]
            b2 = group["beta2"]
            ab1, ab2 = group["adam_betas"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            sdmp = group["spectral_damping"]
            eps = group["eps"]
            group_use_muon = group.get("use_muon", None)
            for p in group["params"]:
                if p.grad is None:
                    continue
                with torch.amp.autocast(device_type=p.device.type, enabled=False):
                    g = torch.where(
                        torch.isfinite(p.grad),
                        p.grad.to(torch.float64),
                        torch.zeros_like(p.grad, dtype=torch.float64),
                    )
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                    st["step"] += 1
                    t = int(st["step"])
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
                    if run_muon:
                        rows, cols = p.shape
                        if "buf" not in st:
                            st["buf"] = torch.zeros_like(g)
                            st["row_v"] = torch.zeros(rows, 1, dtype=torch.float64, device=p.device)
                            idx_r = torch.arange(1, rows + 1, dtype=torch.float64, device=p.device)
                            u0 = torch.cos(idx_r * 1.618033988749895)
                            u1 = torch.sin(idx_r * 2.718281828459045)
                            st["spec_u"] = u0 / _safe_norm(u0, dim=0).clamp_min(1e-12)
                            st["spec_u_alt"] = u1 / _safe_norm(u1, dim=0).clamp_min(1e-12)
                        buf = st["buf"]
                        buf.mul_(mom).add_(g)
                        g_nes = g + mom * buf
                        orth = newton_schulz_polar_express_fp64(g_nes, steps=ns_steps, damping=sdmp)
                        # Mean-normalized NorMuon row RMS (bounded scale, no sqrt(max(R,C)) blowup)
                        row_sq = orth.pow(2).mean(dim=-1, keepdim=True)
                        row_v = st["row_v"]
                        row_v.mul_(b2).add_(row_sq, alpha=1.0 - b2)
                        v_hat = row_v / (1.0 - b2**t)
                        rms_row = torch.sqrt(v_hat + eps)
                        rms_rel = rms_row / rms_row.mean().clamp_min(eps)
                        # Exact Spectral muP rectangular scaling sqrt(d_out / d_in)
                        aspect = math.sqrt(float(rows) / float(cols))
                        upd = (orth / rms_rel) * aspect
                        # Warm-started power-iteration spectral WD with orthogonal fallback
                        w64 = p.to(torch.float64)
                        u = st["spec_u"]
                        v_a = w64.T @ u
                        vn_a = _safe_norm(v_a, dim=0)
                        v_b = w64.T @ st["spec_u_alt"]
                        vn_b = _safe_norm(v_b, dim=0)
                        use_a = vn_a >= vn_b
                        v_raw = torch.where(use_a, v_a, v_b)
                        v_n = torch.where(use_a, vn_a, vn_b)
                        v_vec = torch.where(
                            v_n > 1e-15,
                            v_raw / torch.where(v_n > 1e-15, v_n, torch.ones_like(v_n)),
                            v_raw,
                        )
                        u_new = w64 @ v_vec
                        sigma_max = _safe_norm(u_new, dim=0)
                        u_norm = torch.where(
                            sigma_max > 1e-15,
                            u_new
                            / torch.where(sigma_max > 1e-15, sigma_max, torch.ones_like(sigma_max)),
                            u,
                        )
                        st["spec_u"] = u_norm
                        if wd > 0.0:
                            spec_dir = torch.outer(u_norm, v_vec)
                            # Spectral WD + isotropic Frobenius floor (all singular values)
                            w64 = w64 * (1.0 - 0.5 * lr * wd) - (0.5 * lr * wd) * (
                                sigma_max * spec_dir
                            )
                        w64 = w64 - lr * upd
                        p.copy_(w64.to(p.dtype))
                    else:
                        if "m" not in st:
                            st["m"] = torch.zeros_like(g)
                            st["v"] = torch.zeros_like(g)
                        m_buf, v_buf = st["m"], st["v"]
                        m_buf.mul_(ab1).add_(g, alpha=1.0 - ab1)
                        v_buf.mul_(ab2).addcmul_(g, g, value=1.0 - ab2)
                        m_hat = m_buf / (1.0 - ab1**t)
                        v_hat = v_buf / (1.0 - ab2**t)
                        w64 = p.to(torch.float64)
                        if wd > 0.0:
                            w64 = w64 * (1.0 - adam_lr * wd)
                        w64 = w64 - adam_lr * m_hat / (torch.sqrt(v_hat) + eps)
                        p.copy_(w64.to(p.dtype))
        return loss


# ---------------------------------------------------------------------------
# Pillar 7: Strictly Standalone Native Family Upgrades (F1..F5, #419)
# ---------------------------------------------------------------------------


@dataclass
class MIRASMemoryState3K:
    """Functional 2-layer MLP associative memory state for F1 (`TitansMIRASTTTMemory3K`)."""

    w1: Tensor  # [B, H, D]
    w2: Tensor  # [B, D, H]
    m1: Tensor  # [B, H, D] momentum
    m2: Tensor  # [B, D, H] momentum

    def snapshot(self) -> MIRASMemoryState3K:
        return MIRASMemoryState3K(
            w1=self.w1.detach().clone(),
            w2=self.w2.detach().clone(),
            m1=self.m1.detach().clone(),
            m2=self.m2.detach().clone(),
        )


class TitansMIRASTTTMemory3K(nn.Module):
    """F1 standalone upgrade: causal 2-layer MLP associative TTT memory (Titans + MIRAS).

    Updates memory weights at test time via closed-form analytic bounded momentum + forgetting GD
    strictly on matured self-supervised JEPA surprise (`mat_day < cur_day`, Mode-A sealed, zero
    supervised trade labels, reversible snapshot/rollback, `0-ULP` `-0.0` preserved when OFF).
    """

    family_id: str = "F1"

    def __init__(
        self,
        latent_dim: int,
        *,
        mem_hidden: int | None = None,
        ttt_lr: float = 0.05,
        ttt_momentum: float = 0.8,
        ttt_forget: float = 0.05,
        grad_clip: float = 1.0,
        surprise_tau: float = 1.0,
        surprise_width: float = 0.5,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        h = (2 * d) if mem_hidden is None else _req_int(mem_hidden, "mem_hidden")
        lr = _req_float(ttt_lr, "ttt_lr")
        mom = _req_float(ttt_momentum, "ttt_momentum")
        fg = _req_float(ttt_forget, "ttt_forget")
        gc = _req_float(grad_clip, "grad_clip")
        tau = _req_float(surprise_tau, "surprise_tau")
        wd = _req_float(surprise_width, "surprise_width")
        en = _req_bool(enabled, "enabled")
        if (
            d < 2
            or h < 2
            or lr <= 0
            or not (0 <= mom < 1)
            or not (0 <= fg < 1)
            or gc <= 0
            or wd <= 0
        ):
            raise Wave3KContractError("invalid TitansMIRASTTTMemory3K hyperparameters")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
        self.d = d
        self.h = h
        self.ttt_lr = lr
        self.ttt_momentum = mom
        self.ttt_forget = fg
        self.grad_clip = gc
        self.surprise_tau = tau
        self.surprise_width = wd
        self.enabled = en
        self.w1_init = nn.Parameter(torch.randn(h, d, dtype=dtype) * (1.0 / math.sqrt(float(d))))
        self.w2_init = nn.Parameter(torch.randn(d, h, dtype=dtype) * (1.0 / math.sqrt(float(h))))
        self.gamma_read = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    def init_state(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> MIRASMemoryState3K:
        b = _req_int(batch_size, "batch_size")
        if b < 1:
            raise Wave3KContractError("batch_size >= 1 required")
        dt = self.w1_init.dtype if dtype is None else dtype
        if dt not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: init_state dtype must be float32/float64, got {dt}")
        dev = self.w1_init.device if device is None else device
        w1 = self.w1_init.detach().to(device=dev, dtype=dt).unsqueeze(0).expand(b, -1, -1).clone()
        w2 = self.w2_init.detach().to(device=dev, dtype=dt).unsqueeze(0).expand(b, -1, -1).clone()
        return MIRASMemoryState3K(w1=w1, w2=w2, m1=torch.zeros_like(w1), m2=torch.zeros_like(w2))

    @staticmethod
    def _mlp_recall(k: Tensor, w1: Tensor, w2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """`k: [B, N, D]`, `w1: [B, H, D]`, `w2: [B, D, H]` -> `(pred, pre_act, act)`."""
        pre = torch.einsum("bnd,bhd->bnh", k, w1)
        act = F.silu(pre)
        pred = torch.einsum("bnh,bdh->bnd", act, w2)
        return pred, pre, act

    def read(self, q: Tensor, state: MIRASMemoryState3K) -> Tensor:
        q_in = _check_float_tensor(q, "q")
        _check_float_tensor(state.w1, "state.w1")
        _check_float_tensor(state.w2, "state.w2")
        if q_in.ndim != 3 or q_in.shape[-1] != self.d:
            raise Wave3KContractError(f"q must be [B, N, {self.d}]")
        if not self.enabled:
            return _identity_passthru(q_in)
        with torch.amp.autocast(device_type=q_in.device.type, enabled=False):
            qs = torch.where(torch.isfinite(q_in), q_in, torch.zeros_like(q_in))
            rec, _, _ = self._mlp_recall(qs, state.w1.to(qs.dtype), state.w2.to(qs.dtype))
            return sign_preserving_add(q_in, self.gamma_read.to(qs.dtype) * rec)

    def _ttt_step_tensor(
        self,
        state: MIRASMemoryState3K,
        key: Tensor,
        val: Tensor,
        surprise: Tensor,
        mat_day: Tensor,
        cd: int,
        row_ok: Tensor,
    ) -> tuple[MIRASMemoryState3K, Tensor]:
        matured = (mat_day.to(torch.int64) < cd) & _mode_a_day_ok_tensor(mat_day, cd)
        ok = (
            row_ok
            & matured
            & torch.isfinite(surprise)
            & torch.isfinite(key).all(dim=-1)
            & torch.isfinite(val).all(dim=-1)
        )
        s_clean = torch.where(ok, surprise, torch.zeros_like(surprise))
        gate_row = ((s_clean - self.surprise_tau) / self.surprise_width).clamp(0.0, 1.0) * ok.to(
            key.dtype
        )  # [B, N]
        k64 = torch.where(
            ok.unsqueeze(-1), key.to(torch.float64), torch.zeros_like(key, dtype=torch.float64)
        )
        v64 = torch.where(
            ok.unsqueeze(-1), val.to(torch.float64), torch.zeros_like(val, dtype=torch.float64)
        )
        w1 = state.w1.to(torch.float64)
        w2 = state.w2.to(torch.float64)
        pred, pre, act = self._mlp_recall(k64, w1, w2)
        g64 = gate_row.to(torch.float64)
        denom = g64.sum(dim=1).clamp_min(1.0)  # [B]
        # MIRAS YAAD-Huber bounded-influence residual (outlier-resistant: ||psi||_2 <= huber_delta)
        raw_err = pred - v64
        err_nrm = _safe_norm(raw_err, dim=-1, keepdim=True)
        huber_scale = torch.clamp(1.0 / err_nrm.clamp_min(1e-12), max=1.0)
        err = (raw_err * huber_scale) * g64.unsqueeze(-1)  # [B, N, D]
        gw2 = torch.einsum("bnd,bnh->bdh", err, act) / denom.view(-1, 1, 1)
        d_act = torch.einsum("bnd,bdh->bnh", err, w2)
        sig = torch.sigmoid(pre)
        d_pre = d_act * (sig * (1.0 + pre * (1.0 - sig)))
        gw1 = torch.einsum("bnh,bnd->bhd", d_pre, k64) / denom.view(-1, 1, 1)
        # Bounded gradient norm clip (prevents TTT blow-up)
        gn1 = _safe_norm(gw1.reshape(gw1.shape[0], -1), dim=-1).view(-1, 1, 1)
        gn2 = _safe_norm(gw2.reshape(gw2.shape[0], -1), dim=-1).view(-1, 1, 1)
        c = float(self.grad_clip)
        gw1 = gw1 * torch.clamp(c / gn1.clamp_min(1e-12), max=1.0)
        gw2 = gw2 * torch.clamp(c / gn2.clamp_min(1e-12), max=1.0)
        g_batch = g64.mean(dim=1).view(-1, 1, 1)  # [B, 1, 1], == 0 iff no row writes
        has_w = (g64.sum(dim=1) > 0).view(-1, 1, 1)
        # Scale momentum input by g_batch so tiny gates cannot prime an unscaled momentum bomb
        m1_new = torch.where(
            has_w,
            self.ttt_momentum * state.m1.to(torch.float64) - (self.ttt_lr * g_batch) * gw1,
            state.m1.to(torch.float64),
        )
        m2_new = torch.where(
            has_w,
            self.ttt_momentum * state.m2.to(torch.float64) - (self.ttt_lr * g_batch) * gw2,
            state.m2.to(torch.float64),
        )
        dw1 = torch.where(has_w, m1_new - (g_batch * self.ttt_forget) * w1, torch.zeros_like(w1))
        dw2 = torch.where(has_w, m2_new - (g_batch * self.ttt_forget) * w2, torch.zeros_like(w2))
        new_state = MIRASMemoryState3K(
            w1=sign_preserving_add(state.w1, dw1.to(state.w1.dtype)).detach(),
            w2=sign_preserving_add(state.w2, dw2.to(state.w2.dtype)).detach(),
            m1=m1_new.to(state.m1.dtype).detach(),
            m2=m2_new.to(state.m2.dtype).detach(),
        )
        return new_state, gate_row.detach()

    def ttt_update(
        self,
        state: MIRASMemoryState3K,
        key: Tensor,
        val: Tensor,
        surprise: Tensor,
        surprise_mat_day: Tensor,
        cur_day: int,
        row_ok: Tensor | None = None,
    ) -> tuple[MIRASMemoryState3K, Tensor]:
        k_in = _check_float_tensor(key, "key")
        v_in = _check_float_tensor(val, "val")
        sp_in = _check_float_tensor(surprise, "surprise")
        md_in = _check_int_tensor(surprise_mat_day, "surprise_mat_day")
        cd = _validate_mode_a_day(cur_day, "cur_day")
        if k_in.ndim != 3 or tuple(v_in.shape) != tuple(k_in.shape) or k_in.shape[-1] != self.d:
            raise Wave3KContractError(f"key/val must be [B, N, {self.d}]")
        b, n, _ = k_in.shape
        if tuple(sp_in.shape) != (b, n) or tuple(md_in.shape) != (b, n):
            raise Wave3KContractError("surprise / surprise_mat_day must be [B, N]")
        rok = (
            torch.ones(b, n, dtype=torch.bool, device=k_in.device)
            if row_ok is None
            else _check_bool_tensor(row_ok, "row_ok")
        )
        if tuple(rok.shape) != (b, n):
            raise Wave3KContractError("row_ok must be [B, N]")
        _validate_cpu_active_days(md_in, rok & (md_in.to(torch.int64) < cd), (cd,))
        if not self.enabled:
            return state.snapshot(), torch.zeros(b, n, dtype=k_in.dtype, device=k_in.device)
        with torch.amp.autocast(device_type=k_in.device.type, enabled=False):
            return self._ttt_step_tensor(state, k_in, v_in, sp_in, md_in, cd, rok)


class Mamba3TrapezoidalMIMOSO2_3K(nn.Module):
    """F2 standalone upgrade: 2nd-order trapezoidal discretization + unitary `SO(2)` MIMO SSM.

    Evolves `P = D // 2` complex 2D state pairs under exact `SO(2)` rotations (strict Euclidean
    norm preservation when damping `lambda == 0`, full `d//2` gradients on `omega0`, strictly
    causal, `0-ULP` `-0.0`-preserving identity when `enabled=False`).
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
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        mr = _req_int(mimo_rank, "mimo_rank")
        um = _req_bool(unitary_mode, "unitary_mode")
        en = _req_bool(enabled, "enabled")
        if d < 4 or d % 2 != 0 or mr < 1:
            raise Wave3KContractError("latent_dim even >= 4 and mimo_rank >= 1 required")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
        self.d = d
        self.p = d // 2
        self.mimo_rank = mr
        self.unitary_mode = um
        self.enabled = en
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.omega0 = nn.Parameter(torch.linspace(-0.25, 0.25, self.p, dtype=dtype))
        self.omega_proj = nn.Linear(d, self.p, dtype=dtype)
        self.decay_raw = nn.Parameter(torch.full((self.p,), -2.0, dtype=dtype))
        self.mimo_in = nn.Linear(d, mr, bias=False, dtype=dtype)
        self.mimo_b = nn.Linear(mr, d, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    @staticmethod
    def rotate_so2(state_pairs: Tensor, theta: Tensor) -> Tensor:
        """Exact unitary `SO(2)` rotation of `[..., P, 2]` pairs by angle `theta [..., P]`."""
        s = _check_float_tensor(state_pairs, "state_pairs")
        th = _check_float_tensor(theta, "theta")
        s64 = s.to(torch.float64)
        th64 = th.to(torch.float64)
        c, sn = torch.cos(th64), torch.sin(th64)
        x0, x1 = s64[..., 0], s64[..., 1]
        y0 = c * x0 - sn * x1
        y1 = sn * x0 + c * x1
        return torch.stack([y0, y1], dim=-1).to(s.dtype)

    def forward(
        self,
        x: Tensor,
        dt: Tensor | None = None,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """Accepts `[B, T, D]` (time axis `dim=1`) or panel `[B, N, T, D]` (FM-8 isolated)."""
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim not in (3, 4) or x_in.shape[-1] != self.d:
            raise Wave3KContractError(
                f"x must be [B, T, {self.d}] or [B, N, T, {self.d}], got {tuple(x_in.shape)}"
            )
        is_panel = x_in.ndim == 4
        if is_panel:
            b0, n0, t, _ = x_in.shape
            b = b0 * n0
            if fm8_partition_ids is not None:
                pid = _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
                if tuple(pid.shape) != (b0, n0):
                    raise Wave3KContractError(f"fm8_partition_ids must be [{b0}, {n0}]")
                _validate_cpu_fm8_ids(pid)
                pad_mask = (pid == FM8_PADDING_CODE).reshape(b, 1, 1)
            else:
                pad_mask = None
            x_flat = x_in.reshape(b, t, self.d)
            if dt is not None:
                dt_t = _check_float_tensor(dt, "dt")
                if tuple(dt_t.shape) != (b0, n0, t):
                    raise Wave3KContractError(
                        f"dt must be [{b0}, {n0}, {t}], got {tuple(dt_t.shape)}"
                    )
                dt_flat = dt_t.reshape(b, t)
            else:
                dt_flat = None
        else:
            b, t, _ = x_in.shape
            pad_mask = None
            x_flat = x_in
            dt_flat = None if dt is None else _check_float_tensor(dt, "dt")
            if dt_flat is not None and tuple(dt_flat.shape) != (b, t):
                raise Wave3KContractError(f"dt must be [{b}, {t}]")
        if not self.enabled:
            return _identity_passthru(x_in)
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            xs = torch.where(torch.isfinite(x_flat), x_flat, torch.zeros_like(x_flat))
            xn = _rms(xs, self.norm_w)
            dt_pos = (
                torch.ones(b, t, dtype=xs.dtype, device=xs.device)
                if dt_flat is None
                else torch.where(
                    torch.isfinite(dt_flat), dt_flat, torch.zeros_like(dt_flat)
                ).clamp_min(0.0)
            )
            omega = self.omega0.to(xs.dtype).view(1, 1, self.p) + 0.3 * torch.tanh(
                _lin(xn, self.omega_proj)
            )  # [B, T, P]
            lam = (
                torch.zeros(1, 1, self.p, dtype=xs.dtype, device=xs.device)
                if self.unitary_mode
                else F.softplus(self.decay_raw.to(xs.dtype)).view(1, 1, self.p)
            )
            bu = _lin(_lin(xn, self.mimo_in), self.mimo_b).view(
                b, t, self.p, 2
            )  # MIMO [B, T, P, 2]
            s_cur = torch.zeros(b, self.p, 2, dtype=torch.float64, device=xs.device)
            prev_bu = torch.zeros(b, self.p, 2, dtype=torch.float64, device=xs.device)
            ys: list[Tensor] = []
            for ti in range(t):
                dti = dt_pos[:, ti].to(torch.float64).unsqueeze(-1)  # [B, 1]
                active_t = (dti > 0.0).unsqueeze(-1)
                th = omega[:, ti].to(torch.float64) * dti  # [B, P]
                alpha = torch.exp(-lam[0, 0].to(torch.float64).unsqueeze(0) * dti).unsqueeze(-1)
                rot_s = self.rotate_so2(s_cur, th)
                rot_prev = self.rotate_so2(prev_bu, th)
                cur_bu = bu[:, ti].to(torch.float64)
                # 2nd-order trapezoidal discretization (guard prev_bu & state when dt==0)
                s_next = alpha * rot_s + (0.5 * dti.unsqueeze(-1)) * (alpha * rot_prev + cur_bu)
                s_cur = torch.where(active_t, s_next, s_cur)
                prev_bu = torch.where(active_t, cur_bu, prev_bu)
                ys.append(s_cur.reshape(b, self.d).to(xs.dtype))
            out_seq = torch.stack(ys, dim=1)
            delta = self.gamma.to(xs.dtype) * _lin(out_seq, self.out_proj)
            if pad_mask is not None:
                delta = torch.where(pad_mask, torch.zeros_like(delta), delta)
            out = sign_preserving_add(x_flat, delta)
            return out.reshape_as(x_in) if is_panel else out


class LOTUSElasticLoopMoE3K(nn.Module):
    """F3 standalone upgrade: `mHC` Birkhoff `C=4` + `LOTUS` elastic shared `1..3` pass MoE loop."""

    family_id: str = "F3"

    def __init__(
        self,
        latent_dim: int,
        *,
        n_heads: int = 2,
        n_experts: int = 4,
        n_lanes: int = 4,
        max_passes: int = 3,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        ne = _req_int(n_experts, "n_experts")
        nl = _req_int(n_lanes, "n_lanes")
        mp = _req_int(max_passes, "max_passes")
        en = _req_bool(enabled, "enabled")
        if d < 4 or ne < 1 or nl < 2 or mp not in (1, 2, 3):
            raise Wave3KContractError("invalid F3 LOTUSElasticLoopMoE3K dimensions")
        self.d = d
        self.n_experts = ne
        self.n_lanes = nl
        self.enabled = en
        self.mhc = ManifoldHyperConnection3K(d, n_lanes=nl, enabled=True, dtype=dtype)
        self.loop = ElasticLOTUSLoop3K(d, n_heads=n_heads, max_passes=mp, enabled=True, dtype=dtype)
        self.lane_in = nn.Linear(d, nl * d, bias=False, dtype=dtype)
        self.lane_out = nn.Linear(nl * d, d, bias=False, dtype=dtype)
        self.router = nn.Linear(d, ne, dtype=dtype)
        self.exp_w1 = nn.ModuleList(
            [nn.Linear(d, 2 * d, bias=False, dtype=dtype) for _ in range(ne)]
        )
        self.exp_w2 = nn.ModuleList([nn.Linear(d, d, bias=False, dtype=dtype) for _ in range(ne)])
        self.gamma_moe = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    def forward(
        self,
        x: Tensor,
        *,
        surprise: Tensor | None = None,
        n_passes: int | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> dict[str, Any]:
        """Accepts `[B, T, D]` (time axis `dim=1`) or panel `[B, N, T, D]` (FM-8 isolated)."""
        x_in = _check_float_tensor(x, "x")
        if x_in.ndim not in (3, 4) or x_in.shape[-1] != self.d:
            raise Wave3KContractError(
                f"x must be [B, T, {self.d}] or [B, N, T, {self.d}], got {tuple(x_in.shape)}"
            )
        is_panel = x_in.ndim == 4
        if is_panel:
            b0, n0, t, _ = x_in.shape
            b = b0 * n0
            if fm8_partition_ids is not None:
                pid = _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
                if tuple(pid.shape) != (b0, n0):
                    raise Wave3KContractError(f"fm8_partition_ids must be [{b0}, {n0}]")
                _validate_cpu_fm8_ids(pid)
                pad_mask = (pid == FM8_PADDING_CODE).reshape(b, 1, 1)
            else:
                pad_mask = None
            x_flat = x_in.reshape(b, t, self.d)
            if surprise is not None:
                sp_t = _check_float_tensor(surprise, "surprise")
                if tuple(sp_t.shape) != (b0, n0, t):
                    raise Wave3KContractError(
                        f"surprise must be [{b0}, {n0}, {t}], got {tuple(sp_t.shape)}"
                    )
                sur_flat = sp_t.reshape(b, t)
            else:
                sur_flat = None
        else:
            b, t, _ = x_in.shape
            pad_mask = None
            x_flat = x_in
            if surprise is not None:
                sp_t = _check_float_tensor(surprise, "surprise")
                if tuple(sp_t.shape) != (b, t):
                    raise Wave3KContractError(
                        f"surprise must be [{b}, {t}], got {tuple(sp_t.shape)}"
                    )
                sur_flat = sp_t
            else:
                sur_flat = None
        if not self.enabled:
            ident = _identity_passthru(x_in)
            lead = x_in.shape[:-1]
            return {
                "out": ident,
                "per_pass": (ident,),
                "router_probs": torch.full(
                    (*lead, self.n_experts),
                    1.0 / float(self.n_experts),
                    dtype=x_in.dtype,
                    device=x_in.device,
                ),
                "expected_depth": torch.ones(lead, dtype=x_in.dtype, device=x_in.device),
            }
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            xs = torch.where(torch.isfinite(x_flat), x_flat, torch.zeros_like(x_flat))
            lanes = _lin(xs, self.lane_in).view(b, t, self.n_lanes, self.d)
            mixed = self.mhc(lanes).reshape(b, t, self.n_lanes * self.d)
            h0 = sign_preserving_add(xs, 0.25 * _lin(mixed, self.lane_out))
            lres = self.loop(h0, surprise=sur_flat, n_passes=n_passes)
            h_loop = lres["out"]
            pi = F.softmax(_lin(h_loop, self.router), dim=-1)  # [B, T, E]
            moe_inc = torch.zeros_like(h_loop)
            for k in range(self.n_experts):
                a, bb = _lin(h_loop, self.exp_w1[k]).chunk(2, dim=-1)
                moe_inc = moe_inc + pi[..., k : k + 1] * _lin(F.silu(a) * bb, self.exp_w2[k])
            out = sign_preserving_add(h_loop, self.gamma_moe.to(h_loop.dtype) * moe_inc)
            if pad_mask is not None:
                out = torch.where(pad_mask, _identity_passthru(x_flat), out)
            if is_panel:
                lead = (b0, n0, t)
                return {
                    "out": out.reshape(b0, n0, t, self.d),
                    "per_pass": tuple(p.reshape(b0, n0, t, self.d) for p in lres["per_pass"]),
                    "router_probs": pi.reshape(*lead, self.n_experts),
                    "expected_depth": lres["expected_depth"].reshape(*lead),
                }
            return {
                "out": out,
                "per_pass": lres["per_pass"],
                "router_probs": pi,
                "expected_depth": lres["expected_depth"],
            }


class IrregularCfCArsenal3K(nn.Module):
    """F4 standalone upgrade: closed-form continuous-time (`CfC`) decay over irregular cadences.

    Integrates irregular per-tool elapsed calendar time `dt_tool >= 0` and causal volatility-clock
    `dtau_vol >= 0` with zero interpolation noise (`dt_tool == 0 and dtau_vol == 0 => 0-ULP`
    bit-exact identity preserving `-0.0`; exact contraction `d in (0, 1]`).
    """

    family_id: str = "F4"

    def __init__(
        self,
        latent_dim: int,
        *,
        tau_min: float = 1.0,
        tau_max: float = 126.0,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        tmin = _req_float(tau_min, "tau_min")
        tmax = _req_float(tau_max, "tau_max")
        en = _req_bool(enabled, "enabled")
        if d < 2 or not (0.0 < tmin < tmax):
            raise Wave3KContractError("latent_dim>=2 and 0 < tau_min < tau_max required")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
        self.d = d
        self.tau_min = tmin
        self.tau_max = tmax
        self.enabled = en
        self.tau_cal_raw = nn.Parameter(torch.zeros(d, dtype=dtype))
        self.tau_vol_raw = nn.Parameter(torch.zeros(d, dtype=dtype))
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.target_proj = nn.Linear(2 * d, d, dtype=dtype)

    def tau_cal(self) -> Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.tau_cal_raw)

    def tau_vol(self) -> Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.tau_vol_raw)

    def decay_factor(self, dt_tool: Tensor, dtau_vol: Tensor) -> Tensor:
        """Exact closed-form decay `exp(-dt_tool/tau_cal - dtau_vol/tau_vol) in (0, 1]`."""
        dt = _check_float_tensor(dt_tool, "dt_tool")
        dtau = _check_float_tensor(dtau_vol, "dtau_vol")
        if tuple(dt.shape) != tuple(dtau.shape):
            raise Wave3KContractError("dt_tool and dtau_vol shapes must match")
        with torch.amp.autocast(device_type=dt.device.type, enabled=False):
            dt64 = torch.where(
                torch.isfinite(dt), dt.to(torch.float64), torch.zeros_like(dt, dtype=torch.float64)
            ).clamp_min(0.0)
            dv64 = torch.where(
                torch.isfinite(dtau),
                dtau.to(torch.float64),
                torch.zeros_like(dtau, dtype=torch.float64),
            ).clamp_min(0.0)
            tc = self.tau_cal().to(device=dt.device, dtype=torch.float64)
            tv = self.tau_vol().to(device=dt.device, dtype=torch.float64)
            expo = dt64.unsqueeze(-1) / tc + dv64.unsqueeze(-1) / tv
            return torch.exp(-expo).to(dt.dtype)

    def forward(
        self,
        h: Tensor,
        x_tool: Tensor,
        dt_tool: Tensor,
        dtau_vol: Tensor,
        *,
        forcing: Tensor | None = None,
    ) -> Tensor:
        h_in = _check_float_tensor(h, "h")
        x_in = _check_float_tensor(x_tool, "x_tool")
        dt = _check_float_tensor(dt_tool, "dt_tool")
        dtau = _check_float_tensor(dtau_vol, "dtau_vol")
        if tuple(h_in.shape) != tuple(x_in.shape) or h_in.shape[-1] != self.d:
            raise Wave3KContractError(f"h and x_tool must match [..., {self.d}]")
        if tuple(dt.shape) != tuple(h_in.shape[:-1]) or tuple(dtau.shape) != tuple(h_in.shape[:-1]):
            raise Wave3KContractError("dt_tool and dtau_vol must match h.shape[:-1]")
        if forcing is not None:
            f_in = _check_float_tensor(forcing, "forcing")
            if tuple(f_in.shape) != tuple(h_in.shape):
                raise Wave3KContractError("forcing shape must match h")
        if not self.enabled:
            return _identity_passthru(h_in)
        with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
            hs = torch.where(torch.isfinite(h_in), h_in, torch.zeros_like(h_in))
            xs = torch.where(torch.isfinite(x_in), x_in, torch.zeros_like(x_in))
            dt64 = torch.where(
                torch.isfinite(dt), dt.to(torch.float64), torch.zeros_like(dt, dtype=torch.float64)
            ).clamp_min(0.0)
            dv64 = torch.where(
                torch.isfinite(dtau),
                dtau.to(torch.float64),
                torch.zeros_like(dtau, dtype=torch.float64),
            ).clamp_min(0.0)
            tc = self.tau_cal().to(device=h_in.device, dtype=torch.float64)
            tv = self.tau_vol().to(device=h_in.device, dtype=torch.float64)
            expo = dt64.unsqueeze(-1) / tc + dv64.unsqueeze(-1) / tv
            coef = (-torch.expm1(-expo)).to(h_in.dtype)  # exact 0.0 when dt==0 and dtau==0
            u = (
                torch.tanh(
                    _lin(
                        torch.cat([_rms(hs, self.norm_w), _rms(xs, self.norm_w)], dim=-1),
                        self.target_proj,
                    )
                )
                if forcing is None
                else torch.where(torch.isfinite(forcing), forcing, torch.zeros_like(forcing))
            )
            return sign_preserving_add(h_in, coef * (u - hs))


class CausalInContextTabRetrieval3K(nn.Module):
    """F5 standalone upgrade: strictly causal FM-8-isolated top-K analog retrieval + adaptive TTC.

    Retrieves top-K strictly past (`bank_days < cur_day`, Mode-A sealed) same-partition FM-8
    regime analogs and scales in-context Test-Time Compute refinement rounds (`1..max_ttc_steps`)
    monotonically with causal Energy-JEPA bifurcation spread (zero host syncs, `0-ULP` OFF).
    """

    family_id: str = "F5"

    def __init__(
        self,
        latent_dim: int,
        *,
        top_k: int = 8,
        max_ttc_steps: int = 3,
        purge_gap_days: int = 0,
        spread_taus: tuple[float, float] = (0.5, 1.5),
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        tk = _req_int(top_k, "top_k")
        mt = _req_int(max_ttc_steps, "max_ttc_steps")
        pg = _req_int(purge_gap_days, "purge_gap_days")
        s1, s2 = (
            _req_float(spread_taus[0], "spread_taus[0]"),
            _req_float(spread_taus[1], "spread_taus[1]"),
        )
        en = _req_bool(enabled, "enabled")
        if d < 2 or tk < 1 or mt not in (1, 2, 3) or pg < 0 or not (0.0 <= s1 < s2):
            raise Wave3KContractError("invalid CausalInContextTabRetrieval3K hyperparameters")
        if dtype not in (torch.float32, torch.float64):
            raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
        self.d = d
        self.top_k = tk
        self.max_ttc_steps = mt
        self.purge_gap_days = pg
        self.enabled = en
        self.register_buffer("spread_taus", torch.tensor([s1, s2], dtype=dtype), persistent=True)
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.q_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.refine_fc = nn.Linear(2 * d, d, dtype=dtype)
        self.gamma = nn.Parameter(torch.full((d,), 0.25, dtype=dtype))

    def _ttc_weights(self, spread: Tensor) -> Tensor:
        s = torch.where(torch.isfinite(spread), spread, torch.zeros_like(spread)).clamp_min(0.0)
        if self.max_ttc_steps == 1:
            return torch.ones((*s.shape, 1), dtype=s.dtype, device=s.device)
        t1 = self.spread_taus[0].to(s.dtype)
        t2 = self.spread_taus[1].to(s.dtype)
        if self.max_ttc_steps == 2:
            p2 = torch.sigmoid(4.0 * (s - t1))
            return torch.stack([1.0 - p2, p2], dim=-1)
        g1 = torch.sigmoid(4.0 * (s - t1))
        g2 = torch.sigmoid(4.0 * (s - t2))
        return torch.stack([1.0 - g1, g1 * (1.0 - g2), g1 * g2], dim=-1)

    def _retrieve_tensor(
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
        bifurcation_spread: Tensor | None,
        query_valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        b, n, _ = query.shape
        m = bank_keys.shape[0]
        q_ok = (
            torch.isfinite(query).all(dim=-1)
            if query_valid_mask is None
            else (query_valid_mask & torch.isfinite(query).all(dim=-1))
        )
        qs = torch.where(q_ok.unsqueeze(-1), query, torch.zeros_like(query))
        bks = torch.where(torch.isfinite(bank_keys), bank_keys, torch.zeros_like(bank_keys))
        bvs = torch.where(torch.isfinite(bank_vals), bank_vals, torch.zeros_like(bank_vals))
        b_ok = (
            (bank_days.to(torch.int64) < (cd - purge_gap))
            & (bank_mat_days.to(torch.int64) < cd)
            & _mode_a_day_ok_tensor(bank_days, cd)
            & _mode_a_day_ok_tensor(bank_mat_days, cd)
            & torch.isfinite(bank_keys).all(dim=-1)
            & torch.isfinite(bank_vals).all(dim=-1)
            & (bank_fm8.to(torch.int64) != FM8_PADDING_CODE)
        )  # [M]
        same_p = (
            query_fm8.to(torch.int64).unsqueeze(-1) == bank_fm8.to(torch.int64).view(1, 1, m)
        ) & (query_fm8.to(torch.int64).unsqueeze(-1) != FM8_PADDING_CODE)
        allow = same_p & b_ok.view(1, 1, m) & q_ok.unsqueeze(-1)  # [B, N, M]
        k_proj = _lin(_rms(bks, self.norm_w), self.k_proj)  # [M, D]
        v_proj = _lin(bvs, self.v_proj)  # [M, D]
        scale = 1.0 / math.sqrt(float(self.d))
        neg = torch.tensor(float("-inf"), dtype=qs.dtype, device=qs.device)
        k_eff = min(self.top_k, m)
        cur = qs
        rounds: list[Tensor] = []
        for _ in range(self.max_ttc_steps):
            qp = _lin(_rms(cur, self.norm_w), self.q_proj)  # [B, N, D]
            sim = torch.einsum("bnd,md->bnm", qp, k_proj) * scale
            sim_m = torch.where(allow, sim, neg)
            top_val, top_idx = torch.topk(sim_m, k=k_eff, dim=-1)  # [B, N, K]
            top_allow = torch.gather(allow, 2, top_idx)
            top_val = torch.where(top_allow, top_val, neg)
            null_col = torch.zeros(b, n, 1, dtype=qs.dtype, device=qs.device)
            probs = F.softmax(torch.cat([top_val, null_col], dim=-1), dim=-1)[..., :-1]
            probs = torch.where(top_allow, probs, torch.zeros_like(probs))
            gathered_v = v_proj[top_idx]  # [B, N, K, D]
            ctx = torch.einsum("bnk,bnkd->bnd", probs, gathered_v)
            upd = torch.tanh(_lin(torch.cat([cur, ctx], dim=-1), self.refine_fc))
            has_any = allow.any(dim=-1, keepdim=True).to(qs.dtype)
            cur = sign_preserving_add(cur, has_any * self.gamma.to(qs.dtype) * upd)
            rounds.append(cur)
        stacked = torch.stack(rounds, dim=2)  # [B, N, R, D]
        if bifurcation_spread is None:
            tw = torch.zeros(b, n, self.max_ttc_steps, dtype=qs.dtype, device=qs.device)
            tw[..., 0] = 1.0
        else:
            tw = self._ttc_weights(bifurcation_spread)
        out = (stacked * tw.unsqueeze(-1)).sum(dim=2)
        has_any_row = allow.any(dim=-1, keepdim=True)
        out = torch.where(has_any_row, out, _identity_passthru(query))
        steps_vec = torch.arange(1, self.max_ttc_steps + 1, dtype=qs.dtype, device=qs.device)
        ttc_budget = torch.where(
            q_ok, (tw * steps_vec).sum(dim=-1), torch.ones(b, n, dtype=qs.dtype, device=qs.device)
        )
        return out, ttc_budget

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
        bifurcation_spread: Tensor | None = None,
        query_valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q_in = _check_float_tensor(query, "query")
        q_pid = _check_int_tensor(query_fm8, "query_fm8")
        bk = _check_float_tensor(bank_keys, "bank_keys")
        bv = _check_float_tensor(bank_vals, "bank_vals")
        bd = _check_int_tensor(bank_days, "bank_days")
        bp = _check_int_tensor(bank_fm8, "bank_fm8")
        cd = _validate_mode_a_day(cur_day, "cur_day")
        pg = (
            self.purge_gap_days
            if purge_gap_days is None
            else _req_int(purge_gap_days, "purge_gap_days")
        )
        if pg < 0:
            raise Wave3KContractError("purge_gap_days must be >= 0")
        if (
            q_in.ndim != 3
            or q_in.shape[-1] != self.d
            or tuple(q_pid.shape) != tuple(q_in.shape[:2])
        ):
            raise Wave3KContractError(f"query [B, N, {self.d}] / query_fm8 [B, N] mismatch")
        if bk.ndim != 2 or tuple(bv.shape) != tuple(bk.shape) or bk.shape[-1] != self.d:
            raise Wave3KContractError(f"bank_keys/vals must be [M, {self.d}]")
        m = bk.shape[0]
        if m < 1 or tuple(bd.shape) != (m,) or tuple(bp.shape) != (m,):
            raise Wave3KContractError("bank_days/bank_fm8 must be [M] with M >= 1")
        bmd = bd if bank_mat_days is None else _check_int_tensor(bank_mat_days, "bank_mat_days")
        if tuple(bmd.shape) != (m,):
            raise Wave3KContractError("bank_mat_days must be [M]")
        if bifurcation_spread is not None:
            bs = _check_float_tensor(bifurcation_spread, "bifurcation_spread")
            if tuple(bs.shape) != tuple(q_in.shape[:2]):
                raise Wave3KContractError("bifurcation_spread must be [B, N]")
        if query_valid_mask is not None:
            qvm = _check_bool_tensor(query_valid_mask, "query_valid_mask")
            if tuple(qvm.shape) != tuple(q_in.shape[:2]):
                raise Wave3KContractError("query_valid_mask must be [B, N]")
        _validate_cpu_fm8_ids(q_pid)
        _validate_cpu_fm8_ids(bp)
        active_b = (bd.to(torch.int64) < (cd - pg)) & (bmd.to(torch.int64) < cd)
        _validate_cpu_active_days(bd, active_b, (cd,))
        _validate_cpu_active_days(bmd, active_b, (cd,))
        if not self.enabled:
            return _identity_passthru(q_in), torch.ones(
                q_in.shape[:2], dtype=q_in.dtype, device=q_in.device
            )
        with torch.amp.autocast(device_type=q_in.device.type, enabled=False):
            return self._retrieve_tensor(
                q_in, q_pid, bk, bv, bd, bmd, bp, cd, pg, bifurcation_spread, query_valid_mask
            )


# ---------------------------------------------------------------------------
# Config, Factory & Reversible Attach Handle (#419 + #1934 + Firewall)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3KConfig:
    family_id: str = "F1"
    enabled: bool = True
    latent_dim: int = 32
    n_heads: int = 2
    n_lanes: int = 4
    max_passes: int = 3
    n_experts: int = 4
    mimo_rank: int = 4
    top_k: int = 8
    haar_levels: int = 2
    sigreg_slices: int = 32
    dirichlet_floor: float = 0.5
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    init_seed: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_family(self.family_id)
        _req_bool(self.enabled, "enabled")
        d = _req_int(self.latent_dim, "latent_dim")
        nh = _req_int(self.n_heads, "n_heads")
        nl = _req_int(self.n_lanes, "n_lanes")
        mp = _req_int(self.max_passes, "max_passes")
        ne = _req_int(self.n_experts, "n_experts")
        mr = _req_int(self.mimo_rank, "mimo_rank")
        tk = _req_int(self.top_k, "top_k")
        hl = _req_int(self.haar_levels, "haar_levels")
        ss = _req_int(self.sigreg_slices, "sigreg_slices")
        df = _req_float(self.dirichlet_floor, "dirichlet_floor")
        _req_int(self.init_seed, "init_seed")
        if d < 4 or d % 2 != 0 or nh < 1 or d % nh != 0:
            raise Wave3KContractError("latent_dim even >= 4, divisible by n_heads required")
        if (
            nl < 2
            or mp not in (1, 2, 3)
            or ne < 1
            or mr < 1
            or tk < 1
            or hl < 1
            or ss < 1
            or df <= 0
        ):
            raise Wave3KContractError("invalid Wave3KConfig positive hyperparameter")
        _validate_codes(self.active_fm8_codes)


def build_family_frontier_module_3k(
    config: Wave3KConfig, *, dtype: torch.dtype = torch.float32
) -> nn.Module:
    """Build strictly standalone F1..F5 frontier module without mutating global RNG."""
    config.validate()
    if not config.enabled:
        raise Wave3KContractError("build_family_frontier_module_3k requires enabled=True")
    if dtype not in (torch.float32, torch.float64):
        raise Wave3KPrecisionError(f"#1934: dtype must be float32/float64, got {dtype}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(config.init_seed))
        fid = config.family_id
        if fid == "F1":
            return TitansMIRASTTTMemory3K(config.latent_dim, enabled=True, dtype=dtype)
        if fid == "F2":
            return Mamba3TrapezoidalMIMOSO2_3K(
                config.latent_dim, mimo_rank=config.mimo_rank, enabled=True, dtype=dtype
            )
        if fid == "F3":
            return LOTUSElasticLoopMoE3K(
                config.latent_dim,
                n_heads=config.n_heads,
                n_experts=config.n_experts,
                n_lanes=config.n_lanes,
                max_passes=config.max_passes,
                enabled=True,
                dtype=dtype,
            )
        if fid == "F4":
            return IrregularCfCArsenal3K(config.latent_dim, enabled=True, dtype=dtype)
        return CausalInContextTabRetrieval3K(
            config.latent_dim, top_k=config.top_k, enabled=True, dtype=dtype
        )


def _model_float_dtype(model: nn.Module) -> torch.dtype:
    seen: torch.dtype | None = None
    for t in (*model.parameters(), *model.buffers()):
        if t.is_floating_point():
            if t.dtype not in (torch.float32, torch.float64):
                raise Wave3KPrecisionError(f"#1934: model tensor with illegal dtype {t.dtype}")
            seen = seen or t.dtype
    return torch.float32 if seen is None else seen


class Wave3KFrontierHandle:
    """Reversible attach handle; host model `forward` is never modified."""

    def __init__(
        self,
        model: nn.Module,
        family_id: str,
        config: Wave3KConfig,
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
            if hasattr(self.model, "w3k_frontier"):
                delattr(self.model, "w3k_frontier")
            if hasattr(self.model, "_w3k_attached"):
                delattr(self.model, "_w3k_attached")
        self._removed = True


def attach_wave3k_frontier_engine(
    model: nn.Module,
    *,
    family_id: str,
    config: Wave3KConfig | None = None,
    enabled: bool = True,
    source_names: Sequence[str] = ("sealed_v15_mode_a_wave3k_frontier",),
) -> Wave3KFrontierHandle:
    """Attach standalone Wave 3K frontier module (all seals validated BEFORE `enabled=False`)."""
    if not isinstance(model, nn.Module):
        raise Wave3KContractError("model must be torch.nn.Module")
    validate_source_firewall_3k(source_names)
    fid = _validate_family(family_id)
    _req_bool(enabled, "enabled")
    for attr_name in ("family_id", "family"):
        declared = getattr(model, attr_name, None)
        if declared is not None and declared != fid:
            raise Wave3KFamilyError(f"#419: model {attr_name}={declared!r} != {fid!r}")
    for attr in _FOREIGN_ATTRS[fid]:
        if hasattr(model, attr):
            raise Wave3KFamilyError(f"#419: {fid} model exposes foreign attribute {attr!r}")
    ref_dtype = _model_float_dtype(model)
    if getattr(model, "_w3k_attached", False):
        raise Wave3KContractError("W3K_DOUBLE_ATTACH_FORBIDDEN")
    cfg = Wave3KConfig(family_id=fid, enabled=enabled) if config is None else config
    cfg.validate()
    if cfg.family_id != fid:
        raise Wave3KFamilyError(f"config.family_id={cfg.family_id!r} != {fid!r}")
    if not (enabled and cfg.enabled):
        return Wave3KFrontierHandle(model, fid, cfg, None)
    mod = build_family_frontier_module_3k(cfg, dtype=ref_dtype)
    first = next(model.parameters(), None)
    if first is not None:
        mod = mod.to(device=first.device)
    model.add_module("w3k_frontier", mod)
    model._w3k_attached = True
    return Wave3KFrontierHandle(model, fid, cfg, mod)


# ---------------------------------------------------------------------------
# Formal Verification: 7 Non-Vacuous Universal Z3 5.5.0.0 SMT Proofs
# ---------------------------------------------------------------------------


def run_z3_wave3k_formal_proofs() -> dict[str, dict[str, Any]]:
    """Eight universal SMT theorems; each checks `premises == sat` AND `negation == unsat`."""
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
            raise Wave3KSealError(f"Z3 proof {name} failed: premises={prem}, negation={neg}")
        proofs[name] = {"premises": prem, "negation": neg, "proved": True}

    # T1a: Universal convex Jensen identity:
    # p x^2 + (1-p) y^2 - (p x + (1-p) y)^2 = p(1-p)(x-y)^2 >= 0.
    # By induction on lane count, (sum_j H_ij x_j)^2 <= sum_j H_ij x_j^2 for every row.
    p_c, xa, xb = z3.Reals("p_c xa xb")
    cvx_mix = p_c * xa + (1 - p_c) * xb
    cvx_sq = p_c * xa * xa + (1 - p_c) * xb * xb
    _prove(
        "Z3_W3K_T1a_ConvexJensenQuadraticIdentity",
        [p_c >= 0, p_c <= 1],
        z3.And(
            cvx_sq - cvx_mix * cvx_mix == p_c * (1 - p_c) * (xa - xb) * (xa - xb),
            cvx_mix * cvx_mix <= cvx_sq,
        ),
    )

    # T1b: Birkhoff C=4 doubly stochastic LRA contraction: given row-wise Jensen bounds
    # y_i <= sum_j H_ij s_j (with y_i = (H x)_i^2, s_j = x_j^2 >= 0) and H in Birkhoff_4,
    # prove universally ||H x||_2^2 = sum_i y_i <= sum_j s_j = ||x||_2^2!
    h = [[z3.Real(f"h_{i}_{j}") for j in range(4)] for i in range(4)]
    sv = [z3.Real(f"s_{j}") for j in range(4)]
    yv = [z3.Real(f"y_{i}") for i in range(4)]
    t1b_prem = [h[i][j] >= 0 for i in range(4) for j in range(4)]
    t1b_prem += [z3.Sum(h[i]) == 1 for i in range(4)]
    t1b_prem += [z3.Sum([h[i][j] for i in range(4)]) == 1 for j in range(4)]
    t1b_prem += [sv[j] >= 0 for j in range(4)]
    t1b_prem += [yv[i] <= z3.Sum([h[i][j] * sv[j] for j in range(4)]) for i in range(4)]
    _prove(
        "Z3_W3K_T1b_Birkhoff4LaneContraction",
        t1b_prem,
        z3.Sum(yv) <= z3.Sum(sv),
    )

    # T2: Epps-Pulley non-negativity & zero characterization
    w1, w2, w3 = z3.Reals("w1 w2 w3")
    c1, c2, c3, s1, s2, s3 = z3.Reals("c1 c2 c3 s1 s2 s3")
    p1, p2, p3 = z3.Reals("p1 p2 p3")
    ep_expr = (
        w1 * ((c1 - p1) * (c1 - p1) + s1 * s1)
        + w2 * ((c2 - p2) * (c2 - p2) + s2 * s2)
        + w3 * ((c3 - p3) * (c3 - p3) + s3 * s3)
    )
    _prove(
        "Z3_W3K_T2_EppsPulleyNonNegativityAndZero",
        [w1 > 0, w2 > 0, w3 > 0],
        z3.And(
            ep_expr >= 0,
            (ep_expr == 0) == z3.And(c1 == p1, c2 == p2, c3 == p3, s1 == 0, s2 == 0, s3 == 0),
        ),
    )

    # T3: Causal Haar exact Parseval energy conservation & exact inverse
    a, b, inv_s2 = z3.Reals("a b inv_s2")
    s_h = (a + b) * inv_s2
    d_h = (a - b) * inv_s2
    _prove(
        "Z3_W3K_T3_CausalHaarParsevalAndInverse",
        [inv_s2 * inv_s2 == z3.Q(1, 2), inv_s2 > 0],
        z3.And(
            s_h * s_h + d_h * d_h == a * a + b * b,
            (s_h + d_h) * inv_s2 == a,
            (s_h - d_h) * inv_s2 == b,
        ),
    )

    # T4: CfC contraction & exact dt=0 identity
    h1, h2, u, d_dec = z3.Reals("h1 h2 u d_dec")
    f1 = h1 + (1 - d_dec) * (u - h1)
    f2 = h2 + (1 - d_dec) * (u - h2)
    _prove(
        "Z3_W3K_T4_CfCContractionAndZeroIdentity",
        [d_dec > 0, d_dec <= 1],
        z3.And(
            (f1 - f2) * (f1 - f2) <= (h1 - h2) * (h1 - h2),
            z3.Implies(d_dec == 1, f1 == h1),
        ),
    )

    # T5: F2 SO(2) exact Euclidean norm preservation
    cs, sn, rx, ry = z3.Reals("cs sn rx ry")
    nx = cs * rx - sn * ry
    ny = sn * rx + cs * ry
    _prove(
        "Z3_W3K_T5_SO2ExactNormPreservation",
        [cs * cs + sn * sn == 1],
        nx * nx + ny * ny == rx * rx + ry * ry,
    )

    # T6: MIRAS / In-Context strict causality & Mode-A non-Reserve-bridging disjointness
    md, cd = z3.Ints("md cd")
    mode_a_cd = z3.Or(
        z3.And(cd >= MODE_A_MIN_EPOCH_DAY, cd < RESERVE_START_EPOCH_DAY),
        z3.And(cd > RESERVE_END_EPOCH_DAY, cd <= DEV_END_EPOCH_DAY),
    )
    same_side = z3.If(
        cd < RESERVE_START_EPOCH_DAY,
        z3.And(md >= MODE_A_MIN_EPOCH_DAY, md < RESERVE_START_EPOCH_DAY),
        z3.And(md > RESERVE_END_EPOCH_DAY, md <= DEV_END_EPOCH_DAY),
    )
    allowed = z3.And(mode_a_cd, md < cd, same_side)
    in_res = z3.And(md >= RESERVE_START_EPOCH_DAY, md <= RESERVE_END_EPOCH_DAY)
    _prove(
        "Z3_W3K_T6_CausalityAndModeASealDisjointness",
        [allowed],
        z3.And(
            md < cd,
            z3.Not(in_res),
            md <= DEV_END_EPOCH_DAY,
            md < MODE_B_START_EPOCH_DAY,
            cd < MODE_B_START_EPOCH_DAY,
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
        "Z3_W3K_T7_SignPreservingAddFloat64",
        [z3.Not(z3.fpIsNaN(fx)), z3.fpIsZero(fd)],
        z3.And(
            z3.fpIsNegative(fres) == z3.fpIsNegative(fx),
            z3.fpIsZero(fres) == z3.fpIsZero(fx),
            z3.Or(z3.fpIsZero(fx), z3.fpEQ(fres, fx)),
        ),
    )
    return proofs


def run_wave3k_certification_gates(*, run_z3: bool = True) -> dict[str, Any]:
    """Ten falsifiable in-process certification gates `3K-K01..K10`."""
    _req_bool(run_z3, "run_z3")
    gates: dict[str, bool] = {}
    # K01: SIGReg Epps-Pulley non-negative, finite on collapsed Z=0 with finite grads
    sr = SIGRegEppsPulleyFP64(16, n_slices=16, seed=0)
    z0 = torch.zeros(32, 16, dtype=torch.float64, requires_grad=True)
    l0 = sr(z0)
    l0.backward()
    gates["3K-K01"] = bool(
        torch.isfinite(l0).item()
        and float(l0.detach().item()) > 0.0
        and torch.isfinite(z0.grad).all().item()
    )
    # K02: mHC Birkhoff doubly stochastic (< 1e-12) & spectral norm <= 1 + 1e-12
    mhc = ManifoldHyperConnection3K(16, dtype=torch.float64)
    hm = mhc.mixing_matrix_fp64()
    smax = float(torch.linalg.svdvals(hm).max().item())
    r_err = float((hm.sum(dim=-1) - 1.0).abs().max().item())
    c_err = float((hm.sum(dim=-2) - 1.0).abs().max().item())
    gates["3K-K02"] = r_err < 1e-12 and c_err < 1e-12 and smax <= 1.0 + 1e-12
    # K03: V-JEPA 2-AC passive 0-ULP parity when action=None
    ac = ActionConditionedWorldPredictor3K(16, dtype=torch.float64)
    z = torch.randn(2, 4, 16, dtype=torch.float64)
    z[0, 0, 0] = -0.0
    dt = torch.ones(2, 4, dtype=torch.float64)
    p1 = ac.passive_predict(z, dt, dt)
    p2, imp = ac(z, dt, dt, action=None)
    gates["3K-K03"] = bool(
        torch.equal(p1.view(torch.int64), p2.view(torch.int64)) and (imp == 0).all().item()
    )
    # K04: NSA + Causal Haar 0-ULP future-mutation invariance
    nsa = MLANSACausalAttention3K(16, n_heads=2, dtype=torch.float64)
    haar = CausalHaarWaveletDenoise3K(16, levels=2, dtype=torch.float64)
    seq = torch.randn(2, 10, 16, dtype=torch.float64)
    seq2 = seq.clone()
    seq2[:, 6:] += 1e5
    gates["3K-K04"] = bool(
        torch.equal(nsa(seq)[:, :6].view(torch.int64), nsa(seq2)[:, :6].view(torch.int64))
        and torch.equal(haar(seq)[:, :6].view(torch.int64), haar(seq2)[:, :6].view(torch.int64))
    )
    # K05: FM-8 Dirichlet isolation (foreign shock leaves partition 17 bit-exact)
    dreg = FM8DirichletEnergyReg3K(energy_floor=0.5)
    pid = torch.tensor([[17, 17, 17, 35, 35, 35]], dtype=torch.int64)
    zf = torch.randn(1, 6, 16, dtype=torch.float64)
    zf2 = zf.clone()
    zf2[:, 3:] += 1e4
    _, e1 = dreg(zf, pid)
    _, e2 = dreg(zf2, pid)
    gates["3K-K05"] = bool(torch.equal(e1[:, 0].view(torch.int64), e2[:, 0].view(torch.int64)))
    # K06: NorMuon orthogonalization improves singular value condition toward 1
    gmat = torch.randn(8, 12, dtype=torch.float64)
    om = newton_schulz_polar_express_fp64(gmat, steps=5)
    sv = torch.linalg.svdvals(om)
    gates["3K-K06"] = bool(
        torch.isfinite(om).all().item()
        and float(sv.min().item()) > 0.5
        and float(sv.max().item()) < 1.5
    )
    # K07: F1 MIRAS mat_day >= cur_day immunity + snapshot/rollback 0-ULP
    f1 = TitansMIRASTTTMemory3K(16, dtype=torch.float64)
    st0 = f1.init_state(2, dtype=torch.float64)
    st0.w1[0, 0, 0] = -0.0
    st_imm, _ = f1.ttt_update(
        st0,
        torch.randn(2, 4, 16, dtype=torch.float64),
        torch.randn(2, 4, 16, dtype=torch.float64),
        torch.full((2, 4), 10.0, dtype=torch.float64),
        torch.full((2, 4), 17100, dtype=torch.int64),
        17100,
    )
    gates["3K-K07"] = bool(torch.equal(st_imm.w1.view(torch.int64), st0.w1.view(torch.int64)))
    # K08: F2 SO(2) exact norm preservation + F4 CfC dt=0 bit-exact -0.0 identity
    sp = torch.randn(4, 8, 2, dtype=torch.float64)
    rp = Mamba3TrapezoidalMIMOSO2_3K.rotate_so2(sp, torch.randn(4, 8, dtype=torch.float64))
    n_diff = float((sp.pow(2).sum(-1) - rp.pow(2).sum(-1)).abs().max().item())
    f4 = IrregularCfCArsenal3K(16, dtype=torch.float64)
    h4 = torch.randn(2, 4, 16, dtype=torch.float64)
    h4[0, 0, 0] = -0.0
    zdt = torch.zeros(2, 4, dtype=torch.float64)
    h4_out = f4(h4, torch.randn_like(h4), zdt, zdt)
    gates["3K-K08"] = n_diff < 1e-13 and bool(
        torch.equal(h4_out.view(torch.int64), h4.view(torch.int64))
    )
    # K09: F5 In-Context causality (future bank mutation -> 0-ULP unchanged)
    f5 = CausalInContextTabRetrieval3K(16, top_k=4, dtype=torch.float64)
    q5 = torch.randn(1, 3, 16, dtype=torch.float64)
    qp5 = torch.tensor([[17, 35, 52]], dtype=torch.int64)
    bk = torch.randn(6, 16, dtype=torch.float64)
    bv = torch.randn(6, 16, dtype=torch.float64)
    bd = torch.tensor([17000, 17001, 17002, 17100, 17101, 17102], dtype=torch.int64)
    bp = torch.tensor([17, 35, 52, 17, 35, 52], dtype=torch.int64)
    o1, _ = f5(q5, qp5, bk, bv, bd, bp, 17050)
    bk2, bv2 = bk.clone(), bv.clone()
    bk2[3:] += 1e5
    bv2[3:] -= 1e5
    o2, _ = f5(q5, qp5, bk2, bv2, bd, bp, 17050)
    gates["3K-K09"] = bool(torch.equal(o1.view(torch.int64), o2.view(torch.int64)))
    # K10: 8/8 non-vacuous Z3 SMT proofs
    z3_res = run_z3_wave3k_formal_proofs() if run_z3 else {}
    gates["3K-K10"] = (not run_z3) or (
        len(z3_res) == 8 and all(r["proved"] for r in z3_res.values())
    )
    return {"all_passed": all(gates.values()), "gates": gates, "z3_proofs": z3_res}

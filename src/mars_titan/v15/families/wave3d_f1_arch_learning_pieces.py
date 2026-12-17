"""Wave 3D Phase-1 Standalone `F1` (`Titans-LMM`) Architectural & Learning Pieces (`#860`).

Strictly standalone `F1` (`#419` — ZERO cross-family mixing!), implementing the 3-Model-Locked
(`Neon #788` + `Carbon #810/#842` + `Codex GPT-6.3 Astra #824`) `BUILD_NOW` core:
  1. `F1ColdStartEGRMSNorm` — Energy-gated per-bank RMSNorm (`cold_start_norm_eps=1e-5`) curing
     the `750x–1,000x` cold-start tail-noise amplification at `mars_titan_3mem_sota.py:1254–1307`.
  2. `F1ContractiveDeltaProduct2` — Per-FM-8-isolated, CSOS-consistent 2-factor Householder Gated
     DeltaProduct memory update (`0` `solve_ex`/cuSOLVER, guaranteed `||T||_2 <= 1 - alpha < 1`).
  3. `F1LiquidityWeightedDiffCSSSA2` — Multi-head (`H=4, d_h=32`) `Pre-LN` + `QK-Norm` Differential
     Cross-Sectional Landmark Attention (`O(N L D)`, causal liquidity-precision pooling curing
     `29:1` micro-cap takeover at `N=15,000`, head sigmoid gate, `CompleteP` `1/L` scale, FM-8
     `0-ULP` isolation).
  4. `F1FrobeniusResidualRankBudget` — `#842 Law 4` / `#824 §4.5` `O(ND)` zero-SVD Frobenius
     residual rank-budget envelope (`PR(H') >= ((1-rho)/(1+rho))^4 PR(H) >= 0.6701 * PR(H)`).
  5. `F1FullSpectralWeightGuard` — Zero-sync FP64 repeated-Gram-squaring spectral clamp
     (`sigma_1 <= 2.0`) covering `w_gate`/`w_up`/`w_down`/`landmark_`/`contrast_proj` (`0.00%`
     distortion on healthy weights, `0` SVD, `0` host syncs).
  6. `PythagoreanOrthoLossA` — `#810 CARBON-P0-02` exact Pythagorean market/cross-sectional
     gradient decoupling (`stop_grad` trunk summary predicts market mean `mu_bar_t`, trunk trained
     strictly on demeaned `tilde_mu` vs `tilde_y` -> `0.000` rank-1 market-shock trunk gradient
     noise while `100%` strictly proper for raw `E[Y | F_t]`) + adaptive `core_k` (`CARBON-P0-01`).
  7. `VolOrthogonalPrivateLeverageEpistemicHead` — `#842 Law 5` / `#824 §8.5` private frozen
     `8`-dim matured ridge leverage residualized OOF against `(log_sigma, log_liq, coverage)`
     (`0` forward linear solves, `0-XOR` detached trunk, strict dual `AURC_total` &
     `AURC_within_vol` acceptance gate).

Hard Invariants Enforced Throughout:
  - Strict IEEE-754 FP32/FP64 (`0` TF32/BF16/FP16/FP8; `autocast(enabled=False)`).
  - Strictly `O(N)` / `O(N L D)` / `O(N H d_h^2)` up to `N = 15,000` (`0` `[N, N]` tensors).
  - `0` hot host syncs (`.item`/`.cpu`/`.numpy`/`.tolist`/`.nonzero`) and `0` `solve*`/`svd*`
    inside any `forward()` (`100%` `CUDAGraph`-capturable).
  - Exact `0-ULP` OFF reversibility (`enabled=False` -> `0` layers/buffers allocated, `0` global
    PyTorch RNG draws, bit-identical tensor passthrough).
  - Exact `0-ULP` FM-8 cross-partition isolation (`FM8_LEGAL_CODES`) and `0` bare `assert`s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

FAMILY_CODE: str = "F1"
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_CODE_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
_F1_BATCHENSEMBLE_ADAPTER_LEAVES: frozenset[str] = frozenset(
    {"r_in", "r_mid", "r_out", "s_in", "s_mid", "s_out", "r1", "r2", "s1", "s2", "tabm_r", "tabm_s"}
)
_F1_MUON_EXCLUDED_PATH_SEGS: frozenset[str] = frozenset(
    {
        "delta_mem",
        "memory_bank",
        "neuromod_memory",
        "mem_fast",
        "mem_med",
        "mem_slow",
        "memory_router",
        "router",
        "sn_h",
        "titans_mem",
        "hrr_mem",
    }
)
DEFAULT_F1_SPECTRAL_TOKENS: tuple[str, ...] = (
    "fusion_proj",
    "target_encoder",
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "q1_proj",
    "q2_proj",
    "gate_proj",
    "w_gate",
    "w_up",
    "w_down",
    "landmark_",
    "contrast_proj",
    "scr_proj",
)
F1_ROLE_MUON_HIDDEN: str = "f1_muon_hidden"
F1_ROLE_ZERO_INIT_GATES_AND_HEADS: str = "f1_zero_init_gates_and_heads"
F1_ROLE_NO_DECAY: str = "f1_scalars_spheres_norms_biases_no_decay"
F1_VALID_PARAM_ROLES: tuple[str, ...] = (
    F1_ROLE_MUON_HIDDEN,
    F1_ROLE_ZERO_INIT_GATES_AND_HEADS,
    F1_ROLE_NO_DECAY,
)


def _tag_param_role(param: nn.Parameter, role: str) -> nn.Parameter:
    """Attach explicit `INV-156/157` optimizer role tag onto an `nn.Parameter` (`0` heuristics)."""
    if role not in F1_VALID_PARAM_ROLES:
        raise ValueError(f"UNKNOWN_F1_PARAM_ROLE: {role!r} not in {F1_VALID_PARAM_ROLES}")
    param._v15_param_role = role  # type: ignore[attr-defined]
    return param


class StandaloneFamilyViolationError(ValueError):
    """Raised on any attempt to mix F1 pieces with another family (`#419`)."""


class StrictFP32ViolationError(TypeError):
    """Raised when any low-precision dtype (`fp16`/`bf16`/`fp8`) enters an F1 piece (`#1934`)."""


def validate_f1_standalone(family: str) -> str:
    """Fail-closed `#419` guard ensuring these pieces are bound exclusively to standalone `F1`."""
    code = str(family).strip().upper()
    if code != FAMILY_CODE:
        raise StandaloneFamilyViolationError(
            f"WAVE3D_F1_STANDALONE_ONLY: expected family='F1', got {family!r}"
        )
    return code


def _reject_low_precision_dtype(t: Tensor, name: str) -> None:
    """Fail-closed `#1934` guard forbidding FP16/BF16/FP8/non-floating inputs."""
    if not isinstance(t, Tensor):
        raise StrictFP32ViolationError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise StrictFP32ViolationError(
            f"STRICT_IEEE_FP32_FP64_ONLY: {name} has forbidden dtype={t.dtype}"
        )


def _validate_fm8_codes(codes: tuple[int, ...] | Any) -> tuple[int, ...]:
    """Fail-closed canonical FM-8 allowlist validator (`P0-F1-01`)."""
    if isinstance(codes, (str, bytes)) or not hasattr(codes, "__iter__"):
        raise ValueError(f"INVALID_FM8_CODES: expected iterable of legal codes, got {codes!r}")
    raw = list(codes)
    if not raw:
        raise ValueError("INVALID_FM8_CODES: active_fm8_codes must be non-empty")
    out: list[int] = []
    for c in raw:
        if isinstance(c, bool) or not isinstance(c, int):
            raise ValueError(
                f"INVALID_FM8_CODES: FM-8 code must be a non-bool int, got {c!r} "
                f"({type(c).__name__})"
            )
        if c not in _FM8_LEGAL_CODE_SET:
            raise ValueError(
                f"INVALID_FM8_CODES: code {c!r} not in canonical FM8_LEGAL_CODES={FM8_LEGAL_CODES}"
            )
        out.append(c)
    if len(set(out)) != len(out):
        raise ValueError(f"INVALID_FM8_CODES: duplicate FM-8 partition codes in {tuple(out)}")
    return tuple(out)


def _resolve_valid_1d(
    n_rows: int,
    device: torch.device,
    valid_mask: Tensor | None,
    extra_finite: Tensor | None = None,
) -> Tensor:
    """Build 1-D boolean validity mask `[N]` without host syncs or quadratic broadcasting."""
    ok = torch.ones((n_rows,), device=device, dtype=torch.bool)
    if extra_finite is not None:
        if extra_finite.ndim == 1:
            if int(extra_finite.shape[0]) != n_rows:
                raise ValueError(
                    f"FINITE_SHAPE_MISMATCH: expected ({n_rows},), got {tuple(extra_finite.shape)}"
                )
            ok = ok & torch.isfinite(extra_finite)
        else:
            if int(extra_finite.shape[0]) != n_rows:
                raise ValueError(
                    f"FINITE_SHAPE_MISMATCH: expected leading dim {n_rows}, "
                    f"got {tuple(extra_finite.shape)}"
                )
            ok = ok & torch.isfinite(extra_finite).reshape(n_rows, -1).all(dim=-1)
    if valid_mask is not None:
        if valid_mask.dtype != torch.bool:
            raise TypeError(f"VALID_MASK_DTYPE_ERROR: expected torch.bool, got {valid_mask.dtype}")
        if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_rows:
            raise ValueError(
                f"VALID_MASK_SHAPE_MISMATCH: expected ({n_rows},), got {tuple(valid_mask.shape)}"
            )
        ok = ok & valid_mask.to(device=device)
    return ok


def validate_fm8_partition_ids_strict(
    fm8_partition_ids: Tensor,
    *,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
    allow_negative_sentinel: bool = False,
) -> Tensor:
    """Pre-capture fail-closed validator rejecting illegal FM-8 partition codes."""
    codes = _validate_fm8_codes(active_fm8_codes)
    if fm8_partition_ids.ndim != 1:
        raise ValueError(
            f"FM8_PID_SHAPE_MISMATCH: expected 1D (N,), got {tuple(fm8_partition_ids.shape)}"
        )
    if fm8_partition_ids.is_floating_point() or fm8_partition_ids.dtype == torch.bool:
        raise TypeError(
            f"FM8_PID_DTYPE_ERROR: expected integer tensor, got {fm8_partition_ids.dtype}"
        )
    pid = fm8_partition_ids.to(dtype=torch.int64)
    legal = torch.zeros_like(pid, dtype=torch.bool)
    for code in codes:
        legal = legal | (pid == int(code))
    if allow_negative_sentinel:
        legal = legal | (pid < 0)
    if bool((~legal).any()):
        suffix = " or < 0 sentinel" if allow_negative_sentinel else ""
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_CODE: all partition IDs must belong to {codes}{suffix}"
        )
    return pid


def _resolve_pid_1d(
    n_rows: int,
    device: torch.device,
    fm8_partition_ids: Tensor | None,
    active_fm8_codes: tuple[int, ...],
) -> tuple[Tensor, tuple[int, ...], Tensor]:
    """Resolve 1-D int64 partition IDs `[N]`, active codes, and `legal_pid` (`0` host syncs).

    Strictly pure device tensor masking (`0` `bool(tensor)`, `0` `.item()` in BOTH eager CUDA and
    CUDAGraph capture, closing `G2`). Any unrecognized or negative sentinel partition ID receives
    `legal_pid=False` (`0-ULP` row isolation / passthrough). Validate ingress partition IDs
    explicitly at data/segment boundaries via `validate_fm8_partition_ids_strict(...)`.
    """
    if fm8_partition_ids is None:
        default_code = int(active_fm8_codes[0])
        return (
            torch.full((n_rows,), default_code, device=device, dtype=torch.int64),
            (default_code,),
            torch.ones((n_rows,), device=device, dtype=torch.bool),
        )
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
        raise ValueError(
            f"FM8_PID_SHAPE_MISMATCH: expected ({n_rows},), got {tuple(fm8_partition_ids.shape)}"
        )
    if fm8_partition_ids.is_floating_point() or fm8_partition_ids.dtype == torch.bool:
        raise TypeError(
            f"FM8_PID_DTYPE_ERROR: expected integer tensor, got {fm8_partition_ids.dtype}"
        )
    pid = fm8_partition_ids.to(device=device, dtype=torch.int64)
    legal = torch.zeros((n_rows,), device=device, dtype=torch.bool)
    for code in active_fm8_codes:
        legal = legal | (pid == int(code))
    return pid, active_fm8_codes, legal


class _StrictFP32Linear(nn.Module):
    """Strict IEEE-754 FP32/FP64 linear layer (`autocast(enabled=False)`, optional zero-init)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        zero_init: bool = False,
        weight_role: str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        resolved_role = (
            weight_role
            if weight_role is not None
            else (F1_ROLE_ZERO_INIT_GATES_AND_HEADS if zero_init else F1_ROLE_MUON_HIDDEN)
        )
        self.weight = _tag_param_role(
            nn.Parameter(torch.empty((self.out_features, self.in_features))),
            resolved_role,
        )
        self.bias: nn.Parameter | None = (
            _tag_param_role(nn.Parameter(torch.zeros((self.out_features,))), F1_ROLE_NO_DECAY)
            if bias
            else None
        )
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            bound = 1.0 / math.sqrt(max(1, self.in_features))
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "_StrictFP32Linear.x")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = self.weight.to(device=x.device, dtype=x.dtype)
            b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)


class _StrictFP32RMSNorm(nn.Module):
    """Strict FP64-accumulated RMSNorm returning exact input dtype (`0` TF32/BF16)."""

    def __init__(self, dim: int, *, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = _tag_param_role(nn.Parameter(torch.ones((self.dim,))), F1_ROLE_NO_DECAY)

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "_StrictFP32RMSNorm.x")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x64 = x.to(dtype=torch.float64)
            ok = torch.isfinite(x64)
            x_safe = torch.where(ok, x64, torch.zeros_like(x64))
            rms = torch.sqrt(x_safe.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            w64 = self.weight.to(device=x.device, dtype=torch.float64)
            out = (x_safe / rms) * w64
            return torch.where(ok, out, torch.zeros_like(out)).to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# 1. `F1ColdStartEGRMSNorm` (`#788 F1-NORM-1` + `#810`)
# ---------------------------------------------------------------------------


class F1ColdStartEGRMSNorm(nn.Module):
    """Energy-gated RMSNorm (`cold_start_norm_eps=1e-5`) eliminating `1,000x` cold-start spikes.

    Computes `EG-RMSNorm(v) = (||v||_2 / (||v||_2 + tau)) * RMSNorm(v)` with FP64 norm
    accumulation and bounded smooth `tau in (tau_min, tau_max)`.
      - At cold start (`||v||_2 = 0.015`, `D = 128`, `tau = 0.5`): `||out||_2 <= (sqrt(D)/tau)||v||`
        (`~0.13` instead of `11.31` — `87x` quieter, finite Lipschitz bound everywhere!).
      - At `v == 0`: emits exact `0.0` output with finite Lipschitz slope `1/(tau+sqrt(eps))`.
      - When `enabled=False`: allocates ZERO parameters (`0` RNG draws) and returns `x` bit-exact!
    """

    def __init__(
        self,
        dim: int,
        *,
        cold_start_norm_eps: float = 1e-5,
        tau_init: float = 0.5,
        tau_min: float = 0.1,
        tau_max: float = 5.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if int(dim) < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if not (math.isfinite(cold_start_norm_eps) and cold_start_norm_eps > 0.0):
            raise ValueError(f"cold_start_norm_eps must be finite > 0, got {cold_start_norm_eps}")
        if not (tau_min > 0.0 and tau_max > tau_min and tau_min < tau_init < tau_max):
            raise ValueError(
                f"Require 0 < tau_min < tau_init < tau_max, got {(tau_min, tau_init, tau_max)}"
            )
        self.dim = int(dim)
        self.cold_start_norm_eps = float(cold_start_norm_eps)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.enabled = bool(enabled)
        if self.enabled:
            self.weight: nn.Parameter | None = _tag_param_role(
                nn.Parameter(torch.ones((self.dim,))), F1_ROLE_NO_DECAY
            )
            frac = (float(tau_init) - self.tau_min) / (self.tau_max - self.tau_min)
            logit_init = math.log(frac / (1.0 - frac))
            self.tau_raw: nn.Parameter | None = _tag_param_role(
                nn.Parameter(torch.tensor(logit_init, dtype=torch.float32)), F1_ROLE_NO_DECAY
            )
        else:
            self.weight = None
            self.tau_raw = None

    def effective_tau(self) -> Tensor:
        """Return smooth bounded `tau in (tau_min, tau_max)` as a device scalar."""
        if not self.enabled or self.tau_raw is None:
            return torch.tensor(0.0, dtype=torch.float64)
        t_raw = self.tau_raw.to(dtype=torch.float64)
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(t_raw)

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "F1ColdStartEGRMSNorm.x")
        if not self.enabled:
            return x
        if x.ndim < 1 or int(x.shape[-1]) != self.dim:
            raise ValueError(
                f"EGRMSNORM_DIM_MISMATCH: expected >=1D with last dim {self.dim}, "
                f"got {tuple(x.shape)}"
            )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x64 = x.to(dtype=torch.float64)
            ok = torch.isfinite(x64)
            x_s = torch.where(ok, x64, torch.zeros_like(x64))
            sq_sum = (x_s * x_s).sum(dim=-1, keepdim=True)
            norm_2 = torch.sqrt(sq_sum + self.cold_start_norm_eps)
            rms = torch.sqrt(sq_sum / float(self.dim) + self.cold_start_norm_eps)
            tau64 = self.effective_tau().to(device=x.device, dtype=torch.float64)
            g_energy = norm_2 / (norm_2 + tau64)
            w64 = (
                self.weight.to(device=x.device, dtype=torch.float64)
                if self.weight is not None
                else 1.0
            )
            out = g_energy * (x_s / rms) * w64
            return torch.where(ok, out, torch.zeros_like(out)).to(dtype=x.dtype)


class F1PeriLNSwiGLUBlock(nn.Module):
    """`Peri-LN` `SwiGLU` trunk block with `CompleteP` `1/L` scaling (`#788/#810 C-788-A`).

    Computes:
      `h' = h + (1 / L_blocks) * gamma * RMSNorm_post(SwiGLU(RMSNorm_pre(h)))`
    Bounding sublayer magnitude unconditionally regardless of internal `SwiGLU` quadratic spikes.
    When `enabled=False`: allocates ZERO parameters (`0` RNG draws) and returns `h` bit-exact!
    """

    def __init__(
        self,
        dim: int = 128,
        *,
        expansion: float = 2.0,
        multiple_of: int = 8,
        complete_p_num_blocks: int = 2,
        layer_scale_init: float = 0.5,
        norm_eps: float = 1e-5,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if int(complete_p_num_blocks) < 1:
            raise ValueError(f"complete_p_num_blocks must be >= 1, got {complete_p_num_blocks}")
        self.dim = int(dim)
        self.complete_p_scale = 1.0 / float(int(complete_p_num_blocks))
        self.enabled = bool(enabled)
        raw_h = max(int(multiple_of), int(round(float(dim) * float(expansion) * 2.0 / 3.0)))
        self.hidden_ff = ((raw_h + int(multiple_of) - 1) // int(multiple_of)) * int(multiple_of)
        if self.enabled:
            self.pre_norm: _StrictFP32RMSNorm | None = _StrictFP32RMSNorm(self.dim, eps=norm_eps)
            self.post_norm: _StrictFP32RMSNorm | None = _StrictFP32RMSNorm(self.dim, eps=norm_eps)
            self.w_gate: _StrictFP32Linear | None = _StrictFP32Linear(
                self.dim, self.hidden_ff, bias=False
            )
            self.w_up: _StrictFP32Linear | None = _StrictFP32Linear(
                self.dim, self.hidden_ff, bias=False
            )
            self.w_down: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_ff, self.dim, bias=False
            )
            self.layer_scale: nn.Parameter | None = _tag_param_role(
                nn.Parameter(torch.full((self.dim,), float(layer_scale_init), dtype=torch.float32)),
                F1_ROLE_NO_DECAY,
            )
        else:
            self.pre_norm = None
            self.post_norm = None
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.layer_scale = None

    def forward(self, h: Tensor, *, valid_mask: Tensor | None = None) -> Tensor:
        _reject_low_precision_dtype(h, "F1PeriLNSwiGLUBlock.h")
        if not self.enabled:
            return h
        if h.ndim < 1 or int(h.shape[-1]) != self.dim:
            raise ValueError(
                f"PERI_FFN_DIM_MISMATCH: expected >=1D with last dim {self.dim}, "
                f"got {tuple(h.shape)}"
            )
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            if (
                self.pre_norm is None
                or self.post_norm is None
                or self.w_gate is None
                or self.w_up is None
                or self.w_down is None
                or self.layer_scale is None
            ):
                return h
            if valid_mask is not None:
                if h.ndim != 2:
                    raise ValueError(
                        f"PERI_FFN_VALID_MASK_REQUIRES_2D: got h.shape={tuple(h.shape)}"
                    )
                ok = _resolve_valid_1d(int(h.shape[0]), h.device, valid_mask, extra_finite=h)
                h_in = torch.where(ok[:, None], h, torch.zeros_like(h))
                hn = self.pre_norm(h_in)
                ff = self.w_down(F.silu(self.w_gate(hn)) * self.w_up(hn))
                ff_post = self.post_norm(ff)
                ls = self.layer_scale.to(device=h.device, dtype=h.dtype)
                out = h + (self.complete_p_scale * ls) * ff_post
                return torch.where(ok[:, None], out, h)
            hn = self.pre_norm(h)
            ff = self.w_down(F.silu(self.w_gate(hn)) * self.w_up(hn))
            ff_post = self.post_norm(ff)
            ls = self.layer_scale.to(device=h.device, dtype=h.dtype)
            return h + (self.complete_p_scale * ls) * ff_post


# ---------------------------------------------------------------------------
# 2. `F1ContractiveDeltaProduct2` (`#788 F1-MEM-3` + `#810 [P0-F1-04]`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1DeltaProduct2Config:
    """Configuration for CSOS-consistent contractive 2-factor Gated DeltaProduct memory."""

    hidden_dim: int = 128
    num_heads: int = 4
    n_factors: int = 2
    alpha_min: float = 0.02
    alpha_max: float = 0.50
    alpha_init: float = 0.12
    beta_max: float = 1.80
    beta_init: float = 0.60
    theta_max: float = 0.80
    theta_init: float = 0.20
    huber_delta: float = 2.0
    yaad_delta: float = 4.0
    m_max_frob: float = 8.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.hidden_dim < 4 or self.num_heads < 1 or self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} must be divisible by num_heads={self.num_heads}"
            )
        if self.n_factors < 1 or self.n_factors > 4:
            raise ValueError(f"n_factors must be in [1, 4], got {self.n_factors}")
        if not (0.0 < self.alpha_min < self.alpha_init < self.alpha_max < 1.0):
            raise ValueError("Require 0 < alpha_min < alpha_init < alpha_max < 1")
        if not (0.0 < self.beta_init < self.beta_max < 2.0):
            raise ValueError(
                f"Lyapunov contraction requires 0 < beta_init < beta_max < 2.0; got {self.beta_max}"
            )
        if not (0.0 < self.theta_init < self.theta_max):
            raise ValueError("Require 0 < theta_init < theta_max")
        if self.m_max_frob <= 0.0 or self.huber_delta <= 0.0 or self.yaad_delta <= 0.0:
            raise ValueError("m_max_frob, huber_delta, yaad_delta must be > 0")
        object.__setattr__(self, "active_fm8_codes", _validate_fm8_codes(self.active_fm8_codes))


class F1ContractiveDeltaProduct2(nn.Module):
    """Per-FM-8 CSOS-consistent contractive 2-factor Gated DeltaProduct memory (`0` `solve_ex`).

    Mathematical Guarantees:
      - Exact per-FM-8 state partitioning `[P, H, d_h, d_h]` (`0-ULP` cross-partition isolation;
        empty partitions stay frozen bit-for-bit without spurious decay).
      - CSOS-demeaned keys `k_hat` (`||k_hat||_2 <= 1`) and values `v_c` inside every FM-8
        partition -> eliminates the market-mean decay inversion & crash freeze of proximal
        `(I + theta G)^-1` solves.
      - Zero `torch.linalg.solve*` / cuSOLVER calls (`100%` `CUDAGraph`-capturable pure `einsum`).
      - Strict post-scaling clamp `beta_eff in [0, beta_max]` with `beta_max < 2.0` guarantees
        every frozen-weight linear erasure operator `T_r = (1 - alpha_r) * (I - beta_eff * G_r)`
        satisfies `||T_r||_2 <= (1 - alpha_r) < 1.0` unconditionally (allowing negative eigenvalues
        in `(1 - beta_max, 0)` for regime-inversion flips; note the full nonlinear Huber/Yaad map
        has state-dependent `omega_r(M)` Jacobian terms, globally bounded by `m_max_frob`).
      - All memory projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `read_gate`) are routed
        off Muon into AdamW decay (`G5`), preserving memory stability.
      - When `enabled=False`: allocates ZERO layers/parameters (`0` RNG draws) and passes `x` &
        `state` through bit-exact (`0-ULP`).
    """

    def __init__(self, config: F1DeltaProduct2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F1DeltaProduct2Config()
        self.hidden_dim = int(self.config.hidden_dim)
        self.num_heads = int(self.config.num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.n_factors = int(self.config.n_factors)
        self.active_fm8_codes = _validate_fm8_codes(self.config.active_fm8_codes)
        self.n_partitions = len(self.active_fm8_codes)
        self.enabled = bool(self.config.enabled)

        if self.enabled:
            # Memory projections strictly excluded from Muon (`#1003 G5` memory-exclusion contract)
            self.q_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim,
                self.hidden_dim,
                bias=False,
                weight_role=F1_ROLE_ZERO_INIT_GATES_AND_HEADS,
            )
            self.k_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim,
                self.hidden_dim,
                bias=False,
                weight_role=F1_ROLE_ZERO_INIT_GATES_AND_HEADS,
            )
            self.v_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim,
                self.hidden_dim,
                bias=False,
                weight_role=F1_ROLE_ZERO_INIT_GATES_AND_HEADS,
            )
            self.out_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim, self.hidden_dim, bias=False, zero_init=True
            )
            self.read_eg_norm: F1ColdStartEGRMSNorm | None = F1ColdStartEGRMSNorm(
                self.hidden_dim, enabled=True
            )
            self.read_gate: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim, self.hidden_dim, bias=True, zero_init=True
            )
            # Householder reflection vectors for distinct key-subspace factors (`||Q_r||_2 == 1`)
            u_init = torch.zeros((self.n_factors, self.num_heads, self.head_dim))
            for r in range(self.n_factors):
                u_init[r, :, r % self.head_dim] = 1.0
            self.householder_u: nn.Parameter | None = _tag_param_role(
                nn.Parameter(u_init), F1_ROLE_NO_DECAY
            )

            a_f = (self.config.alpha_init - self.config.alpha_min) / (
                self.config.alpha_max - self.config.alpha_min
            )
            b_f = self.config.beta_init / self.config.beta_max
            t_f = self.config.theta_init / self.config.theta_max
            self.alpha_logit: nn.Parameter | None = _tag_param_role(
                nn.Parameter(
                    torch.full((self.num_heads,), math.log(a_f / (1.0 - a_f)), dtype=torch.float32)
                ),
                F1_ROLE_NO_DECAY,
            )
            self.beta_logit: nn.Parameter | None = _tag_param_role(
                nn.Parameter(
                    torch.full(
                        (self.n_factors, self.num_heads),
                        math.log(b_f / (1.0 - b_f)),
                        dtype=torch.float32,
                    )
                ),
                F1_ROLE_NO_DECAY,
            )
            self.theta_logit: nn.Parameter | None = _tag_param_role(
                nn.Parameter(
                    torch.full(
                        (self.n_factors, self.num_heads),
                        math.log(t_f / (1.0 - t_f)),
                        dtype=torch.float32,
                    )
                ),
                F1_ROLE_NO_DECAY,
            )
        else:
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
            self.out_proj = None
            self.read_eg_norm = None
            self.read_gate = None
            self.householder_u = None
            self.alpha_logit = None
            self.beta_logit = None
            self.theta_logit = None

    def init_state(
        self,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Allocate clean zero-initialized `[P, H, d_h, d_h]` FP32/FP64 memory state."""
        if dtype not in (torch.float32, torch.float64):
            raise StrictFP32ViolationError(f"State dtype must be FP32/FP64, got {dtype}")
        return torch.zeros(
            (self.n_partitions, self.num_heads, self.head_dim, self.head_dim),
            device=device,
            dtype=dtype,
        )

    def _validate_state(self, state: Tensor) -> None:
        _reject_low_precision_dtype(state, "F1ContractiveDeltaProduct2.state")
        exp = (self.n_partitions, self.num_heads, self.head_dim, self.head_dim)
        if tuple(state.shape) != exp:
            raise ValueError(f"STATE_SHAPE_MISMATCH: expected {exp}, got {tuple(state.shape)}")

    def read(
        self,
        x: Tensor,
        state: Tensor,
        *,
        weights: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Read per-FM-8 CSOS memory causally (`O(N H d_h^2)`, `0` syncs, `0-ULP` OFF)."""
        _reject_low_precision_dtype(x, "F1ContractiveDeltaProduct2.read.x")
        if not self.enabled:
            return x
        self._validate_state(state)
        if x.ndim != 2 or int(x.shape[1]) != self.hidden_dim:
            raise ValueError(f"Expected x shape [N, {self.hidden_dim}], got {tuple(x.shape)}")
        n_a = int(x.shape[0])
        if n_a == 0:
            return x
        if (
            self.q_proj is None
            or self.out_proj is None
            or self.read_eg_norm is None
            or self.read_gate is None
        ):
            return x
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            dev = x.device
            ok = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=x)
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok & legal_pid
            if weights is not None:
                _reject_low_precision_dtype(weights, "F1ContractiveDeltaProduct2.read.weights")
                if weights.ndim != 1 or int(weights.shape[0]) != n_a:
                    raise ValueError(f"WEIGHTS_SHAPE_MISMATCH: expected ({n_a},)")
                w_raw = weights.to(device=dev, dtype=torch.float64)
                ok = ok & torch.isfinite(w_raw) & (w_raw > 0.0)
                w_base = torch.where(ok, w_raw, torch.zeros_like(w_raw))
            else:
                w_base = ok.to(dtype=torch.float64)

            x_safe = torch.where(ok[:, None], x, torch.zeros_like(x))
            x64 = x_safe.to(dtype=torch.float64)
            q_lin = self.q_proj(x_safe).view(n_a, self.num_heads, self.head_dim)
            q64 = q_lin.to(dtype=torch.float64)
            st64 = state.to(device=dev, dtype=torch.float64)
            raw_read = torch.zeros(
                (n_a, self.num_heads, self.head_dim), device=dev, dtype=torch.float64
            )
            x_cs64 = torch.zeros((n_a, self.hidden_dim), device=dev, dtype=torch.float64)
            for p_idx, code in enumerate(codes):
                pm = (pid == int(code)) & ok
                w_p = torch.where(pm, w_base, torch.zeros_like(w_base))
                c_p = w_p / w_p.sum().clamp_min(1e-18)
                # Per-FM-8 CSOS centering of query `q64` & gate input `x64` (`#905 F1-CARBON-P0-01`)
                q_bar = torch.einsum("n,nhd->hd", c_p, q64)
                q_c = torch.where(pm[:, None, None], q64 - q_bar[None, :, :], 0.0)
                q_hat_p = q_c / torch.sqrt(q_c.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
                r_p = torch.einsum("nhd,hkd->nhk", q_hat_p, st64[p_idx])
                raw_read = torch.where(pm[:, None, None], r_p, raw_read)
                x_bar = torch.einsum("n,nd->d", c_p, x64)
                x_cs64 = torch.where(pm[:, None], x64 - x_bar[None, :], x_cs64)

            mem_vec = self.read_eg_norm(raw_read.to(dtype=x.dtype).reshape(n_a, self.hidden_dim))
            rg = torch.sigmoid(self.read_gate(x_cs64.to(dtype=x.dtype)))
            delta = self.out_proj(rg * mem_vec)
            return torch.where(ok[:, None], x + delta, x)

    def step_matured(
        self,
        x_origin: Tensor,
        v_matured: Tensor,
        state: Tensor,
        *,
        weights: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        lr_ratio: float = 1.0,
    ) -> Tensor:
        """Update per-FM-8 memory strictly from matured `(x_origin, v_matured)` (`0` `solve_ex`)."""
        _reject_low_precision_dtype(x_origin, "F1ContractiveDeltaProduct2.x_origin")
        _reject_low_precision_dtype(v_matured, "F1ContractiveDeltaProduct2.v_matured")
        self._validate_state(state)
        if not self.enabled:
            return state
        if x_origin.ndim != 2 or int(x_origin.shape[1]) != self.hidden_dim:
            raise ValueError(
                f"Expected x_origin shape [N, {self.hidden_dim}], got {tuple(x_origin.shape)}"
            )
        if tuple(v_matured.shape) != tuple(x_origin.shape):
            raise ValueError(
                f"v_matured shape {tuple(v_matured.shape)} != x_origin {tuple(x_origin.shape)}"
            )
        lr_r = float(lr_ratio)
        if not (math.isfinite(lr_r) and lr_r >= 0.0):
            raise ValueError(f"lr_ratio must be finite >= 0, got {lr_ratio}")
        n_a = int(x_origin.shape[0])
        if n_a == 0:
            return state
        if (
            self.k_proj is None
            or self.v_proj is None
            or self.householder_u is None
            or self.alpha_logit is None
            or self.beta_logit is None
            or self.theta_logit is None
        ):
            return state

        with torch.amp.autocast(device_type=x_origin.device.type, enabled=False):
            dev = x_origin.device
            ok_x = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=x_origin)
            ok = ok_x & torch.isfinite(v_matured).all(dim=-1)
            if weights is not None:
                _reject_low_precision_dtype(weights, "F1ContractiveDeltaProduct2.weights")
                if weights.ndim != 1 or int(weights.shape[0]) != n_a:
                    raise ValueError(
                        f"WEIGHTS_SHAPE_MISMATCH: expected ({n_a},), got {tuple(weights.shape)}"
                    )
                w_raw = weights.to(device=dev, dtype=torch.float64)
                ok = ok & torch.isfinite(w_raw) & (w_raw > 0.0)
                w_base = torch.where(ok, w_raw, torch.zeros_like(w_raw))
            else:
                w_base = ok.to(dtype=torch.float64)

            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok & legal_pid
            w_base = torch.where(ok, w_base, torch.zeros_like(w_base))
            x_safe = torch.where(ok[:, None], x_origin, torch.zeros_like(x_origin))
            v_safe = torch.where(ok[:, None], v_matured, torch.zeros_like(v_matured))
            k64 = self.k_proj(x_safe).view(n_a, self.num_heads, self.head_dim).to(torch.float64)
            v64 = self.v_proj(v_safe).view(n_a, self.num_heads, self.head_dim).to(torch.float64)

            alpha_tot = self.config.alpha_min + (
                self.config.alpha_max - self.config.alpha_min
            ) * torch.sigmoid(self.alpha_logit.to(device=dev, dtype=torch.float64))
            decay_factor = (1.0 - alpha_tot).pow(1.0 / float(self.n_factors))  # [H] in (0, 1)
            beta_base = self.config.beta_max * torch.sigmoid(
                self.beta_logit.to(device=dev, dtype=torch.float64)
            )
            # Strictly post-scaling clamp `<= beta_max < 2.0` -> unconditional contraction!
            beta_eff = (beta_base * lr_r).clamp(0.0, self.config.beta_max)  # [R, H]
            theta_eff = (
                self.config.theta_max
                * torch.sigmoid(self.theta_logit.to(device=dev, dtype=torch.float64))
                * min(lr_r, 4.0)
            ).clamp(0.0, self.config.theta_max)  # [R, H]

            u64 = self.householder_u.to(device=dev, dtype=torch.float64)
            u_hat = u64 / torch.sqrt(u64.pow(2).sum(dim=-1, keepdim=True) + 1e-12)  # [R, H, d_h]

            st64 = state.to(device=dev, dtype=torch.float64)
            h_delta = float(self.config.huber_delta)
            y_delta = float(self.config.yaad_delta)
            m_max = float(self.config.m_max_frob)

            next_slices: list[Tensor] = []
            for p_idx in range(self.n_partitions):
                if p_idx >= len(codes):
                    next_slices.append(st64[p_idx])
                    continue
                code = int(codes[p_idx])
                pm = (pid == code) & ok
                w_p = torch.where(pm, w_base, torch.zeros_like(w_base))
                w_sum = w_p.sum()
                has_obs = w_sum > 1e-18
                c_p = w_p / w_sum.clamp_min(1e-18)  # [N], sum == 1 iff has_obs else 0

                # CSOS cross-sectional centering of BOTH keys & values inside FM-8 partition!
                k_bar = torch.einsum("n,nhd->hd", c_p, k64)
                v_bar = torch.einsum("n,nhd->hd", c_p, v64)
                k_c = torch.where(pm[:, None, None], k64 - k_bar[None, :, :], 0.0)
                v_c = torch.where(pm[:, None, None], v64 - v_bar[None, :, :], 0.0)
                k_hat = k_c / torch.sqrt(k_c.pow(2).sum(dim=-1, keepdim=True) + 1e-12)

                m_cur = st64[p_idx]  # [H, d_h, d_h]
                for r in range(self.n_factors):
                    # Exact orthogonal Householder reflection `Q_r = I - 2 u u^T` (`||k_r|| <= 1`)
                    u_r = u_hat[r]  # [H, d_h]
                    dot_ku = (k_hat * u_r[None, :, :]).sum(dim=-1, keepdim=True)
                    k_r = k_hat - 2.0 * dot_ku * u_r[None, :, :]
                    k_r = torch.where(pm[:, None, None], k_r, 0.0)

                    # CSOS-demeaned prediction residual + Huber/Yaad redescending weight `<= c_p`
                    pred_r = torch.einsum("nhd,hkd->nhk", k_r, m_cur)
                    pred_bar = torch.einsum("n,nhk->hk", c_p, pred_r)
                    err_r = torch.where(
                        pm[:, None, None], v_c - (pred_r - pred_bar[None, :, :]), 0.0
                    )
                    e_norm = torch.sqrt(err_r.pow(2).sum(dim=-1) + 1e-12)  # [N, H]
                    w_huber = torch.where(
                        e_norm > h_delta,
                        h_delta / e_norm.clamp_min(h_delta),
                        torch.ones_like(e_norm),
                    )
                    w_yaad = 1.0 / (1.0 + (e_norm / y_delta).pow(2))
                    omega_r = c_p[:, None] * w_huber * w_yaad  # [N, H], sum_n <= 1.0!

                    # Gram `G_r = sum_n omega_r k_r k_r^T` has `tr(G_r) <= 1 => lambda_max <= 1`!
                    g_r = torch.einsum("nh,nhd,nhe->hde", omega_r, k_r, k_r)
                    b_r = beta_eff[r][:, None, None]  # [H, 1, 1] in [0, beta_max]
                    d_r = decay_factor[:, None, None]  # [H, 1, 1] in (0, 1)
                    t_r = theta_eff[r][:, None, None]

                    # Pure single-erasure Gated DeltaProduct (`#900 W3D-F1-NEON-P0-01`):
                    #   `M_next = (1-a_r) * M * (I - b_r G_r) + theta_r * sum omega_r v_c k_r^T`
                    # Unconditionally Lyapunov-contractive (`||T_r||_2 <= 1-a_r < 1`) for ANY `t_r`!
                    m_decayed = d_r * (m_cur - b_r * torch.matmul(m_cur, g_r))
                    m_write = t_r * torch.einsum("nh,nhk,nhd->hkd", omega_r, v_c, k_r)
                    m_cur = m_decayed + m_write

                # Frobenius ball safety cap (device-only, zero syncs)
                frob = torch.sqrt(m_cur.pow(2).sum(dim=(-2, -1), keepdim=True) + 1e-24)
                m_proj = m_cur * (m_max / frob.clamp_min(m_max))
                m_final = torch.where(has_obs, m_proj, st64[p_idx])
                next_slices.append(m_final)

            return torch.stack(next_slices, dim=0).to(dtype=state.dtype)

    def forward(
        self,
        x: Tensor,
        state: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Alias to causal `read(x, state, ...)` for `nn.Module` composition."""
        return self.read(x, state, fm8_partition_ids=fm8_partition_ids, valid_mask=valid_mask)


# ---------------------------------------------------------------------------
# 3. `F1LiquidityWeightedDiffCSSSA2` (`#788 F1-CSSSA-2` + `#810 C-788-C`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1DiffCSSSA2Config:
    """Configuration for Multi-Head `QK-Norm` Liquidity-Weighted Differential CS-SSA."""

    hidden_dim: int = 128
    num_heads: int = 4
    n_landmarks: int = 16
    lambda_init: float = 0.5
    liq_log_scale: float = 0.50
    liq_z_clip: float = 6.0
    complete_p_num_blocks: int = 2
    norm_eps: float = 1e-5
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.hidden_dim < 4 or self.num_heads < 1 or self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} must be divisible by num_heads={self.num_heads}"
            )
        if self.n_landmarks < 2:
            raise ValueError(f"n_landmarks must be >= 2, got {self.n_landmarks}")
        if not (0.0 <= self.lambda_init < 1.0):
            raise ValueError(f"lambda_init must be in [0, 1), got {self.lambda_init}")
        if self.complete_p_num_blocks < 1:
            raise ValueError(
                f"complete_p_num_blocks must be >= 1, got {self.complete_p_num_blocks}"
            )
        object.__setattr__(self, "active_fm8_codes", _validate_fm8_codes(self.active_fm8_codes))


class F1LiquidityWeightedDiffCSSSA2(nn.Module):
    """Multi-head (`H=4, d_h=32`) `QK-Norm` Liquidity-Weighted Differential CS-SSA (`O(N L D)`).

    Cures `#788 F1-L4` & `#810 C-788-C`:
      - `Pre-LN` + `QK-Norm` (`OLMo 2`) preventing softmax saturation.
      - Causal currency-scale-invariant liquidity-precision weighting
        `pi_liq = exp(liq_log_scale * clip(log1p(ADV) - mu_p, -z_clip, +z_clip))` inside each
        FM-8 partition (curing `29:1` micro-cap takeover at `N=15,000` with `0` sorts/`0` syncs).
      - Differential landmark attention `Y_1 - lambda_h * Y_2` canceling shared market-mode noise,
        followed by FM-8 liquidity-weighted centering `P_I` + `head_norm` + sigmoid output gate.
      - Strict `CompleteP` `1 / L_blocks` residual scale (`0.50` at `L=2`, `#810 C-788-A`).
      - Zero `[N, N]` tensors, `0` hot syncs, exact `0-ULP` FM-8 isolation, exact `0-ULP` OFF!
    """

    def __init__(self, config: F1DiffCSSSA2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F1DiffCSSSA2Config()
        self.hidden_dim = int(self.config.hidden_dim)
        self.num_heads = int(self.config.num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.n_landmarks = int(self.config.n_landmarks)
        self.complete_p_scale = 1.0 / float(int(self.config.complete_p_num_blocks))
        self.active_fm8_codes = _validate_fm8_codes(self.config.active_fm8_codes)
        self.enabled = bool(self.config.enabled)

        if self.enabled:
            eps = float(self.config.norm_eps)
            self.pre_norm: _StrictFP32RMSNorm | None = _StrictFP32RMSNorm(self.hidden_dim, eps=eps)
            self.q_norm: _StrictFP32RMSNorm | None = _StrictFP32RMSNorm(self.head_dim, eps=eps)
            self.k_norm: _StrictFP32RMSNorm | None = _StrictFP32RMSNorm(self.head_dim, eps=eps)
            self.head_norm: _StrictFP32RMSNorm | None = _StrictFP32RMSNorm(self.head_dim, eps=eps)
            self.q1_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim, self.hidden_dim, bias=False
            )
            self.q2_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim, self.hidden_dim, bias=False
            )
            self.v_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim, self.hidden_dim, bias=False
            )
            self.gate_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim, self.hidden_dim, bias=True, zero_init=True
            )
            self.out_proj: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim, self.hidden_dim, bias=False, zero_init=True
            )
            # Orthogonal initial landmark keys per head (prevents initial centroid collapse!)
            k1 = torch.empty((self.num_heads, self.n_landmarks, self.head_dim))
            k2 = torch.empty((self.num_heads, self.n_landmarks, self.head_dim))
            for h_i in range(self.num_heads):
                nn.init.orthogonal_(k1[h_i])
                nn.init.orthogonal_(k2[h_i])
            self.landmark_k1: nn.Parameter | None = _tag_param_role(
                nn.Parameter(k1), F1_ROLE_MUON_HIDDEN
            )
            self.landmark_k2: nn.Parameter | None = _tag_param_role(
                nn.Parameter(k2), F1_ROLE_MUON_HIDDEN
            )
            # Smooth C^inf bounded per-head differential weight `lam_h in (0, 1)` (0 saddle point!)
            lam_f = min(max(float(self.config.lambda_init), 1e-4), 1.0 - 1e-4)
            self.lambda_logit: nn.Parameter | None = _tag_param_role(
                nn.Parameter(
                    torch.full(
                        (self.num_heads,),
                        math.log(lam_f / (1.0 - lam_f)),
                        dtype=torch.float32,
                    )
                ),
                F1_ROLE_NO_DECAY,
            )
        else:
            self.pre_norm = None
            self.q_norm = None
            self.k_norm = None
            self.head_norm = None
            self.q1_proj = None
            self.q2_proj = None
            self.v_proj = None
            self.gate_proj = None
            self.out_proj = None
            self.landmark_k1 = None
            self.landmark_k2 = None
            self.lambda_logit = None

    def _compute_partition_liq_weights(
        self,
        pm: Tensor,
        adv_usd: Tensor | None,
    ) -> Tensor:
        """Compute smooth causal liquidity-precision weights `[N]` in FP64 strictly inside `pm`."""
        pm_f = pm.to(dtype=torch.float64)
        if adv_usd is None:
            return pm_f
        adv64 = adv_usd.to(device=pm.device, dtype=torch.float64)
        ok_a = pm & torch.isfinite(adv64) & (adv64 >= 0.0)
        log_a = torch.log1p(torch.where(ok_a, adv64.clamp_min(0.0), torch.zeros_like(adv64)))
        cnt = ok_a.to(dtype=torch.float64).sum().clamp_min(1.0)
        mu_a = (log_a * ok_a.to(dtype=torch.float64)).sum() / cnt
        z_a = (log_a - mu_a).clamp(-float(self.config.liq_z_clip), float(self.config.liq_z_clip))
        pi = torch.exp(float(self.config.liq_log_scale) * z_a)
        # Missing/non-finite ADV inside active partition receives neutral median precision `1.0`
        pi_eff = torch.where(ok_a, pi, torch.ones_like(pi))
        return torch.where(pm, pi_eff, torch.zeros_like(pi_eff))

    def landmark_orthogonality_loss(self) -> Tensor:
        """Lightweight `O(H L^2 d_h)` zero-SVD landmark diversity regularizer (`#788 L230`)."""
        if not self.enabled or self.landmark_k1 is None or self.landmark_k2 is None:
            return torch.tensor(0.0, dtype=torch.float32)
        with torch.amp.autocast(device_type=self.landmark_k1.device.type, enabled=False):
            eye = torch.eye(self.n_landmarks, device=self.landmark_k1.device, dtype=torch.float64)[
                None, :, :
            ]
            total = torch.zeros((), device=self.landmark_k1.device, dtype=torch.float64)
            for km in (self.landmark_k1, self.landmark_k2):
                k64 = km.to(dtype=torch.float64)
                k_hat = k64 / torch.sqrt(k64.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
                gram = torch.matmul(k_hat, k_hat.transpose(-2, -1))
                total = total + (gram - eye).pow(2).mean()
            return (0.5 * total).to(dtype=self.landmark_k1.dtype)

    def forward(
        self,
        h: Tensor,
        *,
        adv_usd: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        _reject_low_precision_dtype(h, "F1LiquidityWeightedDiffCSSSA2.h")
        if not self.enabled:
            return h
        if h.ndim != 2 or int(h.shape[1]) != self.hidden_dim:
            raise ValueError(f"Expected h shape [N, {self.hidden_dim}], got {tuple(h.shape)}")
        n_a = int(h.shape[0])
        if n_a == 0:
            return h
        if adv_usd is not None:
            _reject_low_precision_dtype(adv_usd, "F1LiquidityWeightedDiffCSSSA2.adv_usd")
            if adv_usd.ndim != 1 or int(adv_usd.shape[0]) != n_a:
                raise ValueError(
                    f"ADV_SHAPE_MISMATCH: expected ({n_a},), got {tuple(adv_usd.shape)}"
                )
        if (
            self.pre_norm is None
            or self.q_norm is None
            or self.k_norm is None
            or self.head_norm is None
            or self.q1_proj is None
            or self.q2_proj is None
            or self.v_proj is None
            or self.gate_proj is None
            or self.out_proj is None
            or self.landmark_k1 is None
            or self.landmark_k2 is None
            or self.lambda_logit is None
        ):
            return h

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            dev = h.device
            ok = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=h)
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok & legal_pid
            h_safe = torch.where(ok[:, None], h, torch.zeros_like(h))
            hn = self.pre_norm(h_safe)

            q1 = self.q_norm(self.q1_proj(hn).view(n_a, self.num_heads, self.head_dim))
            q2 = self.q_norm(self.q2_proj(hn).view(n_a, self.num_heads, self.head_dim))
            v = self.v_proj(hn).view(n_a, self.num_heads, self.head_dim)
            k1 = self.k_norm(self.landmark_k1.to(device=dev, dtype=h.dtype))
            k2 = self.k_norm(self.landmark_k2.to(device=dev, dtype=h.dtype))

            inv_sqrt_dh = 1.0 / math.sqrt(float(self.head_dim))
            a1 = F.softmax(torch.einsum("nhd,hld->nhl", q1, k1) * inv_sqrt_dh, dim=-1)
            a2 = F.softmax(torch.einsum("nhd,hld->nhl", q2, k2) * inv_sqrt_dh, dim=-1)

            lam_h = torch.sigmoid(self.lambda_logit.to(device=dev, dtype=torch.float64))  # [H]
            inv_diff_scale = 1.0 / max(1.0 - float(self.config.lambda_init), 1e-4)

            a1_64 = a1.to(dtype=torch.float64)
            a2_64 = a2.to(dtype=torch.float64)
            v64 = v.to(dtype=torch.float64)

            y_agg = torch.zeros(
                (n_a, self.num_heads, self.head_dim), device=dev, dtype=torch.float64
            )
            for code in codes:
                pm = (pid == int(code)) & ok
                pi_p = self._compute_partition_liq_weights(pm, adv_usd)  # [N] FP64
                w1 = a1_64 * pi_p[:, None, None]  # [N, H, L]
                w2 = a2_64 * pi_p[:, None, None]
                den1 = w1.sum(dim=0).clamp_min(1e-12)[:, :, None]  # [H, L, 1]
                den2 = w2.sum(dim=0).clamp_min(1e-12)[:, :, None]
                z1 = torch.einsum("nhl,nhd->hld", w1, v64) / den1
                z2 = torch.einsum("nhl,nhd->hld", w2, v64) / den2
                y1 = torch.einsum("nhl,hld->nhd", a1_64, z1)
                y2 = torch.einsum("nhl,hld->nhd", a2_64, z2)
                y_diff = (y1 - lam_h[None, :, None] * y2) * inv_diff_scale

                # Liquidity-weighted FM-8 cross-sectional centering `P_I`
                pi_norm = pi_p / pi_p.sum().clamp_min(1e-12)
                y_mean = torch.einsum("n,nhd->hd", pi_norm, y_diff)
                y_c = torch.where(pm[:, None, None], y_diff - y_mean[None, :, :], 0.0)
                y_agg = torch.where(pm[:, None, None], y_c, y_agg)

            y_normed = self.head_norm(y_agg.to(dtype=h.dtype)).reshape(n_a, self.hidden_dim)
            out_gate = torch.sigmoid(self.gate_proj(hn))
            delta = self.out_proj(out_gate * y_normed)
            return torch.where(ok[:, None], h + self.complete_p_scale * delta, h)


# ---------------------------------------------------------------------------
# 4. `F1FrobeniusResidualRankBudget` (`#842 Law 4` / `#824 §4.5`)
# ---------------------------------------------------------------------------


class F1FrobeniusResidualRankBudget(nn.Module):
    """`O(ND)` zero-SVD Frobenius residual rank-budget envelope (`#842 Law 4`, `#824 §4.5`).

    Inside each valid FM-8 partition `p` (`N_v >= 2` valid rows, feature dim `D`):
      - Center `H` and `Delta` strictly within partition `p` in detached FP64 -> `H_c`, `Delta_c`.
      - `r_max = min(N_v - 1, D)`.
      - `s_p = min(1.0, rho * ||H_c||_F / (r_max^(1/4) * ||Delta_c||_F + eps))`.
      - Theorem (`#824 §4.5`): `PR(H_c + s_p * Delta_c) >= ((1 - rho) / (1 + rho))^4 * PR(H_c)`
        (`>= 0.6700963 * PR(H_c)` at `rho = 0.05`) across ALL `N in [64, 15,000]` with ZERO SVD!
      - Empty or singleton partitions (`N_v < 2`) or `||H_c||_F == 0` use `s_p = 0.0`.
      - When `enabled=False`: returns `h + delta` bit-identically (`0-ULP`) with `0` allocations!
    """

    def __init__(
        self,
        *,
        rho: float = 0.05,
        eps: float = 1e-12,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if not (math.isfinite(rho) and 0.0 <= rho < 1.0):
            raise ValueError(f"rho must be in [0, 1), got {rho}")
        if not (math.isfinite(eps) and eps > 0.0):
            raise ValueError(f"eps must be finite > 0, got {eps}")
        self.rho = float(rho)
        self.eps = float(eps)
        self.active_fm8_codes = _validate_fm8_codes(active_fm8_codes)
        self.enabled = bool(enabled)

    @property
    def guaranteed_pr_retention_ratio(self) -> float:
        """Exact mathematical floor `((1 - rho) / (1 + rho))^4` (`0.6700963` at `rho=0.05`)."""
        return ((1.0 - self.rho) / (1.0 + self.rho)) ** 4

    def forward(
        self,
        h: Tensor,
        delta: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        return_scale: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        _reject_low_precision_dtype(h, "F1FrobeniusResidualRankBudget.h")
        _reject_low_precision_dtype(delta, "F1FrobeniusResidualRankBudget.delta")
        if tuple(h.shape) != tuple(delta.shape) or h.ndim != 2:
            raise ValueError(
                f"RANK_BUDGET_SHAPE_MISMATCH: h={tuple(h.shape)}, delta={tuple(delta.shape)}"
            )
        n_a, d_dim = int(h.shape[0]), int(h.shape[1])
        if not self.enabled or n_a == 0:
            out_off = h + delta
            if return_scale:
                return out_off, torch.ones((n_a,), device=h.device, dtype=h.dtype)
            return out_off

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            dev = h.device
            ok_h = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=h)
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok_h & legal_pid & torch.isfinite(delta).all(dim=-1)

            # Detached FP64 statistics (`#824 L509`, `#1003/#1072 P0-F1-02`): separate common mean
            # from centered innovation, cap added common shift relative to `rms(H_c)`, AND certify
            # the exact post-cast effective perturbation `E = C(cast(H + Delta) - H)` so FP32
            # exponent-boundary rounding (`1 - 2^-24` vs `1.0`) NEVER collapses `PR`!
            h64 = torch.where(ok[:, None], h.to(dtype=torch.float64), 0.0)
            d64 = torch.where(ok[:, None], delta.to(dtype=torch.float64), 0.0)
            h_d = h64.detach()
            d_d = d64.detach()
            scales = torch.zeros((n_a,), device=dev, dtype=torch.float64)
            out_cast = h
            d_cap = float(max(1, d_dim))
            rho_safe = float(self.rho) * (1.0 - (1e-3 if h.dtype == torch.float32 else 1e-12))

            for code in codes:
                pm = (pid == int(code)) & ok
                pm_f = pm.to(dtype=torch.float64)
                n_v = pm_f.sum()
                has_pair = n_v >= 2.0
                inv_n = 1.0 / n_v.clamp_min(1.0)
                h_bar = (h_d * pm_f[:, None]).sum(dim=0, keepdim=True) * inv_n
                d_bar_det = (d_d * pm_f[:, None]).sum(dim=0, keepdim=True) * inv_n
                h_c = torch.where(pm[:, None], h_d - h_bar, 0.0)
                d_c_det = torch.where(pm[:, None], d_d - d_bar_det, 0.0)

                frob_h = torch.sqrt((h_c * h_c).sum())
                frob_d = torch.sqrt((d_c_det * d_c_det).sum())
                r_max = (n_v - 1.0).clamp(min=1.0, max=d_cap)
                r_quarter = r_max.pow(0.25)
                s_raw = (rho_safe * frob_h) / (r_quarter * frob_d + self.eps)
                active_p = has_pair & (frob_h > 0.0)
                s_p = torch.where(
                    active_p,
                    torch.minimum(torch.ones_like(s_raw), s_raw),
                    torch.zeros_like(s_raw),
                )

                # Separate live common shift vs centered innovation in FP64
                d_bar_live = (d64 * pm_f[:, None]).sum(dim=0, keepdim=True) * inv_n
                d_c_live = torch.where(pm[:, None], d64 - d_bar_live, 0.0)
                # Bound added common shift `|c_j| <= 16 * col_rms(H_c)` -> preserves > 19 bits
                # of FP32 mantissa resolution on `H_c` across every column!
                col_rms_h = torch.sqrt((h_c * h_c).sum(dim=0, keepdim=True) * inv_n)
                c_cap = torch.where(active_p, 16.0 * col_rms_h, torch.zeros_like(col_rms_h))
                d_bar_abs = d_bar_det.abs()
                bar_scale = torch.where(
                    d_bar_abs > c_cap,
                    c_cap / d_bar_abs.clamp_min(1e-300),
                    torch.where(active_p, torch.ones_like(c_cap), torch.zeros_like(c_cap)),
                )
                delta_eff_p = s_p * d_c_live + (s_p * bar_scale) * d_bar_live
                cand_cast_p = (h64 + delta_eff_p).to(dtype=h.dtype)

                # Exact post-cast Schatten certificate (`#1072 P0-F1-02`):
                # `E = C(FP64(cast(H+Delta)) - H)`, check `||E||_F * r_max^(1/4) <= rho ||CH||_F`
                cand_det64 = cand_cast_p.detach().to(dtype=torch.float64)
                cand_fin_p = torch.where(
                    pm[:, None], torch.isfinite(cand_det64), torch.ones_like(pm[:, None])
                ).all()
                e_raw = torch.where(pm[:, None], cand_det64 - h_d, 0.0)
                e_bar = (e_raw * pm_f[:, None]).sum(dim=0, keepdim=True) * inv_n
                e_c = torch.where(pm[:, None], e_raw - e_bar, 0.0)
                frob_e = torch.sqrt((e_c * e_c).sum())
                cert_ok_p = active_p & cand_fin_p & ((frob_e * r_quarter) <= (self.rho * frob_h))

                s_eff_p = torch.where(cert_ok_p, s_p, torch.zeros_like(s_p))
                scales = torch.where(pm, s_eff_p, scales)
                out_cast = torch.where(pm[:, None] & cert_ok_p, cand_cast_p, out_cast)

            s_cast = scales.to(dtype=h.dtype)
            out = torch.where(ok[:, None], out_cast, h)
            if return_scale:
                return out, s_cast
            return out


# ---------------------------------------------------------------------------
# 5. `F1FullSpectralWeightGuard` (`#788 F1-OPT-5` + `#810 C-788-B`)
# ---------------------------------------------------------------------------


def _spectral_norm_upper_bound_fp64(w: Tensor, *, n_squarings: int = 6) -> Tensor:
    """Zero-sync certified FP64 spectral upper bound `sigma_ub >= sigma_1(W)` (`0` SVD).

    Intersects normalized repeated Gram squaring (`||W||_{S_{2^(R+1)}}`) with Frobenius and
    Schur `sqrt(||W||_1 ||W||_inf)` upper bounds. Exact on rank-1 explosions and guaranteed
    `>= sigma_1(W)` on arbitrary clustered/degenerate spectra with zero host syncs!
    """
    w64 = w.detach().to(dtype=torch.float64)
    w64 = torch.where(torch.isfinite(w64), w64, torch.zeros_like(w64))
    frob_ub = torch.sqrt((w64 * w64).sum())
    schur_ub = torch.sqrt(w64.abs().sum(dim=0).max() * w64.abs().sum(dim=1).max())
    wn = w64 / frob_ub.clamp_min(1e-300)
    m_r, n_c = int(w64.shape[0]), int(w64.shape[1])
    a_mat = (
        torch.matmul(wn.transpose(0, 1), wn) if n_c <= m_r else torch.matmul(wn, wn.transpose(0, 1))
    )
    log_scale = torch.zeros((), device=w64.device, dtype=torch.float64)
    power = 1.0
    for _ in range(max(4, min(8, int(n_squarings)))):
        a_frob = torch.sqrt((a_mat * a_mat).sum()).clamp_min(1e-300)
        a_norm = a_mat / a_frob
        log_scale = 2.0 * (log_scale + torch.log(a_frob))
        a_mat = torch.matmul(a_norm, a_norm)
        power *= 2.0
    tr_final = torch.diagonal(a_mat).sum().clamp_min(1e-300)
    # `(tr(A^(2^R)))^(1 / (2 * 2^R))` = normalized `2^(R+1)`-Schatten norm >= sigma_1(W_n)!
    schatten_wn = torch.exp((log_scale + torch.log(tr_final)) / (2.0 * power))
    schatten_ub = frob_ub * schatten_wn
    ub = torch.minimum(schatten_ub, torch.minimum(frob_ub, schur_ub))
    return torch.where(frob_ub > 0.0, ub, torch.zeros_like(ub))


def apply_f1_full_spectral_weight_guard_(
    model_f1: nn.Module,
    *,
    max_sigma: float = 2.0,
    n_squarings: int = 6,
    target_tokens: tuple[str, ...] = DEFAULT_F1_SPECTRAL_TOKENS,
    enabled: bool = True,
) -> int:
    """Zero-sync FP64 spectral clamp (`sigma_1 <= max_sigma`) on all F1 2-D weight matrices.

    Covers `w_gate`, `w_up`, `w_down`, `landmark_`, `contrast_proj`, `q1_proj`, `q2_proj`,
    `gate_proj`, `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fusion_proj`, `target_encoder` —
    leaving weights whose certified Schatten upper bound satisfies `sigma_ub(W) <= max_sigma`
    bit-identically untouched (`0-ULP`); dense flat/orthogonal matrices right below `max_sigma`
    may incur conservative clamping when `sigma_ub > max_sigma >= sigma_1` (`#1003 P1-1`).
    """
    if not enabled:
        return 0
    cap = float(max_sigma)
    if not (math.isfinite(cap) and cap > 0.0):
        raise ValueError(f"max_sigma must be finite > 0, got {max_sigma}")
    cap_safe = cap * (1.0 - 1e-6)
    guarded = 0
    with torch.no_grad():
        for name, param in model_f1.named_parameters():
            if not any(tok in name for tok in target_tokens):
                continue
            if param.ndim == 2:
                _reject_low_precision_dtype(param, f"F1FullSpectralWeightGuard.{name}")
                sig_ub = _spectral_norm_upper_bound_fp64(param, n_squarings=n_squarings)
                ones = torch.ones_like(sig_ub)
                scale = torch.where(sig_ub > cap, cap_safe / sig_ub.clamp_min(1e-30), ones)
                # Zero-sync device-only rescale: when `sig_ub <= cap`, exact `0-ULP`!
                param.data.copy_(
                    torch.where(
                        sig_ub > cap,
                        (param.detach().to(torch.float64) * scale).to(dtype=param.dtype),
                        param.detach(),
                    )
                )
                guarded += 1
            elif param.ndim == 3 and "landmark_" in name:
                _reject_low_precision_dtype(param, f"F1FullSpectralWeightGuard.{name}")
                for h_i in range(int(param.shape[0])):
                    sl = param.data[h_i]
                    sig_ub = _spectral_norm_upper_bound_fp64(sl, n_squarings=n_squarings)
                    ones = torch.ones_like(sig_ub)
                    scale = torch.where(sig_ub > cap, cap_safe / sig_ub.clamp_min(1e-30), ones)
                    sl.copy_(
                        torch.where(
                            sig_ub > cap,
                            (sl.detach().to(torch.float64) * scale).to(dtype=sl.dtype),
                            sl.detach(),
                        )
                    )
                guarded += 1
    return guarded


class F1FullSpectralWeightGuard:
    """Stateful callable guard for post-step maintenance (`0` RNG, `0` syncs, `0-ULP` OFF)."""

    def __init__(
        self,
        *,
        max_sigma: float = 2.0,
        n_squarings: int = 6,
        target_tokens: tuple[str, ...] = DEFAULT_F1_SPECTRAL_TOKENS,
        enabled: bool = True,
    ) -> None:
        if not (math.isfinite(max_sigma) and max_sigma > 0.0):
            raise ValueError(f"max_sigma must be finite > 0, got {max_sigma}")
        self.max_sigma = float(max_sigma)
        self.n_squarings = int(n_squarings)
        self.target_tokens = tuple(str(t) for t in target_tokens)
        self.enabled = bool(enabled)

    def apply_(self, model_f1: nn.Module) -> int:
        return apply_f1_full_spectral_weight_guard_(
            model_f1,
            max_sigma=self.max_sigma,
            n_squarings=self.n_squarings,
            target_tokens=self.target_tokens,
            enabled=self.enabled,
        )


# ---------------------------------------------------------------------------
# 6. `PythagoreanOrthoLossA` (`#810 CARBON-P0-01` + `CARBON-P0-02`)
# ---------------------------------------------------------------------------


def compute_adaptive_kish_vol_weights_fp64(
    valid_mask: Tensor,
    *,
    adv_usd: Tensor | None = None,
    trailing_sigma: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
    core_k_min: int = 64,
    core_k_max: int = 500,
    tail_budget_max: float = 0.10,
) -> Tensor:
    """Adaptive two-stratum Kish (`CARBON-P0-01`) + bounded GLS vol-precision weights (`[N]`).

    Inside each FM-8 partition `p` with `n_v` valid assets:
      - `eff_core_k = min(core_k_max, max(core_k_min, n_v // 4))` (`64` at `N=64/256`, `256` at
        `N=1024`, `500` at `N>=2000` -> cures `core_k=500` dead-weight bug at `Top-256`!).
      - Core assets receive `>= (1 - tail_budget_max)` mass and Tail assets `<= tail_budget_max`.
      - Optionally modulated by causal inverse variance `clip(sigma^{-2} / med, 0.25, 4.0)`.
      - Strictly `0` host syncs (`torch.argsort` device-only), normalized so each active FM-8
        partition sums to `1.0`.
    """
    if valid_mask.ndim != 1 or valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be a 1-D torch.bool tensor")
    n_a = int(valid_mask.shape[0])
    dev = valid_mask.device
    if n_a == 0:
        return torch.zeros((0,), device=dev, dtype=torch.float64)
    codes_cfg = _validate_fm8_codes(active_fm8_codes)
    pid, codes, legal_pid = _resolve_pid_1d(n_a, dev, fm8_partition_ids, codes_cfg)
    valid_mask = valid_mask & legal_pid

    if adv_usd is not None:
        _reject_low_precision_dtype(adv_usd, "compute_adaptive_kish_vol_weights.adv_usd")
        if adv_usd.ndim != 1 or int(adv_usd.shape[0]) != n_a:
            raise ValueError(f"ADV_SHAPE_MISMATCH: expected ({n_a},), got {tuple(adv_usd.shape)}")
        adv64 = adv_usd.to(device=dev, dtype=torch.float64)
        adv_s = torch.where(torch.isfinite(adv64) & (adv64 >= 0.0), adv64, torch.zeros_like(adv64))
    else:
        adv_s = torch.arange(n_a, 0, -1, device=dev, dtype=torch.float64)

    if trailing_sigma is not None:
        _reject_low_precision_dtype(trailing_sigma, "compute_adaptive_kish_vol_weights.sigma")
        if trailing_sigma.ndim != 1 or int(trailing_sigma.shape[0]) != n_a:
            raise ValueError(
                f"SIGMA_SHAPE_MISMATCH: expected ({n_a},), got {tuple(trailing_sigma.shape)}"
            )
        sig64 = trailing_sigma.to(device=dev, dtype=torch.float64)
        ok_sig = torch.isfinite(sig64) & (sig64 > 1e-6)
        inv_var_raw = torch.where(
            ok_sig, 1.0 / sig64.clamp_min(1e-6).pow(2), torch.ones_like(sig64)
        )
    else:
        ok_sig = torch.zeros((n_a,), device=dev, dtype=torch.bool)
        inv_var_raw = torch.ones((n_a,), device=dev, dtype=torch.float64)

    w_out = torch.zeros((n_a,), device=dev, dtype=torch.float64)
    tb = float(min(max(tail_budget_max, 0.0), 0.50))
    idx_arange = torch.arange(n_a, device=dev, dtype=torch.int64)

    for code in codes:
        pm = (pid == int(code)) & valid_mask
        pm_f = pm.to(dtype=torch.float64)
        n_v = pm_f.sum()
        # Assign -1e300 to non-partition rows so valid partition assets always sort first (`0` sync)
        score = torch.where(pm, adv_s, torch.full_like(adv_s, -1e300))
        order = torch.argsort(score, descending=True, stable=True)
        ranks = torch.empty((n_a,), device=dev, dtype=torch.int64)
        ranks.scatter_(0, order, idx_arange)
        # Adaptive `eff_core_k = min(core_k_max, max(core_k_min, floor(n_v / 4)))` (`0` H2D)
        k_quarter = torch.floor(n_v * 0.25)
        eff_k = k_quarter.clamp_min(float(core_k_min)).clamp_max(float(core_k_max))
        is_core = pm & (ranks.to(dtype=torch.float64) < eff_k)
        is_tail = pm & (~is_core)

        # Bounded causal GLS inverse-variance multiplier in `[0.25, 4.0]` relative to partition mean
        if trailing_sigma is not None:
            sig_m = pm & ok_sig
            iv_mean = (inv_var_raw * sig_m.to(torch.float64)).sum() / sig_m.to(
                torch.float64
            ).sum().clamp_min(1.0)
            iv_rel = torch.where(
                sig_m,
                (inv_var_raw / iv_mean.clamp_min(1e-18)).clamp(0.25, 4.0),
                torch.ones_like(inv_var_raw),
            )
        else:
            iv_rel = torch.ones_like(inv_var_raw)

        wc_raw = torch.where(is_core, iv_rel, torch.zeros_like(iv_rel))
        wt_raw = torch.where(is_tail, iv_rel, torch.zeros_like(iv_rel))
        sc_sum = wc_raw.sum()
        st_sum = wt_raw.sum()
        has_tail = st_sum > 1e-18
        core_share = torch.where(
            has_tail,
            torch.full_like(sc_sum, 1.0 - tb),
            torch.ones_like(sc_sum),
        )
        tail_share = torch.where(
            has_tail,
            torch.full_like(st_sum, tb),
            torch.zeros_like(st_sum),
        )
        w_p = core_share * (wc_raw / sc_sum.clamp_min(1e-18)) + tail_share * (
            wt_raw / st_sum.clamp_min(1e-18)
        )
        w_p = torch.where(pm, w_p, torch.zeros_like(w_p))
        w_out = torch.where(pm, w_p, w_out)
    return w_out


class PythagoreanOrthoLossA(nn.Module):
    """Exact Pythagorean Market/Cross-Sectional Gradient Decoupling (`#810 CARBON-P0-02`).

    Decomposes raw Channel-A prediction per FM-8 partition `p`:
      `mu_tilde_i = g_cs(h_i) - sum_{j in p} w_j g_cs(h_j)`   (trunk-connected, zero `w`-mean)
      `mu_bar_p   = g_mkt(stop_grad(sum_{j in p} w_j h_j), x_macro_p)`  (detached trunk mean!)
      `mu_raw_i   = mu_bar_p + mu_tilde_i`                    (100% strictly proper for `E[Y|F_t]`)

    By the Pythagorean identity `L_total == (mu_bar - y_bar)^2 + sum w (mu_tilde - y_tilde)^2`:
      - `d(L_total) / dh == d(L_cs) / dh` (**exact `0.000` rank-1 market-shock trunk gradient!**).
      - Adding any constant market shock `y -> y + c_mkt` leaves `d(L_mkt) / dh is None`!
      - When `enabled=False`: allocates ZERO parameters (`0` RNG draws) and computes standard
        coupled weighted MSE on a caller-provided raw prediction tensor (or `0-ULP` passthrough).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        *,
        macro_dim: int = 0,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        core_k_min: int = 64,
        core_k_max: int = 500,
        tail_budget_max: float = 0.10,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if int(macro_dim) < 0:
            raise ValueError(f"macro_dim must be >= 0, got {macro_dim}")
        self.hidden_dim = int(hidden_dim)
        self.macro_dim = int(macro_dim)
        self.active_fm8_codes = _validate_fm8_codes(active_fm8_codes)
        self.core_k_min = int(core_k_min)
        self.core_k_max = int(core_k_max)
        self.tail_budget_max = float(tail_budget_max)
        self.enabled = bool(enabled)

        if self.enabled:
            self.cs_head: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim,
                1,
                bias=False,
                weight_role=F1_ROLE_ZERO_INIT_GATES_AND_HEADS,
            )
            self.mkt_head: _StrictFP32Linear | None = _StrictFP32Linear(
                self.hidden_dim + self.macro_dim,
                1,
                bias=True,
                zero_init=True,
                weight_role=F1_ROLE_ZERO_INIT_GATES_AND_HEADS,
            )
        else:
            self.cs_head = None
            self.mkt_head = None

    def _resolve_weights(
        self,
        ok: Tensor,
        pid: Tensor,
        codes: tuple[int, ...],
        *,
        weights: Tensor | None,
        adv_usd: Tensor | None,
        trailing_sigma: Tensor | None,
    ) -> Tensor:
        n_a = int(ok.shape[0])
        dev = ok.device
        if weights is not None:
            _reject_low_precision_dtype(weights, "PythagoreanOrthoLossA.weights")
            if weights.ndim != 1 or int(weights.shape[0]) != n_a:
                raise ValueError(
                    f"WEIGHTS_SHAPE_MISMATCH: expected ({n_a},), got {tuple(weights.shape)}"
                )
            w64 = weights.to(device=dev, dtype=torch.float64)
            ok_w = ok & torch.isfinite(w64) & (w64 > 0.0)
            w_out = torch.zeros((n_a,), device=dev, dtype=torch.float64)
            for code in codes:
                pm = (pid == int(code)) & ok_w
                w_p = torch.where(pm, w64, torch.zeros_like(w64))
                w_sum = w_p.sum()
                has_pos = w_sum > 0.0
                # Normalize by exact positive sum (`P1-3`: preserves sum == 1.0 even at `1e-19`!)
                w_norm = torch.where(
                    has_pos,
                    w_p / torch.where(has_pos, w_sum, torch.ones_like(w_sum)),
                    torch.zeros_like(w_p),
                )
                w_out = torch.where(pm, w_norm, w_out)
            return w_out
        if adv_usd is not None or trailing_sigma is not None:
            return compute_adaptive_kish_vol_weights_fp64(
                ok,
                adv_usd=adv_usd,
                trailing_sigma=trailing_sigma,
                fm8_partition_ids=pid,
                active_fm8_codes=codes,
                core_k_min=self.core_k_min,
                core_k_max=self.core_k_max,
                tail_budget_max=self.tail_budget_max,
            )
        w_out = torch.zeros((n_a,), device=dev, dtype=torch.float64)
        for code in codes:
            pm = (pid == int(code)) & ok
            pm_f = pm.to(dtype=torch.float64)
            w_out = torch.where(pm, pm_f / pm_f.sum().clamp_min(1.0), w_out)
        return w_out

    def _predict_with_mask(
        self,
        h: Tensor,
        ok: Tensor,
        pid: Tensor,
        codes: tuple[int, ...],
        *,
        macro_x: Tensor | None = None,
        weights: Tensor | None = None,
        adv_usd: Tensor | None = None,
        trailing_sigma: Tensor | None = None,
    ) -> dict[str, Tensor]:
        n_a = int(h.shape[0])
        dev = h.device
        if not self.enabled or self.cs_head is None or self.mkt_head is None or n_a == 0:
            zeros = torch.zeros((n_a,), device=dev, dtype=h.dtype)
            return {
                "mu_raw": zeros,
                "mu_bar": zeros,
                "mu_tilde": zeros,
                "weights_fp64": torch.zeros((n_a,), device=dev, dtype=torch.float64),
            }
        w_all = self._resolve_weights(
            ok, pid, codes, weights=weights, adv_usd=adv_usd, trailing_sigma=trailing_sigma
        )
        h_safe = torch.where(ok[:, None], h, torch.zeros_like(h))
        g_cs = self.cs_head(h_safe).squeeze(-1).to(dtype=torch.float64)  # [N]
        h_det = h_safe.detach().to(dtype=torch.float64)

        if self.macro_dim > 0:
            if macro_x is not None:
                _reject_low_precision_dtype(macro_x, "PythagoreanOrthoLossA.macro_x")
                if macro_x.ndim == 1 and int(macro_x.shape[0]) == self.macro_dim:
                    m_rows = (
                        macro_x.detach()
                        .to(device=dev, dtype=torch.float64)[None, :]
                        .expand(n_a, self.macro_dim)
                    )
                elif tuple(macro_x.shape) == (n_a, self.macro_dim):
                    m_rows = macro_x.detach().to(device=dev, dtype=torch.float64)
                else:
                    raise ValueError(
                        f"MACRO_X_SHAPE_MISMATCH: expected ({self.macro_dim},) or "
                        f"({n_a}, {self.macro_dim}), got {tuple(macro_x.shape)}"
                    )
                m_rows = torch.where(torch.isfinite(m_rows), m_rows, torch.zeros_like(m_rows))
            else:
                m_rows = torch.zeros((n_a, self.macro_dim), device=dev, dtype=torch.float64)
        else:
            m_rows = None

        mu_bar = torch.zeros((n_a,), device=dev, dtype=torch.float64)
        mu_tilde = torch.zeros((n_a,), device=dev, dtype=torch.float64)
        for code in codes:
            pm = (pid == int(code)) & ok
            w_p = torch.where(pm, w_all, torch.zeros_like(w_all))
            g_bar_p = (w_p * g_cs).sum()
            mt_p = g_cs - g_bar_p
            h_bar_p = torch.einsum("n,nd->d", w_p, h_det)
            if m_rows is not None:
                m_bar_p = torch.einsum("n,nd->d", w_p, m_rows)
                mkt_in = torch.cat([h_bar_p, m_bar_p], dim=0).unsqueeze(0).to(dtype=h.dtype)
            else:
                mkt_in = h_bar_p.unsqueeze(0).to(dtype=h.dtype)
            mb_p = self.mkt_head(mkt_in).squeeze(0).squeeze(-1).to(dtype=torch.float64)
            mu_bar = torch.where(pm, mb_p, mu_bar)
            mu_tilde = torch.where(pm, mt_p, mu_tilde)

        mu_raw = mu_bar + mu_tilde
        return {
            "mu_raw": torch.where(ok, mu_raw, 0.0).to(dtype=h.dtype),
            "mu_bar": torch.where(ok, mu_bar, 0.0).to(dtype=h.dtype),
            "mu_tilde": torch.where(ok, mu_tilde, 0.0).to(dtype=h.dtype),
            "weights_fp64": w_all,
        }

    def predict(
        self,
        h: Tensor,
        *,
        macro_x: Tensor | None = None,
        weights: Tensor | None = None,
        adv_usd: Tensor | None = None,
        trailing_sigma: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Emit strictly proper `mu_raw = mu_bar + mu_tilde` with detached `mu_bar` (`0` syncs)."""
        _reject_low_precision_dtype(h, "PythagoreanOrthoLossA.predict.h")
        if h.ndim != 2 or int(h.shape[1]) != self.hidden_dim:
            raise ValueError(f"Expected h shape [N, {self.hidden_dim}], got {tuple(h.shape)}")
        n_a = int(h.shape[0])
        dev = h.device
        if not self.enabled or self.cs_head is None or self.mkt_head is None or n_a == 0:
            zeros = torch.zeros((n_a,), device=dev, dtype=h.dtype)
            return {
                "mu_raw": zeros,
                "mu_bar": zeros,
                "mu_tilde": zeros,
                "weights_fp64": torch.zeros((n_a,), device=dev, dtype=torch.float64),
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=h)
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok & legal_pid
            return self._predict_with_mask(
                h,
                ok,
                pid,
                codes,
                macro_x=macro_x,
                weights=weights,
                adv_usd=adv_usd,
                trailing_sigma=trailing_sigma,
            )

    def forward(
        self,
        h: Tensor,
        y_raw: Tensor,
        *,
        macro_x: Tensor | None = None,
        weights: Tensor | None = None,
        adv_usd: Tensor | None = None,
        trailing_sigma: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        raw_pred_if_disabled: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute exact Pythagorean decoupled MSE loss (`L_total == L_mkt + L_cs`).

        Returned `mu_raw`/`mu_bar`/`mu_tilde` use strictly causal origin-time validity (`0-ULP`
        invariant to `y_raw` / `isfinite(y_raw)`, closing `P0-F1-03`), while loss statistics apply
        the matured label availability mask strictly inside the loss objective.
        """
        _reject_low_precision_dtype(h, "PythagoreanOrthoLossA.h")
        _reject_low_precision_dtype(y_raw, "PythagoreanOrthoLossA.y_raw")
        if h.ndim != 2 or int(h.shape[1]) != self.hidden_dim:
            raise ValueError(f"Expected h shape [N, {self.hidden_dim}], got {tuple(h.shape)}")
        n_a = int(h.shape[0])
        dev = h.device
        if y_raw.ndim != 1 or int(y_raw.shape[0]) != n_a:
            raise ValueError(f"Y_RAW_SHAPE_MISMATCH: expected ({n_a},), got {tuple(y_raw.shape)}")
        if not self.enabled:
            if raw_pred_if_disabled is None:
                z = torch.zeros((), device=dev, dtype=h.dtype)
                empty_mu = torch.zeros((n_a,), device=dev, dtype=h.dtype)
                return {
                    "loss_total": z,
                    "loss_total_direct": z,
                    "loss_mkt": z,
                    "loss_cs": z,
                    "pythagorean_residual_abs": z,
                    "mu_raw": empty_mu,
                    "mu_bar": empty_mu,
                    "mu_tilde": empty_mu,
                }
            _reject_low_precision_dtype(raw_pred_if_disabled, "PythagoreanOrthoLossA.raw_pred_off")
            # Guard exact 1-D shape (`#1003 G4`): prevents `[N, 1] - [N] -> [N, N]` explosion!
            if raw_pred_if_disabled.ndim != 1 or int(raw_pred_if_disabled.shape[0]) != n_a:
                raise ValueError(
                    f"RAW_PRED_SHAPE_MISMATCH: expected ({n_a},), "
                    f"got {tuple(raw_pred_if_disabled.shape)}"
                )
            if n_a == 0:
                z = torch.zeros((), device=dev, dtype=h.dtype)
                return {
                    "loss_total": z,
                    "loss_total_direct": z,
                    "loss_mkt": z,
                    "loss_cs": z,
                    "pythagorean_residual_abs": z,
                    "mu_raw": raw_pred_if_disabled,
                    "mu_bar": torch.zeros((0,), device=dev, dtype=h.dtype),
                    "mu_tilde": raw_pred_if_disabled,
                }
            ok_off = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=y_raw) & torch.isfinite(
                raw_pred_if_disabled
            )
            diff_off = torch.where(ok_off, raw_pred_if_disabled - y_raw, 0.0)
            mse_off = diff_off.pow(2).sum() / ok_off.to(dtype=h.dtype).sum().clamp_min(1.0)
            z0 = torch.zeros((), device=dev, dtype=h.dtype)
            return {
                "loss_total": mse_off,
                "loss_total_direct": mse_off,
                "loss_mkt": z0,
                "loss_cs": mse_off,
                "pythagorean_residual_abs": z0,
                "mu_raw": raw_pred_if_disabled,
                "mu_bar": torch.zeros((n_a,), device=dev, dtype=h.dtype),
                "mu_tilde": raw_pred_if_disabled,
            }

        if n_a == 0:
            z = torch.zeros((), device=dev, dtype=h.dtype)
            empty_mu = torch.zeros((0,), device=dev, dtype=h.dtype)
            return {
                "loss_total": z,
                "loss_total_direct": z,
                "loss_mkt": z,
                "loss_cs": z,
                "pythagorean_residual_abs": z,
                "mu_raw": empty_mu,
                "mu_bar": empty_mu,
                "mu_tilde": empty_mu,
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok_h = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=h)
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok_causal = ok_h & legal_pid
            ok_loss = ok_causal & torch.isfinite(y_raw)

            # 1. Publishable causal predictions: strictly invariant to `y_raw` (`P0-F1-03`)!
            pred_causal = self._predict_with_mask(
                h,
                ok_causal,
                pid,
                codes,
                macro_x=macro_x,
                weights=weights,
                adv_usd=adv_usd,
                trailing_sigma=trailing_sigma,
            )
            # 2. Matured-label Pythagorean decomposition strictly inside loss objective
            pred_loss = self._predict_with_mask(
                h,
                ok_loss,
                pid,
                codes,
                macro_x=macro_x,
                weights=weights,
                adv_usd=adv_usd,
                trailing_sigma=trailing_sigma,
            )
            w_all = pred_loss["weights_fp64"]
            mu_bar = pred_loss["mu_bar"].to(dtype=torch.float64)
            mu_tilde = pred_loss["mu_tilde"].to(dtype=torch.float64)
            mu_raw = mu_bar + mu_tilde
            y64 = torch.where(ok_loss, y_raw.to(dtype=torch.float64), torch.zeros_like(mu_raw))

            loss_mkt_sum = torch.zeros((), device=dev, dtype=torch.float64)
            loss_cs_sum = torch.zeros((), device=dev, dtype=torch.float64)
            loss_tot_sum = torch.zeros((), device=dev, dtype=torch.float64)
            n_active_parts = torch.zeros((), device=dev, dtype=torch.float64)

            for code in codes:
                pm = (pid == int(code)) & ok_loss
                w_p = torch.where(pm, w_all, torch.zeros_like(w_all))
                w_s = w_p.sum()
                active = (w_s > 0.0).to(dtype=torch.float64)
                y_bar_p = (w_p * y64).sum()
                y_tilde_p = y64 - y_bar_p
                mb_p = (w_p * mu_bar).sum()
                l_mkt_p = active * (mb_p - y_bar_p).pow(2)
                l_cs_p = active * (w_p * (mu_tilde - y_tilde_p).pow(2)).sum()
                l_tot_p = active * (w_p * (mu_raw - y64).pow(2)).sum()
                loss_mkt_sum = loss_mkt_sum + l_mkt_p
                loss_cs_sum = loss_cs_sum + l_cs_p
                loss_tot_sum = loss_tot_sum + l_tot_p
                n_active_parts = n_active_parts + active

            denom = n_active_parts.clamp_min(1.0)
            l_mkt = loss_mkt_sum / denom
            l_cs = loss_cs_sum / denom
            l_tot = loss_tot_sum / denom
            pyth_err = (l_tot - (l_mkt + l_cs)).abs()
            # Use `l_mkt + l_cs` as backward loss so `mu_tilde`'s exact zero-mean orthogonality
            # yields literal `0.000e+00` market-shock gradient in trunk (zero FP rounding bleed)!
            loss_opt = (l_mkt + l_cs).to(dtype=h.dtype)
            return {
                "loss_total": loss_opt,
                "loss_total_direct": l_tot.to(dtype=h.dtype),
                "loss_mkt": l_mkt.to(dtype=h.dtype),
                "loss_cs": l_cs.to(dtype=h.dtype),
                "pythagorean_residual_abs": pyth_err.to(dtype=h.dtype),
                "mu_raw": pred_causal["mu_raw"],
                "mu_bar": pred_causal["mu_bar"],
                "mu_tilde": pred_causal["mu_tilde"],
            }


# ---------------------------------------------------------------------------
# 7. `VolOrthogonalPrivateLeverageEpistemicHead` (`#842 Law 5` / `#824 §8.5`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1EpistemicLeverageConfig:
    """Configuration for private frozen `8`-dim vol-orthogonal ridge leverage epistemic head."""

    hidden_dim: int = 128
    proj_dim: int = 8
    ridge_lambda: float = 1.0
    forgetting_decay: float = 1.0
    proj_seed: int = 15001
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.hidden_dim < 2 or self.proj_dim < 1 or self.proj_dim > self.hidden_dim:
            raise ValueError(
                f"Require 1 <= proj_dim <= hidden_dim, got ({self.proj_dim}, {self.hidden_dim})"
            )
        if not (math.isfinite(self.ridge_lambda) and self.ridge_lambda > 0.0):
            raise ValueError(f"ridge_lambda must be finite > 0, got {self.ridge_lambda}")
        if not (math.isfinite(self.forgetting_decay) and 0.0 < self.forgetting_decay <= 1.0):
            raise ValueError(f"forgetting_decay must be in (0, 1], got {self.forgetting_decay}")
        object.__setattr__(self, "active_fm8_codes", _validate_fm8_codes(self.active_fm8_codes))


def _batched_spd_cholesky_inv_once_fp64(a_batch: Tensor) -> tuple[Tensor, Tensor]:
    """Pure-tensor batched FP64 Cholesky inverse `[P, d, d]` (`0` cuSOLVER, `0` host syncs)."""
    p_cnt, d_dim = int(a_batch.shape[0]), int(a_batch.shape[1])
    dev = a_batch.device
    a_sym = 0.5 * (a_batch + a_batch.transpose(-2, -1))
    ok = torch.isfinite(a_sym).reshape(p_cnt, -1).all(dim=-1)
    row_idx = torch.arange(d_dim, device=dev)
    cols: list[Tensor] = []
    for j in range(d_dim):
        col = a_sym[:, :, j]
        if cols:
            l_prev = torch.stack(cols, dim=-1)  # [P, d, j]
            col = col - torch.einsum("pdk,pk->pd", l_prev, l_prev[:, j, :])
        diag_j = col[:, j]
        ok = ok & torch.isfinite(diag_j) & (diag_j > 1e-30)
        l_jj = torch.sqrt(diag_j.clamp_min(1e-30))
        at_j = (row_idx == j)[None, :]
        below = (row_idx > j)[None, :]
        l_col = torch.where(
            at_j,
            l_jj[:, None],
            torch.where(below, col / l_jj[:, None], torch.zeros_like(col)),
        )
        cols.append(l_col)
    l_mat = torch.stack(cols, dim=-1)  # [P, d, d]

    eye_b = torch.eye(d_dim, device=dev, dtype=torch.float64)[None, :, :]
    y_rows: list[Tensor] = []
    for i in range(d_dim):
        rhs = eye_b[:, i, :].expand(p_cnt, d_dim)
        if y_rows:
            y_prev = torch.stack(y_rows, dim=1)  # [P, i, d]
            rhs = rhs - torch.einsum("pk,pkd->pd", l_mat[:, i, :i], y_prev)
        y_i = rhs / l_mat[:, i, i : i + 1].clamp_min(1e-30)
        y_rows.append(y_i)
    y_mat = torch.stack(y_rows, dim=1)  # [P, d, d] == L^{-1}

    prec = torch.matmul(y_mat.transpose(-2, -1), y_mat)
    prec = 0.5 * (prec + prec.transpose(-2, -1))
    ok = ok & torch.isfinite(prec).reshape(p_cnt, -1).all(dim=-1)
    return prec, ok


def _batched_spd_inv_fp64_nosync(
    g_batch: Tensor, lam: float, *, max_inv_residual: float = 1e-11
) -> tuple[Tensor, Tensor, Tensor]:
    """Batched transactional FP64 SPD inverse `[P, d, d]` (`0` cuSOLVER, `0` host syncs).

    Attempts exact un-jittered Cholesky factorization first and verifies
    `||G_stored @ P - I||_inf < max_inv_residual` on the stored Gram matrix (`#1072 P0-F1-04`).
    If Tier-1 fails (e.g. near-singular input), falls back to regularized `G_reg = G + jit * I`
    and returns `(G_reg, G_reg^{-1})` consistently ONLY when `||G_reg @ P - I||_inf < 1e-11`;
    otherwise `ok_final = False` triggers atomic rollback to previous `(gram_mat, prec_mat)`.
    """
    d_dim = int(g_batch.shape[1])
    dev = g_batch.device
    eye = torch.eye(d_dim, device=dev, dtype=torch.float64)[None, :, :]
    g_sym = 0.5 * (g_batch + g_batch.transpose(-2, -1))

    # Tier 1: exact un-jittered Cholesky inverse with certified matrix inf-norm residual on `g_sym`
    prec1, ok1 = _batched_spd_cholesky_inv_once_fp64(g_sym)
    res1 = (torch.matmul(g_sym, prec1) - eye).abs().sum(dim=-1).amax(dim=-1)
    ok1 = ok1 & torch.isfinite(res1) & (res1 < max_inv_residual)

    # Tier 2: pure-tensor regularized fallback (`0` host syncs) — stores `g_reg` consistently!
    tr_g = torch.diagonal(g_sym, dim1=-2, dim2=-1).sum(dim=-1)  # [P]
    tr_floor = torch.maximum(tr_g / float(max(1, d_dim)), torch.full_like(tr_g, float(lam)))
    g_reg = g_sym + (1e-6 * tr_floor)[:, None, None] * eye
    g_reg = 0.5 * (g_reg + g_reg.transpose(-2, -1))
    prec2, ok2 = _batched_spd_cholesky_inv_once_fp64(g_reg)
    res2 = (torch.matmul(g_reg, prec2) - eye).abs().sum(dim=-1).amax(dim=-1)
    ok2 = ok2 & torch.isfinite(res2) & (res2 < max_inv_residual)

    ok_final = ok1 | ok2
    g_stored = torch.where(ok1[:, None, None], g_sym, g_reg)
    prec_final = torch.where(ok1[:, None, None], prec1, prec2)
    return g_stored, prec_final, ok_final


class VolOrthogonalPrivateLeverageEpistemicHead(nn.Module):
    """Private frozen `8`-dim matured ridge leverage residualized OOF (`#842 Law 5`, `#824 §8.5`).

    - Strictly private to standalone `F1` (`0` cross-family inputs, `0-XOR` detached `h.detach()`).
    - `0` linear solves inside `forward()`: evaluates `u_{it} = phi^T P_{p,t} phi` (`O(N * 64)`),
      where `P_{p,t} = (lambda I + sum_{s<t, matured} w_s phi_s phi_s^T)^{-1}` is cached strictly
      inside `update_matured(...)`!
    - Residualizes `u_orth = u - E_hat[u | 1, log_sigma, log_liq, coverage]` with OOF-fitted
      coefficients (`fit_oof_residualizer(...)`) and combines `r_hat = r_vol + gamma * u_orth`
      (`gamma >= 0.0`), strictly per FM-8 partition (`0-ULP` cross-partition isolation!).
    - When `enabled=False`: allocates ZERO buffers/parameters (`0` global RNG draws) and returns
      zero scores (`0-ULP` OFF).
    """

    def __init__(self, config: F1EpistemicLeverageConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F1EpistemicLeverageConfig()
        self.hidden_dim = int(self.config.hidden_dim)
        self.proj_dim = int(self.config.proj_dim)
        self.active_fm8_codes = _validate_fm8_codes(self.config.active_fm8_codes)
        self.n_partitions = len(self.active_fm8_codes)
        self.enabled = bool(self.config.enabled)

        if self.enabled:
            # Deterministic isolated CPU Generator -> ZERO mutation of global PyTorch RNG!
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(self.config.proj_seed))
            raw = torch.randn((self.hidden_dim, self.proj_dim), generator=gen, dtype=torch.float64)
            q_mat, _ = torch.linalg.qr(raw, mode="reduced")
            self.register_buffer("proj_mat", q_mat.contiguous())
            eye_p = torch.eye(self.proj_dim, dtype=torch.float64)[None, :, :].repeat(
                self.n_partitions, 1, 1
            )
            self.register_buffer("gram_mat", eye_p * float(self.config.ridge_lambda))
            self.register_buffer("prec_mat", eye_p * (1.0 / float(self.config.ridge_lambda)))
            # Per-partition OOF residualizer `[1, log_sigma, log_liq, coverage] -> u`
            self.register_buffer(
                "resid_beta", torch.zeros((self.n_partitions, 4), dtype=torch.float64)
            )
            # Per-partition OOF vol baseline `[1, log_sigma] -> proper_loss`
            self.register_buffer(
                "vol_beta", torch.zeros((self.n_partitions, 2), dtype=torch.float64)
            )
            # Non-negative epistemic weight `gamma_p >= 0`
            self.register_buffer(
                "gamma_epi", torch.zeros((self.n_partitions,), dtype=torch.float64)
            )
            self.register_buffer(
                "n_matured_steps", torch.zeros((self.n_partitions,), dtype=torch.int64)
            )

    def _project_detached_fp64(self, h: Tensor, ok: Tensor) -> Tensor:
        h_s = torch.where(ok[:, None], h.detach().to(torch.float64), 0.0)
        p_mat = self.proj_mat.to(device=h.device, dtype=torch.float64)
        return torch.matmul(h_s, p_mat)  # [N, proj_dim]

    def update_matured(
        self,
        h_origin: Tensor,
        *,
        weights: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> None:
        """Accumulate matured origin features into `gram_mat` and refresh cached `prec_mat`."""
        _reject_low_precision_dtype(h_origin, "VolOrthogonalPrivateLeverageEpistemicHead.h_origin")
        if not self.enabled:
            return
        if h_origin.ndim != 2 or int(h_origin.shape[1]) != self.hidden_dim:
            raise ValueError(
                f"Expected h_origin shape [N, {self.hidden_dim}], got {tuple(h_origin.shape)}"
            )
        n_a = int(h_origin.shape[0])
        if n_a == 0:
            return
        with torch.no_grad(), torch.amp.autocast(device_type=h_origin.device.type, enabled=False):
            dev = h_origin.device
            ok = _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=h_origin)
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok & legal_pid
            if weights is not None:
                _reject_low_precision_dtype(weights, "epistemic.update_matured.weights")
                if weights.ndim != 1 or int(weights.shape[0]) != n_a:
                    raise ValueError(f"WEIGHTS_SHAPE_MISMATCH: expected ({n_a},)")
                w_raw = weights.to(device=dev, dtype=torch.float64)
                ok = ok & torch.isfinite(w_raw) & (w_raw > 0.0)
                w_use = torch.where(ok, w_raw, torch.zeros_like(w_raw))
            else:
                w_use = ok.to(dtype=torch.float64)

            phi = self._project_detached_fp64(h_origin, ok)  # [N, d_p]
            eye = torch.eye(self.proj_dim, device=dev, dtype=torch.float64)
            lam = float(self.config.ridge_lambda)
            dec = float(self.config.forgetting_decay)

            g_prev_all = self.gram_mat.to(device=dev, dtype=torch.float64)
            p_prev_all = self.prec_mat.to(device=dev, dtype=torch.float64)
            g_cand_list: list[Tensor] = []
            has_obs_list: list[Tensor] = []
            for p_idx in range(self.n_partitions):
                g_prev = g_prev_all[p_idx]
                if p_idx < len(codes):
                    code = int(codes[p_idx])
                    pm = (pid == code) & ok
                    w_p = torch.where(pm, w_use, torch.zeros_like(w_use))
                    delta_g = torch.einsum("n,nd,ne->de", w_p, phi, phi)
                    has_obs_p = (w_p.sum() > 0.0) & torch.isfinite(delta_g).all()
                    # Preserve exact ridge floor `lam * I` under decay
                    g_cand = dec * (g_prev - lam * eye) + lam * eye + delta_g
                    g_cand = 0.5 * (g_cand + g_cand.transpose(0, 1))
                    g_next_p = torch.where(has_obs_p, g_cand, g_prev)
                else:
                    has_obs_p = torch.zeros((), device=dev, dtype=torch.bool)
                    g_next_p = g_prev
                g_cand_list.append(g_next_p)
                has_obs_list.append(has_obs_p)

            g_next_all = torch.stack(g_cand_list, dim=0)  # [P, d_p, d_p]
            has_obs_all = torch.stack(has_obs_list, dim=0)  # [P]
            # Batched pure-tensor FP64 Cholesky inverse: `0` cuSOLVER, `0` syncs (`P0-F1-04`)!
            g_stored_all, prec_cand_all, ok_inv_all = _batched_spd_inv_fp64_nosync(g_next_all, lam)
            commit_all = has_obs_all & ok_inv_all
            c3 = commit_all[:, None, None]
            self.gram_mat.copy_(
                torch.where(c3, g_stored_all, g_prev_all).to(device=self.gram_mat.device)
            )
            self.prec_mat.copy_(
                torch.where(c3, prec_cand_all, p_prev_all).to(device=self.prec_mat.device)
            )
            self.n_matured_steps.add_(
                commit_all.to(device=self.n_matured_steps.device, dtype=torch.int64)
            )

    def fit_oof_residualizer(
        self,
        raw_leverage: Tensor,
        log_sigma: Tensor,
        log_liq: Tensor,
        coverage: Tensor,
        proper_loss: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        min_t_stat: float = 1.96,
    ) -> dict[str, Any]:
        """Fit OOF vol/liq/cov residualizer & White-`t` + split-half gated `gamma >= 0`."""
        for nm, t in (
            ("raw_leverage", raw_leverage),
            ("log_sigma", log_sigma),
            ("log_liq", log_liq),
            ("coverage", coverage),
            ("proper_loss", proper_loss),
        ):
            _reject_low_precision_dtype(t, f"fit_oof_residualizer.{nm}")
        if not (math.isfinite(min_t_stat) and min_t_stat >= 0.0):
            raise ValueError(f"min_t_stat must be finite >= 0, got {min_t_stat}")
        if raw_leverage.ndim != 1:
            raise ValueError(
                f"raw_leverage_SHAPE_MISMATCH: expected 1D (N,), got {tuple(raw_leverage.shape)}"
            )
        if not self.enabled:
            return {"fitted": False, "enabled": False}
        n_a = int(raw_leverage.shape[0])
        for nm, t in (
            ("log_sigma", log_sigma),
            ("log_liq", log_liq),
            ("coverage", coverage),
            ("proper_loss", proper_loss),
        ):
            if t.ndim != 1 or int(t.shape[0]) != n_a:
                raise ValueError(f"{nm}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(t.shape)}")
        dev = raw_leverage.device
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
            ok = (
                _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=raw_leverage)
                & torch.isfinite(log_sigma)
                & torch.isfinite(log_liq)
                & torch.isfinite(coverage)
                & torch.isfinite(proper_loss)
            )
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok & legal_pid
            u64 = raw_leverage.detach().to(device=dev, dtype=torch.float64)
            ls64 = log_sigma.detach().to(device=dev, dtype=torch.float64)
            ll64 = log_liq.detach().to(device=dev, dtype=torch.float64)
            cv64 = coverage.detach().to(device=dev, dtype=torch.float64)
            loss64 = proper_loss.detach().to(device=dev, dtype=torch.float64)

            x_ctrl = torch.stack([torch.ones_like(ls64), ls64, ll64, cv64], dim=-1)  # [N, 4]
            x_vol = torch.stack([torch.ones_like(ls64), ls64], dim=-1)  # [N, 2]
            eye4 = torch.eye(4, device=dev, dtype=torch.float64) * 1e-10
            eye2 = torch.eye(2, device=dev, dtype=torch.float64) * 1e-10
            max_cov_orth = 0.0
            n_fitted_parts = 0

            for p_idx, code in enumerate(codes):
                pm = (pid == int(code)) & ok
                cnt = int(pm.sum().detach().cpu().item())
                if cnt < 8:
                    continue
                xc = x_ctrl[pm]
                xv = x_vol[pm]
                up = u64[pm]
                lp = loss64[pm]
                # Exact FP64 OLS `[1, log_sigma, log_liq, coverage] -> u`
                beta_r = torch.linalg.solve(xc.transpose(0, 1) @ xc + eye4, xc.transpose(0, 1) @ up)
                u_orth = up - xc @ beta_r
                # Exact FP64 vol baseline `[1, log_sigma] -> proper_loss`
                beta_v = torch.linalg.solve(xv.transpose(0, 1) @ xv + eye2, xv.transpose(0, 1) @ lp)
                r_vol = xv @ beta_v
                res_loss = lp - r_vol

                # White heteroskedastic `t`-stat + chronological split-half gate (`#905 P1-01`)
                u_c = u_orth - u_orth.mean()
                r_c = res_loss - res_loss.mean()
                s_uu = (u_c * u_c).sum()
                s_ru = (r_c * u_c).sum()
                gamma_raw = s_ru / (s_uu + 1e-12)
                eps_l = r_c - gamma_raw * u_c
                white_var = ((u_c * eps_l).pow(2).sum()) / (s_uu.pow(2) + 1e-24)
                t_stat = gamma_raw / torch.sqrt(white_var.clamp_min(1e-24))
                half = cnt // 2
                u1, r1 = u_c[:half], r_c[:half]
                u2, r2 = u_c[half:], r_c[half:]
                cov_h1 = ((r1 - r1.mean()) * (u1 - u1.mean())).mean()
                cov_h2 = ((r2 - r2.mean()) * (u2 - u2.mean())).mean()
                admit_gamma = (
                    (gamma_raw > 0.0)
                    & (t_stat >= float(min_t_stat))
                    & (cov_h1 > 0.0)
                    & (cov_h2 > 0.0)
                )
                gamma_p = torch.where(admit_gamma, gamma_raw, torch.zeros_like(gamma_raw))

                self.resid_beta[p_idx].copy_(beta_r.to(device=self.resid_beta.device))
                self.vol_beta[p_idx].copy_(beta_v.to(device=self.vol_beta.device))
                self.gamma_epi[p_idx].copy_(gamma_p.to(device=self.gamma_epi.device))
                # Track empirical orthogonality `<u_orth, [1, log_sigma, log_liq, coverage]>`
                orth_vec = (xc.transpose(0, 1) @ u_orth).abs() / float(cnt)
                max_cov_orth = max(max_cov_orth, float(orth_vec.max().detach().cpu().item()))
                n_fitted_parts += 1

            return {
                "fitted": n_fitted_parts > 0,
                "n_fitted_partitions": n_fitted_parts,
                "max_abs_control_orthogonality": max_cov_orth,
            }

    def forward(
        self,
        h: Tensor,
        *,
        log_sigma: Tensor,
        log_liq: Tensor,
        coverage: Tensor,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute detached `0`-solve ridge leverage, vol-orthogonal `u_orth`, & `combined_risk`."""
        _reject_low_precision_dtype(h, "VolOrthogonalPrivateLeverageEpistemicHead.h")
        for nm, t in (("log_sigma", log_sigma), ("log_liq", log_liq), ("coverage", coverage)):
            _reject_low_precision_dtype(t, f"VolOrthogonalPrivateLeverageEpistemicHead.{nm}")
        if h.ndim != 2 or int(h.shape[1]) != self.hidden_dim:
            raise ValueError(f"Expected h shape [N, {self.hidden_dim}], got {tuple(h.shape)}")
        n_a = int(h.shape[0])
        dev = h.device
        for nm, t in (("log_sigma", log_sigma), ("log_liq", log_liq), ("coverage", coverage)):
            if t.ndim != 1 or int(t.shape[0]) != n_a:
                raise ValueError(f"{nm}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(t.shape)}")
        if not self.enabled or n_a == 0:
            z = torch.zeros((n_a,), device=dev, dtype=h.dtype)
            return {
                "raw_leverage": z,
                "u_orth": z,
                "r_vol": z,
                "combined_risk": z,
                "epistemic_score": z,
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok = (
                _resolve_valid_1d(n_a, dev, valid_mask, extra_finite=h)
                & torch.isfinite(log_sigma)
                & torch.isfinite(log_liq)
                & torch.isfinite(coverage)
            )
            pid, codes, legal_pid = _resolve_pid_1d(
                n_a, dev, fm8_partition_ids, self.active_fm8_codes
            )
            ok = ok & legal_pid
            phi = self._project_detached_fp64(h, ok)  # [N, d_p], detached `0-XOR`!

            ls64 = torch.where(ok, log_sigma.detach().to(device=dev, dtype=torch.float64), 0.0)
            ll64 = torch.where(ok, log_liq.detach().to(device=dev, dtype=torch.float64), 0.0)
            cv64 = torch.where(ok, coverage.detach().to(device=dev, dtype=torch.float64), 0.0)
            x_ctrl = torch.stack([torch.ones_like(ls64), ls64, ll64, cv64], dim=-1)  # [N, 4]
            x_vol = torch.stack([torch.ones_like(ls64), ls64], dim=-1)  # [N, 2]

            u_raw = torch.zeros((n_a,), device=dev, dtype=torch.float64)
            u_orth = torch.zeros((n_a,), device=dev, dtype=torch.float64)
            r_vol = torch.zeros((n_a,), device=dev, dtype=torch.float64)
            r_comb = torch.zeros((n_a,), device=dev, dtype=torch.float64)

            for p_idx, code in enumerate(codes):
                pm = (pid == int(code)) & ok
                prec_p = self.prec_mat[p_idx].to(device=dev, dtype=torch.float64)
                # Pure `O(N * d_p^2)` matmul: ZERO linear solves in `forward()`!
                u_p = ((phi @ prec_p) * phi).sum(dim=-1).clamp_min(0.0)
                beta_r = self.resid_beta[p_idx].to(device=dev, dtype=torch.float64)
                beta_v = self.vol_beta[p_idx].to(device=dev, dtype=torch.float64)
                gamma_p = self.gamma_epi[p_idx].to(device=dev, dtype=torch.float64).clamp_min(0.0)
                uo_p = u_p - x_ctrl @ beta_r
                rv_p = x_vol @ beta_v
                rc_p = rv_p + gamma_p * uo_p
                u_raw = torch.where(pm, u_p, u_raw)
                u_orth = torch.where(pm, uo_p, u_orth)
                r_vol = torch.where(pm, rv_p, r_vol)
                r_comb = torch.where(pm, rc_p, r_comb)

            return {
                "raw_leverage": torch.where(ok, u_raw, 0.0).to(dtype=h.dtype),
                "u_orth": torch.where(ok, u_orth, 0.0).to(dtype=h.dtype),
                "r_vol": torch.where(ok, r_vol, 0.0).to(dtype=h.dtype),
                "combined_risk": torch.where(ok, r_comb, 0.0).to(dtype=h.dtype),
                "epistemic_score": torch.where(ok, u_orth, 0.0).to(dtype=h.dtype),
            }


def _tie_averaged_aurc_fp64(scores: Tensor, losses: Tensor) -> float:
    """Exact FP64 tie-averaged AURC (offline evaluation helper, not called in hot forward)."""
    s64 = scores.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    l64 = losses.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    n = int(s64.numel())
    if n < 2:
        raise ValueError(f"Need >= 2 observations for AURC, got {n}")
    order = torch.argsort(s64, stable=True)
    s_s = s64[order]
    l_s = l64[order]
    # Tie-group averaging so constant scores get exact flat full-coverage risk!
    _, counts = torch.unique_consecutive(s_s, return_counts=True)
    if int(counts.numel()) < n:
        starts = torch.zeros_like(counts)
        starts[1:] = torch.cumsum(counts[:-1], dim=0)
        l_avg = torch.empty_like(l_s)
        for st, ct in zip(starts.tolist(), counts.tolist(), strict=True):
            l_avg[st : st + ct] = l_s[st : st + ct].mean()
        l_s = l_avg
    ks = torch.arange(1, n + 1, dtype=torch.float64)
    return float((torch.cumsum(l_s, dim=0) / ks).mean().item())


def evaluate_vol_orthogonal_epistemic_gate(
    proper_losses: Tensor,
    r_vol: Tensor,
    combined_risk: Tensor,
    aleatoric_vol: Tensor,
    *,
    n_vol_strata: int = 5,
    valid_mask: Tensor | None = None,
) -> dict[str, Any]:
    """`#842 Law 5` gate: `True` IFF BOTH `delta_aurc_total < 0` AND `delta_within_vol < 0`."""
    for nm, t in (
        ("proper_losses", proper_losses),
        ("r_vol", r_vol),
        ("combined_risk", combined_risk),
        ("aleatoric_vol", aleatoric_vol),
    ):
        _reject_low_precision_dtype(t, f"evaluate_vol_orthogonal_epistemic_gate.{nm}")
    if int(n_vol_strata) < 2:
        raise ValueError(f"n_vol_strata must be >= 2, got {n_vol_strata}")
    if proper_losses.ndim != 1:
        raise ValueError(
            f"proper_losses_SHAPE_MISMATCH: expected 1D (N,), got {tuple(proper_losses.shape)}"
        )
    n_a = int(proper_losses.shape[0])
    for nm, t in (
        ("r_vol", r_vol),
        ("combined_risk", combined_risk),
        ("aleatoric_vol", aleatoric_vol),
    ):
        if t.ndim != 1 or int(t.shape[0]) != n_a:
            raise ValueError(f"{nm}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(t.shape)}")
    ok = _resolve_valid_1d(n_a, proper_losses.device, valid_mask)
    if bool((ok & (~torch.isfinite(proper_losses))).any().item()):
        raise ValueError("NON_FINITE_PROPER_LOSS_ON_ELIGIBLE")
    if bool((ok & (~torch.isfinite(combined_risk))).any().item()):
        raise ValueError("NON_FINITE_COMBINED_RISK_ON_ELIGIBLE")
    if bool((ok & (~torch.isfinite(r_vol))).any().item()):
        raise ValueError("NON_FINITE_VOL_RISK_ON_ELIGIBLE")
    if bool((ok & (~torch.isfinite(aleatoric_vol))).any().item()):
        raise ValueError("NON_FINITE_ALEATORIC_VOL_ON_ELIGIBLE")

    l_ok = proper_losses[ok].detach().to(device="cpu", dtype=torch.float64)
    rv_ok = r_vol[ok].detach().to(device="cpu", dtype=torch.float64)
    rc_ok = combined_risk[ok].detach().to(device="cpu", dtype=torch.float64)
    v_ok = aleatoric_vol[ok].detach().to(device="cpu", dtype=torch.float64)
    n = int(l_ok.numel())
    if n < 10:
        raise ValueError(f"Need >= 10 eligible obs for epistemic gate, got {n}")

    aurc_vol = _tie_averaged_aurc_fp64(rv_ok, l_ok)
    aurc_comb = _tie_averaged_aurc_fp64(rc_ok, l_ok)
    delta_total = aurc_comb - aurc_vol

    q_grid = torch.linspace(0.0, 1.0, int(n_vol_strata) + 1, dtype=torch.float64)
    edges = torch.quantile(v_ok, q_grid)
    within_deltas: list[float] = []
    for s_i in range(int(n_vol_strata)):
        ms = (v_ok >= edges[s_i]) & (
            v_ok <= edges[s_i + 1] if s_i == int(n_vol_strata) - 1 else v_ok < edges[s_i + 1]
        )
        if int(ms.sum().item()) < 5:
            continue
        a_v = _tie_averaged_aurc_fp64(rv_ok[ms], l_ok[ms])
        a_c = _tie_averaged_aurc_fp64(rc_ok[ms], l_ok[ms])
        within_deltas.append(a_c - a_v)

    delta_within = float(sum(within_deltas) / len(within_deltas)) if within_deltas else 0.0
    tol = (
        max(64.0, 4.0 * math.sqrt(float(n)))
        * float(torch.finfo(torch.float64).eps)
        * max(1.0, abs(aurc_vol))
    )
    passes = bool(within_deltas and delta_total < -tol and delta_within < -tol)
    return {
        "aurc_vol": aurc_vol,
        "aurc_combined": aurc_comb,
        "delta_aurc_total": delta_total,
        "delta_aurc_within_vol": delta_within,
        "n_vol_strata_used": len(within_deltas),
        "epistemic_beats_vol_only_aurc": passes,
    }


# ---------------------------------------------------------------------------
# 8. Unified Standalone `F1` Wave 3D Block Assembly (`D=128, L=2`, `0-ULP` OFF)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1Wave3DConfig:
    """Unified standalone `F1` Wave 3D config (`Law 1`: `D=128, L=2`; `enabled=False -> 0-ULP`)."""

    family: str = "F1"
    enabled: bool = True
    hidden_dim: int = 128
    num_heads: int = 4
    n_landmarks: int = 16
    complete_p_num_blocks: int = 2
    rank_budget_rho: float = 0.05
    spectral_cap: float = 2.0
    epistemic_proj_dim: int = 8
    macro_dim: int = 0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        validate_f1_standalone(self.family)
        object.__setattr__(self, "active_fm8_codes", _validate_fm8_codes(self.active_fm8_codes))


class F1Wave3DStandaloneCore(nn.Module):
    """Lean standalone `F1` (`Titans-LMM`) Wave 3D assembly composing all 7 certified pieces."""

    def __init__(self, config: F1Wave3DConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F1Wave3DConfig()
        validate_f1_standalone(self.config.family)
        self.enabled = bool(self.config.enabled)

        # Strict `G1` OFF-mode contract: ZERO child modules, params, buffers, or RNG when OFF!
        if not self.enabled:
            self.delta_mem: F1ContractiveDeltaProduct2 | None = None
            self.diff_csssa: F1LiquidityWeightedDiffCSSSA2 | None = None
            self.peri_ffn_1: F1PeriLNSwiGLUBlock | None = None
            self.peri_ffn_2: F1PeriLNSwiGLUBlock | None = None
            self.rank_budget: F1FrobeniusResidualRankBudget | None = None
            self.spectral_guard: F1FullSpectralWeightGuard | None = None
            self.ortho_loss: PythagoreanOrthoLossA | None = None
            self.epistemic_head: VolOrthogonalPrivateLeverageEpistemicHead | None = None
            return

        self.delta_mem = F1ContractiveDeltaProduct2(
            F1DeltaProduct2Config(
                hidden_dim=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                active_fm8_codes=self.config.active_fm8_codes,
                enabled=True,
            )
        )
        self.diff_csssa = F1LiquidityWeightedDiffCSSSA2(
            F1DiffCSSSA2Config(
                hidden_dim=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                n_landmarks=self.config.n_landmarks,
                complete_p_num_blocks=self.config.complete_p_num_blocks,
                active_fm8_codes=self.config.active_fm8_codes,
                enabled=True,
            )
        )
        self.peri_ffn_1 = F1PeriLNSwiGLUBlock(
            self.config.hidden_dim,
            complete_p_num_blocks=self.config.complete_p_num_blocks,
            enabled=True,
        )
        self.peri_ffn_2 = F1PeriLNSwiGLUBlock(
            self.config.hidden_dim,
            complete_p_num_blocks=self.config.complete_p_num_blocks,
            enabled=True,
        )
        self.rank_budget = F1FrobeniusResidualRankBudget(
            rho=self.config.rank_budget_rho,
            active_fm8_codes=self.config.active_fm8_codes,
            enabled=True,
        )
        self.spectral_guard = F1FullSpectralWeightGuard(
            max_sigma=self.config.spectral_cap,
            enabled=True,
        )
        self.ortho_loss = PythagoreanOrthoLossA(
            self.config.hidden_dim,
            macro_dim=self.config.macro_dim,
            active_fm8_codes=self.config.active_fm8_codes,
            enabled=True,
        )
        self.epistemic_head = VolOrthogonalPrivateLeverageEpistemicHead(
            F1EpistemicLeverageConfig(
                hidden_dim=self.config.hidden_dim,
                proj_dim=self.config.epistemic_proj_dim,
                active_fm8_codes=self.config.active_fm8_codes,
                enabled=True,
            )
        )

    def post_step_maintenance_(self) -> int:
        """Apply zero-sync FP64 full spectral weight guard (`<= 2.0`) after optimizer step."""
        if not self.enabled or self.spectral_guard is None:
            return 0
        return self.spectral_guard.apply_(self)

    def forward(
        self,
        h: Tensor,
        mem_state: Tensor | None = None,
        *,
        adv_usd: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward trunk representation (`enabled=False` -> literal `0-ULP` passthrough of `h`!)."""
        _reject_low_precision_dtype(h, "F1Wave3DStandaloneCore.h")
        if not self.enabled:
            return h
        if (
            self.delta_mem is None
            or self.diff_csssa is None
            or self.rank_budget is None
            or self.peri_ffn_1 is None
            or self.peri_ffn_2 is None
        ):
            return h
        if mem_state is None:
            raise ValueError("F1Wave3DStandaloneCore.forward requires mem_state when enabled=True")
        n_a = int(h.shape[0])
        if h.ndim != 2 or int(h.shape[1]) != self.config.hidden_dim:
            raise ValueError(
                f"Expected h shape [N, {self.config.hidden_dim}], got {tuple(h.shape)}"
            )
        if n_a == 0:
            return h
        ok_eff = _resolve_valid_1d(n_a, h.device, valid_mask, extra_finite=h)
        pid_eff, _, legal_pid = _resolve_pid_1d(
            n_a, h.device, fm8_partition_ids, self.config.active_fm8_codes
        )
        ok_eff = ok_eff & legal_pid
        h_mem = self.delta_mem.read(h, mem_state, fm8_partition_ids=pid_eff, valid_mask=ok_eff)
        h_csssa = self.diff_csssa(
            h_mem,
            adv_usd=adv_usd,
            fm8_partition_ids=pid_eff,
            valid_mask=ok_eff,
        )
        # Apply Frobenius rank-budget envelope to cross-sectional residual delta (`#842 Law 4`)
        h_b1_in = self.rank_budget(
            h_mem,
            h_csssa - h_mem,
            fm8_partition_ids=pid_eff,
            valid_mask=ok_eff,
        )
        h_b1 = self.peri_ffn_1(h_b1_in, valid_mask=ok_eff)
        return self.peri_ffn_2(h_b1, valid_mask=ok_eff)


def _is_f1_muon_excluded_owner(owner_chain: tuple[tuple[str, nn.Module], ...], name: str) -> bool:
    """Owner-module precedence check excluding concrete memories, `_SpectralLinear`, routers & BE.

    Matches concrete memory/spectral/router submodule types and path segments ONLY — never matching
    root backbone container names like `MarsTitanThreeMemoryV3` via generic `"memory"` (`#1072 G5`).
    """
    leaf = name.rsplit(".", 1)[-1]
    if leaf in _F1_BATCHENSEMBLE_ADAPTER_LEAVES:
        return True
    for mod_path, mod in owner_chain:
        if isinstance(mod, (F1ContractiveDeltaProduct2, PythagoreanOrthoLossA)):
            return True
        cls_low = type(mod).__name__.lower()
        if (
            "deltaproduct" in cls_low
            or "spectrallinear" in cls_low
            or "router" in cls_low
            or "memorybank" in cls_low
            or "neuromod" in cls_low
            or "writegate" in cls_low
            or "phasebinder" in cls_low
        ):
            return True
        if mod_path:
            segs = mod_path.lower().split(".")
            if any(
                seg in _F1_MUON_EXCLUDED_PATH_SEGS
                or seg.startswith("router_")
                or seg.endswith(("_memory", "_router", "_mem"))
                for seg in segs
            ):
                return True
    return False


def _classify_untagged_backbone_param(
    owner_chain: tuple[tuple[str, nn.Module], ...], name: str, param: nn.Parameter
) -> str:
    """Deterministic `INV-156/157` fallback for integrated F1 backbone params (`#1072 G5`)."""
    low = name.lower()
    leaf = low.rsplit(".", 1)[-1]
    if (
        param.ndim <= 1
        or leaf == "bias"
        or leaf in _F1_BATCHENSEMBLE_ADAPTER_LEAVES
        or "norm" in low
        or "logit" in low
        or "layer_scale" in low
        or "tau_raw" in low
    ):
        return F1_ROLE_NO_DECAY
    if _is_f1_muon_excluded_owner(owner_chain, name):
        return F1_ROLE_ZERO_INIT_GATES_AND_HEADS
    if any(
        tok in low for tok in ("head", "gate_proj", "read_gate", "embed", "out_proj", "readout")
    ):
        return F1_ROLE_ZERO_INIT_GATES_AND_HEADS
    if param.ndim == 2 and min(int(param.shape[0]), int(param.shape[1])) >= 2:
        return F1_ROLE_MUON_HIDDEN
    return F1_ROLE_ZERO_INIT_GATES_AND_HEADS


def build_f1_optimizer_param_groups(
    model: nn.Module,
    *,
    base_lr: float = 3e-4,
    weight_decay: float = 1e-2,
    muon_lr_scale: float = 5.0,
    modular_duality: bool = True,
    allow_untagged_backbone: bool = False,
) -> list[dict[str, Any]]:
    """Explicit `INV-156/157` + `AS6-08` optimizer group partitioner for standalone `F1`.

    Uses explicit `_v15_param_role` attributes with owner-module precedence (`#1003 G5`):
      - `f1_muon_hidden`: `use_muon=True`, `lr = base_lr * muon_lr_scale`,
        `weight_decay = weight_decay / muon_lr_scale` (`lr * wd == base_lr * wd` per `AS6-08`).
        Memory modules (`delta_mem.*`), `_SpectralLinear`, routers, readout heads, zero-init gates,
        and BatchEnsemble adapters (`r_in`/`s_mid`/etc.) are NEVER routed to Muon.
      - `f1_zero_init_gates_and_heads`: `use_muon=False`, `lr = base_lr`, `weight_decay = wd`
        (covering memory projections `delta_mem.{q,k,v,out}_proj`, zero-init gates, & heads).
      - `f1_scalars_spheres_norms_biases_no_decay`: `use_muon=False`, `lr = base_lr`, `wd = 0.0`
        (protecting `beta_logit [2,4]`, `theta_logit [2,4]`, `householder_u [2,4,32]`, norms,
        `layer_scale`, `tau_raw`, `lambda_logit`, `alpha_logit`, BatchEnsemble adapters, & biases).
    """
    if not (math.isfinite(base_lr) and base_lr > 0.0):
        raise ValueError(f"base_lr must be finite > 0, got {base_lr}")
    if not (math.isfinite(weight_decay) and weight_decay >= 0.0):
        raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay}")
    if not (math.isfinite(muon_lr_scale) and muon_lr_scale > 0.0):
        raise ValueError(f"muon_lr_scale must be finite > 0, got {muon_lr_scale}")

    # Build module-path lookup so owner-module precedence works across any integrated tree (`G5`)
    mod_by_path: dict[str, nn.Module] = dict(model.named_modules())

    def _owner_chain_for(param_name: str) -> tuple[tuple[str, nn.Module], ...]:
        parts = param_name.split(".")[:-1]
        chain: list[tuple[str, nn.Module]] = [("", model)]
        cur = ""
        for part in parts:
            cur = f"{cur}.{part}" if cur else part
            sub = mod_by_path.get(cur)
            if sub is not None:
                chain.append((cur, sub))
        return tuple(chain)

    buckets: dict[str, list[nn.Parameter]] = {r: [] for r in F1_VALID_PARAM_ROLES}
    bucket_names: dict[str, list[str]] = {r: [] for r in F1_VALID_PARAM_ROLES}
    seen_ids: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid_mem = id(param)
        if pid_mem in seen_ids:
            continue
        seen_ids.add(pid_mem)
        owner_chain = _owner_chain_for(name)
        role = getattr(param, "_v15_param_role", None)
        if role not in F1_VALID_PARAM_ROLES:
            if not allow_untagged_backbone:
                raise ValueError(
                    f"UNREGISTERED_F1_PARAM_ROLE: parameter {name!r} (shape={tuple(param.shape)}) "
                    f"lacks valid _v15_param_role (got {role!r})"
                )
            role = _classify_untagged_backbone_param(owner_chain, name, param)
        elif role == F1_ROLE_MUON_HIDDEN and _is_f1_muon_excluded_owner(owner_chain, name):
            role = F1_ROLE_ZERO_INIT_GATES_AND_HEADS
        buckets[role].append(param)
        bucket_names[role].append(name)

    specs: tuple[tuple[str, bool, float, float], ...] = (
        (
            F1_ROLE_MUON_HIDDEN,
            True,
            float(base_lr) * float(muon_lr_scale),
            float(weight_decay) / float(muon_lr_scale),
        ),
        (F1_ROLE_ZERO_INIT_GATES_AND_HEADS, False, float(base_lr), float(weight_decay)),
        (F1_ROLE_NO_DECAY, False, float(base_lr), 0.0),
    )
    groups: list[dict[str, Any]] = []
    for role, use_muon, lr_g, wd_g in specs:
        if not buckets[role]:
            continue
        entry: dict[str, Any] = {
            "name": role,
            "params": buckets[role],
            "param_names": bucket_names[role],
            "use_muon": use_muon,
            "lr": lr_g,
            "weight_decay": wd_g,
        }
        if use_muon:
            entry["modular_duality"] = bool(modular_duality)
        groups.append(entry)
    return groups

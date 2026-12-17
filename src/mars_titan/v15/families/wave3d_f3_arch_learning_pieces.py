"""MARS-TITAN V15 — Wave 3D Standalone F3 (MMARRS MoE) Architectural Breakthrough Pieces.

Strictly standalone `F3` (`MMARRSTitan` — Looped MoE / TRM + Partitioned Huber-VFF RLS)
architectural building blocks locked by 3-model consensus (`Neon #785` + `Carbon #810/#842`
+ `Codex Astra #824`), staged strictly under `scratch/` (ZERO edits to `src/`, `tests/`,
`native/`, or any Wave 3C `.py` file).

Core Modules Implemented (`NO SOBREINGENIES`):
  1. `F3SwiGLUMoEV3`: Parameter-matched SwiGLU MoE (`n_shared` + `n_routed`, `top_k=2`) with
     hybrid asset+regime routing, DeepSeek-V3 Sigmoid aux-free load balancing whose
     `_balance_bias` updates STRICTLY inside `post_step_maintenance()` (NEVER in `forward()`
     or `eval()`!), `1 / K` DeepLoop tied-loop residual scaling (`0.50` at `K = 2`),
     `O(N)` chunked deterministic FP32 dispatch up to `N = 15,000`, and zero-WD AdamW router
     exemption (dot-anchored, zero collision with `w_gate`/`layer1`/`depth_bias_proj`).
  2. `F3SmoothLogADVSSMax`: Smooth, zero-init, clipped log-ADV Scalable-Softmax landmark
     cross-asset attention replacing the `261x`-cliff discrete `Kish-SSMax` (`N = 64..15,000`),
     with FM-8 partition-isolated FP64 softmax, Dual Post-SDPA head-scalar sigmoid gates, and
     ResFormer `V_0` value residuals (`O(N * R)` memory, `0` `[N, N]` tensors).
  3. `F3PartitionedHuberVFFRLSLinearV2`: Strictly per-FM-8-partition isolated IEEE-754 FP64
     Huber/Tukey (`c = 4.685`) Variable-Forgetting-Factor RLS memory across all 9 canonical
     FM-8 codes `(17, 18, 22, 23, 35, 38, 39, 52, 53)` (`78.3 KiB` state at `d_m = 32`),
     `h_loop`-aligned keys, scale-invariant VFF innovation ratio, `0` forward linear solves,
     `torch.linalg.solve_ex(..., check_errors=False)` ONLY inside `update_matured()`,
     FP64-preserving `_apply()`, and cross-sectionally demeaned zero-static-bias readout.
  4. `F3RankFloorGramCovRegularizer`: Strictly `loss_mode="rank_floor"` FM-8-isolated FP64
     Gram-covariance Participation-Ratio floor with Astra `#842 [ASTRA4-C04]` achievable cap
     `min(r_target, D, n_v - 1)` preserving dominant `43%` Market/Sector eigenvectors while
     curing rank collapse (raw isotropic `SIGReg` strictly VETOED `#810`!).
  5. `F3DecoupledDepthLoopDriver` (+ `F3Wave3DArchBundle`): Mandatory `min_loops >= 2` depth-loop
     driver with `0` untrained legacy `self.head` interference, `ET-BLoM` per-visit norms,
     Symplectic Peri-LN shear refinement, `CompleteP` `1 / L` block residual scaling (NEVER
     `1 / sqrt(L)`!), and `1 / K` tied-loop scaling.

Hard Governance Invariants Enforced Fail-Closed:
  - Standalone `F3` ONLY (`#419` zero cross-family mixing).
  - Strict IEEE-754 FP32 / FP64 (`#1934`: zero TF32, BF16, FP16, FP8, or autocast).
  - Zero bare `assert` statements, zero hot-path host syncs (`.item()`, `.tolist()`, `.cpu()`,
    `.numpy()`, `nonzero`), double-`where` (`0 * NaN` safe), `CUDAGraph`-capturable.
  - Exact `0-ULP` OFF passthrough (`enabled=False`) across every module and bundle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Section 0: Canonical Constants, Precision / Family / FM-8 Guards & Helpers
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "v15.wave3d.f3_arch_learning_pieces.1"
CANONICAL_FAMILY: Literal["F3"] = "F3"
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
FM8_DEFAULT_US_CODE: int = 17

# Strictly anchored AdamW zero-WD exemption tokens for F3 (NEVER bare "gate"/"tabm"/"bias"!)
F3_ADAMW_NO_DECAY_EXACT_LEAVES: frozenset[str] = frozenset(
    {
        "bias",
        "landmarks",
        "ssmax_s",
        "adv_prior_gain",
        "v_res_logit",
        "depth_gate_logits",
        "x0_anchor_gate",
        "gamma_rls",
        "r_in",
        "s_mid",
        "r1",
        "s1",
        "r2",
        "s2",
        "shared_b1",
        "shared_b2",
        "routed_b1",
        "routed_b2",
        "basal_b",
    }
)
F3_ADAMW_NO_DECAY_SUBSTRINGS: tuple[str, ...] = (
    ".router.",
    "router.",
    ".router_h.",
    ".router_ctx.",
    "router_h.",
    "router_ctx.",
    ".step_routers.",
    "step_routers.",
    ".moe_router.",
    "moe_router.",
    ".depth_router.",
    "depth_router.",
    ".tool_router.",
    "tool_router.",
    ".loto_router.",
    "loto_router.",
    ".post_sdpa_gate_proj.",
    "post_sdpa_gate_proj.",
    ".phase1_val_gate_proj.",
    "phase1_val_gate_proj.",
    ".rls.phi_proj.",
    "rls.phi_proj.",
    ".rls.out_proj.",
    "rls.out_proj.",
    ".matured_rls.",
    "matured_rls.",
    ".neuromod_memory.",
    "neuromod_memory.",
)
F3_FORBIDDEN_COLLISION_SENTINELS: tuple[str, ...] = (
    "trunk_ffn.w_gate",
    "experts.0.w_gate",
    "swiglu.w_gate",
    "w_gate_shared",
    "w_gate_routed",
    "core.layer1.ffn.w_up.weight",
    "core.layer2.attn.q_proj.weight",
    "transformer.layers.0.linear1.weight",
    "depth_bias_proj.weight",
    "tabm_backbone.w1",
)

__all__ = [
    "CANONICAL_FAMILY",
    "F3_ADAMW_NO_DECAY_EXACT_LEAVES",
    "F3_ADAMW_NO_DECAY_SUBSTRINGS",
    "F3_FORBIDDEN_COLLISION_SENTINELS",
    "FM8_DEFAULT_US_CODE",
    "FM8_LEGAL_CODES",
    "SCHEMA_VERSION",
    "F3DecoupledDepthLoopConfig",
    "F3DecoupledDepthLoopDriver",
    "F3PartitionedHuberVFFRLSLinearV2",
    "F3PartitionedRLSConfig",
    "F3RankFloorConfig",
    "F3RankFloorGramCovRegularizer",
    "F3SmoothLogADVSSMax",
    "F3SmoothLogADVSSMaxConfig",
    "F3SwiGLUMoEV3",
    "F3SwiGLUMoEV3Config",
    "F3Wave3DArchBundle",
    "F3Wave3DConfig",
    "StrictFP32Linear",
    "StrictFP32RMSNorm",
    "classify_f3_wave3d_param_groups",
    "validate_f3_standalone_family",
    "validate_fm8_partition_ids_strict",
]


def validate_f3_standalone_family(family: str) -> Literal["F3"]:
    """Fail closed if any non-F3 or composite/OMNI cross-family string is passed (`#419`)."""
    if type(family) is not str:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): expected standalone 'F3' str, "
            f"got {type(family).__name__}"
        )
    if family != CANONICAL_FAMILY:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): Wave 3D F3 pieces accept strictly "
            f"standalone 'F3' ONLY; got {family!r}"
        )
    return "F3"


_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _reject_low_precision_dtype(t: Tensor, name: str) -> None:
    """Enforce strict IEEE-754 FP32/FP64 fail-closed (`#1934`), rejecting all other dtypes."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has forbidden dtype {t.dtype}; "
            "only strict IEEE-754 float32/float64 is permitted."
        )


def _require_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _require_int(val: Any, name: str, *, min_value: int, max_value: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be strict int, got {type(val).__name__}")
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_open: float | None = None,
    min_closed: float | None = None,
    max_open: float | None = None,
    max_closed: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be finite float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_open is not None and fv <= min_open:
        raise ValueError(f"{name} must be > {min_open}, got {fv}")
    if min_closed is not None and fv < min_closed:
        raise ValueError(f"{name} must be >= {min_closed}, got {fv}")
    if max_open is not None and fv >= max_open:
        raise ValueError(f"{name} must be < {max_open}, got {fv}")
    if max_closed is not None and fv > max_closed:
        raise ValueError(f"{name} must be <= {max_closed}, got {fv}")
    return fv


def validate_fm8_partition_ids_strict(fm8_partition_ids: Tensor) -> Tensor:
    """Host-side preflight validator rejecting any partition ID outside the 9 canonical FM-8 codes.

    Call outside `CUDAGraph` capture when eager validation of incoming partition IDs is desired
    (`#842 [ASTRA4-C03]`). Hot forward/update paths remain zero-sync and strictly match only
    the 9 canonical codes `(17, 18, 22, 23, 35, 38, 39, 52, 53)` without ever mixing unknown IDs.
    """
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError(f"fm8_partition_ids must be Tensor, got {type(fm8_partition_ids).__name__}")
    if fm8_partition_ids.dtype not in _INT_DTYPES:
        raise TypeError(f"fm8_partition_ids must have integer dtype, got {fm8_partition_ids.dtype}")
    if fm8_partition_ids.ndim != 1:
        raise ValueError(
            "fm8_partition_ids must be strictly 1-D [N], "
            f"got shape {tuple(fm8_partition_ids.shape)}"
        )
    flat = fm8_partition_ids.detach().to(dtype=torch.int64)
    legal_t = torch.tensor(FM8_LEGAL_CODES, device=flat.device, dtype=torch.int64)
    is_legal = (flat.unsqueeze(1) == legal_t.unsqueeze(0)).any(dim=1)
    if not bool(is_legal.all()):
        bad_vals = sorted({int(v) for v in flat[~is_legal].detach().cpu().tolist()})
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_IDS (#842): found unknown partition code(s) {bad_vals}; "
            f"only canonical 9-partition codes {FM8_LEGAL_CODES} are permitted."
        )
    return flat


def _validate_fm8_codes_tuple(codes: tuple[int, ...]) -> tuple[int, ...]:
    if not isinstance(codes, tuple) or len(codes) == 0:
        raise ValueError("active_fm8_codes must be a non-empty tuple of canonical FM-8 ints")
    cleaned: list[int] = []
    for c in codes:
        ci = _require_int(c, "active_fm8_code", min_value=0)
        if ci not in _FM8_LEGAL_SET:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_CODE: {ci} is not in canonical FM-8 set {FM8_LEGAL_CODES}"
            )
        cleaned.append(ci)
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"Duplicate codes in active_fm8_codes: {codes}")
    return tuple(cleaned)


def _validate_1d_float_tensor(t: Tensor, n_rows: int, name: str) -> None:
    """Validate strict IEEE-754 FP32/FP64 1-D vector `[N]` without allocating."""
    _reject_low_precision_dtype(t, name)
    if t.ndim != 1 or int(t.shape[0]) != n_rows:
        raise ValueError(f"{name} must be strictly 1-D [{n_rows}], got shape {tuple(t.shape)}")


def _validate_optional_mask_and_fm8(
    valid_mask: Tensor | None,
    fm8_partition_ids: Tensor | None,
    n_rows: int,
) -> None:
    """Zero-alloc fail-closed shape/dtype validation for optional 1-D `valid_mask` & `fm8_ids`."""
    if valid_mask is not None:
        if not isinstance(valid_mask, Tensor):
            raise TypeError(f"valid_mask must be Tensor or None, got {type(valid_mask).__name__}")
        if valid_mask.dtype != torch.bool:
            raise TypeError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}")
        if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_rows:
            raise ValueError(
                f"valid_mask must be strictly 1-D [{n_rows}], got shape {tuple(valid_mask.shape)}"
            )
    if fm8_partition_ids is not None:
        if not isinstance(fm8_partition_ids, Tensor):
            raise TypeError(
                f"fm8_partition_ids must be Tensor or None, got {type(fm8_partition_ids).__name__}"
            )
        if fm8_partition_ids.dtype not in _INT_DTYPES:
            raise TypeError(
                f"fm8_partition_ids must have integer dtype, got {fm8_partition_ids.dtype}"
            )
        if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
            raise ValueError(
                f"fm8_partition_ids must be strictly 1-D [{n_rows}], "
                f"got shape {tuple(fm8_partition_ids.shape)}"
            )


def _normalize_valid_mask(valid_mask: Tensor | None, n_rows: int, device: torch.device) -> Tensor:
    """Return `[N]` bool mask without host syncs, validating strict 1-D shape & type fail-closed."""
    if valid_mask is None:
        return torch.ones((n_rows,), device=device, dtype=torch.bool)
    _validate_optional_mask_and_fm8(valid_mask, None, n_rows)
    return valid_mask.to(device=device)


_UNKNOWN_FM8_POLICIES: frozenset[str] = frozenset({"auto", "raise", "mask"})


def _require_unknown_fm8_policy(policy: Any) -> Literal["auto", "raise", "mask"]:
    if type(policy) is not str or policy not in _UNKNOWN_FM8_POLICIES:
        raise ValueError(
            f"unknown_fm8_policy must be one of {sorted(_UNKNOWN_FM8_POLICIES)}, got {policy!r}"
        )
    return policy  # type: ignore[return-value]


def _is_cuda_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    return bool(fn()) if callable(fn) else False


def _enforce_unknown_fm8_policy(pid: Tensor, codes: Tensor, policy: str) -> None:
    """Fail-closed check rejecting unmapped non-negative FM-8 IDs on host/CPU without CUDA syncs.

    - `policy == "mask"`: strictly zero host syncs on BOTH CPU and CUDA (device tensor masking).
    - `policy == "auto"`: fail-closed check on CPU (`device.type == "cpu"`, zero CUDA syncs!);
      on CUDA (both eager and CUDAGraph capture), executes ZERO `bool(tensor)`/`.item()` syncs
      and relies on strict device-side partition masking (`G2`).
    - `policy == "raise"`: fail-closed outside active CUDAGraph capture.
    Negative partition IDs (`< 0`) are reserved padding sentinels and remain safely masked.
    """
    if policy == "mask" or pid.numel() == 0:
        return
    should_check = (policy == "raise" and not _is_cuda_stream_capturing(pid.device)) or (
        policy == "auto" and pid.device.type == "cpu"
    )
    if not should_check:
        return
    non_neg = pid >= 0
    known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
    if bool((non_neg & (~known)).any()):
        raise ValueError(
            "ILLEGAL_FM8_PARTITION_IDS (#842): found unmapped non-negative FM-8 code(s) "
            "outside active_fm8_codes (negative sentinels < 0 are reserved for padding)."
        )


def _normalize_fm8_ids(
    fm8_partition_ids: Tensor | None, n_rows: int, device: torch.device
) -> Tensor | None:
    """Return `[N]` int64 partition IDs without host syncs, validating strict 1-D shape & dtype."""
    if fm8_partition_ids is None:
        return None
    _validate_optional_mask_and_fm8(None, fm8_partition_ids, n_rows)
    return fm8_partition_ids.to(device=device, dtype=torch.int64)


def _fm8_masked_mean_fp64(
    x: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    fm8_codes_buf: Tensor,
) -> Tensor:
    """Strict-FP64 FM-8-isolated per-row group mean (0 syncs, `0 * NaN` safe, `O(N * K)`)."""
    dev = x.device
    n_a = int(x.shape[0])
    if n_a == 0:
        return torch.zeros_like(x, dtype=torch.float64)
    x64 = x.to(dtype=torch.float64)
    is_1d = x64.ndim == 1
    x2 = x64.unsqueeze(-1) if is_1d else x64
    ok = torch.isfinite(x2).all(dim=-1, keepdim=True)
    if valid_mask is not None:
        vm = valid_mask.to(device=dev, dtype=torch.bool).reshape(n_a, 1)
        ok = ok & vm
    x_s = torch.where(ok, x2, torch.zeros_like(x2))

    if fm8_partition_ids is not None:
        pid = fm8_partition_ids.to(device=dev, dtype=torch.int64).reshape(n_a, 1)
        codes = fm8_codes_buf.to(device=dev, dtype=torch.int64).reshape(1, -1)  # [1, K]
        match_nk = ok & (pid == codes)  # [N, K]
        w_nk = match_nk.to(dtype=torch.float64)  # [N, K]
        cnt_k = w_nk.sum(dim=0, keepdim=True).clamp_min(1.0)  # [1, K]
        # [K, D] partition sums -> [K, D] means -> [N, D] scatter via matmul (zero dynamic index!)
        means_kd = torch.matmul(w_nk.transpose(0, 1), x_s) / cnt_k.transpose(0, 1)  # [K, D]
        mean_out = torch.matmul(w_nk, means_kd)  # [N, D] (0.0 for unknown/invalid rows)
    else:
        cnt = ok.to(dtype=torch.float64).sum(dim=0, keepdim=True).clamp_min(1.0)
        mean_out = (x_s.sum(dim=0, keepdim=True) / cnt).expand_as(x2)
        mean_out = torch.where(ok, mean_out, torch.zeros_like(mean_out))
    return mean_out.squeeze(-1) if is_1d else mean_out


class StrictFP32Linear(nn.Module):
    """Strict IEEE-754 FP32/FP64 linear layer (`autocast=False`, optional exact `zero_init`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        zero_init: bool = False,
        init_std: float | None = None,
    ) -> None:
        super().__init__()
        self.in_features = _require_int(in_features, "in_features", min_value=1)
        self.out_features = _require_int(out_features, "out_features", min_value=1)
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=torch.float32)
        )
        self.bias = (
            nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32)) if bias else None
        )
        if zero_init:
            nn.init.zeros_(self.weight)
        elif init_std is not None:
            std_v = _require_finite_float(init_std, "init_std", min_open=0.0)
            nn.init.normal_(self.weight, mean=0.0, std=std_v)
        else:
            bound = 1.0 / math.sqrt(float(self.in_features))
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "StrictFP32Linear.input")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = self.weight.to(device=x.device, dtype=x.dtype)
            b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)


class StrictFP32RMSNorm(nn.Module):
    """Strict IEEE-754 FP32/FP64 RMSNorm computed with FP64 variance reduction (`0 * NaN` safe)."""

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = _require_int(dim, "dim", min_value=1)
        self.eps = _require_finite_float(eps, "eps", min_open=0.0)
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "StrictFP32RMSNorm.input")
        if int(x.shape[-1]) != self.dim:
            raise ValueError(f"StrictFP32RMSNorm expected last dim {self.dim}, got {x.shape[-1]}")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x64 = x.to(dtype=torch.float64)
            ok = torch.isfinite(x64)
            xs = torch.where(ok, x64, torch.zeros_like(x64))
            ms = xs.pow(2).mean(dim=-1, keepdim=True)
            inv_rms = torch.rsqrt(ms + float(self.eps))
            y = (xs * inv_rms).to(dtype=x.dtype)
            return y * self.weight.to(device=x.device, dtype=x.dtype)


# ---------------------------------------------------------------------------
# Section 1: Piece 1 — `F3SwiGLUMoEV3` (Aux-Free Sigmoid MoE + 1/K DeepLoop)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3SwiGLUMoEV3Config:
    """Config for standalone `F3SwiGLUMoEV3` (`enabled=False` -> exact `0-ULP` passthrough)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    d_ff: int = 128
    ctx_dim: int = 0
    n_shared: int = 2
    n_routed: int = 6
    top_k: int = 2
    loop_k: int = 2
    chunk_size: int = 256
    balance_lr: float = 0.002
    balance_deadzone: float = 0.02
    balance_bias_cap: float = 1.5
    router_temp: float = 1.0
    z_loss_weight: float = 1e-4
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f3_standalone_family(self.family)
        _require_bool(self.enabled, "enabled")
        _require_int(self.hidden_dim, "hidden_dim", min_value=8, max_value=4096)
        _require_int(self.d_ff, "d_ff", min_value=8, max_value=16384)
        _require_int(self.ctx_dim, "ctx_dim", min_value=0, max_value=1024)
        _require_int(self.n_shared, "n_shared", min_value=1, max_value=8)
        n_r = _require_int(self.n_routed, "n_routed", min_value=2, max_value=32)
        _require_int(self.top_k, "top_k", min_value=1, max_value=n_r)
        _require_int(self.loop_k, "loop_k", min_value=1, max_value=16)
        _require_int(self.chunk_size, "chunk_size", min_value=16, max_value=16384)
        _require_finite_float(self.balance_lr, "balance_lr", min_closed=0.0, max_closed=0.1)
        _require_finite_float(
            self.balance_deadzone, "balance_deadzone", min_closed=0.0, max_closed=0.5
        )
        _require_finite_float(
            self.balance_bias_cap, "balance_bias_cap", min_open=0.0, max_closed=10.0
        )
        _require_finite_float(self.router_temp, "router_temp", min_open=0.0, max_closed=10.0)
        _require_finite_float(self.z_loss_weight, "z_loss_weight", min_closed=0.0, max_closed=1.0)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


class F3SwiGLUMoEV3(nn.Module):
    """F3 Standalone DeepSeek-V3 Sigmoid Aux-Free SwiGLU MoE with `1/K` DeepLoop Scaling.

    Invariants:
      - `_balance_bias`, `_load_accum`, and `_load_steps` are strictly per-FM-8-partition
        (`[P, E_r]` / `[P]` FP64, `0-ULP` cross-partition isolation across steps & maintenance!).
      - `_balance_bias` is NEVER mutated in `forward()` or `eval()` (even if `post_step_maintenance`
        is called while `eval()`!) — ONLY inside `post_step_maintenance()` while `self.training`.
      - Selection uses detached `sigmoid(logits) + _balance_bias[p]`, while gating weights use
        strictly unbiased `sigmoid(logits)` on Top-K experts (`DeepSeek-V3`, `arXiv:2408.15664`).
      - `1 / K` DeepLoop tied-loop residual scale (`0.50` at `K = 2`) with `CompleteP` output
        projection init `std = 1 / sqrt(2 * K * d_ff)` and smooth non-expansive norms (`eps=1.0`).
      - Strictly row-wise (`0-ULP` FM-8 isolated) and `O(N)` chunked scatter-free dispatch
        (`0 atomicAdd`, `CUDAGraph`-safe) scaling cleanly from `N = 64` to `N = 15,000`.
    """

    def __init__(self, config: F3SwiGLUMoEV3Config) -> None:
        super().__init__()
        self.config = config
        if not config.enabled:
            return
        d_h = int(config.hidden_dim)
        d_ff = int(config.d_ff)
        n_s = int(config.n_shared)
        n_r = int(config.n_routed)
        k_l = int(config.loop_k)
        p_cnt = len(config.active_fm8_codes)

        # Smooth eps=1.0 norms guarantee <= 1.0 Jacobian slope at origin (no 1000x blowup!)
        self.in_norm = StrictFP32RMSNorm(d_h, eps=1.0)
        self.post_norm = StrictFP32RMSNorm(d_h, eps=1.0)
        self.router_h = StrictFP32Linear(
            d_h, n_r, bias=False, init_std=0.02 / math.sqrt(float(d_h))
        )
        self.ctx_norm = (
            StrictFP32RMSNorm(int(config.ctx_dim), eps=1.0) if config.ctx_dim > 0 else None
        )
        self.router_ctx = (
            StrictFP32Linear(int(config.ctx_dim), n_r, bias=False, zero_init=True)
            if config.ctx_dim > 0
            else None
        )

        # Parameter-matched SwiGLU weights (bias=False eliminates static bias drift)
        in_std = 1.0 / math.sqrt(float(d_h))
        out_std = 1.0 / math.sqrt(2.0 * float(k_l) * float(d_ff))

        self.w_gate_shared = nn.Parameter(torch.empty((n_s, d_ff, d_h), dtype=torch.float32))
        self.w_up_shared = nn.Parameter(torch.empty((n_s, d_ff, d_h), dtype=torch.float32))
        self.w_down_shared = nn.Parameter(torch.empty((n_s, d_h, d_ff), dtype=torch.float32))

        self.w_gate_routed = nn.Parameter(torch.empty((n_r, d_ff, d_h), dtype=torch.float32))
        self.w_up_routed = nn.Parameter(torch.empty((n_r, d_ff, d_h), dtype=torch.float32))
        self.w_down_routed = nn.Parameter(torch.empty((n_r, d_h, d_ff), dtype=torch.float32))

        for p_in in (
            self.w_gate_shared,
            self.w_up_shared,
            self.w_gate_routed,
            self.w_up_routed,
        ):
            nn.init.normal_(p_in, mean=0.0, std=in_std)
        for p_out in (self.w_down_shared, self.w_down_routed):
            nn.init.normal_(p_out, mean=0.0, std=out_std)

        # Per-FM-8-partition aux-free balance bias & deferred maintenance accumulators (FP64, G3!)
        self._default_part_slot: int = (
            config.active_fm8_codes.index(FM8_DEFAULT_US_CODE)
            if FM8_DEFAULT_US_CODE in config.active_fm8_codes
            else 0
        )
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(config.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer("_balance_bias", torch.zeros((p_cnt, n_r), dtype=torch.float64))
        self.register_buffer(
            "_load_accum", torch.zeros((p_cnt, n_r), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_load_steps", torch.zeros((p_cnt,), dtype=torch.float64), persistent=False
        )

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if not self.config.enabled:
            return super()._apply(fn, recurse=recurse)
        fp64_names = ("_balance_bias", "_load_accum", "_load_steps")
        snaps = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    @property
    def tied_loop_residual_scale(self) -> float:
        """Exact `1 / K` DeepLoop residual branch scale (`0.50` at `K = 2`)."""
        return 1.0 / float(self.config.loop_k)

    @torch.no_grad()
    def reset_balance_state(self) -> None:
        if not self.config.enabled:
            return
        self._balance_bias.zero_()
        self._load_accum.zero_()
        self._load_steps.zero_()

    @torch.no_grad()
    def reset_pending_load(self) -> None:
        """Clear pending training load accumulators cleanly on segment reset (`P0-F3-01`)."""
        if not self.config.enabled:
            return
        self._load_accum.zero_()
        self._load_steps.zero_()

    @torch.no_grad()
    def post_step_maintenance(self, *, gamma_scale: float = 1.0) -> Tensor:
        """Apply per-FM-8 DeepSeek-V3 deadzone sign update to `_balance_bias` post-optimizer-step.

        Frozen (0-ULP no-op) when `eval()` (`not self.training`, `G3`). Preserves empty
        partitions bit-exact (`0` cross-FM-8 contamination). Returns `[P, E_r]` FP64. Zero syncs!
        """
        g_sc = _require_finite_float(gamma_scale, "gamma_scale", min_closed=0.0, max_closed=1.0)
        if not self.config.enabled:
            return torch.zeros(
                (len(self.config.active_fm8_codes), int(self.config.n_routed)), dtype=torch.float64
            )
        if not self.training:
            return self._balance_bias
        eff_lr = float(self.config.balance_lr) * g_sc
        has_steps_p = self._load_steps > 0.0  # [P]
        tot_p = self._load_accum.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # [P, 1]
        avg_load_pe = self._load_accum / tot_p  # [P, E_r]
        target = 1.0 / float(self.config.n_routed)
        diff_pe = target - avg_load_pe
        dz = float(self.config.balance_deadzone)
        step_dir_pe = torch.where(diff_pe.abs() >= dz, diff_pe.sign(), torch.zeros_like(diff_pe))
        cap = float(self.config.balance_bias_cap)
        new_bias_pe = (self._balance_bias + eff_lr * step_dir_pe).clamp(-cap, cap)
        self._balance_bias.copy_(
            torch.where(has_steps_p.unsqueeze(-1), new_bias_pe, self._balance_bias)
        )
        self._load_accum.zero_()
        self._load_steps.zero_()
        return self._balance_bias

    def _eval_swiglu_chunk(
        self,
        h_c: Tensor,
        w_sparse_c: Tensor,
    ) -> Tensor:
        """Evaluate shared + routed SwiGLU experts on chunk `[C, D]` (`0 atomicAdd`, FP32)."""
        # Shared experts: `[C, n_s, d_ff]` -> `[C, D]`
        gs = torch.einsum("cd,sfd->csf", h_c, self.w_gate_shared.to(dtype=h_c.dtype))
        us = torch.einsum("cd,sfd->csf", h_c, self.w_up_shared.to(dtype=h_c.dtype))
        act_s = F.silu(gs) * us
        shared_out = torch.einsum("csf,sdf->cd", act_s, self.w_down_shared.to(dtype=h_c.dtype))
        shared_out = shared_out / math.sqrt(float(self.config.n_shared))

        # Routed experts: `[C, E_r, d_ff]` (only `0.75 MiB` at `C=256, E_r=6, d_ff=128`!)
        gr = torch.einsum("cd,efd->cef", h_c, self.w_gate_routed.to(dtype=h_c.dtype))
        ur = torch.einsum("cd,efd->cef", h_c, self.w_up_routed.to(dtype=h_c.dtype))
        act_r = (F.silu(gr) * ur) * w_sparse_c.unsqueeze(-1)
        routed_out = torch.einsum("cef,edf->cd", act_r, self.w_down_routed.to(dtype=h_c.dtype))
        return shared_out + routed_out

    def forward(
        self,
        h: Tensor,
        *,
        ctx: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        residual_scale_override: float | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Forward pass (`0-ULP` OFF when `enabled=False`, strictly per-FM-8 isolated, 0 syncs!)."""
        _reject_low_precision_dtype(h, "F3SwiGLUMoEV3.h")
        if h.ndim != 2 or int(h.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"F3SwiGLUMoEV3 expected [N, {self.config.hidden_dim}], got {tuple(h.shape)}"
            )
        n_a = int(h.shape[0])
        dev = h.device
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if ctx is not None:
            _reject_low_precision_dtype(ctx, "F3SwiGLUMoEV3.ctx")
        if not self.config.enabled or n_a == 0:
            zero_z = torch.zeros((), device=dev, dtype=torch.float64)
            zero_l = torch.zeros((int(self.config.n_routed),), device=dev, dtype=torch.float64)
            return h, {"z_loss": zero_z, "expert_load": zero_l}

        if residual_scale_override is not None:
            r_scale = _require_finite_float(
                residual_scale_override, "residual_scale_override", min_open=0.0, max_closed=2.0
            )
        else:
            r_scale = self.tied_loop_residual_scale

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            vm = _normalize_valid_mask(valid_mask, n_a, dev)
            fm8 = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            p_cnt = int(codes.shape[0])
            if fm8 is not None:
                _enforce_unknown_fm8_policy(fm8, codes, self.config.unknown_fm8_policy)
                match_np = fm8.unsqueeze(1) == codes.unsqueeze(0)  # [N, P]
                known_row = match_np.any(dim=-1)
            else:
                match_np = torch.zeros((n_a, p_cnt), device=dev, dtype=torch.bool)
                match_np[:, self._default_part_slot] = True
                known_row = torch.ones((n_a,), device=dev, dtype=torch.bool)

            ok = vm & known_row & torch.isfinite(h).all(dim=-1)
            h_safe = torch.where(ok.unsqueeze(-1), h, torch.zeros_like(h))
            h_n = self.in_norm(h_safe)

            raw_logits = self.router_h(h_n)
            if self.router_ctx is not None and ctx is not None:
                _reject_low_precision_dtype(ctx, "F3SwiGLUMoEV3.ctx")
                if (
                    ctx.ndim != 2
                    or int(ctx.shape[0]) != n_a
                    or int(ctx.shape[1]) != self.config.ctx_dim
                ):
                    raise ValueError(
                        f"F3SwiGLUMoEV3 expected ctx shape [{n_a}, {self.config.ctx_dim}], "
                        f"got {tuple(ctx.shape)}"
                    )
                ctx_ok = ok & torch.isfinite(ctx).all(dim=-1)
                ctx_safe = torch.where(ctx_ok.unsqueeze(-1), ctx, torch.zeros_like(ctx))
                assert_ctx = self.ctx_norm(ctx_safe) if self.ctx_norm is not None else ctx_safe
                raw_logits = raw_logits + self.router_ctx(assert_ctx)

            raw_logits = raw_logits / float(self.config.router_temp)
            scores = torch.sigmoid(raw_logits)  # [N, E_r]

            # Per-FM-8 decoupled Top-K selection: partition p uses ONLY _balance_bias[p]! (`G3`)
            w_np = (match_np & ok.unsqueeze(-1)).to(dtype=torch.float64)  # [N, P]
            bias_per_row = torch.matmul(w_np, self._balance_bias.to(device=dev)).to(
                dtype=scores.dtype
            )  # [N, E_r]
            sel_scores = scores.detach() + bias_per_row
            topk_idx = torch.topk(sel_scores, k=int(self.config.top_k), dim=-1).indices  # [N, K]
            raw_w = scores.gather(-1, topk_idx)  # [N, K] unbiased gradients!
            gate_w = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            w_sparse = torch.zeros_like(scores)
            w_sparse.scatter_(1, topk_idx, gate_w)
            w_sparse = torch.where(ok.unsqueeze(-1), w_sparse, torch.zeros_like(w_sparse))

            # Track load fraction cleanly per partition (read-only on `_balance_bias`!)
            sel_mask = torch.zeros_like(scores, dtype=torch.float64)
            sel_mask.scatter_(
                1,
                topk_idx,
                torch.ones((n_a, int(self.config.top_k)), device=dev, dtype=torch.float64),
            )
            sel_mask = torch.where(ok.unsqueeze(-1), sel_mask, torch.zeros_like(sel_mask))
            load_pe = torch.matmul(w_np.transpose(0, 1), sel_mask)  # [P, E_r] FP64
            load_sum = load_pe.sum(dim=0)  # [E_r] FP64 diagnostic aggregate
            load_tot = load_sum.sum().clamp_min(1.0)
            expert_load = load_sum / load_tot

            # Defer per-FM-8 bias update strictly to `post_step_maintenance()`; 0 mut in eval!
            if self.training and torch.is_grad_enabled() and self.router_h.weight.requires_grad:
                has_any_p = w_np.sum(dim=0) > 0.0  # [P]
                with torch.no_grad():
                    self._load_accum.add_(
                        torch.where(has_any_p.unsqueeze(-1), load_pe, torch.zeros_like(load_pe))
                    )
                    self._load_steps.add_(has_any_p.to(dtype=torch.float64))

            # Centered FP64 router z-loss (`ST-MoE`) masked cleanly by `ok`
            rl64 = torch.where(
                ok.unsqueeze(-1),
                raw_logits.to(dtype=torch.float64),
                torch.zeros_like(raw_logits, dtype=torch.float64),
            )
            denom = (ok.to(dtype=torch.float64).sum() * float(self.config.n_routed)).clamp_min(1.0)
            z_loss = float(self.config.z_loss_weight) * (rl64.pow(2).sum() / denom)

            # Adaptive dense (N <= chunk_size) vs chunked (N > chunk_size) deterministic dispatch
            ch = int(self.config.chunk_size)
            if n_a <= ch:
                moe_raw = self._eval_swiglu_chunk(h_n, w_sparse)
            else:
                chunks: list[Tensor] = []
                for start in range(0, n_a, ch):
                    end = min(n_a, start + ch)
                    chunks.append(self._eval_swiglu_chunk(h_n[start:end], w_sparse[start:end]))
                moe_raw = torch.cat(chunks, dim=0)

            delta = self.post_norm(moe_raw)
            h_upd = h_safe + float(r_scale) * delta
            h_out = torch.where(ok.unsqueeze(-1), h_upd, h)
            return h_out, {"z_loss": z_loss, "expert_load": expert_load}


# ---------------------------------------------------------------------------
# Section 2: Piece 2 — `F3SmoothLogADVSSMax` (Smooth Log-ADV Landmark Attn)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3SmoothLogADVSSMaxConfig:
    """Config for `F3SmoothLogADVSSMax` (`enabled=False` -> exact `0-ULP` passthrough)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    n_heads: int = 4
    n_landmarks: int = 16
    loop_k: int = 2
    ref_n: float = 64.0
    adv_clip_z: float = 3.0
    ssmax_max_s: float = 2.0
    adv_prior_max_gain: float = 1.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f3_standalone_family(self.family)
        _require_bool(self.enabled, "enabled")
        d_h = _require_int(self.hidden_dim, "hidden_dim", min_value=16, max_value=4096)
        n_hd = _require_int(self.n_heads, "n_heads", min_value=1, max_value=128)
        if (n_hd & (n_hd - 1)) != 0:
            raise ValueError(f"n_heads must be a power of 2, got {n_hd}")
        if d_h % n_hd != 0:
            raise ValueError(f"hidden_dim ({d_h}) must be divisible by n_heads ({n_hd})")
        _require_int(self.n_landmarks, "n_landmarks", min_value=2, max_value=128)
        _require_int(self.loop_k, "loop_k", min_value=1, max_value=16)
        _require_finite_float(self.ref_n, "ref_n", min_open=1.0, max_closed=4096.0)
        _require_finite_float(self.adv_clip_z, "adv_clip_z", min_open=0.1, max_closed=10.0)
        _require_finite_float(self.ssmax_max_s, "ssmax_max_s", min_open=0.0, max_closed=10.0)
        _require_finite_float(
            self.adv_prior_max_gain, "adv_prior_max_gain", min_closed=0.0, max_closed=4.0
        )
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


class F3SmoothLogADVSSMax(nn.Module):
    """Smooth Zero-Init Clipped Log-ADV Scalable-Softmax Landmark Cross-Asset Attention.

    Eliminates the `261x` rank-#500/#501 discontinuity of discrete `Kish-SSMax` (`#810/#862`)
    via C-infinity smooth clipped log-ADV priors and log-breadth temperature scaling:
      `ell_{h,r,i} = ((1 + s_h * log(max(N_eff_p, N_ref) / N_ref)) / sqrt(d_h)) * <q, k>
                     + g_adv_h * clip((log_adv_i - mean_p) / std_p, -c, c)`
    where `s_h` and `g_adv_h` are zero-initialized (`0-ULP` continuous start!), Phase 1 & Phase 3
    each apply zero-init Post-SDPA head-scalar sigmoid gates (`2 * sigmoid(0) = 1.0`), ResFormer
    `V_0` value residuals thread across loop iterations, and memory stays strictly `O(N * R)`.
    """

    def __init__(self, config: F3SmoothLogADVSSMaxConfig) -> None:
        super().__init__()
        self.config = config
        d_h = int(config.hidden_dim)
        n_hd = int(config.n_heads)
        d_head = d_h // n_hd
        self.d_head = d_head
        if not config.enabled:
            return
        n_r = int(config.n_landmarks)
        k_l = int(config.loop_k)

        self.in_norm = StrictFP32RMSNorm(d_h, eps=1.0)
        self.post_norm = StrictFP32RMSNorm(d_h, eps=1.0)
        self.q1_norm = StrictFP32RMSNorm(d_head)
        self.k1_norm = StrictFP32RMSNorm(d_head)
        self.q2_norm = StrictFP32RMSNorm(d_head)
        self.k2_norm = StrictFP32RMSNorm(d_head)

        self.landmarks = nn.Parameter(
            torch.randn((n_r, d_h), dtype=torch.float32) * (1.0 / math.sqrt(float(d_h)))
        )
        # Lean 6-matrix cross-asset parameterization (`N -> R` gather + `R -> N` broadcast)
        self.q1_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.k1_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.v1_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.q2_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.k2_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.v2_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.out_proj = StrictFP32Linear(
            d_h, d_h, bias=False, init_std=1.0 / math.sqrt(2.0 * float(k_l) * float(d_h))
        )

        # Smooth zero-init SSMax & Log-ADV prior parameters (zero cliff!)
        self.ssmax_s = nn.Parameter(torch.zeros((n_hd,), dtype=torch.float32))
        self.adv_prior_gain = nn.Parameter(torch.zeros((n_hd,), dtype=torch.float32))
        self.v_res_logit = nn.Parameter(torch.zeros((n_hd,), dtype=torch.float32))

        # Dual Post-SDPA head-scalar sigmoid gates (`2 * sigmoid(0) == 1.0` exact identity!)
        self.phase1_val_gate_proj = StrictFP32Linear(d_h, n_hd, bias=False, zero_init=True)
        self.post_sdpa_gate_proj = StrictFP32Linear(d_h, n_hd, bias=False, zero_init=True)

        self.register_buffer(
            "_fm8_codes",
            torch.tensor(config.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )

    def _compute_clipped_log_adv_z_fp64(
        self,
        log_adv: Tensor | None,
        adv_usd: Tensor | None,
        *,
        ok: Tensor,
        fm8_ids: Tensor | None,
    ) -> Tensor:
        """Return FM-8-isolated clipped standardized log-ADV `z_adv in [-c, c]` (`[N]` FP64)."""
        n_a = int(ok.shape[0])
        dev = ok.device
        if log_adv is None and adv_usd is None:
            return torch.zeros((n_a,), device=dev, dtype=torch.float64)
        if log_adv is not None:
            _validate_1d_float_tensor(log_adv, n_a, "F3SmoothLogADVSSMax.log_adv")
            raw = log_adv.to(device=dev, dtype=torch.float64)
            adv_valid = torch.isfinite(raw)
        else:
            if adv_usd is None:
                return torch.zeros((n_a,), device=dev, dtype=torch.float64)
            _validate_1d_float_tensor(adv_usd, n_a, "F3SmoothLogADVSSMax.adv_usd")
            adv_r = adv_usd.to(device=dev, dtype=torch.float64)
            # Exclude NaN / +/-Inf / negative ADV BEFORE log1p so no $0-ADV enters mean/std!
            adv_valid = torch.isfinite(adv_r) & (adv_r >= 0.0)
            raw = torch.log1p(torch.where(adv_valid, adv_r, torch.zeros_like(adv_r)))

        adv_ok = ok & adv_valid & torch.isfinite(raw)
        raw_s = torch.where(adv_ok, raw, torch.zeros_like(raw))
        mean_p = _fm8_masked_mean_fp64(
            raw_s, valid_mask=adv_ok, fm8_partition_ids=fm8_ids, fm8_codes_buf=self._fm8_codes
        )
        diff = torch.where(adv_ok, raw_s - mean_p, torch.zeros_like(raw_s))
        var_p = _fm8_masked_mean_fp64(
            diff.pow(2), valid_mask=adv_ok, fm8_partition_ids=fm8_ids, fm8_codes_buf=self._fm8_codes
        )
        std_p = torch.sqrt(var_p + 1e-6).clamp_min(1e-3)
        z = diff / std_p
        c = float(self.config.adv_clip_z)
        return torch.where(adv_ok, z.clamp(-c, c), torch.zeros_like(z))

    def _gather_partition_fp64(
        self,
        q1: Tensor,  # [H, R, d_h]
        k1: Tensor,  # [N, H, d_h]
        v1: Tensor,  # [N, H, d_h]
        z_adv: Tensor,  # [N] FP64
        part_mask: Tensor,  # [N] bool
        s_scale: Tensor,  # [H] FP64
        g_adv: Tensor,  # [H] FP64
    ) -> Tensor:
        """Compute exact FM-8-isolated SmoothLogADV-SSMax gather `[R, H, d_h]` in FP64."""
        d_head = self.d_head
        pm = part_mask
        pm_f = pm.to(dtype=torch.float64)  # [N]
        # Smooth liquidity prior weights w_i = exp(g_adv_h * z_adv_i) -> smooth N_eff_p
        adv_bias = g_adv.unsqueeze(1) * z_adv.unsqueeze(0)  # [H, N] FP64
        adv_bias = torch.where(pm.unsqueeze(0), adv_bias, torch.zeros_like(adv_bias))
        w_prior = torch.exp(adv_bias) * pm_f.unsqueeze(0)  # [H, N]
        w_s1 = w_prior.sum(dim=-1)  # [H]
        w_s2 = w_prior.pow(2).sum(dim=-1).clamp_min(1e-12)  # [H]
        n_eff = (w_s1.pow(2) / w_s2).clamp_min(1.0)  # [H]
        # C-infinity smooth log1p(N_eff / N_ref): live grad at ALL N >= 1 (incl. Top-64!),
        # exact 0-ULP identity at zero-init s_h = 0, smooth scaling to N = 15,000!
        log_gain = torch.log1p(n_eff / float(self.config.ref_n))  # [H] > 0.0
        temp_mult = (1.0 + s_scale * log_gain) / math.sqrt(float(d_head))  # [H]

        # [H, R, N] logits strictly in FP64 (`O(N * R * H)`, `3.66 MiB` at N=15k, R=16, H=4!)
        k1_hnd = k1.permute(1, 0, 2).to(dtype=torch.float64)  # [H, N, d_h]
        v1_hnd = v1.permute(1, 0, 2).to(dtype=torch.float64)  # [H, N, d_h]
        q1_64 = q1.to(dtype=torch.float64)  # [H, R, d_h]
        dots = torch.matmul(q1_64, k1_hnd.transpose(1, 2))  # [H, R, N]
        logits = dots * temp_mult.view(-1, 1, 1) + adv_bias.unsqueeze(1)  # [H, R, N]

        # Double-where safe masked softmax (zero leakage from masked / NaN rows!)
        neg_inf = torch.full_like(logits, -1e30)
        masked_logits = torch.where(pm.view(1, 1, -1), logits, neg_inf)
        l_max = masked_logits.max(dim=-1, keepdim=True).values
        shifted = torch.where(pm.view(1, 1, -1), masked_logits - l_max, neg_inf)
        exp_l = torch.where(pm.view(1, 1, -1), torch.exp(shifted), torch.zeros_like(shifted))
        denom = exp_l.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        attn = exp_l / denom  # [H, R, N]
        has_any = (pm_f.sum() > 0.0).to(dtype=torch.float64)
        attn = attn * has_any
        v1_s = torch.where(pm.view(1, -1, 1), v1_hnd, torch.zeros_like(v1_hnd))
        gathered = torch.matmul(attn, v1_s)  # [H, R, d_h] FP64
        return gathered.permute(1, 0, 2)  # [R, H, d_h]

    def forward(
        self,
        h: Tensor,
        *,
        log_adv: Tensor | None = None,
        adv_usd: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        v0_cache: Tensor | None = None,
        residual_scale_override: float | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Tensor]]:
        """Forward pass (`0-ULP` OFF when `enabled=False`, `0-ULP` FM-8 isolated, `O(N * R)`)."""
        _reject_low_precision_dtype(h, "F3SmoothLogADVSSMax.h")
        if h.ndim != 2 or int(h.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"F3SmoothLogADVSSMax expected h shape [N, {self.config.hidden_dim}], "
                f"got {tuple(h.shape)}"
            )
        n_a = int(h.shape[0])
        dev = h.device
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if log_adv is not None:
            _validate_1d_float_tensor(log_adv, n_a, "F3SmoothLogADVSSMax.log_adv")
        if adv_usd is not None:
            _validate_1d_float_tensor(adv_usd, n_a, "F3SmoothLogADVSSMax.adv_usd")
        if not self.config.enabled or n_a == 0:
            return h, v0_cache, {"adv_z_abs_max": torch.zeros((), device=dev, dtype=torch.float64)}

        r_scale = (
            _require_finite_float(
                residual_scale_override, "residual_scale_override", min_open=0.0, max_closed=2.0
            )
            if residual_scale_override is not None
            else 1.0 / float(self.config.loop_k)
        )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            vm = _normalize_valid_mask(valid_mask, n_a, dev)
            fm8 = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
            if fm8 is not None:
                _enforce_unknown_fm8_policy(
                    fm8, self._fm8_codes.to(device=dev), self.config.unknown_fm8_policy
                )
            ok = vm & torch.isfinite(h).all(dim=-1)
            h_safe = torch.where(ok.unsqueeze(-1), h, torch.zeros_like(h))
            h_n = self.in_norm(h_safe)

            n_hd = int(self.config.n_heads)
            d_head = self.d_head
            n_r = int(self.config.n_landmarks)

            z_adv = self._compute_clipped_log_adv_z_fp64(log_adv, adv_usd, ok=ok, fm8_ids=fm8)
            s_scale = float(self.config.ssmax_max_s) * torch.tanh(
                self.ssmax_s.to(device=dev, dtype=torch.float64)
            )
            g_adv = float(self.config.adv_prior_max_gain) * torch.tanh(
                self.adv_prior_gain.to(device=dev, dtype=torch.float64)
            )

            # Phase 1 projections & value gate (2 * sigmoid(0) == 1.0 at init)
            lm = self.landmarks.to(device=dev, dtype=h.dtype)  # [R, D]
            q1 = self.q1_norm(self.q1_proj(lm).reshape(n_r, n_hd, d_head)).permute(1, 0, 2)
            k1 = self.k1_norm(self.k1_proj(h_n).reshape(n_a, n_hd, d_head))
            v1_raw = self.v1_proj(h_n).reshape(n_a, n_hd, d_head)
            g1_mul = (2.0 * torch.sigmoid(self.phase1_val_gate_proj(h_n))).unsqueeze(-1)
            v1 = v1_raw * g1_mul

            # Phase 3 asset query
            q2 = self.q2_norm(self.q2_proj(h_n).reshape(n_a, n_hd, d_head))  # [N, H, d_h]
            q2_64 = q2.to(dtype=torch.float64)

            if fm8 is None:
                lm_state = self._gather_partition_fp64(q1, k1, v1, z_adv, ok, s_scale, g_adv).to(
                    dtype=h.dtype
                )
                lm_flat = lm_state.reshape(n_r, n_hd * d_head)
                k2 = self.k2_norm(self.k2_proj(lm_flat).reshape(n_r, n_hd, d_head))
                v2_raw = self.v2_proj(lm_flat).reshape(n_r, n_hd, d_head)
                v0_next = v2_raw if v0_cache is None else v0_cache
                if v0_cache is not None and v0_cache.shape == v2_raw.shape:
                    lam_v = torch.tanh(self.v_res_logit.to(device=dev, dtype=h.dtype)).view(
                        1, n_hd, 1
                    )
                    v2 = (1.0 - lam_v) * v2_raw + lam_v * v0_cache.to(device=dev, dtype=h.dtype)
                else:
                    v2 = v2_raw
                # Broadcast `R -> N` (`[N, H, R]`)
                b_logits = torch.einsum(
                    "nhd,rhd->nhr", q2_64, k2.to(dtype=torch.float64)
                ) / math.sqrt(float(d_head))
                b_attn = torch.softmax(b_logits, dim=-1)
                bcast = torch.einsum("nhr,rhd->nhd", b_attn, v2.to(dtype=torch.float64)).to(
                    dtype=h.dtype
                )
            else:
                # Strictly FM-8 isolated gather + broadcast across the 9 canonical codes!
                k_codes = int(self._fm8_codes.shape[0])
                lm_per_code: list[Tensor] = []
                for idx_c in range(k_codes):
                    pm_c = ok & (fm8 == self._fm8_codes[idx_c])
                    lm_per_code.append(
                        self._gather_partition_fp64(q1, k1, v1, z_adv, pm_c, s_scale, g_adv)
                    )
                lm_stack = torch.stack(lm_per_code, dim=0).to(dtype=h.dtype)  # [K, R, H, d_h]
                lm_flat_k = lm_stack.reshape(k_codes * n_r, n_hd * d_head)
                k2_k = self.k2_norm(self.k2_proj(lm_flat_k).reshape(k_codes, n_r, n_hd, d_head))
                v2_raw_k = self.v2_proj(lm_flat_k).reshape(k_codes, n_r, n_hd, d_head)
                v0_next = v2_raw_k if v0_cache is None else v0_cache
                if v0_cache is not None and v0_cache.shape == v2_raw_k.shape:
                    lam_v = torch.tanh(self.v_res_logit.to(device=dev, dtype=h.dtype)).view(
                        1, 1, n_hd, 1
                    )
                    v2_k = (1.0 - lam_v) * v2_raw_k + lam_v * v0_cache.to(device=dev, dtype=h.dtype)
                else:
                    v2_k = v2_raw_k
                bcast = torch.zeros((n_a, n_hd, d_head), device=dev, dtype=h.dtype)
                for idx_c in range(k_codes):
                    pm_c = ok & (fm8 == self._fm8_codes[idx_c])
                    b_logits_c = torch.einsum(
                        "nhd,rhd->nhr", q2_64, k2_k[idx_c].to(dtype=torch.float64)
                    ) / math.sqrt(float(d_head))
                    b_attn_c = torch.softmax(b_logits_c, dim=-1)
                    bcast_c = torch.einsum(
                        "nhr,rhd->nhd", b_attn_c, v2_k[idx_c].to(dtype=torch.float64)
                    ).to(dtype=h.dtype)
                    bcast = torch.where(pm_c.view(n_a, 1, 1), bcast_c, bcast)

            # Phase 3 Post-SDPA head-scalar sigmoid gate (`2 * sigmoid(0) == 1.0`)
            g3_mul = (2.0 * torch.sigmoid(self.post_sdpa_gate_proj(h_n))).unsqueeze(-1)
            bcast_gated = (bcast * g3_mul).reshape(n_a, n_hd * d_head)
            delta = self.post_norm(self.out_proj(bcast_gated))
            h_upd = h_safe + float(r_scale) * delta
            h_out = torch.where(ok.unsqueeze(-1), h_upd, h)
            diag = {
                "adv_z_abs_max": z_adv.abs().max()
                if n_a > 0
                else torch.zeros((), device=dev, dtype=torch.float64),
                "ssmax_s_eff": s_scale.detach(),
                "adv_gain_eff": g_adv.detach(),
            }
            return h_out, v0_next, diag


# ---------------------------------------------------------------------------
# Section 3: Piece 3 — `F3PartitionedHuberVFFRLSLinearV2` (9-Partition FP64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3PartitionedRLSConfig:
    """Config for `F3PartitionedHuberVFFRLSLinearV2` (`enabled=False` -> exact `0-ULP` OFF)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    rls_dim: int = 32
    rls_lambda_min: float = 0.85
    rls_lambda_max: float = 0.992
    rls_ridge: float = 1.0
    rls_huber_delta: float = 3.0
    tukey_c: float = 4.685
    vff_ratio_threshold: float = 1.2
    vff_sensitivity: float = 0.25
    vff_ema_alpha: float = 0.05
    segment_reset_gap_days: float = 30.0
    demean_readout: bool = True
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f3_standalone_family(self.family)
        _require_bool(self.enabled, "enabled")
        _require_int(self.hidden_dim, "hidden_dim", min_value=8, max_value=4096)
        _require_int(self.rls_dim, "rls_dim", min_value=4, max_value=256)
        l_min = _require_finite_float(
            self.rls_lambda_min, "rls_lambda_min", min_closed=0.5, max_open=1.0
        )
        l_max = _require_finite_float(
            self.rls_lambda_max, "rls_lambda_max", min_closed=l_min, max_open=1.0
        )
        _ = (l_min, l_max)
        _require_finite_float(self.rls_ridge, "rls_ridge", min_open=0.0, max_closed=100.0)
        _require_finite_float(
            self.rls_huber_delta, "rls_huber_delta", min_open=0.1, max_closed=20.0
        )
        _require_finite_float(self.tukey_c, "tukey_c", min_open=0.5, max_closed=20.0)
        _require_finite_float(
            self.vff_ratio_threshold, "vff_ratio_threshold", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.vff_sensitivity, "vff_sensitivity", min_closed=0.0, max_closed=5.0
        )
        _require_finite_float(self.vff_ema_alpha, "vff_ema_alpha", min_open=0.0, max_closed=1.0)
        _require_finite_float(
            self.segment_reset_gap_days, "segment_reset_gap_days", min_open=0.0, max_closed=365.0
        )
        _require_bool(self.demean_readout, "demean_readout")
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


class F3PartitionedHuberVFFRLSLinearV2(nn.Module):
    """Strictly 9-Partition FM-8-Isolated IEEE-754 FP64 Huber/Tukey VFF-RLS Fast-Weight Memory.

    Key Guarantees (`#785 W3C-F3-GAP-02/03`, `#810`, `#824 §5.3`, `#862`):
      - **9 Canonical FM-8 Partition Slots `(17, 18, 22, 23, 35, 38, 39, 52, 53)`:** Every
        partition owns isolated FP64 `_g_mat_fm8`, `_b_vec_fm8`, `_w_rls_fm8`, `_innov_var_ema_fm8`,
        `_has_innov_ema_fm8`, and `_last_lam_eff_fm8` (`78.3 KiB` total at `d_m = 32`). ZERO
        cross-partition bleed (`0-ULP` CN -> US invariance!). Unknown partition codes are strictly
        masked to zero (never polluting any canonical slot!).
      - **`h_loop`-Aligned Keys:** Both `update_matured(origin_h_loop, ...)` and `forward(h_loop)`
        project `h_loop` through the exact same `phi_proj` + FP64 RMSNorm coordinate map.
      - **Zero Forward Solves (`AST`-Verifiable):** `forward()` is strictly read-only and performs
        `0` linear solves. `torch.linalg.solve_ex(..., check_errors=False)` runs ONLY inside
        `update_matured()`.
      - **Redescending Tukey (`c = 4.685`) + Huber (`delta = 3.0`) + Scale-Invariant VFF:**
        `20-sigma` outliers receive exact `0.0000` weight; innovation ratio `nu_k / ema_k` is
        dimensionless so VFF fires identically at `std = 0.01` daily returns and `std = 1.0`.
      - **Cross-Sectionally Demeaned Readout:** Eliminates constant session-wide bias inflation.
    """

    def __init__(self, config: F3PartitionedRLSConfig) -> None:
        super().__init__()
        self.config = config
        if not config.enabled:
            return
        d_h = int(config.hidden_dim)
        d_m = int(config.rls_dim)
        k_s = len(config.active_fm8_codes)

        self.phi_proj = StrictFP32Linear(d_h, d_m, bias=False)
        # Non-zero small out_proj + positive gamma_rls: exact 0.0 at cold-start (since _w_rls==0),
        # and instant live gradients on phi_proj, out_proj & gamma_rls once matured state arrives!
        self.out_proj = StrictFP32Linear(
            d_m, d_h, bias=False, init_std=0.25 / math.sqrt(float(d_m))
        )
        self.gamma_rls = nn.Parameter(torch.full((), 0.5, dtype=torch.float32))

        self.register_buffer(
            "_fm8_codes", torch.tensor(config.active_fm8_codes, dtype=torch.int64), persistent=False
        )
        self.register_buffer("_eye_m", torch.eye(d_m, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_g_mat_fm8", torch.zeros((k_s, d_m, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_b_vec_fm8", torch.zeros((k_s, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_w_rls_fm8", torch.zeros((k_s, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_innov_var_ema_fm8", torch.ones((k_s,), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_has_innov_ema_fm8", torch.zeros((k_s,), dtype=torch.bool), persistent=False
        )
        self.register_buffer(
            "_last_lam_eff_fm8",
            torch.full((k_s,), float(config.rls_lambda_max), dtype=torch.float64),
            persistent=False,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if not self.config.enabled:
            return super()._apply(fn, recurse=recurse)
        # Snapshot FP64 buffers BEFORE super()._apply so .to(fp32) keeps 53-bit mantissa!
        fp64_names = (
            "_eye_m",
            "_g_mat_fm8",
            "_b_vec_fm8",
            "_w_rls_fm8",
            "_innov_var_ema_fm8",
            "_last_lam_eff_fm8",
        )
        snaps = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    @torch.no_grad()
    def reset_memory(self) -> None:
        if not self.config.enabled:
            return
        self._g_mat_fm8.zero_()
        self._b_vec_fm8.zero_()
        self._w_rls_fm8.zero_()
        self._innov_var_ema_fm8.fill_(1.0)
        self._has_innov_ema_fm8.zero_()
        self._last_lam_eff_fm8.fill_(float(self.config.rls_lambda_max))

    def _project_keys_fp64(self, h_loop: Tensor) -> Tensor:
        """Compute RMS-normalized `h_loop` keys in strict IEEE-754 FP64 (`[N, d_m]`)."""
        raw = self.phi_proj(h_loop).to(dtype=torch.float64)
        ok = torch.isfinite(raw)
        rs = torch.where(ok, raw, torch.zeros_like(raw))
        inv_rms = torch.rsqrt(rs.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return rs * inv_rms

    @staticmethod
    def _partition_median_fp64(vals_kn: Tensor, pm_kn: Tensor) -> Tensor:
        """Exact deterministic zero-sync per-partition median `[K, 1]` via masked sort."""
        k_s, n_a = int(vals_kn.shape[0]), int(vals_kn.shape[1])
        if n_a == 0:
            return torch.zeros((k_s, 1), device=vals_kn.device, dtype=torch.float64)
        inf_t = torch.full_like(vals_kn, float("inf"))
        filled = torch.where(pm_kn, vals_kn, inf_t)
        sorted_v, _ = torch.sort(filled, dim=-1)
        cnt = pm_kn.to(dtype=torch.int64).sum(dim=-1)  # [K]
        max_idx = (cnt - 1).clamp_min(0)
        lo_idx = (max_idx // 2).unsqueeze(-1)
        hi_idx = torch.minimum(cnt // 2, max_idx).unsqueeze(-1)
        med = 0.5 * (sorted_v.gather(-1, lo_idx) + sorted_v.gather(-1, hi_idx))
        has_any = (cnt > 0).unsqueeze(-1)
        return torch.where(has_any & torch.isfinite(med), med, torch.zeros_like(med))

    @torch.no_grad()
    def update_matured(
        self,
        origin_h_loop: Tensor,
        matured_resid: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
        dt_days: float = 1.0,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """Update per-FM-8 FP64 `(G, b, w_rls, innov_var_ema)` strictly on matured `h_loop`.

        Zero host syncs, `0 * NaN` double-`where` safe, `solve_ex(check_errors=False)` ONLY here!
        """
        _reject_low_precision_dtype(origin_h_loop, "F3PartitionedHuberVFFRLSLinearV2.origin_h_loop")
        if origin_h_loop.ndim != 2 or int(origin_h_loop.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"Expected origin_h_loop shape [N, {self.config.hidden_dim}], "
                f"got {tuple(origin_h_loop.shape)}"
            )
        n_a = int(origin_h_loop.shape[0])
        _validate_1d_float_tensor(
            matured_resid, n_a, "F3PartitionedHuberVFFRLSLinearV2.matured_resid"
        )
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if sample_weights is not None:
            _validate_1d_float_tensor(
                sample_weights, n_a, "F3PartitionedHuberVFFRLSLinearV2.sample_weights"
            )
        dt_v = _require_finite_float(dt_days, "dt_days", min_open=0.0)
        if not self.config.enabled:
            return torch.zeros(
                (len(self.config.active_fm8_codes), int(self.config.rls_dim)),
                device=origin_h_loop.device,
                dtype=torch.float64,
            )
        if n_a == 0:
            return self._w_rls_fm8

        dev = self._g_mat_fm8.device
        k_s = int(self._fm8_codes.shape[0])
        is_gap_reset = dt_v > float(self.config.segment_reset_gap_days)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_det = origin_h_loop.detach().to(device=dev)
            e_raw = matured_resid.detach().to(device=dev, dtype=torch.float64)

            vm = _normalize_valid_mask(valid_mask, n_a, dev)
            # Double-where safe: mask non-finite h_det BEFORE phi_proj so 0*NaN never poisons phi!
            h_fin = torch.isfinite(h_det).all(dim=-1)
            h_clean = torch.where((vm & h_fin).unsqueeze(-1), h_det, torch.zeros_like(h_det))
            phi = self._project_keys_fp64(h_clean)  # [N, d_m] FP64
            ok = vm & h_fin & torch.isfinite(e_raw) & torch.isfinite(phi).all(dim=-1)
            phi_s = torch.where(ok.unsqueeze(-1), phi, torch.zeros_like(phi))
            e_s = torch.where(ok, e_raw, torch.zeros_like(e_raw))

            if fm8_partition_ids is None:
                pid = torch.full((n_a,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
            else:
                pid = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
                if pid is None:
                    pid = torch.full((n_a,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
                else:
                    _enforce_unknown_fm8_policy(
                        pid, self._fm8_codes, self.config.unknown_fm8_policy
                    )

            # Strictly match ONLY the canonical codes (unknown/padding codes get all-False!)
            code_match_kn = pid.unsqueeze(0) == self._fm8_codes.unsqueeze(1)  # [K, N]
            present_k = code_match_kn.any(dim=-1)  # [K]
            pm_k = ok.unsqueeze(0) & code_match_kn  # [K, N]
            e_kn = e_s.unsqueeze(0).expand(k_s, n_a)

            # G6: Automatic segment reset on `dt_days > segment_reset_gap_days` (default 30d)!
            # Construct pre-update base state out-of-place (0-ULP fresh parity + atomic rollback!)
            gap_k = present_k if is_gap_reset else torch.zeros_like(present_k)
            base_g = torch.where(
                gap_k.view(k_s, 1, 1), torch.zeros_like(self._g_mat_fm8), self._g_mat_fm8
            )
            base_b = torch.where(
                gap_k.view(k_s, 1), torch.zeros_like(self._b_vec_fm8), self._b_vec_fm8
            )
            base_w = torch.where(
                gap_k.view(k_s, 1), torch.zeros_like(self._w_rls_fm8), self._w_rls_fm8
            )
            base_ema = torch.where(
                gap_k, torch.ones_like(self._innov_var_ema_fm8), self._innov_var_ema_fm8
            )
            base_has_ema = torch.where(
                gap_k, torch.zeros_like(self._has_innov_ema_fm8), self._has_innov_ema_fm8
            )

            # P0-F3-03: Strictly scale-homogeneous FP64 median/MAD -> Tukey (4.685) + Huber (3.0)!
            # Zero absolute unit constants (no 1e-2 / 1e-6 floor!), exact 50% breakdown point!
            med_k = self._partition_median_fp64(e_kn, pm_k)  # [K, 1]
            abs_dev_kn = torch.where(pm_k, (e_kn - med_k).abs(), torch.zeros_like(e_kn))
            mad_k = self._partition_median_fp64(abs_dev_kn, pm_k)  # [K, 1]
            ema_scale_k = torch.where(
                base_has_ema,
                base_ema.clamp_min(0.0).sqrt(),
                torch.zeros_like(base_ema),
            ).unsqueeze(-1)
            # When MAD == 0: use causal EMA scale if warm, else |med_k| (exact s-homogeneous!),
            # else 0.0 (when bulk is identically 0.0, any nonzero outlier gets exact 0.0 weight!)
            mad_pos = mad_k > 0.0
            fallback_scale_k = torch.where(ema_scale_k > 0.0, ema_scale_k, med_k.abs())
            scale_k = torch.where(
                mad_pos, 1.4826 * mad_k.clamp_max(1e300), fallback_scale_k.clamp_max(1e300)
            )

            # Redescending Tukey biweight (c=4.685): exact 0.0 for |e-med| >= 4.685*scale OR
            # when scale_k == 0 and abs_dev > 0 (e.g. 9x0 + 1x1e200)!
            scale_pos = scale_k > 0.0
            denom_tk = float(self.config.tukey_c) * torch.where(
                scale_pos, scale_k, torch.ones_like(scale_k)
            )
            u_raw = abs_dev_kn / denom_tk
            u_zero_scale = torch.where(
                abs_dev_kn > 0.0, torch.ones_like(abs_dev_kn), torch.zeros_like(abs_dev_kn)
            )
            u_pos_scale = torch.where(
                torch.isfinite(u_raw), u_raw.clamp(0.0, 1.0), torch.ones_like(u_raw)
            )
            u_tukey = torch.where(scale_pos, u_pos_scale, u_zero_scale)
            w_tukey_k = (1.0 - u_tukey.pow(2)).pow(2)

            # Scale-invariant Huber deviation clip (`delta = 3.0 * scale_k`; 0 when scale_k == 0)
            hub_lim_k = float(self.config.rls_huber_delta) * scale_k
            e_hub_k = torch.where(
                pm_k,
                med_k + (e_kn - med_k).clamp(-hub_lim_k, hub_lim_k),
                torch.zeros_like(e_kn),
            )

            # Combine partition mask, Tukey biweight, and optional positive caller sample_weights
            w_row_k = pm_k.to(dtype=torch.float64) * w_tukey_k
            if sample_weights is not None:
                sw = sample_weights.detach().to(device=dev, dtype=torch.float64)
                sw_ok = torch.where(torch.isfinite(sw), sw.clamp_min(0.0), torch.zeros_like(sw))
                w_row_k = w_row_k * sw_ok.unsqueeze(0)

            w_sum_k = w_row_k.sum(dim=-1)  # [K]
            has_obs_k = w_sum_k > 1e-12
            w_norm_k = torch.where(
                has_obs_k.unsqueeze(-1),
                w_row_k / w_sum_k.clamp_min(1e-12).unsqueeze(-1),
                torch.zeros_like(w_row_k),
            )

            # Scale-invariant dimensionless VFF innovation ratio (`P0-F3-03` zero unit bias!)
            pred_prev_k = torch.matmul(base_w, phi_s.transpose(0, 1))  # [K, N]
            innov_sq_k = ((e_hub_k - pred_prev_k).pow(2) * w_norm_k).sum(dim=-1)  # [K]
            innov_sq_k = torch.where(
                torch.isfinite(innov_sq_k), innov_sq_k.clamp_min(0.0), torch.zeros_like(innov_sq_k)
            )
            innov_ref_k = torch.where(base_has_ema, base_ema, innov_sq_k)
            both_zero = (innov_sq_k <= 0.0) & (innov_ref_k <= 0.0)
            ref_pos = innov_ref_k > 0.0
            raw_ratio = innov_sq_k / torch.where(ref_pos, innov_ref_k, torch.ones_like(innov_ref_k))
            innov_ratio_k = torch.where(
                both_zero,
                torch.ones_like(innov_sq_k),
                torch.where(
                    ref_pos, raw_ratio.clamp(0.0, 100.0), torch.full_like(innov_sq_k, 100.0)
                ),
            )
            excess_k = F.relu(innov_ratio_k - float(self.config.vff_ratio_threshold))
            lam_span = float(self.config.rls_lambda_max - self.config.rls_lambda_min)
            lam_base_k = float(self.config.rls_lambda_max) - lam_span * torch.tanh(
                float(self.config.vff_sensitivity) * excess_k
            )
            dt_c = max(1.0, min(float(self.config.segment_reset_gap_days), dt_v))
            eff_decay_k = torch.where(
                gap_k,
                torch.zeros_like(lam_base_k),
                torch.where(has_obs_k, lam_base_k.pow(dt_c), torch.ones_like(lam_base_k)),
            )

            # Compute ALL candidates purely out-of-place BEFORE committing (`P0-F3-04` atomic!)
            ema_a = float(self.config.vff_ema_alpha)
            next_ema_k = torch.where(
                base_has_ema,
                (1.0 - ema_a) * base_ema + ema_a * innov_sq_k,
                innov_sq_k,
            )
            phi_exp = phi_s.unsqueeze(0).expand(k_s, n_a, int(self.config.rls_dim))
            phi_w_k = w_norm_k.unsqueeze(-1) * phi_exp  # [K, N, d_m]
            g_add = torch.matmul(phi_w_k.transpose(1, 2), phi_exp)  # [K, d_m, d_m]
            b_add = torch.matmul(phi_w_k.transpose(1, 2), e_hub_k.unsqueeze(-1)).squeeze(-1)

            g_cand = base_g * eff_decay_k.view(k_s, 1, 1) + g_add
            b_cand = base_b * eff_decay_k.view(k_s, 1) + b_add

            # Scale-relative ridge floor prevents rank-1 catastrophic ill-conditioning (`P0-F3-04`)
            g_scale_k = torch.diagonal(g_cand, dim1=-2, dim2=-1).abs().sum(dim=-1) / float(
                self.config.rls_dim
            )
            eff_ridge_k = torch.maximum(
                torch.full_like(g_scale_k, float(self.config.rls_ridge)),
                1e-12 * g_scale_k,
            )
            lhs_k = g_cand + eff_ridge_k.view(k_s, 1, 1) * self._eye_m.unsqueeze(0)

            # Single batched zero-sync FP64 solve ONLY inside `update_matured()` (`0` in forward!)
            w_cand_k, info_k = torch.linalg.solve_ex(
                lhs_k, b_cand.unsqueeze(-1), check_errors=False
            )
            w_cand_k = w_cand_k.squeeze(-1)

            # Validate solver info, finiteness, AND linear residual before atomic commit!
            res_err_k = (torch.matmul(lhs_k, w_cand_k.unsqueeze(-1)).squeeze(-1) - b_cand).abs()
            res_max_k = res_err_k.amax(dim=-1)
            b_max_k = b_cand.abs().amax(dim=-1)
            lhs_max_k = lhs_k.abs().amax(dim=(-2, -1))
            w_max_k = w_cand_k.abs().amax(dim=-1)
            res_ok = res_max_k <= 1e-6 * (b_max_k + lhs_max_k * w_max_k + 1e-30)

            fin_ok = (
                torch.isfinite(w_cand_k).all(dim=-1)
                & torch.isfinite(g_cand).all(dim=(-2, -1))
                & torch.isfinite(b_cand).all(dim=-1)
                & torch.isfinite(next_ema_k)
            )
            commit_k = has_obs_k & (info_k == 0) & fin_ok & res_ok
            # Gap-reset partitions clear pre-gap state whenever candidate does not commit (`G6`)!
            gap_clear_k = gap_k & (~commit_k)

            g_next = torch.where(
                commit_k.view(k_s, 1, 1),
                g_cand,
                torch.where(
                    gap_clear_k.view(k_s, 1, 1), torch.zeros_like(self._g_mat_fm8), self._g_mat_fm8
                ),
            )
            b_next = torch.where(
                commit_k.view(k_s, 1),
                b_cand,
                torch.where(
                    gap_clear_k.view(k_s, 1), torch.zeros_like(self._b_vec_fm8), self._b_vec_fm8
                ),
            )
            w_next = torch.where(
                commit_k.view(k_s, 1),
                w_cand_k,
                torch.where(
                    gap_clear_k.view(k_s, 1), torch.zeros_like(self._w_rls_fm8), self._w_rls_fm8
                ),
            )
            ema_next = torch.where(
                commit_k,
                next_ema_k,
                torch.where(
                    gap_clear_k, torch.ones_like(self._innov_var_ema_fm8), self._innov_var_ema_fm8
                ),
            )
            has_ema_next = torch.where(
                commit_k,
                torch.ones_like(self._has_innov_ema_fm8),
                torch.where(
                    gap_clear_k, torch.zeros_like(self._has_innov_ema_fm8), self._has_innov_ema_fm8
                ),
            )
            lam_next = torch.where(
                commit_k,
                eff_decay_k,
                torch.where(
                    gap_clear_k,
                    torch.full_like(self._last_lam_eff_fm8, float(self.config.rls_lambda_max)),
                    self._last_lam_eff_fm8,
                ),
            )
            self._g_mat_fm8.copy_(g_next)
            self._b_vec_fm8.copy_(b_next)
            self._w_rls_fm8.copy_(w_next)
            self._innov_var_ema_fm8.copy_(ema_next)
            self._has_innov_ema_fm8.copy_(has_ema_next)
            self._last_lam_eff_fm8.copy_(lam_next)
            return self._w_rls_fm8

    def forward(
        self,
        h_loop: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """Read-only `h_loop`-aligned residual `[N, D]` (`0` linear solves, `0` buffer writes!)."""
        _reject_low_precision_dtype(h_loop, "F3PartitionedHuberVFFRLSLinearV2.h_loop")
        if h_loop.ndim != 2 or int(h_loop.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"Expected h_loop shape [N, {self.config.hidden_dim}], got {tuple(h_loop.shape)}"
            )
        n_a = int(h_loop.shape[0])
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if not self.config.enabled or n_a == 0:
            return torch.zeros_like(h_loop)

        dev = h_loop.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            vm = _normalize_valid_mask(valid_mask, n_a, dev)
            ok = vm & torch.isfinite(h_loop).all(dim=-1)
            h_safe = torch.where(ok.unsqueeze(-1), h_loop, torch.zeros_like(h_loop))
            phi = self._project_keys_fp64(h_safe)  # [N, d_m] FP64

            if fm8_partition_ids is None:
                pid = torch.full((n_a,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
            else:
                pid = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
                if pid is None:
                    pid = torch.full((n_a,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)

            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            if fm8_partition_ids is not None:
                _enforce_unknown_fm8_policy(pid, codes, self.config.unknown_fm8_policy)
            match_nk = (pid.unsqueeze(1) == codes.unsqueeze(0)).to(dtype=torch.float64)  # [N, K]
            w_rows = torch.matmul(match_nk, self._w_rls_fm8.detach().to(device=dev))  # [N, d_m]
            m_feat = (phi * w_rows).to(dtype=h_loop.dtype)
            raw_res = self.out_proj(m_feat)

            if self.config.demean_readout:
                mean_res = _fm8_masked_mean_fp64(
                    raw_res,
                    valid_mask=ok,
                    fm8_partition_ids=pid,
                    fm8_codes_buf=codes,
                ).to(dtype=h_loop.dtype)
                raw_res = raw_res - mean_res

            scale = torch.tanh(self.gamma_rls.to(device=dev, dtype=h_loop.dtype))
            res = scale * raw_res
            known_mask = ok & (match_nk.sum(dim=-1) > 0.5)
            return torch.where(known_mask.unsqueeze(-1), res, torch.zeros_like(res))

    def predict_residual_scalar(
        self,
        h_loop: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """Read-only exact scalar RLS residual prediction `phi^T w_rls_p` (`[N]`, 0 solves!)."""
        _reject_low_precision_dtype(h_loop, "F3PartitionedHuberVFFRLSLinearV2.h_loop")
        if h_loop.ndim != 2 or int(h_loop.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"Expected h_loop shape [N, {self.config.hidden_dim}], got {tuple(h_loop.shape)}"
            )
        n_a = int(h_loop.shape[0])
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if not self.config.enabled or n_a == 0:
            return torch.zeros((n_a,), device=h_loop.device, dtype=h_loop.dtype)

        dev = h_loop.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            vm = _normalize_valid_mask(valid_mask, n_a, dev)
            ok = vm & torch.isfinite(h_loop).all(dim=-1)
            h_safe = torch.where(ok.unsqueeze(-1), h_loop, torch.zeros_like(h_loop))
            phi = self._project_keys_fp64(h_safe)  # [N, d_m] FP64
            if fm8_partition_ids is None:
                pid = torch.full((n_a,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
            else:
                pid = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
                if pid is None:
                    pid = torch.full((n_a,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            if fm8_partition_ids is not None:
                _enforce_unknown_fm8_policy(pid, codes, self.config.unknown_fm8_policy)
            match_nk = (pid.unsqueeze(1) == codes.unsqueeze(0)).to(dtype=torch.float64)
            w_rows = torch.matmul(match_nk, self._w_rls_fm8.detach().to(device=dev))
            pred64 = (phi * w_rows).sum(dim=-1)  # [N] FP64
            if self.config.demean_readout:
                mean_p = _fm8_masked_mean_fp64(
                    pred64, valid_mask=ok, fm8_partition_ids=pid, fm8_codes_buf=codes
                )
                pred64 = pred64 - mean_p
            known_mask = ok & (match_nk.sum(dim=-1) > 0.5)
            pred_out = pred64.to(dtype=h_loop.dtype)
            return torch.where(known_mask, pred_out, torch.zeros_like(pred_out))


# ---------------------------------------------------------------------------
# Section 4: Piece 4 — `F3RankFloorGramCovRegularizer` (`SIGReg` Vetoed!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3RankFloorConfig:
    """Config for `F3RankFloorGramCovRegularizer` (strictly `loss_mode='rank_floor'` ONLY!)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    loss_mode: Literal["rank_floor"] = "rank_floor"
    r_target: float = 16.0
    weight: float = 0.02
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f3_standalone_family(self.family)
        _require_bool(self.enabled, "enabled")
        if self.loss_mode != "rank_floor":
            raise ValueError(
                f"RAW_ISOTROPIC_SIGREG_VETOED (#810): F3RankFloorGramCovRegularizer permits "
                f"strictly loss_mode='rank_floor' ONLY (preserving 43% Market/Sector "
                f"eigenvectors); got {self.loss_mode!r}"
            )
        _require_finite_float(self.r_target, "r_target", min_closed=1.0, max_closed=4096.0)
        _require_finite_float(self.weight, "weight", min_closed=0.0, max_closed=10.0)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


class F3RankFloorGramCovRegularizer(nn.Module):
    """FM-8-Isolated FP64 One-Sided Participation-Ratio Floor (`loss_mode='rank_floor'`).

    - **Raw isotropic `SIGReg` strictly VETOED (`#810`):** Zero penalty and zero gradient whenever
      `PR(C_p) >= min(r_target, D, n_v - 1)`, preserving dominant Market/Sector eigenvectors.
    - **Astra `#842 [ASTRA4-C04]` Achievable Cap:** Automatically caps `r_target` per partition
      at `min(r_target, D, max(1, n_v - 1))` so small cross-sections never suffer impossible loss.
    - **Zero SVD / Zero Eigh / Zero Host Syncs:** Pure FP64 `[D, D]` Gram trace ratio
      `PR = tr(C)^2 / tr(C^2)` (`O(N * D^2)`, `128 KiB` at `D = 128` even for `N = 15,000`!).
    """

    def __init__(self, config: F3RankFloorConfig) -> None:
        super().__init__()
        self.config = config
        if not config.enabled:
            return
        self.register_buffer(
            "_fm8_codes", torch.tensor(config.active_fm8_codes, dtype=torch.int64), persistent=False
        )

    def _partition_pr_and_loss_fp64(self, h64: Tensor, pm: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(loss_p, pr_p, active_flag_p)` for a single partition mask `pm: [N]`."""
        d_h = int(h64.shape[1])
        cnt = pm.to(dtype=torch.float64).sum()
        active = (cnt >= 3.0) & (d_h > 1)
        cnt_safe = cnt.clamp_min(1.0)
        h_s = torch.where(pm.unsqueeze(-1), h64, torch.zeros_like(h64))
        mu = h_s.sum(dim=0, keepdim=True) / cnt_safe
        hc = torch.where(pm.unsqueeze(-1), h_s - mu, torch.zeros_like(h_s))
        # Exact scale-invariant pre-normalization (immune to <=1e-6 underflow & >=1e150 overflow!)
        hc_scale = hc.abs().amax().detach()
        has_var = hc_scale > 0.0
        hc_n = hc / torch.where(has_var, hc_scale, torch.ones_like(hc_scale))
        cov = torch.matmul(hc_n.transpose(0, 1), hc_n) / (cnt - 1.0).clamp_min(1.0)  # [D, D] FP64
        tr = torch.diagonal(cov).sum()
        tr_sq = (cov * cov).sum()
        pr = torch.where(
            has_var & (tr > 0.0), (tr * tr) / tr_sq.clamp_min(1e-30), torch.ones_like(tr)
        )
        # Astra `#842 [ASTRA4-C04]`: cap achievable target at `min(r_target, D, n_v - 1)`
        max_ach = torch.minimum(
            torch.full_like(cnt, min(float(self.config.r_target), float(d_h))),
            (cnt - 1.0).clamp_min(1.0),
        )
        deficit = F.relu(max_ach - pr) / max_ach.clamp_min(1.0)
        loss_p = float(self.config.weight) * (deficit * deficit)
        act_f = active.to(dtype=torch.float64)
        return loss_p * act_f, pr * act_f, act_f

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Return `(scalar_fp64_loss, diagnostics)` (`0-ULP` OFF when `enabled=False`)."""
        _reject_low_precision_dtype(h, "F3RankFloorGramCovRegularizer.h")
        if h.ndim != 2:
            raise ValueError(f"Expected 2-D h [N, D], got {tuple(h.shape)}")
        dev = h.device
        n_a = int(h.shape[0])
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        zero_s = torch.zeros((), device=dev, dtype=torch.float64)
        if not self.config.enabled or n_a < 3 or int(h.shape[1]) <= 1:
            return zero_s, {"mean_pr": zero_s, "active_partitions": zero_s}

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            vm = _normalize_valid_mask(valid_mask, n_a, dev)
            fm8 = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
            h64 = h.to(dtype=torch.float64)
            ok = vm & torch.isfinite(h64).all(dim=-1)

            if fm8 is None:
                loss_p, pr_p, act_f = self._partition_pr_and_loss_fp64(h64, ok)
                return loss_p, {"mean_pr": pr_p.detach(), "active_partitions": act_f.detach()}

            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            _enforce_unknown_fm8_policy(fm8, codes, self.config.unknown_fm8_policy)
            k_s = int(codes.shape[0])
            loss_sum = zero_s
            pr_sum = zero_s
            act_sum = zero_s
            per_part_pr: list[Tensor] = []
            for idx_c in range(k_s):
                pm_c = ok & (fm8 == codes[idx_c])
                lp, prp, af = self._partition_pr_and_loss_fp64(h64, pm_c)
                loss_sum = loss_sum + lp
                pr_sum = pr_sum + prp
                act_sum = act_sum + af
                per_part_pr.append(prp)
            denom = act_sum.clamp_min(1.0)
            loss_mean = loss_sum / denom
            pr_mean = pr_sum / denom
            return loss_mean, {
                "mean_pr": pr_mean.detach(),
                "active_partitions": act_sum.detach(),
                "per_partition_pr": torch.stack(per_part_pr, dim=0).detach(),
            }


# ---------------------------------------------------------------------------
# Section 5: Piece 5 — `F3DecoupledDepthLoopDriver` + `F3Wave3DArchBundle`
# ---------------------------------------------------------------------------


class _SymplecticPeriShear(nn.Module):
    """Volume-preserving Symplectic Peri-LN shear replacing double-saturated `banach_tanh`."""

    def __init__(self, hidden_dim: int, *, loop_k: int) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"SymplecticPeriShear requires even hidden_dim, got {hidden_dim}")
        half_dim = hidden_dim // 2
        self.half_dim = half_dim
        self.loop_k = int(loop_k)
        self.norm_u = StrictFP32RMSNorm(half_dim, eps=1.0)
        self.norm_v = StrictFP32RMSNorm(half_dim, eps=1.0)
        std_out = 1.0 / math.sqrt(2.0 * float(loop_k) * float(half_dim))
        self.f_u = StrictFP32Linear(half_dim, half_dim, bias=False, init_std=std_out)
        self.f_v = StrictFP32Linear(half_dim, half_dim, bias=False, init_std=std_out)

    def forward(self, h: Tensor, *, scale: float) -> Tensor:
        u, v = h[:, : self.half_dim], h[:, self.half_dim :]
        v_next = v + scale * F.silu(self.f_v(self.norm_u(u)))
        u_next = u + scale * F.silu(self.f_u(self.norm_v(v_next)))
        return torch.cat((u_next, v_next), dim=-1)


@dataclass(frozen=True)
class F3DecoupledDepthLoopConfig:
    """Config for `F3DecoupledDepthLoopDriver` (`min_loops >= 2`, `CompleteP 1/L`, 0 legacy)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    n_phys_blocks: int = 1
    num_loops: int = 2
    min_loops: int = 2
    n_heads: int = 4
    n_landmarks: int = 16
    d_ff: int = 128
    ctx_dim: int = 0
    n_shared: int = 2
    n_routed: int = 6
    top_k: int = 2
    chunk_size: int = 256
    bypass_legacy_head: bool = True
    use_symplectic_peri: bool = True
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f3_standalone_family(self.family)
        _require_bool(self.enabled, "enabled")
        d_h = _require_int(self.hidden_dim, "hidden_dim", min_value=16, max_value=4096)
        if d_h % 2 != 0:
            raise ValueError(f"hidden_dim must be even for SymplecticPeriShear, got {d_h}")
        _require_int(self.n_phys_blocks, "n_phys_blocks", min_value=1, max_value=16)
        ml = _require_int(self.min_loops, "min_loops", min_value=1, max_value=8)
        if ml < 2:
            raise ValueError(
                f"MIN_LOOPS_VIOLATION (W3C-F3-GAP-01): min_loops must be >= 2, got {ml}"
            )
        nl = _require_int(self.num_loops, "num_loops", min_value=1, max_value=8)
        if nl < ml:
            raise ValueError(
                f"MIN_LOOPS_VIOLATION (W3C-F3-GAP-01): num_loops ({nl}) < min_loops ({ml})"
            )
        _require_bool(self.bypass_legacy_head, "bypass_legacy_head")
        if not self.bypass_legacy_head:
            raise ValueError(
                "LEGACY_HEAD_IN_LOOP_FORBIDDEN (W3C-F3-GAP-01): bypass_legacy_head must be True "
                "to eliminate untrained legacy self.head halting / eval acceptance corruption."
            )
        _require_bool(self.use_symplectic_peri, "use_symplectic_peri")
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


class F3DecoupledDepthLoopDriver(nn.Module):
    """Standalone F3 Decoupled Depth-Loop Driver (`min_loops=2`, `CompleteP 1/L`, `1/K` DeepLoop).

    Features (`#785`, `#810`, `#862`):
      - Executes `L = n_phys_blocks` physical blocks with strict `CompleteP` `1 / L` residual
        scaling (NEVER `1 / sqrt(L)`!) and `K = num_loops >= min_loops` tied visits with `1 / K`
        DeepLoop scaling.
      - `ET-BLoM` per-loop independent `StrictFP32RMSNorm` + learned `x0` anchor re-injection
        prevents consecutive visits from collapsing onto a single eigenvector.
      - Completely decouples depth combination from any untrained legacy `self.head` via a learned
        per-dim depth gate (`sigmoid(0) = 0.50` initial blend), guaranteeing deterministic parity
        between `train()` and `eval()` and live gradients across all `K` passes.
    """

    def __init__(self, config: F3DecoupledDepthLoopConfig) -> None:
        super().__init__()
        self.config = config
        if not config.enabled:
            return
        d_h = int(config.hidden_dim)
        n_blk = int(config.n_phys_blocks)
        k_l = int(config.num_loops)

        self.xattn_blocks = nn.ModuleList(
            [
                F3SmoothLogADVSSMax(
                    F3SmoothLogADVSSMaxConfig(
                        enabled=True,
                        hidden_dim=d_h,
                        n_heads=int(config.n_heads),
                        n_landmarks=int(config.n_landmarks),
                        loop_k=k_l,
                        active_fm8_codes=config.active_fm8_codes,
                        unknown_fm8_policy=config.unknown_fm8_policy,
                    )
                )
                for _ in range(n_blk)
            ]
        )
        self.moe_blocks = nn.ModuleList(
            [
                F3SwiGLUMoEV3(
                    F3SwiGLUMoEV3Config(
                        enabled=True,
                        hidden_dim=d_h,
                        d_ff=int(config.d_ff),
                        ctx_dim=int(config.ctx_dim),
                        n_shared=int(config.n_shared),
                        n_routed=int(config.n_routed),
                        top_k=int(config.top_k),
                        loop_k=k_l,
                        chunk_size=int(config.chunk_size),
                        active_fm8_codes=config.active_fm8_codes,
                        unknown_fm8_policy=config.unknown_fm8_policy,
                    )
                )
                for _ in range(n_blk)
            ]
        )
        self.symp_blocks = (
            nn.ModuleList([_SymplecticPeriShear(d_h, loop_k=k_l) for _ in range(n_blk)])
            if config.use_symplectic_peri
            else None
        )
        # Pre-LN branch norms with smooth unit floor (eps=1.0 -> ||J_norm(0)||_2 == 1.0, P0-F3-02!)
        self.step_norms = nn.ModuleList([StrictFP32RMSNorm(d_h, eps=1.0) for _ in range(k_l)])
        self.x0_anchor_gate = nn.Parameter(torch.full((d_h,), 0.1, dtype=torch.float32))
        self.depth_gate_logits = nn.Parameter(
            torch.zeros((max(1, k_l - 1), d_h), dtype=torch.float32)
        )
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(config.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )

    @property
    def completep_residual_scale(self) -> float:
        """Exact `CompleteP` (`alpha = 1.0`) block residual scale `1 / L` (NEVER `1 / sqrt(L)`)."""
        return 1.0 / float(self.config.n_phys_blocks)

    @property
    def tied_loop_scale(self) -> float:
        """Exact `DeepLoop` tied-loop scale `1 / K` (`0.50` at `K = 2`)."""
        return 1.0 / float(self.config.num_loops)

    @torch.no_grad()
    def reset_pending_load(self) -> None:
        """Clear pending MoE load accumulators cleanly on segment reset (`P0-F3-01`)."""
        if not self.config.enabled:
            return
        for moe in self.moe_blocks:
            moe.reset_pending_load()  # type: ignore[operator]

    @torch.no_grad()
    def post_step_maintenance(self, *, gamma_scale: float = 1.0) -> list[Tensor]:
        """Update MoE `_balance_bias` strictly post-step across all physical blocks."""
        _require_finite_float(gamma_scale, "gamma_scale", min_closed=0.0, max_closed=1.0)
        if not self.config.enabled:
            return []
        return [
            moe.post_step_maintenance(gamma_scale=gamma_scale)  # type: ignore[union-attr]
            for moe in self.moe_blocks
        ]

    def forward(
        self,
        x0: Tensor,
        *,
        ctx: Tensor | None = None,
        log_adv: Tensor | None = None,
        adv_usd: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        legacy_head: Any | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Execute `K >= min_loops` passes strictly bypassing `legacy_head` (`0-ULP` OFF!)."""
        _ = legacy_head  # Explicitly ignored: ZERO untrained legacy self.head interference!
        _reject_low_precision_dtype(x0, "F3DecoupledDepthLoopDriver.x0")
        if x0.ndim != 2 or int(x0.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"Expected x0 shape [N, {self.config.hidden_dim}], got {tuple(x0.shape)}"
            )
        n_a = int(x0.shape[0])
        dev = x0.device
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if ctx is not None:
            _reject_low_precision_dtype(ctx, "F3DecoupledDepthLoopDriver.ctx")
        if log_adv is not None:
            _validate_1d_float_tensor(log_adv, n_a, "F3DecoupledDepthLoopDriver.log_adv")
        if adv_usd is not None:
            _validate_1d_float_tensor(adv_usd, n_a, "F3DecoupledDepthLoopDriver.adv_usd")
        if not self.config.enabled or n_a == 0:
            return x0, {
                "loops_executed": 0,
                "z_loss": torch.zeros((), device=dev, dtype=torch.float64),
                "completep_scale": self.completep_residual_scale,
                "tied_loop_scale": self.tied_loop_scale,
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Single canonical eligibility mask intersected with legal FM-8 codes (`P0-F3-01`!)
            vm = _normalize_valid_mask(valid_mask, n_a, dev)
            fm8 = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
            if fm8 is not None:
                codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
                _enforce_unknown_fm8_policy(fm8, codes, self.config.unknown_fm8_policy)
                known_fm8 = (fm8.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
            else:
                known_fm8 = torch.ones((n_a,), device=dev, dtype=torch.bool)
            ok = vm & known_fm8 & torch.isfinite(x0).all(dim=-1)
            x0_safe = torch.where(ok.unsqueeze(-1), x0, torch.zeros_like(x0))

            n_blk = int(self.config.n_phys_blocks)
            k_l = int(self.config.num_loops)
            # Combined CompleteP (1/L) * DeepLoop (1/K) step residual scale!
            step_scale = self.completep_residual_scale * self.tied_loop_scale

            h_cur = x0_safe
            v0_caches: list[Tensor | None] = [None for _ in range(n_blk)]
            z_loss_tot = torch.zeros((), device=dev, dtype=torch.float64)
            visit_states: list[Tensor] = []
            anc_mul = torch.tanh(self.x0_anchor_gate.to(device=dev, dtype=x0.dtype)).unsqueeze(0)

            for k_idx in range(k_l):
                # P0-F3-02: Normalize ONLY the transformed branch input (Pre-LN highway!), NEVER
                # the residual highway `h_cur`, keeping `J(0) == I` when branch outputs are zero!
                branch_src = h_cur + anc_mul * x0_safe if k_idx > 0 else h_cur
                branch_in = self.step_norms[k_idx](branch_src)
                h_branch = branch_in
                for b_idx in range(n_blk):
                    h_branch, v0_next, _ = self.xattn_blocks[b_idx](
                        h_branch,
                        log_adv=log_adv,
                        adv_usd=adv_usd,
                        valid_mask=ok,
                        fm8_partition_ids=fm8,
                        v0_cache=v0_caches[b_idx],
                        residual_scale_override=step_scale,
                    )
                    v0_caches[b_idx] = v0_next
                    h_branch, moe_diag = self.moe_blocks[b_idx](
                        h_branch,
                        ctx=ctx,
                        valid_mask=ok,
                        fm8_partition_ids=fm8,
                        residual_scale_override=step_scale,
                    )
                    z_loss_tot = z_loss_tot + moe_diag["z_loss"]
                    if self.symp_blocks is not None:
                        h_branch = self.symp_blocks[b_idx](h_branch, scale=step_scale)
                delta_k = h_branch - branch_in
                h_cur = torch.where(ok.unsqueeze(-1), h_cur + delta_k, torch.zeros_like(h_cur))
                visit_states.append(h_cur)

            # Decoupled convex residual combination across loop visits (0 legacy head!)
            h_final = visit_states[0]
            for j in range(1, k_l):
                g_j = torch.sigmoid(
                    self.depth_gate_logits[j - 1].to(device=dev, dtype=x0.dtype)
                ).unsqueeze(0)
                h_final = h_final + g_j * (visit_states[j] - h_final)

            h_out = torch.where(ok.unsqueeze(-1), h_final, x0)
            return h_out, {
                "loops_executed": k_l,
                "z_loss": z_loss_tot / float(k_l * n_blk),
                "completep_scale": self.completep_residual_scale,
                "tied_loop_scale": self.tied_loop_scale,
            }


@dataclass(frozen=True)
class F3Wave3DConfig:
    """Unified standalone Wave 3D `F3` bundle config (`enabled=False` -> exact `0-ULP` OFF)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    n_phys_blocks: int = 1
    num_loops: int = 2
    min_loops: int = 2
    n_heads: int = 4
    n_landmarks: int = 16
    d_ff: int = 128
    ctx_dim: int = 0
    n_shared: int = 2
    n_routed: int = 6
    top_k: int = 2
    chunk_size: int = 256
    rls_dim: int = 32
    rls_ridge: float = 1.0
    rls_lambda_min: float = 0.85
    rls_lambda_max: float = 0.992
    rank_floor_target: float = 16.0
    rank_floor_weight: float = 0.02
    active_fm8_codes: tuple[int, ...] = field(default=FM8_LEGAL_CODES)
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f3_standalone_family(self.family)
        _require_bool(self.enabled, "enabled")
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)
        # Validate all child configs eagerly (0 tensor allocs, 0 RNG draws) even when enabled=False!
        F3DecoupledDepthLoopConfig(
            enabled=self.enabled,
            family=self.family,
            hidden_dim=self.hidden_dim,
            n_phys_blocks=self.n_phys_blocks,
            num_loops=self.num_loops,
            min_loops=self.min_loops,
            n_heads=self.n_heads,
            n_landmarks=self.n_landmarks,
            d_ff=self.d_ff,
            ctx_dim=self.ctx_dim,
            n_shared=self.n_shared,
            n_routed=self.n_routed,
            top_k=self.top_k,
            chunk_size=self.chunk_size,
            active_fm8_codes=self.active_fm8_codes,
            unknown_fm8_policy=self.unknown_fm8_policy,
        )
        F3SmoothLogADVSSMaxConfig(
            enabled=self.enabled,
            family=self.family,
            hidden_dim=self.hidden_dim,
            n_heads=self.n_heads,
            n_landmarks=self.n_landmarks,
            loop_k=self.num_loops,
            active_fm8_codes=self.active_fm8_codes,
            unknown_fm8_policy=self.unknown_fm8_policy,
        )
        F3SwiGLUMoEV3Config(
            enabled=self.enabled,
            family=self.family,
            hidden_dim=self.hidden_dim,
            d_ff=self.d_ff,
            ctx_dim=self.ctx_dim,
            n_shared=self.n_shared,
            n_routed=self.n_routed,
            top_k=self.top_k,
            loop_k=self.num_loops,
            chunk_size=self.chunk_size,
            active_fm8_codes=self.active_fm8_codes,
            unknown_fm8_policy=self.unknown_fm8_policy,
        )
        F3PartitionedRLSConfig(
            enabled=self.enabled,
            family=self.family,
            hidden_dim=self.hidden_dim,
            rls_dim=self.rls_dim,
            rls_ridge=self.rls_ridge,
            rls_lambda_min=self.rls_lambda_min,
            rls_lambda_max=self.rls_lambda_max,
            active_fm8_codes=self.active_fm8_codes,
            unknown_fm8_policy=self.unknown_fm8_policy,
        )
        F3RankFloorConfig(
            enabled=self.enabled,
            family=self.family,
            loss_mode="rank_floor",
            r_target=self.rank_floor_target,
            weight=self.rank_floor_weight,
            active_fm8_codes=self.active_fm8_codes,
            unknown_fm8_policy=self.unknown_fm8_policy,
        )


class F3Wave3DArchBundle(nn.Module):
    """End-to-end standalone F3 Wave 3D architectural core combining all 5 breakthrough pieces.

    Pipeline:
      `x0 -> F3DecoupledDepthLoopDriver (F3SmoothLogADVSSMax + F3SwiGLUMoEV3 + SymplecticPeri)
          -> h_loop -> h_loop + F3PartitionedHuberVFFRLSLinearV2(h_loop)
          -> F3RankFloorGramCovRegularizer(h_out)`
    """

    def __init__(self, config: F3Wave3DConfig) -> None:
        super().__init__()
        self.config = config
        if not config.enabled:
            self.loop_driver: F3DecoupledDepthLoopDriver | None = None
            self.rls: F3PartitionedHuberVFFRLSLinearV2 | None = None
            self.rank_floor: F3RankFloorGramCovRegularizer | None = None
            return
        self.loop_driver = F3DecoupledDepthLoopDriver(
            F3DecoupledDepthLoopConfig(
                enabled=True,
                hidden_dim=config.hidden_dim,
                n_phys_blocks=config.n_phys_blocks,
                num_loops=config.num_loops,
                min_loops=config.min_loops,
                n_heads=config.n_heads,
                n_landmarks=config.n_landmarks,
                d_ff=config.d_ff,
                ctx_dim=config.ctx_dim,
                n_shared=config.n_shared,
                n_routed=config.n_routed,
                top_k=config.top_k,
                chunk_size=config.chunk_size,
                active_fm8_codes=config.active_fm8_codes,
                unknown_fm8_policy=config.unknown_fm8_policy,
            )
        )
        self.rls = F3PartitionedHuberVFFRLSLinearV2(
            F3PartitionedRLSConfig(
                enabled=True,
                hidden_dim=config.hidden_dim,
                rls_dim=config.rls_dim,
                rls_ridge=config.rls_ridge,
                rls_lambda_min=config.rls_lambda_min,
                rls_lambda_max=config.rls_lambda_max,
                active_fm8_codes=config.active_fm8_codes,
                unknown_fm8_policy=config.unknown_fm8_policy,
            )
        )
        self.rank_floor = F3RankFloorGramCovRegularizer(
            F3RankFloorConfig(
                enabled=True,
                loss_mode="rank_floor",
                r_target=config.rank_floor_target,
                weight=config.rank_floor_weight,
                active_fm8_codes=config.active_fm8_codes,
                unknown_fm8_policy=config.unknown_fm8_policy,
            )
        )

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset RLS fast-weight state AND clear pending MoE load accumulators (`P0-F3-01`)."""
        if not self.config.enabled:
            return
        if self.rls is not None:
            self.rls.reset_memory()
        if self.loop_driver is not None:
            self.loop_driver.reset_pending_load()

    @torch.no_grad()
    def post_step_maintenance(self, *, gamma_scale: float = 1.0) -> list[Tensor]:
        _require_finite_float(gamma_scale, "gamma_scale", min_closed=0.0, max_closed=1.0)
        if not self.config.enabled or self.loop_driver is None:
            return []
        return self.loop_driver.post_step_maintenance(gamma_scale=gamma_scale)

    @torch.no_grad()
    def update_matured(
        self,
        origin_h_loop: Tensor,
        matured_resid: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
        dt_days: float = 1.0,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        _reject_low_precision_dtype(origin_h_loop, "F3Wave3DArchBundle.origin_h_loop")
        if origin_h_loop.ndim != 2 or int(origin_h_loop.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"Expected origin_h_loop shape [N, {self.config.hidden_dim}], "
                f"got {tuple(origin_h_loop.shape)}"
            )
        n_a = int(origin_h_loop.shape[0])
        _validate_1d_float_tensor(matured_resid, n_a, "F3Wave3DArchBundle.matured_resid")
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if sample_weights is not None:
            _validate_1d_float_tensor(sample_weights, n_a, "F3Wave3DArchBundle.sample_weights")
        _require_finite_float(dt_days, "dt_days", min_open=0.0)
        if not self.config.enabled or self.rls is None:
            return torch.zeros(
                (len(self.config.active_fm8_codes), int(self.config.rls_dim)),
                device=origin_h_loop.device,
                dtype=torch.float64,
            )
        return self.rls.update_matured(
            origin_h_loop,
            matured_resid,
            valid_mask=valid_mask,
            sample_weights=sample_weights,
            dt_days=dt_days,
            fm8_partition_ids=fm8_partition_ids,
        )

    def forward(
        self,
        x0: Tensor,
        *,
        ctx: Tensor | None = None,
        log_adv: Tensor | None = None,
        adv_usd: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        legacy_head: Any | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Forward returning `(h_final, diagnostics)` including `h_loop` for lag-2 RLS buffering."""
        _reject_low_precision_dtype(x0, "F3Wave3DArchBundle.x0")
        if x0.ndim != 2 or int(x0.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"Expected x0 shape [N, {self.config.hidden_dim}], got {tuple(x0.shape)}"
            )
        n_a = int(x0.shape[0])
        dev = x0.device
        _validate_optional_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        if ctx is not None:
            _reject_low_precision_dtype(ctx, "F3Wave3DArchBundle.ctx")
        if log_adv is not None:
            _validate_1d_float_tensor(log_adv, n_a, "F3Wave3DArchBundle.log_adv")
        if adv_usd is not None:
            _validate_1d_float_tensor(adv_usd, n_a, "F3Wave3DArchBundle.adv_usd")
        if (
            not self.config.enabled
            or self.loop_driver is None
            or self.rls is None
            or self.rank_floor is None
            or n_a == 0
        ):
            zero_s = torch.zeros((), device=dev, dtype=torch.float64)
            return x0, {
                "h_loop": x0,
                "rls_scalar_pred": torch.zeros((n_a,), device=dev, dtype=x0.dtype),
                "z_loss": zero_s,
                "rank_floor_loss": zero_s,
                "mean_pr": zero_s,
                "loops_executed": 0,
            }

        # Single canonical mask intersected with legal FM-8 codes (`P0-F3-01` + `-0.0` 0-ULP!)
        vm_b = _normalize_valid_mask(valid_mask, n_a, dev)
        fm8_b = _normalize_fm8_ids(fm8_partition_ids, n_a, dev)
        if fm8_b is not None:
            codes_b = self.loop_driver._fm8_codes.to(device=dev, dtype=torch.int64)
            _enforce_unknown_fm8_policy(fm8_b, codes_b, self.config.unknown_fm8_policy)
            known_b = (fm8_b.unsqueeze(1) == codes_b.unsqueeze(0)).any(dim=1)
        else:
            known_b = torch.ones((n_a,), device=dev, dtype=torch.bool)
        ok_b = vm_b & known_b & torch.isfinite(x0).all(dim=-1)

        h_loop, loop_diag = self.loop_driver(
            x0,
            ctx=ctx,
            log_adv=log_adv,
            adv_usd=adv_usd,
            valid_mask=ok_b,
            fm8_partition_ids=fm8_b,
            legacy_head=legacy_head,
        )
        rls_delta = self.rls(
            h_loop,
            valid_mask=ok_b,
            fm8_partition_ids=fm8_b,
        )
        rls_scalar = self.rls.predict_residual_scalar(
            h_loop,
            valid_mask=ok_b,
            fm8_partition_ids=fm8_b,
        )
        # Preserve bit-exact IEEE-754 x0 (incl. -0.0 sign bit 0x80000000!) on inactive/pad rows!
        h_final = torch.where(ok_b.unsqueeze(-1), h_loop + rls_delta, x0)
        rf_loss, rf_diag = self.rank_floor(
            h_final,
            valid_mask=ok_b,
            fm8_partition_ids=fm8_b,
        )
        diag: dict[str, Any] = {
            "h_loop": h_loop,
            "rls_scalar_pred": rls_scalar,
            "z_loss": loop_diag["z_loss"],
            "rank_floor_loss": rf_loss,
            "mean_pr": rf_diag["mean_pr"],
            "loops_executed": loop_diag["loops_executed"],
            "completep_scale": loop_diag["completep_scale"],
            "tied_loop_scale": loop_diag["tied_loop_scale"],
        }
        return h_final, diag


# ---------------------------------------------------------------------------
# Section 6: Anchored Zero-Collision Optimizer Parameter-Group Classifier
# ---------------------------------------------------------------------------


def _is_f3_adamw_no_decay_name(name: str, ndim: int) -> bool:
    """Strictly anchored zero-WD AdamW classifier (0 collision w/ w_gate/layer1/depth_bias)."""
    if ndim <= 1:
        return True
    low = name.strip().lower()
    leaf = low.rsplit(".", 1)[-1]
    if leaf in F3_ADAMW_NO_DECAY_EXACT_LEAVES:
        return True
    for tok in F3_ADAMW_NO_DECAY_SUBSTRINGS:
        if tok in low:
            return True
    return False


def classify_f3_wave3d_param_groups(
    module: nn.Module,
    *,
    base_lr: float = 2e-4,
    muon_lr_scale: float = 3.0,
    weight_decay: float = 1e-2,
    router_rls_lr_ratio: float = 1.0 / 3.0,
) -> list[dict[str, Any]]:
    """Build explicit SF-Muon vs AdamW (decay vs zero-WD router/RLS/norm) parameter groups.

    Guarantees:
      - `SwiGLU` `w_gate_*` / `w_up_*` / `w_down_*` and QKV/Out 2D/3D hidden weights route to
        `use_muon=True` with EXPLICIT pre-multiplied `lr = base_lr * muon_lr_scale` (curing the
        `wave3c:516` silent `1x` LR bug!).
      - Routers (`router_h`, `router_ctx`), RLS projections (`rls.phi_proj`, `rls.out_proj`),
        landmarks, gates, norms, and biases route to `use_muon=False, weight_decay=0.0` with
        zero substring collision against `w_gate`, `layer1.weight`, or `depth_bias_proj.weight`!
    """
    lr_b = _require_finite_float(base_lr, "base_lr", min_open=0.0)
    m_sc = _require_finite_float(muon_lr_scale, "muon_lr_scale", min_open=0.0)
    wd_b = _require_finite_float(weight_decay, "weight_decay", min_closed=0.0, max_closed=0.1)
    rr_sc = _require_finite_float(
        router_rls_lr_ratio, "router_rls_lr_ratio", min_open=0.0, max_closed=1.0
    )

    muon_params: list[nn.Parameter] = []
    router_rls_nodecay: list[nn.Parameter] = []
    other_nodecay: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []

    # Module-ownership sets guarantee standalone & backbone-integrated memories, routers,
    # spectral-normalized layers (`_SpectralLinear`), and BatchEnsemble adapters route cleanly
    # OFF Muon regardless of attribute prefix (`G5`)!
    rls_mem_param_ids: set[int] = set()
    router_param_ids: set[int] = set()
    spectral_param_ids: set[int] = set()
    for sub_mod in module.modules():
        cls_low = type(sub_mod).__name__.lower()
        if isinstance(sub_mod, F3PartitionedHuberVFFRLSLinearV2) or "neuromod" in cls_low:
            for p_sub in sub_mod.parameters():
                rls_mem_param_ids.add(id(p_sub))
        elif isinstance(sub_mod, F3SwiGLUMoEV3) and sub_mod.config.enabled:
            for p_sub in sub_mod.router_h.parameters():
                router_param_ids.add(id(p_sub))
            if sub_mod.router_ctx is not None:
                for p_sub in sub_mod.router_ctx.parameters():
                    router_param_ids.add(id(p_sub))
        elif "spectrallinear" in cls_low or "spectralbounded" in cls_low:
            for p_sub in sub_mod.parameters():
                spectral_param_ids.add(id(p_sub))
        elif "router" in cls_low:
            for p_sub in sub_mod.parameters():
                router_param_ids.add(id(p_sub))

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        low = name.strip().lower()
        if id(param) in rls_mem_param_ids or id(param) in router_param_ids:
            router_rls_nodecay.append(param)
        elif id(param) in spectral_param_ids:
            if param.ndim <= 1 or low.rsplit(".", 1)[-1] in F3_ADAMW_NO_DECAY_EXACT_LEAVES:
                other_nodecay.append(param)
            else:
                adam_decay.append(param)
        elif _is_f3_adamw_no_decay_name(name, param.ndim):
            if any(
                k in low
                for k in (
                    ".router.",
                    "router.",
                    "router_h",
                    "router_ctx",
                    "step_routers",
                    "moe_router",
                    "depth_router",
                    "tool_router",
                    "loto_router",
                    "rls.",
                    "matured_rls",
                    "gamma_rls",
                    "neuromod_memory",
                )
            ):
                router_rls_nodecay.append(param)
            else:
                other_nodecay.append(param)
        elif param.ndim in (2, 3):
            if any(
                k in low
                for k in (
                    ".head.",
                    "head.",
                    "alpha_head",
                    "ch_a_head",
                    "ch_b_head",
                    "fp_head",
                    "readout",
                    "embed",
                    ".sn_h.",
                    "sn_h.",
                    ".sn_x.",
                    "sn_x.",
                )
            ):
                adam_decay.append(param)
            else:
                muon_params.append(param)
        elif param.ndim >= 4:
            # ScheduleFreeMuonOptimizer only supports 2D/3D tensors; route 4D+ safely to AdamW!
            adam_decay.append(param)
        else:
            other_nodecay.append(param)

    groups: list[dict[str, Any]] = []
    if muon_params:
        groups.append(
            {
                "group_role": "f3_muon_hidden_2d",
                "params": muon_params,
                "lr": lr_b * m_sc,
                # AutoSize-V15 AS6-08 matched fractional decay: lr_muon * wd_muon == lr_b * wd_b!
                "weight_decay": wd_b / m_sc,
                "use_muon": True,
            }
        )
    if router_rls_nodecay:
        groups.append(
            {
                "group_role": "f3_adamw_no_decay_routers_rls",
                "params": router_rls_nodecay,
                "lr": lr_b * rr_sc,
                "weight_decay": 0.0,
                "use_muon": False,
            }
        )
    if adam_decay:
        groups.append(
            {
                "group_role": "f3_adamw_decay_readout",
                "params": adam_decay,
                "lr": lr_b,
                "weight_decay": wd_b,
                "use_muon": False,
            }
        )
    if other_nodecay:
        groups.append(
            {
                "group_role": "f3_adamw_no_decay_norms_gates_biases",
                "params": other_nodecay,
                "lr": lr_b,
                "weight_decay": 0.0,
                "use_muon": False,
            }
        )
    return groups

"""MARS-TITAN V15 — Wave 3D Standalone F5 Architectural & Learning Breakthrough Pieces.

Strictly standalone `F5` (`MarsTitanF5ApexAgentic` / `TabM` / `PLE-Q` / `DiffX` / `mHC-lite` /
`Unified Single SigmoidMoE`) library implementing the 3-Model-Locked (`Neon #792` + `Carbon #810`
/ `#842` + `Codex Astra #824`) `BUILD_NOW` architectural pieces under `scratch/`.

Hard Invariants Enforced Across Every Module & Function:
  1. Strictly Standalone `F5` (`#419`): ZERO cross-family mixing (`F1..F4` untouched), ZERO edits
     to `src/`, `tests/`, `native/`, or any Wave 3C `.py` file.
  2. Strict IEEE-754 `FP32 / FP64` (`#1934`): ZERO `TF32`, `BF16`, `FP16`, `FP8`, `complex64`,
     or autocast (`torch.amp.autocast(..., enabled=False)`). Critical midrank sorting, Blom CDF,
     RMSNorm denominators, Bessel `1/(K-1)` epistemic variance, Birkhoff `mHC-lite` mixing, and
     MoE load accumulation execute in IEEE-754 FP64.
  3. Zero Hot-Path Host Syncs & `CUDAGraph`-Capturable: ZERO `.item()`, `.tolist()`, `.cpu()`,
     `.numpy()`, `torch.nonzero`, or `torch.unique` in hot paths; double-`where` (`0 * NaN` safe).
  4. `O(N)` / `O(N log N)` Linear Scaling to `N = 15,000`: ZERO `[N, N]`, ZERO `[N, K, D_in]`,
     ZERO `[N, E, D_ff]` allocations (`chunk=256` scatter-free deterministic SwiGLU MoE, `0`
     `atomicAdd`, `torch.use_deterministic_algorithms(True)` safe).
  5. Strict Canonical 9-Partition `FM-8` Isolation (`(17, 18, 22, 23, 35, 38, 39, 52, 53)`):
     Rejects unknown `pid >= 0` (`#842 [ASTRA4-C03]`) and masks missing inputs via
     `feature_observed_mask` strictly to `0.0` (NEVER median `0.5`).
  6. Exact `0-ULP` OFF Parity (`enabled=False`) & Full `.remove()` Reversibility.
  7. Hard Vetoes (`#810` / `#864`): ZERO ex-post `w(|Y|)` deadzone loss, ZERO hardcoded `ep >= 12`
     floor, ZERO bare substring matches (`"r1"`, `"tabm"`, `"gate"`, `"bias"`) in optimizer routing.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Section 0: Canonical Constants, Strict FP32/FP64 Primitives & FM-8 Guards
# ---------------------------------------------------------------------------

CANONICAL_FAMILY: Literal["F5"] = "F5"
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
_FM8_LUT_SIZE: int = 128
_SQRT2_INV: float = 1.0 / math.sqrt(2.0)

# Exact anchored leaf names for zero-WD AdamW (NEVER bare substrings like "r1"/"bias"/"gate"!).
_EXACT_ZERO_WD_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "r1",
        "r2",
        "s1",
        "s2",
        "b1",
        "b2",
        "r_skip",
        "r_in",
        "r_mid",
        "r_out",
        "s_in",
        "s_mid",
        "s_out",
        "skip_scale",
        "bias",
        "rms_weight",
        "in_rms_weight",
        "q_rms_weight",
        "k_rms_weight",
        "reg_rms_weight",
        "post_rms_weight",
        "feature_scale",
        "diag_scale",
        "out_gate",
        "mhc_logits",
        "h_pre_logits",
        "h_post_logits",
        "h_read_logits",
        "g1_bias",
    }
)

# Exact module-path segments routed out of 2D SF-Muon into decayed 1x AdamW.
_EXACT_ADAMW_DECAY_SEGMENTS: frozenset[str] = frozenset(
    {
        "router_h",
        "router_reg",
        "router",
        "g1_gate",
        "res_linear",
        "mem_fast",
        "mem_med",
        "mem_slow",
        "memory_bank",
        "replay_memory",
        "neuromod_memory",
        "titans",
        "hrr",
    }
)
_EXACT_ADAMW_DECAY_LEAF_NAMES: frozenset[str] = frozenset({"landmarks"})


def _reject_low_precision_dtype(t: Tensor, name: str) -> None:
    """Enforce strict IEEE-754 FP32/FP64 (`#1934`, `P0-F5-07`) — reject all non-FP32/FP64."""
    if not isinstance(t, Tensor) or t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} must have dtype float32 or "
            f"float64; got {getattr(t, 'dtype', type(t))}"
        )


def _require_bool_mask(
    mask: Tensor,
    name: str,
    *,
    expected_ndim: int | tuple[int, ...] | None = None,
    expected_rows: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> Tensor:
    """Strictly require a `torch.bool` mask (blocks silent `NaN -> True` float casts!)."""
    if not isinstance(mask, Tensor) or mask.dtype != torch.bool:
        raise TypeError(
            f"STRICT_BOOL_MASK_REQUIRED: {name} must be a torch.bool Tensor; "
            f"got {getattr(mask, 'dtype', type(mask))}"
        )
    if expected_ndim is not None:
        allowed = (expected_ndim,) if isinstance(expected_ndim, int) else tuple(expected_ndim)
        if mask.ndim not in allowed:
            raise ValueError(
                f"INVALID_MASK_NDIM: {name} must have ndim in {allowed}; "
                f"got shape {tuple(mask.shape)}"
            )
    if expected_rows is not None and int(mask.shape[0]) != int(expected_rows):
        raise ValueError(
            f"INVALID_MASK_ROWS: {name} has {int(mask.shape[0])} rows; "
            f"expected {int(expected_rows)}"
        )
    if expected_shape is not None and tuple(mask.shape) != tuple(expected_shape):
        raise ValueError(
            f"INVALID_MASK_SHAPE: {name} has shape {tuple(mask.shape)}; expected {expected_shape}"
        )
    return mask


def _align_cols(x: Tensor, target_cols: int) -> Tensor:
    cur = int(x.shape[1])
    if cur == target_cols:
        return x
    if cur > target_cols:
        return x[:, :target_cols]
    return F.pad(x, (0, target_cols - cur))


def _align_cols_with_mask(x: Tensor, target_cols: int) -> tuple[Tensor, Tensor | None]:
    """Align column width to `target_cols`, returning an explicit observed mask when padding.

    `P0-F5-06`: Missing columns padded with zeros MUST be marked unobserved (`False`) so PLE-Q
    emits exact `0.0` instead of a synthetic median percentile (`norm=0.810`).
    """
    cur = int(x.shape[1])
    if cur == target_cols:
        return x, None
    if cur > target_cols:
        return x[:, :target_cols], None
    padded = F.pad(x, (0, target_cols - cur))
    obs = torch.zeros((int(x.shape[0]), target_cols), device=x.device, dtype=torch.bool)
    if cur > 0:
        obs[:, :cur] = True
    return padded, obs


def _align_mask(m: Tensor, target_cols: int) -> Tensor:
    cur = int(m.shape[1])
    if cur == target_cols:
        return m
    if cur > target_cols:
        return m[:, :target_cols]
    pad = torch.zeros((int(m.shape[0]), target_cols - cur), device=m.device, dtype=torch.bool)
    return torch.cat((m, pad), dim=1)


_OTHER_FAMILY_CAMEL_RE = re.compile(r"(?:^|[_\-.]|MarsTitan|Wave3[A-Za-z]*)F[1-4](?:[A-Z_.\-]|$)")
_OTHER_FAMILY_SNAKE_RE = re.compile(r"(?:^|[_\-.])f[1-4](?:[_\-.]|$)")
_F5_POSITIVE_FAMILY_TOKENS: frozenset[str] = frozenset(
    {"f5", "f5_apex_agentic", "f5_apex", "apex_agentic"}
)
_NON_F5_CLASS_MARKERS: tuple[str, ...] = (
    "threememory",
    "titans",
    "holonic",
    "morloom",
    "mmarrs",
    "liquidode",
)


def _is_canonical_f5_family_token(val: Any) -> bool:
    return isinstance(val, str) and val.strip().lower() in _F5_POSITIVE_FAMILY_TOKENS


def validate_f5_standalone_family(family: str) -> Literal["F5"]:
    """Enforce `#419` standalone `F5`-only family identity fail-closed."""
    if not isinstance(family, str) or family.strip().upper() != CANONICAL_FAMILY:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): expected standalone 'F5'; got {family!r}"
        )
    return CANONICAL_FAMILY


def _assert_f5_standalone_target(model: nn.Module, caller: str) -> None:
    """Enforce `#419` (`P0-F5-01`) positive standalone `F5`-only attachment — fail closed!"""
    if not isinstance(model, nn.Module):
        raise TypeError(f"{caller} requires an nn.Module target; got {type(model)}")
    objs: list[Any] = [model]
    core = getattr(model, "core", None)
    if isinstance(core, nn.Module):
        objs.append(core)

    positive_f5 = False
    for idx_o, obj in enumerate(objs):
        # Inspect direct attributes AND nested `config` / `cfg` family declarations!
        containers: list[Any] = [obj]
        for cfg_attr in ("config", "cfg"):
            cfg_obj = getattr(obj, cfg_attr, None)
            if cfg_obj is not None:
                containers.append(cfg_obj)
        for cont in containers:
            for attr in ("family", "FAMILY", "CANONICAL_FAMILY", "model_family"):
                val = getattr(cont, attr, None)
                if val is not None:
                    if not _is_canonical_f5_family_token(val):
                        raise ValueError(
                            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): {caller} requires standalone "
                            f"F5; got {attr}={val!r} on {type(cont).__name__}"
                        )
                    if idx_o == 0:
                        positive_f5 = True

        cls_name = type(obj).__name__
        cls_low = cls_name.lower()
        if _OTHER_FAMILY_CAMEL_RE.search(cls_name) or _OTHER_FAMILY_SNAKE_RE.search(cls_low):
            raise ValueError(
                f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): {caller} requires standalone F5; "
                f"refusing non-F5 target class {cls_name!r}"
            )
        if idx_o == 0:
            if any(tok in cls_low for tok in _NON_F5_CLASS_MARKERS) and not (
                "f5" in cls_low or "apexagentic" in cls_low
            ):
                raise ValueError(
                    f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): {caller} requires standalone F5; "
                    f"refusing non-F5 target class {cls_name!r}"
                )
            if "f5" in cls_low or "apexagentic" in cls_low:
                positive_f5 = True

    if not positive_f5:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): {caller} requires a positively identified "
            f"standalone F5 target (config.family='f5_apex_agentic'/'F5' or F5 class); "
            f"got unknown target {type(model).__name__!r}"
        )


def _resolve_channel_a_for_tabm(
    x_channel_a_blom: Tensor | None,
    *,
    n_rows: int,
    d_px: int,
    d_ca: int,
    device: torch.device,
    channel_a_observed_mask: Tensor | None = None,
    feature_observed_mask: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Build strictly masked FP32 `[N, d_ca]` Channel-A tensor for `TabM-mini+` input."""
    if x_channel_a_blom is not None:
        _reject_low_precision_dtype(x_channel_a_blom, "tabm_channel_a.x_channel_a_blom")
        if x_channel_a_blom.ndim != 2 or int(x_channel_a_blom.shape[0]) != int(n_rows):
            raise ValueError(
                f"x_channel_a_blom shape {tuple(x_channel_a_blom.shape)} incompatible with "
                f"N={n_rows}"
            )

    ca_obs = torch.ones((n_rows, d_ca), device=device, dtype=torch.bool)
    if channel_a_observed_mask is not None:
        cm = _require_bool_mask(
            channel_a_observed_mask,
            "channel_a_observed_mask",
            expected_ndim=2,
            expected_rows=n_rows,
        ).to(device=device)
        ca_obs = ca_obs & _align_mask(cm, d_ca)
    if feature_observed_mask is not None:
        fm = _require_bool_mask(
            feature_observed_mask,
            "feature_observed_mask",
            expected_ndim=2,
            expected_rows=n_rows,
        ).to(device=device)
        if int(fm.shape[1]) == d_px + d_ca:
            ca_obs = ca_obs & fm[:, d_px : d_px + d_ca]
        elif int(fm.shape[1]) == d_ca:
            ca_obs = ca_obs & fm
        elif int(fm.shape[1]) != d_px:
            raise ValueError(
                f"feature_observed_mask cols={int(fm.shape[1])} must match "
                f"d_px+d_ca={d_px + d_ca}, d_ca={d_ca}, or d_px={d_px}"
            )
    if valid_mask is not None:
        vm = _require_bool_mask(valid_mask, "valid_mask", expected_ndim=1, expected_rows=n_rows).to(
            device=device
        )
        ca_obs = ca_obs & vm.unsqueeze(1)

    if x_channel_a_blom is None:
        return torch.zeros((n_rows, d_ca), device=device, dtype=torch.float32)

    xca_raw, ca_pad_obs = _align_cols_with_mask(x_channel_a_blom.to(device=device), d_ca)
    if ca_pad_obs is not None:
        ca_obs = ca_obs & ca_pad_obs
    xca32 = xca_raw.to(dtype=torch.float32)
    ok_ca = torch.isfinite(xca_raw) & torch.isfinite(xca32) & ca_obs
    return torch.where(ok_ca, xca32, torch.zeros_like(xca32))


def validate_active_fm8_codes(active_fm8_codes: Sequence[int]) -> tuple[int, ...]:
    """Validate that `active_fm8_codes` is a non-empty subset of canonical 9-partition FM-8."""
    codes = tuple(dict.fromkeys(int(c) for c in active_fm8_codes))
    if not codes:
        raise ValueError("FM8_INVALID_CODES: active_fm8_codes must be non-empty")
    illegal = [c for c in codes if c not in _FM8_LEGAL_SET]
    if illegal:
        raise ValueError(
            f"FM8_INVALID_CODES (#842 [ASTRA4-C03]): illegal partition codes {illegal}; "
            f"allowed canonical FM-8 codes are {FM8_LEGAL_CODES}"
        )
    return codes


def _is_cuda_graph_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return bool(torch.cuda.is_current_stream_capturing())


def _build_fm8_lut(active_codes: tuple[int, ...], device: torch.device) -> tuple[Tensor, Tensor]:
    """Build static `[128]` int64 lookup tables for active codes (`0..B_act-1`) & all 9 legal."""
    active_lut = torch.full((_FM8_LUT_SIZE,), -1, device=device, dtype=torch.int64)
    for idx, code in enumerate(active_codes):
        active_lut[code] = idx
    legal_lut = torch.zeros((_FM8_LUT_SIZE,), device=device, dtype=torch.bool)
    for code in FM8_LEGAL_CODES:
        legal_lut[code] = True
    return active_lut, legal_lut


def _validate_and_map_fm8_ids(
    fm8_partition_ids: Tensor,
    n_rows: int,
    *,
    active_lut: Tensor,
    legal_lut: Tensor,
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto",
) -> tuple[Tensor, Tensor]:
    """Map `[N]` `fm8_partition_ids` -> `(compact_idx [N], is_active_legal [N])` (`0` syncs in CG).

    Strict `#842 [ASTRA4-C03]` contract:
      - Negative `pid < 0` is treated strictly as padding (`is_active_legal = False`).
      - Any non-negative `pid >= 0` outside the canonical 9-partition FM-8 set
        `{17, 18, 22, 23, 35, 38, 39, 52, 53}` is NEVER silently given median `0.5` quantiles:
          - Under `"raise"` (or `"auto"` on CPU), raises `ValueError("UNKNOWN_FM8_PARTITION_ID")`.
          - Under `"mask"` (or `"auto"` during CUDA/CUDAGraph capture), sets
            `is_active_legal = False` so all outputs mask strictly to `0.0`.
    """
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError(f"FM8_INVALID_IDS: expected Tensor; got {type(fm8_partition_ids)}")
    if fm8_partition_ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError(
            f"FM8_INVALID_DTYPE: fm8_partition_ids must be a non-bool integer Tensor; "
            f"got {fm8_partition_ids.dtype}"
        )
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(n_rows):
        raise ValueError(
            f"FM8_INVALID_SHAPE: fm8_partition_ids must be 1D ({n_rows},); "
            f"got {tuple(fm8_partition_ids.shape)}"
        )
    dev = fm8_partition_ids.device
    pid = fm8_partition_ids.to(dtype=torch.int64)
    a_lut = active_lut.to(device=dev)
    l_lut = legal_lut.to(device=dev)

    in_range = (pid >= 0) & (pid < _FM8_LUT_SIZE)
    pid_clamped = pid.clamp(0, _FM8_LUT_SIZE - 1)
    is_legal = in_range & l_lut[pid_clamped]
    is_unknown = (pid >= 0) & (~is_legal)

    should_raise = (unknown_fm8_policy == "raise" and not _is_cuda_graph_capturing(dev)) or (
        unknown_fm8_policy == "auto" and dev.type == "cpu"
    )
    if should_raise and bool(torch.any(is_unknown)):
        raise ValueError(
            "UNKNOWN_FM8_PARTITION_ID (#842 [ASTRA4-C03]): detected non-negative partition ID "
            f"outside canonical 9-partition FM-8 set {FM8_LEGAL_CODES}"
        )

    compact_raw = torch.where(is_legal, a_lut[pid_clamped], torch.full_like(pid, -1))
    is_active = compact_raw >= 0
    compact_safe = compact_raw.clamp_min(0)
    return compact_safe, is_active


def _fp64_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Strict IEEE-754 FP64 RMSNorm denominator (immune to `(1e20)^2` FP32 overflow!)."""
    x64 = x.to(dtype=torch.float64)
    rms64 = torch.sqrt(x64.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (x64 / rms64).to(dtype=x.dtype) * weight.to(device=x.device, dtype=x.dtype)


def realmlp_smooth_clip(x: Tensor, c: float = 3.0) -> Tensor:
    """RealMLP smooth outlier clipping `x / sqrt(1 + (x/c)^2)` (`arXiv:2407.04491`, `0` trig)."""
    _reject_low_precision_dtype(x, "realmlp_smooth_clip.x")
    if c <= 0.0:
        raise ValueError(f"c must be > 0; got {c}")
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x64 = x.to(dtype=torch.float64)
        ok = torch.isfinite(x64)
        xs = torch.where(ok, x64, torch.zeros_like(x64))
        out64 = xs * torch.rsqrt(1.0 + (xs / float(c)).square())
        return torch.where(ok, out64, torch.zeros_like(out64)).to(dtype=x.dtype)


class StrictFP32Linear(nn.Module):
    """Strict IEEE-754 FP32/FP64 linear layer (`autocast=False`, configurable init scale)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        zero_init: bool = False,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features)))
        self.bias = nn.Parameter(torch.zeros((self.out_features,))) if bias else None
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            bound = float(init_scale) / math.sqrt(float(max(1, self.in_features)))
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "StrictFP32Linear.input")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = self.weight.to(device=x.device, dtype=x.dtype)
            b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)


# ---------------------------------------------------------------------------
# Section 1: Piece 1 — `F5BinCenteredPLEQV3` (Exact 1.0000x Symmetry + Blom)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5PLEQV3Config:
    """Configuration for `F5BinCenteredPLEQV3` (`enabled=False` -> exact `0-ULP` OFF)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    n_bins: int = 8
    in_prices_dim: int = 16
    in_ch_a_dim: int = 15
    hidden_dim: int = 128
    mid_dim: int = 64
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"
    residual_init_scale: float = 0.05
    eps: float = 1e-6

    def __post_init__(self) -> None:
        validate_f5_standalone_family(self.family)
        if self.n_bins < 2:
            raise ValueError(f"n_bins must be >= 2; got {self.n_bins}")
        if self.in_prices_dim < 1:
            raise ValueError(f"in_prices_dim must be >= 1; got {self.in_prices_dim}")
        if self.in_ch_a_dim < 0:
            raise ValueError(f"in_ch_a_dim must be >= 0; got {self.in_ch_a_dim}")
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {self.hidden_dim}")
        if self.mid_dim < 4:
            raise ValueError(f"mid_dim must be >= 4; got {self.mid_dim}")
        if self.unknown_fm8_policy not in ("auto", "raise", "mask"):
            raise ValueError(f"Invalid unknown_fm8_policy: {self.unknown_fm8_policy!r}")
        validate_active_fm8_codes(self.active_fm8_codes)


def compute_ple_q_centered_v3(
    x_prices: Tensor,
    *,
    x_channel_a_blom: Tensor | None = None,
    prices_observed_mask: Tensor | None = None,
    channel_a_observed_mask: Tensor | None = None,
    feature_observed_mask: Tensor | None = None,
    valid_mask: Tensor | None = None,
    n_bins: int = 8,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto",
    return_fp64: bool = False,
) -> Tensor:
    """Exact bin-mean-centered `PLE-Q V3` with `1.0000x` left/right symmetry & Blom parity.

    Mathematical Guarantees (`#792`, `#810`, `#824 §5.5.1`, `#842 [ASTRA4-C03]`):
      1. Exact bin-mean centering:
           `phi_hat_b(u) = clamp(B * u - b, 0, 1) - (1 - (b + 0.5) / B)`
         Satisfies exact antisymmetric reflection `phi_hat_{B-1-b}(1 - u) == -phi_hat_b(u)`,
         exact `||phi_hat(1 - u)||_2 / ||phi_hat(u)||_2 == 1.00000000` for ALL `u in [0, 1]`,
         and exact zero cross-sectional expectation `E[phi_hat_b(U)] == 0` for every bin `b`!
      2. `+inf`-sentinel tie-symmetric FP64 Blom plotting position on `x_prices`:
           `u_Blom = (r_mid - 0.375) / (N_m + 0.25)`
         matching `Phi(z_Blom) = 0.5 * (1 + erf(z / sqrt(2)))` on `x_channel_a_blom` to FP64
         precision (`0` sort sentinel collision even at `1e308`!).
      3. Strict canonical 9-partition FM-8 validation rejecting unknown `pid >= 0`, and explicit
         `feature_observed_mask` / `valid_mask` zeroing missing/invalid inputs strictly to `0.0`
         (NEVER median `0.5`!).
    """
    _reject_low_precision_dtype(x_prices, "compute_ple_q_centered_v3.x_prices")
    if x_prices.ndim != 2:
        raise ValueError(f"x_prices must be 2D [N, D_px]; got shape {tuple(x_prices.shape)}")
    k_bins = int(n_bins)
    if k_bins < 2:
        raise ValueError(f"n_bins must be >= 2; got {k_bins}")
    codes = validate_active_fm8_codes(active_fm8_codes)

    dev = x_prices.device
    n_a, d_px = int(x_prices.shape[0]), int(x_prices.shape[1])
    if x_channel_a_blom is not None:
        _reject_low_precision_dtype(x_channel_a_blom, "compute_ple_q_centered_v3.x_channel_a_blom")
        if x_channel_a_blom.ndim != 2 or int(x_channel_a_blom.shape[0]) != n_a:
            raise ValueError(
                f"x_channel_a_blom shape {tuple(x_channel_a_blom.shape)} incompatible with N={n_a}"
            )
    has_ca = isinstance(x_channel_a_blom, Tensor) and int(x_channel_a_blom.shape[1]) > 0
    d_ca = int(x_channel_a_blom.shape[1]) if has_ca and x_channel_a_blom is not None else 0
    out_dt = torch.float64 if return_fp64 else torch.float32
    if n_a == 0:
        return torch.zeros((0, (d_px + d_ca) * k_bins), device=dev, dtype=out_dt)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        active_lut, legal_lut = _build_fm8_lut(codes, dev)
        if fm8_partition_ids is not None:
            compact_id, row_legal = _validate_and_map_fm8_ids(
                fm8_partition_ids,
                n_a,
                active_lut=active_lut,
                legal_lut=legal_lut,
                unknown_fm8_policy=unknown_fm8_policy,
            )
            row_legal_col = row_legal.unsqueeze(1)  # [N, 1]
        else:
            compact_id = None
            row_legal_col = torch.ones((n_a, 1), device=dev, dtype=torch.bool)
        if valid_mask is not None:
            vm = _require_bool_mask(
                valid_mask,
                "compute_ple_q_centered_v3.valid_mask",
                expected_ndim=1,
                expected_rows=n_a,
            ).to(device=dev)
            row_legal_col = row_legal_col & vm.unsqueeze(1)

        # Resolve strictly boolean observed masks (`NaN -> True` float coercion FORBIDDEN!)
        obs_px = torch.ones((n_a, d_px), device=dev, dtype=torch.bool)
        obs_ca = torch.ones((n_a, d_ca), device=dev, dtype=torch.bool) if d_ca > 0 else None
        if feature_observed_mask is not None:
            fmask = _require_bool_mask(
                feature_observed_mask,
                "compute_ple_q_centered_v3.feature_observed_mask",
                expected_ndim=2,
                expected_rows=n_a,
            ).to(device=dev)
            if int(fmask.shape[1]) == d_px + d_ca:
                obs_px = obs_px & fmask[:, :d_px]
                if obs_ca is not None:
                    obs_ca = obs_ca & fmask[:, d_px : d_px + d_ca]
            elif d_ca > 0 and int(fmask.shape[1]) == d_ca and obs_ca is not None:
                obs_ca = obs_ca & fmask
            elif int(fmask.shape[1]) == d_px:
                obs_px = obs_px & fmask
            else:
                raise ValueError(
                    f"feature_observed_mask cols={int(fmask.shape[1])} must match "
                    f"d_px+d_ca={d_px + d_ca}, d_ca={d_ca}, or d_px={d_px}"
                )
        if prices_observed_mask is not None:
            pm_in = _require_bool_mask(
                prices_observed_mask,
                "compute_ple_q_centered_v3.prices_observed_mask",
                expected_shape=(n_a, d_px),
            ).to(device=dev)
            obs_px = obs_px & pm_in
        if channel_a_observed_mask is not None:
            cm_in = _require_bool_mask(
                channel_a_observed_mask,
                "compute_ple_q_centered_v3.channel_a_observed_mask",
                expected_ndim=2,
                expected_rows=n_a,
            ).to(device=dev)
            if obs_ca is not None:
                if cm_in.shape != (n_a, d_ca):
                    raise ValueError(
                        f"channel_a_observed_mask must be {(n_a, d_ca)}; got {tuple(cm_in.shape)}"
                    )
                obs_ca = obs_ca & cm_in

        x64 = x_prices.to(dtype=torch.float64)
        ok_px = torch.isfinite(x64) & obs_px & row_legal_col
        arange_col = (
            torch.arange(1, n_a + 1, device=dev, dtype=torch.float64).unsqueeze(1).expand(n_a, d_px)
        )

        def _exact_blom_midrank_u(vals: Tensor, mask_m: Tensor) -> Tensor:
            cnt_m = mask_m.to(dtype=torch.float64).sum(dim=0, keepdim=True)  # [1, D_px]
            # Strict `+inf` sentinel (zero collision with finite float64 extremes!)
            inf_t = torch.full_like(vals, float("inf"))
            key_asc = torch.where(mask_m, vals, inf_t)
            key_desc = torch.where(mask_m, -vals, inf_t)
            ord_asc = torch.argsort(key_asc, dim=0, stable=True)
            ord_desc = torch.argsort(key_desc, dim=0, stable=True)
            rk_asc = torch.empty((n_a, d_px), device=dev, dtype=torch.float64)
            rk_desc = torch.empty((n_a, d_px), device=dev, dtype=torch.float64)
            rk_asc.scatter_(0, ord_asc, arange_col)
            rk_desc.scatter_(0, ord_desc, arange_col)
            mid_rk = 0.5 * (rk_asc + (cnt_m + 1.0 - rk_desc))
            # Exact Blom (1958) plotting position: `(r - 3/8) / (N + 1/4)` (exact 0.5 at N=1!)
            u_blom = (mid_rk - 0.375) / (cnt_m + 0.25).clamp_min(1.25)
            return u_blom.clamp(0.0, 1.0)

        x_safe = torch.where(ok_px, x64, torch.zeros_like(x64))
        if compact_id is not None:
            u_px = torch.zeros((n_a, d_px), device=dev, dtype=torch.float64)
            for c_idx in range(len(codes)):
                pm = ok_px & (compact_id.unsqueeze(1) == c_idx)
                u_p = _exact_blom_midrank_u(x_safe, pm)
                u_px = torch.where(pm, u_p, u_px)
        else:
            u_px = torch.where(ok_px, _exact_blom_midrank_u(x_safe, ok_px), torch.zeros_like(x64))

        j_edges = torch.arange(k_bins, device=dev, dtype=torch.float64).view(1, 1, k_bins)
        bin_means = 1.0 - (j_edges + 0.5) / float(k_bins)
        emb_px = (float(k_bins) * u_px.unsqueeze(-1) - j_edges).clamp(0.0, 1.0) - bin_means
        # Strict double-where masking -> unobserved / unknown-FM8 rows emit EXACT `0.0`!
        emb_px = torch.where(ok_px.unsqueeze(-1), emb_px, torch.zeros_like(emb_px))
        parts: list[Tensor] = [emb_px.reshape(n_a, d_px * k_bins)]

        if has_ca and x_channel_a_blom is not None and obs_ca is not None:
            z64 = x_channel_a_blom.to(device=dev, dtype=torch.float64)
            ok_ca = torch.isfinite(z64) & obs_ca & row_legal_col
            z_s = torch.where(ok_ca, z64.clamp(-10.0, 10.0), torch.zeros_like(z64))
            u_ca = 0.5 * (1.0 + torch.erf(z_s * _SQRT2_INV))
            emb_ca = (float(k_bins) * u_ca.unsqueeze(-1) - j_edges).clamp(0.0, 1.0) - bin_means
            emb_ca = torch.where(ok_ca.unsqueeze(-1), emb_ca, torch.zeros_like(emb_ca))
            parts.append(emb_ca.reshape(n_a, d_ca * k_bins))

        return torch.cat(parts, dim=-1).to(dtype=out_dt)


class F5BinCenteredPLEQV3(nn.Module):
    """`F5-B2`: Exact bin-mean-centered `PLE-Q V3` + feature-level `s_f` + FP64 RMSNorm SwiGLU."""

    def __init__(self, config: F5PLEQV3Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5PLEQV3Config()
        self.n_feat_total = int(self.config.in_prices_dim) + int(self.config.in_ch_a_dim)
        self.n_bins = int(self.config.n_bins)
        self.d_ple = self.n_feat_total * self.n_bins
        self.active_codes = validate_active_fm8_codes(self.config.active_fm8_codes)
        if self.config.enabled:
            # RealMLP feature-level scaling (`n_feat_total` scalars, NOT `n_feat*B` over-param!)
            self.feature_scale: nn.Parameter | None = nn.Parameter(
                torch.ones((1, self.n_feat_total, 1), dtype=torch.float32)
            )
            self.rms_weight: nn.Parameter | None = nn.Parameter(
                torch.ones((self.d_ple,), dtype=torch.float32)
            )
            self.gate_proj: StrictFP32Linear | None = StrictFP32Linear(
                self.d_ple, int(self.config.mid_dim), bias=True
            )
            self.val_proj: StrictFP32Linear | None = StrictFP32Linear(
                self.d_ple, int(self.config.mid_dim), bias=True
            )
            self.out_proj: StrictFP32Linear | None = StrictFP32Linear(
                int(self.config.mid_dim),
                int(self.config.hidden_dim),
                bias=False,
                zero_init=False,
                init_scale=float(self.config.residual_init_scale),
            )
        else:
            # Strict 0-param, 0-buffer, 0-RNG OFF contract (`#920 W3D-F5-NEON-P0-04`)
            self.feature_scale = None
            self.rms_weight = None
            self.gate_proj = None
            self.val_proj = None
            self.out_proj = None

    def forward(
        self,
        h: Tensor,
        x_prices: Tensor | None,
        *,
        x_channel_a_blom: Tensor | None = None,
        prices_observed_mask: Tensor | None = None,
        channel_a_observed_mask: Tensor | None = None,
        feature_observed_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Add bin-mean-centered `PLE-Q V3` SwiGLU residual (`0-ULP` OFF when `not enabled`)."""
        _reject_low_precision_dtype(h, "F5BinCenteredPLEQV3.h")
        if x_prices is not None:
            _reject_low_precision_dtype(x_prices, "F5BinCenteredPLEQV3.x_prices")
        if x_channel_a_blom is not None:
            _reject_low_precision_dtype(x_channel_a_blom, "F5BinCenteredPLEQV3.x_channel_a_blom")
        # `NEW-P0-F5-A`: Reject non-2D `h` (kills `[N, 1, D]` -> `[N, N, D]` 107.29 GiB expansion!)
        if h.ndim != 2 or int(h.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"PLEQV3_H_SHAPE_MISMATCH: h must be 2D [N, {int(self.config.hidden_dim)}]; "
                f"got {tuple(h.shape)}"
            )
        if not self.config.enabled:
            return h
        if x_prices is None or int(h.shape[0]) == 0:
            return h

        dev = h.device
        n_a = int(h.shape[0])
        if x_prices.ndim != 2 or int(x_prices.shape[0]) != n_a:
            raise ValueError(
                f"PLEQV3_ROW_MISMATCH: x_prices shape {tuple(x_prices.shape)} incompatible "
                f"with h rows N={n_a}"
            )
        if x_channel_a_blom is not None and (
            x_channel_a_blom.ndim != 2 or int(x_channel_a_blom.shape[0]) != n_a
        ):
            raise ValueError(
                f"PLEQV3_ROW_MISMATCH: x_channel_a_blom shape {tuple(x_channel_a_blom.shape)} "
                f"incompatible with h rows N={n_a}"
            )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            d_px = int(self.config.in_prices_dim)
            # `P0-F5-06`: Keep native FP32/FP64 precision AND mark zero-padded columns unobserved!
            xp, px_pad_obs = _align_cols_with_mask(x_prices.to(device=dev), d_px)
            px_obs = (
                _align_mask(
                    _require_bool_mask(
                        prices_observed_mask,
                        "F5BinCenteredPLEQV3.prices_observed_mask",
                        expected_ndim=2,
                        expected_rows=n_a,
                    ).to(device=dev),
                    d_px,
                )
                if prices_observed_mask is not None
                else None
            )
            if px_pad_obs is not None:
                px_obs = px_pad_obs if px_obs is None else (px_obs & px_pad_obs)

            d_ca = int(self.config.in_ch_a_dim)
            xca: Tensor | None = None
            ca_obs: Tensor | None = None
            if channel_a_observed_mask is not None:
                cm_checked = _require_bool_mask(
                    channel_a_observed_mask,
                    "F5BinCenteredPLEQV3.channel_a_observed_mask",
                    expected_ndim=2,
                    expected_rows=n_a,
                ).to(device=dev)
            else:
                cm_checked = None

            if d_ca > 0:
                if x_channel_a_blom is not None:
                    xca, ca_pad_obs = _align_cols_with_mask(x_channel_a_blom.to(device=dev), d_ca)
                    if cm_checked is not None:
                        ca_obs = _align_mask(cm_checked, d_ca)
                    if ca_pad_obs is not None:
                        ca_obs = ca_pad_obs if ca_obs is None else (ca_obs & ca_pad_obs)
                else:
                    # Missing Channel-A block -> explicitly unobserved (`0.0`, NEVER median `0.5`!)
                    xca = torch.zeros((n_a, d_ca), device=dev, dtype=torch.float32)
                    ca_obs = torch.zeros((n_a, d_ca), device=dev, dtype=torch.bool)

            f_obs: Tensor | None = None
            if feature_observed_mask is not None:
                fm_in = _require_bool_mask(
                    feature_observed_mask,
                    "F5BinCenteredPLEQV3.feature_observed_mask",
                    expected_ndim=2,
                    expected_rows=n_a,
                ).to(device=dev)
                if int(fm_in.shape[1]) == d_px + d_ca:
                    f_obs = fm_in
                elif d_ca > 0 and int(fm_in.shape[1]) == d_ca:
                    ca_obs = fm_in if ca_obs is None else (ca_obs & fm_in)
                elif int(fm_in.shape[1]) == d_px:
                    px_obs = fm_in if px_obs is None else (px_obs & fm_in)
                else:
                    raise ValueError(
                        f"feature_observed_mask cols={int(fm_in.shape[1])} does not match "
                        f"d_px+d_ca={d_px + d_ca}"
                    )

            vm_dev = (
                _require_bool_mask(
                    valid_mask,
                    "F5BinCenteredPLEQV3.valid_mask",
                    expected_ndim=1,
                    expected_rows=n_a,
                ).to(device=dev)
                if valid_mask is not None
                else None
            )

            ple = compute_ple_q_centered_v3(
                xp,
                x_channel_a_blom=xca,
                prices_observed_mask=px_obs,
                channel_a_observed_mask=ca_obs,
                feature_observed_mask=f_obs,
                valid_mask=vm_dev,
                n_bins=self.n_bins,
                fm8_partition_ids=fm8_partition_ids,
                active_fm8_codes=self.active_codes,
                unknown_fm8_policy=self.config.unknown_fm8_policy,
            )
            if (
                self.feature_scale is None
                or self.rms_weight is None
                or self.gate_proj is None
                or self.val_proj is None
                or self.out_proj is None
            ):
                raise RuntimeError("F5BinCenteredPLEQV3 parameters missing while enabled=True")
            scaled = (
                ple.view(n_a, self.n_feat_total, self.n_bins)
                * self.feature_scale.to(device=dev, dtype=torch.float32)
            ).reshape(n_a, self.d_ple)
            normed = _fp64_rmsnorm(scaled, self.rms_weight, eps=float(self.config.eps))
            swiglu = F.silu(self.gate_proj(normed)) * self.val_proj(normed)
            delta_ple = self.out_proj(swiglu).to(dtype=h.dtype)
            if vm_dev is not None:
                return torch.where(vm_dev.unsqueeze(-1), h + delta_ple, h)
            return h + delta_ple


# ---------------------------------------------------------------------------
# Section 2: Piece 2 — `F5TrueTabMMiniPlusHead` & Exact Anchored Optimizer Rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5TrueTabMConfig:
    """Configuration for `F5TrueTabMMiniPlusHead` (`K in {4, 8, 16}`, `enabled=False` `0-ULP`)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    in_dim: int = 143
    tabm_k: int = 8
    tabm_hidden_dim: int = 64
    n_horizons: int = 4
    r1_init_std: float = 0.50
    r_skip_init_std: float = 0.35
    skip_weight_init_scale: float = 0.02
    individual_loss_weight: float = 0.85
    ensemble_loss_weight: float = 0.15
    eps: float = 1e-6

    def __post_init__(self) -> None:
        validate_f5_standalone_family(self.family)
        if self.tabm_k not in (4, 8, 16):
            raise ValueError(f"tabm_k must be in (4, 8, 16); got {self.tabm_k}")
        if self.in_dim < 2:
            raise ValueError(f"in_dim must be >= 2; got {self.in_dim}")
        if self.tabm_hidden_dim < 4:
            raise ValueError(f"tabm_hidden_dim must be >= 4; got {self.tabm_hidden_dim}")
        if self.n_horizons < 1:
            raise ValueError(f"n_horizons must be >= 1; got {self.n_horizons}")
        if self.r1_init_std <= 0.0 or self.r_skip_init_std <= 0.0:
            raise ValueError("r1_init_std and r_skip_init_std must be > 0")
        w_ind = float(self.individual_loss_weight)
        w_ens = float(self.ensemble_loss_weight)
        w_sum = w_ind + w_ens
        if w_ind < 0.0 or w_ens < 0.0 or abs(w_sum - 1.0) > 1e-6:
            raise ValueError(
                f"individual_loss_weight and ensemble_loss_weight must be convex (>=0, sum=1.0); "
                f"got ({w_ind}, {w_ens})"
            )


def _init_zero_sum_qr_adapters(k_members: int, d_feat: int, std: float, seed: int) -> Tensor:
    """Construct `[K, D]` adapters centered at exact `1.0` (`mean_k == 1.0`) with orthogonal rows.

    Breaks `cos > 0.99` member collapse while preserving exact unit mean scale at step 0!
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Build (K-1) orthonormal basis vectors of the zero-sum hyperplane in R^K
    raw_k = torch.randn((k_members, k_members), generator=gen, dtype=torch.float64)
    ones = torch.ones((k_members, 1), dtype=torch.float64)
    raw_k = raw_k - ones @ (ones.T @ raw_k) / float(k_members)
    u_full, _, _ = torch.linalg.svd(raw_k, full_matrices=False)
    u_zero = u_full[:, : k_members - 1]  # [K, K-1], exact sum_k u_zero == 0, U^T U == I

    m = k_members - 1
    if d_feat >= m:
        raw_d = torch.randn((d_feat, m), generator=gen, dtype=torch.float64)
        v_d, _ = torch.linalg.qr(raw_d, mode="reduced")  # [D, m], V^T V == I
        delta = u_zero @ v_d.T  # [K, D], ||delta||_F^2 == m
    else:
        raw_d = torch.randn((m, d_feat), generator=gen, dtype=torch.float64)
        v_d, _ = torch.linalg.qr(raw_d, mode="reduced")  # [m, D]
        delta = u_zero @ v_d  # [K, D]

    cur_rms = torch.sqrt(delta.square().mean().clamp_min(1e-12))
    scaled = (delta / cur_rms) * float(std)
    # Re-center numerically to machine zero-sum across k
    scaled = scaled - scaled.mean(dim=0, keepdim=True)
    return (1.0 + scaled).to(dtype=torch.float32)


class F5TrueTabMMiniPlusHead(nn.Module):
    """`F5-B3`: True `TabM-mini+` (`K in {4,8,16}`) with FP64 RMSNorm & Bessel `1/(K-1)` variance.

    Fixes ALL Wave 3C `F5TabMK8` structural defects (`#792`, `#810`, `#824 §5.5`):
      - Zero-sum QR `r1` (`std=0.50`, breaking `cos > 0.99` collapse while keeping `mean_k=1.0`),
      - Explicit `s1, r2, s2` output/input rank-1 adapters + per-member `b1, b2`,
      - Independent per-member readout `w2 [K, O, H]` (Gorishniy ICLR 2025 `TabM-mini` law!),
      - Member-diverse linear skip `r_skip [K, D_in]` feeding shared `res_linear` (`0` `[N,K,D]`!),
      - IEEE-754 FP64 RMSNorm denominator + exact FP64 unbiased Bessel `1/(K-1)` epistemic variance,
      - Exact anchored leaf names (`.r1`, `.r2`, `.s1`, `.s2`, `.b1`, `.b2`, `.r_skip`) for zero-WD
        `AdamW` exemption with `0` collision against `layer1` / `depth_bias_proj` / `w_gate`!
    """

    def __init__(self, config: F5TrueTabMConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5TrueTabMConfig()
        self.in_dim = int(self.config.in_dim)
        self.k_members = int(self.config.tabm_k)
        self.h_dim = int(self.config.tabm_hidden_dim)
        self.n_horizons = int(self.config.n_horizons)

        if self.config.enabled:
            # Layer 0 input norm (FP64 denom!)
            self.rms_weight: nn.Parameter | None = nn.Parameter(
                torch.ones((self.in_dim,), dtype=torch.float32)
            )

            # Layer 1: Shared `w1 [H, D_in]` + anchored rank-1 adapters `r1, s1, b1`
            self.r1: nn.Parameter | None = nn.Parameter(
                _init_zero_sum_qr_adapters(
                    self.k_members,
                    self.in_dim,
                    float(self.config.r1_init_std),
                    seed=3001 + self.in_dim,
                )
            )
            self.w1: nn.Parameter | None = nn.Parameter(
                torch.empty((self.h_dim, self.in_dim), dtype=torch.float32)
            )
            self.s1: nn.Parameter | None = nn.Parameter(
                torch.ones((self.k_members, self.h_dim), dtype=torch.float32)
            )
            self.b1: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.k_members, self.h_dim), dtype=torch.float32)
            )

            # Layer 2: Independent per-member readout `w2 [K, O, H]` + anchored `r2, s2, b2`
            self.r2: nn.Parameter | None = nn.Parameter(
                torch.ones((self.k_members, self.h_dim), dtype=torch.float32)
            )
            self.w2: nn.Parameter | None = nn.Parameter(
                torch.empty((self.k_members, self.n_horizons, self.h_dim), dtype=torch.float32)
            )
            self.s2: nn.Parameter | None = nn.Parameter(
                torch.ones((self.k_members, self.n_horizons), dtype=torch.float32)
            )
            self.b2: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.k_members, self.n_horizons), dtype=torch.float32)
            )

            # Member-diverse linear skip (`r_skip` modulates shared `res_linear` WITHOUT `[N,K,D]`!)
            self.r_skip: nn.Parameter | None = nn.Parameter(
                _init_zero_sum_qr_adapters(
                    self.k_members,
                    self.in_dim,
                    float(self.config.r_skip_init_std),
                    seed=7009 + self.in_dim,
                )
            )
            self.res_linear: StrictFP32Linear | None = StrictFP32Linear(
                self.in_dim,
                self.n_horizons,
                bias=True,
                zero_init=False,
                init_scale=float(self.config.skip_weight_init_scale),
            )

            bound1 = 1.0 / math.sqrt(float(max(1, self.in_dim)))
            bound2 = 1.0 / math.sqrt(float(max(1, self.h_dim)))
            nn.init.uniform_(self.w1, -bound1, bound1)
            nn.init.uniform_(self.w2, -bound2, bound2)
        else:
            # Strict 0-param, 0-buffer, 0-RNG OFF contract (`#920 W3D-F5-NEON-P0-04`)
            self.rms_weight = None
            self.r1 = None
            self.w1 = None
            self.s1 = None
            self.b1 = None
            self.r2 = None
            self.w2 = None
            self.s2 = None
            self.b2 = None
            self.r_skip = None
            self.res_linear = None

    def forward(
        self,
        x_a: Tensor,
        *,
        fallback_mu: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run factored `TabM-mini+` forward (`0-ULP` OFF pass-through when `not enabled`)."""
        _reject_low_precision_dtype(x_a, "F5TrueTabMMiniPlusHead.x_a")
        if fallback_mu is not None:
            _reject_low_precision_dtype(fallback_mu, "F5TrueTabMMiniPlusHead.fallback_mu")
        if valid_mask is not None:
            _require_bool_mask(
                valid_mask,
                "F5TrueTabMMiniPlusHead.valid_mask",
                expected_ndim=1,
                expected_rows=int(x_a.shape[0]),
            )
        if not self.config.enabled:
            if fallback_mu is not None:
                z = torch.zeros_like(fallback_mu)
                return {
                    "mu_a": fallback_mu,
                    "members": fallback_mu.unsqueeze(1),
                    "epistemic_var": z,
                    "epistemic_std": z,
                    "dir_consensus": torch.ones_like(fallback_mu),
                }
            z_out = torch.zeros(
                (int(x_a.shape[0]), self.n_horizons), device=x_a.device, dtype=x_a.dtype
            )
            return {
                "mu_a": z_out,
                "members": z_out.unsqueeze(1),
                "epistemic_var": z_out,
                "epistemic_std": z_out,
                "dir_consensus": torch.ones_like(z_out),
            }

        dev = x_a.device
        n_a = int(x_a.shape[0])
        if n_a == 0:
            z_mu = torch.zeros((0, self.n_horizons), device=dev, dtype=torch.float32)
            z_m = torch.zeros((0, self.k_members, self.n_horizons), device=dev, dtype=torch.float32)
            return {
                "mu_a": z_mu,
                "members": z_m,
                "epistemic_var": z_mu,
                "epistemic_std": z_mu,
                "dir_consensus": z_mu,
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x32 = x_a.to(dtype=torch.float32)
            x32 = torch.where(torch.isfinite(x32), x32, torch.zeros_like(x32))
            if int(x32.shape[1]) != self.in_dim:
                raise ValueError(
                    f"F5TrueTabMMiniPlusHead expected in_dim={self.in_dim}; got {int(x32.shape[1])}"
                )

            if (
                self.rms_weight is None
                or self.w1 is None
                or self.r1 is None
                or self.s1 is None
                or self.b1 is None
                or self.r2 is None
                or self.w2 is None
                or self.s2 is None
                or self.b2 is None
                or self.r_skip is None
                or self.res_linear is None
            ):
                raise RuntimeError("F5TrueTabMMiniPlusHead parameters missing while enabled=True")
            xn = _fp64_rmsnorm(x32, self.rms_weight, eps=float(self.config.eps))

            # Factored Layer 1: zero `[N, K, D_in]` expansion!
            w1_k = self.w1.unsqueeze(0) * self.r1.unsqueeze(1)  # [K, H, D_in]
            pre1 = torch.einsum("nd,khd->nkh", xn, w1_k)
            h1 = F.silu(pre1 * self.s1.unsqueeze(0) + self.b1.unsqueeze(0))  # [N, K, H]

            # Factored Layer 2: independent per-member `w2 [K, O, H]` + `r2, s2, b2`
            h1_r2 = h1 * self.r2.unsqueeze(0)
            out_mlp = torch.einsum("nkh,koh->nko", h1_r2, self.w2) * self.s2.unsqueeze(
                0
            ) + self.b2.unsqueeze(0)

            # Member-diverse linear skip: zero `[N, K, D_in]` expansion!
            w_skip_k = self.res_linear.weight.unsqueeze(0) * self.r_skip.unsqueeze(1)  # [K, O, D]
            out_skip = torch.einsum("nd,kod->nko", xn, w_skip_k)
            if self.res_linear.bias is not None:
                out_skip = out_skip + self.res_linear.bias.view(1, 1, self.n_horizons)

            members = out_mlp + out_skip  # [N, K, O]

            # Exact IEEE-754 FP64 ensemble mean & Bessel-unbiased `1/(K-1)` epistemic variance!
            m64 = members.to(dtype=torch.float64)
            mu64 = m64.mean(dim=1)  # [N, O]
            var64 = (m64 - mu64.unsqueeze(1)).square().sum(dim=1) / float(self.k_members - 1)
            std64 = torch.sqrt(var64.clamp_min(0.0) + 1e-12)
            dir_cons = torch.sign(members.detach()).mean(dim=1).abs()

            mu_out = mu64.to(dtype=torch.float32)
            var_out = var64.to(dtype=torch.float32)
            std_out = std64.to(dtype=torch.float32)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev)
                vm2 = vm.unsqueeze(-1)
                vm3 = vm.view(n_a, 1, 1)
                if fallback_mu is not None:
                    mu_fb = fallback_mu.to(device=dev, dtype=torch.float32)
                    if mu_fb.ndim == 1 and self.n_horizons == 1 and int(mu_fb.shape[0]) == n_a:
                        mu_fb = mu_fb.unsqueeze(-1)
                    if mu_fb.shape != mu_out.shape:
                        raise ValueError(
                            f"fallback_mu shape {tuple(mu_fb.shape)} != expected "
                            f"{tuple(mu_out.shape)}"
                        )
                else:
                    mu_fb = torch.zeros_like(mu_out)
                mu_out = torch.where(vm2, mu_out, mu_fb)
                members = torch.where(vm3, members, mu_fb.unsqueeze(1).expand_as(members))
                var_out = torch.where(vm2, var_out, torch.zeros_like(var_out))
                std_out = torch.where(vm2, std_out, torch.zeros_like(std_out))
                dir_cons = torch.where(vm2, dir_cons, torch.ones_like(dir_cons))

            return {
                "mu_a": mu_out,
                "members": members,
                "epistemic_var": var_out,
                "epistemic_std": std_out,
                "dir_consensus": dir_cons,
            }

    def compute_proper_member_loss(
        self,
        members: Tensor,
        targets: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        """Strictly proper `0.85 * mean_k MSE(m_k, y) + 0.15 * MSE(mean_k m_k, y)` loss.

        HARD VETO (`#810`): Strictly ZERO ex-post `w(|Y|)` deadzone reweighting — preserves exact
        properness for conditional expectation `E[Y | F_t]`.
        """
        _reject_low_precision_dtype(members, "compute_proper_member_loss.members")
        _reject_low_precision_dtype(targets, "compute_proper_member_loss.targets")
        if sample_weights is not None:
            _reject_low_precision_dtype(sample_weights, "compute_proper_member_loss.sample_weights")
        dev = members.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if members.ndim != 3:
                raise ValueError(f"members must be 3D [N, K, O]; got shape {tuple(members.shape)}")
            m64 = members.to(dtype=torch.float64)  # [N, K, O]
            y64 = targets.to(device=dev, dtype=torch.float64)
            if y64.ndim == 1:
                y64 = y64.unsqueeze(-1)
            if y64.shape != (m64.shape[0], m64.shape[2]):
                raise ValueError(
                    f"targets shape {tuple(y64.shape)} != expected {(m64.shape[0], m64.shape[2])}"
                )
            ok = torch.isfinite(y64) & torch.isfinite(m64).all(dim=1)
            if valid_mask is not None:
                vm = _require_bool_mask(
                    valid_mask,
                    "compute_proper_member_loss.valid_mask",
                    expected_ndim=(1, 2),
                    expected_rows=int(m64.shape[0]),
                ).to(device=dev)
                if vm.ndim == 1:
                    vm = vm.unsqueeze(-1)
                elif int(vm.shape[1]) not in (1, int(m64.shape[2])):
                    raise ValueError(
                        f"valid_mask shape {tuple(vm.shape)} incompatible with "
                        f"targets {(m64.shape[0], m64.shape[2])}"
                    )
                ok = ok & vm
            w = ok.to(dtype=torch.float64)
            if sample_weights is not None:
                # `G4`: Strictly validate shape BEFORE arithmetic (kills `[N,1,1] -> [N,N,H]`!)
                n_m, n_o = int(m64.shape[0]), int(m64.shape[2])
                if sample_weights.ndim not in (1, 2) or int(sample_weights.shape[0]) != n_m:
                    raise ValueError(
                        f"INVALID_SAMPLE_WEIGHTS_SHAPE: expected ({n_m},), ({n_m}, 1), or "
                        f"({n_m}, {n_o}); got {tuple(sample_weights.shape)}"
                    )
                sw = sample_weights.to(device=dev, dtype=torch.float64)
                if sw.ndim == 1:
                    sw = sw.unsqueeze(-1)
                elif int(sw.shape[1]) not in (1, n_o):
                    raise ValueError(
                        f"INVALID_SAMPLE_WEIGHTS_SHAPE: expected ({n_m}, 1) or ({n_m}, {n_o}); "
                        f"got {tuple(sample_weights.shape)}"
                    )
                sw_s = torch.where(torch.isfinite(sw) & (sw > 0.0), sw, torch.zeros_like(sw))
                w = w * sw_s
            # `P1-2`: Exact scale-invariant positive effective denominator (never `clamp_min(1.0)`)!
            w_sum = w.sum()
            has_w = w_sum > 0.0
            denom = torch.where(has_w, w_sum, torch.ones_like(w_sum))
            y_s = torch.where(ok, y64, torch.zeros_like(y64))
            m_s = torch.where(ok.unsqueeze(1), m64, torch.zeros_like(m64))

            ind_sq = (m_s - y_s.unsqueeze(1)).square().mean(dim=1)  # [N, O]
            ens_sq = (m_s.mean(dim=1) - y_s).square()  # [N, O]
            loss_ind = torch.where(has_w, (ind_sq * w).sum() / denom, torch.zeros_like(w_sum))
            loss_ens = torch.where(has_w, (ens_sq * w).sum() / denom, torch.zeros_like(w_sum))
            loss = (
                float(self.config.individual_loss_weight) * loss_ind
                + float(self.config.ensemble_loss_weight) * loss_ens
            )
            return loss.to(dtype=members.dtype)


def classify_f5_wave3d_param_group(
    name: str,
    param: nn.Parameter,
    *,
    owner_module: nn.Module | None = None,
) -> Literal["muon_2d", "adamw_decay", "adamw_no_decay"]:
    """Exact anchored optimizer partitioner (`#810`, `#824`, `#864`) — ZERO bare substrings!

    Guarantees:
      - Exact leaf matches `.r1/.r2/.s1/.s2/.b1/.b2/.r_skip/.bias/.rms_weight/.feature_scale`
        -> `"adamw_no_decay"` (`use_muon=False, weight_decay=0.0`).
      - ZERO collision with `"layer1.weight"`, `"depth_bias_proj.weight"`, `"w_gate"`,
        `"gate_proj.weight"`, or `"tabm_head.w1"` (all route cleanly to `"muon_2d"`!).
      - 3D expert/head tensors (`w_gate [E,D_ff,D]`, `w2 [K,O,H]`), routers (`router_h`,
        `router_reg`), `g1_gate`, `landmarks`, `res_linear`, and `_SpectralLinear` / memory banks
        route cleanly to `"adamw_decay"` (`use_muon=False`).
    """
    parts = tuple(p.lower() for p in name.split(".") if p)
    leaf = parts[-1] if parts else ""
    parent_segments = set(parts[:-1])

    # 1. Exact 1D/scalar parameters, exact anchored zero-WD leaves, and norm modules
    if param.ndim < 2:
        return "adamw_no_decay"
    if leaf in _EXACT_ZERO_WD_LEAF_NAMES:
        return "adamw_no_decay"
    if owner_module is not None:
        mod_cls = type(owner_module).__name__.lower()
        if isinstance(owner_module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)) or (
            "rmsnorm" in mod_cls
        ):
            return "adamw_no_decay"
        if (
            "spectrallinear" in mod_cls
            or hasattr(owner_module, "weight_u")
            or isinstance(owner_module, nn.Embedding)
            or "router" in mod_cls
            or any(tok in mod_cls for tok in ("memory", "titans", "hrr"))
        ):
            return "adamw_decay"

    # 2. 3D tensors, single-row/col 2D readout weights (e.g. `n_horizons=1`), routers, gates,
    #    landmarks, spectral/memory modules -> 1x decayed AdamW (`wd > 0`, NEVER stripped to 0.0!)
    if param.ndim > 2 or min(int(s) for s in param.shape) <= 1:
        return "adamw_decay"
    if leaf in _EXACT_ADAMW_DECAY_LEAF_NAMES:
        return "adamw_decay"
    if parent_segments.intersection(_EXACT_ADAMW_DECAY_SEGMENTS):
        return "adamw_decay"

    # 3. Standard non-degenerate 2D hidden linear matrices -> 2D SF-Muon
    return "muon_2d"


def partition_f5_wave3d_optimizer_groups(
    model: nn.Module,
    *,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    muon_lr_scale: float = 3.0,
) -> list[dict[str, Any]]:
    """Build explicit 3-group `(muon_2d, adamw_decay, adamw_no_decay)` optimizer param groups."""
    if float(muon_lr_scale) <= 0.0:
        raise ValueError(f"muon_lr_scale must be > 0; got {muon_lr_scale}")
    param_to_mod: dict[int, nn.Module] = {}
    for mod in model.modules():
        for p_loc in mod.parameters(recurse=False):
            param_to_mod[id(p_loc)] = mod

    buckets: dict[str, list[nn.Parameter]] = {
        "muon_2d": [],
        "adamw_decay": [],
        "adamw_no_decay": [],
    }
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        cls = classify_f5_wave3d_param_group(name, p, owner_module=param_to_mod.get(id(p)))
        buckets[cls].append(p)

    groups: list[dict[str, Any]] = []
    if buckets["muon_2d"]:
        # AS6-08 invariant: `lr_muon * wd_muon == lr_adamw * wd_adamw`
        groups.append(
            {
                "name": "muon_2d",
                "params": buckets["muon_2d"],
                "lr": float(lr) * float(muon_lr_scale),
                "weight_decay": float(weight_decay) / float(muon_lr_scale),
                "use_muon": True,
                "muon_lr_scale": float(muon_lr_scale),
            }
        )
    if buckets["adamw_decay"]:
        groups.append(
            {
                "name": "adamw_decay",
                "params": buckets["adamw_decay"],
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "use_muon": False,
            }
        )
    if buckets["adamw_no_decay"]:
        groups.append(
            {
                "name": "adamw_no_decay",
                "params": buckets["adamw_no_decay"],
                "lr": float(lr),
                "weight_decay": 0.0,
                "use_muon": False,
            }
        )
    return groups


# ---------------------------------------------------------------------------
# Section 3: Piece 3 — `F5UnifiedSingleSigmoidMoE` (Single In-Loop MoE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5UnifiedMoEConfig:
    """Configuration for `F5UnifiedSingleSigmoidMoE` (replaces double-MoE: -425K / -44% FLOPs)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    regime_dim: int = 0
    num_routed_experts: int = 8
    top_k: int = 2
    d_ff_shared: int = 128
    d_ff_routed: int = 96
    chunk_size: int = 256
    n_loops: int = 2
    router_z_loss_weight: float = 1e-3
    bias_lr: float = 1e-3
    bias_deadzone: float = 0.02
    bias_clamp: float = 1.5
    residual_init_scale: float = 0.05
    eps: float = 1e-6
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f5_standalone_family(self.family)
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {self.hidden_dim}")
        if self.num_routed_experts < 2:
            raise ValueError(f"num_routed_experts must be >= 2; got {self.num_routed_experts}")
        if not (1 <= self.top_k <= self.num_routed_experts):
            raise ValueError(
                f"top_k={self.top_k} must lie in [1, num_routed_experts={self.num_routed_experts}]"
            )
        if self.d_ff_shared < 4 or self.d_ff_routed < 4:
            raise ValueError("d_ff_shared and d_ff_routed must be >= 4")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1; got {self.chunk_size}")
        if self.n_loops < 1:
            raise ValueError(f"n_loops must be >= 1; got {self.n_loops}")


class _F5UnifiedChunkedSwiGLUFn(torch.autograd.Function):
    """Deterministic, scatter-free, `chunk=256` sparse top-K SwiGLU MoE (`0` `atomicAdd`!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        w_gate: Tensor,
        w_val: Tensor,
        w_down: Tensor,
        top_idx: Tensor,
        top_w: Tensor,
        chunk_size: int,
    ) -> Tensor:
        n_a, d_h = int(x.shape[0]), int(x.shape[1])
        k_top = int(top_idx.shape[1])
        c_sz = max(1, int(chunk_size))
        out = torch.zeros((n_a, d_h), device=x.device, dtype=x.dtype)
        for start in range(0, n_a, c_sz):
            end = min(n_a, start + c_sz)
            xc = x[start:end]  # [C, D]
            idx_c = top_idx[start:end]  # [C, K]
            w_c = top_w[start:end]  # [C, K]
            acc = torch.zeros_like(xc)
            for slot in range(k_top):
                e_slot = idx_c[:, slot]  # [C]
                wg = w_gate[e_slot]  # [C, D_ff, D]
                wv = w_val[e_slot]  # [C, D_ff, D]
                wd = w_down[e_slot]  # [C, D, D_ff]
                g_pre = torch.bmm(wg, xc.unsqueeze(-1)).squeeze(-1)  # [C, D_ff]
                v_pre = torch.bmm(wv, xc.unsqueeze(-1)).squeeze(-1)  # [C, D_ff]
                mid = F.silu(g_pre) * v_pre  # [C, D_ff]
                y_slot = torch.bmm(wd, mid.unsqueeze(-1)).squeeze(-1)  # [C, D]
                acc = acc + w_c[:, slot : slot + 1] * y_slot
            out[start:end] = acc
        ctx.save_for_backward(x, w_gate, w_val, w_down, top_idx, top_w)
        ctx.chunk_size = c_sz
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, None, Tensor, None]:
        x, w_gate, w_val, w_down, top_idx, top_w = ctx.saved_tensors
        c_sz = int(ctx.chunk_size)
        n_a = int(x.shape[0])
        k_top = int(top_idx.shape[1])
        n_exp = int(w_gate.shape[0])

        grad_x = torch.zeros_like(x)
        grad_w_gate = torch.zeros_like(w_gate)
        grad_w_val = torch.zeros_like(w_val)
        grad_w_down = torch.zeros_like(w_down)
        grad_top_w = torch.zeros_like(top_w)

        for start in range(0, n_a, c_sz):
            end = min(n_a, start + c_sz)
            xc = x[start:end]  # [C, D]
            go_c = grad_out[start:end]  # [C, D]
            idx_c = top_idx[start:end]  # [C, K]
            w_c = top_w[start:end]  # [C, K]
            gx_c = torch.zeros_like(xc)

            for slot in range(k_top):
                e_slot = idx_c[:, slot]  # [C]
                ws = w_c[:, slot : slot + 1]  # [C, 1]
                wg = w_gate[e_slot]  # [C, D_ff, D]
                wv = w_val[e_slot]  # [C, D_ff, D]
                wd = w_down[e_slot]  # [C, D, D_ff]

                g_pre = torch.bmm(wg, xc.unsqueeze(-1)).squeeze(-1)
                v_pre = torch.bmm(wv, xc.unsqueeze(-1)).squeeze(-1)
                sig_g = torch.sigmoid(g_pre)
                silu_g = g_pre * sig_g
                dsilu_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                mid = silu_g * v_pre
                y_slot = torch.bmm(wd, mid.unsqueeze(-1)).squeeze(-1)

                # dL / d(top_w[:, slot])
                grad_top_w[start:end, slot] = (go_c * y_slot).sum(dim=-1)
                dy = go_c * ws  # [C, D]

                # dL / d(mid) = W_down^T @ dy
                dmid = torch.bmm(wd.transpose(1, 2), dy.unsqueeze(-1)).squeeze(-1)  # [C, D_ff]
                dg_pre = dmid * v_pre * dsilu_g
                dv_pre = dmid * silu_g

                # dL / d(x_c)
                gx_c = (
                    gx_c
                    + torch.bmm(wg.transpose(1, 2), dg_pre.unsqueeze(-1)).squeeze(-1)
                    + torch.bmm(wv.transpose(1, 2), dv_pre.unsqueeze(-1)).squeeze(-1)
                )

                # Deterministic scatter-free per-expert weight gradient reduction (`0` atomicAdd!)
                for exp_id in range(n_exp):
                    m_e = (e_slot == exp_id).to(dtype=xc.dtype).unsqueeze(-1)  # [C, 1]
                    dy_e = dy * m_e
                    dg_e = dg_pre * m_e
                    dv_e = dv_pre * m_e
                    grad_w_down[exp_id] = grad_w_down[exp_id] + torch.matmul(dy_e.T, mid)
                    grad_w_gate[exp_id] = grad_w_gate[exp_id] + torch.matmul(dg_e.T, xc)
                    grad_w_val[exp_id] = grad_w_val[exp_id] + torch.matmul(dv_e.T, xc)

            grad_x[start:end] = gx_c

        return grad_x, grad_w_gate, grad_w_val, grad_w_down, None, grad_top_w, None


class F5UnifiedSingleSigmoidMoE(nn.Module):
    """`F5-B4`: Single unified in-loop DeepSeek-V3 SigmoidMoE replacing double-MoE stacking.

    Key Guarantees (`#792`, `#810`, `#824 §5.5`, `#864`):
      - `1` shared SwiGLU expert (`d_ff=128`) + `E=8, top_k=2` fine-grained routed SwiGLU experts
        (`d_ff=96`) -> `344K` total params (`-425K` vs double-MoE), `320` active width (`-44%` FFN
        FLOPs vs legacy L4c), `~36 MiB` chunked peak gather scratch at `N=15,000` (`chunk=256`,
        `3 x 12 MiB` vs `43.95 MiB` dense `[15000, 8, 96]` FP32 = `1.221x` smaller).
      - Regime-aware normed unbiased `sigmoid` routing (`RMSNorm(h) + RMSNorm(regime_ctx)`) +
        ST-MoE router z-loss + `Peri-LN` post-norm + `CompleteP` `1/L` residual scaling.
      - **ZERO `_balance_bias` mutation inside `forward()` or `eval()`!** `_balance_bias` is
        updated STRICTLY inside `post_step_maintenance()` after `optimizer.step()`.
    """

    def __init__(self, config: F5UnifiedMoEConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5UnifiedMoEConfig()
        d_h = int(self.config.hidden_dim)
        d_reg = int(self.config.regime_dim)
        n_e = int(self.config.num_routed_experts)
        d_sh = int(self.config.d_ff_shared)
        d_rt = int(self.config.d_ff_routed)

        if self.config.enabled:
            self.in_rms_weight: nn.Parameter | None = nn.Parameter(
                torch.ones((d_h,), dtype=torch.float32)
            )
            # Peri-LN post-norm initialized to `residual_init_scale` so RMSNorm never erases small
            # residual init back up to std=1.0 while strictly bounding crash-regime variance!
            self.post_rms_weight: nn.Parameter | None = nn.Parameter(
                torch.full((d_h,), float(self.config.residual_init_scale), dtype=torch.float32)
            )
            self.router_h: StrictFP32Linear | None = StrictFP32Linear(d_h, n_e, bias=False)
            if d_reg > 0:
                self.reg_rms_weight: nn.Parameter | None = nn.Parameter(
                    torch.ones((d_reg,), dtype=torch.float32)
                )
                self.router_reg: StrictFP32Linear | None = StrictFP32Linear(d_reg, n_e, bias=False)
            else:
                self.reg_rms_weight = None
                self.router_reg = None

            # Always-on shared SwiGLU expert (universal cross-sectional factors)
            self.shared_gate: StrictFP32Linear | None = StrictFP32Linear(d_h, d_sh, bias=False)
            self.shared_val: StrictFP32Linear | None = StrictFP32Linear(d_h, d_sh, bias=False)
            self.shared_down: StrictFP32Linear | None = StrictFP32Linear(
                d_sh, d_h, bias=False, init_scale=1.0
            )

            # Fine-grained routed SwiGLU experts (`[E, d_ff_routed, D]` & `[E, D, d_ff_routed]`)
            self.w_gate: nn.Parameter | None = nn.Parameter(
                torch.empty((n_e, d_rt, d_h), dtype=torch.float32)
            )
            self.w_val: nn.Parameter | None = nn.Parameter(
                torch.empty((n_e, d_rt, d_h), dtype=torch.float32)
            )
            self.w_down: nn.Parameter | None = nn.Parameter(
                torch.empty((n_e, d_h, d_rt), dtype=torch.float32)
            )
            b_in = 1.0 / math.sqrt(float(max(1, d_h)))
            b_out = 1.0 / math.sqrt(float(max(1, d_rt * int(self.config.top_k))))
            nn.init.uniform_(self.w_gate, -b_in, b_in)
            nn.init.uniform_(self.w_val, -b_in, b_in)
            nn.init.uniform_(self.w_down, -b_out, b_out)

            # `G3`: Per-FM-8 partition DeepSeek-V3 balance bias `[B_act, E]` (`0-ULP` isolation!).
            self.active_codes: tuple[int, ...] = validate_active_fm8_codes(
                self.config.active_fm8_codes
            )
            self.n_active_buckets: int = len(self.active_codes)
            a_lut, l_lut = _build_fm8_lut(self.active_codes, torch.device("cpu"))
            self.register_buffer("_active_fm8_lut", a_lut, persistent=False)
            self.register_buffer("_legal_fm8_lut", l_lut, persistent=False)
            self.register_buffer(
                "_balance_bias", torch.zeros((self.n_active_buckets, n_e), dtype=torch.float64)
            )
            self.register_buffer(
                "_pending_load_sum",
                torch.zeros((self.n_active_buckets, n_e), dtype=torch.float64),
                persistent=False,
            )
            self.register_buffer(
                "_pending_load_steps",
                torch.zeros((self.n_active_buckets,), dtype=torch.float64),
                persistent=False,
            )
        else:
            # Strict 0-param, 0-buffer, 0-RNG OFF contract (`#920 W3D-F5-NEON-P0-04`)
            self.active_codes = validate_active_fm8_codes(self.config.active_fm8_codes)
            self.n_active_buckets = len(self.active_codes)
            self.in_rms_weight = None
            self.post_rms_weight = None
            self.router_h = None
            self.reg_rms_weight = None
            self.router_reg = None
            self.shared_gate = None
            self.shared_val = None
            self.shared_down = None
            self.w_gate = None
            self.w_val = None
            self.w_down = None

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # Preserve IEEE-754 FP64 precision on balance-bias & load-accumulator buffers across `.to()`
        if not self.config.enabled or not hasattr(self, "_balance_bias"):
            return super()._apply(fn, recurse=recurse)
        orig_bb = self._balance_bias
        orig_ls = self._pending_load_sum
        orig_st = self._pending_load_steps
        out = super()._apply(fn, recurse=recurse)
        if self._balance_bias.dtype != torch.float64:
            self._balance_bias = orig_bb.to(device=self._balance_bias.device, dtype=torch.float64)
        if self._pending_load_sum.dtype != torch.float64:
            self._pending_load_sum = orig_ls.to(
                device=self._pending_load_sum.device, dtype=torch.float64
            )
        if self._pending_load_steps.dtype != torch.float64:
            self._pending_load_steps = orig_st.to(
                device=self._pending_load_steps.device, dtype=torch.float64
            )
        return out

    def reset_balance_state(self) -> None:
        if not self.config.enabled or not hasattr(self, "_balance_bias"):
            return
        self._balance_bias.zero_()
        self._pending_load_sum.zero_()
        self._pending_load_steps.zero_()

    @property
    def router_balance_bias(self) -> Tensor:
        """Read-only detached `[E]` compatibility view for canonical `MarsTitanF5ApexAgentic`.

        `P0-F5-03` / `#1053`: Never aliases live per-FM-8 `_balance_bias [B_act, E]` so legacy
        in-forward `router_balance_bias.copy_(...)` calls cannot reintroduce a global bias or
        mutate persistent buffers mid-forward; real per-FM-8 updates occur strictly inside
        `post_step_maintenance()`.
        """
        if not self.config.enabled or not hasattr(self, "_balance_bias"):
            return torch.zeros((int(self.config.num_routed_experts),), dtype=torch.float32)
        return self._balance_bias[0].detach().to(dtype=torch.float32).clone()

    @torch.no_grad()
    def update_balance_bias(self, _observed_load: Tensor | None = None) -> None:
        """No-op compatibility hook for canonical `MarsTitanF5ApexAgentic:2827` (`P0-F5-03`).

        Preserves strict `0` in-forward `_balance_bias` mutation and `0-ULP` FM-8 isolation;
        per-partition balance updates execute strictly in `post_step_maintenance()`.
        """
        return None

    @torch.no_grad()
    def post_step_maintenance(
        self,
        observed_load: Tensor | None = None,
        *,
        bucket_valid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Strictly post-`optimizer.step()` per-FM-8 balance-bias update (`G3`: frozen in eval!)."""
        if (not self.config.enabled) or (not self.training) or (not hasattr(self, "_balance_bias")):
            return {}
        dev = self._balance_bias.device
        n_e = int(self.config.num_routed_experts)
        b_act = int(self.n_active_buckets)
        target = float(self.config.top_k) / float(n_e)
        if observed_load is not None:
            _reject_low_precision_dtype(observed_load, "post_step_maintenance.observed_load")
            obs = observed_load.detach().to(device=dev, dtype=torch.float64)
            if obs.ndim == 1:
                if b_act > 1:
                    raise ValueError(
                        "AMBIGUOUS_GLOBAL_OBSERVED_LOAD: 1D observed_load [E] is forbidden when "
                        f"B_act={b_act} > 1 (causes cross-FM-8 contamination); pass per-partition "
                        f"({b_act}, {n_e}) or call post_step_maintenance() without observed_load."
                    )
                if int(obs.shape[0]) != n_e:
                    raise ValueError(
                        f"observed_load must have shape ({n_e},); got {tuple(obs.shape)}"
                    )
                load64 = obs.unsqueeze(0)  # [1, E]
            elif obs.shape == (b_act, n_e):
                load64 = obs
            else:
                raise ValueError(
                    f"observed_load must have shape ({b_act}, {n_e})"
                    + (f" or ({n_e},)" if b_act == 1 else "")
                    + f"; got {tuple(obs.shape)}"
                )
            # `G3`: Require BOTH finiteness AND effective non-zero bucket presence (empty all-zero
            # buckets MUST NEVER mutate!).
            has_row = torch.isfinite(load64).all(dim=-1) & (load64.sum(dim=-1) > 1e-12)
            if bucket_valid is not None:
                bv = _require_bool_mask(
                    bucket_valid,
                    "post_step_maintenance.bucket_valid",
                    expected_ndim=1,
                    expected_rows=b_act,
                ).to(device=dev)
                has_row = has_row & bv
        else:
            steps = self._pending_load_steps  # [B_act]
            has_row = steps > 0.5  # [B_act]
            load64 = self._pending_load_sum / steps.clamp_min(1.0).unsqueeze(-1)  # [B_act, E]
        load_safe = torch.where(torch.isfinite(load64), load64, torch.full_like(load64, target))
        diff = target - load_safe
        dz = float(self.config.bias_deadzone)
        has_2d = has_row.unsqueeze(-1)
        step = torch.where(
            has_2d & (diff.abs() > dz),
            float(self.config.bias_lr) * torch.sign(diff),
            torch.zeros_like(diff),
        )
        c_lim = float(self.config.bias_clamp)
        cand = (self._balance_bias + step).clamp(-c_lim, c_lim)
        # Preserve empty/absent partitions verbatim (`0-ULP` cross-partition isolation!).
        self._balance_bias.copy_(torch.where(has_2d, cand, self._balance_bias))
        self._pending_load_sum.zero_()
        self._pending_load_steps.zero_()
        return {
            "balance_bias": self._balance_bias.detach().clone(),
            "mean_expert_load": load_safe.detach().clone(),
        }

    def forward(
        self,
        h: Tensor,
        *,
        regime_ctx: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        record_load_for_maintenance: bool = True,
        residual: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Run unified single in-loop SigmoidMoE (`G3` per-FM-8 bias, `P0-F5-02` `residual`)."""
        _reject_low_precision_dtype(h, "F5UnifiedSingleSigmoidMoE.h")
        if h.ndim != 2 or int(h.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"F5UnifiedSingleSigmoidMoE expected h [N, {int(self.config.hidden_dim)}]; "
                f"got {tuple(h.shape)}"
            )
        if regime_ctx is not None:
            _reject_low_precision_dtype(regime_ctx, "F5UnifiedSingleSigmoidMoE.regime_ctx")
        dev = h.device
        n_e = int(self.config.num_routed_experts)
        b_act = int(self.n_active_buckets)
        if not self.config.enabled:
            z0 = torch.zeros((), device=dev, dtype=h.dtype)
            out_off = h if residual else torch.zeros_like(h)
            return out_off, {
                "router_z_loss": z0,
                "expert_load": torch.zeros((n_e,), device=dev, dtype=torch.float64),
                "expert_load_fm8": torch.zeros((b_act, n_e), device=dev, dtype=torch.float64),
                "load_max_min_ratio": torch.ones((), device=dev, dtype=h.dtype),
            }

        n_a = int(h.shape[0])
        if n_a == 0:
            z0 = torch.zeros((), device=dev, dtype=h.dtype)
            out_e = h if residual else torch.zeros_like(h)
            return out_e, {
                "router_z_loss": z0,
                "expert_load": torch.zeros((n_e,), device=dev, dtype=torch.float64),
                "expert_load_fm8": torch.zeros((b_act, n_e), device=dev, dtype=torch.float64),
                "load_max_min_ratio": torch.ones((), device=dev, dtype=h.dtype),
            }

        if (
            self.in_rms_weight is None
            or self.post_rms_weight is None
            or self.router_h is None
            or self.shared_gate is None
            or self.shared_val is None
            or self.shared_down is None
            or self.w_gate is None
            or self.w_val is None
            or self.w_down is None
        ):
            raise RuntimeError("F5UnifiedSingleSigmoidMoE parameters missing while enabled=True")

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h32 = h.to(dtype=torch.float32)
            row_finite = torch.isfinite(h32).all(dim=-1)
            row_ok = row_finite
            if valid_mask is not None:
                vm = _require_bool_mask(
                    valid_mask,
                    "F5UnifiedSingleSigmoidMoE.valid_mask",
                    expected_ndim=1,
                    expected_rows=n_a,
                ).to(device=dev)
                row_ok = row_ok & vm
            if fm8_partition_ids is not None:
                compact_id, is_active = _validate_and_map_fm8_ids(
                    fm8_partition_ids,
                    n_a,
                    active_lut=self._active_fm8_lut,
                    legal_lut=self._legal_fm8_lut,
                    unknown_fm8_policy=self.config.unknown_fm8_policy,
                )
                row_ok = row_ok & is_active
            else:
                compact_id = torch.zeros((n_a,), device=dev, dtype=torch.int64)

            h_safe = torch.where(row_ok.unsqueeze(-1), h32, torch.zeros_like(h32))
            # Double-where finite preserve: 0-ULP passthrough for finite inactive rows, 0 for NaN!
            h_fin_elem = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
            h_preserve = torch.where(row_finite.unsqueeze(-1), h_fin_elem, torch.zeros_like(h))
            h_norm = _fp64_rmsnorm(h_safe, self.in_rms_weight, eps=float(self.config.eps))

            # Normed regime-aware routing logits
            logits = self.router_h(h_norm)
            if (
                self.router_reg is not None
                and self.reg_rms_weight is not None
                and regime_ctx is not None
            ):
                _reject_low_precision_dtype(regime_ctx, "F5UnifiedSingleSigmoidMoE.regime_ctx")
                d_reg = int(self.config.regime_dim)
                if regime_ctx.ndim == 1 and int(regime_ctx.shape[0]) == d_reg:
                    r32 = (
                        regime_ctx.to(device=dev, dtype=torch.float32).unsqueeze(0).expand(n_a, -1)
                    )
                elif (
                    regime_ctx.ndim == 2
                    and int(regime_ctx.shape[1]) == d_reg
                    and int(regime_ctx.shape[0]) in (1, n_a)
                ):
                    r32 = regime_ctx.to(device=dev, dtype=torch.float32)
                    if int(r32.shape[0]) == 1 and n_a > 1:
                        r32 = r32.expand(n_a, -1)
                else:
                    raise ValueError(
                        f"INVALID_REGIME_CTX_SHAPE: expected ({d_reg},), (1, {d_reg}), or "
                        f"({n_a}, {d_reg}); got {tuple(regime_ctx.shape)}"
                    )
                r32 = torch.where(
                    row_ok.unsqueeze(-1) & torch.isfinite(r32), r32, torch.zeros_like(r32)
                )
                r_norm = _fp64_rmsnorm(r32, self.reg_rms_weight, eps=float(self.config.eps))
                logits = logits + self.router_reg(r_norm)

            logits_c = logits.clamp(-12.0, 12.0)
            aff = torch.sigmoid(logits_c)  # Unbiased DeepSeek-V3 sigmoid affinity [N, E]
            # `G3`: Per-FM-8 partition balance bias lookup (`[N, E]`, `0` syncs, `0-ULP` isolated!)
            bias_row = self._balance_bias.detach().to(device=dev, dtype=torch.float32)[compact_id]
            sel_scores = aff + bias_row
            top_k = int(self.config.top_k)
            _, top_idx = torch.topk(sel_scores, k=top_k, dim=-1)  # [N, K]
            top_aff = torch.gather(aff, dim=-1, index=top_idx)
            top_w = top_aff / top_aff.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            # ST-MoE router z-loss (FP64 reduction, masked over valid rows; exact 0.0 when none ok)
            lse64 = torch.logsumexp(logits_c.to(dtype=torch.float64), dim=-1)
            ok_f64 = row_ok.to(dtype=torch.float64)
            n_ok64 = ok_f64.sum().clamp_min(1.0)
            z_loss = (
                float(self.config.router_z_loss_weight) * ((lse64.square() * ok_f64).sum() / n_ok64)
            ).to(dtype=h.dtype)

            # Record detached per-FM-8 expert load strictly in `train()` (`_balance_bias` untouched)
            with torch.no_grad():
                one_hot = F.one_hot(top_idx, num_classes=n_e).to(dtype=torch.float64).sum(dim=1)
                load64 = (one_hot * ok_f64.unsqueeze(-1)).sum(dim=0) / n_ok64  # [E]
                load_fm8 = torch.zeros((b_act, n_e), device=dev, dtype=torch.float64)
                for b_idx in range(b_act):
                    m_b = (
                        row_ok & (compact_id == b_idx)
                        if fm8_partition_ids is not None
                        else (row_ok if b_idx == 0 else torch.zeros_like(row_ok))
                    )
                    ok_b = m_b.to(dtype=torch.float64)
                    cnt_b = ok_b.sum()
                    has_b = cnt_b > 0.5
                    lb = (one_hot * ok_b.unsqueeze(-1)).sum(dim=0) / cnt_b.clamp_min(1.0)
                    lb_clean = torch.where(has_b, lb, torch.zeros_like(lb))
                    load_fm8[b_idx] = lb_clean
                    if self.training and record_load_for_maintenance:
                        self._pending_load_sum[b_idx].add_(lb_clean)
                        self._pending_load_steps[b_idx].add_(has_b.to(dtype=torch.float64))
                load_ratio = (load64.amax() / load64.amin().clamp_min(1e-6)).to(dtype=h.dtype)

            # Always-on shared SwiGLU expert + chunked scatter-free routed SwiGLU experts
            shared_mid = F.silu(self.shared_gate(h_norm)) * self.shared_val(h_norm)
            shared_out = self.shared_down(shared_mid)
            routed_out = _F5UnifiedChunkedSwiGLUFn.apply(
                h_norm,
                self.w_gate,
                self.w_val,
                self.w_down,
                top_idx,
                top_w,
                int(self.config.chunk_size),
            )
            if not isinstance(routed_out, Tensor):
                raise RuntimeError("_F5UnifiedChunkedSwiGLUFn returned non-Tensor")

            # Peri-LN post-norm + CompleteP `1 / L` scaling (`P0-F5-02`: separate delta vs residual)
            delta = _fp64_rmsnorm(
                shared_out + routed_out, self.post_rms_weight, eps=float(self.config.eps)
            )
            depth_scale = 1.0 / float(self.config.n_loops)
            scaled_delta = (depth_scale * delta).to(dtype=h.dtype)
            if residual:
                out = (h_safe + depth_scale * delta).to(dtype=h.dtype)
                out = torch.where(row_ok.unsqueeze(-1), out, h_preserve)
            else:
                out = torch.where(
                    row_ok.unsqueeze(-1), scaled_delta, torch.zeros_like(scaled_delta)
                )
            return out, {
                "router_z_loss": z_loss,
                "expert_load": load64,
                "expert_load_fm8": load_fm8,
                "load_max_min_ratio": load_ratio,
            }


_F5_ADAPTER_SCOPES: contextvars.ContextVar[dict[int, dict[str, Any]] | None] = (
    contextvars.ContextVar("_F5_ADAPTER_SCOPES", default=None)
)


class F5TrunkFFNAdapter(nn.Module):
    """Unified `nn.Module` adapter for BOTH `model.moe_trunk` and `model.core.trunk_ffn`.

    Closes `P0-F5-02` (`residual=False` matching canonical `mars_titan_f5_apex_agentic.py:615,621`)
    and `P0-F5-03` (implements canonical `step_scope(...)` protocol so `router_z_loss`,
    `load_ratios`, and `expert_loads` flow cleanly from the single unified MoE owner!).
    """

    def __init__(
        self,
        unified_moe: F5UnifiedSingleSigmoidMoE,
        *,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.moe = unified_moe
        self.residual = bool(residual)
        self.last_diagnostics: dict[str, Tensor] = {}
        self._batch_ctx: dict[str, Any] | None = None
        self._ctx_box: list[tuple[Any, Any, Any]] = []
        self._z_losses: list[Tensor] = []
        self._load_ratios: list[Tensor] = []

    @contextlib.contextmanager
    def step_scope(
        self,
        context: Tensor | None = None,
        exposures: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        *,
        update_buffers: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Canonical `_F5MoETrunkWrapper.step_scope` protocol (`ContextVar`-scoped, zero pin!)."""
        scope: dict[str, Any] = {
            "ctx": (context, exposures, rmt_loadings),
            "z_losses": [],
            "load_ratios": [],
            "expert_loads": [],
            "update_buffers": bool(update_buffers),
        }
        prev = _F5_ADAPTER_SCOPES.get()
        nxt = {} if prev is None else dict(prev)
        nxt[id(self)] = scope
        token = _F5_ADAPTER_SCOPES.set(nxt)
        try:
            yield scope
        finally:
            _F5_ADAPTER_SCOPES.reset(token)
            scope["ctx"] = None

    def set_step_context(
        self,
        context: Tensor | None,
        exposures: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
    ) -> None:
        self._ctx_box.clear()
        self._ctx_box.append((context, exposures, rmt_loadings))
        self._z_losses.clear()
        self._load_ratios.clear()

    def pop_diagnostics(self) -> tuple[list[Tensor], list[Tensor]]:
        zl = list(self._z_losses)
        lr = list(self._load_ratios)
        self._ctx_box.clear()
        self._z_losses.clear()
        self._load_ratios.clear()
        return zl, lr

    def post_step_maintenance(
        self,
        observed_load: Tensor | None = None,
        *,
        bucket_valid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        return self.moe.post_step_maintenance(
            observed_load=observed_load, bucket_valid=bucket_valid
        )

    def forward(self, h: Tensor, **kwargs: Any) -> Tensor:
        smap = _F5_ADAPTER_SCOPES.get()
        scope = smap.get(id(self)) if smap is not None else None
        call_kw = dict(kwargs)
        call_kw.setdefault("residual", self.residual)
        bucket_active_mask: Tensor | None = None
        if self._batch_ctx is not None:
            raw_am = self._batch_ctx.get("active_mask")
            if (
                isinstance(raw_am, Tensor)
                and raw_am.ndim == 1
                and int(raw_am.shape[0]) == int(h.shape[0])
            ):
                bucket_active_mask = raw_am.to(device=h.device, dtype=torch.bool)
            b = self._batch_ctx.get("batch")
            if isinstance(b, Mapping):
                if "fm8_partition_ids" not in call_kw:
                    fm8 = b.get("fm8_partition_ids", b.get("fm8_partition_id"))
                    if isinstance(fm8, Tensor):
                        call_kw["fm8_partition_ids"] = fm8
                if "valid_mask" not in call_kw:
                    vm = b.get("valid_mask")
                    if vm is not None:
                        call_kw["valid_mask"] = vm
        if "valid_mask" in call_kw and call_kw["valid_mask"] is not None:
            vm_clean = _require_bool_mask(
                call_kw["valid_mask"],
                "F5TrunkFFNAdapter.valid_mask",
                expected_ndim=1,
                expected_rows=int(h.shape[0]),
            ).to(device=h.device)
            call_kw["valid_mask"] = (
                vm_clean & bucket_active_mask if bucket_active_mask is not None else vm_clean
            )
        elif bucket_active_mask is not None:
            call_kw["valid_mask"] = bucket_active_mask
        if scope is not None:
            # Inside canonical `_forward_session_fm8_isolated` single-partition buckets or the
            # pure single-partition fast path, accumulate detached per-FM-8 loads cleanly while
            # `_balance_bias` stays strictly untouched during `forward()`.
            ctx_rec = self._batch_ctx.get("record_load") if self._batch_ctx is not None else None
            if ctx_rec is not None:
                rec_flag = bool(ctx_rec) and self.training
            else:
                rec_flag = bool(scope.get("update_buffers", True))
            call_kw.setdefault("record_load_for_maintenance", rec_flag)
            ctx_tuple = scope.get("ctx")
            if (
                "regime_ctx" not in call_kw
                and int(self.moe.config.regime_dim) > 0
                and isinstance(ctx_tuple, tuple)
                and isinstance(ctx_tuple[0], Tensor)
            ):
                call_kw["regime_ctx"] = ctx_tuple[0]
        out, diag = self.moe(h, **call_kw)
        self.last_diagnostics = diag
        if scope is not None:
            scope["z_losses"].append(diag["router_z_loss"])
            scope["load_ratios"].append(diag["load_max_min_ratio"])
            scope["expert_loads"].append(diag["expert_load"].detach())
        elif self._ctx_box:
            self._z_losses.append(diag["router_z_loss"])
            self._load_ratios.append(diag["load_max_min_ratio"])
        return out


def replace_f5_trunk_moe_submodule(
    model_f5: nn.Module,
    unified_moe: F5UnifiedSingleSigmoidMoE,
    *,
    return_tensor_only: bool = True,
    residual: bool = False,
) -> Any:
    """Unify `model_f5.moe_trunk` & `model_f5.core.trunk_ffn` under ONE `unified_moe` (`P0-F5-03`).

    Ensures `.eval()`, `.train()`, `.to()`, `.parameters()`, `.state_dict()`, and canonical
    `model_f5.moe_trunk.step_scope(...)` ALL point to the single unified owner with ZERO orphan
    legacy MoE parameters left registered! Returns a zero-arg `.remove()` callable restoring both
    attributes verbatim.
    """
    _assert_f5_standalone_target(model_f5, "replace_f5_trunk_moe_submodule")
    core = getattr(model_f5, "core", None)
    if core is None or not isinstance(core, nn.Module):
        raise AttributeError("model_f5 missing nn.Module attribute `core`")
    had_ffn = hasattr(core, "trunk_ffn")
    orig_ffn = getattr(core, "trunk_ffn", None)
    had_moe_trunk = hasattr(model_f5, "moe_trunk")
    orig_moe_trunk = getattr(model_f5, "moe_trunk", None)
    target_mod: nn.Module = (
        F5TrunkFFNAdapter(unified_moe, residual=residual) if return_tensor_only else unified_moe
    )
    core.trunk_ffn = target_mod  # Properly registered via nn.Module.__setattr__!
    if had_moe_trunk:
        model_f5.moe_trunk = target_mod  # Same single owner -> ZERO orphan legacy MoE params!

    def _restore() -> None:
        if had_ffn and orig_ffn is not None:
            core.trunk_ffn = orig_ffn
        elif hasattr(core, "trunk_ffn"):
            delattr(core, "trunk_ffn")
        if had_moe_trunk and orig_moe_trunk is not None:
            model_f5.moe_trunk = orig_moe_trunk
        elif had_moe_trunk and hasattr(model_f5, "moe_trunk"):
            delattr(model_f5, "moe_trunk")

    return _restore


# ---------------------------------------------------------------------------
# Section 4: Piece 4 — `F5DiffXPostSDPAGateAndMHCLite` (G1 + Exact S=2 mHC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5DiffXMHCLiteConfig:
    """Configuration for `F5DiffXPostSDPAGateAndMHCLite` (`#842 Law 3` + `G1` + Active-FM8)."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    n_heads: int = 4
    n_landmarks: int = 16
    n_loops: int = 2
    softcap: float = 30.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"
    residual_init_scale: float = 0.05
    eps: float = 1e-6

    def __post_init__(self) -> None:
        validate_f5_standalone_family(self.family)
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {self.hidden_dim}")
        if self.n_heads < 1 or self.hidden_dim % self.n_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_landmarks < 2:
            raise ValueError(f"n_landmarks must be >= 2; got {self.n_landmarks}")
        if self.n_loops < 1:
            raise ValueError(f"n_loops must be >= 1; got {self.n_loops}")
        if self.softcap <= 0.0:
            raise ValueError(f"softcap must be > 0; got {self.softcap}")
        if self.unknown_fm8_policy not in ("auto", "raise", "mask"):
            raise ValueError(f"Invalid unknown_fm8_policy: {self.unknown_fm8_policy!r}")
        validate_active_fm8_codes(self.active_fm8_codes)


def exact_s2_birkhoff_matrix(logits_2x2: Tensor) -> Tensor:
    """Exact closed-form `S = 2` Birkhoff doubly-stochastic matrix (`#842 Law 3`, `0` Sinkhorn!).

    Given arbitrary raw `2 x 2` logits `A = [[a11, a12], [a21, a22]]`:
      `p = sigmoid((a11 + a22 - a12 - a21) / 2)`
      `P = [[p, 1 - p], [1 - p, p]]`
    Guarantees (in IEEE-754 FP64):
      - Exact row sums == `1.0` & exact col sums == `1.0`,
      - Exact spectral norm `||P||_2 == max(1, |2p - 1|) == 1.0000000000000000`!
    """
    _reject_low_precision_dtype(logits_2x2, "exact_s2_birkhoff_matrix.logits_2x2")
    if tuple(logits_2x2.shape[-2:]) != (2, 2):
        raise ValueError(f"logits_2x2 must end with shape (2, 2); got {tuple(logits_2x2.shape)}")
    with torch.amp.autocast(device_type=logits_2x2.device.type, enabled=False):
        a64 = logits_2x2.to(dtype=torch.float64)
        delta = 0.5 * (a64[..., 0, 0] + a64[..., 1, 1] - a64[..., 0, 1] - a64[..., 1, 0])
        p = torch.sigmoid(delta)
        q = 1.0 - p
        row0 = torch.stack((p, q), dim=-1)
        row1 = torch.stack((q, p), dim=-1)
        return torch.stack((row0, row1), dim=-2)  # [..., 2, 2] in FP64


class F5DiffXPostSDPAGateAndMHCLite(nn.Module):
    """`F5-B5`: Compact Active-FM8 Landmark Attn + `Post-SDPA G1` Gate + `S=2` Exact `mHC-lite`.

    Key Properties (`#792`, `#810`, `#842 Law 3`, `#864`):
      - **Compact Active-FM8 Bucketing (`B_act = len(active_fm8_codes) in 1..9`):** Runs Phase-2
        Landmark-Landmark reasoning strictly on `[B_act, H, R, R]` (`14x–128x` less compute/VRAM
        than fixed `128`-bucket attention!), with strict `0-ULP` FM-8 isolation and unknown-`pid`
        rejection (`#842 [ASTRA4-C03]`).
      - **`Post-SDPA G1` Per-Head Sigmoid Gate (`arXiv:2505.06708`):** `g_{i,h} = 2 * sigmoid(W_g
        h_n + b_g)` (`512` params, exact `1.0` at step 0 with live step-1 gradients on `W_g`/`b_g`)
        suppresses crash-regime cross-asset factor contagion!
      - **Exact `S=2` Birkhoff `mHC-lite` (`#842 Law 3`):** Zero Sinkhorn iterations, exact
        `||P||_2 == 1.00000000` in FP64, paired with `Peri-LN` post-norm and `CompleteP` `1 / L`
        residual scaling (`0.5` at `L = 2`)!
    """

    def __init__(self, config: F5DiffXMHCLiteConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5DiffXMHCLiteConfig()
        d_m = int(self.config.hidden_dim)
        n_h = int(self.config.n_heads)
        d_h = d_m // n_h
        r_l = int(self.config.n_landmarks)
        self.hidden_dim = d_m
        self.n_heads = n_h
        self.head_dim = d_h
        self.n_landmarks = r_l
        self.active_codes = validate_active_fm8_codes(self.config.active_fm8_codes)
        self.n_active_buckets = len(self.active_codes)

        if self.config.enabled:
            # Static FM-8 lookup tables (`0` host syncs in CUDAGraph!)
            a_lut, l_lut = _build_fm8_lut(self.active_codes, torch.device("cpu"))
            self.register_buffer("_active_fm8_lut", a_lut, persistent=False)
            self.register_buffer("_legal_fm8_lut", l_lut, persistent=False)

            # Pre-LN, QK-RMSNorm, Peri-LN Post-Norm (initialized to `residual_init_scale`!)
            self.in_rms_weight: nn.Parameter | None = nn.Parameter(
                torch.ones((d_m,), dtype=torch.float32)
            )
            self.q_rms_weight: nn.Parameter | None = nn.Parameter(
                torch.ones((d_h,), dtype=torch.float32)
            )
            self.k_rms_weight: nn.Parameter | None = nn.Parameter(
                torch.ones((d_h,), dtype=torch.float32)
            )
            self.post_rms_weight: nn.Parameter | None = nn.Parameter(
                torch.full((d_m,), float(self.config.residual_init_scale), dtype=torch.float32)
            )

            # Learned landmark basis [R, D] + Phase-1/2/3 compact projections
            self.landmarks: nn.Parameter | None = nn.Parameter(
                torch.randn((r_l, d_m), dtype=torch.float32) / math.sqrt(float(d_m))
            )
            self.q1: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.k1: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.v1: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.qm: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.km: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.vm: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.q2: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.k2: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)
            self.v2: StrictFP32Linear | None = StrictFP32Linear(d_m, d_m, bias=False)

            # Post-SDPA `G1` per-head sigmoid gate (exact `1.0` at init with LIVE step-1 grads!)
            self.g1_gate: StrictFP32Linear | None = StrictFP32Linear(
                d_m, n_h, bias=False, zero_init=True
            )
            self.g1_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros((n_h,), dtype=torch.float32)
            )

            self.out_proj: StrictFP32Linear | None = StrictFP32Linear(
                d_m, d_m, bias=False, init_scale=1.0
            )

            # Exact closed-form `S=2` Birkhoff `mHC-lite` parameters (initialized near identity;
            # asymmetric simplex readout ensures `d(w_read^T P s)/dp = (w0 - w1)(s0 - s1) != 0`!)
            self.mhc_logits: nn.Parameter | None = nn.Parameter(
                torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32)
            )
            self.h_pre_logits: nn.Parameter | None = nn.Parameter(
                torch.tensor([0.5, -0.5], dtype=torch.float32)
            )
            self.h_post_logits: nn.Parameter | None = nn.Parameter(
                torch.tensor([0.5, -0.5], dtype=torch.float32)
            )
            self.h_read_logits: nn.Parameter | None = nn.Parameter(
                torch.tensor([0.5, -0.5], dtype=torch.float32)
            )
        else:
            # Strict 0-param, 0-buffer, 0-RNG OFF contract (`#920 W3D-F5-NEON-P0-04`)
            self.in_rms_weight = None
            self.q_rms_weight = None
            self.k_rms_weight = None
            self.post_rms_weight = None
            self.landmarks = None
            self.q1 = None
            self.k1 = None
            self.v1 = None
            self.qm = None
            self.km = None
            self.vm = None
            self.q2 = None
            self.k2 = None
            self.v2 = None
            self.g1_gate = None
            self.g1_bias = None
            self.out_proj = None
            self.mhc_logits = None
            self.h_pre_logits = None
            self.h_post_logits = None
            self.h_read_logits = None

    def get_birkhoff_matrix(self) -> Tensor:
        """Return exact FP64 `2 x 2` Birkhoff mixing matrix `P` (`||P||_2 == 1.00000000`)."""
        if not self.config.enabled or self.mhc_logits is None:
            return torch.eye(2, dtype=torch.float64)
        return exact_s2_birkhoff_matrix(self.mhc_logits)

    def mix_streams_mhc_lite(self, streams_2: Tensor, sublayer_delta: Tensor) -> Tensor:
        """Apply exact `S=2` Birkhoff `mHC-lite` update `[N, 2, D] -> [N, 2, D]` (`0` Sinkhorn)."""
        if self.h_post_logits is None:
            raise RuntimeError("F5DiffXPostSDPAGateAndMHCLite parameters missing while enabled")
        p64 = self.get_birkhoff_matrix().to(device=streams_2.device)  # [2, 2] FP64
        s64 = streams_2.to(dtype=torch.float64)  # [N, 2, D]
        mixed64 = torch.einsum("ij,njd->nid", p64, s64)
        w_post64 = torch.softmax(
            self.h_post_logits.to(device=streams_2.device, dtype=torch.float64), dim=0
        )
        depth_scale = 1.0 / float(self.config.n_loops)
        upd64 = mixed64 + depth_scale * w_post64.view(1, 2, 1) * sublayer_delta.to(
            dtype=torch.float64
        ).unsqueeze(1)
        return upd64.to(dtype=streams_2.dtype)

    def _run_compact_landmark_attn(
        self,
        h_n: Tensor,
        *,
        compact_id: Tensor,
        row_ok: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Strictly `O(N * R * D)` active-FM8-compacted landmark attention + `Post-SDPA G1`."""
        dev = h_n.device
        n_a = int(h_n.shape[0])
        b_act = self.n_active_buckets
        r_l = self.n_landmarks
        n_h = self.n_heads
        d_h = self.head_dim
        d_m = self.hidden_dim
        inv_s = 1.0 / math.sqrt(float(d_h))
        softcap = float(self.config.softcap)
        inv_cap = 1.0 / softcap

        if (
            self.landmarks is None
            or self.in_rms_weight is None
            or self.q_rms_weight is None
            or self.k_rms_weight is None
            or self.post_rms_weight is None
            or self.q1 is None
            or self.k1 is None
            or self.v1 is None
            or self.qm is None
            or self.km is None
            or self.vm is None
            or self.q2 is None
            or self.k2 is None
            or self.v2 is None
            or self.g1_gate is None
            or self.g1_bias is None
            or self.out_proj is None
        ):
            raise RuntimeError("F5DiffXPostSDPAGateAndMHCLite parameters missing while enabled")

        # Phase 1: Compact Asset -> Landmark Gather (`[B_act, H, R, d_h]`, `0` empty buckets!)
        land_base = (
            self.landmarks.to(device=dev, dtype=torch.float32).unsqueeze(0).expand(b_act, r_l, d_m)
        )
        q1 = self.q1(land_base).view(b_act, r_l, n_h, d_h)
        k1 = self.k1(h_n).view(n_a, n_h, d_h)
        v1 = self.v1(h_n).view(n_a, n_h, d_h)
        # `P0-F5-05`: Pre-sanitize `v1` strictly before `einsum` (zero `0 * NaN` leak!).
        v1 = torch.where(row_ok.view(n_a, 1, 1) & torch.isfinite(v1), v1, torch.zeros_like(v1))
        q1_n = _fp64_rmsnorm(q1, self.q_rms_weight, eps=float(self.config.eps))
        k1_n = _fp64_rmsnorm(k1, self.k_rms_weight, eps=float(self.config.eps))

        q1_i = q1_n[compact_id]  # [N, R, H, d_h]
        s1 = softcap * torch.tanh(
            (q1_i * k1_n.unsqueeze(1)).sum(dim=-1) * inv_s * inv_cap
        )  # [N, R, H]

        # Deterministic per-bucket masked softmax via explicit compact bucket loop (`B_act <= 9`,
        # `0` scatter_add nondeterminism, `100%` CUDAGraph & deterministic-algorithms safe!)
        land_list: list[Tensor] = []
        for b_idx in range(b_act):
            m_b = row_ok & (compact_id == b_idx)  # [N]
            m_b_rh = m_b.view(n_a, 1, 1)
            s1_b = torch.where(m_b_rh, s1, torch.full_like(s1, float("-inf")))
            m_max = s1_b.amax(dim=0, keepdim=True)  # [1, R, H]
            m_safe = torch.where(torch.isfinite(m_max), m_max, torch.zeros_like(m_max))
            e_b = torch.where(
                m_b_rh, torch.exp((s1 - m_safe).clamp(max=80.0)), torch.zeros_like(s1)
            )
            z_b = e_b.sum(dim=0, keepdim=True).clamp_min(1e-30)  # [1, R, H]
            a_b = torch.where(m_b_rh, e_b / z_b, torch.zeros_like(e_b))  # [N, R, H]
            # Weighted gather on bucket-masked `v1_b`: `0 * NaN` impossible across FM-8 partitions!
            v1_b = torch.where(m_b_rh, v1, torch.zeros_like(v1))
            g_b = torch.einsum("nrh,nhd->rhd", a_b, v1_b).reshape(r_l, d_m)
            land_list.append(land_base[b_idx] + g_b)
        land_b = torch.stack(land_list, dim=0)  # [B_act, R, D]

        # Phase 2: Compact Landmark <-> Landmark Reasoning (`[B_act, H, R, R]` — 14x-128x smaller!)
        land_m = _fp64_rmsnorm(land_b, self.in_rms_weight, eps=float(self.config.eps))
        qm = _fp64_rmsnorm(
            self.qm(land_m).view(b_act, r_l, n_h, d_h).transpose(1, 2),
            self.q_rms_weight,
            eps=float(self.config.eps),
        )
        km = _fp64_rmsnorm(
            self.km(land_m).view(b_act, r_l, n_h, d_h).transpose(1, 2),
            self.k_rms_weight,
            eps=float(self.config.eps),
        )
        vm = self.vm(land_m).view(b_act, r_l, n_h, d_h).transpose(1, 2)
        sm = softcap * torch.tanh(torch.matmul(qm, km.transpose(-1, -2)) * inv_s * inv_cap)
        am = torch.softmax(sm, dim=-1)
        m_out = torch.matmul(am, vm).transpose(1, 2).reshape(b_act, r_l, d_m)
        land_tilde = land_b + m_out  # [B_act, R, D]

        # Phase 3: Landmark -> Asset Broadcast + `Post-SDPA G1` Per-Head Sigmoid Gate!
        land_p3 = _fp64_rmsnorm(land_tilde, self.in_rms_weight, eps=float(self.config.eps))
        q2 = _fp64_rmsnorm(
            self.q2(h_n).view(n_a, n_h, d_h), self.q_rms_weight, eps=float(self.config.eps)
        )
        k2 = _fp64_rmsnorm(
            self.k2(land_p3).view(b_act, r_l, n_h, d_h),
            self.k_rms_weight,
            eps=float(self.config.eps),
        )
        v2 = self.v2(land_p3).view(b_act, r_l, n_h, d_h)

        k2_i = k2[compact_id]  # [N, R, H, d_h]
        v2_i = v2[compact_id]  # [N, R, H, d_h]
        s2 = softcap * torch.tanh(
            (q2.unsqueeze(1) * k2_i).sum(dim=-1) * inv_s * inv_cap
        )  # [N, R, H]
        a2 = torch.softmax(s2, dim=1)  # [N, R, H]
        b_out = (a2.unsqueeze(-1) * v2_i).sum(dim=1)  # [N, H, d_h]

        # `Post-SDPA G1` Query-Conditioned Sigmoid Gate (`arXiv:2505.06708`): exact `1.0` at init!
        g1 = 2.0 * torch.sigmoid(self.g1_gate(h_n) + self.g1_bias.unsqueeze(0))  # [N, H]
        gated_out = (b_out * g1.unsqueeze(-1)).reshape(n_a, d_m)
        delta = _fp64_rmsnorm(
            self.out_proj(gated_out), self.post_rms_weight, eps=float(self.config.eps)
        )
        return delta, g1

    def forward(
        self,
        h: Tensor,
        *,
        streams_2: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Execute `DiffX-G1` + `S=2` exact Birkhoff `mHC-lite` (`0-ULP` OFF when `not enabled`).

        Returns `(h_out [N, D], streams_next [N, 2, D], diagnostics)`.
        """
        _reject_low_precision_dtype(h, "F5DiffXPostSDPAGateAndMHCLite.h")
        if h.ndim != 2 or int(h.shape[1]) != self.hidden_dim:
            raise ValueError(
                f"F5DiffXPostSDPAGateAndMHCLite expected h [N, {self.hidden_dim}]; "
                f"got {tuple(h.shape)}"
            )
        if streams_2 is not None:
            _reject_low_precision_dtype(streams_2, "F5DiffXPostSDPAGateAndMHCLite.streams_2")
            if streams_2.shape != (int(h.shape[0]), 2, self.hidden_dim):
                raise ValueError(
                    f"streams_2 must have shape {(int(h.shape[0]), 2, self.hidden_dim)}; "
                    f"got {tuple(streams_2.shape)}"
                )
        dev = h.device
        n_a = int(h.shape[0])
        if not self.config.enabled:
            s_out = streams_2 if streams_2 is not None else torch.stack((h, h), dim=1)
            return (
                h,
                s_out,
                {
                    "birkhoff_matrix": torch.eye(2, device=dev, dtype=torch.float64),
                    "g1_gate_mean": torch.ones((), device=dev, dtype=h.dtype),
                    "n_active_buckets": torch.full(
                        (), self.n_active_buckets, device=dev, dtype=torch.int64
                    ),
                },
            )

        if n_a == 0:
            s_empty = torch.zeros((0, 2, self.hidden_dim), device=dev, dtype=h.dtype)
            return (
                h,
                s_empty,
                {
                    "birkhoff_matrix": self.get_birkhoff_matrix().to(device=dev),
                    "g1_gate_mean": torch.ones((), device=dev, dtype=h.dtype),
                    "n_active_buckets": torch.full(
                        (), self.n_active_buckets, device=dev, dtype=torch.int64
                    ),
                },
            )

        if self.h_pre_logits is None or self.h_read_logits is None or self.in_rms_weight is None:
            raise RuntimeError("F5DiffXPostSDPAGateAndMHCLite parameters missing while enabled")

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h32 = h.to(dtype=torch.float32)
            row_finite = torch.isfinite(h32).all(dim=-1)
            row_ok = row_finite
            if streams_2 is not None:
                # `P0-F5-05`: Intersect stream finiteness BEFORE computing `u_in` / `v1`!
                s_dev = streams_2.to(device=dev)
                s_row_fin = torch.isfinite(s_dev).all(dim=(-2, -1))
                row_ok = row_ok & s_row_fin
            else:
                s_dev = None
                s_row_fin = None
            if valid_mask is not None:
                vm = _require_bool_mask(
                    valid_mask,
                    "F5DiffXPostSDPAGateAndMHCLite.valid_mask",
                    expected_ndim=1,
                    expected_rows=n_a,
                ).to(device=dev)
                row_ok = row_ok & vm

            if fm8_partition_ids is not None:
                compact_id, is_active = _validate_and_map_fm8_ids(
                    fm8_partition_ids,
                    n_a,
                    active_lut=self._active_fm8_lut,
                    legal_lut=self._legal_fm8_lut,
                    unknown_fm8_policy=self.config.unknown_fm8_policy,
                )
                row_ok = row_ok & is_active
            else:
                compact_id = torch.zeros((n_a,), device=dev, dtype=torch.int64)

            h_clean = torch.where(
                row_ok.unsqueeze(-1) & torch.isfinite(h32), h32, torch.zeros_like(h32)
            )
            # Double-where finite preserve: 0-ULP passthrough for finite inactive rows, 0 for NaN!
            h_fin_elem = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
            h_preserve = torch.where(row_finite.unsqueeze(-1), h_fin_elem, torch.zeros_like(h))
            if s_dev is not None and s_row_fin is not None:
                s_in_raw = s_dev.to(dtype=torch.float32)
                s_in = torch.where(
                    row_ok.view(n_a, 1, 1) & torch.isfinite(s_in_raw),
                    s_in_raw,
                    torch.zeros_like(s_in_raw),
                )
                s_fin_elem = torch.where(torch.isfinite(s_dev), s_dev, torch.zeros_like(s_dev))
                s_preserve = torch.where(
                    s_row_fin.view(n_a, 1, 1),
                    s_fin_elem.to(dtype=h.dtype),
                    torch.zeros_like(s_fin_elem, dtype=h.dtype),
                )
            else:
                s_in = torch.stack((h_clean, h_clean), dim=1)  # [N, 2, D]
                s_preserve = torch.stack((h_preserve, h_preserve), dim=1)

            # Pre-readout simplex combination of the 2 Birkhoff streams
            w_pre = torch.softmax(self.h_pre_logits.to(device=dev, dtype=torch.float32), dim=0)
            u_in = w_pre[0] * s_in[:, 0, :] + w_pre[1] * s_in[:, 1, :]
            h_n = _fp64_rmsnorm(u_in, self.in_rms_weight, eps=float(self.config.eps))
            h_n = torch.where(row_ok.unsqueeze(-1), h_n, torch.zeros_like(h_n))

            delta, g1 = self._run_compact_landmark_attn(h_n, compact_id=compact_id, row_ok=row_ok)
            delta = torch.where(row_ok.unsqueeze(-1), delta, torch.zeros_like(delta))

            s_next = self.mix_streams_mhc_lite(s_in, delta).to(dtype=h.dtype)
            s_next = torch.where(row_ok.view(n_a, 1, 1), s_next, s_preserve)
            w_read = torch.softmax(self.h_read_logits.to(device=dev, dtype=torch.float32), dim=0)
            h_out = (
                w_read[0] * s_next[:, 0, :].to(dtype=torch.float32)
                + w_read[1] * s_next[:, 1, :].to(dtype=torch.float32)
            ).to(dtype=h.dtype)
            h_out = torch.where(row_ok.unsqueeze(-1), h_out, h_preserve)

            p64 = self.get_birkhoff_matrix().to(device=dev)
            ok_f = row_ok.to(dtype=torch.float32).unsqueeze(-1)
            g1_mean = (g1.detach() * ok_f).sum() / (ok_f.sum() * float(self.n_heads)).clamp_min(1.0)
            return (
                h_out,
                s_next,
                {
                    "birkhoff_matrix": p64.detach(),
                    "g1_gate_mean": g1_mean.to(dtype=h.dtype),
                    "n_active_buckets": torch.full(
                        (), self.n_active_buckets, device=dev, dtype=torch.int64
                    ),
                },
            )


# ---------------------------------------------------------------------------
# Section 5: Unified Standalone `F5Wave3DArchBundle` (Live Consumer Guarantee!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5Wave3DConfig:
    """Unified strictly F5-standalone Wave 3D architectural bundle (`enabled=False` -> `0-ULP`)."""

    enabled: bool = False
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    in_prices_dim: int = 16
    in_ch_a_dim: int = 15
    regime_dim: int = 0
    n_bins: int = 8
    tabm_k: int = 8
    tabm_hidden_dim: int = 64
    n_horizons: int = 4
    n_heads: int = 4
    n_landmarks: int = 16
    n_loops: int = 2
    num_routed_experts: int = 8
    top_k: int = 2
    d_ff_shared: int = 128
    d_ff_routed: int = 96
    chunk_size: int = 256
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["auto", "raise", "mask"] = "auto"

    def __post_init__(self) -> None:
        validate_f5_standalone_family(self.family)
        validate_active_fm8_codes(self.active_fm8_codes)
        if self.tabm_k not in (4, 8, 16):
            raise ValueError(f"tabm_k must be in (4, 8, 16); got {self.tabm_k}")


class F5Wave3DArchBundle(nn.Module):
    """End-to-end strictly standalone `F5` Wave 3D stack with guaranteed live gradient flow.

    Composes all 4 3-Model-Locked `F5` architectural pieces in exact execution order:
      1. `F5BinCenteredPLEQV3` (symmetric centered `PLE-Q` + Blom parity + `observed_mask`),
      2. Weight-tied `L=2` loops of `F5DiffXPostSDPAGateAndMHCLite` + `F5UnifiedSingleSigmoidMoE`,
      3. `F5TrueTabMMiniPlusHead` (`K in {4,8,16}`, live consumer output directly in `forward()`!).
    """

    def __init__(self, config: F5Wave3DConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5Wave3DConfig(enabled=True)
        en = bool(self.config.enabled)
        # `G1`: Zero child wrapper module / param / buffer / RNG allocation when `enabled=False`!
        if not en:
            self.ple_v3: F5BinCenteredPLEQV3 | None = None
            self.diffx_mhc: F5DiffXPostSDPAGateAndMHCLite | None = None
            self.unified_moe: F5UnifiedSingleSigmoidMoE | None = None
            self.tabm_head: F5TrueTabMMiniPlusHead | None = None
            return
        self.ple_v3 = F5BinCenteredPLEQV3(
            F5PLEQV3Config(
                enabled=True,
                n_bins=self.config.n_bins,
                in_prices_dim=self.config.in_prices_dim,
                in_ch_a_dim=self.config.in_ch_a_dim,
                hidden_dim=self.config.hidden_dim,
                active_fm8_codes=self.config.active_fm8_codes,
                unknown_fm8_policy=self.config.unknown_fm8_policy,
            )
        )
        self.diffx_mhc = F5DiffXPostSDPAGateAndMHCLite(
            F5DiffXMHCLiteConfig(
                enabled=True,
                hidden_dim=self.config.hidden_dim,
                n_heads=self.config.n_heads,
                n_landmarks=self.config.n_landmarks,
                n_loops=self.config.n_loops,
                active_fm8_codes=self.config.active_fm8_codes,
                unknown_fm8_policy=self.config.unknown_fm8_policy,
            )
        )
        self.unified_moe = F5UnifiedSingleSigmoidMoE(
            F5UnifiedMoEConfig(
                enabled=True,
                hidden_dim=self.config.hidden_dim,
                regime_dim=self.config.regime_dim,
                num_routed_experts=self.config.num_routed_experts,
                top_k=self.config.top_k,
                d_ff_shared=self.config.d_ff_shared,
                d_ff_routed=self.config.d_ff_routed,
                chunk_size=self.config.chunk_size,
                n_loops=self.config.n_loops,
                active_fm8_codes=self.config.active_fm8_codes,
                unknown_fm8_policy=self.config.unknown_fm8_policy,
            )
        )
        tabm_in = int(self.config.hidden_dim) + int(self.config.in_ch_a_dim)
        self.tabm_head = F5TrueTabMMiniPlusHead(
            F5TrueTabMConfig(
                enabled=True,
                in_dim=tabm_in,
                tabm_k=self.config.tabm_k,
                tabm_hidden_dim=self.config.tabm_hidden_dim,
                n_horizons=self.config.n_horizons,
            )
        )

    def post_step_maintenance(self) -> dict[str, Tensor]:
        """Run strictly post-`optimizer.step()` balance-bias maintenance (`0` host syncs)."""
        if not self.config.enabled or not self.training or self.unified_moe is None:
            return {}
        return self.unified_moe.post_step_maintenance()

    def forward(
        self,
        h_init: Tensor,
        x_prices: Tensor,
        *,
        x_channel_a_blom: Tensor | None = None,
        prices_observed_mask: Tensor | None = None,
        channel_a_observed_mask: Tensor | None = None,
        feature_observed_mask: Tensor | None = None,
        regime_ctx: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fallback_mu: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Execute full standalone `F5` Wave 3D stack (`0-ULP` OFF when `not enabled`)."""
        _reject_low_precision_dtype(h_init, "F5Wave3DArchBundle.h_init")
        _reject_low_precision_dtype(x_prices, "F5Wave3DArchBundle.x_prices")
        if x_channel_a_blom is not None:
            _reject_low_precision_dtype(x_channel_a_blom, "F5Wave3DArchBundle.x_channel_a_blom")
        if regime_ctx is not None:
            _reject_low_precision_dtype(regime_ctx, "F5Wave3DArchBundle.regime_ctx")
        if fallback_mu is not None:
            _reject_low_precision_dtype(fallback_mu, "F5Wave3DArchBundle.fallback_mu")
        if (
            not self.config.enabled
            or self.ple_v3 is None
            or self.diffx_mhc is None
            or self.unified_moe is None
            or self.tabm_head is None
        ):
            mu_fb = (
                fallback_mu
                if fallback_mu is not None
                else torch.zeros(
                    (int(h_init.shape[0]), int(self.config.n_horizons)),
                    device=h_init.device,
                    dtype=h_init.dtype,
                )
            )
            return {
                "final_hidden": h_init,
                "mu_a": mu_fb,
                "members": mu_fb.unsqueeze(1),
                "epistemic_var": torch.zeros_like(mu_fb),
                "epistemic_std": torch.zeros_like(mu_fb),
                "router_z_loss": torch.zeros((), device=h_init.device, dtype=h_init.dtype),
            }

        dev = h_init.device
        n_a = int(h_init.shape[0])
        if h_init.ndim != 2 or int(h_init.shape[1]) != int(self.config.hidden_dim):
            raise ValueError(
                f"F5Wave3DArchBundle expected h_init [N, {int(self.config.hidden_dim)}]; "
                f"got {tuple(h_init.shape)}"
            )
        if x_prices.ndim != 2 or int(x_prices.shape[0]) != n_a:
            raise ValueError(
                f"F5Wave3DArchBundle expected x_prices [{n_a}, D]; got {tuple(x_prices.shape)}"
            )
        # `NEW-P0-F5-B`: Validate & canonicalize `fallback_mu` (`[N] -> [N, 1]` for `n_horizons=1`)
        # and `x_channel_a_blom` STRICTLY BEFORE PLE-Q / DiffX / MoE (`0` pending-load pollution!).
        if fallback_mu is not None:
            n_h_exp = int(self.config.n_horizons)
            if fallback_mu.ndim == 1 and n_h_exp == 1 and int(fallback_mu.shape[0]) == n_a:
                fallback_mu = fallback_mu.unsqueeze(-1)
            if fallback_mu.ndim != 2 or tuple(fallback_mu.shape) != (n_a, n_h_exp):
                raise ValueError(
                    f"INVALID_FALLBACK_MU_SHAPE: fallback_mu shape {tuple(fallback_mu.shape)} "
                    f"!= expected {(n_a, n_h_exp)}"
                )
        if x_channel_a_blom is not None and (
            x_channel_a_blom.ndim != 2 or int(x_channel_a_blom.shape[0]) != n_a
        ):
            raise ValueError(
                f"F5Wave3DArchBundle expected x_channel_a_blom [{n_a}, D]; "
                f"got {tuple(x_channel_a_blom.shape)}"
            )

        # `P0-F5-04`: Construct unified `valid_eff = finite(h_init) & valid_mask & active_fm8`
        # ONCE at bundle entry and propagate across ALL 4 pieces (PLE-Q, DiffX, MoE, TabM)!
        valid_eff = torch.isfinite(h_init).all(dim=-1)
        if valid_mask is not None:
            vm_in = _require_bool_mask(
                valid_mask,
                "F5Wave3DArchBundle.valid_mask",
                expected_ndim=1,
                expected_rows=n_a,
            ).to(device=dev)
            valid_eff = valid_eff & vm_in
        if fm8_partition_ids is not None:
            _, is_active_fm8 = _validate_and_map_fm8_ids(
                fm8_partition_ids,
                n_a,
                active_lut=self.diffx_mhc._active_fm8_lut,
                legal_lut=self.diffx_mhc._legal_fm8_lut,
                unknown_fm8_policy=self.config.unknown_fm8_policy,
            )
            valid_eff = valid_eff & is_active_fm8

        h = self.ple_v3(
            h_init,
            x_prices,
            x_channel_a_blom=x_channel_a_blom,
            prices_observed_mask=prices_observed_mask,
            channel_a_observed_mask=channel_a_observed_mask,
            feature_observed_mask=feature_observed_mask,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=valid_eff,
        )

        streams: Tensor | None = None
        z_losses: list[Tensor] = []
        last_diffx_diag: dict[str, Tensor] = {}
        last_moe_diag: dict[str, Tensor] = {}
        vm_s = valid_eff.view(n_a, 1, 1)
        for _ in range(int(self.config.n_loops)):
            h_pre_moe, streams, last_diffx_diag = self.diffx_mhc(
                h,
                streams_2=streams,
                fm8_partition_ids=fm8_partition_ids,
                valid_mask=valid_eff,
            )
            h, last_moe_diag = self.unified_moe(
                h_pre_moe,
                regime_ctx=regime_ctx,
                fm8_partition_ids=fm8_partition_ids,
                valid_mask=valid_eff,
            )
            z_losses.append(last_moe_diag["router_z_loss"])
            # Feed MoE residual back into both streams symmetrically (0-ULP safe on inactive rows)
            if streams is not None:
                delta_s = (h - h_pre_moe).unsqueeze(1)
                streams = torch.where(vm_s, streams + delta_s, streams)

        d_ca = int(self.config.in_ch_a_dim)
        if d_ca > 0:
            xca = _resolve_channel_a_for_tabm(
                x_channel_a_blom,
                n_rows=n_a,
                d_px=int(self.config.in_prices_dim),
                d_ca=d_ca,
                device=dev,
                channel_a_observed_mask=channel_a_observed_mask,
                feature_observed_mask=feature_observed_mask,
                valid_mask=valid_eff,
            )
            tabm_in = torch.cat((h.to(dtype=torch.float32), xca), dim=-1)
        else:
            tabm_in = h.to(dtype=torch.float32)

        tabm_out = self.tabm_head(tabm_in, fallback_mu=fallback_mu, valid_mask=valid_eff)
        z_loss_mean = (
            torch.stack(z_losses).mean() if z_losses else torch.zeros((), device=dev, dtype=h.dtype)
        )
        return {
            "final_hidden": h,
            "mu_a": tabm_out["mu_a"],
            "members": tabm_out["members"],
            "epistemic_var": tabm_out["epistemic_var"],
            "epistemic_std": tabm_out["epistemic_std"],
            "dir_consensus": tabm_out["dir_consensus"],
            "router_z_loss": z_loss_mean,
            "birkhoff_matrix": last_diffx_diag.get(
                "birkhoff_matrix", self.diffx_mhc.get_birkhoff_matrix()
            ),
            "g1_gate_mean": last_diffx_diag.get(
                "g1_gate_mean", torch.ones((), device=dev, dtype=h.dtype)
            ),
            "expert_load": last_moe_diag.get(
                "expert_load",
                torch.zeros(
                    (int(self.config.num_routed_experts),), device=dev, dtype=torch.float64
                ),
            ),
        }


class F5Wave3DHandle:
    """Reversible standalone Wave 3D attachment handle (`.remove()` + live consumer guarantee)."""

    def __init__(
        self,
        *,
        enabled: bool,
        model: nn.Module,
        modules: Sequence[nn.Module],
        restore_callbacks: Sequence[Any],
    ) -> None:
        self.family = CANONICAL_FAMILY
        self.enabled = bool(enabled)
        self._model = model
        self.modules = tuple(modules)
        self._restore_callbacks = list(restore_callbacks)
        self._removed = False

    def parameters(self) -> Iterable[nn.Parameter]:
        seen: set[int] = set()
        for mod in self.modules:
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    yield p

    def post_step_maintenance(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        if not self.enabled or self._removed:
            return out
        for mod in self.modules:
            fn = getattr(mod, "post_step_maintenance", None)
            if callable(fn):
                res = fn()
                if isinstance(res, Mapping):
                    out.update(res)
        return out

    def remove(self) -> None:
        if self._removed:
            return
        for cb in reversed(self._restore_callbacks):
            cb()
        self._restore_callbacks.clear()
        self._removed = True


def attach_f5_wave3d_arch_pieces(
    model_f5: nn.Module,
    config: F5Wave3DConfig | None = None,
) -> F5Wave3DHandle:
    """Attach strictly standalone Wave 3D `F5` pieces cleanly as real submodules (`0-ULP` OFF).

    Fixes `#824 §5.5`:
      - Replaces `model_f5.core.trunk_ffn` with a SINGLE registered `F5UnifiedSingleSigmoidMoE`
        (ZERO stacked double-MoE!),
      - Registers `ple_v3` and `tabm_head` as real submodules so `.eval()`/`.to()`/`state_dict()`
        work natively,
      - Actually invokes `tabm_head` on `final_hidden` inside the wrapped forward pass and populates
        `out["tabm_mu_a"]`, `out["tabm_members"]`, `out["tabm_epistemic_var"]` so consumer gradients
        are 100% live (`∂L/∂theta != 0`).
    """
    _assert_f5_standalone_target(model_f5, "attach_f5_wave3d_arch_pieces")
    cfg = config if config is not None else F5Wave3DConfig(enabled=False)
    if not cfg.enabled:
        return F5Wave3DHandle(enabled=False, model=model_f5, modules=(), restore_callbacks=())
    # `P1-1`: Fail closed on double attachment (call `handle.remove()` before re-attaching!).
    if bool(getattr(model_f5, "_w3d_f5_attached", False)) or hasattr(model_f5, "w3d_f5_ple_v3"):
        raise RuntimeError(
            "DOUBLE_ATTACH_FORBIDDEN: Wave 3D F5 pieces are already attached; "
            "call handle.remove() before attaching again."
        )

    ref_p = next(model_f5.parameters())
    dev = ref_p.device
    parent_training = bool(model_f5.training)
    ple_v3 = (
        F5BinCenteredPLEQV3(
            F5PLEQV3Config(
                enabled=True,
                n_bins=cfg.n_bins,
                in_prices_dim=cfg.in_prices_dim,
                in_ch_a_dim=cfg.in_ch_a_dim,
                hidden_dim=cfg.hidden_dim,
                active_fm8_codes=cfg.active_fm8_codes,
                unknown_fm8_policy=cfg.unknown_fm8_policy,
            )
        )
        .to(device=dev, dtype=torch.float32)
        .train(parent_training)
    )
    unified_moe = (
        F5UnifiedSingleSigmoidMoE(
            F5UnifiedMoEConfig(
                enabled=True,
                hidden_dim=cfg.hidden_dim,
                regime_dim=cfg.regime_dim,
                num_routed_experts=cfg.num_routed_experts,
                top_k=cfg.top_k,
                d_ff_shared=cfg.d_ff_shared,
                d_ff_routed=cfg.d_ff_routed,
                chunk_size=cfg.chunk_size,
                n_loops=cfg.n_loops,
                active_fm8_codes=cfg.active_fm8_codes,
                unknown_fm8_policy=cfg.unknown_fm8_policy,
            )
        )
        .to(device=dev, dtype=torch.float32)
        .train(parent_training)
    )
    tabm_head = (
        F5TrueTabMMiniPlusHead(
            F5TrueTabMConfig(
                enabled=True,
                in_dim=int(cfg.hidden_dim) + int(cfg.in_ch_a_dim),
                tabm_k=cfg.tabm_k,
                tabm_hidden_dim=cfg.tabm_hidden_dim,
                n_horizons=cfg.n_horizons,
            )
        )
        .to(device=dev, dtype=torch.float32)
        .train(parent_training)
    )

    restore_cbs: list[Any] = []
    model_f5._w3d_f5_attached = True  # type: ignore[attr-defined]
    restore_cbs.append(lambda: setattr(model_f5, "_w3d_f5_attached", False))
    # Properly register as nn.Module submodules!
    model_f5.add_module("w3d_f5_ple_v3", ple_v3)
    model_f5.add_module("w3d_f5_tabm_head", tabm_head)
    restore_cbs.append(lambda: delattr(model_f5, "w3d_f5_ple_v3"))
    restore_cbs.append(lambda: delattr(model_f5, "w3d_f5_tabm_head"))

    ctx_b: dict[str, Any] = {
        "batch": None,
        "active_mask": None,
        "saw_bucket_call": False,
        "record_load": None,
    }
    _assert_f5_standalone_target(model_f5, "replace_f5_trunk_moe_submodule")
    core = getattr(model_f5, "core", None)
    if isinstance(core, nn.Module):
        if hasattr(core, "trunk_ffn"):
            restore_cbs.append(replace_f5_trunk_moe_submodule(model_f5, unified_moe))
            if isinstance(core.trunk_ffn, F5TrunkFFNAdapter):
                core.trunk_ffn.train(parent_training)
                core.trunk_ffn._batch_ctx = ctx_b
                adapter_ref = core.trunk_ffn
                restore_cbs.append(lambda: setattr(adapter_ref, "_batch_ctx", None))
        else:
            model_f5.add_module("w3d_f5_unified_moe", unified_moe)
            restore_cbs.append(lambda: delattr(model_f5, "w3d_f5_unified_moe"))
    else:
        model_f5.add_module("w3d_f5_unified_moe", unified_moe)
        restore_cbs.append(lambda: delattr(model_f5, "w3d_f5_unified_moe"))

    # Wrap canonical `_forward_session_single` (when present) to propagate per-bucket
    # `fm8_active_mask` cleanly into PLE-Q and `F5TrunkFFNAdapter` (`P0-F5-03` / `#1053`),
    # avoiding double-counting when the GPU dual-pass legacy path runs after the bucket loop.
    orig_single_part = getattr(model_f5, "_forward_session_single", None)
    if callable(orig_single_part):

        def _wrapped_single_part(*sp_args: Any, **sp_kwargs: Any) -> Any:
            prev_am = ctx_b.get("active_mask")
            prev_rec = ctx_b.get("record_load")
            am_kw = sp_kwargs.get("fm8_active_mask")
            ctx_b["active_mask"] = am_kw
            if am_kw is not None:
                ctx_b["saw_bucket_call"] = True
                ctx_b["record_load"] = bool(model_f5.training)
            elif bool(ctx_b.get("saw_bucket_call", False)):
                ctx_b["record_load"] = False
            else:
                ctx_b["record_load"] = bool(model_f5.training)
            try:
                return orig_single_part(*sp_args, **sp_kwargs)
            finally:
                ctx_b["active_mask"] = prev_am
                ctx_b["record_load"] = prev_rec

        model_f5._forward_session_single = _wrapped_single_part  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(model_f5, "_forward_session_single", orig_single_part))

    fnorm = getattr(core, "fusion_norm", None) if isinstance(core, nn.Module) else None
    if isinstance(fnorm, nn.Module):

        def _fnorm_hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Tensor) -> Tensor:
            b = ctx_b["batch"]
            if not isinstance(b, Mapping) or not isinstance(output, Tensor):
                return output
            xp = b.get("prices")
            xca = b.get("channel_a_features")
            fm8 = b.get("fm8_partition_ids", b.get("fm8_partition_id"))
            p_obs = b.get("prices_observed_mask")
            c_obs = b.get("channel_a_observed_mask")
            f_obs = b.get("feature_observed_mask")
            v_mask = b.get("valid_mask")
            v_eff_h: Tensor | None = None
            if v_mask is not None:
                v_eff_h = _require_bool_mask(
                    v_mask,
                    "attach_f5.valid_mask",
                    expected_ndim=1,
                    expected_rows=int(output.shape[0]),
                ).to(device=output.device)
            am = ctx_b.get("active_mask")
            if isinstance(am, Tensor) and am.ndim == 1 and int(am.shape[0]) == int(output.shape[0]):
                am_b = am.to(device=output.device, dtype=torch.bool)
                v_eff_h = am_b if v_eff_h is None else (v_eff_h & am_b)
            return ple_v3(
                output,
                xp if isinstance(xp, Tensor) else None,
                x_channel_a_blom=xca if isinstance(xca, Tensor) else None,
                prices_observed_mask=p_obs if isinstance(p_obs, Tensor) else None,
                channel_a_observed_mask=c_obs if isinstance(c_obs, Tensor) else None,
                feature_observed_mask=f_obs if isinstance(f_obs, Tensor) else None,
                fm8_partition_ids=fm8 if isinstance(fm8, Tensor) else None,
                valid_mask=v_eff_h,
            )

        h_fn = fnorm.register_forward_hook(_fnorm_hook)
        restore_cbs.append(h_fn.remove)

    fwd_attr = "forward_session" if hasattr(model_f5, "forward_session") else "forward"
    orig_fwd = getattr(model_f5, fwd_attr)

    def _wrapped_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        # `NEW-P0-F5-C`: Strictly validate `valid_mask` (bool dtype + 1D `[N]`) BEFORE `orig_fwd`
        # so malformed masks never broadcast `[N, 1] -> [N, N]` or pollute MoE pending loads!
        if isinstance(batch, Mapping):
            v_mask_pre = batch.get("valid_mask")
            if v_mask_pre is not None:
                n_pre: int | None = None
                for rk in (
                    "prices",
                    "h_init",
                    "channel_a_features",
                    "fm8_partition_ids",
                    "fm8_partition_id",
                ):
                    rv = batch.get(rk)
                    if isinstance(rv, Tensor) and rv.ndim >= 1:
                        n_pre = int(rv.shape[0])
                        break
                _require_bool_mask(
                    v_mask_pre,
                    "attach_f5.valid_mask",
                    expected_ndim=1,
                    expected_rows=n_pre,
                )
        prev_batch = ctx_b["batch"]
        prev_saw = ctx_b["saw_bucket_call"]
        prev_rec = ctx_b["record_load"]
        ctx_b["batch"] = batch
        ctx_b["saw_bucket_call"] = False
        ctx_b["record_load"] = None
        try:
            res = orig_fwd(batch, *args, **kwargs)
        finally:
            ctx_b["batch"] = prev_batch
            ctx_b["saw_bucket_call"] = prev_saw
            ctx_b["record_load"] = prev_rec
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        if isinstance(out_d, dict):
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2:
                n_h = int(h_t.shape[0])
                v_mask_raw = batch.get("valid_mask")
                fm8_raw = batch.get("fm8_partition_ids", batch.get("fm8_partition_id"))
                v_eff: Tensor | None = None
                if isinstance(v_mask_raw, Tensor):
                    v_eff = _require_bool_mask(
                        v_mask_raw, "attach_f5.valid_mask", expected_ndim=1, expected_rows=n_h
                    ).to(device=h_t.device)
                if isinstance(fm8_raw, Tensor) and hasattr(unified_moe, "_active_fm8_lut"):
                    _, is_act_t = _validate_and_map_fm8_ids(
                        fm8_raw,
                        n_h,
                        active_lut=unified_moe._active_fm8_lut,
                        legal_lut=unified_moe._legal_fm8_lut,
                        unknown_fm8_policy=cfg.unknown_fm8_policy,
                    )
                    v_eff = is_act_t if v_eff is None else (v_eff & is_act_t)
                d_ca = int(cfg.in_ch_a_dim)
                if d_ca > 0:
                    xca_raw = batch.get("channel_a_features")
                    c_obs = batch.get("channel_a_observed_mask")
                    f_obs = batch.get("feature_observed_mask")
                    xca = _resolve_channel_a_for_tabm(
                        xca_raw if isinstance(xca_raw, Tensor) else None,
                        n_rows=n_h,
                        d_px=int(cfg.in_prices_dim),
                        d_ca=d_ca,
                        device=h_t.device,
                        channel_a_observed_mask=c_obs if isinstance(c_obs, Tensor) else None,
                        feature_observed_mask=f_obs if isinstance(f_obs, Tensor) else None,
                        valid_mask=v_eff,
                    )
                    t_in = torch.cat((h_t.to(dtype=torch.float32), xca), dim=-1)
                else:
                    t_in = h_t.to(dtype=torch.float32)
                tabm_res = tabm_head(t_in, valid_mask=v_eff)
                out_d["tabm_mu_a"] = tabm_res["mu_a"]
                out_d["tabm_members"] = tabm_res["members"]
                out_d["tabm_epistemic_var"] = tabm_res["epistemic_var"]
                out_d["tabm_epistemic_std"] = tabm_res["epistemic_std"]
                out_d["tabm_dir_consensus"] = tabm_res["dir_consensus"]
        return res

    setattr(model_f5, fwd_attr, _wrapped_fwd)
    restore_cbs.append(lambda: setattr(model_f5, fwd_attr, orig_fwd))

    return F5Wave3DHandle(
        enabled=True,
        model=model_f5,
        modules=(ple_v3, unified_moe, tabm_head),
        restore_callbacks=restore_cbs,
    )


__all__ = [
    "CANONICAL_FAMILY",
    "FM8_LEGAL_CODES",
    "F5BinCenteredPLEQV3",
    "F5DiffXMHCLiteConfig",
    "F5DiffXPostSDPAGateAndMHCLite",
    "F5PLEQV3Config",
    "F5TrueTabMConfig",
    "F5TrueTabMMiniPlusHead",
    "F5TrunkFFNAdapter",
    "F5UnifiedMoEConfig",
    "F5UnifiedSingleSigmoidMoE",
    "F5Wave3DArchBundle",
    "F5Wave3DConfig",
    "F5Wave3DHandle",
    "StrictFP32Linear",
    "attach_f5_wave3d_arch_pieces",
    "classify_f5_wave3d_param_group",
    "compute_ple_q_centered_v3",
    "exact_s2_birkhoff_matrix",
    "partition_f5_wave3d_optimizer_groups",
    "realmlp_smooth_clip",
    "replace_f5_trunk_moe_submodule",
    "validate_active_fm8_codes",
    "validate_f5_standalone_family",
]

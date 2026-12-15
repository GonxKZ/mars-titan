"""MARS-TITAN V15 — Clean Wave 3B Validated Upgrades Kit (`#626 §44` + `#629 T55-AUD-01..07`).

Modular, strictly reversible (`0-ULP` OFF!), zero-`src/`-edit, zero-host-sync, strict IEEE-754
FP32/FP64 building blocks for Clean Wave 3B (`ALL_VALIDATED_ON` vs repaired parent):

1. **`SingleZeroChannelATrunkAdapter` (`#626 §14`):**
   - `H'_f = H_f + Z_A W_f^T` with `W_f(0) = 0` (`15 * D_f = 1,920` params per family at `D=128`),
     private per family (`0` cross-family storage overlap), strict FP32 forward & backward,
     nonzero step-1 gradient `dL/dW_f = G^T Z_A`, `0`-XOR B/C isolation, `0-ULP` OFF omit.
2. **`T55-AUD-01 + T55-AUD-02` Raw Executable `H_O2O` + Matched-Scale 4-Horizon Loss:**
   - Constructs raw executable `H_O2O = O_{t+2}/O_{t+1} - 1` (distinct from beta-hedged `target_y`,
     with `TAPE-OO-1` tradability & strict `t+2` maturity — NO `t+1` fallback!) alongside
     maturity-purged `[5, 10, 21]` auxiliary horizons.
   - Standardizes ALL 4 horizons on matched vol-clock scale `y_h / (sigma_ref * sqrt(h))` so
     `h=0` uses unbiased `half_mse` while `h in {5, 10, 21}` use `Huber(delta=3.0)` in true
     `3.0-sigma` units (`T55-AUD-01`), with per-horizon maturity guard `mat_day_h <= train_end`.
3. **Same-Day Signed `CS-MFR` SSL (`#626 §21`):**
   - Masks `p_mask = 0.30` of active rows with deterministic dependency-closure grouping
     (e.g. `{r1, oc, gap, clv_1d, o2c_vs_gap, idio_ret_1d, idio_x_dvsurge}` masked together!),
     reconstructs signed features from `h_rep` via Huber(`delta=3.0`) on masked entries ONLY.
4. **Two-Stratum Core/Tail Kish Loss Weighting (`#626 §23`):**
   - Contemporaneous causal `adv_usd` Top-`core_k` (`500`) receives `1 - pi_t`, tail receives
     `pi_t = tail_budget_max * min(1, n_tail / core_k)` (exact Kish `617.02` at `N=15,000`,
     uniform `1.0` when `n_valid <= core_k`), normalized to `sum(w) == n_valid`, `0` host syncs.
5. **Per-Family Approved Upgrades (`#626 §24–§25` + `T55-AUD-03`, `T55-AUD-05`):**
   - **`F5` (`F5PLEQNumericResidual` + `F5WiredQRTabMChannelAHead`):** Parameter-free 8-bin
     percentile `PLE-Q` (`clamp(8u - j, 0, 1)`, `0` PTX approx trig, `0-ULP` FM-8 isolated) +
     QR-orthogonalized `K=4..8` TabM member head wired directly into Channel A (`mu_a == mean_k`
     with per-member supervision, closing `T55-AUD-03`!).
   - **`F4` (`attach_f4_pregather_eligible_8tool_upgrade`):** Pre-gathers ONLY the `top_k=8`
     routed tools BEFORE the `[N, K, R]` basis projection (`4.0x` tool workspace cut, ZERO
     `[N, 32, R]` materialization, centered bounded router logits, zero `0.02` eval dense leak!).
6. **Channel-B-ONLY 2-Step `H_O2O` Daily OHLC `FirstPassageHazardHead` (`§29` + `T55-AUD-07`):**
   - Step 0 daytime `(H_{t+1}, L_{t+1})` with exact partial-ID `AMBIGUOUS_BOTH_TOUCHED (3)` +
     Step 1 overnight `O_{t+2}` catching overnight barrier breaches (`T55-AUD-07`), wired to live
     `first_passage_censored_nll` strictly inside Channel B (`0`-XOR isolated from Channel A,
     `rl_hazard_authority=False`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

MODE_B_EPOCH_DAY: int = 19723
DEV_END_EPOCH_DAY: int = 18627
HORIZON_DAYS_4: tuple[int, ...] = (1, 5, 10, 21)
AUX_HORIZON_WEIGHTS_3: tuple[float, ...] = (0.35, 0.25, 0.20)

# Same-day return dependency closure indices inside `SymmetricPureOHLCV3ChannelExtractor` Ch A (15):
# {0: sym_clv_1d, 2: sym_o2c_vs_gap_1d, 3: sym_idio_ret_1d, 14: sym_idio_x_dvsurge_1d}
CH_A_RETURN_CLOSURE_IDX: tuple[int, ...] = (0, 2, 3, 14)

__all__ = [
    "MODE_B_EPOCH_DAY",
    "DEV_END_EPOCH_DAY",
    "HORIZON_DAYS_4",
    "AUX_HORIZON_WEIGHTS_3",
    "CH_A_RETURN_CLOSURE_IDX",
    "StrictFP32Linear",
    "SingleZeroChannelATrunkConfig",
    "SingleZeroChannelATrunkAdapter",
    "attach_single_zero_channel_a_trunk_adapter",
    "build_raw_executable_h_o2o_and_4horizon_targets",
    "compute_two_stratum_kish_weights",
    "compute_matched_scale_4horizon_channel_a_loss",
    "SameDayCSMFRConfig",
    "SameDaySignedCSMFRHead",
    "compute_primal_cov_rank_floor_loss",
    "ForwardVolLiqAuxHead",
    "compute_ple_q_8bin_embeddings",
    "F5PLEQNumericResidual",
    "attach_f5_ple_q_numeric_residual",
    "F5WiredQRTabMConfig",
    "F5WiredQRTabMChannelAHead",
    "attach_f4_pregather_eligible_8tool_upgrade",
    "build_h_o2o_2step_first_passage_labels",
    "ChannelBFirstPassageHazardWrapper",
]


# ---------------------------------------------------------------------------
# Strict IEEE-754 FP32 Linear Helper (Autocast-Immune Forward & Backward)
# ---------------------------------------------------------------------------


class _StrictFP32LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, x: Tensor, weight: Tensor, bias: Tensor | None
    ) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x32 = x.to(dtype=torch.float32)
            w32 = weight.to(dtype=torch.float32)
            b32 = bias.to(dtype=torch.float32) if bias is not None else None
            ctx.save_for_backward(x32, w32)
            ctx.has_bias = b32 is not None
            return F.linear(x32, w32, b32)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        x32, w32 = ctx.saved_tensors
        with torch.amp.autocast(device_type=grad_out.device.type, enabled=False):
            go32 = grad_out.to(dtype=torch.float32)
            gx = go32 @ w32 if ctx.needs_input_grad[0] else None
            gw = go32.transpose(-1, -2) @ x32 if ctx.needs_input_grad[1] else None
            gb = go32.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
            return gx, gw, gb


class StrictFP32Linear(nn.Module):
    """Strict IEEE-754 FP32 linear projection immune to ambient autocast in fwd & bwd."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=torch.float32)
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.empty((self.out_features,), dtype=torch.float32)
            )
        else:
            self.register_parameter("bias", None)
        if zero_init:
            nn.init.zeros_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)
        else:
            bound = 1.0 / math.sqrt(float(max(self.in_features, 1)))
            nn.init.uniform_(self.weight, -bound, bound)
            if self.bias is not None:
                nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return _StrictFP32LinearFn.apply(x, self.weight, self.bias)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 1. Single-Zero Channel-A Trunk Adapter (`#626 §14`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleZeroChannelATrunkConfig:
    """Configuration for per-family `H'_f = H_f + Z_A W_f^T`, `W_f(0) = 0` (`#626 §14`)."""

    dim_a: int = 15
    hidden_dim: int = 128
    enabled: bool = True
    clip_abs: float = 6.0

    def __post_init__(self) -> None:
        if self.dim_a < 1 or self.hidden_dim < 1:
            raise ValueError(f"dim_a ({self.dim_a}) and hidden_dim ({self.hidden_dim}) must be >=1")
        if not (math.isfinite(self.clip_abs) and self.clip_abs > 0.0):
            raise ValueError(f"clip_abs must be finite > 0; got {self.clip_abs}")


class SingleZeroChannelATrunkAdapter(nn.Module):
    """Single zero-initialized strict-FP32 linear projection `Z_A @ W_f^T` (`#626 §14.1`).

    Zero bias, exact `W_f(0) = 0`, immediate nonzero step-1 gradient `dL/dW_f = G^T Z_A`,
    `0*NaN`-safe double-`torch.where`, and zero compute on `enabled=False`.
    """

    def __init__(self, config: SingleZeroChannelATrunkConfig) -> None:
        super().__init__()
        self.config = config
        self.proj = StrictFP32Linear(config.dim_a, config.hidden_dim, bias=False, zero_init=True)

    def forward(self, h: Tensor, z_a: Tensor | None) -> Tensor:
        if not self.config.enabled or z_a is None:
            return h
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            za32 = z_a.to(device=h.device, dtype=torch.float32)
            if za32.ndim != 2 or int(za32.shape[0]) != int(h.shape[0]):
                return h
            d_in = int(za32.shape[1])
            if d_in > self.config.dim_a:
                za32 = za32[:, : self.config.dim_a]
            elif d_in < self.config.dim_a:
                za32 = F.pad(za32, (0, self.config.dim_a - d_in))
            ok = torch.isfinite(za32)
            za_safe = torch.where(ok, za32, torch.zeros_like(za32)).clamp(
                -float(self.config.clip_abs), float(self.config.clip_abs)
            )
            delta = self.proj(za_safe)
            return h + delta.to(dtype=h.dtype)


def attach_single_zero_channel_a_trunk_adapter(
    model: nn.Module,
    family: str,
    *,
    dim_a: int,
    hidden_dim: int,
    enabled: bool = True,
) -> Any | None:
    """Attach private `SingleZeroChannelATrunkAdapter` at exact `#626 §14.2` family site.

    When `enabled=False`, attaches NOTHING (`0` params, `0` hooks, `0-ULP` exact OFF parity!).
    Reads ONLY `batch['channel_a_features']` (never `channel_b`, `channel_c`, or masks!).
    """
    if not enabled or dim_a < 1:
        return None

    fam = str(family).strip().upper()
    ref_p = next(model.parameters())
    adapter = SingleZeroChannelATrunkAdapter(
        SingleZeroChannelATrunkConfig(dim_a=int(dim_a), hidden_dim=int(hidden_dim), enabled=True)
    ).to(device=ref_p.device, dtype=torch.float32)
    model.add_module("_v15_single_zero_ch_a_trunk", adapter)

    # Resolve exact family trunk injection target (`#626 §14.2`):
    # - F5: pre-hook on `model.moe_trunk` (`[N, D]`)
    # - F4 (`cognitive_core.context_engineer is not None`): post-hook on
    #   `model.cognitive_core.context_engineer` (`out[0]` is `anchor_x [N, D]`; `x0` is bypassed
    #   when `cognitive_use_context_engineer=True`!)
    # - Fallback MMARRSTitan with `conflict_fusion`: post-hook on `model.conflict_fusion`
    # - F1/F2/F3: post-hook on `model.fusion_norm` (`[N, D]`)
    inject_as_pre = False
    inject_tuple0 = False
    target_mod: nn.Module | None = None
    if fam == "F5":
        mt = getattr(model, "moe_trunk", None)
        if isinstance(mt, nn.Module):
            target_mod = mt
            inject_as_pre = True
        else:
            core = getattr(model, "core", None)
            target_mod = getattr(core, "fusion_norm", None) if core is not None else None
    else:
        cog = getattr(model, "cognitive_core", None)
        ce = getattr(cog, "context_engineer", None) if cog is not None else None
        if isinstance(ce, nn.Module):
            target_mod = ce
            inject_tuple0 = True
        else:
            cf = getattr(model, "conflict_fusion", None)
            if isinstance(cf, nn.Module):
                target_mod = cf
                inject_tuple0 = True
            else:
                target_mod = getattr(model, "fusion_norm", None)
    if target_mod is None:
        delattr(model, "_v15_single_zero_ch_a_trunk")
        raise AttributeError(f"Cannot resolve SingleZeroChannelATrunkAdapter target for {fam}")

    stash: list[Tensor | None] = [None]

    def _model_pre(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        batch_obj = args[0] if args else kwargs.get("batch")
        if isinstance(batch_obj, Mapping):
            za = batch_obj.get("channel_a_features")
            stash[0] = za if isinstance(za, Tensor) else None
        else:
            stash[0] = None

    def _model_post(_mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
        stash[0] = None

    handles: list[Any] = [
        model.register_forward_pre_hook(_model_pre, with_kwargs=True),
        model.register_forward_hook(_model_post),
    ]

    if inject_as_pre:

        def _pre_trunk(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            za = stash[0]
            if za is None or not args or not isinstance(args[0], Tensor):
                return None
            h_new = adapter(args[0], za)
            return (h_new, *args[1:])

        handles.append(target_mod.register_forward_pre_hook(_pre_trunk))
    elif inject_tuple0:

        def _post_conflict(_mod: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
            za = stash[0]
            if za is None:
                return out
            if isinstance(out, tuple) and len(out) >= 1 and isinstance(out[0], Tensor):
                return (adapter(out[0], za), *out[1:])
            if isinstance(out, Tensor):
                return adapter(out, za)
            return out

        handles.append(target_mod.register_forward_hook(_post_conflict))
    else:

        def _post_fusion(_mod: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
            za = stash[0]
            if za is None or not isinstance(out, Tensor):
                return out
            return adapter(out, za)

        handles.append(target_mod.register_forward_hook(_post_fusion))

    class _AdapterHandle:
        module = adapter
        family_name = fam

        def remove(self) -> None:
            stash[0] = None
            for h in handles:
                h.remove()
            if hasattr(model, "_v15_single_zero_ch_a_trunk"):
                delattr(model, "_v15_single_zero_ch_a_trunk")

    return _AdapterHandle()


# ---------------------------------------------------------------------------
# 2. `T55-AUD-01 + T55-AUD-02`: Raw Executable `H_O2O` + Matched 4-Horizon Loss
# ---------------------------------------------------------------------------


def build_raw_executable_h_o2o_and_4horizon_targets(
    *,
    open_adj: np.ndarray,
    close_adj: np.ndarray,
    active_mask: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    traded_mask: np.ndarray | None = None,
    dlret: np.ndarray | None = None,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    clip_o2o: float = 0.50,
    clip_aux: float = 1.50,
) -> dict[str, np.ndarray]:
    """Construct raw executable `H_O2O = O_{t+2}/O_{t+1} - 1` (`+ dlret`) & `[5, 10, 21]` targets.

    Strictly separates raw executable `H_O2O` from beta-hedged `panels/US/target_y` (`T55-AUD-02`),
    enforces NO `t+1` fallback on `H_O2O` maturity (`mat_days[:, 0] == days[t + 2]`), enforces
    strict Mode-A `<= max_allowed_epoch_day < 19723`, checks both entry (`t+1`) & exit (`t+2`)
    tradability when `traded_mask` is supplied, and incorporates terminal `dlret` on delistings.
    """
    days = np.asarray(session_days, dtype=np.int64).reshape(-1)
    op = np.asarray(open_adj, dtype=np.float64)
    cl = np.asarray(close_adj, dtype=np.float64)
    act = np.asarray(active_mask, dtype=bool)
    t_len, n_a = int(op.shape[0]), int(op.shape[1])
    if days.size != t_len or cl.shape != op.shape or act.shape != op.shape:
        raise ValueError("Shape mismatch in build_raw_executable_h_o2o_and_4horizon_targets")
    if t_len > 0 and (
        int(np.max(days)) >= MODE_B_EPOCH_DAY or int(np.max(days)) > int(max_allowed_epoch_day)
    ):
        raise ValueError(
            f"SEAL_BREACH: max(session_days)={int(np.max(days))} exceeds {max_allowed_epoch_day}"
        )
    trd = np.asarray(traded_mask, dtype=bool) if traded_mask is not None else act
    if trd.shape != act.shape:
        raise ValueError("traded_mask shape mismatch")
    dlr = np.asarray(dlret, dtype=np.float64) if dlret is not None else None
    if dlr is not None and dlr.shape != op.shape:
        raise ValueError("dlret shape mismatch")

    eps = 1e-8
    y_h4 = np.zeros((t_len, n_a, 4), dtype=np.float32)
    valid_h4 = np.zeros((t_len, n_a, 4), dtype=bool)
    mat_days_h4 = np.full((t_len, 4), MODE_B_EPOCH_DAY, dtype=np.int64)

    # Horizon 0: Raw executable H_O2O = O_{t+2} / O_{t+1} - 1 (exact maturity = days[t+2]!)
    for t in range(t_len - 2):
        if int(days[t + 2]) - int(days[t]) > 30:
            # Never bridge across > 30d reserve gap (2005 -> 2010)!
            continue
        o_en = op[t + 1]
        o_ex = op[t + 2]
        ok_en = act[t] & act[t + 1] & trd[t + 1] & np.isfinite(o_en) & (o_en > eps)
        ok_ex = ok_en & act[t + 2] & trd[t + 2] & np.isfinite(o_ex) & (o_ex > eps)
        o_en_s = np.where(ok_ex, o_en, 1.0)
        o_ex_s = np.where(ok_ex, o_ex, 1.0)
        ret_o2o = np.clip((o_ex_s / o_en_s) - 1.0, -float(clip_o2o), float(clip_o2o))
        ok = ok_ex
        if dlr is not None:
            # Terminal delisting return when entered at O_{t+1} and exited via delist before O_{t+2}
            dl_v = dlr[t + 1]
            ok_dl = ok_en & (~act[t + 2]) & np.isfinite(dl_v)
            if np.any(ok_dl):
                ret_dl = np.clip(dl_v, -1.0, float(clip_o2o))
                ret_o2o = np.where(ok_dl, ret_dl, ret_o2o)
                ok = ok | ok_dl
        y_h4[t, :, 0] = np.where(ok, ret_o2o, 0.0).astype(np.float32)
        valid_h4[t, :, 0] = ok
        mat_days_h4[t, 0] = int(days[t + 2])

    # Auxiliary horizons 1, 2, 3 -> {5, 10, 21} executable open-to-open `O_{t+1+h}/O_{t+1} - 1`
    for h_idx, h_days in ((1, 5), (2, 10), (3, 21)):
        for t in range(t_len - 1 - h_days):
            t_ex = t + 1 + h_days
            # Guard against bridging > 30d reserve gap inside [t..t_ex]
            if int(days[t_ex]) - int(days[t]) > max(45, 3 * h_days):
                continue
            o_en = op[t + 1]
            o_ex = op[t_ex]
            ok = (
                act[t]
                & act[t + 1]
                & act[t_ex]
                & trd[t + 1]
                & trd[t_ex]
                & np.isfinite(o_en)
                & np.isfinite(o_ex)
                & (o_en > eps)
                & (o_ex > eps)
            )
            o_en_s = np.where(ok, o_en, 1.0)
            o_ex_s = np.where(ok, o_ex, 1.0)
            ret_h = np.clip((o_ex_s / o_en_s) - 1.0, -float(clip_aux), float(clip_aux))
            y_h4[t, :, h_idx] = np.where(ok, ret_h, 0.0).astype(np.float32)
            valid_h4[t, :, h_idx] = ok
            mat_days_h4[t, h_idx] = int(days[t_ex])

    return {
        "y_h4": y_h4,
        "valid_h4": valid_h4,
        "mat_days_h4": mat_days_h4,
    }


def compute_two_stratum_kish_weights(
    adv_usd: Tensor,
    valid_mask: Tensor,
    *,
    core_k: int = 500,
    tail_budget_max: float = 0.10,
) -> Tensor:
    """Two-stratum core/tail loss weights (`#626 §23.1`), `0` host syncs, Kish `617.02` at `15k`.

    - Top `core_k` valid assets by contemporaneous causal `adv_usd` share total weight `1 - pi_t`.
    - Remaining `n_tail` valid assets share weight `pi_t = tail_budget_max * min(1, n_tail/core_k)`.
    - Normalized so `sum_i w_i == n_valid` (exact `1.0` everywhere when `n_valid <= core_k`).
    """
    dev = adv_usd.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        vm = valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        adv = adv_usd.to(device=dev, dtype=torch.float64).reshape(-1)
        n = int(adv.shape[0])
        if n == 0:
            return torch.zeros((0,), device=dev, dtype=torch.float64)
        ok = vm & torch.isfinite(adv) & (adv >= 0.0)
        n_val = ok.to(dtype=torch.float64).sum()
        # Tie-symmetric Top-K threshold (`0-ULP` `B01` permutation invariance, `0` host syncs!)
        key = torch.where(ok, adv, torch.full_like(adv, -1.0e30))
        k_int = max(1, int(core_k))
        if n <= k_int:
            is_core = ok
            is_tail = torch.zeros_like(ok)
        else:
            sorted_vals, _ = torch.sort(key, dim=0, descending=True)
            kth_val = sorted_vals[k_int - 1]
            is_core = ok & (key >= kth_val)
            is_tail = ok & (~is_core)
        k_core_f = float(k_int)
        n_core = is_core.to(dtype=torch.float64).sum().clamp_min(1.0)
        n_tail = is_tail.to(dtype=torch.float64).sum()
        has_tail = n_tail > 0.5

        pi_t = torch.where(
            has_tail,
            float(tail_budget_max) * (n_tail / k_core_f).clamp(0.0, 1.0),
            torch.zeros((), device=dev, dtype=torch.float64),
        )
        # Scale by n_val so sum(w) == n_val (zero LR shift across breadth regimes!)
        w_core = (1.0 - pi_t) * n_val / n_core
        w_tail = torch.where(has_tail, pi_t * n_val / n_tail.clamp_min(1.0), torch.zeros_like(pi_t))
        w_out = torch.where(is_core, w_core, torch.where(is_tail, w_tail, torch.zeros_like(adv)))
        return w_out


def compute_matched_scale_4horizon_channel_a_loss(
    mu_a: Tensor,
    y_raw_h4: Tensor,
    valid_h4: Tensor,
    *,
    sigma_ref: Tensor,
    mat_days_h4: Tensor | None = None,
    actual_train_end_day: int | None = None,
    aux_weights: tuple[float, float, float] = AUX_HORIZON_WEIGHTS_3,
    aux_huber_delta: float = 3.0,
    sample_weights: Tensor | None = None,
) -> Tensor:
    """`T55-AUD-01` matched-scale 4-horizon Channel-A loss (`0` host syncs, FP64 reduction).

    - Standardizes ALL 4 horizons on matched `y_h / (sigma_ref * sqrt(h_k))` (`h_k in {1,5,10,21}`):
      * Horizon 0 (`H_O2O`): unbiased `0.5 * (mu_0 - y_std_0)^2` (immune to `#626 §17` skew bias!)
      * Horizons 1, 2, 3 (`5, 10, 21`): `Huber(delta=3.0)` in true `3.0-sigma` units!
    - Enforces per-horizon maturity guard `mat_days_h4[k] <= actual_train_end_day` when supplied.
    """
    dev = mu_a.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        m64 = mu_a.to(dtype=torch.float64)
        y64 = y_raw_h4.to(device=dev, dtype=torch.float64)
        vm = valid_h4.to(device=dev, dtype=torch.bool)
        if m64.ndim == 1:
            m64 = m64.unsqueeze(-1)
        if y64.ndim == 1:
            y64 = y64.unsqueeze(-1)
        if vm.ndim == 1:
            vm = vm.unsqueeze(-1)

        n_a, n_h = int(m64.shape[0]), min(int(m64.shape[1]), int(y64.shape[1]), 4)
        sig_1d = sigma_ref.to(device=dev, dtype=torch.float64).reshape(n_a).clamp_min(1e-4)

        mat_ok_vec: Tensor | None = None
        if mat_days_h4 is not None and actual_train_end_day is not None:
            md = mat_days_h4.to(device=dev, dtype=torch.int64).reshape(-1)[:n_h]
            mat_ok_vec = md <= int(actual_train_end_day)

        sw = (
            sample_weights.to(device=dev, dtype=torch.float64).reshape(n_a)
            if sample_weights is not None
            else torch.ones((n_a,), device=dev, dtype=torch.float64)
        )
        sw = torch.where(torch.isfinite(sw) & (sw >= 0.0), sw, torch.zeros_like(sw))

        # Horizon 0: strictly proper half_mse in matched `1 / (sigma_ref * sqrt(1))` units (0 H2D!)
        y_std_0 = y64[:, 0] / sig_1d
        ok0 = vm[:, 0] & torch.isfinite(m64[:, 0]) & torch.isfinite(y_std_0)
        if mat_ok_vec is not None:
            ok0 = ok0 & mat_ok_vec[0]
        m0 = torch.where(ok0, m64[:, 0], torch.zeros_like(m64[:, 0]))
        y0 = torch.where(ok0, y_std_0, torch.zeros_like(y_std_0))
        w0 = torch.where(ok0, sw, torch.zeros_like(sw))
        l0_elem = 0.5 * (m0 - y0).square()
        total = (w0 * l0_elem).sum() / w0.sum().clamp_min(1.0)

        # Auxiliary horizons 1..n_h-1: Huber(delta=3.0) in matched `1 / (sigma_ref * sqrt(h))`!
        delta = float(aux_huber_delta)
        for k in range(1, n_h):
            wk_h = float(aux_weights[k - 1])
            if wk_h <= 0.0:
                continue
            inv_scale_k = 1.0 / math.sqrt(float(HORIZON_DAYS_4[k]))
            y_std_k = (y64[:, k] / sig_1d) * inv_scale_k
            okk = vm[:, k] & torch.isfinite(m64[:, k]) & torch.isfinite(y_std_k)
            if mat_ok_vec is not None:
                okk = okk & mat_ok_vec[k]
            mk = torch.where(okk, m64[:, k], torch.zeros_like(m64[:, k]))
            yk = torch.where(okk, y_std_k, torch.zeros_like(y_std_k))
            wk = torch.where(okk, sw, torch.zeros_like(sw))
            diff = (mk - yk).abs()
            hub = torch.where(diff <= delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta))
            has_k = (wk.sum() > 0.5).to(dtype=torch.float64)
            total = total + wk_h * has_k * ((wk * hub).sum() / wk.sum().clamp_min(1.0))

        return total


# ---------------------------------------------------------------------------
# 3. Same-Day Signed `CS-MFR` SSL (`#626 §21`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SameDayCSMFRConfig:
    """Configuration for same-day signed masked feature reconstruction (`#626 §21`)."""

    hidden_dim: int = 128
    target_dim: int = 15
    mask_prob: float = 0.30
    huber_delta: float = 3.0
    loss_weight: float = 0.50
    closure_indices: tuple[int, ...] = CH_A_RETURN_CLOSURE_IDX
    enabled: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.mask_prob < 1.0):
            raise ValueError(f"mask_prob must be in (0, 1); got {self.mask_prob}")
        if not (math.isfinite(self.huber_delta) and self.huber_delta > 0.0):
            raise ValueError(f"huber_delta must be > 0; got {self.huber_delta}")


class SameDaySignedCSMFRHead(nn.Module):
    """Same-day signed masked feature reconstruction with dependency closure (`#626 §21`)."""

    def __init__(self, config: SameDayCSMFRConfig) -> None:
        super().__init__()
        self.config = config
        self.decoder = StrictFP32Linear(config.hidden_dim, config.target_dim, bias=True)
        cl_valid = [int(i) for i in config.closure_indices if 0 <= int(i) < int(config.target_dim)]
        self._closure_tuple: tuple[int, ...] = tuple(cl_valid)
        self._closure_len: int = len(cl_valid)
        self._closure_max_plus1: int = (max(cl_valid) + 1) if cl_valid else 0
        self.register_buffer(
            "_closure_idx",
            torch.tensor(cl_valid, dtype=torch.int64),
            persistent=False,
        )

    def make_masked_inputs(
        self,
        z_a: Tensor,
        *,
        step_seed: int | Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return `(z_a_masked, mask_bool [N, D])` enforcing exact return-closure masking.

        Accepts either a Python `int` or a 0-D GPU/CPU `int64` `Tensor` (`W3B-AUD-2`: static
        `CUDAGraph`-capturable seed with ZERO `aten::nonzero` boolean indexing or host syncs!).
        """
        dev = z_a.device
        n_a, d_a = int(z_a.shape[0]), int(z_a.shape[1])
        if not self.config.enabled or n_a == 0 or d_a == 0:
            return z_a, torch.zeros((n_a, d_a), device=dev, dtype=torch.bool)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Stateless non-linear bit-mixed uniform in [0, 1) (0 syncs, 0 RNG mutation!)
            r_idx = torch.arange(n_a, device=dev, dtype=torch.int64).unsqueeze(1)
            c_idx = torch.arange(d_a, device=dev, dtype=torch.int64).unsqueeze(0)
            if isinstance(step_seed, Tensor):
                seed_term: Any = step_seed.to(device=dev, dtype=torch.int64).reshape(()) * 97531
            else:
                seed_term = int(step_seed) * 97531
            z_h = (r_idx * 1315423911 + c_idx * 2654435761 + seed_term) & 0xFFFFFFFF
            z_h = ((z_h ^ (z_h >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
            z_h = ((z_h ^ (z_h >> 15)) * 0x846CA68B) & 0xFFFFFFFF
            h_val = (z_h ^ (z_h >> 16)) & 0xFFFF
            u_mat = h_val.to(dtype=torch.float32) / 65536.0
            mask = u_mat < float(self.config.mask_prob)
            # Dependency closure with ZERO dynamic boolean `aten::nonzero` (W3B-AUD-2a!)
            if self._closure_len >= 2 and d_a >= self._closure_max_plus1:
                idx_t: Tensor = self._closure_idx
                any_cl = mask.index_select(1, idx_t).any(dim=1, keepdim=True)
                mask = mask.index_copy(1, idx_t, any_cl.expand(n_a, self._closure_len))
            elif self._closure_len >= 2:
                sub_cl = [i for i in self._closure_tuple if i < d_a]
                if len(sub_cl) >= 2:
                    idx_sub = torch.tensor(sub_cl, device=dev, dtype=torch.int64)
                    any_cl = mask.index_select(1, idx_sub).any(dim=1, keepdim=True)
                    mask = mask.index_copy(1, idx_sub, any_cl.expand(n_a, len(sub_cl)))
            z_masked = torch.where(mask, torch.zeros_like(z_a), z_a)
            return z_masked, mask

    def compute_loss(
        self,
        h_rep: Tensor,
        z_a_clean: Tensor,
        mask_bool: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute signed Huber(`delta=3.0`) reconstruction loss strictly on masked finite cells."""
        dev = h_rep.device
        if not self.config.enabled:
            return torch.zeros((), device=dev, dtype=torch.float64)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pred = self.decoder(h_rep).to(dtype=torch.float64)
            d_t = min(int(pred.shape[1]), int(z_a_clean.shape[1]), int(mask_bool.shape[1]))
            p64 = pred[:, :d_t]
            t64 = z_a_clean.to(device=dev, dtype=torch.float64)[:, :d_t]
            m_b = mask_bool.to(device=dev, dtype=torch.bool)[:, :d_t]
            ok = m_b & torch.isfinite(p64) & torch.isfinite(t64)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev, dtype=torch.bool).reshape(-1, 1)
                ok = ok & vm
            p_s = torch.where(ok, p64, torch.zeros_like(p64))
            t_s = torch.where(ok, t64, torch.zeros_like(t64))
            diff = (p_s - t_s).abs()
            delta = float(self.config.huber_delta)
            hub = torch.where(diff <= delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta))
            cnt = ok.to(dtype=torch.float64).sum()
            has_ok = (cnt > 0.5).to(dtype=torch.float64)
            return (
                float(self.config.loss_weight)
                * has_ok
                * (torch.where(ok, hub, torch.zeros_like(hub)).sum() / cnt.clamp_min(1.0))
            )


def compute_primal_cov_rank_floor_loss(
    h_rep: Tensor,
    *,
    valid_mask: Tensor | None = None,
    std_floor: float = 0.5,
    cov_weight: float = 0.04,
    var_weight: float = 0.10,
) -> Tensor:
    """`O(N D^2)` `[D, D]` primal covariance rank-floor regularizer (`#626 §20`, `0` `[N,N]`!).

    Prevents representation collapse in Stage-1 SSL (`CS-MFR`) while staying strictly linear
    in `N` up to `N = 15,000` (`[D, D]` matrix only, `0` host syncs, strict FP64 reduction).
    """
    dev = h_rep.device
    n_a, d_h = int(h_rep.shape[0]), int(h_rep.shape[1])
    if n_a < 4 or d_h < 2:
        return torch.zeros((), device=dev, dtype=torch.float64)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        h64 = h_rep.to(dtype=torch.float64)
        ok = torch.isfinite(h64).all(dim=-1)
        if valid_mask is not None:
            ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        w = ok.to(dtype=torch.float64)
        cnt = w.sum()
        has_enough = (cnt >= 4.0).to(dtype=torch.float64)
        h_s = torch.where(ok.unsqueeze(-1), h64, torch.zeros_like(h64))
        mu = h_s.sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)
        hc = torch.where(ok.unsqueeze(-1), h_s - mu, torch.zeros_like(h_s))
        denom = (cnt - 1.0).clamp_min(1.0)
        # `[D, D]` primal covariance (NEVER `[N, N]`!)
        cov = (hc.T @ hc) / denom
        diag_var = torch.diagonal(cov, dim1=-2, dim2=-1)
        std_d = torch.sqrt(diag_var.clamp_min(1e-8))
        var_loss = F.relu(float(std_floor) - std_d).mean()
        off_sq = cov.square().sum() - diag_var.square().sum()
        cov_loss = off_sq / float(d_h * (d_h - 1))
        return has_enough * (float(var_weight) * var_loss + float(cov_weight) * cov_loss)


class ForwardVolLiqAuxHead(nn.Module):
    """Causal `forward_vol_liq` SSL head (`#626 §20`, matured-only, Huber `3.0`, `0` syncs)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        out_dim: int = 2,
        huber_delta: float = 3.0,
        loss_weight: float = 0.20,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.loss_weight = float(loss_weight)
        self.enabled = bool(enabled)
        self.proj = StrictFP32Linear(int(hidden_dim), int(out_dim), bias=True)

    def compute_loss(
        self,
        h_rep: Tensor,
        target_vol_liq: Tensor,
        *,
        valid_mask: Tensor | None = None,
        mat_day: int | None = None,
        mat_day_tensor: Tensor | None = None,
        actual_train_end_day: int | None = None,
    ) -> Tensor:
        dev = h_rep.device
        if not self.enabled or int(h_rep.shape[0]) == 0:
            return torch.zeros((), device=dev, dtype=torch.float64)
        if (
            mat_day is not None
            and actual_train_end_day is not None
            and int(mat_day) > int(actual_train_end_day)
        ):
            return torch.zeros((), device=dev, dtype=torch.float64)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pred = self.proj(h_rep).to(dtype=torch.float64)
            targ = target_vol_liq.to(device=dev, dtype=torch.float64)
            d_t = min(int(pred.shape[1]), int(targ.shape[1]))
            p64 = pred[:, :d_t]
            t64 = targ[:, :d_t]
            ok = torch.isfinite(p64) & torch.isfinite(t64)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1, 1)
            diff = (
                torch.where(ok, p64, torch.zeros_like(p64))
                - torch.where(ok, t64, torch.zeros_like(t64))
            ).abs()
            d_h = float(self.huber_delta)
            hub = torch.where(diff <= d_h, 0.5 * diff * diff, d_h * (diff - 0.5 * d_h))
            cnt = ok.to(dtype=torch.float64).sum()
            has_ok = (cnt > 0.5).to(dtype=torch.float64)
            if mat_day_tensor is not None and actual_train_end_day is not None:
                mat_ok = (
                    mat_day_tensor.to(device=dev, dtype=torch.int64).reshape(())
                    <= int(actual_train_end_day)
                ).to(dtype=torch.float64)
                has_ok = has_ok * mat_ok
            return (
                float(self.loss_weight)
                * has_ok
                * (torch.where(ok, hub, torch.zeros_like(hub)).sum() / cnt.clamp_min(1.0))
            )


# ---------------------------------------------------------------------------
# 4. `F5` Parameter-Free 8-Bin `PLE-Q` + Wired QR-TabM Channel-A Head (`§24`)
# ---------------------------------------------------------------------------


def compute_ple_q_8bin_embeddings(
    x_num: Tensor,
    *,
    n_bins: int = 8,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
) -> Tensor:
    """Parameter-free 8-bin percentile `PLE-Q`: `E_j(u) = clip(8*u - j, 0, 1)` (`#626 §24.1`).

    Strict FP32/FP64 (zero PTX approx trig, `0` host syncs), exact `sum_j E_j(u) == n_bins * u`,
    and exact `0-ULP` FM-8 isolated when `fm8_partition_ids` is provided!
    """
    dev = x_num.device
    n_a, d_in = int(x_num.shape[0]), int(x_num.shape[1])
    k_bins = int(n_bins)
    if n_a == 0 or d_in == 0:
        return torch.zeros((n_a, d_in * k_bins), device=dev, dtype=torch.float32)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x64 = x_num.to(dtype=torch.float64)
        ok = torch.isfinite(x64)
        if valid_mask is not None:
            ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(n_a, 1)

        arange_col = (
            torch.arange(1, n_a + 1, device=dev, dtype=torch.float64).unsqueeze(1).expand(n_a, d_in)
        )

        def _exact_midrank_u(vals: Tensor, mask_m: Tensor) -> Tensor:
            # Exact tie-symmetric midrank in two stable sorts (`0-ULP` B01 invariant, `0` syncs!):
            # For m tied copies at 1-based [a..b], asc gives a+i & asc(-x) gives (cnt - b + 1) + i,
            # so `0.5 * (r_asc + cnt + 1 - r_desc) == (a + b) / 2` exactly!
            cnt_m = mask_m.to(dtype=torch.float64).sum(dim=0, keepdim=True)
            key_asc = torch.where(mask_m, vals, torch.full_like(vals, 1.0e30))
            key_desc = torch.where(mask_m, -vals, torch.full_like(vals, 1.0e30))
            ord_asc = torch.argsort(key_asc, dim=0, stable=True)
            ord_desc = torch.argsort(key_desc, dim=0, stable=True)
            rk_asc = torch.empty((n_a, d_in), device=dev, dtype=torch.float64)
            rk_desc = torch.empty((n_a, d_in), device=dev, dtype=torch.float64)
            rk_asc.scatter_(0, ord_asc, arange_col)
            rk_desc.scatter_(0, ord_desc, arange_col)
            mid_rk = 0.5 * (rk_asc + (cnt_m + 1.0 - rk_desc))
            return mid_rk / (cnt_m + 1.0)

        if fm8_partition_ids is not None:
            # FM-8 isolated exact-midrank percentiles (0 syncs, 0-ULP cross-partition isolation!)
            pid = fm8_partition_ids.to(device=dev, dtype=torch.int64).reshape(n_a, 1)
            valid_p = pid >= 0
            ok = ok & valid_p
            x_s = torch.where(ok, x64, torch.zeros_like(x64))
            u_all = torch.full((n_a, d_in), 0.5, device=dev, dtype=torch.float64)
            for p_code in range(9):
                pm = ok & (pid == p_code)
                u_p = _exact_midrank_u(x_s, pm)
                u_all = torch.where(pm, u_p, u_all)
        else:
            x_s = torch.where(ok, x64, torch.zeros_like(x64))
            u_all = torch.where(ok, _exact_midrank_u(x_s, ok), torch.full_like(x64, 0.5))

        j_edges = torch.arange(k_bins, device=dev, dtype=torch.float64).view(1, 1, k_bins)
        emb = (float(k_bins) * u_all.unsqueeze(-1) - j_edges).clamp(0.0, 1.0)
        emb = torch.where(ok.unsqueeze(-1), emb, torch.zeros_like(emb))
        return emb.reshape(n_a, d_in * k_bins).to(dtype=torch.float32)


class F5PLEQNumericResidual(nn.Module):
    """Zero-initialized strict-FP32 8-bin `PLE-Q` residual adapter for `F5` core (`#626 §24.1`)."""

    def __init__(self, in_num_dim: int, hidden_dim: int, *, n_bins: int = 8) -> None:
        super().__init__()
        self.in_num_dim = int(in_num_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_bins = int(n_bins)
        self.proj = StrictFP32Linear(
            self.in_num_dim * self.n_bins, self.hidden_dim, bias=False, zero_init=True
        )

    def forward(
        self,
        h: Tensor,
        x_num: Tensor | None,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        if x_num is None or int(x_num.shape[0]) != int(h.shape[0]):
            return h
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            xn = x_num.to(device=h.device, dtype=torch.float32)
            d = int(xn.shape[1])
            if d > self.in_num_dim:
                xn = xn[:, : self.in_num_dim]
            elif d < self.in_num_dim:
                xn = F.pad(xn, (0, self.in_num_dim - d))
            ple = compute_ple_q_8bin_embeddings(
                xn, n_bins=self.n_bins, fm8_partition_ids=fm8_partition_ids
            )
            return h + self.proj(ple).to(dtype=h.dtype)


def attach_f5_ple_q_numeric_residual(
    model_f5: nn.Module,
    *,
    in_num_dim: int = 16,
    hidden_dim: int = 128,
    n_bins: int = 8,
    enabled: bool = True,
) -> Any | None:
    """Attach `F5PLEQNumericResidual` onto `F5.core.fusion_norm` (`0-ULP` OFF when disabled)."""
    if not enabled:
        return None
    core = getattr(model_f5, "core", None)
    fnorm = getattr(core, "fusion_norm", None) if core is not None else None
    if not isinstance(fnorm, nn.Module):
        raise AttributeError("F5 model missing core.fusion_norm for PLE-Q attachment")
    ref_p = next(model_f5.parameters())
    ple_mod = F5PLEQNumericResidual(in_num_dim, hidden_dim, n_bins=n_bins).to(
        device=ref_p.device, dtype=torch.float32
    )
    model_f5.add_module("_v15_f5_ple_q_residual", ple_mod)

    stash_x: list[Tensor | None] = [None]
    stash_fm8: list[Tensor | None] = [None]

    def _pre_f5(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        b = args[0] if args else kwargs.get("batch")
        if isinstance(b, Mapping):
            px = b.get("prices")
            stash_x[0] = px if isinstance(px, Tensor) else None
            fm = b.get("fm8_partition_id", b.get("fm8_partition_ids"))
            stash_fm8[0] = fm if isinstance(fm, Tensor) else None
        else:
            stash_x[0] = None
            stash_fm8[0] = None

    def _post_f5(_mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
        stash_x[0] = None
        stash_fm8[0] = None

    def _post_fnorm(_mod: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
        if not isinstance(out, Tensor) or stash_x[0] is None:
            return out
        return ple_mod(out, stash_x[0], fm8_partition_ids=stash_fm8[0])

    handles = [
        model_f5.register_forward_pre_hook(_pre_f5, with_kwargs=True),
        model_f5.register_forward_hook(_post_f5),
        fnorm.register_forward_hook(_post_fnorm),
    ]

    class _PLEHandle:
        module = ple_mod

        def remove(self) -> None:
            stash_x[0] = None
            stash_fm8[0] = None
            for h in handles:
                h.remove()
            if hasattr(model_f5, "_v15_f5_ple_q_residual"):
                delattr(model_f5, "_v15_f5_ple_q_residual")

    return _PLEHandle()


@dataclass(frozen=True)
class F5WiredQRTabMConfig:
    """Configuration for `F5` wired QR-TabM Channel-A head (`#626 §24.2` + `T55-AUD-03`)."""

    dim_a: int
    n_horizons: int = 4
    k_members: int = 4
    bottleneck: int = 48
    seed: int = 42
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.dim_a < 1 or self.n_horizons < 1 or self.k_members < 2 or self.bottleneck < 4:
            raise ValueError(f"Invalid F5WiredQRTabMConfig: {self}")


class F5WiredQRTabMChannelAHead(nn.Module):
    """QR-initialized `K`-member BatchEnsemble Channel-A head closing `T55-AUD-03` (`#629`).

    Emits `mu_a_members [N, K, H]` AND exact `mu_a == mu_a_members.mean(dim=1)` directly inside
    `F5`'s Channel-A path (`0`-XOR isolated from Channel B/C!), supporting individual per-member
    supervision `L_mem = (1/K) sum_k L_A(mu_k, y)` (`#626 §24.2`).
    """

    def __init__(self, config: F5WiredQRTabMConfig) -> None:
        super().__init__()
        self.config = config
        self.k = int(config.k_members)
        self.n_horizons = int(config.n_horizons)
        self.w1 = nn.Parameter(torch.empty((config.bottleneck, config.dim_a), dtype=torch.float32))
        self.r1 = nn.Parameter(torch.empty((self.k, config.dim_a), dtype=torch.float32))
        self.s1 = nn.Parameter(torch.ones((self.k, config.bottleneck), dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros((self.k, config.bottleneck), dtype=torch.float32))
        self.w2 = nn.Parameter(
            torch.empty((self.n_horizons, config.bottleneck), dtype=torch.float32)
        )
        self.r2 = nn.Parameter(torch.empty((self.k, config.bottleneck), dtype=torch.float32))
        self.s2 = nn.Parameter(torch.ones((self.k, self.n_horizons), dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros((self.k, self.n_horizons), dtype=torch.float32))

        gen = torch.Generator(device="cpu").manual_seed(int(config.seed))
        with torch.no_grad():
            bound1 = 1.0 / math.sqrt(float(max(config.dim_a, 1)))
            self.w1.copy_(
                (torch.rand((config.bottleneck, config.dim_a), generator=gen) * 2.0 - 1.0) * bound1
            )
            bound2 = 0.02 / math.sqrt(float(max(config.bottleneck, 1)))
            self.w2.copy_(
                (torch.rand((self.n_horizons, config.bottleneck), generator=gen) * 2.0 - 1.0)
                * bound2
            )
            # Exact QR-orthogonalized member rank-1 perturbation vectors centered around 1.0!
            g1 = torch.randn((config.dim_a, self.k), generator=gen, dtype=torch.float64)
            q1, _ = torch.linalg.qr(g1, mode="reduced")  # [dim_a, K], orthonormal columns
            self.r1.copy_((1.0 + 0.15 * math.sqrt(float(config.dim_a)) * q1.T).to(torch.float32))
            g2 = torch.randn((config.bottleneck, self.k), generator=gen, dtype=torch.float64)
            q2, _ = torch.linalg.qr(g2, mode="reduced")
            self.r2.copy_(
                (1.0 + 0.15 * math.sqrt(float(config.bottleneck)) * q2.T).to(torch.float32)
            )

    def forward(self, x_a: Tensor, *, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return `(mu_a [N, H], mu_a_members [N, K, H])` with exact `mu_a == mean_k`."""
        dev = x_a.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xa32 = x_a.to(dtype=torch.float32)
            ok = torch.isfinite(xa32).all(dim=-1, keepdim=True)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1, 1)
            xa_s = torch.where(ok, xa32, torch.zeros_like(xa32))
            x_k = xa_s.unsqueeze(1).expand(-1, self.k, -1)  # [N, K, D_a]
            h_k = F.silu(
                F.linear(x_k * self.r1.unsqueeze(0), self.w1, None) * self.s1.unsqueeze(0)
                + self.b1.unsqueeze(0)
            )
            raw_k = F.linear(h_k * self.r2.unsqueeze(0), self.w2, None) * self.s2.unsqueeze(
                0
            ) + self.b2.unsqueeze(0)
            members = torch.where(ok.unsqueeze(-1), raw_k, torch.zeros_like(raw_k))
            mu_mean = members.mean(dim=1)
            return mu_mean, members


# ---------------------------------------------------------------------------
# 5. `F4` Pre-Gather Eligible 8-Tool Execution (`#626 §25.3` + `T55-AUD-05`)
# ---------------------------------------------------------------------------


class _SparseTopKToolBasisProjectionFn(torch.autograd.Function):
    """Chunked, deterministic, `CUDAGraph`-safe sparse top-K tool basis projection (`W3B-AUD-3`).

    Computes `out[n, k, m] = sum_r h_low[n, r] * t_in[top_idx[n, k], r, m]` WITHOUT ever
    materializing or saving the `[N, K, R, R]` tensor (`117 MiB` bloat at `N=15,000`!).
    Saves ONLY `(h_low [N, R], t_in [T, R, R], top_idx [N, K])` (`< 2 MiB` at `N=15,000`),
    uses `chunk=256` ephemeral buffers (`~2 MiB` peak), and computes `grad_t` via scatter-free
    one-hot contraction (`0` `atomicAdd`, 100% `torch.use_deterministic_algorithms(True)` safe!).
    """

    @staticmethod
    def forward(
        ctx: Any,
        h_low: Tensor,
        t_in: Tensor,
        top_idx: Tensor,
        chunk_size: int = 256,
    ) -> Tensor:
        n_a = int(h_low.shape[0])
        k_top = int(top_idx.shape[1])
        r_dim = int(t_in.shape[2])
        c_sz = max(1, int(chunk_size))
        ctx.save_for_backward(h_low, t_in, top_idx)
        ctx.chunk_size = c_sz
        out = torch.empty((n_a, k_top, r_dim), device=h_low.device, dtype=h_low.dtype)
        for s in range(0, n_a, c_sz):
            e = min(s + c_sz, n_a)
            w_c = t_in[top_idx[s:e]]  # [C, K, R, R] ephemeral (~2 MiB max)
            out[s:e] = torch.einsum("cr,ckrm->ckm", h_low[s:e], w_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
        h_low, t_in, top_idx = ctx.saved_tensors
        c_sz = int(ctx.chunk_size)
        n_a = int(h_low.shape[0])
        num_tools = int(t_in.shape[0])
        need_h = bool(ctx.needs_input_grad[0])
        need_t = bool(ctx.needs_input_grad[1])
        grad_h = torch.empty_like(h_low) if need_h else None
        grad_t = torch.zeros_like(t_in) if need_t else None
        for s in range(0, n_a, c_sz):
            e = min(s + c_sz, n_a)
            idx_c = top_idx[s:e]
            go_c = grad_out[s:e]
            if grad_h is not None:
                w_c = t_in[idx_c]  # [C, K, R, R] ephemeral
                grad_h[s:e] = torch.einsum("ckm,ckrm->cr", go_c, w_c)
            if grad_t is not None:
                # Scatter-free deterministic GEMM accumulation (`0` atomicAdd, `0.75 MiB` temp!)
                m_c = F.one_hot(idx_c, num_classes=num_tools).to(dtype=go_c.dtype)  # [C, K, T]
                go_t = torch.einsum("ckm,ckt->ctm", go_c, m_c)  # [C, T, R]
                grad_t.add_(torch.einsum("cr,ctm->trm", h_low[s:e], go_t))
        return grad_h, grad_t, None, None


def sparse_topk_tool_basis_project(
    h_low: Tensor,
    t_in: Tensor,
    top_idx: Tensor,
    *,
    chunk_size: int = 256,
) -> Tensor:
    """Chunked sparse top-K tool basis projection (`W3B-AUD-3`, true `4x` VRAM cut!)."""
    out = _SparseTopKToolBasisProjectionFn.apply(h_low, t_in, top_idx, int(chunk_size))
    if not isinstance(out, Tensor):
        raise RuntimeError("sparse_topk_tool_basis_project returned non-Tensor")
    return out


def attach_f4_pregather_eligible_8tool_upgrade(
    model_f4: nn.Module,
    *,
    enabled: bool = True,
) -> Any | None:
    """Replace `F4`'s dense `[N, 32, R]` tool expansion with pre-gathered `[N, K, R]` (`4x` cut!).

    - Centers & bounds tool logits (`tool_logits - mean(tool_logits)` clamped `[-10, 10]`).
    - Pre-gathers ONLY `top_k=8` selected tools BEFORE projecting `h_low` through `tool_basis_in`
      -> exact `4.00x` smaller intermediate tensor (`[N, 8, R]` vs `[N, 32, R]`, ZERO `u_all`!).
    - Eliminates the `0.02` eval dense residual leak (`dense_gain_bridge = 0` — zero hidden dense
      tool compute during training or evaluation!).
    - `0-ULP` reversible via `.remove()` and `enabled=False` no-op!
    """
    if not enabled:
        return None
    arsenal = getattr(model_f4, "massive_tool_arsenal_32", None)
    if arsenal is None:
        raise AttributeError("F4 model missing massive_tool_arsenal_32")

    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        NUM_ARSENAL_DOMAINS,
        NUM_ARSENAL_TOOLS,
        _as_dev_dtype,
        _build_fm8_part_weights,
        _calc_dtype,
        _extract_fm8_partition_ids,
        _nf_asof_bool,
        _no_autocast,
        _resolve_named_features,
        _sanitize,
    )

    orig_forward = arsenal.forward

    def _pregather_forward(
        h: Tensor,
        *,
        batch: Mapping[str, Any] | None = None,
        context: Tensor | None = None,
        prev_alpha: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
        update_balance_bias: bool = True,
        update_domain_inertia: bool = True,
        return_inertia_state: bool = False,
        v15_coupling_enabled: bool = False,
        session_cache: dict[str, Any] | None = None,
        compute_readout_heads: bool = True,
        named_features: Any | None = None,
    ) -> dict[str, Tensor]:
        orig_dt = h.dtype
        dev = h.device
        cd = _calc_dtype(orig_dt)
        n = int(h.shape[0])
        if n == 0:
            return orig_forward(
                h,
                batch=batch,
                context=context,
                prev_alpha=prev_alpha,
                fm8_partition_id=fm8_partition_id,
                update_balance_bias=update_balance_bias,
                update_domain_inertia=update_domain_inertia,
                return_inertia_state=return_inertia_state,
                v15_coupling_enabled=v15_coupling_enabled,
                session_cache=session_cache,
                compute_readout_heads=compute_readout_heads,
                named_features=named_features,
            )

        with _no_autocast(dev):
            nf = _resolve_named_features(batch, named_features)
            hc_raw = _as_dev_dtype(h, dev, cd)
            fin_row = torch.isfinite(hc_raw).all(dim=-1)
            asof_b = _nf_asof_bool(nf, n, dev, cd)
            if asof_b is not None:
                fin_row = fin_row & asof_b
            w_row = fin_row.to(dtype=cd).unsqueeze(-1)
            hc = torch.where(torch.isfinite(hc_raw), hc_raw, 0.0)
            if asof_b is not None:
                hc = torch.where(asof_b.unsqueeze(-1), hc, 0.0)

            z0 = torch.zeros((), device=dev, dtype=cd)
            o1 = torch.ones((), device=dev, dtype=cd)
            fm8_pid = fm8_partition_id
            if fm8_pid is None:
                fm8_pid = _extract_fm8_partition_ids(batch, expected_n=n)
            pm = _build_fm8_part_weights(fm8_pid, w_row, arsenal.signal_bank.fm8_part_ids_buf)
            pm_b2 = (pm > 0.5) if pm is not None else None
            pm_b3_t = pm_b2.unsqueeze(-1) if pm_b2 is not None else None

            ctx_src = context
            if ctx_src is None and isinstance(batch, Mapping):
                c_cand = batch.get("high_snr_context", batch.get("context"))
                if isinstance(c_cand, Tensor):
                    ctx_src = c_cand
            if ctx_src is not None and int(ctx_src.shape[0]) == n and ctx_src.ndim >= 2:
                ctx_f = _sanitize(_as_dev_dtype(ctx_src, dev, cd), 0.0, clip=8.0)
                c_in = int(ctx_f.shape[-1])
                if c_in >= arsenal.context_dim:
                    ctx_r = ctx_f[:, : arsenal.context_dim]
                else:
                    ctx_r = torch.cat(
                        (ctx_f, torch.zeros((n, arsenal.context_dim - c_in), device=dev, dtype=cd)),
                        dim=-1,
                    )
            else:
                ctx_r = torch.zeros((n, arsenal.context_dim), device=dev, dtype=cd)

            sig_32 = arsenal.signal_bank(
                hc,
                batch=batch,
                prev_alpha=prev_alpha,
                fm8_partition_id=fm8_pid,
                v15_coupling_enabled=v15_coupling_enabled,
                named_features=nf,
            ).to(device=dev, dtype=cd)
            act_m = _as_dev_dtype(arsenal.active_tool_mask, dev, cd)
            if arsenal.has_tool_subset:
                sig_32 = sig_32 * act_m.unsqueeze(0)
            has_any_active = act_m.sum() > 0.5
            if pm is not None:
                valid_fm8_row = pm.sum(dim=-1) > 0.5
                abstain_row = (~fin_row) | (~has_any_active) | (~valid_fm8_row)
                row_keep = w_row * valid_fm8_row.to(dtype=cd).unsqueeze(-1)
            else:
                abstain_row = (~fin_row) | (~has_any_active)
                row_keep = w_row
            w_eff_row = torch.where(abstain_row.unsqueeze(-1), z0, w_row)
            pm_eff = pm * w_eff_row if pm is not None else None

            # Midpoint-shifted LayerNorm (exact parity with live MassiveQuantToolArsenal32)
            hc_mid = 0.5 * (
                hc.detach().amin(dim=-1, keepdim=True) + hc.detach().amax(dim=-1, keepdim=True)
            )
            hc_sh = hc - hc_mid
            s_hc_row = hc_sh.detach().abs().amax(dim=-1, keepdim=True)
            s_hc_norm = torch.where(s_hc_row > 1e4, s_hc_row, o1)
            hc_u = hc_sh / s_hc_norm
            hc_u_c = hc_u - hc_u.mean(dim=-1, keepdim=True)
            hc_u_var = (hc_u_c * hc_u_c).mean(dim=-1, keepdim=True)
            eps_hc_u = ((float(arsenal.h_norm.eps) / s_hc_norm) / s_hc_norm).clamp_min(1e-30)
            h_n = hc_u_c * torch.rsqrt(hc_u_var + eps_hc_u)
            if arsenal.h_norm.weight is not None:
                h_n = h_n * _as_dev_dtype(arsenal.h_norm.weight, dev, cd)
            if arsenal.h_norm.bias is not None:
                h_n = h_n + _as_dev_dtype(arsenal.h_norm.bias, dev, cd)

            dom_sig = sig_32.reshape(n, NUM_ARSENAL_DOMAINS, 4).mean(dim=-1)
            w_denom = w_row.sum().clamp_min(1.0)
            has_v = (w_row.sum() > 0.5).to(dtype=cd)

            # Centered bounded domain + tool router logits (`#626 §25.3`)
            dom_logits = F.linear(
                torch.cat((h_n, ctx_r, dom_sig), dim=-1),
                _as_dev_dtype(arsenal.domain_router.weight, dev, cd),
                _as_dev_dtype(arsenal.domain_router.bias, dev, cd),
            )
            dom_logits = (dom_logits - dom_logits.mean(dim=-1, keepdim=True)).clamp(-10.0, 10.0)
            dom_probs = F.softmax(dom_logits, dim=-1)
            dom_log_prior = torch.log(dom_probs.clamp_min(1e-6)).repeat_interleave(4, dim=-1)

            if pm is None:
                loto_p = _as_dev_dtype(arsenal.grpo_loto_prior_bias, dev, cd).unsqueeze(0)
                bal_b = _as_dev_dtype(arsenal.router_balance_bias, dev, cd).unsqueeze(0)
            else:
                loto_p = torch.where(
                    pm_b3_t,  # type: ignore[arg-type]
                    _as_dev_dtype(arsenal.grpo_loto_prior_bias_fm8, dev, cd).unsqueeze(0),
                    z0,
                ).sum(dim=1)
                bal_b = torch.where(
                    pm_b3_t,  # type: ignore[arg-type]
                    _as_dev_dtype(arsenal.router_balance_bias_fm8, dev, cd).unsqueeze(0),
                    z0,
                ).sum(dim=1)

            raw_tl = (
                F.linear(
                    torch.cat((h_n, ctx_r, sig_32), dim=-1),
                    _as_dev_dtype(arsenal.tool_router.weight, dev, cd),
                    _as_dev_dtype(arsenal.tool_router.bias, dev, cd),
                )
                + 0.5 * dom_log_prior
                + loto_p
            )
            tool_logits = (raw_tl - raw_tl.mean(dim=-1, keepdim=True)).clamp(-10.0, 10.0)
            tool_logits_eff = (
                torch.where(act_m.unsqueeze(0) > 0.5, tool_logits, -1.0e4)
                if arsenal.has_tool_subset
                else tool_logits
            )

            lse = torch.logsumexp(tool_logits_eff, dim=-1)
            w_eff_sum = w_eff_row.sum()
            has_eff = (w_eff_sum > 0.5).to(dtype=cd)
            router_z_loss = (
                has_eff
                * float(arsenal.config.z_loss_weight)
                * ((lse * lse * w_eff_row.squeeze(-1)).sum() / w_eff_sum.clamp_min(1.0))
            )

            # Route FIRST -> Pre-gather ONLY `top_k = 8` tools (ZERO `[N, 32, R]` materialization!)
            _, top_idx = torch.topk(tool_logits_eff + bal_b, k=arsenal.top_k, dim=-1)  # [N, K]
            top_logits = torch.gather(tool_logits_eff, 1, top_idx)  # [N, K]
            w_top = F.softmax(top_logits, dim=-1) * w_eff_row  # [N, K]
            if update_balance_bias and arsenal.training:
                arsenal._update_balance_bias(top_idx.detach(), w_eff_row.detach(), pm=pm_eff)

            h_low = F.silu(
                F.linear(
                    h_n,
                    _as_dev_dtype(arsenal.h_down.weight, dev, cd),
                    _as_dev_dtype(arsenal.h_down.bias, dev, cd),
                )
            )  # [N, R]

            # Chunked PRE-GATHER `top_k` tool projection (`W3B-AUD-3`: ZERO `[N, K, R, R]` bloat!)
            t_in = _as_dev_dtype(arsenal.tool_basis_in, dev, cd)  # [32, R, R]
            t_se = _as_dev_dtype(arsenal.tool_sig_emb, dev, cd)  # [32, R]
            t_bi = _as_dev_dtype(arsenal.tool_bias_in, dev, cd)  # [32, R]
            proj_top = sparse_topk_tool_basis_project(h_low, t_in, top_idx, chunk_size=256)
            sig_top = torch.gather(sig_32, 1, top_idx)  # [N, K]
            u_top = F.silu(proj_top + sig_top.unsqueeze(-1) * t_se[top_idx] + t_bi[top_idx])

            h_top_raw = F.linear(
                u_top,
                _as_dev_dtype(arsenal.tool_up.weight, dev, cd),
                _as_dev_dtype(arsenal.tool_up.bias, dev, cd),
            )  # [N, K, D]
            g_bank = _as_dev_dtype(arsenal.tool_out_gain, dev, cd)  # [32, D]
            h_top = h_top_raw * g_bank[top_idx]

            pc_dt = arsenal.precision_consensus.var_h_proj.weight.dtype
            h_cons, cons_diag = arsenal.precision_consensus(
                h_top if h_top.dtype == pc_dt else h_top.to(dtype=pc_dt),
                router_weights=w_top if w_top.dtype == pc_dt else w_top.to(dtype=pc_dt),
                context=ctx_r if ctx_r.dtype == pc_dt else ctx_r.to(dtype=pc_dt),
            )
            h_cons_c = h_cons.to(dtype=cd)
            ep_delta = cons_diag["epistemic_logvar_delta"].to(dtype=cd)
            ep_var = cons_diag["tool_epistemic_var"].to(dtype=cd)

            # ZERO `0.02` eval dense residual leak (`#626 §25.3`!): strictly sparse top-K consensus!
            ep_damp = 0.5 + 0.5 * torch.sigmoid(-0.25 * ep_delta.unsqueeze(-1))
            h_delta = h_cons_c * ep_damp
            g_blend = torch.tanh(_as_dev_dtype(arsenal.blend_gamma, dev, cd)).unsqueeze(0)
            h_arsenal = (hc + g_blend * h_delta * w_eff_row) * row_keep

            if not compute_readout_heads:
                return dict(
                    h_arsenal=h_arsenal.to(dtype=orig_dt),
                    router_z_loss=router_z_loss.to(dtype=orig_dt),
                )

            pw = _as_dev_dtype(arsenal.tool_probe_w, dev, cd)
            pb = _as_dev_dtype(arsenal.tool_probe_b, dev, cd)
            spec_top = (u_top * pw[top_idx]).sum(dim=-1) + pb[top_idx]  # [N, K]
            spec_alphas = torch.zeros((n, NUM_ARSENAL_TOOLS), device=dev, dtype=cd)
            spec_alphas.scatter_(1, top_idx, spec_top)

            a_scale = torch.tanh(_as_dev_dtype(arsenal.alpha_scale, dev, cd))
            probe_blend = (spec_top * w_top).sum(dim=-1, keepdim=True)
            delta_alpha = (
                a_scale
                * (
                    F.linear(
                        h_delta,
                        _as_dev_dtype(arsenal.alpha_head.weight, dev, cd),
                        _as_dev_dtype(arsenal.alpha_head.bias, dev, cd),
                    )
                    + 0.05 * probe_blend
                )
                * w_eff_row
            )

            tool_weights_sparse = torch.zeros((n, NUM_ARSENAL_TOOLS), device=dev, dtype=cd)
            tool_weights_sparse.scatter_(1, top_idx, w_top)
            p_marg = (tool_weights_sparse * w_eff_row).sum(dim=0) / w_denom
            p_marg = p_marg / p_marg.sum().clamp_min(arsenal.eps)
            active_eff = (
                torch.exp(
                    -(
                        p_marg.clamp_min(arsenal.eps) * torch.log(p_marg.clamp_min(arsenal.eps))
                    ).sum()
                )
                * has_v
            )

        return dict(
            h_arsenal=h_arsenal.to(dtype=orig_dt),
            delta_alpha=delta_alpha.to(dtype=orig_dt),
            spec_alphas=spec_alphas.to(dtype=orig_dt),
            tool_signals_32=sig_32.to(dtype=orig_dt),
            domain_weights=dom_probs.to(dtype=orig_dt),
            tool_weights=tool_weights_sparse.to(dtype=orig_dt),
            topk_indices=top_idx,
            epistemic_logvar_delta=ep_delta.to(dtype=orig_dt),
            tool_epistemic_var=ep_var.to(dtype=orig_dt),
            router_z_loss=router_z_loss.to(dtype=orig_dt),
            domain_churn_reg=z0.to(dtype=orig_dt),
            domain_inertia_gate_mean=z0.to(dtype=orig_dt),
            active_tools_eff=active_eff.to(dtype=orig_dt),
            all_tools_abstained=abstain_row,
        )

    arsenal.forward = _pregather_forward  # type: ignore[method-assign]

    class _PreGatherHandle:
        def remove(self) -> None:
            arsenal.forward = orig_forward  # type: ignore[method-assign]

    return _PreGatherHandle()


# ---------------------------------------------------------------------------
# 6. Channel-B-ONLY 2-Step `H_O2O` Daily OHLC `FirstPassageHazardHead` (`T55-AUD-07`)
# ---------------------------------------------------------------------------


def build_h_o2o_2step_first_passage_labels(
    *,
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    active_mask: np.ndarray,
    dds_sigma: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    traded_mask: np.ndarray | None = None,
    barrier_sigma_mult: float = 1.5,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
) -> dict[str, np.ndarray]:
    """Build lawful 2-step `H_O2O` daily OHLC first-passage labels (`#626 §29` + `T55-AUD-07`).

    Anchored at entry `O_{t+1}` with symmetric causal log-barrier `B = barrier_sigma_mult * sigma`:
      - Step 0 (`daytime t+1`): `(H_{t+1} >= U, L_{t+1} <= D)` -> exact partial-ID
        `AMBIGUOUS_BOTH_TOUCHED (3)` when both touch (NEVER guesses intraday hit order!),
        `UP_HIT (1)`, or `DOWN_HIT (2)` at `hit_step = 0`.
      - Step 1 (`overnight C_{t+1} -> O_{t+2}`, closes `T55-AUD-07`!): if Step 0 survived, checks
        single-point `O_{t+2}` -> `UP_HIT (1)`, `DOWN_HIT (2)`, or `SURVIVE (0)` at `hit_step=1`.
    """
    days = np.asarray(session_days, dtype=np.int64).reshape(-1)
    op = np.asarray(open_adj, dtype=np.float64)
    hi = np.asarray(high_adj, dtype=np.float64)
    lo = np.asarray(low_adj, dtype=np.float64)
    act = np.asarray(active_mask, dtype=bool)
    sig = np.asarray(dds_sigma, dtype=np.float64)
    t_len, n_a = int(op.shape[0]), int(op.shape[1])
    if days.size != t_len or hi.shape != op.shape or lo.shape != op.shape or sig.shape != op.shape:
        raise ValueError("Shape mismatch in build_h_o2o_2step_first_passage_labels")
    if t_len > 0 and (
        int(np.max(days)) >= MODE_B_EPOCH_DAY or int(np.max(days)) > int(max_allowed_epoch_day)
    ):
        raise ValueError(f"SEAL_BREACH in FP labeler: max(days)={int(np.max(days))}")
    trd = np.asarray(traded_mask, dtype=bool) if traded_mask is not None else act

    eps = 1e-8
    outcome = np.zeros((t_len, n_a), dtype=np.int8)
    hit_step = np.ones((t_len, n_a), dtype=np.int8)
    valid = np.zeros((t_len, n_a), dtype=bool)
    mat_day = np.full((t_len,), MODE_B_EPOCH_DAY, dtype=np.int64)

    mult = float(barrier_sigma_mult)
    for t in range(t_len - 2):
        if int(days[t + 2]) - int(days[t]) > 30:
            continue
        o1 = op[t + 1]
        h1 = np.maximum(hi[t + 1], lo[t + 1])
        l1 = np.minimum(hi[t + 1], lo[t + 1])
        o2 = op[t + 2]
        st = sig[t]
        ok = (
            act[t]
            & act[t + 1]
            & act[t + 2]
            & trd[t + 1]
            & trd[t + 2]
            & np.isfinite(o1)
            & np.isfinite(h1)
            & np.isfinite(l1)
            & np.isfinite(o2)
            & np.isfinite(st)
            & (o1 > eps)
            & (h1 > eps)
            & (l1 > eps)
            & (o2 > eps)
            & (st > 1e-5)
        )
        o1_s = np.where(ok, o1, 1.0)
        b_log = np.clip(mult * np.where(ok, st, 0.02), 1e-4, 0.45)
        u_bar = o1_s * np.exp(b_log)
        d_bar = o1_s * np.exp(-b_log)

        # Step 0: daytime t+1 OHLC
        up0 = ok & (h1 >= u_bar)
        dn0 = ok & (l1 <= d_bar)
        amb0 = up0 & dn0
        up0_only = up0 & (~dn0)
        dn0_only = dn0 & (~up0)
        hit0 = up0 | dn0

        # Step 1: overnight gap exit O_{t+2} (single-point -> zero ambiguity!)
        surv0 = ok & (~hit0)
        up1 = surv0 & (o2 >= u_bar)
        dn1 = surv0 & (o2 <= d_bar)

        out_t = np.zeros((n_a,), dtype=np.int8)
        hs_t = np.ones((n_a,), dtype=np.int8)
        out_t[up0_only] = 1
        out_t[dn0_only] = 2
        out_t[amb0] = 3
        hs_t[hit0] = 0
        out_t[up1] = 1
        out_t[dn1] = 2
        # Survivors remain outcome=0, hit_step=1

        outcome[t] = out_t
        hit_step[t] = hs_t
        valid[t] = ok
        mat_day[t] = int(days[t + 2])

    return {
        "fp_outcome": outcome,
        "fp_hit_step": hit_step,
        "fp_valid": valid,
        "fp_mat_day": mat_day,
    }


class ChannelBFirstPassageHazardWrapper(nn.Module):
    """Channel-B-ONLY 2-step daily `FirstPassageHazardHead` (`0`-XOR isolated from Channel A!).

    Wraps live `src/mars_titan/v15/canonical_horizons_and_first_passage.py:FirstPassageHazardHead`
    and `first_passage_censored_nll`. Reads STRICTLY `x_b` (never `x_a` or `h_rep`), parameters
    live strictly in `opt_b`, and `rl_hazard_authority=False` by default (`#626 §29`, `§44`).
    """

    def __init__(
        self,
        *,
        dim_b: int,
        hidden_dim: int = 32,
        num_steps: int = 2,
        loss_weight: float = 0.25,
        rl_hazard_authority: bool = False,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        from mars_titan.v15.canonical_horizons_and_first_passage import FirstPassageHazardHead

        self.dim_b = int(dim_b)
        self.num_steps = int(num_steps)
        self.loss_weight = float(loss_weight)
        self.rl_hazard_authority = bool(rl_hazard_authority)
        self.enabled = bool(enabled)
        self.head = FirstPassageHazardHead(
            in_dim=self.dim_b,
            num_steps=self.num_steps,
            num_barriers=1,
            hidden_dim=int(hidden_dim),
        )

    def forward(
        self,
        x_b: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Predict exact FP64 first-passage hazard distribution & partial-ID adverse bounds."""
        dev = x_b.device
        n_a = int(x_b.shape[0])
        if not self.enabled or n_a == 0:
            z = torch.zeros((n_a,), device=dev, dtype=torch.float32)
            return {
                "adverse_fp_prob": z,
                "p_adverse_lo": z,
                "p_adverse_hi": z,
                "survive_prob": torch.ones((n_a,), device=dev, dtype=torch.float32),
            }
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xb32 = x_b.to(dtype=torch.float32)
            ok = torch.isfinite(xb32).all(dim=-1)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
            xb_s = torch.where(ok.unsqueeze(-1), xb32, torch.zeros_like(xb32))
            dist = self.head(xb_s, valid_mask=ok)
            p_down = torch.exp(dist.log_p_down).sum(dim=-1)  # [N] FP64
            p_up = torch.exp(dist.log_p_up).sum(dim=-1)
            p_surv = torch.exp(dist.log_survive_terminal)
            # Lawful partial-identification interval under daily OHLC ambiguity:
            # p_adverse_lo = P(down), p_adverse_hi = P(down) + P(up_step0)
            p_adv_lo = p_down.clamp(0.0, 1.0)
            p_adv_hi = (p_down + torch.exp(dist.log_p_up[:, 0])).clamp(0.0, 1.0)
            return {
                "dist": dist,  # type: ignore[dict-item]
                "adverse_fp_prob": p_adv_lo.to(dtype=torch.float32),
                "p_adverse_lo": p_adv_lo.to(dtype=torch.float32),
                "p_adverse_hi": p_adv_hi.to(dtype=torch.float32),
                "p_up_total": p_up.to(dtype=torch.float32),
                "survive_prob": p_surv.to(dtype=torch.float32),
            }

    def compute_loss(
        self,
        x_b: Tensor,
        fp_outcome: Tensor,
        fp_hit_step: Tensor,
        *,
        valid_mask: Tensor | None = None,
        mat_day: int | None = None,
        mat_day_tensor: Tensor | None = None,
        actual_train_end_day: int | None = None,
    ) -> Tensor:
        """Exact FP64 `first_passage_censored_nll` strictly inside Channel B (`opt_b` ONLY!)."""
        from mars_titan.v15.canonical_horizons_and_first_passage import first_passage_censored_nll

        dev = x_b.device
        if not self.enabled or int(x_b.shape[0]) == 0:
            return torch.zeros((), device=dev, dtype=torch.float64)
        if (
            mat_day is not None
            and actual_train_end_day is not None
            and int(mat_day) > int(actual_train_end_day)
        ):
            return torch.zeros((), device=dev, dtype=torch.float64)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xb32 = x_b.to(dtype=torch.float32)
            ok = torch.isfinite(xb32).all(dim=-1)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
            xb_s = torch.where(ok.unsqueeze(-1), xb32, torch.zeros_like(xb32))
            dist = self.head(xb_s, valid_mask=ok)
            nll = first_passage_censored_nll(
                dist,
                fp_outcome.to(device=dev),
                fp_hit_step.to(device=dev),
                valid_mask=ok,
                reduction="mean",
            )
            mat_scale = torch.ones((), device=dev, dtype=torch.float64)
            if mat_day_tensor is not None and actual_train_end_day is not None:
                mat_scale = (
                    mat_day_tensor.to(device=dev, dtype=torch.int64).reshape(())
                    <= int(actual_train_end_day)
                ).to(dtype=torch.float64)
            return float(self.loss_weight) * mat_scale * nll.to(dtype=torch.float64)

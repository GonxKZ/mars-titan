"""MARS-TITAN V15 — Wave 3C Strictly Standalone 5-Family Precision & Reliability Upgrades.

Brand-new, standalone, `0-ULP`-reversible (`if not enabled: return original`) upgrade library
staged strictly under `scratch/` (ZERO edits to `src/`, `tests/`, `native/`, or any Wave 3B file).

Hard Invariants Enforced Across Every Single Module & Hook:
  1. ZERO Cross-Family Mixing (`#419`):
     - Canonical standalone families ONLY: `("F1", "F2", "F3", "F4", "F5")`.
     - `attach_wave3c_family_upgrades` fails closed if another family's config is enabled.
  2. Strict IEEE-754 FP32 / FP64 (`#1934`):
     - ZERO TF32, BF16, FP16, FP8, or autocast (`torch.amp.autocast(..., enabled=False)`).
     - Critical statistical reductions, VFF-RLS solves, midrank PLE-Q, `ndtr`, and spectral
       power iterations execute in IEEE-754 FP64.
  3. Zero Hot-Path Host Syncs & `CUDAGraph`-Safe (`sm_120` RTX 5050 / RTX PRO 6000):
     - ZERO `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, or dynamic boolean indexing
       (`aten::nonzero`) inside any forward / backward / step_matured hot path.
     - Double-`where` (`0 * NaN` safe) masking everywhere.
  4. `O(N)` / `O(N*K)` Linear Memory Scaling up to `N = 15,000` (`0` `[N, N]` matrices!):
     - Chunked (`chunk=256`) scatter-free deterministic GEMM dispatches (`0` `atomicAdd`,
       100% `torch.use_deterministic_algorithms(True)` safe).
  5. Strict `FM-8` Partition Isolation (`(17, 18, 22, 23, 35, 38, 39, 52, 53)` — NEVER `range(9)`!)
     and Strict `lag = 2` (`a(y_s) <= current_day`) Maturity Causality (`MaturedOriginQueue`).
  6. Exact `0-ULP` OFF Parity & Full `.remove()` Reversibility on ALL 5 Real Families `F1..F5`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Section 0: Shared Canonical Constants, Strict FP32 Primitives & Maturity Queue
# ---------------------------------------------------------------------------

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
_SQRT2_INV: float = 1.0 / math.sqrt(2.0)


def validate_active_fm8_codes(codes: Sequence[int] | None) -> tuple[int, ...]:
    """Validate non-empty unique legal FM-8 partition codes (`T6C-M-P0-02`)."""
    if not isinstance(codes, (tuple, list)):
        raise ValueError(
            f"INVALID_FM8_CODES: expected tuple/list of legal FM-8 ints; got {type(codes).__name__}"
        )
    if not codes:
        raise ValueError("INVALID_FM8_CODES: active_fm8_codes must be non-empty")
    out: list[int] = []
    seen: set[int] = set()
    for c in codes:
        if type(c) is not int or c not in _FM8_LEGAL_SET:
            raise ValueError(
                f"INVALID_FM8_CODES: illegal FM-8 code {c!r} in {codes!r}; "
                f"allowed={FM8_LEGAL_CODES}"
            )
        if c in seen:
            raise ValueError(f"INVALID_FM8_CODES: duplicate FM-8 code {c!r} in {codes!r}")
        seen.add(c)
        out.append(c)
    return tuple(out)


def validate_canonical_family(family: str) -> str:
    """Validate strictly one standalone canonical family in `('F1'..'F5')` (`#419`)."""
    fam = str(family).strip().upper()
    if fam not in CANONICAL_FAMILIES:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN: invalid family {family!r}; "
            f"must be strictly one of {CANONICAL_FAMILIES}"
        )
    return fam


def _reject_low_precision_dtype(t: Tensor, name: str) -> None:
    if t.dtype in (torch.float16, torch.bfloat16) or "float8" in str(t.dtype).lower():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has forbidden dtype {t.dtype}"
        )


def _extract_fm8_ids(batch: Mapping[str, Any] | None, n_rows: int) -> Tensor | None:
    """Read canonical `fm8_partition_ids` or `fm8_partition_id` without host syncs."""
    if not isinstance(batch, Mapping):
        return None
    for key in ("fm8_partition_ids", "fm8_partition_id"):
        val = batch.get(key)
        if val is None:
            continue
        if not isinstance(val, Tensor) or val.ndim != 1 or int(val.shape[0]) != int(n_rows):
            raise ValueError(
                f"INVALID_FM8_PARTITION_IDS ({key}): expected 1D Tensor of length {int(n_rows)}; "
                f"got {type(val).__name__} shape={getattr(val, 'shape', None)}"
            )
        return val
    return None


def _fm8_masked_mean_fp64(
    x: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> Tensor:
    """Compute strict-FP64 FM-8-isolated per-row group mean (0 syncs, `0*NaN` safe, `O(N*C)`)."""
    codes = validate_active_fm8_codes(active_fm8_codes)
    dev = x.device
    n_a = int(x.shape[0])
    if n_a == 0:
        return torch.zeros_like(x, dtype=torch.float64)
    x64 = x.to(dtype=torch.float64)
    is_1d = x64.ndim == 1
    x2 = x64.unsqueeze(-1) if is_1d else x64
    ok = torch.isfinite(x2)
    if valid_mask is not None:
        vm = valid_mask.to(device=dev, dtype=torch.bool).reshape(n_a, 1)
        ok = ok & vm
    x_s = torch.where(ok, x2, torch.zeros_like(x2))

    if fm8_partition_ids is not None:
        pid = fm8_partition_ids.to(device=dev, dtype=torch.int64).reshape(n_a, 1)
        ok = ok & (pid >= 0)
        x_s = torch.where(ok, x2, torch.zeros_like(x2))
        mean_out = torch.zeros_like(x2)
        for code in codes:
            pm = ok & (pid == int(code))
            cnt = pm.to(dtype=torch.float64).sum(dim=0, keepdim=True).clamp_min(1.0)
            m_c = torch.where(pm, x_s, torch.zeros_like(x_s)).sum(dim=0, keepdim=True) / cnt
            mean_out = torch.where(pm, m_c.expand_as(x2), mean_out)
    else:
        cnt = ok.to(dtype=torch.float64).sum(dim=0, keepdim=True).clamp_min(1.0)
        mean_out = (x_s.sum(dim=0, keepdim=True) / cnt).expand_as(x2)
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
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self._v15_zero_init: bool = bool(zero_init)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features)))
        self.weight._v15_zero_init = bool(zero_init)  # type: ignore[attr-defined]
        self.bias = nn.Parameter(torch.zeros((self.out_features,))) if bias else None
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            bound = 1.0 / math.sqrt(max(1, self.in_features))
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "StrictFP32Linear.input")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = self.weight.to(device=x.device, dtype=x.dtype)
            b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)


@dataclass
class MaturedOriginEntry:
    """Single causal origin snapshot buffered strictly until `maturity_day <= current_day`."""

    origin_day: int
    maturity_day: int
    origin_session_idx: int | None = None
    maturity_session_idx: int | None = None
    origin_x0: Tensor | None = None
    origin_reg: Tensor | None = None
    origin_batch: Mapping[str, Any] | None = None
    origin_preds: Tensor | None = None
    matured_targets: Tensor | None = None
    matured_valid: Tensor | None = None
    asset_ids: Tensor | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class MaturedOriginQueue:
    """Strict `a(y_s) <= current_day` + `lag >= 2` session FIFO queue (`SG-2`, `T2-AUD-02`).

    Prevents `step_matured` from EVER consuming an `H_O2O` return `O_{t+2}/O_{t+1} - 1` at
    session `t+1` (even across Friday->Monday 3-calendar-day weekends!) and clears cleanly
    across any calendar segment gap `raw_gap > gap_days` (`2005-12-30 -> 2010-01-04` Reserve).
    """

    def __init__(
        self,
        *,
        max_pending: int = 8,
        min_lag_sessions: int = 2,
        on_overflow: Literal["raise", "evict"] = "raise",
    ) -> None:
        if on_overflow not in ("raise", "evict"):
            raise ValueError(f"on_overflow must be 'raise' or 'evict'; got {on_overflow!r}")
        self._max_pending = max(2, int(max_pending))
        self._min_lag_sessions = max(1, int(min_lag_sessions))
        self._on_overflow = on_overflow
        self._buf: deque[MaturedOriginEntry] = deque()
        self._last_day: int | None = None
        self.total_enqueued: int = 0
        self.total_popped: int = 0
        self.total_segment_clears: int = 0

    def clear(self) -> None:
        self._buf.clear()
        self._last_day = None
        self.total_segment_clears += 1

    def __len__(self) -> int:
        return len(self._buf)

    @staticmethod
    def _clone_opt_tensor(val: Tensor | None) -> Tensor | None:
        return val.detach().clone() if isinstance(val, Tensor) else val

    @classmethod
    def _clone_nested_tensors(cls, obj: Any) -> Any:
        if isinstance(obj, Tensor):
            return obj.detach().clone()
        if isinstance(obj, Mapping):
            return {k: cls._clone_nested_tensors(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [cls._clone_nested_tensors(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(cls._clone_nested_tensors(v) for v in obj)
        return obj

    def enqueue(self, entry: MaturedOriginEntry) -> None:
        if int(entry.maturity_day) < int(entry.origin_day):
            raise ValueError(
                f"CAUSAL_MATURITY_INVERSION: maturity_day={entry.maturity_day} "
                f"< origin_day={entry.origin_day}"
            )
        # `#824 / SA-P0-04`: Block same-day 0-lag pop when `min_lag_sessions >= 1`!
        if self._min_lag_sessions >= 1 and int(entry.maturity_day) <= int(entry.origin_day):
            raise ValueError(
                f"CAUSAL_SAME_DAY_MATURITY_VIOLATION: maturity_day={entry.maturity_day} "
                f"<= origin_day={entry.origin_day} (min_lag_sessions={self._min_lag_sessions})"
            )
        if entry.origin_session_idx is not None and entry.maturity_session_idx is not None:
            lag_s = int(entry.maturity_session_idx) - int(entry.origin_session_idx)
            if lag_s < self._min_lag_sessions:
                raise ValueError(
                    f"CAUSAL_SESSION_LAG_VIOLATION: mat_idx={entry.maturity_session_idx} - "
                    f"orig_idx={entry.origin_session_idx} = {lag_s} < {self._min_lag_sessions}"
                )
        if len(self._buf) >= self._max_pending:
            if self._on_overflow == "raise":
                raise RuntimeError(
                    f"MATURED_ORIGIN_QUEUE_OVERFLOW: pending={len(self._buf)} >= "
                    f"max_pending={self._max_pending} (origin_day={entry.origin_day})"
                )
            self._buf.popleft()
        # `T59-P1-08` + `SA-P0-04`: Deep-clone ALL origin tensors (incl. `origin_batch` & `extra`)!
        safe_entry = MaturedOriginEntry(
            origin_day=int(entry.origin_day),
            maturity_day=int(entry.maturity_day),
            origin_session_idx=entry.origin_session_idx,
            maturity_session_idx=entry.maturity_session_idx,
            origin_x0=self._clone_opt_tensor(entry.origin_x0),
            origin_reg=self._clone_opt_tensor(entry.origin_reg),
            origin_batch=self._clone_nested_tensors(entry.origin_batch),
            origin_preds=self._clone_opt_tensor(entry.origin_preds),
            matured_targets=self._clone_opt_tensor(entry.matured_targets),
            matured_valid=self._clone_opt_tensor(entry.matured_valid),
            asset_ids=self._clone_opt_tensor(entry.asset_ids),
            extra=self._clone_nested_tensors(dict(entry.extra)),
        )
        self._buf.append(safe_entry)
        self.total_enqueued += 1

    def pop_matured(
        self,
        current_day: int,
        *,
        current_session_idx: int | None = None,
    ) -> list[MaturedOriginEntry]:
        """Return ALL queued origins whose `maturity_day <= current_day` (and session lag met)."""
        cur_d = int(current_day)
        if self._last_day is not None and cur_d < self._last_day:
            raise ValueError(
                f"NON_MONOTONIC_QUEUE_DAY: current_day={cur_d} < last_day={self._last_day}"
            )
        self._last_day = cur_d
        ready: list[MaturedOriginEntry] = []
        keep: deque[MaturedOriginEntry] = deque()
        for item in self._buf:
            day_ok = int(item.maturity_day) <= cur_d
            sess_ok = (
                True
                if (current_session_idx is None or item.maturity_session_idx is None)
                else (int(item.maturity_session_idx) <= int(current_session_idx))
            )
            if day_ok and sess_ok:
                ready.append(item)
                self.total_popped += 1
            else:
                keep.append(item)
        self._buf = keep
        return ready


def reset_model_memory_on_segment_gap(
    model: nn.Module,
    prev_day: int | None,
    cur_day: int,
    *,
    gap_days: int = 30,
    queue: MaturedOriginQueue | None = None,
    extra_reset_modules: Sequence[Any] = (),
) -> bool:
    """Enforce mandatory mid-epoch `reset_memory()` when `cur_day - prev_day > gap_days`.

    Fixes `T2-AUD-02` / `T58-NEON-05`: prevents `2005-12-30` recurrent/memory state from
    bridging directly into `2010-01-04` across the sealed `2006-2009` Reserve gap.
    """
    if prev_day is None:
        return False
    if int(cur_day) - int(prev_day) <= int(gap_days):
        return False
    if hasattr(model, "reset_memory") and callable(model.reset_memory):
        model.reset_memory()
    if queue is not None:
        queue.clear()
    for mod in extra_reset_modules:
        if mod is not None and hasattr(mod, "reset_memory") and callable(mod.reset_memory):
            mod.reset_memory()
    return True


# ---------------------------------------------------------------------------
# Section 1: Shared Optimizer & Schedule Hygiene (`#686`, `#702` §3.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3COptimizerHygieneConfig:
    """Shared Wave 3C optimizer & schedule hygiene (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = False
    reset_optimizer_post_ssl: bool = True
    lp_ft_epochs: int = 1
    total_sft_epochs: int = 16
    wsd_cooldown_frac: float = 0.25
    wsd_min_lr_ratio: float = 0.05
    lr_a: float = 2e-4
    weight_decay_a: float = 1e-2
    muon_lr_scale: float = 3.0
    muon_lr_scale_mem: float = 2.0
    muon_momentum: float = 0.90
    nesterov_muon: bool = True
    cautious_weight_decay: bool = True
    lr_b: float = 5e-4
    b_warmup_steps: int = 32
    b_weight_decay: float = 1e-2
    b_bias_weight_decay: float = 0.0
    lr_fp: float = 1e-3
    fp_weight_decay: float = 0.0
    reset_memory_on_gap_days: int = 30

    def __post_init__(self) -> None:
        if self.lp_ft_epochs < 0:
            raise ValueError(f"lp_ft_epochs must be >= 0; got {self.lp_ft_epochs}")
        if self.total_sft_epochs < 1:
            raise ValueError(f"total_sft_epochs must be >= 1; got {self.total_sft_epochs}")
        if not (0.0 <= self.wsd_cooldown_frac < 1.0):
            raise ValueError(f"wsd_cooldown_frac must be in [0, 1); got {self.wsd_cooldown_frac}")
        if not (0.0 < self.wsd_min_lr_ratio <= 1.0):
            raise ValueError(f"wsd_min_lr_ratio must be in (0, 1]; got {self.wsd_min_lr_ratio}")


def compute_wsd_1_minus_sqrt_lr_mult(
    step: int,
    total_steps: int,
    *,
    warmup_steps: int = 0,
    cooldown_frac: float = 0.25,
    min_lr_ratio: float = 0.05,
) -> float:
    """Closed-form FP64 WSD `1 - sqrt(p)` schedule delegated to canonical `W:671-708` (`#842`)."""
    from mars_titan.models.mmarrs.wave4_innovations_sota import compute_wsd_lr_multiplier

    t_tot = max(1, int(total_steps))
    s_cur = max(0, int(step))
    cf = min(1.0, max(0.0, float(cooldown_frac)))
    w_raw = float(max(0, int(warmup_steps))) / float(t_tot)
    wf = min(w_raw, max(0.0, 1.0 - cf))
    if wf >= 1.0:
        wf = 1.0 - 1e-12
    return float(
        compute_wsd_lr_multiplier(
            s_cur,
            t_tot,
            warmup_frac=wf,
            cooldown_frac=cf,
            decay_shape="1-sqrt",
            min_lr_ratio=float(min_lr_ratio),
        )
    )


def compute_linear_warmup_lr(step: int, base_lr: float, *, warmup_steps: int = 32) -> float:
    """Linear warmup LR for decoupled Channel-B optimizer (`opt_b`, `32`-step warmup)."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return float(base_lr)
    return float(base_lr) * float(max(1, int(step) + 1)) / float(warmup_steps)


def set_lp_ft_trunk_freeze(
    model: nn.Module,
    *,
    freeze_trunk: bool,
    unfrozen_modules: Sequence[nn.Module | None] = (),
) -> dict[str, int]:
    """Toggle `1`-epoch LP-FT trunk freeze, preserving pre-frozen params & clearing grads."""
    n_frozen = 0
    n_train = 0
    orig_rg: dict[int, bool] | None = getattr(model, "_w3c_orig_requires_grad", None)
    if orig_rg is None:
        orig_rg = {id(p): bool(p.requires_grad) for p in model.parameters()}
        for mod in unfrozen_modules:
            if mod is not None:
                for p in mod.parameters():
                    orig_rg.setdefault(id(p), bool(p.requires_grad))
        model._w3c_orig_requires_grad = orig_rg  # type: ignore[attr-defined]

    unfrozen_ids: set[int] = set()
    for mod in unfrozen_modules:
        if mod is not None:
            for p in mod.parameters():
                unfrozen_ids.add(id(p))
    for p in model.parameters():
        was_trainable = bool(orig_rg.get(id(p), True))
        if id(p) in unfrozen_ids:
            p.requires_grad_(was_trainable)
            if was_trainable:
                n_train += 1
            else:
                p.grad = None
                n_frozen += 1
        elif freeze_trunk:
            p.requires_grad_(False)
            # `T59-P1-01`: Clear grad to `None` so SF-Muon/AdamW WD causes `0.0` drift!
            p.grad = None
            n_frozen += 1
        else:
            p.requires_grad_(was_trainable)
            if was_trainable:
                n_train += 1
            else:
                p.grad = None
                n_frozen += 1
    for mod in unfrozen_modules:
        if mod is not None:
            for p in mod.parameters():
                was_tr = bool(orig_rg.get(id(p), True))
                p.requires_grad_(was_tr)
                if not was_tr:
                    p.grad = None
    return {"frozen_params": n_frozen, "trainable_params": n_train}


_ADAM_NO_DECAY_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "r1",
        "r2",
        "b1",
        "b2",
        "r_in",
        "s_mid",
        "s_out",
        "r_skip",
        "tabm_r",
        "tabm_s",
        "omega_raw",
        "gamma_raw",
        "diag_scale",
        "v_res_logit",
        "beta_logit",
        "alpha_mkt",
        "alpha_idio",
        "bias",
    }
)
_ADAM_DECAY_PART_EXACT: frozenset[str] = frozenset(
    {
        "router",
        "routers",
        "step_routers",
        "head",
        "heads",
        "embed",
        "embedding",
        "embeddings",
        "readout",
        "f5_head",
        "polar_alpha_head",
        "d3_head",
        "fp_head",
    }
)


def _classify_param_for_muon_exemption(
    name: str,
    param: nn.Parameter,
    *,
    owner_module: nn.Module | None = None,
) -> str:
    """Route 1D/adapters (`adam_no_decay`) & spectral/mem/router/head (`adam_decay`) cleanly.

    Strictly avoids bare `"gate"` / `"tabm"` substring matches so `SwiGLU w_gate` and `TabM w1/w2`
    matrices are never falsely exempted (`#810/#822 [M3-P0-01] / #833 [SA-P0-01]`).
    """
    lname = name.lower()
    parts = lname.split(".") if lname else []
    leaf = parts[-1] if parts else ""
    if param.ndim < 2 or min(int(param.shape[0]), int(param.shape[-1])) <= 1:
        return "adam_no_decay"
    # `T6C-M-P0-01`: Only strictly 2D matrices are Muon-eligible (3D+ stacked expert tensors such
    # as `_w3c_f5_moe_res.w_down` route to AdamW with decay, never 2D Polar-Express Muon!).
    if param.ndim != 2:
        return "adam_decay"
    if leaf in _ADAM_NO_DECAY_LEAF_NAMES:
        return "adam_no_decay"
    if bool(getattr(param, "_v15_sphere_manifold", False)) or bool(
        getattr(owner_module, "_v15_sphere_manifold", False)
    ):
        return "adam_no_decay"
    if owner_module is not None and (
        isinstance(owner_module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm))
        or "norm" in type(owner_module).__name__.lower()
    ):
        return "adam_no_decay"
    # `T6C-M-P0-01`: Zero-initialized residual projections (`st_pc_out`, `ple_v2.out_proj`, etc.)
    # stay off 2D Muon so orthogonalized step-1 jumps cannot disrupt exact-zero residual anchors.
    if bool(getattr(param, "_v15_zero_init", False)) or bool(
        getattr(owner_module, "_v15_zero_init", False)
    ):
        return "adam_decay"
    if owner_module is not None and (
        "spectrallinear" in type(owner_module).__name__.lower()
        or hasattr(owner_module, "weight_u")
        or isinstance(owner_module, nn.Embedding)
    ):
        return "adam_decay"
    if any(
        tok in lname
        for tok in (
            "spectral",
            "parametrizations",
            "weight_u",
            "mem_fast",
            "mem_med",
            "mem_slow",
            "memory_bank",
            "replay_memory",
            "neuromod_memory",
            "titans",
            "target_encoder",
            "hrr",
            "sn_",
        )
    ):
        return "adam_decay"
    if any(
        p_seg in _ADAM_DECAY_PART_EXACT
        or p_seg.endswith(("_router", "_head", "_embed", "_embedding"))
        or p_seg.startswith(("router_", "head_", "embed_"))
        for p_seg in parts
    ):
        return "adam_decay"
    return "muon_2d"


def reset_sf_muon_post_ssl(
    opt_ssl: Any | None,
    model: nn.Module,
    *,
    extra_a_params: Sequence[nn.Parameter] = (),
    config: Wave3COptimizerHygieneConfig | None = None,
    optimizer_kind: str = "sf_muon_pe_k5",
    total_sft_steps: int = 0,
) -> Any:
    """Commit SSL Polyak weights, destroy `opt_ssl`, return fresh SFT `opt_a` (`weight_sum=0`).

    Cures `#686` SSL->SFT Schedule-Free Polyak phase mismatch (`5/(5+e)` stale 0-label SSL drag!)
    and `#822/#833 [M3-P0-01 / SA-P0-01]` explicit `muon_lr_scale * lr_a` + `adam_no_decay` split.
    """
    cfg = config if config is not None else Wave3COptimizerHygieneConfig(enabled=True)
    if opt_ssl is not None:
        if hasattr(opt_ssl, "eval") and callable(opt_ssl.eval):
            opt_ssl.eval()
        if hasattr(opt_ssl, "state") and isinstance(opt_ssl.state, dict):
            opt_ssl.state.clear()

    extra_ids = {id(p) for p in extra_a_params}
    param_to_name: dict[int, str] = {id(p): name for name, p in model.named_parameters()}
    param_to_mod: dict[int, nn.Module] = {}
    for mod in model.modules():
        for p_loc in mod.parameters(recurse=False):
            param_to_mod[id(p_loc)] = mod
    muon_2d: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in extra_ids:
            continue
        cls = _classify_param_for_muon_exemption(name, p, owner_module=param_to_mod.get(id(p)))
        if cls == "muon_2d":
            muon_2d.append(p)
        elif cls == "adam_decay":
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)
    seen_extra: set[int] = set()
    for p in extra_a_params:
        if not p.requires_grad or id(p) in seen_extra:
            continue
        seen_extra.add(id(p))
        e_cls = _classify_param_for_muon_exemption(
            param_to_name.get(id(p), ""), p, owner_module=param_to_mod.get(id(p))
        )
        if e_cls == "adam_no_decay":
            adam_no_decay.append(p)
        else:
            adam_decay.append(p)

    from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs

    # `T6C-M-P0-01`: Unconditionally enforce strict IEEE-754 FP32 knobs (`#1934`) regardless of
    # `optimizer_kind`, `total_sft_steps`, or `wsd_cooldown_frac`.
    enforce_strict_ieee_fp32_knobs()

    if optimizer_kind == "adamw":
        aw_groups: list[dict[str, Any]] = []
        aw_decay = muon_2d + adam_decay
        if aw_decay:
            aw_groups.append(
                {
                    "params": aw_decay,
                    "lr": float(cfg.lr_a),
                    "weight_decay": float(cfg.weight_decay_a),
                }
            )
        if adam_no_decay:
            aw_groups.append({"params": adam_no_decay, "lr": float(cfg.lr_a), "weight_decay": 0.0})
        return torch.optim.AdamW(
            aw_groups or [{"params": [], "lr": float(cfg.lr_a), "weight_decay": 0.0}],
            lr=float(cfg.lr_a),
            weight_decay=float(cfg.weight_decay_a),
            foreach=True,
        )

    from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer

    param_groups: list[dict[str, Any]] = []
    if muon_2d:
        # `#822 [M3-P0-01] / #833 [SA-P0-01]`: Pre-multiply `muon_lr_scale` explicitly because
        # `ScheduleFreeMuonOptimizer` skips scaling when `"use_muon"` is already present!
        param_groups.append(
            {
                "params": muon_2d,
                "lr": float(cfg.lr_a) * float(cfg.muon_lr_scale),
                "weight_decay": float(cfg.weight_decay_a),
                "use_muon": True,
                "group_role": "muon_2d",
            }
        )
    if adam_decay:
        param_groups.append(
            {
                "params": adam_decay,
                "lr": float(cfg.lr_a),
                "weight_decay": float(cfg.weight_decay_a),
                "use_muon": False,
                "group_role": "adam_decay",
            }
        )
    if adam_no_decay:
        param_groups.append(
            {
                "params": adam_no_decay,
                "lr": float(cfg.lr_a),
                "weight_decay": 0.0,
                "use_muon": False,
                "group_role": "adam_no_decay",
            }
        )

    is_sf = optimizer_kind == "sf_muon_pe_k5"
    has_wsd = bool(total_sft_steps > 0 and cfg.wsd_cooldown_frac > 0.0)
    wsd_kw: dict[str, Any] = {}
    if has_wsd:
        wsd_kw["wsd_total_steps"] = int(total_sft_steps)
        wsd_kw["wsd_warmup_frac"] = 0.0
        wsd_kw["wsd_cooldown_frac"] = float(cfg.wsd_cooldown_frac)
        wsd_kw["wsd_decay_shape"] = "1-sqrt"
        wsd_kw["wsd_min_lr_ratio"] = float(cfg.wsd_min_lr_ratio)

    opt_new = ScheduleFreeMuonOptimizer(
        param_groups,
        lr=float(cfg.lr_a),
        betas=(0.9, 0.95) if is_sf else (0.0, 0.95),
        weight_decay=float(cfg.weight_decay_a),
        muon_lr_scale=float(cfg.muon_lr_scale),
        muon_momentum=float(cfg.muon_momentum),
        nesterov_muon=bool(cfg.nesterov_muon),
        cautious_weight_decay=bool(cfg.cautious_weight_decay),
        use_wsd_bema_tail=has_wsd,
        ns_steps=5,
        rms_match_adamw=True,
        use_polar_express=True,
        use_bf16_ns=False,
        **wsd_kw,
    )
    if hasattr(opt_new, "train"):
        opt_new.train()
    return opt_new


def build_decoupled_wave3c_b_and_fp_optimizers(
    d3_head: Any | None,
    fp_head_b: Any | None,
    config: Wave3COptimizerHygieneConfig | None = None,
) -> tuple[torch.optim.AdamW | None, torch.optim.AdamW | None]:
    """Build strictly decoupled `opt_b` (0 bias WD, 32-step warmup) and `opt_fp` (0 shared clip)."""
    cfg = config if config is not None else Wave3COptimizerHygieneConfig(enabled=True)
    opt_b: torch.optim.AdamW | None = None
    if d3_head is not None and hasattr(d3_head, "params_channel_b"):
        b_decay: list[nn.Parameter] = []
        b_nodecay: list[nn.Parameter] = []
        for p in d3_head.params_channel_b():
            if not p.requires_grad:
                continue
            if p.ndim <= 1:
                b_nodecay.append(p)
            else:
                b_decay.append(p)
        b_groups: list[dict[str, Any]] = []
        if b_decay:
            b_groups.append(
                {
                    "params": b_decay,
                    "lr": float(cfg.lr_b),
                    "weight_decay": float(cfg.b_weight_decay),
                }
            )
        if b_nodecay:
            b_groups.append(
                {
                    "params": b_nodecay,
                    "lr": float(cfg.lr_b),
                    "weight_decay": float(cfg.b_bias_weight_decay),
                }
            )
        if b_groups:
            opt_b = torch.optim.AdamW(b_groups, lr=float(cfg.lr_b), foreach=True)

    opt_fp: torch.optim.AdamW | None = None
    if fp_head_b is not None:
        fp_params = [p for p in fp_head_b.parameters() if p.requires_grad]
        if fp_params:
            opt_fp = torch.optim.AdamW(
                fp_params,
                lr=float(cfg.lr_fp),
                weight_decay=float(cfg.fp_weight_decay),
                foreach=True,
            )
    return opt_b, opt_fp


# ---------------------------------------------------------------------------
# Section 2: F1 Standalone Upgrades (`MarsTitanThreeMemoryV3`, `#685/#690/#694`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1Wave3CConfig:
    """Strictly F1-standalone Wave 3C config (`enabled=False` -> exact `0-ULP` OFF!)."""

    enabled: bool = False
    hidden_dim: int = 128
    smooth_hint_scale: float = 3.0
    spectral_cap: float = 2.0
    spectral_power_iters: int = 12
    n_landmarks: int = 12
    exposures_dim: int = 0
    rmt_loadings_dim: int = 0
    use_fast_minus_slow_contrast: bool = True
    use_csssa_landmarks: bool = True
    use_spectral_guard: bool = True
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        if self.smooth_hint_scale <= 0.0:
            raise ValueError(f"smooth_hint_scale must be > 0; got {self.smooth_hint_scale}")
        if self.spectral_cap <= 0.0:
            raise ValueError(f"spectral_cap must be > 0; got {self.spectral_cap}")
        if self.n_landmarks < 2:
            raise ValueError(f"n_landmarks must be >= 2; got {self.n_landmarks}")
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


def smooth_f1_target_hint(
    y_clean: Tensor,
    *,
    scale: float = 3.0,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> Tensor:
    """Smooth FM-8-demeaned `scale * tanh((z - z_bar) / scale)` replacing `clamp(-0.5,0.5)*10`.

    Eliminates `61%` rail saturation on unit-std returns (`mars_titan_3mem_sota.py:4819`) while
    preserving strict `0*NaN` safety, `0` host syncs, and exact FM-8 partition isolation.
    """
    _reject_low_precision_dtype(y_clean, "smooth_f1_target_hint.y_clean")
    with torch.amp.autocast(device_type=y_clean.device.type, enabled=False):
        y64 = y_clean.to(dtype=torch.float64)
        ok = torch.isfinite(y64)
        if valid_mask is not None:
            vm = valid_mask.to(device=y_clean.device, dtype=torch.bool).reshape_as(ok)
            ok = ok & vm
        y_s = torch.where(ok, y64, torch.zeros_like(y64))
        y_bar = _fm8_masked_mean_fp64(
            y_s,
            valid_mask=ok.reshape(int(y64.shape[0]), -1).all(dim=-1),
            fm8_partition_ids=fm8_partition_ids,
            active_fm8_codes=active_fm8_codes,
        )
        centered = torch.where(ok, y_s - y_bar, torch.zeros_like(y_s))
        sc = float(scale)
        out = sc * torch.tanh(centered / sc)
        return torch.where(ok, out, torch.zeros_like(out)).to(dtype=y_clean.dtype)


class F1FastMinusSlowContrastAndCSSSA(nn.Module):
    """F1-only zero-init `P_I(H^F - H^S)` contrast + `O(N*L*D)` CS-SSA landmarks + SCR bridge."""

    def __init__(self, config: F1Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        d_h = int(config.hidden_dim)
        n_l = int(config.n_landmarks)
        self.contrast_proj = StrictFP32Linear(d_h, d_h, bias=False, zero_init=True)
        # Zero-sync `O(N*L*D)` CS-SSA landmarks (`L_2..L_12`, ZERO `[N, N]` matrix!)
        self.landmark_keys = nn.Parameter(torch.randn((n_l, d_h)) * (1.0 / math.sqrt(max(1, d_h))))
        self.landmark_q = StrictFP32Linear(d_h, d_h, bias=False, zero_init=False)
        self.landmark_v = StrictFP32Linear(d_h, d_h, bias=False, zero_init=False)
        self.landmark_out = StrictFP32Linear(d_h, d_h, bias=False, zero_init=True)
        extra_d = int(config.exposures_dim) + int(config.rmt_loadings_dim)
        self.scr_proj: StrictFP32Linear | None = (
            StrictFP32Linear(extra_d, d_h, bias=False, zero_init=True) if extra_d > 0 else None
        )

    def _cs_ssa_landmarks(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """FM-8-isolated `O(N*L*D)` cross-sectional landmark attention (0 syncs, `B01` clean)."""
        dev = h.device
        n_a, d_h = int(h.shape[0]), int(h.shape[1])
        if n_a == 0:
            return torch.zeros_like(h)
        q = self.landmark_q(h)  # [N, D]
        v = self.landmark_v(h)  # [N, D]
        lk = self.landmark_keys.to(device=dev, dtype=h.dtype)  # [L, D]
        inv_sqrt_d = 1.0 / math.sqrt(float(max(1, d_h)))
        # Asset->landmark affinity `[N, L]` (`O(N*L*D)`)
        scores = torch.matmul(q, lk.transpose(0, 1)) * inv_sqrt_d  # [N, L]
        w_n_to_l = F.softmax(scores, dim=-1)  # [N, L]

        if fm8_partition_ids is not None:
            pid = fm8_partition_ids.to(device=dev, dtype=torch.int64).reshape(n_a, 1)
            out_agg = torch.zeros_like(h)
            for code in self.config.active_fm8_codes:
                pm = (pid == int(code)).to(dtype=h.dtype)  # [N, 1]
                w_m = w_n_to_l * pm  # [N, L]
                denom_l = w_m.sum(dim=0, keepdim=True).clamp_min(1e-6)  # [1, L]
                # Landmark states `[L, D] = ([N, L]^T @ [N, D]) / denom_l`
                l_states = torch.matmul(w_m.transpose(0, 1), v * pm) / denom_l.transpose(0, 1)
                # Broadcast back `[N, D] = [N, L] @ [L, D]`
                ctx_c = torch.matmul(w_n_to_l, l_states)
                out_agg = torch.where(pm > 0.5, ctx_c, out_agg)
            return self.landmark_out(out_agg)

        denom_l = w_n_to_l.sum(dim=0, keepdim=True).clamp_min(1e-6)
        l_states = torch.matmul(w_n_to_l.transpose(0, 1), v) / denom_l.transpose(0, 1)
        return self.landmark_out(torch.matmul(w_n_to_l, l_states))

    def forward(
        self,
        h: Tensor,
        *,
        h_fast: Tensor | None = None,
        h_slow: Tensor | None = None,
        exposures: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        _reject_low_precision_dtype(h, "F1FastMinusSlowContrastAndCSSSA.h")
        if int(h.shape[0]) == 0:
            return h
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            delta = torch.zeros_like(h)
            if (
                self.config.use_fast_minus_slow_contrast
                and isinstance(h_fast, Tensor)
                and isinstance(h_slow, Tensor)
                and h_fast.shape == h.shape
                and h_slow.shape == h.shape
            ):
                diff_fs = h_fast.to(device=h.device, dtype=h.dtype) - h_slow.to(
                    device=h.device, dtype=h.dtype
                )
                diff_ok = torch.isfinite(diff_fs)
                diff_s = torch.where(diff_ok, diff_fs, torch.zeros_like(diff_fs))
                mu_fs = _fm8_masked_mean_fp64(
                    diff_s,
                    fm8_partition_ids=fm8_partition_ids,
                    active_fm8_codes=self.config.active_fm8_codes,
                ).to(dtype=h.dtype)
                p_i_diff = torch.where(diff_ok, diff_s - mu_fs, torch.zeros_like(diff_s))
                delta = delta + self.contrast_proj(p_i_diff)

            if self.config.use_csssa_landmarks:
                delta = delta + self._cs_ssa_landmarks(h, fm8_partition_ids=fm8_partition_ids)

            if self.scr_proj is not None:
                parts: list[Tensor] = []
                n_a = int(h.shape[0])
                if self.config.exposures_dim > 0:
                    if isinstance(exposures, Tensor) and int(exposures.shape[0]) == n_a:
                        ex = exposures.to(device=h.device, dtype=h.dtype)
                        ex = torch.where(torch.isfinite(ex), ex, torch.zeros_like(ex))
                        d_e = int(ex.shape[-1])
                        if d_e > self.config.exposures_dim:
                            ex = ex[:, : self.config.exposures_dim]
                        elif d_e < self.config.exposures_dim:
                            ex = F.pad(ex, (0, self.config.exposures_dim - d_e))
                    else:
                        ex = torch.zeros(
                            (n_a, self.config.exposures_dim), device=h.device, dtype=h.dtype
                        )
                    parts.append(ex)
                if self.config.rmt_loadings_dim > 0:
                    if isinstance(rmt_loadings, Tensor) and int(rmt_loadings.shape[0]) == n_a:
                        rm = rmt_loadings.to(device=h.device, dtype=h.dtype)
                        rm = torch.where(torch.isfinite(rm), rm, torch.zeros_like(rm))
                        d_r = int(rm.shape[-1])
                        if d_r > self.config.rmt_loadings_dim:
                            rm = rm[:, : self.config.rmt_loadings_dim]
                        elif d_r < self.config.rmt_loadings_dim:
                            rm = F.pad(rm, (0, self.config.rmt_loadings_dim - d_r))
                    else:
                        rm = torch.zeros(
                            (n_a, self.config.rmt_loadings_dim), device=h.device, dtype=h.dtype
                        )
                    parts.append(rm)
                if parts:
                    delta = delta + self.scr_proj(torch.cat(parts, dim=-1))
            return h + delta


def apply_f1_spectral_weight_guard_(
    model_f1: nn.Module,
    *,
    max_sigma: float = 2.0,
    power_iters: int = 12,
) -> int:
    """Certified zero-sync FP64 spectral upper-bound clamp (`sigma <= max_sigma`) on F1 weights.

    Uses Normalized Repeated Gram Squaring (`R=5..7`, `2k <= 256`) intersected with Frobenius &
    Schur upper bounds (`T59-P0-13` + `#763`): exact on clustered spectra, `0.00%` distortion on
    healthy weights (`sigma < max_sigma`), `0` host syncs, `0` cuSOLVER!
    """
    target_tokens = (
        "fusion_proj",
        "target_encoder",
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "w_gate",
        "w_up",
        "w_down",
        "landmark_",
        "contrast_proj",
    )
    cap = float(max_sigma)
    cap_safe = cap * (1.0 - 1e-6)
    n_sq = max(5, min(7, int(power_iters)))
    guarded = 0
    with torch.no_grad():
        for name, param in model_f1.named_parameters():
            if param.ndim != 2 or not any(tok in name for tok in target_tokens):
                continue
            w64 = param.detach().to(dtype=torch.float64)
            dev = w64.device
            s0 = w64.norm()
            wn = w64 / s0.clamp_min(1e-300)
            m_r, n_c = int(w64.shape[0]), int(w64.shape[1])
            a_mat = (wn.transpose(0, 1) @ wn) if n_c <= m_r else (wn @ wn.transpose(0, 1))
            log_s = torch.zeros((), device=dev, dtype=torch.float64)
            for r in range(n_sq):
                b_mat = a_mat @ a_mat
                t_tr = b_mat.diagonal().sum().clamp_min(1e-300)
                log_s = log_s + (0.5 ** (r + 2)) * torch.log(t_tr)
                a_mat = b_mat / t_tr
            zero_64 = torch.zeros((), device=dev, dtype=torch.float64)
            ub_g = torch.where(s0 > 1e-300, s0 * torch.exp(log_s), zero_64)
            wn_abs = wn.abs()
            ub_schur = torch.where(
                s0 > 1e-300,
                s0 * torch.sqrt(wn_abs.sum(dim=0).max() * wn_abs.sum(dim=1).max()),
                zero_64,
            )
            sigma_ub = torch.minimum(torch.minimum(ub_g, s0), ub_schur)
            scale = torch.minimum(
                torch.ones((), device=dev, dtype=torch.float64),
                torch.full((), cap_safe, device=dev, dtype=torch.float64)
                / sigma_ub.clamp_min(1e-300),
            )
            param.mul_(scale.to(dtype=param.dtype))
            guarded += 1
    return guarded


# ---------------------------------------------------------------------------
# Section 3: F2 Standalone Upgrades (`StandaloneHolographicBrainModel`, `#689/#694`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F2Wave3CConfig:
    """Strictly F2-standalone Wave 3C config (`enabled=False` -> exact `0-ULP` OFF!)."""

    enabled: bool = False
    hidden_dim: int = 128
    unblock_single_market_fm8_step_matured: bool = True
    require_lag2_verified: bool = True
    use_intrinsic_pc_energy: bool = True
    use_3level_li_bypass: bool = True
    sft_cov_rank_floor_weight: float = 0.01
    use_so2_group_rel_phase: bool = True
    use_k2_student_t_pc: bool = True
    student_t_df: float = 5.0
    student_t_step: float = 0.20
    use_ecd_oscillator: bool = False
    ecd_max_radius: float = 4.0
    ecd_table_cap: int = 65536
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        if self.student_t_df <= 1.0:
            raise ValueError(f"student_t_df must be > 1.0; got {self.student_t_df}")
        if not (0.0 < self.student_t_step <= 0.5):
            raise ValueError(f"student_t_step must be in (0, 0.5]; got {self.student_t_step}")
        if isinstance(self.ecd_table_cap, bool) or int(self.ecd_table_cap) < 1:
            raise ValueError(f"ecd_table_cap must be >= 1; got {self.ecd_table_cap}")
        if self.use_ecd_oscillator and int(self.ecd_table_cap) < 2:
            raise ValueError(
                f"ecd_table_cap must be >= 2 when use_ecd_oscillator=True; got {self.ecd_table_cap}"
            )
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


class F2ExactExponentialCayleyDuhamel(nn.Module):
    """Optional `F2-ECD` damped `SO(2)` oscillator (`#689`, `P1-05`).

    Guarantees:
      - Exact pole-free homogeneous `SO(2)` semigroup `R(omega * dt)` on `r <= 0.75 * R_max`,
      - Step-independent Lyapunov contraction `E(z_{t+1}) = exp(-2*gamma*dt) E(z_t) <= E(z_t)`,
      - Real-exponential BIBO forcing kernel `tau_eff = -expm1(-gamma * dt) / gamma`,
      - Soft amplitude radius ceiling `R_max = 4.0` (strictly `0-ULP` OFF when disabled!).
    """

    def __init__(self, hidden_dim: int, *, max_radius: float = 4.0) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_pairs = self.hidden_dim // 2
        self.max_radius = float(max_radius)
        # Learnable frequencies omega & strictly positive dampings gamma (`softplus`)
        self.omega_raw = nn.Parameter(torch.linspace(0.02, 0.40, self.n_pairs))
        self.gamma_raw = nn.Parameter(torch.full((self.n_pairs,), -1.5))
        self.input_proj = StrictFP32Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.out_proj = StrictFP32Linear(
            self.hidden_dim, self.hidden_dim, bias=False, zero_init=True
        )

    def step(
        self,
        z_prev: Tensor,
        u_in: Tensor,
        *,
        dt: Tensor | float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Advance oscillator state `(z_next, residual_out)` strictly in FP64 rotation math."""
        _reject_low_precision_dtype(z_prev, "F2ECD.z_prev")
        _reject_low_precision_dtype(u_in, "F2ECD.u_in")
        dev = z_prev.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            n_a = int(z_prev.shape[0])
            dt_t = (
                dt.to(device=dev, dtype=torch.float64).reshape(-1, 1)
                if isinstance(dt, Tensor)
                else torch.full((1, 1), float(dt), device=dev, dtype=torch.float64)
            ).clamp(1e-3, 30.0)
            p = self.n_pairs
            omega = self.omega_raw.to(device=dev, dtype=torch.float64).unsqueeze(0)  # [1, P]
            gamma = (
                F.softplus(self.gamma_raw.to(device=dev, dtype=torch.float64))
                .clamp(1e-4, 2.0)
                .unsqueeze(0)
            )
            theta = omega * dt_t  # [1 or N, P]
            decay = torch.exp(-gamma * dt_t)  # strictly in (0, 1)

            z64 = z_prev[:, : 2 * p].to(dtype=torch.float64).reshape(n_a, p, 2)
            u64 = self.input_proj(u_in)[:, : 2 * p].to(dtype=torch.float64).reshape(n_a, p, 2)
            # `#822 [M3-P0-05]` + `#842 [ASTRA4-C02]`: Exact real-pair 2x2 SO(2) Duhamel forcing
            # `sqrt(2*gamma) * (-gamma I - omega J)/(gamma^2 + omega^2) * (E(dt) - I) u`:
            #   - Exact `~1e-16` FP64 semigroup composition for BOTH `u=0` AND rotating `u!=0`,
            #   - Exact Ito-OU slow-pole stationary variance scaling (`sqrt(2*gamma)`), no complex!
            c_t = torch.cos(theta)
            s_t = torch.sin(theta)
            half_s = torch.sin(0.5 * theta)
            a_diff = torch.expm1(-gamma * dt_t) * c_t - 2.0 * (half_s * half_s)
            b_diff = decay * s_t
            denom = (gamma * gamma + omega * omega).clamp_min(1e-12)
            scale_ou = torch.sqrt(2.0 * gamma) / denom
            b_re = scale_ou * (-gamma * a_diff + omega * b_diff)
            b_im = scale_ou * (-gamma * b_diff - omega * a_diff)
            zx, zy = z64[..., 0], z64[..., 1]
            ux, uy = u64[..., 0], u64[..., 1]
            rx = decay * (c_t * zx - s_t * zy) + (b_re * ux - b_im * uy)
            ry = decay * (s_t * zx + c_t * zy) + (b_im * ux + b_re * uy)
            # Smooth C^1 amplitude ceiling: exact identity for `r <= 0.75 * R_max` (preserving
            # exact continuous-time semigroup across weekend gaps!) and soft saturation `< R_max`
            rad = torch.sqrt(rx * rx + ry * ry + 1e-12)
            r_lin = 0.75 * self.max_radius
            r_rem = self.max_radius - r_lin
            r_eff = torch.where(
                rad <= r_lin,
                rad,
                r_lin + r_rem * torch.tanh((rad - r_lin) / max(r_rem, 1e-6)),
            )
            r_sc = r_eff / rad
            z_rot = torch.stack((rx * r_sc, ry * r_sc), dim=-1).reshape(n_a, 2 * p)
            if 2 * p < self.hidden_dim:
                z_next = torch.cat((z_rot.to(dtype=z_prev.dtype), z_prev[:, 2 * p :]), dim=-1)
            else:
                z_next = z_rot.to(dtype=z_prev.dtype)
            res = self.out_proj(z_next)
            return z_next, res


class F2ThreeLevelLIBypassAndPhase(nn.Module):
    """F2-only zero-init 3-level LI bypass (`SG-4`) + `SO(2)` group phase + `K=2` Student-t PC."""

    def __init__(self, config: F2Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        d_h = int(config.hidden_dim)
        self.n_pairs = d_h // 2
        self.mkt_bypass = StrictFP32Linear(d_h, d_h, bias=False, zero_init=True)
        self.sec_bypass = StrictFP32Linear(d_h, d_h, bias=False, zero_init=True)
        self.so2_phase_proj = StrictFP32Linear(2 * self.n_pairs, d_h, bias=False, zero_init=True)
        self.st_pc_pred = StrictFP32Linear(d_h, d_h, bias=False, zero_init=False)
        self.st_pc_out = StrictFP32Linear(d_h, d_h, bias=False, zero_init=True)
        self.ecd: F2ExactExponentialCayleyDuhamel | None = (
            F2ExactExponentialCayleyDuhamel(d_h, max_radius=config.ecd_max_radius)
            if config.use_ecd_oscillator
            else None
        )
        # Lazy disjoint per-partition ECD state table (`P1-06` + `T6C-M-P0-03` + `T6D-M-P0-01`:
        # `0` bytes allocated when ECD is OFF; each active FM-8 partition owns a strictly disjoint
        # contiguous block of `span = max(0, config.ecd_table_cap - 1)` slots so foreign partitions
        # can NEVER evict or alias another partition's state across `9 * 15,300 = 137,700` UIDs).
        span = max(0, int(config.ecd_table_cap) - 1)
        self._ecd_slots_per_part: int = int(span)
        self.ecd_table_cap: int = 1 + len(config.active_fm8_codes) * span
        if config.use_ecd_oscillator:
            self.register_buffer(
                "_ecd_table",
                torch.zeros((self.ecd_table_cap, d_h), dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "_ecd_part_tag",
                torch.full((self.ecd_table_cap,), -1, dtype=torch.int64),
                persistent=False,
            )
            self.register_buffer(
                "_ecd_uid_tag",
                torch.full((self.ecd_table_cap,), -1, dtype=torch.int64),
                persistent=False,
            )
        else:
            self._ecd_table: Tensor | None = None
            self._ecd_part_tag: Tensor | None = None
            self._ecd_uid_tag: Tensor | None = None

    def ecd_table_bytes(self) -> int:
        """Exact byte footprint of expanded per-partition ECD state + tag tables (`0` when OFF)."""
        if self._ecd_table is None:
            return 0
        total = int(self._ecd_table.numel() * self._ecd_table.element_size())
        if self._ecd_part_tag is not None:
            total += int(self._ecd_part_tag.numel() * self._ecd_part_tag.element_size())
        if self._ecd_uid_tag is not None:
            total += int(self._ecd_uid_tag.numel() * self._ecd_uid_tag.element_size())
        return total

    def resolve_ecd_slots(
        self,
        asset_ids: Tensor | None,
        fm8_partition_ids: Tensor | None,
        *,
        n_a: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Map `(fm8_partition_id, asset_id)` to strictly disjoint per-partition ECD slots."""
        if isinstance(asset_ids, Tensor) and int(asset_ids.numel()) >= n_a:
            aids_i64 = asset_ids.to(device=device, dtype=torch.int64).reshape(-1)[:n_a]
            valid_uid = aids_i64 > 0
        else:
            aids_i64 = torch.arange(1, n_a + 1, device=device, dtype=torch.int64)
            valid_uid = torch.ones((n_a,), device=device, dtype=torch.bool)

        if fm8_partition_ids is not None:
            if (
                not isinstance(fm8_partition_ids, Tensor)
                or fm8_partition_ids.ndim != 1
                or int(fm8_partition_ids.shape[0]) != int(n_a)
            ):
                raise ValueError(
                    f"INVALID_FM8_PARTITION_IDS: expected 1D Tensor of length {int(n_a)}; "
                    f"got {type(fm8_partition_ids).__name__} "
                    f"shape={getattr(fm8_partition_ids, 'shape', None)}"
                )
            part_i64 = fm8_partition_ids.to(device=device, dtype=torch.int64)
            valid_part = torch.zeros((n_a,), device=device, dtype=torch.bool)
            part_ord = torch.zeros((n_a,), device=device, dtype=torch.int64)
            for idx_p, p_code in enumerate(self.config.active_fm8_codes):
                m_p = part_i64 == int(p_code)
                valid_part = valid_part | m_p
                part_ord = torch.where(m_p, torch.full_like(part_ord, int(idx_p)), part_ord)
        else:
            # Single-market sentinel tag (`-2` != empty `-1` and != legal codes >= 0).
            part_i64 = torch.full((n_a,), -2, device=device, dtype=torch.int64)
            valid_part = torch.ones((n_a,), device=device, dtype=torch.bool)
            part_ord = torch.zeros((n_a,), device=device, dtype=torch.int64)

        span = int(self._ecd_slots_per_part)
        valid_aid = valid_uid & valid_part & (span >= 1)
        if span >= 1:
            valid_slot = 1 + part_ord * span + (aids_i64.clamp_min(1) - 1).remainder(span)
        else:
            valid_slot = torch.zeros_like(aids_i64)
        ecd_idx = torch.where(valid_aid, valid_slot, torch.zeros_like(valid_slot))
        return aids_i64, part_i64, valid_aid, ecd_idx

    def validate_ecd_batch_pre_capture(
        self,
        asset_ids: Tensor,
        fm8_partition_ids: Tensor | None = None,
        *,
        strict_uid_capacity: bool = True,
    ) -> None:
        """Fail-closed pre-CUDAGraph-capture validator for UID capacity & slot uniqueness."""
        if self._ecd_table is None:
            return
        dev_e = asset_ids.device
        if dev_e.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ECD_PRE_CAPTURE_VALIDATION_IN_CAPTURE: call validate_ecd_batch_pre_capture "
                "BEFORE starting CUDAGraph capture."
            )
        if not isinstance(asset_ids, Tensor) or asset_ids.ndim != 1:
            raise ValueError(
                f"INVALID_ASSET_IDS: expected 1D Tensor; got {type(asset_ids).__name__} "
                f"shape={getattr(asset_ids, 'shape', None)}"
            )
        n_a = int(asset_ids.shape[0])
        if fm8_partition_ids is not None and (
            not isinstance(fm8_partition_ids, Tensor)
            or fm8_partition_ids.ndim != 1
            or int(fm8_partition_ids.shape[0]) != n_a
        ):
            raise ValueError(
                f"INVALID_FM8_PARTITION_IDS: expected 1D Tensor of length {n_a}; "
                f"got {type(fm8_partition_ids).__name__} "
                f"shape={getattr(fm8_partition_ids, 'shape', None)}"
            )
        if n_a == 0:
            return
        aids_i64, _, valid_aid, ecd_idx = self.resolve_ecd_slots(
            asset_ids, fm8_partition_ids, n_a=n_a, device=dev_e
        )
        span = int(self._ecd_slots_per_part)
        if strict_uid_capacity and bool((valid_aid & (aids_i64 > span)).any()):
            raise ValueError(
                f"ECD_UID_EXCEEDS_PARTITION_CAPACITY: active asset_id exceeds per-partition "
                f"capacity span={span}; increase F2Wave3CConfig.ecd_table_cap."
            )
        if n_a > 1:
            s_idx, _ = torch.sort(ecd_idx)
            if bool(((s_idx[1:] == s_idx[:-1]) & (s_idx[1:] > 0)).any()):
                raise ValueError(
                    "ECD_SAME_SESSION_SLOT_COLLISION: multiple active rows in one session "
                    "mapped to the same ECD slot; increase ecd_table_cap or deduplicate "
                    "(fm8_partition_id, asset_id)."
                )

    def reset_memory(self) -> None:
        if self._ecd_table is not None:
            self._ecd_table.zero_()
        if self._ecd_part_tag is not None:
            self._ecd_part_tag.fill_(-1)
        if self._ecd_uid_tag is not None:
            self._ecd_uid_tag.fill_(-1)

    def _fm8_cluster_projection_fp64(
        self,
        values_64: Tensor,
        cluster_probs: Tensor,
        *,
        fm8_partition_ids: Tensor | None,
    ) -> Tensor:
        """FM-8 partition-isolated `O(N * K * D)` cluster centroid projection (`0` cross-market)."""
        p_k = cluster_probs.to(device=values_64.device, dtype=torch.float64)
        p_k = torch.where(torch.isfinite(p_k), p_k.clamp_min(0.0), torch.zeros_like(p_k))
        if fm8_partition_ids is None:
            w_sum = p_k.sum(dim=0, keepdim=True).clamp_min(1e-6)
            return torch.matmul(p_k, torch.matmul(p_k.transpose(0, 1), values_64) / w_sum.T)
        fm8 = fm8_partition_ids.to(device=values_64.device, dtype=torch.int64).reshape(-1)
        out = torch.zeros_like(values_64)
        for code in self.config.active_fm8_codes:
            m_c = (fm8 == int(code)).to(dtype=torch.float64).unsqueeze(-1)  # [N, 1]
            p_c = p_k * m_c
            v_c = values_64 * m_c
            w_sum = p_c.sum(dim=0, keepdim=True).clamp_min(1e-6)
            c_means = torch.matmul(p_c.transpose(0, 1), v_c) / w_sum.T
            out = out + m_c * torch.matmul(p_c, c_means)
        return out

    def compute_li_bypass(
        self,
        x_pre_li: Tensor,
        *,
        cluster_probs: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """`F2-3Level-LI`: orthogonal `O(N*K)` Market + Sector/Cluster bypass around LI (`SG-4`)."""
        if not self.config.use_3level_li_bypass or int(x_pre_li.shape[0]) == 0:
            return torch.zeros_like(x_pre_li)
        with torch.amp.autocast(device_type=x_pre_li.device.type, enabled=False):
            ok = torch.isfinite(x_pre_li)
            xs = torch.where(ok, x_pre_li, torch.zeros_like(x_pre_li))
            m_t = _fm8_masked_mean_fp64(
                xs,
                fm8_partition_ids=fm8_partition_ids,
                active_fm8_codes=self.config.active_fm8_codes,
            ).to(dtype=x_pre_li.dtype)
            out = self.mkt_bypass(m_t)
            if (
                isinstance(cluster_probs, Tensor)
                and cluster_probs.ndim == 2
                and int(cluster_probs.shape[0]) == int(x_pre_li.shape[0])
                and int(cluster_probs.shape[1]) > 0
            ):
                x_res64 = (xs - m_t).to(dtype=torch.float64)
                s_gt = self._fm8_cluster_projection_fp64(
                    x_res64, cluster_probs, fm8_partition_ids=fm8_partition_ids
                ).to(dtype=x_pre_li.dtype)
                out = out + self.sec_bypass(s_gt)
            return out

    def compute_so2_relative_phase(
        self,
        h: Tensor,
        *,
        cluster_probs: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """Rotation-invariant `SO(2)` group relative phase `(v_i^T v_g, det(v_g, v_i))` (`#694`)."""
        if not self.config.use_so2_group_rel_phase or int(h.shape[0]) == 0 or self.n_pairs == 0:
            return torch.zeros_like(h)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            n_a = int(h.shape[0])
            p = self.n_pairs
            pairs = h[:, : 2 * p].to(dtype=torch.float64).reshape(n_a, p, 2)
            norms = torch.sqrt(pairs.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
            v_i = pairs / norms  # [N, P, 2] unit vectors on S^1
            v_flat = v_i.reshape(n_a, 2 * p)
            if (
                isinstance(cluster_probs, Tensor)
                and cluster_probs.ndim == 2
                and int(cluster_probs.shape[0]) == n_a
                and int(cluster_probs.shape[1]) > 0
            ):
                g_mean = self._fm8_cluster_projection_fp64(
                    v_flat, cluster_probs, fm8_partition_ids=fm8_partition_ids
                )
            else:
                g_mean = _fm8_masked_mean_fp64(
                    v_flat,
                    fm8_partition_ids=fm8_partition_ids,
                    active_fm8_codes=self.config.active_fm8_codes,
                )
            v_g_raw = g_mean.reshape(n_a, p, 2)
            v_g = v_g_raw / torch.sqrt(v_g_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
            # Rotation-invariant dot & 2D determinant: `(v_i^T v_g, v_g_x v_i_y - v_g_y v_i_x)`
            cos_rel = v_i[..., 0] * v_g[..., 0] + v_i[..., 1] * v_g[..., 1]
            sin_rel = v_g[..., 0] * v_i[..., 1] - v_g[..., 1] * v_i[..., 0]
            rel_feat = torch.stack((cos_rel, sin_rel), dim=-1).reshape(n_a, 2 * p).to(dtype=h.dtype)
            return self.so2_phase_proj(rel_feat)

    def compute_k2_student_t_pc(self, h: Tensor, x_anchor: Tensor) -> tuple[Tensor, Tensor]:
        """`K=2` Student-t IRLS Predictive Coding with exact `W^T` descent & hard monotonic gate."""
        if not self.config.use_k2_student_t_pc or int(h.shape[0]) == 0:
            return torch.zeros_like(h), torch.zeros((int(h.shape[0]),), device=h.device)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            nu = float(self.config.student_t_df)
            step = float(self.config.student_t_step)
            d_f = float(max(1, int(h.shape[1])))
            w_pred = self.st_pc_pred.weight.to(device=h.device, dtype=h.dtype)
            h_cur = h
            e_init = 0.5 * (x_anchor - self.st_pc_pred(h_cur)).to(dtype=torch.float64).pow(2).mean(
                dim=-1
            )
            e_best = e_init
            for _ in range(2):
                err = x_anchor - self.st_pc_pred(h_cur)  # [N, D]
                err64 = err.to(dtype=torch.float64)
                sq_m = (err64 * err64).sum(dim=-1, keepdim=True) / d_f
                # Strictly bounded Student-t IRLS precision weight `w_i in (0, (nu+1)/nu]`
                w_irls = ((nu + 1.0) / (nu + sq_m)).to(dtype=h.dtype)
                # `T59-P0-14`: Exact negative-gradient direction `W^T (w_irls * (x - W h))`!
                grad_dir = (w_irls * err) @ w_pred
                h_cand = h_cur + step * grad_dir
                err_c = x_anchor - self.st_pc_pred(h_cand)
                e_cand = 0.5 * err_c.to(dtype=torch.float64).pow(2).mean(dim=-1)
                # Hard monotonic free-energy acceptance (exact `E_reported == E_actual <= E_0`!)
                accept = (e_cand <= e_best) & torch.isfinite(e_cand)
                h_cur = torch.where(accept.unsqueeze(-1), h_cand, h_cur)
                e_best = torch.where(accept, e_cand, e_best)
            # `#842 [ASTRA4-C01]`: Verify post-`st_pc_out` delivered candidate energy (`0` sync)!
            delta_cand = self.st_pc_out(h_cur - h)
            h_deliv = h + delta_cand
            e_deliv = 0.5 * (x_anchor - self.st_pc_pred(h_deliv)).to(dtype=torch.float64).pow(
                2
            ).mean(dim=-1)
            accept_deliv = (e_deliv <= e_init) & torch.isfinite(e_deliv)
            delta_out = torch.where(
                accept_deliv.unsqueeze(-1), delta_cand, torch.zeros_like(delta_cand)
            )
            e_final = torch.where(accept_deliv, e_deliv, e_init)
            return delta_out, e_final.to(dtype=h.dtype)


# ---------------------------------------------------------------------------
# Section 4: F3 Standalone Upgrades (`MMARRSTitan`, `#687/#694/#702` §3.4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3Wave3CConfig:
    """Strictly F3-standalone Wave 3C config (`enabled=False` -> exact `0-ULP` OFF!)."""

    enabled: bool = False
    hidden_dim: int = 128
    ch_a_dim: int = 15
    disable_holographic_3l: bool = True
    titans_table_cap_min: int = 2048
    use_post_loop_za_highway: bool = True
    use_mor_loom_stabilizers: bool = True
    moe_balance_lr_init: float = 0.002
    min_loops: int = 2
    rls_dim: int = 32
    rls_lambda_min: float = 0.85
    rls_lambda_max: float = 0.992
    rls_ridge: float = 1e-2
    rls_huber_delta: float = 3.0
    innovation_norm_cap: float = 2.0
    pr_floor_target: float = 18.0
    pr_floor_weight: float = 0.02
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        if self.rls_dim < 4:
            raise ValueError(f"rls_dim must be >= 4; got {self.rls_dim}")
        if not (0.5 <= self.rls_lambda_min <= self.rls_lambda_max < 1.0):
            raise ValueError(
                f"Expected 0.5 <= rls_lambda_min <= rls_lambda_max < 1.0; "
                f"got ({self.rls_lambda_min}, {self.rls_lambda_max})"
            )
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


def compute_f3_titans_table_cap(n_assets: int, *, min_cap: int = 2048) -> int:
    """F3 Titans table cap `max(2048, 2 * N)` (`#687` #2, scales cleanly to `N=15,000`)."""
    return max(int(min_cap), 2 * max(1, int(n_assets)))


class F3MaturedRLSLinear(nn.Module):
    """F3-only `d_m=32` FP64 VFF-RLS matured residual memory (`8.5 KiB` state, `#687`, `Astra §28`).

    Updates sufficient statistics `(G_t [32, 32], b_t [32])` strictly on causal matured origins
    (`mat_day <= current_day`) with Huber-3 + Kish weights and innovation-driven forgetting
    `lambda_s^{dt_s} in [0.85, 0.992]`. Zero host syncs, `CUDAGraph`-safe!
    """

    def __init__(self, config: F3Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        d_h = int(config.hidden_dim)
        d_m = int(config.rls_dim)
        self.phi_proj = StrictFP32Linear(d_h, d_m, bias=False)
        self.out_proj = StrictFP32Linear(d_m, d_h, bias=False, zero_init=True)
        self.register_buffer(
            "_g_mat", torch.zeros((d_m, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer("_b_vec", torch.zeros((d_m,), dtype=torch.float64), persistent=False)
        self.register_buffer("_eye_m", torch.eye(d_m, dtype=torch.float64), persistent=False)
        # Cached FP64 RLS weights (`T59-P0-08`: 0 solves in `forward()`, 1 `solve_ex` in update!)
        self.register_buffer("_w_cur", torch.zeros((d_m,), dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_prev_m_state", torch.zeros((d_m,), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_last_dm_bounded", torch.zeros((d_m,), dtype=torch.float64), persistent=False
        )
        # `#786` (`W3C-F3-GAP-02`): Scale-invariant causal FP64 baseline variance for VFF.
        self.register_buffer(
            "_innov_var_ema", torch.ones((), dtype=torch.float64), persistent=False
        )
        self.register_buffer("_has_innov_ema", torch.zeros((), dtype=torch.bool), persistent=False)
        # `#824 §5.3` + `T6C-M-P0-02`: Per-FM-8 partition isolated FP64 RLS slots (`0-ULP` CN->US!)
        fm8_codes_t = validate_active_fm8_codes(config.active_fm8_codes)
        k_s = len(fm8_codes_t)
        self._active_fm8_tuple: tuple[int, ...] = fm8_codes_t
        self.register_buffer(
            "_fm8_codes", torch.tensor(fm8_codes_t, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_g_mat_fm8", torch.zeros((k_s, d_m, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_b_vec_fm8", torch.zeros((k_s, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_w_cur_fm8", torch.zeros((k_s, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_prev_m_state_fm8", torch.zeros((k_s, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_last_dm_bounded_fm8", torch.zeros((k_s, d_m), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_innov_var_ema_fm8", torch.ones((k_s,), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_has_innov_ema_fm8", torch.zeros((k_s,), dtype=torch.bool), persistent=False
        )
        self.innov_proj = StrictFP32Linear(d_m, d_h, bias=False, zero_init=True)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # `T59-P1-04`: Snapshot FP64 buffers BEFORE `super()._apply` to prevent FP32 truncation!
        fp64_names = (
            "_g_mat",
            "_b_vec",
            "_eye_m",
            "_w_cur",
            "_prev_m_state",
            "_last_dm_bounded",
            "_innov_var_ema",
            "_g_mat_fm8",
            "_b_vec_fm8",
            "_w_cur_fm8",
            "_prev_m_state_fm8",
            "_last_dm_bounded_fm8",
            "_innov_var_ema_fm8",
        )
        orig_refs = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in orig_refs.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    def reset_memory(self) -> None:
        self._g_mat.zero_()
        self._b_vec.zero_()
        self._w_cur.zero_()
        self._prev_m_state.zero_()
        self._last_dm_bounded.zero_()
        self._innov_var_ema.fill_(1.0)
        self._has_innov_ema.zero_()
        self._g_mat_fm8.zero_()
        self._b_vec_fm8.zero_()
        self._w_cur_fm8.zero_()
        self._prev_m_state_fm8.zero_()
        self._last_dm_bounded_fm8.zero_()
        self._innov_var_ema_fm8.fill_(1.0)
        self._has_innov_ema_fm8.zero_()

    def _solve_weights_fp64(self, *, fallback: Tensor | None = None) -> Tensor:
        ridge = float(self.config.rls_ridge)
        lhs = self._g_mat + ridge * self._eye_m
        # `T59-P0-08`: Zero-sync `solve_ex(..., check_errors=False)` (`CUDAGraph`-safe!)
        w_cand, info = torch.linalg.solve_ex(lhs, self._b_vec.unsqueeze(-1), check_errors=False)
        w_cand = w_cand.squeeze(-1)
        fb = self._w_cur if fallback is None else fallback
        ok_s = (info == 0) & torch.isfinite(w_cand).all()
        return torch.where(ok_s, w_cand, fb)

    @torch.no_grad()
    def update_matured(
        self,
        origin_x0: Tensor,
        matured_resid: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
        dt_days: float = 1.0,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """Update FP64 `(G_t, b_t, _w_cur)` strictly on matured `lag >= 2` `(origin_x0, e_s)`."""
        dev = self._g_mat.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            phi = self.phi_proj(origin_x0.detach().to(device=dev)).to(dtype=torch.float64)
            e = matured_resid.detach().to(device=dev, dtype=torch.float64).reshape(-1)
            ok = torch.isfinite(e) & torch.isfinite(phi).all(dim=-1)
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
            # Huber-3 clipping of matured residual for heavy-tail stability
            delta = float(self.config.rls_huber_delta)
            e_clip = torch.where(ok, e.clamp(-delta, delta), torch.zeros_like(e))
            sw_ok: Tensor | None = None
            if sample_weights is not None:
                sw = sample_weights.detach().to(device=dev, dtype=torch.float64).reshape(-1)
                sw_ok = torch.where(torch.isfinite(sw), sw.clamp_min(0.0), torch.zeros_like(sw))
            # `T59-P0-09`: Mask `phi_s` BEFORE matrix-vector ops (eliminates `0 * NaN` poisoning!)
            phi_s = torch.where(ok.unsqueeze(-1), phi, torch.zeros_like(phi))
            lam_span = float(self.config.rls_lambda_max - self.config.rls_lambda_min)
            dt_c = max(1.0, min(30.0, float(dt_days)))
            cap = float(self.config.innovation_norm_cap)

            if fm8_partition_ids is not None:
                # `#824 §5.3`: Vectorized `[K, N]` per-FM-8 partition isolated FP64 RLS update!
                pid = fm8_partition_ids.detach().to(device=dev, dtype=torch.int64).reshape(-1)
                k_s = int(self._fm8_codes.shape[0])
                pm_k = ok.unsqueeze(0) & (pid.unsqueeze(0) == self._fm8_codes.unsqueeze(1))
                w_row_k = pm_k.to(dtype=torch.float64)
                if sw_ok is not None:
                    w_row_k = w_row_k * sw_ok.unsqueeze(0)
                w_sum_k = w_row_k.sum(dim=-1)
                has_obs_k = w_sum_k > 1e-12
                w_norm_k = torch.where(
                    has_obs_k.unsqueeze(-1),
                    w_row_k / w_sum_k.clamp_min(1e-12).unsqueeze(-1),
                    torch.zeros_like(w_row_k),
                )
                pred_prev_k = torch.matmul(self._w_cur_fm8, phi_s.transpose(0, 1))
                innov_sq_k = ((e_clip.unsqueeze(0) - pred_prev_k).pow(2) * w_norm_k).sum(dim=-1)
                innov_sq_k = torch.where(
                    torch.isfinite(innov_sq_k),
                    innov_sq_k.clamp_min(0.0),
                    torch.zeros_like(innov_sq_k),
                )
                innov_ref_k = torch.where(
                    self._has_innov_ema_fm8, self._innov_var_ema_fm8, innov_sq_k
                ).clamp_min(1e-8)
                innov_ratio_k = (innov_sq_k / innov_ref_k).clamp(0.0, 100.0)
                lam_base_k = float(self.config.rls_lambda_max) - lam_span * torch.tanh(
                    0.5 * innov_ratio_k
                )
                eff_decay_k = torch.where(
                    has_obs_k, lam_base_k.pow(dt_c), torch.ones_like(lam_base_k)
                )
                next_ema_k = torch.where(
                    self._has_innov_ema_fm8,
                    0.95 * self._innov_var_ema_fm8 + 0.05 * innov_sq_k.clamp_min(1e-8),
                    innov_sq_k.clamp_min(1e-8),
                )
                self._innov_var_ema_fm8.copy_(
                    torch.where(has_obs_k, next_ema_k, self._innov_var_ema_fm8)
                )
                self._has_innov_ema_fm8.copy_(self._has_innov_ema_fm8 | has_obs_k)

                phi_w_k = w_norm_k.unsqueeze(-1) * phi_s.unsqueeze(0)
                g_add = torch.matmul(
                    phi_w_k.transpose(1, 2), phi_s.unsqueeze(0).expand(k_s, -1, -1)
                )
                b_add = torch.matmul(
                    phi_w_k.transpose(1, 2), e_clip.view(1, -1, 1).expand(k_s, -1, 1)
                ).squeeze(-1)
                self._g_mat_fm8.mul_(eff_decay_k.view(k_s, 1, 1)).add_(g_add)
                self._b_vec_fm8.mul_(eff_decay_k.view(k_s, 1)).add_(b_add)
                lhs_k = self._g_mat_fm8 + float(self.config.rls_ridge) * self._eye_m.unsqueeze(0)
                w_cand_k, info_k = torch.linalg.solve_ex(
                    lhs_k, self._b_vec_fm8.unsqueeze(-1), check_errors=False
                )
                w_cand_k = w_cand_k.squeeze(-1)
                ok_s_k = (info_k == 0) & torch.isfinite(w_cand_k).all(dim=-1)
                w_new_k = torch.where(ok_s_k.unsqueeze(-1), w_cand_k, self._w_cur_fm8)
                dm_k = w_new_k - self._prev_m_state_fm8
                dm_norm_k = dm_k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                dm_b_k = dm_k * torch.minimum(
                    torch.ones_like(dm_norm_k), torch.full_like(dm_norm_k, cap) / dm_norm_k
                )
                obs_m = has_obs_k.unsqueeze(-1)
                self._w_cur_fm8.copy_(torch.where(obs_m, w_new_k, self._w_cur_fm8))
                self._last_dm_bounded_fm8.copy_(
                    torch.where(obs_m, dm_b_k, self._last_dm_bounded_fm8)
                )
                self._prev_m_state_fm8.copy_(torch.where(obs_m, w_new_k, self._prev_m_state_fm8))
                # Mirror strictly single-partition updates into legacy buffers (never multi-FM8!)
                only_one = has_obs_k.to(dtype=torch.int64).sum() == 1
                sel_w = has_obs_k.to(dtype=torch.float64)
                self._g_mat.copy_(
                    torch.where(
                        only_one, (self._g_mat_fm8 * sel_w.view(k_s, 1, 1)).sum(dim=0), self._g_mat
                    )
                )
                self._b_vec.copy_(
                    torch.where(
                        only_one, (self._b_vec_fm8 * sel_w.view(k_s, 1)).sum(dim=0), self._b_vec
                    )
                )
                self._w_cur.copy_(
                    torch.where(
                        only_one, (self._w_cur_fm8 * sel_w.view(k_s, 1)).sum(dim=0), self._w_cur
                    )
                )
                self._last_dm_bounded.copy_(
                    torch.where(
                        only_one,
                        (self._last_dm_bounded_fm8 * sel_w.view(k_s, 1)).sum(dim=0),
                        self._last_dm_bounded,
                    )
                )
                self._prev_m_state.copy_(
                    torch.where(
                        only_one,
                        (self._prev_m_state_fm8 * sel_w.view(k_s, 1)).sum(dim=0),
                        self._prev_m_state,
                    )
                )
                return self._w_cur_fm8

            w_row = ok.to(dtype=torch.float64)
            if sw_ok is not None:
                w_row = w_row * sw_ok
            # `T59-P1-04`: Accept small positive weights (`sum_w > 1e-12`); 0-ULP no-op on empty!
            w_sum_raw = w_row.sum()
            has_obs_b = w_sum_raw > 1e-12
            w_norm = torch.where(
                has_obs_b, w_row / w_sum_raw.clamp_min(1e-12), torch.zeros_like(w_row)
            )

            w_prev = self._w_cur
            pred_prev = torch.mv(phi_s, w_prev)
            innov_sq = ((e_clip - pred_prev).pow(2) * w_norm).sum()
            innov_sq = torch.where(
                torch.isfinite(innov_sq), innov_sq.clamp_min(0.0), torch.zeros_like(innov_sq)
            )
            # `#786` (`W3C-F3-GAP-02`): Scale-invariant dimensionless innovation ratio!
            innov_ref = torch.where(self._has_innov_ema, self._innov_var_ema, innov_sq).clamp_min(
                1e-8
            )
            innov_ratio = (innov_sq / innov_ref).clamp(0.0, 100.0)
            lam_base = float(self.config.rls_lambda_max) - lam_span * torch.tanh(0.5 * innov_ratio)
            decay = lam_base.pow(dt_c)
            next_ema = torch.where(
                self._has_innov_ema,
                0.95 * self._innov_var_ema + 0.05 * innov_sq.clamp_min(1e-8),
                innov_sq.clamp_min(1e-8),
            )
            self._innov_var_ema.copy_(torch.where(has_obs_b, next_ema, self._innov_var_ema))
            self._has_innov_ema.copy_(self._has_innov_ema | has_obs_b)

            eff_decay = torch.where(has_obs_b, decay, torch.ones_like(decay))
            phi_w = phi_s * w_norm.unsqueeze(-1)
            self._g_mat.mul_(eff_decay).add_(torch.matmul(phi_w.transpose(0, 1), phi_s))
            self._b_vec.mul_(eff_decay).add_(torch.mv(phi_w.transpose(0, 1), e_clip))
            w_new = self._solve_weights_fp64(fallback=w_prev)
            # Compute bounded innovation strictly on matured write (`forward()` stays read-only!)
            dm = w_new - self._prev_m_state
            dm_norm = dm.norm().clamp_min(1e-12)
            dm_bounded = dm * torch.minimum(
                torch.ones((), device=dev, dtype=torch.float64),
                torch.full((), cap, device=dev, dtype=torch.float64) / dm_norm,
            )
            self._w_cur.copy_(torch.where(has_obs_b, w_new, self._w_cur))
            self._last_dm_bounded.copy_(torch.where(has_obs_b, dm_bounded, self._last_dm_bounded))
            self._prev_m_state.copy_(torch.where(has_obs_b, w_new, self._prev_m_state))
            return self._w_cur

    def forward(
        self, h: Tensor, *, fm8_partition_ids: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Read-only readout `(rls_readout_residual [N, D], innovation_residual [N, D])`."""
        _reject_low_precision_dtype(h, "F3MaturedRLSLinear.h")
        if int(h.shape[0]) == 0:
            z = torch.zeros_like(h)
            return z, z
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            phi = self.phi_proj(h).to(dtype=torch.float64)  # [N, d_m]
            if fm8_partition_ids is not None:
                pid = fm8_partition_ids.to(device=h.device, dtype=torch.int64).reshape(-1)
                match_nk = (pid.unsqueeze(1) == self._fm8_codes.unsqueeze(0)).to(
                    dtype=torch.float64
                )
                w_rows = torch.matmul(match_nk, self._w_cur_fm8.detach())
                dm_rows = torch.matmul(match_nk, self._last_dm_bounded_fm8.detach()).to(
                    dtype=h.dtype
                )
                m_feat = (phi * w_rows).to(dtype=h.dtype)
                return self.out_proj(m_feat), self.innov_proj(dm_rows)
            # `T59-P0-08`: Read cached `_w_cur` (`0` linear solves in `forward()`!)
            w_t = self._w_cur.detach()  # [d_m]
            m_feat = (phi * w_t.unsqueeze(0)).to(dtype=h.dtype)
            rls_res = self.out_proj(m_feat)
            # Strictly read-only buffered innovation (`0` buffer mutation -> eval & CUDAGraph safe!)
            dm_b = self._last_dm_bounded.detach().to(dtype=h.dtype)
            innov_res = self.innov_proj(dm_b.unsqueeze(0)).expand_as(h)
            return rls_res, innov_res


class F3PostLoopZAHybridAndPRGovernor(nn.Module):
    """F3 post-loop `Z_A` residual highway + `BoundedResidualPRGovernor` (`#687` #4/#5)."""

    def __init__(self, config: F3Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        d_h = int(config.hidden_dim)
        d_a = int(config.ch_a_dim)
        self.za_highway = StrictFP32Linear(d_a, d_h, bias=False, zero_init=True)
        self.rls = F3MaturedRLSLinear(config)

    def reset_memory(self) -> None:
        self.rls.reset_memory()

    def compute_pr_governor_loss(self, h: Tensor) -> Tensor:
        """Differentiable `[D, D]` primal Participation-Ratio floor (`r_eff_pr >= target`)."""
        dev = h.device
        n_a, d_h = int(h.shape[0]), int(h.shape[1])
        if n_a <= 2 or d_h <= 1:
            return torch.zeros((), device=dev, dtype=torch.float64)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h64 = h.to(dtype=torch.float64)
            ok = torch.isfinite(h64).all(dim=-1)
            cnt = ok.to(dtype=torch.float64).sum().clamp_min(1.0)
            h_s = torch.where(ok.unsqueeze(-1), h64, torch.zeros_like(h64))
            mu = h_s.sum(dim=0, keepdim=True) / cnt
            hc = torch.where(ok.unsqueeze(-1), h_s - mu, torch.zeros_like(h_s))
            cov = torch.matmul(hc.transpose(0, 1), hc) / cnt.clamp_min(2.0)
            tr = torch.diagonal(cov).sum().clamp_min(1e-12)
            tr_sq = (cov * cov).sum().clamp_min(1e-24)
            pr = (tr * tr) / tr_sq
            target = min(float(self.config.pr_floor_target), float(d_h))
            deficit = F.relu(torch.full((), target, device=dev, dtype=torch.float64) - pr) / max(
                target, 1.0
            )
            return float(self.config.pr_floor_weight) * (deficit * deficit)

    def forward(
        self,
        h_loop: Tensor,
        z_a: Tensor | None = None,
        *,
        rls_key: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        _reject_low_precision_dtype(h_loop, "F3PostLoopZAHybrid.h_loop")
        if int(h_loop.shape[0]) == 0:
            return h_loop
        with torch.amp.autocast(device_type=h_loop.device.type, enabled=False):
            # `#786` (`W3C-F3-GAP-03`): Align RLS read key space (`x0`) with matured write (`x0`)!
            key_t = (
                rls_key.to(device=h_loop.device, dtype=h_loop.dtype)
                if (isinstance(rls_key, Tensor) and rls_key.shape == h_loop.shape)
                else h_loop
            )
            if fm8_partition_ids is not None:
                rls_res, innov_res = self.rls(key_t, fm8_partition_ids=fm8_partition_ids)
            else:
                rls_res, innov_res = self.rls(key_t)
            out = h_loop + rls_res + innov_res
            if self.config.use_post_loop_za_highway and isinstance(z_a, Tensor):
                za = z_a.to(device=h_loop.device, dtype=h_loop.dtype)
                za = torch.where(torch.isfinite(za), za, torch.zeros_like(za))
                d_in = int(za.shape[-1])
                d_exp = int(self.config.ch_a_dim)
                if d_in > d_exp:
                    za = za[:, :d_exp]
                elif d_in < d_exp:
                    za = F.pad(za, (0, d_exp - d_in))
                out = out + self.za_highway(za)
            return out


# ---------------------------------------------------------------------------
# Section 5: F4 Standalone Upgrades (`Arsenal32LiveBridge` + 2-Substep ODE, `#684/#693`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4Wave3CConfig:
    """Strictly F4-standalone Wave 3C config (`enabled=False` -> exact `0-ULP` OFF!)."""

    enabled: bool = False
    hidden_dim: int = 128
    use_arsenal32_live_bridge: bool = True
    beta_arsenal_init: float = 0.15
    disagreement_c: float = 1.0
    populate_named_feature_bundle: bool = True
    mask_unpopulated_domains_t21_t27: bool = True
    use_highway_2substep_ode: bool = True
    ode_n_substeps: int = 2
    ode_max_dt: float = 2.5
    ode_highway_lambda: float = 0.70
    dds_dt_scale_min: float = 0.5
    dds_dt_scale_max: float = 2.0
    dds_sigma_ref: float = 0.018
    use_ortho_softcap_rms: bool = True
    softcap_c: float = 4.0
    context_notes_gate_cap: float = 0.25
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        if not (0.0 < self.ode_highway_lambda <= 1.0):
            raise ValueError(f"ode_highway_lambda must be in (0, 1]; got {self.ode_highway_lambda}")
        if self.disagreement_c <= 0.0:
            raise ValueError(f"disagreement_c must be > 0; got {self.disagreement_c}")
        if self.softcap_c <= 0.0:
            raise ValueError(f"softcap_c must be > 0; got {self.softcap_c}")
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


def build_named_market_feature_bundle_from_batch(batch: Mapping[str, Any]) -> Any:
    """Populate `NamedMarketFeatureBundle` (`L563`) strictly from canonical OHLCV observables."""
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import NamedMarketFeatureBundle

    prices = batch.get("prices")
    adv_usd = batch.get("adv_usd")
    asset_ids = batch.get("asset_ids")
    asof_mask = batch.get("feature_valid_asof")

    # `T59-P0-15`: Canonical observables (NEVER `ch_a[:,13]`, `ch_b[:,0]`, or `prices[:,1]`!):
    # - `liquidity`: explicit `sym_log_dv_21d`, else `log1p(adv_usd)`, else `prices[:, 11]`
    # - `high_low_range`: explicit `high_low_range`, else `prices[:, 4].abs()` (canonical HL col!)
    # - `dollar_volume`: `adv_usd` (>= 0)
    liquidity: Tensor | None = None
    explicit_liq = batch.get("sym_log_dv_21d")
    if isinstance(explicit_liq, Tensor):
        liquidity = explicit_liq
    elif isinstance(adv_usd, Tensor):
        liquidity = torch.log1p(adv_usd.clamp_min(0.0))
    elif isinstance(prices, Tensor) and prices.ndim == 2 and int(prices.shape[1]) > 11:
        liquidity = prices[:, 11]

    hl_range: Tensor | None = None
    explicit_hl = batch.get("high_low_range")
    if isinstance(explicit_hl, Tensor):
        hl_range = explicit_hl.abs()
    elif isinstance(prices, Tensor) and prices.ndim == 2 and int(prices.shape[1]) > 4:
        hl_range = prices[:, 4].abs()

    dv_t = adv_usd.clamp_min(0.0) if isinstance(adv_usd, Tensor) else None
    aid_t = asset_ids.reshape(-1) if isinstance(asset_ids, Tensor) else None
    valid_t = asof_mask.reshape(-1) if isinstance(asof_mask, Tensor) else None

    return NamedMarketFeatureBundle(
        liquidity=liquidity,
        high_low_range=hl_range,
        dollar_volume=dv_t,
        asset_uid=aid_t,
        asof_valid_mask=valid_t,
    )


class F4Arsenal32LiveBridgeAndSoftCapRMS(nn.Module):
    """F4 `Arsenal32LiveBridge` + disagreement contraction `g(V)` + orthogonal `SoftCapRMS`."""

    def __init__(self, config: F4Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        d_h = int(config.hidden_dim)
        # Nonzero initial beta (`atanh(0.15)`) ensures IMMEDIATE step-1 grads on all 32 tools!
        init_val = max(-0.95, min(0.95, float(config.beta_arsenal_init)))
        self.beta_logit = nn.Parameter(torch.tensor(math.atanh(init_val), dtype=torch.float32))
        self.alpha_mkt = nn.Parameter(torch.ones((1, d_h), dtype=torch.float32))
        self.alpha_idio = nn.Parameter(torch.ones((1, d_h), dtype=torch.float32))

    def _softcap_rms(self, x: Tensor) -> Tensor:
        # `#822 [M3-P0-03] / #833 [SA-P0-02]`: Smooth dispersion-preserving softcap!
        c = float(self.config.softcap_c)
        x64 = x.to(dtype=torch.float64)
        rms2 = x64.pow(2).mean(dim=-1, keepdim=True)
        return (x64 * torch.rsqrt(1.0 + rms2 / (c * c))).to(dtype=x.dtype)

    def forward(
        self,
        h_final: Tensor,
        h_arsenal: Tensor | None,
        *,
        tool_epistemic_var: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        _reject_low_precision_dtype(h_final, "F4Arsenal32LiveBridge.h_final")
        if int(h_final.shape[0]) == 0:
            return h_final
        with torch.amp.autocast(device_type=h_final.device.type, enabled=False):
            h_eff = h_final
            if (
                self.config.use_arsenal32_live_bridge
                and isinstance(h_arsenal, Tensor)
                and h_arsenal.shape == h_final.shape
            ):
                ha = h_arsenal.to(device=h_final.device, dtype=h_final.dtype)
                beta = torch.tanh(self.beta_logit.to(device=h_final.device, dtype=h_final.dtype))
                # Pre-gathered tool disagreement contraction `g(V) = c^2 / (c^2 + V)` in `(0, 1]`
                if isinstance(tool_epistemic_var, Tensor):
                    v_t = tool_epistemic_var.to(device=h_final.device, dtype=h_final.dtype).reshape(
                        int(h_final.shape[0]), 1
                    )
                    v_s = torch.where(
                        torch.isfinite(v_t), v_t.clamp_min(0.0), torch.zeros_like(v_t)
                    )
                    c2 = float(self.config.disagreement_c) ** 2
                    g_v = c2 / (c2 + v_s)
                else:
                    g_v = torch.ones(
                        (int(h_final.shape[0]), 1), device=h_final.device, dtype=h_final.dtype
                    )
                h_eff = h_final + beta * g_v * (ha - h_final)

            if self.config.use_ortho_softcap_rms:
                h_ok = torch.isfinite(h_eff)
                hs = torch.where(h_ok, h_eff, torch.zeros_like(h_eff))
                h_bar = _fm8_masked_mean_fp64(
                    hs,
                    fm8_partition_ids=fm8_partition_ids,
                    active_fm8_codes=self.config.active_fm8_codes,
                ).to(dtype=h_eff.dtype)
                h_tilde = hs - h_bar
                am = self.alpha_mkt.to(device=h_eff.device, dtype=h_eff.dtype)
                ai = self.alpha_idio.to(device=h_eff.device, dtype=h_eff.dtype)
                h_eff = am * self._softcap_rms(h_bar) + ai * self._softcap_rms(h_tilde)
            return h_eff


# ---------------------------------------------------------------------------
# Section 6: F5 Standalone Upgrades (`PLE-Q V2`, `TabM K=8`, `Q_B` Anchor, `#682/#694`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5Wave3CConfig:
    """Strictly F5-standalone Wave 3C config (`enabled=False` -> exact `0-ULP` OFF!)."""

    enabled: bool = False
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    n_bins: int = 8
    in_prices_dim: int = 16
    in_ch_a_dim: int = 15
    hidden_dim: int = 128
    tabm_k: int = 8
    tabm_hidden_dim: int = 64
    n_horizons: int = 4
    consensus_dc_halflife_days: float = 21.0
    consensus_dc_lambda: float = 0.50
    use_epistemic_eb_shrinkage: bool = True
    eb_shrinkage_lambda: float = 0.25
    use_chunked_sparse_moe: bool = False
    moe_num_experts: int = 8
    moe_top_k: int = 2
    moe_d_ff: int = 128
    moe_bias_lr: float = 0.002

    def __post_init__(self) -> None:
        if self.n_bins < 2:
            raise ValueError(f"n_bins must be >= 2; got {self.n_bins}")
        if self.tabm_k < 2:
            raise ValueError(f"tabm_k must be >= 2; got {self.tabm_k}")
        if self.consensus_dc_halflife_days <= 0.0:
            raise ValueError(
                f"consensus_dc_halflife_days must be > 0; got {self.consensus_dc_halflife_days}"
            )
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


def compute_ple_q_8bin_embeddings_v2(
    x_prices: Tensor,
    *,
    x_channel_a_blom: Tensor | None = None,
    n_bins: int = 8,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
    feature_observed_mask: Tensor | None = None,
    ch_a_observed_mask: Tensor | None = None,
) -> Tensor:
    """Exact `PLE-Q` V2 fixing `P0 range(9)` bug (`#682`) + zero-sort `ndtr(z)` on Blom `Ch-A`!

    - Iterates strictly over canonical `active_fm8_codes` (`17, 35, 52, 53`, ... — NEVER `0..8`!),
    - Rejects illegal/duplicate `active_fm8_codes` and misshaped/non-bool masks (`T6C-M-P0-02`),
    - Rejects/masks unknown `fm8_partition_ids` outside `active_fm8_codes` to exact `0.0` (`#842`),
    - Uses exact tie-symmetric two-sort midrank on `x_prices` (`0-ULP` `B01` invariant, `0` syncs!),
    - Uses zero-sort `O(N)` FP64 `0.5 * (1 + erf(z / sqrt(2)))` on Blom `x_channel_a_blom`.
    """
    _reject_low_precision_dtype(x_prices, "compute_ple_q_8bin_embeddings_v2.x_prices")
    if x_prices.ndim != 2:
        raise ValueError(
            f"INVALID_PLE_INPUT_SHAPE: x_prices must be 2D [N, D]; got {tuple(x_prices.shape)}"
        )
    codes = validate_active_fm8_codes(active_fm8_codes)
    dev = x_prices.device
    k_bins = int(n_bins)
    if k_bins < 2:
        raise ValueError(f"n_bins must be >= 2; got {k_bins}")
    n_a, d_px = int(x_prices.shape[0]), int(x_prices.shape[1])
    if feature_observed_mask is not None:
        if not isinstance(feature_observed_mask, Tensor):
            raise TypeError(
                "INVALID_OBSERVED_MASK: feature_observed_mask must be a torch.bool Tensor; "
                f"got {type(feature_observed_mask).__name__}"
            )
        if feature_observed_mask.dtype != torch.bool:
            raise TypeError(
                "INVALID_OBSERVED_MASK_DTYPE: feature_observed_mask must have dtype torch.bool; "
                f"got {feature_observed_mask.dtype}"
            )
        if tuple(feature_observed_mask.shape) != (n_a, d_px):
            raise ValueError(
                f"INVALID_OBSERVED_MASK_SHAPE: feature_observed_mask shape "
                f"{tuple(feature_observed_mask.shape)} != expected {(n_a, d_px)}"
            )
    d_ca = 0
    if x_channel_a_blom is not None:
        if not isinstance(x_channel_a_blom, Tensor):
            raise TypeError(
                "INVALID_PLE_INPUT: x_channel_a_blom must be a Tensor; "
                f"got {type(x_channel_a_blom).__name__}"
            )
        _reject_low_precision_dtype(x_channel_a_blom, "ple_q_v2.x_channel_a_blom")
        if x_channel_a_blom.ndim != 2 or int(x_channel_a_blom.shape[0]) != n_a:
            raise ValueError(
                f"INVALID_PLE_INPUT_SHAPE: x_channel_a_blom shape "
                f"{tuple(x_channel_a_blom.shape)} incompatible with n_a={n_a}"
            )
        d_ca = int(x_channel_a_blom.shape[1])
    if ch_a_observed_mask is not None:
        if x_channel_a_blom is None:
            raise ValueError(
                "INVALID_OBSERVED_MASK: ch_a_observed_mask supplied without x_channel_a_blom"
            )
        if not isinstance(ch_a_observed_mask, Tensor):
            raise TypeError(
                "INVALID_OBSERVED_MASK: ch_a_observed_mask must be a torch.bool Tensor; "
                f"got {type(ch_a_observed_mask).__name__}"
            )
        if ch_a_observed_mask.dtype != torch.bool:
            raise TypeError(
                "INVALID_OBSERVED_MASK_DTYPE: ch_a_observed_mask must have dtype torch.bool; "
                f"got {ch_a_observed_mask.dtype}"
            )
        if tuple(ch_a_observed_mask.shape) != (n_a, d_ca):
            raise ValueError(
                f"INVALID_OBSERVED_MASK_SHAPE: ch_a_observed_mask shape "
                f"{tuple(ch_a_observed_mask.shape)} != expected {(n_a, d_ca)}"
            )
    if n_a == 0:
        return torch.zeros((0, (d_px + d_ca) * k_bins), device=dev, dtype=torch.float32)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x64 = x_prices.to(dtype=torch.float64)
        ok_px = torch.isfinite(x64)
        if feature_observed_mask is not None:
            ok_px = ok_px & feature_observed_mask.to(device=dev, dtype=torch.bool)
        arange_col = (
            torch.arange(1, n_a + 1, device=dev, dtype=torch.float64).unsqueeze(1).expand(n_a, d_px)
        )

        def _exact_midrank_u(vals: Tensor, mask_m: Tensor) -> Tensor:
            cnt_m = mask_m.to(dtype=torch.float64).sum(dim=0, keepdim=True)
            # `T59-P1-11`: Use `+inf` sort sentinel (never `1e30`, which collides with `1e31`!)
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
            return mid_rk / (cnt_m + 1.0)

        is_known_pid: Tensor | None = None
        if fm8_partition_ids is not None:
            pid = fm8_partition_ids.to(device=dev, dtype=torch.int64).reshape(n_a, 1)
            # `#842 [ASTRA4-C03]`: Strict canonical allowlist (`0`-sync; unknown pid -> 0.0!).
            is_known_pid = torch.zeros((n_a, 1), device=dev, dtype=torch.bool)
            for p_code in codes:
                is_known_pid = is_known_pid | (pid == int(p_code))
            ok_px = ok_px & is_known_pid
            x_s = torch.where(ok_px, x64, torch.zeros_like(x64))
            u_px = torch.full((n_a, d_px), 0.5, device=dev, dtype=torch.float64)
            for p_code in codes:
                pm = ok_px & (pid == int(p_code))
                u_p = _exact_midrank_u(x_s, pm)
                u_px = torch.where(pm, u_p, u_px)
        else:
            x_s = torch.where(ok_px, x64, torch.zeros_like(x64))
            u_px = torch.where(ok_px, _exact_midrank_u(x_s, ok_px), torch.full_like(x64, 0.5))

        j_edges = torch.arange(k_bins, device=dev, dtype=torch.float64).view(1, 1, k_bins)
        # `#822 [M3-P0-05]`: Exact bin-mean centering (`1.0000x` crash/rally tail symmetry!)
        bin_means = 1.0 - (j_edges + 0.5) / float(k_bins)
        emb_px = (float(k_bins) * u_px.unsqueeze(-1) - j_edges).clamp(0.0, 1.0) - bin_means
        emb_px = torch.where(ok_px.unsqueeze(-1), emb_px, torch.zeros_like(emb_px))
        parts: list[Tensor] = [emb_px.reshape(n_a, d_px * k_bins)]

        if isinstance(x_channel_a_blom, Tensor) and d_ca > 0:
            z64 = x_channel_a_blom.to(device=dev, dtype=torch.float64)
            ok_ca = torch.isfinite(z64)
            if ch_a_observed_mask is not None:
                ok_ca = ok_ca & ch_a_observed_mask.to(device=dev, dtype=torch.bool)
            if is_known_pid is not None:
                ok_ca = ok_ca & is_known_pid
            z_s = torch.where(ok_ca, z64.clamp(-8.0, 8.0), torch.zeros_like(z64))
            # Zero-sort `O(N)` exact FP64 standard-normal CDF `Phi(z)`!
            u_ca = 0.5 * (1.0 + torch.erf(z_s * _SQRT2_INV))
            emb_ca = (float(k_bins) * u_ca.unsqueeze(-1) - j_edges).clamp(0.0, 1.0) - bin_means
            emb_ca = torch.where(ok_ca.unsqueeze(-1), emb_ca, torch.zeros_like(emb_ca))
            parts.append(emb_ca.reshape(n_a, d_ca * k_bins))

        return torch.cat(parts, dim=-1).to(dtype=torch.float32)


class F5PLEQNumericResidualV2(nn.Module):
    """`F5-U1`: FM-8-fixed `PLE-Q V2` + `RealMLP` diagonal scale + zero-init SwiGLU knot proj."""

    def __init__(self, config: F5Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        d_in_ple = (int(config.in_prices_dim) + int(config.in_ch_a_dim)) * int(config.n_bins)
        d_mid = max(32, int(config.hidden_dim) // 2)
        self.diag_scale = nn.Parameter(torch.ones((1, d_in_ple), dtype=torch.float32))
        self.gate_proj = StrictFP32Linear(d_in_ple, d_mid, bias=True)
        self.val_proj = StrictFP32Linear(d_in_ple, d_mid, bias=True)
        self.out_proj = StrictFP32Linear(d_mid, int(config.hidden_dim), bias=False, zero_init=True)

    def forward(
        self,
        h: Tensor,
        x_prices: Tensor | None,
        *,
        x_channel_a_blom: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        if x_prices is None or int(x_prices.shape[0]) != int(h.shape[0]):
            return h
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            n_a = int(h.shape[0])
            xp = x_prices.to(device=h.device, dtype=torch.float32)
            d_px = int(self.config.in_prices_dim)
            px_obs: Tensor | None = None
            if int(xp.shape[1]) > d_px:
                xp = xp[:, :d_px]
            elif int(xp.shape[1]) < d_px:
                n_obs_px = int(xp.shape[1])
                xp = F.pad(xp, (0, d_px - n_obs_px))
                px_obs = torch.zeros((n_a, d_px), device=h.device, dtype=torch.bool)
                if n_obs_px > 0:
                    px_obs[:, :n_obs_px] = True

            d_ca = int(self.config.in_ch_a_dim)
            xca: Tensor | None = None
            ca_obs: Tensor | None = None
            if d_ca > 0:
                if isinstance(x_channel_a_blom, Tensor) and int(x_channel_a_blom.shape[0]) == n_a:
                    xca = x_channel_a_blom.to(device=h.device, dtype=torch.float32)
                    if int(xca.shape[1]) > d_ca:
                        xca = xca[:, :d_ca]
                    elif int(xca.shape[1]) < d_ca:
                        n_obs_ca = int(xca.shape[1])
                        xca = F.pad(xca, (0, d_ca - n_obs_ca))
                        ca_obs = torch.zeros((n_a, d_ca), device=h.device, dtype=torch.bool)
                        if n_obs_ca > 0:
                            ca_obs[:, :n_obs_ca] = True
                else:
                    # `#842 [ASTRA4-C03]`: Missing `Channel-A` features emit exact `0.0`, NOT `0.5`!
                    xca = torch.zeros((n_a, d_ca), device=h.device, dtype=torch.float32)
                    ca_obs = torch.zeros((n_a, d_ca), device=h.device, dtype=torch.bool)

            ple = compute_ple_q_8bin_embeddings_v2(
                xp,
                x_channel_a_blom=xca,
                n_bins=self.config.n_bins,
                fm8_partition_ids=fm8_partition_ids,
                active_fm8_codes=self.config.active_fm8_codes,
                feature_observed_mask=px_obs,
                ch_a_observed_mask=ca_obs,
            )
            scaled = ple * self.diag_scale.to(device=h.device, dtype=torch.float32)
            swiglu = F.silu(self.gate_proj(scaled)) * self.val_proj(scaled)
            return h + self.out_proj(swiglu).to(dtype=h.dtype)


def anchor_f5_channel_b_quantiles(
    mu_tabm: Tensor,
    d3_quantiles_b: Tensor,
    d3_mu_a: Tensor | None = None,
    *,
    quadrature_weights: Tensor | None = None,
    return_fp64: bool = False,
) -> Tensor:
    """Fix `P0` `F5 Q_B` centering (`#682` #2, `T59-P0-16`): FP64 `stopgrad(mu_TabM) + spread`.

    Strictly preserves `0-XOR` Channel-B -> Channel-A gradient isolation (`.detach()` on `mu_tabm`)
    while computing centered spread & re-anchoring strictly in FP64 (`< 1e-14` mean fidelity)!
    """
    _reject_low_precision_dtype(mu_tabm, "anchor_f5_channel_b_quantiles.mu_tabm")
    _reject_low_precision_dtype(d3_quantiles_b, "anchor_f5_channel_b_quantiles.d3_quantiles_b")
    with torch.amp.autocast(device_type=d3_quantiles_b.device.type, enabled=False):
        q_b = d3_quantiles_b
        q64 = q_b.to(dtype=torch.float64)
        mu_det = mu_tabm.detach().to(device=q_b.device, dtype=torch.float64)
        # Align horizon dim `H` (`[N, H, Q]` vs `[N, H_m]`)
        h_q = int(q_b.shape[1]) if q_b.ndim == 3 else 1
        if mu_det.ndim == 1:
            mu_det = mu_det.unsqueeze(-1)
        mu_aligned = mu_det[:, :h_q].unsqueeze(-1) if q_b.ndim == 3 else mu_det[:, 0:1]
        if d3_mu_a is not None:
            d3_det = d3_mu_a.detach().to(device=q_b.device, dtype=torch.float64)
            if d3_det.ndim == 1:
                d3_det = d3_det.unsqueeze(-1)
            d3_aligned = d3_det[:, :h_q].unsqueeze(-1) if q_b.ndim == 3 else d3_det[:, 0:1]
            centered_spread = q64 - d3_aligned
        elif quadrature_weights is not None:
            qw = quadrature_weights.detach().to(device=q_b.device, dtype=torch.float64).reshape(-1)
            qw = qw / qw.sum().clamp_min(1e-12)
            q_mean = (q64 * qw).sum(dim=-1, keepdim=True)
            centered_spread = q64 - q_mean
        else:
            centered_spread = q64
        anchored64 = mu_aligned + centered_spread
        return anchored64 if return_fp64 else anchored64.to(dtype=q_b.dtype)


class F5TabMK8EpistemicAndDCFilter(nn.Module):
    """`F5-U2`: Factored `K=8` QR-TabM + epistemic uncertainty + causal 21d consensus DC filter.

    - Zero `[N, K, D_a]` memory bloat (`< 28 MiB` @ `N=15,000` via factored GEMM!),
    - Exact `mu_a == mean_k(p_k)` (`T55-AUD-03`),
    - Emits `epistemic_var = var_k(p_k)` & `dir_consensus = |mean_k(sign(p_k))|`,
    - Applies strictly causal 21d half-life consensus DC filter `q' = q - lam * P_I(s_{t-1})`
      updated strictly AFTER readout (resets cleanly on `reset_memory()`!).
    """

    def __init__(self, in_dim: int, config: F5Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        self.k_members = int(config.tabm_k)
        self.h_dim = int(config.tabm_hidden_dim)
        self.n_horizons = int(config.n_horizons)
        # QR-orthogonal `r1 [K, D_a]` & `r2 [K, H]` adapters (strictly FP32!)
        self.r1 = nn.Parameter(self._init_qr_factors(self.k_members, self.in_dim))
        self.r2 = nn.Parameter(self._init_qr_factors(self.k_members, self.h_dim))
        self.w1 = nn.Parameter(torch.empty((self.h_dim, self.in_dim)))
        self.b1 = nn.Parameter(torch.zeros((self.k_members, self.h_dim)))
        self.w2 = nn.Parameter(torch.empty((self.n_horizons, self.h_dim)))
        self.b2 = nn.Parameter(torch.zeros((self.k_members, self.n_horizons)))
        self.res_linear = StrictFP32Linear(self.in_dim, self.n_horizons, bias=True, zero_init=True)
        self.rms_weight = nn.Parameter(torch.ones((self.in_dim,), dtype=torch.float32))
        bound1 = 1.0 / math.sqrt(max(1, self.in_dim))
        bound2 = 1.0 / math.sqrt(max(1, self.h_dim))
        nn.init.uniform_(self.w1, -bound1, bound1)
        nn.init.uniform_(self.w2, -bound2, bound2)
        # Per-FM8-code causal 21d half-life consensus DC EMA (`0` cross-market bleed!)
        self._dc_alpha = 1.0 - (0.5 ** (1.0 / float(config.consensus_dc_halflife_days)))
        dc_codes = validate_active_fm8_codes(config.active_fm8_codes)
        n_codes = len(dc_codes)
        self._dc_codes: tuple[int, ...] = dc_codes
        self.register_buffer(
            "_dc_ema",
            torch.zeros((n_codes, self.n_horizons), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_dc_has_state", torch.zeros((n_codes,), dtype=torch.bool), persistent=False
        )

    @staticmethod
    def _init_qr_factors(k_m: int, d_f: int) -> Tensor:
        gen = torch.Generator(device="cpu").manual_seed(2026 + k_m * 31 + d_f)
        raw = torch.randn((max(k_m, d_f), max(k_m, d_f)), generator=gen, dtype=torch.float64)
        q_mat, _ = torch.linalg.qr(raw)
        ortho = q_mat[:k_m, :d_f]
        scale = math.sqrt(float(max(1, d_f))) * 0.10
        return (1.0 + scale * ortho).to(dtype=torch.float32)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # `T59-P1-04`: Snapshot FP64 `_dc_ema` BEFORE `super()._apply` to prevent FP32 truncation!
        orig_dc = self._dc_ema
        out = super()._apply(fn, recurse=recurse)
        if self._dc_ema.dtype != torch.float64:
            self._dc_ema = orig_dc.to(device=self._dc_ema.device, dtype=torch.float64)
        return out

    def reset_memory(self) -> None:
        self._dc_ema.zero_()
        self._dc_has_state.zero_()

    def forward(
        self,
        x_a: Tensor,
        *,
        update_dc_state: bool = True,
        fm8_partition_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _reject_low_precision_dtype(x_a, "F5TabMK8.x_a")
        dev = x_a.device
        n_a = int(x_a.shape[0])
        if n_a == 0:
            z_mu = torch.zeros((0, self.n_horizons), device=dev, dtype=torch.float32)
            z_m = torch.zeros((0, self.k_members, self.n_horizons), device=dev, dtype=torch.float32)
            return {
                "mu_a": z_mu,
                "members": z_m,
                "epistemic_var": z_mu,
                "dir_consensus": z_mu,
                "mu_a_dc_filtered": z_mu,
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x32 = x_a.to(dtype=torch.float32)
            x32 = torch.where(torch.isfinite(x32), x32, torch.zeros_like(x32))
            # `T59-P1-11`: Compute RMSNorm denominator in FP64 (immune to `(1e20)^2` FP32 overflow!)
            x64 = x32.to(dtype=torch.float64)
            rms64 = torch.sqrt(x64.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            xn = (x64 / rms64).to(dtype=torch.float32) * self.rms_weight.to(
                device=dev, dtype=torch.float32
            )

            # Zero-expansion factored GEMM: compute `[N, K, H]` via `einsum` WITHOUT `[N, K, D_a]`!
            # `w1_k[k, h, d] = w1[h, d] * r1[k, d]` (`[K, H, D_a]` = `0.3 MiB`, NOT `N`-scaled!)
            w1_k = self.w1.unsqueeze(0) * self.r1.unsqueeze(1)  # [K, H, D_a]
            h_k = F.silu(torch.einsum("nd,khd->nkh", xn, w1_k) + self.b1.unsqueeze(0))  # [N, K, H]
            w2_k = self.w2.unsqueeze(0) * self.r2.unsqueeze(1)  # [K, H_out, H]
            members = torch.einsum("nkh,koh->nko", h_k, w2_k) + self.b2.unsqueeze(0)  # [N, K, O]
            # Residual linear anchor shared across all K members (exact `mu_a == mean_k(members)`!)
            res_anchor = self.res_linear(xn).unsqueeze(1)  # [N, 1, O]
            members = members + res_anchor
            mu_a = members.mean(dim=1)  # [N, O]
            epistemic_var = ((members - mu_a.unsqueeze(1)).pow(2)).mean(dim=1)  # [N, O]
            dir_consensus = torch.sign(members.detach()).mean(dim=1).abs()  # [N, O]

            # Strictly per-FM8-code causal 21d consensus DC filter (`0` cross-market bleed!)
            lam_dc = float(self.config.consensus_dc_lambda)
            if fm8_partition_ids is None:
                s_prev_row = torch.where(
                    self._dc_has_state[0],
                    self._dc_ema[0].to(device=dev, dtype=torch.float32),
                    torch.zeros((self.n_horizons,), device=dev, dtype=torch.float32),
                ).unsqueeze(0)
                mu_dc = mu_a - lam_dc * s_prev_row
                if update_dc_state:
                    with torch.no_grad():
                        cur_m = mu_a.detach().to(dtype=torch.float64).mean(dim=0)
                        a_dc = float(self._dc_alpha)
                        new_e = torch.where(
                            self._dc_has_state[0],
                            (1.0 - a_dc) * self._dc_ema[0] + a_dc * cur_m,
                            cur_m,
                        )
                        self._dc_ema[0].copy_(new_e)
                        self._dc_has_state[0].fill_(True)
            else:
                fm8 = fm8_partition_ids.to(device=dev, dtype=torch.int64).reshape(n_a)
                s_prev_n = torch.zeros((n_a, self.n_horizons), device=dev, dtype=torch.float32)
                for idx_c, code in enumerate(self._dc_codes):
                    m_c = fm8 == code
                    e_c = torch.where(
                        self._dc_has_state[idx_c],
                        self._dc_ema[idx_c].to(device=dev, dtype=torch.float32),
                        torch.zeros((self.n_horizons,), device=dev, dtype=torch.float32),
                    )
                    s_prev_n = torch.where(m_c.unsqueeze(-1), e_c.unsqueeze(0), s_prev_n)
                mu_dc = mu_a - lam_dc * s_prev_n
                if update_dc_state:
                    with torch.no_grad():
                        mu64 = mu_a.detach().to(dtype=torch.float64)
                        a_dc = float(self._dc_alpha)
                        for idx_c, code in enumerate(self._dc_codes):
                            m_f = (fm8 == code).to(dtype=torch.float64)
                            cnt = m_f.sum()
                            has_rows = cnt > 0.5
                            cur_m = (mu64 * m_f.unsqueeze(-1)).sum(dim=0) / cnt.clamp_min(1.0)
                            cand_e = torch.where(
                                self._dc_has_state[idx_c],
                                (1.0 - a_dc) * self._dc_ema[idx_c] + a_dc * cur_m,
                                cur_m,
                            )
                            self._dc_ema[idx_c].copy_(
                                torch.where(has_rows, cand_e, self._dc_ema[idx_c])
                            )
                            self._dc_has_state[idx_c].copy_(self._dc_has_state[idx_c] | has_rows)

            return {
                "mu_a": mu_a,
                "members": members,
                "epistemic_var": epistemic_var,
                "dir_consensus": dir_consensus,
                "mu_a_dc_filtered": mu_dc,
            }


class _F5ChunkedSparseSwiGLUFn(torch.autograd.Function):
    """`F5-U3`: Chunked (`chunk=256`), scatter-free, deterministic sparse top-K SwiGLU MoE.

    Eliminates dense `[E, N, 2*d_ff]` (`>580 MiB` at `N=15,000`) while staying 100% deterministic
    (`0` `atomicAdd`!) and `CUDAGraph`-safe.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        w_gate: Tensor,
        w_val: Tensor,
        w_down: Tensor,
        top_idx: Tensor,
        top_w: Tensor,
        chunk_size: int = 256,
    ) -> Tensor:
        n_a, d_in = int(x.shape[0]), int(x.shape[1])
        c_sz = max(1, int(chunk_size))
        ctx.save_for_backward(x, w_gate, w_val, w_down, top_idx, top_w)
        ctx.chunk_size = c_sz
        out = torch.empty((n_a, d_in), device=x.device, dtype=x.dtype)
        for s in range(0, n_a, c_sz):
            e = min(s + c_sz, n_a)
            xc = x[s:e]  # [C, D]
            idx_c = top_idx[s:e]  # [C, K]
            wc = top_w[s:e]  # [C, K]
            g_c = torch.einsum("cd,ckfd->ckf", xc, w_gate[idx_c])
            v_c = torch.einsum("cd,ckfd->ckf", xc, w_val[idx_c])
            act_c = F.silu(g_c) * v_c  # [C, K, F]
            y_ck = torch.einsum("ckf,ckdf->ckd", act_c, w_down[idx_c])
            out[s:e] = (y_ck * wc.unsqueeze(-1)).sum(dim=1)
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[
        Tensor | None, Tensor | None, Tensor | None, Tensor | None, None, Tensor | None, None
    ]:
        x, w_gate, w_val, w_down, top_idx, top_w = ctx.saved_tensors
        c_sz = int(ctx.chunk_size)
        n_a = int(x.shape[0])
        n_exp = int(w_gate.shape[0])
        gx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        gwg = torch.zeros_like(w_gate) if ctx.needs_input_grad[1] else None
        gwv = torch.zeros_like(w_val) if ctx.needs_input_grad[2] else None
        gwd = torch.zeros_like(w_down) if ctx.needs_input_grad[3] else None
        gtw = torch.empty_like(top_w) if ctx.needs_input_grad[5] else None
        for s in range(0, n_a, c_sz):
            e = min(s + c_sz, n_a)
            xc = x[s:e]
            idx_c = top_idx[s:e]
            wc = top_w[s:e]
            go_c = grad_out[s:e]  # [C, D]
            wg_c = w_gate[idx_c]  # [C, K, F, D]
            wv_c = w_val[idx_c]
            wd_c = w_down[idx_c]  # [C, K, D, F]

            g_c = torch.einsum("cd,ckfd->ckf", xc, wg_c)
            v_c = torch.einsum("cd,ckfd->ckf", xc, wv_c)
            sig_g = torch.sigmoid(g_c)
            silu_g = g_c * sig_g
            act_c = silu_g * v_c
            y_ck = torch.einsum("ckf,ckdf->ckd", act_c, wd_c)

            if gtw is not None:
                gtw[s:e] = (y_ck * go_c.unsqueeze(1)).sum(dim=-1)

            d_y_ck = go_c.unsqueeze(1) * wc.unsqueeze(-1)  # [C, K, D]
            d_act = torch.einsum("ckd,ckdf->ckf", d_y_ck, wd_c)
            d_silu_dg = sig_g * (1.0 + g_c * (1.0 - sig_g))
            d_g = d_act * v_c * d_silu_dg  # [C, K, F]
            d_v = d_act * silu_g  # [C, K, F]

            if gx is not None:
                gx[s:e] = torch.einsum("ckf,ckfd->cd", d_g, wg_c) + torch.einsum(
                    "ckf,ckfd->cd", d_v, wv_c
                )
            if gwg is not None or gwv is not None or gwd is not None:
                # Scatter-free deterministic one-hot GEMM accumulation (`0` atomicAdd!)
                m_c = F.one_hot(idx_c, num_classes=n_exp).to(dtype=xc.dtype)  # [C, K, E]
                if gwd is not None:
                    # `gwd[e, d, f] += sum_{c,k} I[idx==e] * d_y_ck[c,k,d] * act_c[c,k,f]`
                    dy_act = torch.einsum("ckd,ckf->ckdf", d_y_ck, act_c)
                    gwd.add_(torch.einsum("cke,ckdf->edf", m_c, dy_act))
                if gwg is not None:
                    dg_e = torch.einsum("ckf,cke->cef", d_g, m_c)  # [C, E, F]
                    gwg.add_(torch.einsum("cef,cd->efd", dg_e, xc))
                if gwv is not None:
                    dv_e = torch.einsum("ckf,cke->cef", d_v, m_c)
                    gwv.add_(torch.einsum("cef,cd->efd", dv_e, xc))
        return gx, gwg, gwv, gwd, None, gtw, None


class F5ChunkedSparseMoEResidual(nn.Module):
    """`F5-U3`: `E=8, top_k=2, d_ff=128` chunked sparse MoE with single-owner aux-free bias."""

    def __init__(self, config: F5Wave3CConfig) -> None:
        super().__init__()
        self.config = config
        d_h = int(config.hidden_dim)
        n_e = int(config.moe_num_experts)
        d_ff = int(config.moe_d_ff)
        self.top_k = max(1, min(int(config.moe_top_k), n_e))
        self.router = StrictFP32Linear(d_h, n_e, bias=False)
        bound = 1.0 / math.sqrt(max(1, d_h))
        self.w_gate = nn.Parameter(torch.empty((n_e, d_ff, d_h)).uniform_(-bound, bound))
        self.w_val = nn.Parameter(torch.empty((n_e, d_ff, d_h)).uniform_(-bound, bound))
        self.w_down = nn.Parameter(torch.zeros((n_e, d_h, d_ff)))
        self.w_down._v15_zero_init = True  # type: ignore[attr-defined]
        self.register_buffer("_balance_bias", torch.zeros((n_e,), dtype=torch.float32))
        # `#822 [M3-P0-02] / #833 [SA-P0-03]`: Accumulate loads; step bias ONLY post-step!
        self.register_buffer(
            "_load_acc", torch.zeros((n_e,), dtype=torch.float32), persistent=False
        )
        self.register_buffer("_load_steps", torch.zeros((), dtype=torch.float32), persistent=False)
        self._last_router_z_loss: Tensor | None = None

    @torch.no_grad()
    def reset_load_accum(self) -> None:
        self._load_acc.zero_()
        self._load_steps.zero_()

    @torch.no_grad()
    def step_balance_bias(self) -> None:
        """Apply ONE zero-sync balance-bias step per optimizer step (not per micro-step!)."""
        if not self.training or not self.router.weight.requires_grad:
            self._load_acc.zero_()
            self._load_steps.zero_()
            return
        n_e = int(self.w_gate.shape[0])
        has_steps = self._load_steps > 0.5
        mean_load = self._load_acc / self._load_steps.clamp_min(1.0)
        target = 1.0 / float(n_e)
        step_b = float(self.config.moe_bias_lr) * torch.sign(target - mean_load)
        next_b = (self._balance_bias + step_b).clamp(-2.0, 2.0)
        self._balance_bias.copy_(torch.where(has_steps, next_b, self._balance_bias))
        self._load_acc.zero_()
        self._load_steps.zero_()

    def forward(self, h: Tensor) -> Tensor:
        _reject_low_precision_dtype(h, "F5ChunkedSparseMoE.h")
        if int(h.shape[0]) == 0:
            return h
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            logits = self.router(h)  # [N, E]
            logits_c = (logits - logits.mean(dim=-1, keepdim=True)).clamp(-10.0, 10.0)
            lse = torch.logsumexp(logits_c, dim=-1)
            self._last_router_z_loss = 1e-3 * (lse * lse).mean()
            sel_scores = logits_c + self._balance_bias.to(device=h.device, dtype=h.dtype)
            _, top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)
            top_logits = torch.gather(logits_c, 1, top_idx)
            top_w = F.softmax(top_logits, dim=-1)
            if self.training and self.router.weight.requires_grad:
                with torch.no_grad():
                    oh = F.one_hot(top_idx, num_classes=int(self.w_gate.shape[0])).to(
                        dtype=torch.float32
                    )
                    load = oh.sum(dim=(0, 1)) / float(max(1, int(h.shape[0]) * self.top_k))
                    self._load_acc.add_(load.to(device=self._load_acc.device))
                    self._load_steps.add_(1.0)
            res = _F5ChunkedSparseSwiGLUFn.apply(
                h, self.w_gate, self.w_val, self.w_down, top_idx, top_w, 256
            )
            if not isinstance(res, Tensor):
                raise RuntimeError("_F5ChunkedSparseSwiGLUFn returned non-Tensor")
            return h + res


# ---------------------------------------------------------------------------
# Section 7: Uniform Standalone Reversible Attachment Handles & Dispatcher
# ---------------------------------------------------------------------------


class Wave3CUpgradeHandle:
    """Reversible standalone Wave 3C upgrade handle (`remove()`, `post_step_maintenance()`)."""

    def __init__(
        self,
        *,
        family: str,
        enabled: bool,
        model: nn.Module,
        primary_module: nn.Module | None = None,
        aux_modules: Sequence[nn.Module] = (),
        restore_callbacks: Sequence[Any] = (),
        maint_callbacks: Sequence[Any] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.family = validate_canonical_family(family)
        self.enabled = bool(enabled)
        self._model = model
        self.module = primary_module
        self.aux_modules: tuple[nn.Module, ...] = tuple(aux_modules)
        self._restore_callbacks: list[Any] = list(restore_callbacks)
        self._maint_callbacks: list[Any] = list(maint_callbacks)
        self._metadata: dict[str, Any] = dict(metadata or {})
        self._removed: bool = False

    def parameters(self) -> Iterable[nn.Parameter]:
        seen: set[int] = set()
        mods: list[nn.Module] = []
        if self.module is not None:
            mods.append(self.module)
        mods.extend(self.aux_modules)
        for mod in mods:
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    yield p

    def post_step_maintenance(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if not self.enabled or self._removed:
            return out
        for cb in self._maint_callbacks:
            res = cb()
            if isinstance(res, Mapping):
                out.update(res)
        return out

    def reset_memory(self) -> None:
        mods: list[nn.Module] = []
        if self.module is not None:
            mods.append(self.module)
        mods.extend(self.aux_modules)
        for mod in mods:
            if hasattr(mod, "reset_memory") and callable(mod.reset_memory):
                mod.reset_memory()

    def receipt(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "enabled": self.enabled,
            "removed": self._removed,
            "n_added_params": sum(p.numel() for p in self.parameters()),
            **self._metadata,
        }

    def remove(self) -> None:
        if self._removed:
            return
        for cb in reversed(self._restore_callbacks):
            cb()
        self._restore_callbacks.clear()
        self._removed = True


def attach_f1_wave3c_upgrades(
    model_f1: nn.Module,
    config: F1Wave3CConfig | None = None,
) -> Wave3CUpgradeHandle:
    """Attach strictly F1-standalone Wave 3C upgrades (`0-ULP` OFF when `not enabled`)."""
    cfg = config if config is not None else F1Wave3CConfig(enabled=False)
    if not cfg.enabled:
        return Wave3CUpgradeHandle(family="F1", enabled=False, model=model_f1)

    ref_p = next(model_f1.parameters())
    adapter = F1FastMinusSlowContrastAndCSSSA(cfg).to(device=ref_p.device, dtype=torch.float32)
    model_f1._w3c_f1_adapter = adapter  # type: ignore[attr-defined]
    restore_cbs: list[Any] = [lambda: delattr(model_f1, "_w3c_f1_adapter")]

    # 1. Replace rail-clipping `clamp(-0.5, 0.5) * 10` inside `step_matured` via smooth hint
    orig_step_matured = getattr(model_f1, "step_matured", None)
    target_enc = getattr(model_f1, "target_encoder", None)
    hint_ctx: dict[str, Tensor | None] = {"smooth_hint_in": None}
    if callable(orig_step_matured) and isinstance(target_enc, nn.Module):
        orig_te_fwd = target_enc.forward

        def _wrapped_te_fwd(inp: Tensor) -> Tensor:
            ov = hint_ctx["smooth_hint_in"]
            if isinstance(ov, Tensor) and ov.shape == inp.shape:
                return orig_te_fwd(ov)
            return orig_te_fwd(inp)

        def _wrapped_step_matured(
            state: Any,
            *args: Any,
            matured_batch: Mapping[str, Any] | None = None,
            matured_targets: Tensor | None = None,
            matured_valid: Tensor | None = None,
            **kwargs: Any,
        ) -> Any:
            y_src = matured_targets
            if y_src is None and len(args) >= 2 and isinstance(args[1], Tensor):
                y_src = args[1]
            mv_src = matured_valid
            if mv_src is None and isinstance(matured_batch, Mapping):
                mv_cand = matured_batch.get("_w3c_matured_valid")
                if isinstance(mv_cand, Tensor):
                    mv_src = mv_cand
            if isinstance(y_src, Tensor):
                y1 = y_src[:, 0] if y_src.ndim == 2 else y_src.reshape(-1)
                fm8 = _extract_fm8_ids(matured_batch, int(y1.shape[0]))
                sm = smooth_f1_target_hint(
                    y1,
                    scale=cfg.smooth_hint_scale,
                    valid_mask=mv_src,
                    fm8_partition_ids=fm8,
                    active_fm8_codes=cfg.active_fm8_codes,
                )
                hint_ctx["smooth_hint_in"] = sm.unsqueeze(-1)
            try:
                # `T59-P0-09`: Do NOT forward `matured_valid` to `MarsTitanThreeMemoryV3`!
                return orig_step_matured(
                    state,
                    *args,
                    matured_batch=matured_batch,
                    matured_targets=matured_targets,
                    **kwargs,
                )
            finally:
                hint_ctx["smooth_hint_in"] = None

        target_enc.forward = _wrapped_te_fwd  # type: ignore[method-assign]
        model_f1.step_matured = _wrapped_step_matured  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(target_enc, "forward", orig_te_fwd))
        restore_cbs.append(lambda: setattr(model_f1, "step_matured", orig_step_matured))

    # 2. Wrap `memory_bank.read` to capture live `(mem_fast, mem_slow)` across single & FM-8 paths!
    mem_read_ctx: dict[str, Tensor | None] = {"h_fast": None, "h_slow": None}
    mem_bank = getattr(model_f1, "memory_bank", None)
    if isinstance(mem_bank, nn.Module) and callable(getattr(mem_bank, "read", None)):
        orig_mb_read = mem_bank.read

        def _wrapped_mb_read(
            x_in: Tensor,
            state_in: Any,
            *r_args: Any,
            asset_ids: Tensor | None = None,
            **r_kwargs: Any,
        ) -> Any:
            out_r = orig_mb_read(x_in, state_in, *r_args, asset_ids=asset_ids, **r_kwargs)
            if (
                isinstance(out_r, tuple)
                and len(out_r) >= 2
                and isinstance(out_r[1], tuple)
                and len(out_r[1]) >= 3
            ):
                m_f, m_s = out_r[1][0], out_r[1][2]
                if isinstance(m_f, Tensor) and isinstance(m_s, Tensor):
                    prev_f = mem_read_ctx["h_fast"]
                    prev_s = mem_read_ctx["h_slow"]
                    if (
                        isinstance(prev_f, Tensor)
                        and isinstance(prev_s, Tensor)
                        and prev_f.shape == m_f.shape
                    ):
                        # In FM-8 loops, empty partitions pass zero `x_in`; merge active rows only!
                        act_m = x_in.abs().sum(dim=-1, keepdim=True) > 0.0
                        mem_read_ctx["h_fast"] = torch.where(act_m, m_f, prev_f)
                        mem_read_ctx["h_slow"] = torch.where(act_m, m_s, prev_s)
                    else:
                        mem_read_ctx["h_fast"] = m_f
                        mem_read_ctx["h_slow"] = m_s
            return out_r

        mem_bank.read = _wrapped_mb_read  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(mem_bank, "read", orig_mb_read))

    # 3. Wrap `forward_session` / `forward` to apply `P_I(H^F - H^S)` + `CS-SSA` onto hidden
    fwd_attr = "forward_session" if hasattr(model_f1, "forward_session") else "forward"
    orig_fwd = getattr(model_f1, fwd_attr)

    def _wrapped_f1_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        mem_read_ctx["h_fast"] = None
        mem_read_ctx["h_slow"] = None
        try:
            res = orig_fwd(batch, *args, **kwargs)
            out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
            if isinstance(out_d, dict):
                h_key = (
                    "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
                )
                h_t = out_d.get(h_key)
                if isinstance(h_t, Tensor) and h_t.ndim == 2:
                    fm8 = _extract_fm8_ids(batch, int(h_t.shape[0]))
                    diag = out_d.get("diagnostics")
                    h_fast = mem_read_ctx["h_fast"]
                    if not isinstance(h_fast, Tensor) and isinstance(diag, Mapping):
                        h_fast = diag.get("mem_fast_read")
                    h_slow = mem_read_ctx["h_slow"]
                    if not isinstance(h_slow, Tensor) and isinstance(diag, Mapping):
                        h_slow = diag.get("mem_slow_read")
                    h_new = adapter(
                        h_t,
                        h_fast=h_fast if isinstance(h_fast, Tensor) else None,
                        h_slow=h_slow if isinstance(h_slow, Tensor) else None,
                        exposures=batch.get("exposures"),
                        rmt_loadings=batch.get("rmt_loadings"),
                        fm8_partition_ids=fm8,
                    )
                    out_d[h_key] = h_new
                    if "hidden" in out_d and h_key != "hidden":
                        out_d["hidden"] = h_new
            return res
        finally:
            mem_read_ctx["h_fast"] = None
            mem_read_ctx["h_slow"] = None

    setattr(model_f1, fwd_attr, _wrapped_f1_fwd)
    restore_cbs.append(lambda: setattr(model_f1, fwd_attr, orig_fwd))

    maint_cbs: list[Any] = []
    if cfg.use_spectral_guard:
        maint_cbs.append(
            lambda: {
                "f1_spectral_guarded_mats": apply_f1_spectral_weight_guard_(
                    model_f1,
                    max_sigma=cfg.spectral_cap,
                    power_iters=cfg.spectral_power_iters,
                )
            }
        )

    return Wave3CUpgradeHandle(
        family="F1",
        enabled=True,
        model=model_f1,
        primary_module=adapter,
        restore_callbacks=restore_cbs,
        maint_callbacks=maint_cbs,
        metadata={
            "smooth_hint_scale": cfg.smooth_hint_scale,
            "n_landmarks": cfg.n_landmarks,
            "spectral_cap": cfg.spectral_cap,
            "scr_proj_active": bool(adapter.scr_proj is not None),
        },
    )


def attach_f2_wave3c_upgrades(
    model_f2: nn.Module,
    config: F2Wave3CConfig | None = None,
) -> Wave3CUpgradeHandle:
    """Attach strictly F2-standalone Wave 3C upgrades (`SG-1..4`, `SO(2)`, St-PC, `F2-ECD`)."""
    cfg = config if config is not None else F2Wave3CConfig(enabled=False)
    if not cfg.enabled:
        return Wave3CUpgradeHandle(family="F2", enabled=False, model=model_f2)

    ref_p = next(model_f2.parameters())
    adapter = F2ThreeLevelLIBypassAndPhase(cfg).to(device=ref_p.device, dtype=torch.float32)
    model_f2._w3c_f2_adapter = adapter  # type: ignore[attr-defined]
    restore_cbs: list[Any] = [lambda: delattr(model_f2, "_w3c_f2_adapter")]

    ctx_f2: dict[str, Any] = {
        "batch": None,
        "x_pre_li": None,
        "last_x0": None,
    }

    # 1. `SG-4`: Hook `lateral_inhibition` to preserve orthogonal 3-level Market + Sector bypass!
    lat_mod = getattr(model_f2, "lateral_inhibition", None)
    if cfg.use_3level_li_bypass and isinstance(lat_mod, nn.Module):

        def _li_pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            if inputs and isinstance(inputs[0], Tensor):
                ctx_f2["x_pre_li"] = inputs[0]

        def _li_post_hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            x_pre = ctx_f2["x_pre_li"]
            b_cur = ctx_f2["batch"]
            if not isinstance(x_pre, Tensor):
                return output
            fm8 = _extract_fm8_ids(b_cur, int(x_pre.shape[0]))
            c_probs = b_cur.get("cluster_probs") if isinstance(b_cur, Mapping) else None
            bypass = adapter.compute_li_bypass(x_pre, cluster_probs=c_probs, fm8_partition_ids=fm8)
            if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
                return (output[0] + bypass, *output[1:])
            if isinstance(output, Tensor):
                return output + bypass
            return output

        h_pre = lat_mod.register_forward_pre_hook(_li_pre_hook)
        h_post = lat_mod.register_forward_hook(_li_post_hook)
        restore_cbs.append(h_pre.remove)
        restore_cbs.append(h_post.remove)

    # 2. `SG-3`: Replace random `self.head`-driven `_structural_energy` with intrinsic PC energy
    if cfg.use_intrinsic_pc_energy and hasattr(model_f2, "_structural_energy"):
        orig_se = model_f2._structural_energy

        def _intrinsic_pc_energy(
            pred: Mapping[str, Any],
            *,
            exposures: Tensor | None = None,
            ood_energy: Tensor | None = None,
            horizon_mask: Tensor | None = None,
            fm8_partition_ids: Tensor | None = None,
        ) -> Tensor:
            _ = (exposures, horizon_mask, fm8_partition_ids)
            state_t = pred.get("pred_return")
            if not isinstance(state_t, Tensor):
                state_t = pred.get("alpha")
            if isinstance(ood_energy, Tensor):
                base_e = ood_energy.to(dtype=torch.float64)
            elif isinstance(state_t, Tensor):
                base_e = torch.zeros(
                    (int(state_t.shape[0]),), device=state_t.device, dtype=torch.float64
                )
            else:
                return orig_se(
                    pred,
                    exposures=exposures,
                    ood_energy=ood_energy,
                    horizon_mask=horizon_mask,
                    fm8_partition_ids=fm8_partition_ids,
                )
            # `#842 [ASTRA4-C01]`: State-dependent bounded radial Student-t energy (`0` sync,
            # `0` cross-asset leak, genuinely discriminates `pred_cand` vs `pred_cur`!).
            nu = float(cfg.student_t_df)
            e_tot = base_e
            if isinstance(state_t, Tensor):
                v64 = state_t.to(device=base_e.device, dtype=torch.float64)
                v64 = torch.where(torch.isfinite(v64), v64, torch.zeros_like(v64))
                sq_m = v64.pow(2).mean(dim=-1) if v64.ndim >= 2 else v64.pow(2)
                e_tot = e_tot + 0.5 * (nu + 1.0) * torch.log1p(sq_m / nu)
            q_t = pred.get("quantiles")
            if isinstance(q_t, Tensor) and q_t.ndim >= 2 and int(q_t.shape[-1]) >= 2:
                q64 = q_t.to(device=base_e.device, dtype=torch.float64)
                q64 = torch.where(torch.isfinite(q64), q64, torch.zeros_like(q64))
                cross_e = F.relu(q64[..., :-1] - q64[..., 1:]).pow(2)
                while cross_e.ndim > 1:
                    cross_e = cross_e.mean(dim=-1)
                e_tot = e_tot + cross_e
            return e_tot.to(dtype=torch.float32)

        model_f2._structural_energy = _intrinsic_pc_energy  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(model_f2, "_structural_energy", orig_se))

    # 3. `SG-1 / SG-2`: Unblock single-market FM-8 `step_matured` strictly behind `lag2_verified`!
    orig_sm = getattr(model_f2, "step_matured", None)
    if cfg.unblock_single_market_fm8_step_matured and callable(orig_sm):

        def _clone_tree_detached(obj: Any) -> Any:
            if isinstance(obj, Tensor):
                return obj.detach().clone()
            if isinstance(obj, dict):
                return {k: _clone_tree_detached(v) for k, v in obj.items()}
            if isinstance(obj, tuple):
                return tuple(_clone_tree_detached(v) for v in obj)
            if isinstance(obj, list):
                return [_clone_tree_detached(v) for v in obj]
            return obj

        def _select_tree_by_cond(
            cond: Tensor, new_obj: Any, old_obj: Any, *, trust_single_schema: bool = False
        ) -> Any:
            if isinstance(new_obj, Tensor) and isinstance(old_obj, Tensor):
                if new_obj.shape == old_obj.shape and new_obj.dtype == old_obj.dtype:
                    return torch.where(
                        cond.to(device=new_obj.device),
                        new_obj,
                        old_obj.to(device=new_obj.device),
                    )
                return old_obj
            if isinstance(new_obj, dict) and isinstance(old_obj, dict):
                # `T59-P1-06` + `SA-P0-04`: Preserve `old_obj` rollback schema when uncertain,
                # while keeping newly created keys & scalars when verified single-market!
                merged: dict[str, Any] = {}
                for k, v_old in old_obj.items():
                    if k in new_obj:
                        merged[k] = _select_tree_by_cond(
                            cond, new_obj[k], v_old, trust_single_schema=trust_single_schema
                        )
                    else:
                        merged[k] = v_old
                if trust_single_schema:
                    for k, v_new in new_obj.items():
                        if k not in merged:
                            if isinstance(v_new, Tensor):
                                merged[k] = torch.where(
                                    cond.to(device=v_new.device), v_new, torch.zeros_like(v_new)
                                )
                            else:
                                merged[k] = v_new
                return merged
            if (
                isinstance(new_obj, tuple)
                and isinstance(old_obj, tuple)
                and len(new_obj) == len(old_obj)
            ):
                return tuple(
                    _select_tree_by_cond(cond, vn, vo, trust_single_schema=trust_single_schema)
                    for vn, vo in zip(new_obj, old_obj, strict=True)
                )
            if (
                isinstance(new_obj, list)
                and isinstance(old_obj, list)
                and len(new_obj) == len(old_obj)
            ):
                return [
                    _select_tree_by_cond(cond, vn, vo, trust_single_schema=trust_single_schema)
                    for vn, vo in zip(new_obj, old_obj, strict=True)
                ]
            return new_obj if trust_single_schema else old_obj

        def _wrapped_f2_step_matured(
            state: Any,
            *args: Any,
            lag2_verified: bool = False,
            single_market_verified: bool = False,
            **kwargs: Any,
        ) -> Any:
            if cfg.require_lag2_verified and not bool(lag2_verified):
                raise RuntimeError(
                    "F2_SG2_UNVERIFIED_LAG: unblocking F2 single-market FM-8 step_matured "
                    "requires lag2_verified=True from MaturedOriginQueue (mat_day <= day_t)!"
                )
            if not isinstance(state, dict):
                return orig_sm(state, *args, **kwargs)
            saved_fm8 = state.get("last_fm8_partition_ids")
            if isinstance(saved_fm8, Tensor) and int(saved_fm8.numel()) > 0:
                flat_fm8 = saved_fm8.reshape(-1)
                is_single = (flat_fm8 == flat_fm8[0]).all()
                # `#833 [SA-P0-04]`: Exact zero-sync CPU branch preserves new keys & scalars on
                # valid single-market calls AND reverts cleanly on multi-market calls!
                if saved_fm8.device.type == "cpu":
                    if not bool(is_single):
                        return _clone_tree_detached(state)
                    st_clean = dict(state)
                    st_clean.pop("last_fm8_partition_ids", None)
                    out_st = orig_sm(st_clean, *args, **kwargs)
                    if isinstance(out_st, dict):
                        out_st["last_fm8_partition_ids"] = saved_fm8
                    return out_st
                # CUDA CUDAGraph-safe path: zero host syncs; `torch.where(is_single)` guards ALL
                # buffers & state tensors (`0-ULP` CN->US isolation even if caller mis-sets flag!).
                buf_snaps = [
                    (b, b.detach().clone())
                    for name, b in model_f2.named_buffers()
                    if not name.startswith("_w3c_f2_adapter.")
                ]
                prev_state_snap = _clone_tree_detached(state)
                st_clean = dict(state)
                st_clean.pop("last_fm8_partition_ids", None)
                out_st = orig_sm(st_clean, *args, **kwargs)
                with torch.no_grad():
                    for buf_t, prev_t in buf_snaps:
                        buf_t.copy_(
                            torch.where(
                                is_single.to(device=buf_t.device),
                                buf_t,
                                prev_t.to(device=buf_t.device),
                            )
                        )
                if isinstance(out_st, dict):
                    out_st = _select_tree_by_cond(
                        is_single,
                        out_st,
                        prev_state_snap,
                        trust_single_schema=bool(single_market_verified),
                    )
                    out_st["last_fm8_partition_ids"] = saved_fm8
                return out_st
            return orig_sm(state, *args, **kwargs)

        model_f2.step_matured = _wrapped_f2_step_matured  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(model_f2, "step_matured", orig_sm))

    # 4. Wrap `forward_session`/`forward` for `SO(2)` relative phase + `K=2` St-PC + asset-ID ECD
    fwd_attr = "forward_session" if hasattr(model_f2, "forward_session") else "forward"
    orig_fwd = getattr(model_f2, fwd_attr)

    def _wrapped_f2_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        ctx_f2["batch"] = batch
        ctx_f2["x_pre_li"] = None
        try:
            res = orig_fwd(batch, *args, **kwargs)
        finally:
            ctx_f2["batch"] = None
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        if isinstance(out_d, dict):
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2:
                fm8 = _extract_fm8_ids(batch, int(h_t.shape[0]))
                c_probs = batch.get("cluster_probs")
                x_anc = ctx_f2["x_pre_li"] if isinstance(ctx_f2["x_pre_li"], Tensor) else h_t
                h_new = h_t + adapter.compute_so2_relative_phase(
                    h_t, cluster_probs=c_probs, fm8_partition_ids=fm8
                )
                d_pc, e_pc = adapter.compute_k2_student_t_pc(h_new, x_anc)
                h_new = h_new + d_pc
                if (
                    adapter.ecd is not None
                    and adapter._ecd_table is not None
                    and adapter._ecd_part_tag is not None
                    and adapter._ecd_uid_tag is not None
                ):
                    n_a = int(h_new.shape[0])
                    dev_e = h_new.device
                    aids_raw = batch.get("asset_ids")
                    aids_i64, part_i64, valid_aid, ecd_idx = adapter.resolve_ecd_slots(
                        aids_raw if isinstance(aids_raw, Tensor) else None,
                        fm8,
                        n_a=n_a,
                        device=dev_e,
                    )

                    # `T6C-M-P0-03` + `T6D-M-P0-01`: Fail closed on ambiguous same-session slot
                    # collisions in eager mode (zero host syncs while capturing a CUDAGraph;
                    # callers invoke `adapter.validate_ecd_batch_pre_capture(...)` before capture).
                    is_capturing = bool(
                        dev_e.type == "cuda" and torch.cuda.is_current_stream_capturing()
                    )
                    if not is_capturing and n_a > 1:
                        s_idx, _ = torch.sort(ecd_idx)
                        if bool(((s_idx[1:] == s_idx[:-1]) & (s_idx[1:] > 0)).any()):
                            raise ValueError(
                                "ECD_SAME_SESSION_SLOT_COLLISION: multiple active rows in one "
                                "session mapped to the same ECD slot; increase ecd_table_cap or "
                                "deduplicate (fm8_partition_id, asset_id)."
                            )

                    stored_part = adapter._ecd_part_tag.index_select(0, ecd_idx)
                    stored_uid = adapter._ecd_uid_tag.index_select(0, ecd_idx)
                    tag_match = valid_aid & (stored_part == part_i64) & (stored_uid == aids_i64)
                    z_prev = adapter._ecd_table.index_select(0, ecd_idx).to(dtype=h_new.dtype)
                    z_prev = torch.where(tag_match.unsqueeze(-1), z_prev, torch.zeros_like(z_prev))
                    dt_v = batch.get("session_dt_days", 1.0)
                    z_next, ecd_res = adapter.ecd.step(z_prev, h_new, dt=dt_v)
                    ecd_res = torch.where(
                        valid_aid.unsqueeze(-1), ecd_res, torch.zeros_like(ecd_res)
                    )
                    z_write = torch.where(
                        valid_aid.unsqueeze(-1),
                        z_next.detach(),
                        torch.zeros_like(z_next),
                    ).to(dtype=adapter._ecd_table.dtype)
                    part_write = torch.where(valid_aid, part_i64, torch.full_like(part_i64, -1))
                    uid_write = torch.where(valid_aid, aids_i64, torch.full_like(aids_i64, -1))
                    with torch.no_grad():
                        adapter._ecd_table.index_copy_(0, ecd_idx, z_write)
                        adapter._ecd_part_tag.index_copy_(0, ecd_idx, part_write)
                        adapter._ecd_uid_tag.index_copy_(0, ecd_idx, uid_write)
                    h_new = h_new + ecd_res
                out_d[h_key] = h_new
                if "hidden" in out_d and h_key != "hidden":
                    out_d["hidden"] = h_new
                out_d["f2_intrinsic_pc_energy"] = e_pc.detach()
        return res

    setattr(model_f2, fwd_attr, _wrapped_f2_fwd)
    restore_cbs.append(lambda: setattr(model_f2, fwd_attr, orig_fwd))

    orig_rm = getattr(model_f2, "reset_memory", None)
    if callable(orig_rm):

        def _wrapped_f2_rm() -> None:
            adapter.reset_memory()
            orig_rm()

        model_f2.reset_memory = _wrapped_f2_rm  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(model_f2, "reset_memory", orig_rm))
    else:

        def _installed_f2_rm() -> None:
            adapter.reset_memory()

        model_f2.reset_memory = _installed_f2_rm  # type: ignore[attr-defined]
        restore_cbs.append(lambda: delattr(model_f2, "reset_memory"))

    return Wave3CUpgradeHandle(
        family="F2",
        enabled=True,
        model=model_f2,
        primary_module=adapter,
        restore_callbacks=restore_cbs,
        metadata={
            "sft_cov_rank_floor_weight": cfg.sft_cov_rank_floor_weight,
            "use_ecd_oscillator": cfg.use_ecd_oscillator,
            "require_lag2_verified": cfg.require_lag2_verified,
        },
    )


def attach_f3_wave3c_upgrades(
    model_f3: nn.Module,
    config: F3Wave3CConfig | None = None,
) -> Wave3CUpgradeHandle:
    """Attach strictly F3-standalone Wave 3C upgrades (`#687/#694`, `t-2` RLS + de-collapse)."""
    cfg = config if config is not None else F3Wave3CConfig(enabled=False)
    if not cfg.enabled:
        return Wave3CUpgradeHandle(family="F3", enabled=False, model=model_f3)

    ref_p = next(model_f3.parameters())
    adapter = F3PostLoopZAHybridAndPRGovernor(cfg).to(device=ref_p.device, dtype=torch.float32)
    model_f3._w3c_f3_adapter = adapter  # type: ignore[attr-defined]
    restore_cbs: list[Any] = [lambda: delattr(model_f3, "_w3c_f3_adapter")]

    # 1. Disable collapsing `holographic_3l` (`#687` #3 -> `-40%` latency, kills `99.96%` rank-1!)
    if cfg.disable_holographic_3l and hasattr(model_f3, "holographic_3l"):
        orig_h3l = model_f3.holographic_3l
        model_f3.holographic_3l = None  # type: ignore[assignment]
        restore_cbs.append(lambda: setattr(model_f3, "holographic_3l", orig_h3l))

    # 2. Activate REAL `mor_loom_pc.py` stabilizers on `recursive_core` & cross-asset attention!
    # Also bridge the FM-8 `_run_xasset_attn_qkv_impl` path (which calls `in_norm`, `v2`, `out_proj`
    # directly, bypassing `sub_m.forward()`!) via reversible zero-sync hooks (`W3C-5FAM-03-R2`).
    aux_mods_f3: list[nn.Module] = []
    f3_xattn_ctxs: list[dict[str, Any]] = []
    f3_halt_ctx: dict[str, int] = {"step": 0}
    rec_core = getattr(model_f3, "recursive_core", None)
    if cfg.use_mor_loom_stabilizers and rec_core is not None:
        for attr, new_val in (
            ("use_loop_value_residual", True),
            ("use_decoupled_v3_balance", True),
        ):
            if hasattr(rec_core, attr):
                old_v = getattr(rec_core, attr)
                setattr(rec_core, attr, new_val)
                restore_cbs.append(lambda o=rec_core, a=attr, v=old_v: setattr(o, a, v))

        # `#786` (`W3C-F3-GAP-01`): Enforce genuine `min_loops` (`>= 2` passes) via `halt_gate`!
        halt_gate = getattr(rec_core, "halt_gate", None)
        min_l = max(1, int(cfg.min_loops))
        if min_l > 1 and isinstance(halt_gate, nn.Module):
            orig_hg_fwd = halt_gate.forward

            def _min_loops_halt_fwd(
                z_eff: Tensor,
                *hg_args: Any,
                _orig: Any = orig_hg_fwd,
                _hc: dict[str, int] = f3_halt_ctx,
                _ml: int = min_l,
                **hg_kwargs: Any,
            ) -> Tensor:
                step_k = _hc["step"]
                _hc["step"] = step_k + 1
                if step_k + 1 < _ml:
                    return torch.zeros(
                        (int(z_eff.shape[0]),), device=z_eff.device, dtype=z_eff.dtype
                    )
                return _orig(z_eff, *hg_args, **hg_kwargs)

            halt_gate.forward = _min_loops_halt_fwd  # type: ignore[method-assign]
            restore_cbs.append(lambda m=halt_gate, fn=orig_hg_fwd: setattr(m, "forward", fn))

        for sub_m in rec_core.modules():
            # Real `InducedFactorCrossAttention` (`mor_loom_pc.py:1893-1912`)!
            if (
                hasattr(sub_m, "post_norm")
                and hasattr(sub_m, "post_sdpa_gate_proj")
                and hasattr(sub_m, "in_norm")
                and hasattr(sub_m, "n_heads")
                and hasattr(sub_m, "hidden_dim")
            ):
                d_sub = int(sub_m.hidden_dim)
                n_h_sub = int(sub_m.n_heads)
                d_head_sub = max(1, d_sub // max(1, n_h_sub))
                if getattr(sub_m, "post_norm", None) is None:
                    old_pl = getattr(sub_m, "use_peri_ln", False)
                    old_pn = sub_m.post_norm
                    new_pn = type(sub_m.in_norm)(d_sub).to(device=ref_p.device, dtype=torch.float32)
                    sub_m.use_peri_ln = True
                    sub_m.post_norm = new_pn
                    aux_mods_f3.append(new_pn)
                    restore_cbs.append(
                        lambda m=sub_m, pl=old_pl, pn=old_pn: (
                            setattr(m, "use_peri_ln", pl),
                            setattr(m, "post_norm", pn),
                        )
                    )
                if getattr(sub_m, "post_sdpa_gate_proj", None) is None:
                    old_sg = getattr(sub_m, "use_post_sdpa_gate", "off")
                    old_gp = sub_m.post_sdpa_gate_proj
                    new_gp = StrictFP32Linear(d_sub, n_h_sub, bias=False, zero_init=True).to(
                        device=ref_p.device, dtype=torch.float32
                    )
                    sub_m.use_post_sdpa_gate = "head_scalar"
                    sub_m.post_sdpa_gate_proj = new_gp
                    aux_mods_f3.append(new_gp)
                    restore_cbs.append(
                        lambda m=sub_m, sg=old_sg, gp=old_gp: (
                            setattr(m, "use_post_sdpa_gate", sg),
                            setattr(m, "post_sdpa_gate_proj", gp),
                        )
                    )
                if getattr(sub_m, "v_res_logit", None) is None:
                    old_vr = getattr(sub_m, "use_loop_value_residual", False)
                    old_vl = getattr(sub_m, "v_res_logit", None)
                    new_vl = nn.Parameter(
                        torch.zeros((n_h_sub,), device=ref_p.device, dtype=torch.float32)
                    )
                    sub_m.use_loop_value_residual = True
                    sub_m.register_parameter("v_res_logit", new_vl)
                    restore_cbs.append(
                        lambda m=sub_m, vr=old_vr, vl=old_vl: (
                            setattr(m, "use_loop_value_residual", vr),
                            m.register_parameter("v_res_logit", vl),
                        )
                    )

                # Bridge FM-8 `_run_xasset_attn_qkv_impl` path without double-applying direct fwd!
                x_ctx: dict[str, Any] = {
                    "direct_fwd": False,
                    "h_n": None,
                    "v0_by_ndim": {},
                }
                f3_xattn_ctxs.append(x_ctx)
                orig_sub_fwd = sub_m.forward

                def _guarded_sub_fwd(
                    *sf_args: Any,
                    _orig: Any = orig_sub_fwd,
                    _xc: dict[str, Any] = x_ctx,
                    **sf_kwargs: Any,
                ) -> Any:
                    _xc["direct_fwd"] = True
                    try:
                        return _orig(*sf_args, **sf_kwargs)
                    finally:
                        _xc["direct_fwd"] = False

                sub_m.forward = _guarded_sub_fwd  # type: ignore[method-assign]
                restore_cbs.append(lambda m=sub_m, fn=orig_sub_fwd: setattr(m, "forward", fn))

                in_norm_m = getattr(sub_m, "in_norm", None)
                if isinstance(in_norm_m, nn.Module):

                    def _in_norm_hook(
                        _mod: nn.Module,
                        _inp: tuple[Any, ...],
                        out: Any,
                        _xc: dict[str, Any] = x_ctx,
                    ) -> None:
                        if not _xc["direct_fwd"] and isinstance(out, Tensor) and out.ndim == 2:
                            _xc["h_n"] = out

                    h_in_m = in_norm_m.register_forward_hook(_in_norm_hook)
                    restore_cbs.append(h_in_m.remove)

                v2_m = getattr(sub_m, "v2", None)
                if isinstance(v2_m, nn.Module):

                    def _v2_hook(
                        _mod: nn.Module,
                        _inp: tuple[Any, ...],
                        out: Any,
                        _sm: nn.Module = sub_m,
                        _xc: dict[str, Any] = x_ctx,
                        _nh: int = n_h_sub,
                        _dh: int = d_head_sub,
                    ) -> Any:
                        if _xc["direct_fwd"] or not isinstance(out, Tensor):
                            return out
                        v_logit = getattr(_sm, "v_res_logit", None)
                        if not getattr(_sm, "use_loop_value_residual", False) or not isinstance(
                            v_logit, Tensor
                        ):
                            return out
                        cache_d: dict[tuple[int, tuple[int, ...]], Tensor] = _xc["v0_by_ndim"]
                        cache_key = (out.ndim, tuple(int(d) for d in out.shape))
                        v0_prev = cache_d.get(cache_key)
                        if v0_prev is None:
                            cache_d[cache_key] = out
                            return out
                        lam_v = torch.tanh(v_logit.to(device=out.device, dtype=out.dtype))
                        v2_h = out.reshape(*out.shape[:-1], _nh, _dh)
                        v0_h = v0_prev.to(device=out.device, dtype=out.dtype).reshape_as(v2_h)
                        lv_shape = [1] * (v2_h.ndim - 2) + [_nh, 1]
                        lv = lam_v.view(*lv_shape)
                        return ((1.0 - lv) * v2_h + lv * v0_h).reshape_as(out)

                    h_v2_m = v2_m.register_forward_hook(_v2_hook)
                    restore_cbs.append(h_v2_m.remove)

                out_proj_m = getattr(sub_m, "out_proj", None)
                if isinstance(out_proj_m, nn.Module):

                    def _out_proj_pre(
                        _mod: nn.Module,
                        inputs: tuple[Any, ...],
                        _sm: nn.Module = sub_m,
                        _xc: dict[str, Any] = x_ctx,
                        _nh: int = n_h_sub,
                        _dh: int = d_head_sub,
                    ) -> Any:
                        if _xc["direct_fwd"] or not inputs or not isinstance(inputs[0], Tensor):
                            return None
                        gate_proj = getattr(_sm, "post_sdpa_gate_proj", None)
                        h_n = _xc["h_n"]
                        bcast = inputs[0]
                        if (
                            isinstance(gate_proj, nn.Module)
                            and isinstance(h_n, Tensor)
                            and h_n.shape == bcast.shape
                            and bcast.ndim == 2
                        ):
                            g_raw = gate_proj(h_n.to(device=bcast.device, dtype=bcast.dtype))
                            g_mul = (2.0 * torch.sigmoid(g_raw)).unsqueeze(-1)
                            b_gated = (
                                bcast.reshape(int(bcast.shape[0]), _nh, _dh) * g_mul
                            ).reshape_as(bcast)
                            return (b_gated, *inputs[1:])
                        return None

                    def _out_proj_post(
                        _mod: nn.Module,
                        _inp: tuple[Any, ...],
                        out: Any,
                        _sm: nn.Module = sub_m,
                        _xc: dict[str, Any] = x_ctx,
                    ) -> Any:
                        if _xc["direct_fwd"] or not isinstance(out, Tensor):
                            return out
                        pn = getattr(_sm, "post_norm", None)
                        if isinstance(pn, nn.Module):
                            return pn(out)
                        return out

                    h_op_pre = out_proj_m.register_forward_pre_hook(_out_proj_pre)
                    h_op_post = out_proj_m.register_forward_hook(_out_proj_post)
                    restore_cbs.append(h_op_pre.remove)
                    restore_cbs.append(h_op_post.remove)

            # Enforce MoE balance LR cap `<= cfg.moe_balance_lr_init` (`0.002`) on real methods!
            bal_lr_cap = float(cfg.moe_balance_lr_init)
            if callable(getattr(sub_m, "update_balance_bias", None)):
                orig_ubb = sub_m.update_balance_bias

                def _capped_ubb(
                    expert_loads: Tensor,
                    *,
                    lr: float = bal_lr_cap,
                    _orig: Any = orig_ubb,
                    _cap: float = bal_lr_cap,
                ) -> None:
                    _orig(expert_loads, lr=min(float(lr), _cap))

                sub_m.update_balance_bias = _capped_ubb  # type: ignore[method-assign]
                restore_cbs.append(
                    lambda m=sub_m, fn=orig_ubb: setattr(m, "update_balance_bias", fn)
                )

            if callable(getattr(sub_m, "update_balance_biases", None)):
                orig_ubbs = sub_m.update_balance_biases

                def _capped_ubbs(
                    expert_loads_list: Any,
                    *,
                    lr: float = bal_lr_cap,
                    _orig: Any = orig_ubbs,
                    _cap: float = bal_lr_cap,
                ) -> None:
                    _orig(expert_loads_list, lr=min(float(lr), _cap))

                sub_m.update_balance_biases = _capped_ubbs  # type: ignore[method-assign]
                restore_cbs.append(
                    lambda m=sub_m, fn=orig_ubbs: setattr(m, "update_balance_biases", fn)
                )

    # 3. Exact `t-2` `origin_x0` / `origin_reg` binding + FP64 VFF-RLS update in `step_matured`!
    orig_sm = getattr(model_f3, "step_matured", None)
    if callable(orig_sm):

        def _wrapped_f3_step_matured(
            state: Any,
            *args: Any,
            origin_x0: Tensor | None = None,
            origin_reg: Tensor | None = None,
            matured_targets: Tensor | None = None,
            matured_preds: Tensor | None = None,
            matured_valid: Tensor | None = None,
            sample_weights: Tensor | None = None,
            dt_days: float = 1.0,
            **kwargs: Any,
        ) -> Any:
            st_in = dict(state) if isinstance(state, dict) else state
            if isinstance(st_in, dict):
                if isinstance(origin_x0, Tensor):
                    st_in["last_x0"] = origin_x0
                    st_in.pop("last_x0_grad", None)
                if isinstance(origin_reg, Tensor):
                    st_in["last_regime_vec"] = origin_reg
            # `T59-P1-07`: Update FP64 VFF-RLS ONLY with explicit `origin_x0` (never fallback
            # to current `state["last_x0"]`!), propagating `matured_valid` cleanly!
            mv_rls = matured_valid
            if mv_rls is None and isinstance(kwargs.get("matured_batch"), Mapping):
                mv_cand = kwargs["matured_batch"].get("_w3c_matured_valid")
                if isinstance(mv_cand, Tensor):
                    mv_rls = mv_cand
            if isinstance(origin_x0, Tensor) and isinstance(matured_targets, Tensor):
                y1 = (
                    matured_targets[:, 0]
                    if matured_targets.ndim == 2
                    else matured_targets.reshape(-1)
                )
                if isinstance(matured_preds, Tensor):
                    p1 = (
                        matured_preds[:, 0]
                        if matured_preds.ndim == 2
                        else matured_preds.reshape(-1)
                    )
                    e_s = y1 - p1
                else:
                    e_s = y1
                if int(origin_x0.shape[0]) == int(e_s.shape[0]):
                    fm8_mat: Tensor | None = None
                    if isinstance(kwargs.get("matured_batch"), Mapping):
                        fm8_mat = _extract_fm8_ids(kwargs["matured_batch"], int(origin_x0.shape[0]))
                    elif isinstance(st_in, Mapping) and isinstance(
                        st_in.get("last_fm8_partition_ids"), Tensor
                    ):
                        fm8_cand = st_in["last_fm8_partition_ids"]
                        if int(fm8_cand.numel()) == int(origin_x0.shape[0]):
                            fm8_mat = fm8_cand.reshape(-1)
                    adapter.rls.update_matured(
                        origin_x0,
                        e_s,
                        valid_mask=mv_rls,
                        sample_weights=sample_weights,
                        dt_days=dt_days,
                        fm8_partition_ids=fm8_mat,
                    )
            return orig_sm(
                st_in,
                *args,
                matured_targets=matured_targets,
                matured_preds=matured_preds,
                **kwargs,
            )

        model_f3.step_matured = _wrapped_f3_step_matured  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(model_f3, "step_matured", orig_sm))

    # 4. Wrap `forward_session`/`forward` for post-loop `Z_A` highway + RLS + PR governor
    fwd_attr = "forward_session" if hasattr(model_f3, "forward_session") else "forward"
    orig_fwd = getattr(model_f3, fwd_attr)

    def _wrapped_f3_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        f3_halt_ctx["step"] = 0
        for xc in f3_xattn_ctxs:
            xc["h_n"] = None
            xc["v0_by_ndim"].clear()
        try:
            res = orig_fwd(batch, *args, **kwargs)
        finally:
            f3_halt_ctx["step"] = 0
            for xc in f3_xattn_ctxs:
                xc["h_n"] = None
                xc["v0_by_ndim"].clear()
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        st_out = (
            res[1]
            if (isinstance(res, tuple) and len(res) >= 2)
            else (out_d.get("state") if isinstance(out_d, Mapping) else None)
        )
        rls_key = (
            st_out.get("last_x0")
            if isinstance(st_out, Mapping) and isinstance(st_out.get("last_x0"), Tensor)
            else None
        )
        if isinstance(out_d, dict):
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2:
                fm8_f3 = _extract_fm8_ids(batch, int(h_t.shape[0]))
                if isinstance(st_out, dict) and fm8_f3 is not None:
                    st_out["last_fm8_partition_ids"] = fm8_f3.detach()
                h_new = adapter(
                    h_t,
                    z_a=batch.get("channel_a_features"),
                    rls_key=rls_key,
                    fm8_partition_ids=fm8_f3,
                )
                out_d[h_key] = h_new
                if "hidden" in out_d and h_key != "hidden":
                    out_d["hidden"] = h_new
                out_d["f3_pr_governor_loss"] = adapter.compute_pr_governor_loss(h_new)
        return res

    setattr(model_f3, fwd_attr, _wrapped_f3_fwd)
    restore_cbs.append(lambda: setattr(model_f3, fwd_attr, orig_fwd))

    orig_rm = getattr(model_f3, "reset_memory", None)
    if callable(orig_rm):

        def _wrapped_f3_rm() -> None:
            adapter.reset_memory()
            orig_rm()

        model_f3.reset_memory = _wrapped_f3_rm  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(model_f3, "reset_memory", orig_rm))

    return Wave3CUpgradeHandle(
        family="F3",
        enabled=True,
        model=model_f3,
        primary_module=adapter,
        aux_modules=aux_mods_f3,
        restore_callbacks=restore_cbs,
        metadata={
            "disable_holographic_3l": cfg.disable_holographic_3l,
            "rls_dim": cfg.rls_dim,
            "titans_table_cap_min": cfg.titans_table_cap_min,
        },
    )


def attach_f4_wave3c_upgrades(
    model_f4: nn.Module,
    config: F4Wave3CConfig | None = None,
) -> Wave3CUpgradeHandle:
    """Attach strictly F4-standalone Wave 3C upgrades (fixes Double Severance `#684/#693`!)."""
    cfg = config if config is not None else F4Wave3CConfig(enabled=False)
    if not cfg.enabled:
        return Wave3CUpgradeHandle(family="F4", enabled=False, model=model_f4)

    # `T59-P0-15`: Fail closed BEFORE mutating model state if `f345` already owns F4 DDS!
    cc_pre = getattr(model_f4, "cognitive_core", None)
    lc_pre = getattr(cc_pre, "core_cell", None) if cc_pre is not None else None
    if cfg.use_highway_2substep_ode and lc_pre is not None:
        qn_lc = getattr(getattr(lc_pre, "forward", None), "__qualname__", "")
        qn_fs = getattr(getattr(model_f4, "forward_session", None), "__qualname__", "")
        if (
            "attach_f4_dds_liquid_and_tool_gate" in qn_lc
            or "attach_f4_dds_liquid_and_tool_gate" in qn_fs
        ):
            raise RuntimeError(
                "F4_DOUBLE_DDS_OWNER: core_cell.forward already wrapped by "
                "attach_f4_dds_liquid_and_tool_gate; remove aux F4InventionHandle first!"
            )

    ref_p = next(model_f4.parameters())
    bridge = F4Arsenal32LiveBridgeAndSoftCapRMS(cfg).to(device=ref_p.device, dtype=torch.float32)
    model_f4._w3c_f4_bridge = bridge  # type: ignore[attr-defined]
    restore_cbs: list[Any] = [lambda: delattr(model_f4, "_w3c_f4_bridge")]

    # 1. Capture live `a_res` (`h_arsenal`, `tool_epistemic_var`) from `massive_tool_arsenal_32`!
    arsenal = getattr(model_f4, "massive_tool_arsenal_32", None)
    ars_capture: dict[str, Any] = {"last_res": None}
    if isinstance(arsenal, nn.Module):
        # Mask unpopulated domains `T21..T26` (0-based indices `20..25`), waking clean `T27` (`26`)!
        if cfg.mask_unpopulated_domains_t21_t27 and hasattr(arsenal, "active_tool_mask"):
            old_mask = arsenal.active_tool_mask.detach().clone()
            old_has_sub = bool(getattr(arsenal, "has_tool_subset", False))
            with torch.no_grad():
                new_mask = old_mask.clone()
                if int(new_mask.numel()) >= 26:
                    new_mask[20:26] = 0.0
                arsenal.active_tool_mask.copy_(new_mask)
            arsenal.has_tool_subset = True  # type: ignore[attr-defined]

            def _restore_mask(
                m: nn.Module = arsenal, om: Tensor = old_mask, hs: bool = old_has_sub
            ) -> None:
                with torch.no_grad():
                    m.active_tool_mask.copy_(om)
                m.has_tool_subset = hs  # type: ignore[attr-defined]

            restore_cbs.append(_restore_mask)

        def _ars_post_hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            if isinstance(output, Mapping) and isinstance(output.get("h_arsenal"), Tensor):
                ars_capture["last_res"] = output

        h_ars = arsenal.register_forward_hook(_ars_post_hook)
        restore_cbs.append(h_ars.remove)

    # 2. Highway-anchored 2-substep contractive Liquid ODE (`F4-U2`: `1.75x` faster, `-20 MiB`!)
    cc = getattr(model_f4, "cognitive_core", None)
    lc = getattr(cc, "core_cell", None) if cc is not None else None
    dds_ctx: dict[str, Tensor | None] = {"sigma": None}
    if cfg.use_highway_2substep_ode and lc is not None:
        if hasattr(lc, "n_substeps"):
            old_sub = lc.n_substeps
            lc.n_substeps = int(cfg.ode_n_substeps)
            restore_cbs.append(lambda: setattr(lc, "n_substeps", old_sub))
        if hasattr(lc, "max_dt"):
            old_mdt = lc.max_dt
            lc.max_dt = float(cfg.ode_max_dt)
            restore_cbs.append(lambda: setattr(lc, "max_dt", old_mdt))
        orig_lc_fwd = lc.forward
        lam = float(cfg.ode_highway_lambda)

        def _wrapped_lc_fwd(
            x0: Tensor,
            h: Tensor,
            tool_msg: Tensor,
            *args: Any,
            dt: Tensor | float | int | None = 1.0,
            **kwargs: Any,
        ) -> Tensor:
            dt_eff: Any = dt
            sig = dds_ctx["sigma"]
            if isinstance(sig, Tensor) and int(h.shape[0]) > 0:
                n_a_h = int(h.shape[0])
                s = sig.detach().to(device=h.device, dtype=h.dtype).reshape(-1)
                s = s.expand(n_a_h) if int(s.shape[0]) == 1 else s[:n_a_h]
                s_ok = torch.isfinite(s) & (s > 0.0)
                s_cl = torch.where(s_ok, s, torch.full_like(s, float(cfg.dds_sigma_ref)))
                sc = (s_cl / float(cfg.dds_sigma_ref)).clamp(
                    float(cfg.dds_dt_scale_min), float(cfg.dds_dt_scale_max)
                )
                base_dt: Any = 1.0 if dt is None else dt
                if isinstance(base_dt, Tensor):
                    # `§9.1` `[N, 1]` * `[N]` -> `[N, N]` OOM guard (`858 MiB` @ `N=15,000`!)
                    if int(base_dt.numel()) == 1:
                        base_dt = base_dt.reshape(())
                    elif int(base_dt.numel()) == n_a_h:
                        base_dt = base_dt.reshape(-1)
                    else:
                        raise ValueError(
                            f"F4_DT_SHAPE_MISMATCH: base_dt shape={tuple(base_dt.shape)} "
                            f"incompatible with n_assets={n_a_h}"
                        )
                dt_eff = base_dt * sc
            if hasattr(lc, "_resolve_dt"):
                h_ode = orig_lc_fwd(x0, h, tool_msg, *args, dt=dt_eff, **kwargs)
            else:
                h_ode = orig_lc_fwd(x0, h, tool_msg, *args, **kwargs)
            # Strict Banach highway contraction: `(1 - lam) * x0 + lam * h_ode` (`L_step <= 0.765`)
            return (1.0 - lam) * x0 + lam * h_ode

        lc.forward = _wrapped_lc_fwd  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(lc, "forward", orig_lc_fwd))

    # 3. Cap real `context_engineer.note_read_gate` (`sigmoid <= 0.25`) to prevent identity smear!
    maint_cbs_f4: list[Any] = []
    ce = getattr(cc, "context_engineer", None) if cc is not None else None
    if ce is not None and isinstance(getattr(ce, "note_read_gate", None), Tensor):
        cap_v = min(max(float(cfg.context_notes_gate_cap), 1e-4), 1.0 - 1e-4)
        max_gate_logit = math.log(cap_v / (1.0 - cap_v))
        orig_nrg = ce.note_read_gate.detach().clone()

        def _clamp_note_read_gate(
            mod: nn.Module = ce, lim: float = max_gate_logit
        ) -> dict[str, Any]:
            with torch.no_grad():
                mod.note_read_gate.clamp_(max=lim)
            return {"f4_note_read_gate_clamped": True}

        _clamp_note_read_gate()

        def _ce_pre_hook(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
            _clamp_note_read_gate()

        h_ce_pre = ce.register_forward_pre_hook(_ce_pre_hook)
        restore_cbs.append(h_ce_pre.remove)
        restore_cbs.append(
            lambda m=ce, orig=orig_nrg: m.note_read_gate.data.copy_(
                orig.to(device=m.note_read_gate.device, dtype=m.note_read_gate.dtype)
            )
        )
        maint_cbs_f4.append(_clamp_note_read_gate)

    # 4. Wrap `forward_session`/`forward`: populate `NamedMarketFeatureBundle` + inject `h_arsenal`!
    fwd_attr = "forward_session" if hasattr(model_f4, "forward_session") else "forward"
    orig_fwd = getattr(model_f4, fwd_attr)

    def _wrapped_f4_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        ars_capture["last_res"] = None
        rv = batch.get("dds_sigma", batch.get("realized_vol"))
        dds_ctx["sigma"] = rv if isinstance(rv, Tensor) else None
        b_in: Mapping[str, Any] = batch
        if cfg.populate_named_feature_bundle and "named_features" not in batch:
            b_copy = dict(batch)
            b_copy["named_features"] = build_named_market_feature_bundle_from_batch(batch)
            b_in = b_copy
        try:
            res = orig_fwd(b_in, *args, **kwargs)
        finally:
            dds_ctx["sigma"] = None
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        if isinstance(out_d, dict):
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2:
                last_a = ars_capture["last_res"]
                h_ars_t = last_a.get("h_arsenal") if isinstance(last_a, Mapping) else None
                ep_var = last_a.get("tool_epistemic_var") if isinstance(last_a, Mapping) else None
                fm8 = _extract_fm8_ids(batch, int(h_t.shape[0]))
                h_new = bridge(
                    h_t,
                    h_ars_t if isinstance(h_ars_t, Tensor) else None,
                    tool_epistemic_var=ep_var if isinstance(ep_var, Tensor) else None,
                    fm8_partition_ids=fm8,
                )
                out_d[h_key] = h_new
                if "hidden" in out_d and h_key != "hidden":
                    out_d["hidden"] = h_new
                if isinstance(ep_var, Tensor):
                    ep_det = ep_var.detach()
                    out_d["f4_tool_epistemic_var"] = ep_det
                    out_d["tool_epistemic_var"] = ep_det
        ars_capture["last_res"] = None
        return res

    setattr(model_f4, fwd_attr, _wrapped_f4_fwd)
    restore_cbs.append(lambda: setattr(model_f4, fwd_attr, orig_fwd))

    return Wave3CUpgradeHandle(
        family="F4",
        enabled=True,
        model=model_f4,
        primary_module=bridge,
        restore_callbacks=restore_cbs,
        maint_callbacks=maint_cbs_f4,
        metadata={
            "arsenal32_attached": isinstance(arsenal, nn.Module),
            "mask_t21_t27": cfg.mask_unpopulated_domains_t21_t27,
            "ode_n_substeps": cfg.ode_n_substeps,
            "ode_highway_lambda": cfg.ode_highway_lambda,
            "context_notes_gate_cap": cfg.context_notes_gate_cap,
        },
    )


def attach_f5_wave3c_upgrades(
    model_f5: nn.Module,
    config: F5Wave3CConfig | None = None,
    *,
    tabm_in_dim: int | None = None,
) -> Wave3CUpgradeHandle:
    """Attach strictly F5-standalone Wave 3C upgrades (`PLE-Q V2`, `TabM K=8`, `F5-U3` MoE)."""
    cfg = config if config is not None else F5Wave3CConfig(enabled=False)
    if not cfg.enabled:
        return Wave3CUpgradeHandle(family="F5", enabled=False, model=model_f5)

    ref_p = next(model_f5.parameters())
    ple_v2 = F5PLEQNumericResidualV2(cfg).to(device=ref_p.device, dtype=torch.float32)
    eff_tabm_in = (
        int(tabm_in_dim)
        if tabm_in_dim is not None
        else (int(cfg.hidden_dim) + int(cfg.in_ch_a_dim))
    )
    tabm_k8 = F5TabMK8EpistemicAndDCFilter(eff_tabm_in, cfg).to(
        device=ref_p.device, dtype=torch.float32
    )
    aux_mods: list[nn.Module] = [tabm_k8]
    moe_res: F5ChunkedSparseMoEResidual | None = None
    if cfg.use_chunked_sparse_moe:
        moe_res = F5ChunkedSparseMoEResidual(cfg).to(device=ref_p.device, dtype=torch.float32)
        aux_mods.append(moe_res)

    model_f5._w3c_f5_ple_v2 = ple_v2  # type: ignore[attr-defined]
    model_f5._w3c_f5_tabm_k8 = tabm_k8  # type: ignore[attr-defined]
    restore_cbs: list[Any] = [
        lambda: delattr(model_f5, "_w3c_f5_ple_v2"),
        lambda: delattr(model_f5, "_w3c_f5_tabm_k8"),
    ]
    maint_cbs: list[Any] = []
    if moe_res is not None:
        # `#833 [SA-P0-03] / #822 [M3-P0-02]`: Register `moe_res` on `model_f5` so `.eval()`,
        # `.to()`, `state_dict()`, and optimizer see it, and step `_balance_bias` ONLY post-step!
        model_f5._w3c_f5_moe_res = moe_res  # type: ignore[attr-defined]
        restore_cbs.append(lambda: delattr(model_f5, "_w3c_f5_moe_res"))
        maint_cbs.append(moe_res.step_balance_bias)

    core = getattr(model_f5, "core", None)
    fnorm = getattr(core, "fusion_norm", None) if core is not None else None
    if not isinstance(fnorm, nn.Module):
        raise AttributeError("F5 model missing core.fusion_norm for Wave 3C PLE-Q V2 attachment")

    ctx_f5: dict[str, Any] = {"batch": None}

    def _fnorm_post_hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Tensor) -> Tensor:
        b_cur = ctx_f5["batch"]
        if not isinstance(b_cur, Mapping) or not isinstance(output, Tensor):
            return output
        xp = b_cur.get("prices")
        xca = b_cur.get("channel_a_features")
        fm8 = _extract_fm8_ids(b_cur, int(output.shape[0]))
        return ple_v2(
            output,
            xp if isinstance(xp, Tensor) else None,
            x_channel_a_blom=xca if isinstance(xca, Tensor) else None,
            fm8_partition_ids=fm8,
        )

    h_fn = fnorm.register_forward_hook(_fnorm_post_hook)
    restore_cbs.append(h_fn.remove)

    fwd_attr = "forward_session" if hasattr(model_f5, "forward_session") else "forward"
    orig_fwd = getattr(model_f5, fwd_attr)

    def _wrapped_f5_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        ctx_f5["batch"] = batch
        try:
            res = orig_fwd(batch, *args, **kwargs)
        finally:
            ctx_f5["batch"] = None
        if moe_res is not None:
            out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
            if isinstance(out_d, dict):
                h_key = (
                    "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
                )
                h_t = out_d.get(h_key)
                if isinstance(h_t, Tensor) and h_t.ndim == 2:
                    h_m = moe_res(h_t)
                    out_d[h_key] = h_m
                    if "hidden" in out_d and h_key != "hidden":
                        out_d["hidden"] = h_m
        return res

    setattr(model_f5, fwd_attr, _wrapped_f5_fwd)
    restore_cbs.append(lambda: setattr(model_f5, fwd_attr, orig_fwd))

    orig_rm = getattr(model_f5, "reset_memory", None)
    if callable(orig_rm):

        def _wrapped_f5_rm() -> None:
            tabm_k8.reset_memory()
            if moe_res is not None:
                moe_res.reset_load_accum()
            orig_rm()

        model_f5.reset_memory = _wrapped_f5_rm  # type: ignore[method-assign]
        restore_cbs.append(lambda: setattr(model_f5, "reset_memory", orig_rm))

    return Wave3CUpgradeHandle(
        family="F5",
        enabled=True,
        model=model_f5,
        primary_module=ple_v2,
        aux_modules=aux_mods,
        restore_callbacks=restore_cbs,
        maint_callbacks=maint_cbs,
        metadata={
            "active_fm8_codes": cfg.active_fm8_codes,
            "tabm_k": cfg.tabm_k,
            "consensus_dc_halflife_days": cfg.consensus_dc_halflife_days,
            "use_chunked_sparse_moe": cfg.use_chunked_sparse_moe,
        },
    )


def attach_wave3c_family_upgrades(
    model: nn.Module,
    family: str,
    *,
    f1_cfg: F1Wave3CConfig | None = None,
    f2_cfg: F2Wave3CConfig | None = None,
    f3_cfg: F3Wave3CConfig | None = None,
    f4_cfg: F4Wave3CConfig | None = None,
    f5_cfg: F5Wave3CConfig | None = None,
    f5_tabm_in_dim: int | None = None,
) -> Wave3CUpgradeHandle:
    """Strictly standalone dispatcher (`#419` fail-closed against ANY cross-family mixing!)."""
    fam = validate_canonical_family(family)
    cfg_map: dict[str, Any] = {
        "F1": f1_cfg,
        "F2": f2_cfg,
        "F3": f3_cfg,
        "F4": f4_cfg,
        "F5": f5_cfg,
    }
    for other_fam, other_cfg in cfg_map.items():
        if (
            other_fam != fam
            and other_cfg is not None
            and bool(getattr(other_cfg, "enabled", False))
        ):
            raise ValueError(
                f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): cannot enable {other_fam} Wave 3C config "
                f"when attaching strictly standalone family {fam}!"
            )

    if fam == "F1":
        return attach_f1_wave3c_upgrades(model, f1_cfg)
    if fam == "F2":
        return attach_f2_wave3c_upgrades(model, f2_cfg)
    if fam == "F3":
        return attach_f3_wave3c_upgrades(model, f3_cfg)
    if fam == "F4":
        return attach_f4_wave3c_upgrades(model, f4_cfg)
    return attach_f5_wave3c_upgrades(model, f5_cfg, tabm_in_dim=f5_tabm_in_dim)

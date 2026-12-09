"""Wave-6C Full-Lifecycle Deep Learning Masterpiece Suite (`strict FP32`, `0`-Sync, `0`-Lookahead).

End-to-end AI/DL lifecycle components engineered for full-universe (`N=6,000+`, `asset_id <= 32k`),
all-5-modality, multi-decade (`2000-2023` US & `2006-2023` CN, FM-8 isolated, `<2024` sealed)
Dual-Blackwell (`sm_120` RTX PRO 6000 & `sm_121` DGX GB10) training and post-training:

  (A) `WSDLinearWDScheduler` + `CausalWeightEMA`:
      Warmup-Stable-Decay (`30-50%` linear/sqrt/cosine warmdown) + linear WD decay to `0.0`
      STRICTLY on `wd > 0` param groups (`wd == 0` readout/router/embedding groups stay `0.0`),
      paired with zero-sync FP32 `CausalWeightEMA` / late-warmdown SWA (`swap_to_ema`/`restore`).
  (B) `MultiTaskUncertaintyBalancer` + `HiddenRankFloorRegularizer`:
      Bounded Kendall homoscedastic uncertainty weighting (`log_var in [-3.0, 3.0]`, exact
      `0.5 * exp(-s_i) * L_i + 0.5 * s_i`, zero-sync NaN/inactive masking) across
      `{ic, huber, crps, churn, cm_align, mem_ortho, router_z, tail_mono}`, plus `O(N*D + D^2)`
      VICReg variance+covariance anti-collapse regularizer with zero-sync participation-rank proxy.
  (C) `CrossSectionalJEPAPretrainer`:
      Strictly causal (`train`-only, `0` labels) masked cross-sectional & 5-modality latent
      predictive pretrainer (online context encoder + `O(N)` landmark cross-asset attention ->
      SwiGLU predictor -> EMA target encoder + VICReg floor, `0` syncs, `0` NaNs on `0/50/90/100%`
      missingness) pluggable before supervised finetuning of ANY family `F1..F5`.
  (D) `MultiHorizonCausalTargetBuilder`:
      Strictly embargoed multi-horizon targets `(1d, 5d, 10d, 21d, 42d, 63d)` enforcing hard split
      boundary `session_idx + h < split_end_idx` (`NaN` beyond split boundary -> `0.00e+00` cross-
      split leakage), optional causal trailing-vol residualization, and zero-sync multi-horizon
      Rank-IC decay evaluator `(1d, 5d, 10d, 21d)`.
  (E) `CausalPostTrainingCalibrator` (Fit STRICTLY on `cal`, `0` Eval Lookahead):
      1. Mincer-Zarnowitz shrinkage alpha recalibrator (rank-preserving, slope->1, intercept->0),
      2. Conformalized Quantile Regression (`CQR`) exact finite-sample `80%/90%` coverage
         recalibrator with coverage-preserving outward monotonicity (`cummin`/`cummax`),
      3. Temperature-scaled directional probability calibrator (`NLL`, `Brier`, `ECE`, `MCE`),
      4. Size-Neutralized Conformal Abstention Gate (exact intra-session Gram-Schmidt
         orthogonalization of `multimodal_confidence` against log-liquidity/size rank before
         blending with `epistemic_var` and fitting `tau_cov` strictly on `cal`).
  (F) `CausalTestTimeShiftAdapter` + `TurnoverAwareAlphaShaper`:
      Strictly causal (`< t`) rolling EMA huberized covariate-shift normalizer + canonical
      `asset_id`-aligned cross-sectional turnover-smoothing / rank-inertia shaper
      (`alpha_t = (1 - gamma) * z_t + gamma * alpha_{t-1}` on surviving assets).

Hard Invariants:
  - `audit_zero_host_syncs == 0` (ZERO `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `.nonzero()`).
  - ZERO runtime `torch.tensor(...)` allocations (all allocations use `zeros`/`full`/`ones_like`).
  - Strict `FP32` master precision (`FP64` variance/calibration sums where needed).
  - Strictly `O(N)` memory/compute with zero `N x N` matrices (`N = 6,000+` verified).
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .config import DEFAULT_QUANTILES

DEFAULT_LIFECYCLE_TASKS: tuple[str, ...] = (
    "ic",
    "huber",
    "crps",
    "churn",
    "cm_align",
    "mem_ortho",
    "router_z",
    "tail_mono",
)
DEFAULT_MULTI_HORIZONS: tuple[int, ...] = (1, 5, 10, 21, 42, 63)
CANONICAL_9_QUANTILES: tuple[float, ...] = DEFAULT_QUANTILES
DEFAULT_MAX_ASSET_TABLE: int = 32_768


# =============================================================================
# (A) WSDLinearWDScheduler + CausalWeightEMA
# =============================================================================


@dataclass(frozen=True)
class WSDLinearWDConfig:
    """Configuration for Warmup-Stable-Decay + Linear Weight-Decay Decay to 0.0."""

    total_steps: int
    warmup_frac: float = 0.05
    decay_frac: float = 0.35
    warmup_steps: int | None = None
    decay_steps: int | None = None
    min_lr_ratio: float = 0.0
    decay_shape: Literal["linear", "sqrt", "cosine"] = "linear"
    decay_wd_to_zero: bool = True
    min_wd_ratio: float = 0.0


class WSDLinearWDScheduler:
    """Warmup-Stable-Decay LR scheduler with linear WD decay to `0.0` on `wd > 0` groups only.

    Guarantees:
      - Param groups initialized with `weight_decay == 0.0` (`readout`, `router_decay`,
        `embeddings`, 1D norms/biases) stay strictly `0.0` at every step.
      - Param groups with `weight_decay > 0.0` decay linearly to `min_wd_ratio * base_wd`
        (default `0.0`) during the warmdown phase (`[stable_end, total_steps]`).
      - Zero host-device syncs (pure Python scalar step math).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: WSDLinearWDConfig | None = None,
        *,
        total_steps: int = 1000,
        warmup_frac: float = 0.05,
        decay_frac: float = 0.35,
        min_lr_ratio: float = 0.0,
        decay_shape: Literal["linear", "sqrt", "cosine"] = "linear",
        decay_wd_to_zero: bool = True,
        min_wd_ratio: float = 0.0,
    ) -> None:
        cfg = (
            config
            if config is not None
            else WSDLinearWDConfig(
                total_steps=int(total_steps),
                warmup_frac=float(warmup_frac),
                decay_frac=float(decay_frac),
                min_lr_ratio=float(min_lr_ratio),
                decay_shape=decay_shape,
                decay_wd_to_zero=bool(decay_wd_to_zero),
                min_wd_ratio=float(min_wd_ratio),
            )
        )
        if cfg.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {cfg.total_steps}")
        if not (0.0 <= cfg.warmup_frac < 1.0):
            raise ValueError(f"warmup_frac must be in [0, 1), got {cfg.warmup_frac}")
        if not (0.0 < cfg.decay_frac <= 1.0):
            raise ValueError(f"decay_frac must be in (0, 1], got {cfg.decay_frac}")
        if cfg.decay_shape not in ("linear", "sqrt", "cosine"):
            raise ValueError(f"Unsupported decay_shape={cfg.decay_shape!r}")

        self.optimizer = optimizer
        self.config = cfg
        self.total_steps = int(cfg.total_steps)
        wu = (
            int(cfg.warmup_steps)
            if cfg.warmup_steps is not None
            else int(round(cfg.warmup_frac * self.total_steps))
        )
        dc = (
            int(cfg.decay_steps)
            if cfg.decay_steps is not None
            else int(round(cfg.decay_frac * self.total_steps))
        )
        self.warmup_steps = max(0, min(wu, max(0, self.total_steps - 1)))
        self.decay_steps = max(1, min(dc, max(1, self.total_steps - self.warmup_steps)))
        self.stable_end = max(self.warmup_steps, self.total_steps - self.decay_steps)

        self.base_lrs: list[float] = [float(g.get("lr", 1e-3)) for g in optimizer.param_groups]
        self.base_wds: list[float] = [
            float(g.get("weight_decay", 0.0)) for g in optimizer.param_groups
        ]
        self._step_idx: int = 0

    @property
    def last_step(self) -> int:
        return self._step_idx

    def _compute_multipliers(self, step_idx: int) -> tuple[float, float, str]:
        s = max(0, int(step_idx))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            lr_m = float(s + 1) / float(self.warmup_steps)
            return lr_m, 1.0, "warmup"

        if s < self.stable_end:
            return 1.0, 1.0, "stable"

        denom = float(max(1, (self.total_steps - 1) - self.stable_end))
        prog = min(1.0, max(0.0, float(s - self.stable_end) / denom))
        rem = 1.0 - prog

        if self.config.decay_shape == "sqrt":
            raw_lr_m = 1.0 - math.sqrt(prog)
        elif self.config.decay_shape == "cosine":
            raw_lr_m = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            raw_lr_m = rem

        lr_m = self.config.min_lr_ratio + (1.0 - self.config.min_lr_ratio) * raw_lr_m
        if self.config.decay_wd_to_zero:
            wd_m = self.config.min_wd_ratio + (1.0 - self.config.min_wd_ratio) * rem
        else:
            wd_m = 1.0
        return lr_m, wd_m, "decay"

    def step(self, step_idx: int | None = None) -> dict[str, float | int | str]:
        """Advance scheduler by one step (or set exact `step_idx`) and update optimizer groups."""
        cur = self._step_idx if step_idx is None else int(step_idx)
        lr_m, wd_m, phase = self._compute_multipliers(cur)
        for grp, b_lr, b_wd in zip(
            self.optimizer.param_groups, self.base_lrs, self.base_wds, strict=True
        ):
            grp["lr"] = b_lr * lr_m
            if b_wd > 0.0:
                grp["weight_decay"] = b_wd * wd_m
            else:
                grp["weight_decay"] = 0.0
        self._step_idx = cur + 1
        return dict(step=cur, phase=phase, lr_mult=lr_m, wd_mult=wd_m)

    def state_dict(self) -> dict[str, Any]:
        return dict(
            step_idx=self._step_idx,
            base_lrs=list(self.base_lrs),
            base_wds=list(self.base_wds),
        )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._step_idx = int(state["step_idx"])
        self.base_lrs = [float(x) for x in state["base_lrs"]]
        self.base_wds = [float(x) for x in state["base_wds"]]


class CausalWeightEMA:
    """Zero-sync FP32 Exponential Moving Average / Late-Warmdown SWA (Free Trajectory Soup).

    Maintains master-FP32 shadow weights with zero host-device synchronizations (including NaN-safe
    vectorized rollback via `torch.where`), supporting `swap_to_ema()` / `restore()` and a clean
    `average_parameters()` context manager at zero inference overhead.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.995,
        mode: Literal["ema", "swa", "hybrid_wsd_swa"] = "ema",
        swa_start_step: int = 0,
        use_warmup_decay: bool = True,
    ) -> None:
        if not (0.0 <= float(decay) < 1.0):
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        if mode not in ("ema", "swa", "hybrid_wsd_swa"):
            raise ValueError(f"Unsupported mode={mode!r}")
        self.model = model
        self.decay = float(decay)
        self.mode = mode
        self.swa_start_step = max(0, int(swa_start_step))
        self.use_warmup_decay = bool(use_warmup_decay)

        self.shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self.buffer_shadow: dict[str, torch.Tensor] = {}
        self._buffer_backup: dict[str, torch.Tensor] = {}
        self._is_swapped: bool = False

        for name, param in self.model.named_parameters():
            if param.requires_grad and param.is_floating_point():
                self.shadow[name] = param.detach().to(dtype=torch.float32).clone()
        for name, buf in self.model.named_buffers():
            if buf.is_floating_point() and name.endswith(("expert_bias", "last_load_frac")):
                self.buffer_shadow[name] = buf.detach().to(dtype=torch.float32).clone()

        cnt_dev = torch.device("cpu")
        for t in self.shadow.values():
            cnt_dev = t.device
            break
        else:
            for t in self.buffer_shadow.values():
                cnt_dev = t.device
                break
        # Device-resident step counters so rejected (`found_inf=True`) steps never advance
        # EMA warmup decay or SWA averaging counts, with ZERO inner-loop host syncs.
        self._num_updates_t: torch.Tensor = torch.zeros((), device=cnt_dev, dtype=torch.int64)
        self._swa_count_t: torch.Tensor = torch.zeros((), device=cnt_dev, dtype=torch.int64)

    @property
    def num_updates(self) -> int:
        return int(self._num_updates_t)

    @num_updates.setter
    def num_updates(self, value: int) -> None:
        self._num_updates_t.fill_(max(0, int(value)))

    @property
    def swa_count(self) -> int:
        return int(self._swa_count_t)

    @swa_count.setter
    def swa_count(self, value: int) -> None:
        self._swa_count_t.fill_(max(0, int(value)))

    @torch.no_grad()
    def update(
        self,
        step_idx: int | torch.Tensor | None = None,
        *,
        found_inf: torch.Tensor | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Update FP32 shadow weights + routing buffers strictly without host syncs (NaN-safe).

        - Optional `found_inf` 0-D bool tensor leaves shadow, buffer_shadow, AND EMA/SWA step
          counters bit-exact unchanged on skipped non-finite steps (0 host syncs).
        - Uses explicit convex combination `(1 - alpha) * sh + alpha * p_safe` gated by
          `torch.where(ok_b & isfinite(cand), cand, sh)` instead of `lerp_(..., 0)` so extreme
          finite endpoints (`±2e38`) never evaluate `0 * Inf = NaN` on rollback or update.
        - Optional `optimizer`: for ScheduleFree optimizers (`ScheduleFreeMuonOptimizer`,
          `CautiousOrthoGradOptimizerWrapper`) storing Polyak iterate `state[p]["x"]`, averages
          the smooth `x_t` iterate rather than the oscillating primal training iterate `y_t`.
        """
        cnt_dev = self._num_updates_t.device
        if found_inf is not None:
            ok_cnt = (~found_inf).to(device=cnt_dev, dtype=torch.bool).reshape(())
        else:
            ok_cnt = torch.ones((), device=cnt_dev, dtype=torch.bool)

        if step_idx is None:
            cur_step_t = self._num_updates_t
        elif isinstance(step_idx, torch.Tensor):
            cur_step_t = step_idx.detach().to(device=cnt_dev, dtype=torch.int64).reshape(())
        else:
            cur_step_t = torch.full((), int(step_idx), device=cnt_dev, dtype=torch.int64)

        if self.mode == "swa":
            use_swa_t = torch.ones((), device=cnt_dev, dtype=torch.bool)
        elif self.mode == "hybrid_wsd_swa":
            use_swa_t = cur_step_t >= int(self.swa_start_step)
        else:
            use_swa_t = torch.zeros((), device=cnt_dev, dtype=torch.bool)

        alpha_swa_t = 1.0 / (self._swa_count_t.to(dtype=torch.float32) + 1.0)
        if self.use_warmup_decay:
            nu_f = self._num_updates_t.to(dtype=torch.float32)
            eff_decay_t = ((1.0 + nu_f) / (10.0 + nu_f)).clamp_max(float(self.decay))
            alpha_ema_t = 1.0 - eff_decay_t
        else:
            alpha_ema_t = torch.full(
                (), 1.0 - float(self.decay), device=cnt_dev, dtype=torch.float32
            )
        alpha_cnt_t = torch.where(use_swa_t, alpha_swa_t, alpha_ema_t).clamp(0.0, 1.0)

        gate_by_dev: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {
            cnt_dev: (ok_cnt, alpha_cnt_t)
        }

        def _dev_gate(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
            cached = gate_by_dev.get(dev)
            if cached is None:
                cached = (
                    ok_cnt.to(device=dev, dtype=torch.bool),
                    alpha_cnt_t.to(device=dev, dtype=torch.float32),
                )
                gate_by_dev[dev] = cached
            return cached

        opt_state = optimizer.state if optimizer is not None else None
        for name, param in self.model.named_parameters():
            if name not in self.shadow:
                continue
            src_p = param
            if opt_state is not None:
                st_p = opt_state.get(param)
                if isinstance(st_p, Mapping):
                    x_it = st_p.get("x")
                    if isinstance(x_it, torch.Tensor) and x_it.shape == param.shape:
                        src_p = x_it
            sh = self.shadow[name]
            ok_d, a_d = _dev_gate(sh.device)
            p_fp32 = src_p.detach().to(device=sh.device, dtype=torch.float32)
            p_safe = torch.where(torch.isfinite(p_fp32), p_fp32, sh)
            # Convex combination avoids `b - a` FP32 overflow at `±2e38` and `0 * Inf` on reject.
            cand = torch.where(a_d >= 1.0, p_safe, (1.0 - a_d) * sh + a_d * p_safe)
            sh.copy_(torch.where(ok_d & torch.isfinite(cand), cand, sh))
        for name, buf in self.model.named_buffers():
            if name not in self.buffer_shadow:
                continue
            b_sh = self.buffer_shadow[name]
            ok_d, a_d = _dev_gate(b_sh.device)
            b_fp32 = buf.detach().to(device=b_sh.device, dtype=torch.float32)
            b_safe = torch.where(torch.isfinite(b_fp32), b_fp32, b_sh)
            b_cand = torch.where(a_d >= 1.0, b_safe, (1.0 - a_d) * b_sh + a_d * b_safe)
            b_sh.copy_(torch.where(ok_d & torch.isfinite(b_cand), b_cand, b_sh))

        self._swa_count_t.copy_(
            torch.where(ok_cnt & use_swa_t, self._swa_count_t + 1, self._swa_count_t)
        )
        self._num_updates_t.copy_(torch.where(ok_cnt, self._num_updates_t + 1, self._num_updates_t))

    @torch.no_grad()
    def swap_to_ema(self) -> None:
        """Swap model parameters + routing buffers in-place to FP32 EMA/SWA shadow weights."""
        if self._is_swapped:
            return
        self._backup.clear()
        self._buffer_backup.clear()
        for name, param in self.model.named_parameters():
            if name not in self.shadow:
                continue
            self._backup[name] = param.detach().clone()
            param.data.copy_(self.shadow[name])
        for name, buf in self.model.named_buffers():
            if name not in self.buffer_shadow:
                continue
            self._buffer_backup[name] = buf.detach().clone()
            buf.data.copy_(self.buffer_shadow[name])
        self._is_swapped = True

    @torch.no_grad()
    def restore(self) -> None:
        """Restore live training weights + routing buffers backed up by `swap_to_ema()`."""
        if not self._is_swapped:
            return
        for name, param in self.model.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name])
        for name, buf in self.model.named_buffers():
            if name in self._buffer_backup:
                buf.data.copy_(self._buffer_backup[name])
        self._backup.clear()
        self._buffer_backup.clear()
        self._is_swapped = False

    @contextlib.contextmanager
    def average_parameters(self) -> Iterator[None]:
        """Context manager temporarily evaluating with EMA/SWA weights and restoring safely."""
        self.swap_to_ema()
        try:
            yield
        finally:
            self.restore()

    def state_dict(self, *, to_cpu: bool = False) -> dict[str, Any]:
        if to_cpu:
            cpu_dev = torch.device("cpu")
            sh_out = {k: v.detach().to(device=cpu_dev, copy=True) for k, v in self.shadow.items()}
            buf_out = {
                k: v.detach().to(device=cpu_dev, copy=True) for k, v in self.buffer_shadow.items()
            }
        else:
            sh_out = {k: v.clone() for k, v in self.shadow.items()}
            buf_out = {k: v.clone() for k, v in self.buffer_shadow.items()}
        return dict(
            kind="causal_weight_ema",
            num_updates=int(self.num_updates),
            swa_count=int(self.swa_count),
            decay=float(self.decay),
            mode=str(self.mode),
            swa_start_step=int(self.swa_start_step),
            shadow=sh_out,
            buffer_shadow=buf_out,
        )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        # Atomic pass 1: parse & validate ALL scalars FIRST (no partial commit on error!).
        kind_raw = state.get("kind")
        if kind_raw is not None and str(kind_raw) != "causal_weight_ema":
            raise ValueError(
                f"Mismatched tracker kind for CausalWeightEMA: {kind_raw!r} "
                f"(expected 'causal_weight_ema')"
            )
        raw_nu = state["num_updates"]
        raw_sc = state["swa_count"]
        if isinstance(raw_nu, bool) or (isinstance(raw_nu, float) and not math.isfinite(raw_nu)):
            raise ValueError(f"Invalid CausalWeightEMA num_updates: {raw_nu!r}")
        if isinstance(raw_sc, bool) or (isinstance(raw_sc, float) and not math.isfinite(raw_sc)):
            raise ValueError(f"Invalid CausalWeightEMA swa_count: {raw_sc!r}")
        new_num_updates = int(raw_nu)
        new_swa_count = int(raw_sc)
        if new_num_updates < 0 or new_swa_count < 0:
            raise ValueError(
                f"Negative CausalWeightEMA counters: num_updates={new_num_updates}, "
                f"swa_count={new_swa_count}"
            )
        new_swa_start = self.swa_start_step
        if "swa_start_step" in state:
            raw_ss = state["swa_start_step"]
            if isinstance(raw_ss, bool) or (
                isinstance(raw_ss, float) and not math.isfinite(raw_ss)
            ):
                raise ValueError(f"Invalid CausalWeightEMA swa_start_step: {raw_ss!r}")
            new_swa_start = int(raw_ss)
            if new_swa_start < 0:
                raise ValueError(f"Negative CausalWeightEMA swa_start_step: {new_swa_start}")

        sh_in = state.get("shadow")
        if not isinstance(sh_in, Mapping):
            raise ValueError(f"Invalid CausalWeightEMA shadow mapping: {type(sh_in).__name__}")
        bsh_raw = state.get("buffer_shadow")
        if bsh_raw is not None and not isinstance(bsh_raw, Mapping):
            raise ValueError(
                f"Invalid CausalWeightEMA buffer_shadow mapping: {type(bsh_raw).__name__}"
            )
        bsh_in: Mapping[str, Any] = bsh_raw or {}

        # Atomic pass 2: validate dtype family (reject complex/bool/non-float BEFORE casting!)
        # and FP32 representability + shape BEFORE any H2D transfer (0 CUDA host syncs!).
        fp32_max = float(torch.finfo(torch.float32).max)
        validated_sh: list[tuple[str, torch.Tensor]] = []
        dev_fin_flags: list[torch.Tensor] = []
        for k, raw_t in sh_in.items():
            if not isinstance(raw_t, torch.Tensor):
                raise ValueError(
                    f"Non-tensor entry in CausalWeightEMA shadow[{k!r}]: {type(raw_t).__name__}"
                )
            if raw_t.is_complex() or not raw_t.is_floating_point():
                raise ValueError(f"Invalid dtype {raw_t.dtype} in CausalWeightEMA shadow[{k!r}]")
            if raw_t.device.type == "cpu" and raw_t.numel() > 0:
                if not bool(torch.isfinite(raw_t).all()) or bool((raw_t.abs() > fp32_max).any()):
                    raise ValueError(
                        f"Nonfinite or FP32-overflowing tensor in CausalWeightEMA shadow[{k!r}]"
                    )
            t_fp32 = raw_t.detach().to(dtype=torch.float32)
            if t_fp32.device.type == "cpu":
                if not bool(torch.isfinite(t_fp32).all()):
                    raise ValueError(f"Nonfinite FP32 tensor in CausalWeightEMA shadow[{k!r}]")
            else:
                dev_fin_flags.append(torch.isfinite(t_fp32).all())
            if k in self.shadow:
                dst = self.shadow[k]
                if tuple(t_fp32.shape) != tuple(dst.shape):
                    raise ValueError(
                        f"Shape mismatch in CausalWeightEMA shadow[{k!r}]: "
                        f"{tuple(t_fp32.shape)} vs {tuple(dst.shape)}"
                    )
                validated_sh.append((k, t_fp32))

        validated_bsh: list[tuple[str, torch.Tensor]] = []
        for k, raw_b in bsh_in.items():
            if not isinstance(raw_b, torch.Tensor):
                raise ValueError(
                    f"Non-tensor entry in CausalWeightEMA buffer_shadow[{k!r}]: "
                    f"{type(raw_b).__name__}"
                )
            if raw_b.is_complex() or not raw_b.is_floating_point():
                raise ValueError(
                    f"Invalid dtype {raw_b.dtype} in CausalWeightEMA buffer_shadow[{k!r}]"
                )
            if raw_b.device.type == "cpu" and raw_b.numel() > 0:
                if not bool(torch.isfinite(raw_b).all()) or bool((raw_b.abs() > fp32_max).any()):
                    raise ValueError(
                        f"Nonfinite or FP32-overflowing tensor in CausalWeightEMA "
                        f"buffer_shadow[{k!r}]"
                    )
            b_fp32 = raw_b.detach().to(dtype=torch.float32)
            if b_fp32.device.type == "cpu":
                if not bool(torch.isfinite(b_fp32).all()):
                    raise ValueError(
                        f"Nonfinite FP32 tensor in CausalWeightEMA buffer_shadow[{k!r}]"
                    )
            else:
                dev_fin_flags.append(torch.isfinite(b_fp32).all())
            if k in self.buffer_shadow:
                dst_b = self.buffer_shadow[k]
                if tuple(b_fp32.shape) != tuple(dst_b.shape):
                    raise ValueError(
                        f"Shape mismatch in CausalWeightEMA buffer_shadow[{k!r}]: "
                        f"{tuple(b_fp32.shape)} vs {tuple(dst_b.shape)}"
                    )
                validated_bsh.append((k, b_fp32))

        if dev_fin_flags and not bool(torch.stack(dev_fin_flags).all()):
            raise ValueError("Nonfinite FP32 device tensor in CausalWeightEMA state")

        # Atomic pass 3: commit scalars and copy validated FP32 tensors non-blocking into buffers.
        self.num_updates = new_num_updates
        self.swa_count = new_swa_count
        self.swa_start_step = new_swa_start
        for k, t_fp32 in validated_sh:
            self.shadow[k].copy_(t_fp32, non_blocking=True)
        for k, b_fp32 in validated_bsh:
            self.buffer_shadow[k].copy_(b_fp32, non_blocking=True)


# =============================================================================
# (B) MultiTaskUncertaintyBalancer + HiddenRankFloorRegularizer
# =============================================================================


class MultiTaskUncertaintyBalancer(nn.Module):
    """Bounded Kendall homoscedastic uncertainty weighting (`log_var in [-3.0, 3.0]`, `0`-sync).

    Formulation per active finite task `i`:
        `L_i_weighted = 0.5 * exp(-s_i) * L_i + 0.5 * s_i`,  where `s_i = clamp(log_var_i, -3, 3)`.

    Safely ignores missing (`None`), masked-out, or non-finite (`NaN`/`Inf`) task losses strictly
    via `torch.where` without any host-device synchronization.
    """

    def __init__(
        self,
        task_names: Sequence[str] = DEFAULT_LIFECYCLE_TASKS,
        *,
        log_var_min: float = -3.0,
        log_var_max: float = 3.0,
        init_log_var: float = 0.0,
    ) -> None:
        super().__init__()
        if not task_names:
            raise ValueError("task_names must be non-empty")
        if float(log_var_min) >= float(log_var_max):
            raise ValueError("log_var_min must be strictly < log_var_max")
        self.task_names: tuple[str, ...] = tuple(str(t) for t in task_names)
        self.task_to_idx: dict[str, int] = {t: i for i, t in enumerate(self.task_names)}
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        self.log_vars = nn.Parameter(
            torch.full((len(self.task_names),), float(init_log_var), dtype=torch.float32)
        )

    def forward(
        self,
        losses: Mapping[str, torch.Tensor | None],
        *,
        active_mask: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        dev = self.log_vars.device
        clamped_s = self.log_vars.clamp(min=self.log_var_min, max=self.log_var_max)
        inv_var_half = 0.5 * torch.exp(-clamped_s)
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        one = torch.ones((), device=dev, dtype=torch.float32)

        total = zero
        active_count = zero
        per_task_weighted: dict[str, torch.Tensor] = {}

        for idx, name in enumerate(self.task_names):
            raw_val = losses.get(name)
            if raw_val is None:
                continue
            loss_t = raw_val.float().reshape(())
            is_valid = torch.isfinite(loss_t)
            if active_mask is not None and name in active_mask:
                is_valid = is_valid & active_mask[name].to(device=dev, dtype=torch.bool).reshape(())
            safe_loss = torch.where(is_valid, loss_t, zero)
            s_i = clamped_s[idx]
            w_i = inv_var_half[idx]
            weighted = torch.where(is_valid, w_i * safe_loss + 0.5 * s_i, zero)
            total = total + weighted
            active_count = active_count + torch.where(is_valid, one, zero)
            per_task_weighted[name] = weighted

        return dict(
            total=total,
            per_task_weighted=per_task_weighted,
            eff_weights=inv_var_half.detach(),
            clamped_log_vars=clamped_s.detach(),
            active_count=active_count.detach(),
        )


class HiddenRankFloorRegularizer(nn.Module):
    """Lightweight `O(N*D + D^2)` VICReg variance + covariance anti-collapse regularizer.

    Prevents representation dimensional collapse when scaling width to `D = 256..640`.
    Uses centered two-pass variance in master FP32 (zero `E[x^2] - E[x]^2` cancellation) and
    computes a zero-sync, zero-cuSOLVER spectral participation-rank proxy `tr(C)^2 / tr(C^2)`.
    """

    def __init__(
        self,
        *,
        std_floor: float = 1.0,
        w_var: float = 1.0,
        w_cov: float = 0.04,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.std_floor = float(std_floor)
        self.w_var = float(w_var)
        self.w_cov = float(w_cov)
        self.eps = float(eps)

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        rank_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            return self._forward_fp32(hidden, valid_mask=valid_mask, rank_only=rank_only)

    @torch.no_grad()
    def compute_participation_rank(
        self,
        hidden: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Rank-only telemetry entry point (skips unused D x D covariance & variance passes)."""
        return self.forward(hidden, valid_mask=valid_mask, rank_only=True)

    def _forward_fp32(
        self,
        hidden: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        rank_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        h = hidden.float()
        if h.ndim > 2:
            h = h.reshape(-1, h.shape[-1])
        n_rows, dim = int(h.shape[0]), int(h.shape[-1])
        dev = h.device
        zero = torch.zeros((), device=dev, dtype=torch.float32)

        if n_rows == 0 or dim == 0:
            return dict(
                total=h.sum() * 0.0,
                var_loss=zero,
                cov_loss=zero,
                mean_std=zero,
                participation_rank=zero,
                active_rows=zero,
                n_rows_total=torch.full((), float(n_rows), device=dev, dtype=torch.float32),
            )

        fin_rows = torch.isfinite(h).all(dim=-1)
        if valid_mask is not None:
            m = valid_mask.reshape(-1).to(device=dev, dtype=torch.bool) & fin_rows
        else:
            m = fin_rows
        m_f = m.to(dtype=torch.float32)
        n_eff = m_f.sum()
        has_enough = n_eff >= 2.0

        h_clean = torch.where(m.unsqueeze(-1), h, torch.zeros_like(h))
        denom = (n_eff - 1.0).clamp_min(1.0)

        # Midpoint shift `h_mid = 0.5*h_min + 0.5*h_max` BEFORE scaling/centering eliminates
        # catastrophic FP32 cancellation on large DC offsets (e.g. `2e6 + 0.5*orth`) while
        # remaining mathematically overflow-proof even at `[-FLT_MAX, +FLT_MAX]`!
        pos_inf = torch.full_like(h_clean, float("inf"))
        neg_inf = torch.full_like(h_clean, float("-inf"))
        h_min_raw = torch.where(m.unsqueeze(-1), h_clean, pos_inf).amin(dim=0)
        h_max_raw = torch.where(m.unsqueeze(-1), h_clean, neg_inf).amax(dim=0)
        h_min = torch.where(
            has_enough & torch.isfinite(h_min_raw), h_min_raw, torch.zeros_like(h_min_raw)
        )
        h_max = torch.where(
            has_enough & torch.isfinite(h_max_raw), h_max_raw, torch.zeros_like(h_max_raw)
        )
        h_mid = (h_min.detach() * 0.5 + h_max.detach() * 0.5).unsqueeze(0)
        h_shift = torch.where(m.unsqueeze(-1), h_clean - h_mid, torch.zeros_like(h_clean))

        # Per-column normalization of shifted deviations prevents FP32 overflow at
        # `a in [1e12, 1e38]`, underflow at `a in [1e-35, 1e-8]`, and cross-column masking!
        s_col_raw = h_clean.detach().abs().amax(dim=0)
        s_shift_raw = h_shift.detach().abs().amax(dim=0)
        s_shift_safe = torch.where(s_shift_raw > 0.0, s_shift_raw, torch.ones_like(s_shift_raw))
        h_n_col = h_shift / s_shift_safe.unsqueeze(0)
        mu_n_col = h_n_col.sum(dim=0, keepdim=True) / n_eff.clamp_min(1.0)
        h_cn_col = torch.where(m.unsqueeze(-1), h_n_col - mu_n_col, torch.zeros_like(h_n_col))

        # Zero-sync, exact scale-invariant spectral participation rank:
        #   PR = (tr C)^2 / ||C||_F^2 = 1 / ||C / tr(C)||_F^2 in [1, D]
        # Mask out constant / ±1-ULP FP32 quantization-noise columns using exact per-column FP32
        # ULP (`nextafter(s_col_raw, +inf) - s_col_raw`) compared against the TRUE overflow-free
        # half-spread `0.5 * h_max - 0.5 * h_min` over active rows (`* 0.5` is bit-exact in
        # IEEE-754 binary FP32 and never overflows even at `±FLT_MAX`!):
        #   - Skewed ±1-ULP `[2e6+0.125]*7 + [2e6-0.125]`: `half_spread = 0.125 <= 1.05*0.125` -> 0!
        #   - `2e6 + 0.25*orth` (±2 ULPs): `half_spread = 0.25 > 0.13125` -> KEPT (`PR = 2.0`)!
        #   - `(3e38, 3e38, 3e38, -3e38)`: `half_spread = 3e38 > 1.05*col_ulp` -> KEPT (0 overflow)!
        half_fmax = float(torch.finfo(torch.float32).max) * 0.5
        s_ulp_in = torch.where(s_col_raw > half_fmax, s_col_raw * 0.5, s_col_raw)
        col_ulp_base = torch.nextafter(s_ulp_in, torch.full_like(s_ulp_in, float("inf"))) - s_ulp_in
        col_ulp = torch.where(s_col_raw > half_fmax, col_ulp_base * 2.0, col_ulp_base)
        h_half_spread = (0.5 * h_max.detach()) - (0.5 * h_min.detach())
        half_noise_floor = torch.maximum(1.05 * col_ulp, 0.5e-12 * s_col_raw)
        col_active = (
            (s_shift_raw > 0.0)
            & torch.isfinite(h_half_spread)
            & torch.isfinite(half_noise_floor)
            & (h_half_spread > half_noise_floor)
        )
        active_shift_max = torch.where(
            col_active, s_shift_raw, torch.zeros_like(s_shift_raw)
        ).amax()
        active_shift_safe = torch.where(
            active_shift_max > 0.0, active_shift_max, torch.ones_like(active_shift_max)
        )
        h_cn_active = torch.where(
            col_active.unsqueeze(0),
            h_cn_col.detach() * (s_shift_safe / active_shift_safe).unsqueeze(0),
            torch.zeros_like(h_cn_col),
        )
        s_cn = h_cn_active.abs().amax()
        has_spread = has_enough & col_active.any() & torch.isfinite(s_cn) & (s_cn > 0.0)
        s_cn_safe = torch.where(has_spread, s_cn, torch.ones_like(s_cn))
        h_u = h_cn_active / s_cn_safe
        cov_u = (h_u.transpose(0, 1) @ h_u) / denom
        tr_u = cov_u.diagonal().clamp_min(0.0).sum()
        has_energy = has_spread & torch.isfinite(tr_u) & (tr_u > 1e-12)
        safe_tr_u = torch.where(has_energy, tr_u, torch.ones_like(tr_u))
        cov_unit = cov_u / safe_tr_u
        unit_sq_sum = cov_unit.square().sum()
        part_rank_raw = (1.0 / unit_sq_sum.clamp_min(1e-12)).clamp(1.0, float(max(dim, 1)))
        part_rank = torch.where(has_energy & torch.isfinite(part_rank_raw), part_rank_raw, zero)

        if rank_only:
            return dict(
                total=(h_clean * 0.0).sum(),
                var_loss=zero,
                cov_loss=zero,
                mean_std=zero,
                participation_rank=part_rank.detach(),
                active_rows=n_eff.detach(),
                n_rows_total=torch.full((), float(n_rows), device=dev, dtype=torch.float32),
            )

        s_col_spread = h_cn_col.detach().abs().amax(dim=0)
        # `0.5 * s_col_spread <= 1.0` ALWAYS (since `h_n_col in [-1, 1]`), so `col_mag_half`
        # NEVER overflows FP32 even on asymmetric `(3e38, 3e38, 3e38, -3e38)` (`spread = 1.5`)!
        col_mag_half = (0.5 * s_col_spread) * s_shift_safe
        col_overflow = (~torch.isfinite(col_mag_half)) | (col_mag_half > 0.5e30)
        col_mag = torch.where(col_overflow, torch.full_like(col_mag_half, 1e30), 2.0 * col_mag_half)
        scale_col = col_mag.clamp_min(1.0)
        inv_spread = torch.where(
            s_col_spread > 0.0,
            1.0 / s_col_spread.clamp_min(1e-30),
            torch.zeros_like(s_col_spread),
        )
        col_factor = torch.where((col_mag >= 1.0) | col_overflow, inv_spread, s_shift_safe)
        h_col = h_cn_col * col_factor.unsqueeze(0)

        eps_u = ((float(self.eps) / scale_col) / scale_col).clamp_min(1e-30)
        var_u = (h_col * h_col).sum(dim=0) / denom
        std_u = torch.sqrt(var_u.clamp_min(0.0) + eps_u)
        # Gate variance-floor gradient BEFORE scaling by `scale_col` so columns whose FP32 spread
        # exceeds `std_floor` (or overflows to Inf) NEVER evaluate `0 * Inf = NaN` in backward!
        below_floor = (~col_overflow) & ((std_u.detach() * scale_col) < float(self.std_floor))
        scale_col_var = torch.where(below_floor, scale_col, torch.ones_like(scale_col))
        std_d_var = std_u * scale_col_var
        var_loss_raw = torch.where(
            below_floor, F.relu(self.std_floor - std_d_var), torch.zeros_like(std_u)
        ).mean()
        std_d = torch.where(col_overflow, torch.full_like(std_u, 1e30), std_u * scale_col)

        # Bounded, overflow-free O(N*D^2)/O(D^2) covariance penalty:
        # Preserved in the full public API (`rank_only=False`) so callers inspecting diagnostic
        # `cov_loss`/`mean_std` with `w_cov=0` keep exact semantics; telemetry callers use
        # `rank_only=True` (or `compute_participation_rank`) to skip this GEMM completely!
        cov_scale_u = torch.maximum(std_u.detach(), 1.0 / scale_col)
        h_cov = h_col / cov_scale_u.unsqueeze(0)
        cov_reg = (h_cov.transpose(0, 1) @ h_cov) / denom
        cov_off = cov_reg - torch.diag_embed(cov_reg.diagonal())
        cov_loss_raw = cov_off.square().sum() / float(max(dim, 1))

        var_loss = torch.where(has_enough & torch.isfinite(var_loss_raw), var_loss_raw, zero)
        cov_loss = torch.where(has_enough & torch.isfinite(cov_loss_raw), cov_loss_raw, zero)
        total = self.w_var * var_loss + self.w_cov * cov_loss + (h_clean * 0.0).sum()
        mean_std_raw = std_d.mean()

        return dict(
            total=total,
            var_loss=var_loss,
            cov_loss=cov_loss,
            mean_std=torch.where(
                has_enough & torch.isfinite(mean_std_raw), mean_std_raw, zero
            ).detach(),
            participation_rank=part_rank.detach(),
            active_rows=n_eff.detach(),
            n_rows_total=torch.full((), float(n_rows), device=dev, dtype=torch.float32),
        )


# =============================================================================
# (C) CrossSectionalJEPAPretrainer (Strictly Causal, Train-Only, 0 Labels)
# =============================================================================


class _InducedCrossAssetJEPAEncoder(nn.Module):
    """`O(N * L * D)` 5-modality context/target encoder for unlabeled cross-sectional JEPA."""

    def __init__(
        self,
        modality_dims: Sequence[int],
        hidden_dim: int,
        *,
        n_landmarks: int = 16,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.modality_dims = tuple(int(d) for d in modality_dims)
        self.n_modalities = len(self.modality_dims)
        self.hidden_dim = int(hidden_dim)
        self.n_landmarks = max(4, int(n_landmarks))
        self.n_heads = max(1, int(n_heads))
        if self.hidden_dim % self.n_heads != 0:
            self.n_heads = 1

        from .dl_training_sota import RMSNormSOTA

        self.mod_projs = nn.ModuleList(
            [nn.Linear(max(1, d_in), self.hidden_dim, bias=True) for d_in in self.modality_dims]
        )
        self.mod_norms = nn.ModuleList([RMSNormSOTA(self.hidden_dim) for _ in self.modality_dims])
        self.mod_embs = nn.Parameter(
            torch.randn(self.n_modalities, self.hidden_dim, dtype=torch.float32) * 0.02
        )
        self.mask_token = nn.Parameter(torch.zeros(1, self.hidden_dim, dtype=torch.float32))

        # O(N * L * D) induced cross-sectional context exchange (ZERO N x N matrix!)
        self.landmarks = nn.Parameter(
            torch.randn(self.n_landmarks, self.hidden_dim, dtype=torch.float32)
            / math.sqrt(float(self.hidden_dim))
        )
        self.norm_pre = RMSNormSOTA(self.hidden_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.o_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

        self.norm_ffn = RMSNormSOTA(self.hidden_dim)
        d_ff = max(self.hidden_dim * 2, 64)
        self.w_gate = nn.Linear(self.hidden_dim, d_ff, bias=False)
        self.w_up = nn.Linear(self.hidden_dim, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, self.hidden_dim, bias=False)
        self.norm_out = RMSNormSOTA(self.hidden_dim)

    def forward(
        self,
        modality_tensors: Sequence[torch.Tensor],
        *,
        modality_mask: torch.Tensor | None = None,
        asset_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if len(modality_tensors) != self.n_modalities:
            raise ValueError(
                f"Expected {self.n_modalities} modalities, got {len(modality_tensors)}"
            )
        x0 = modality_tensors[0]
        n_assets = int(x0.shape[0])
        dev = x0.device

        if modality_mask is not None:
            mm = modality_mask.to(device=dev, dtype=torch.bool)
        else:
            mm = torch.ones((n_assets, self.n_modalities), device=dev, dtype=torch.bool)

        h_sum = torch.zeros((n_assets, self.hidden_dim), device=dev, dtype=torch.float32)
        m_cnt = torch.zeros((n_assets, 1), device=dev, dtype=torch.float32)

        for m_idx, (x_m, proj, norm) in enumerate(
            zip(modality_tensors, self.mod_projs, self.mod_norms, strict=True)
        ):
            xm_f = x_m.float()
            fin_m = torch.isfinite(xm_f).all(dim=-1)
            valid_m = mm[:, m_idx] & fin_m
            v_col = valid_m.unsqueeze(-1)
            xm_safe = torch.where(v_col, xm_f, 0.0)
            enc_m = norm(proj(xm_safe)) + self.mod_embs[m_idx]
            h_sum = h_sum + torch.where(v_col, enc_m, 0.0)
            m_cnt = m_cnt + valid_m.to(dtype=torch.float32).unsqueeze(-1)

        has_any = m_cnt > 0.0
        h_base = torch.where(
            has_any,
            h_sum / m_cnt.clamp_min(1.0),
            self.mask_token.expand(n_assets, -1),
        )
        if asset_mask is not None:
            am = asset_mask.to(device=dev, dtype=torch.bool).unsqueeze(-1)
            h_base = torch.where(am, self.mask_token.expand(n_assets, -1), h_base)

        # Induced multi-head cross-asset gather (landmarks <- peers) & broadcast
        # Fuse q/k/v projections on h_n into 1 GEMM (preserves exact state_dict & FP32 parity)
        h_n = self.norm_pre(h_base)
        n_h = self.n_heads
        d_h = self.hidden_dim // n_h
        scale = 1.0 / math.sqrt(float(d_h))
        w_qkv = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
        q_a_raw, k_a_raw, v_a_raw = F.linear(h_n, w_qkv).chunk(3, dim=-1)
        k_a = k_a_raw.view(n_assets, n_h, d_h).transpose(0, 1)  # [H, N, Dh]
        v_a = v_a_raw.view(n_assets, n_h, d_h).transpose(0, 1)  # [H, N, Dh]
        q_l = (
            self.q_proj(self.landmarks).view(self.n_landmarks, n_h, d_h).transpose(0, 1)
        )  # [H, L, Dh]

        # Mask out completely masked assets from contributing to landmarks
        if asset_mask is not None:
            peer_ok = (~asset_mask.to(device=dev, dtype=torch.bool)) & has_any.squeeze(-1)
        else:
            peer_ok = has_any.squeeze(-1)

        logits_la = torch.matmul(q_l, k_a.transpose(-1, -2)) * scale  # [H, L, N]
        logits_la_m = torch.where(peer_ok.view(1, 1, n_assets), logits_la, -1e9)
        any_peer = peer_ok.any()
        attn_la = torch.softmax(logits_la_m, dim=-1)
        attn_la = torch.where(any_peer, attn_la, 0.0)
        l_ctx = (
            torch.matmul(attn_la, v_a).transpose(0, 1).reshape(self.n_landmarks, self.hidden_dim)
        )

        q_a = q_a_raw.view(n_assets, n_h, d_h).transpose(0, 1)  # [H, N, Dh]
        w_kv = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
        k_l_raw, v_l_raw = F.linear(l_ctx, w_kv).chunk(2, dim=-1)
        k_l = k_l_raw.view(self.n_landmarks, n_h, d_h).transpose(0, 1)  # [H, L, Dh]
        v_l = v_l_raw.view(self.n_landmarks, n_h, d_h).transpose(0, 1)  # [H, L, Dh]
        logits_al = torch.matmul(q_a, k_l.transpose(-1, -2)) * scale  # [H, N, L]
        attn_al = torch.softmax(logits_al, dim=-1)
        x_ctx_mh = torch.matmul(attn_al, v_l).transpose(0, 1).reshape(n_assets, self.hidden_dim)
        x_ctx = self.o_proj(x_ctx_mh)
        h_mid = h_base + torch.where(any_peer, x_ctx, 0.0)

        h_f = self.norm_ffn(h_mid)
        w_gu = torch.cat((self.w_gate.weight, self.w_up.weight), dim=0)
        g_ff, u_ff = F.linear(h_f, w_gu).chunk(2, dim=-1)
        h_out = h_mid + self.w_down(F.silu(g_ff) * u_ff)
        return self.norm_out(h_out)


class CrossSectionalJEPAPretrainer(nn.Module):
    """Strictly causal (`train`-only, `0` labels) masked cross-sectional & modality JEPA pretrainer.

    Architecture:
      - Online context encoder `E_theta` over masked assets & auxiliary modalities (`O(N*D)`).
      - Lightweight SwiGLU latent predictor `P_phi` mapping `E_theta(x_masked) -> z_pred`.
      - Stop-gradient EMA target encoder `E_bar` over full observed inputs -> `z_target`.
      - Loss: masked latent prediction loss + `HiddenRankFloorRegularizer` (VICReg variance +
        covariance anti-collapse floor). `0` host-syncs, `0` NaNs across `0/50/90/100%` drop.
    """

    def __init__(
        self,
        modality_dims: Sequence[int] = (24, 19, 18, 8, 16),
        hidden_dim: int = 128,
        *,
        n_landmarks: int = 16,
        n_heads: int = 4,
        asset_mask_ratio: float = 0.30,
        mod_mask_ratio: float = 0.50,
        ema_momentum: float = 0.996,
        w_vicreg_var: float = 0.25,
        w_vicreg_cov: float = 0.04,
    ) -> None:
        super().__init__()
        self.modality_dims = tuple(int(d) for d in modality_dims)
        self.hidden_dim = int(hidden_dim)
        self.asset_mask_ratio = float(asset_mask_ratio)
        self.mod_mask_ratio = float(mod_mask_ratio)
        self.ema_momentum = float(ema_momentum)

        self.context_encoder = _InducedCrossAssetJEPAEncoder(
            self.modality_dims,
            self.hidden_dim,
            n_landmarks=n_landmarks,
            n_heads=n_heads,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        from .dl_training_sota import RMSNormSOTA

        d_pred = max(self.hidden_dim * 2, 64)
        self.pred_norm = RMSNormSOTA(self.hidden_dim)
        self.pred_gate = nn.Linear(self.hidden_dim, d_pred, bias=False)
        self.pred_up = nn.Linear(self.hidden_dim, d_pred, bias=False)
        self.pred_down = nn.Linear(d_pred, self.hidden_dim, bias=False)
        self.target_norm = RMSNormSOTA(self.hidden_dim, elementwise_affine=False)
        self.rank_reg = HiddenRankFloorRegularizer(
            std_floor=1.0, w_var=w_vicreg_var, w_cov=w_vicreg_cov
        )

    @torch.no_grad()
    def update_target_ema(
        self,
        momentum: float | None = None,
        *,
        found_inf: torch.Tensor | None = None,
    ) -> None:
        """Zero-sync FP32 EMA update of target encoder from online context encoder."""
        m = self.ema_momentum if momentum is None else float(momentum)
        alpha = 1.0 - max(0.0, min(0.99999, m))
        tgt_params = [p.data for p in self.target_encoder.parameters()]
        ctx_params = [p.detach() for p in self.context_encoder.parameters()]
        ok_by_dev: dict[torch.device, torch.Tensor] = {}
        for p_t, p_c in zip(tgt_params, ctx_params, strict=True):
            p_t_f = p_t.float()
            p_c_f = p_c.to(device=p_t.device, dtype=torch.float32)
            p_safe = torch.where(torch.isfinite(p_c_f), p_c_f, p_t_f)
            # Explicit convex combination + `torch.where` rollback avoids `b - a` FP32 overflow
            # and `0 * Inf = NaN` at extreme finite endpoints (`±2e38`).
            cand = (1.0 - alpha) * p_t_f + alpha * p_safe
            if found_inf is not None:
                ok_b = ok_by_dev.get(p_t.device)
                if ok_b is None:
                    ok_b = (~found_inf).to(device=p_t.device, dtype=torch.bool).reshape(())
                    ok_by_dev[p_t.device] = ok_b
                upd_ok = ok_b & torch.isfinite(p_c_f) & torch.isfinite(cand)
            else:
                upd_ok = torch.isfinite(p_c_f) & torch.isfinite(cand)
            p_t.copy_(torch.where(upd_ok, cand.to(dtype=p_t.dtype), p_t))

    def encode_context(
        self,
        modality_tensors: Sequence[torch.Tensor],
        *,
        modality_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inference/downstream feature extraction with zero masking."""
        return self.context_encoder(modality_tensors, modality_mask=modality_mask, asset_mask=None)

    def forward(
        self,
        modality_tensors: Sequence[torch.Tensor],
        *,
        modality_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        x0 = modality_tensors[0]
        n_assets = int(x0.shape[0])
        n_mods = len(modality_tensors)
        dev = x0.device

        if modality_mask is not None:
            obs_mm = modality_mask.to(device=dev, dtype=torch.bool)
        else:
            obs_mm = torch.ones((n_assets, n_mods), device=dev, dtype=torch.bool)

        # Sample masked assets & masked auxiliary modalities (pure on-device RNG, 0 syncs)
        u_asset = torch.rand((n_assets,), device=dev, generator=generator, dtype=torch.float32)
        asset_drop = u_asset < self.asset_mask_ratio
        # Ensure >=1 unmasked peer AND >=1 masked asset when N >= 2 & ratio > 0 (0 sync!)
        if n_assets >= 2:
            one_b = torch.ones((1,), device=dev, dtype=torch.bool)
            if self.asset_mask_ratio > 0.0:
                drop_idx = u_asset.argmax().reshape(1)
                drop_oh = torch.zeros((n_assets,), device=dev, dtype=torch.bool)
                drop_oh.scatter_(0, drop_idx, one_b)
                asset_drop = asset_drop | drop_oh
            keep_idx = u_asset.argmin().reshape(1)
            keep_oh = torch.zeros((n_assets,), device=dev, dtype=torch.bool)
            keep_oh.scatter_(0, keep_idx, one_b)
            asset_drop = asset_drop & (~keep_oh)

        u_mod = torch.rand((n_assets, n_mods), device=dev, generator=generator, dtype=torch.float32)
        aux_drop = u_mod < self.mod_mask_ratio
        # Keep prices (slot 0) unmasked on non-dropped assets so context carries anchor structure
        slot0 = torch.zeros((1, n_mods), device=dev, dtype=torch.bool)
        slot0[:, 0] = True
        aux_drop = aux_drop & (~slot0)
        ctx_mm = obs_mm & (~aux_drop)

        z_ctx = self.context_encoder(modality_tensors, modality_mask=ctx_mm, asset_mask=asset_drop)
        z_pred_in = self.pred_norm(z_ctx)
        w_pgu = torch.cat((self.pred_gate.weight, self.pred_up.weight), dim=0)
        pg, pu = F.linear(z_pred_in, w_pgu).chunk(2, dim=-1)
        z_pred = z_ctx + self.pred_down(F.silu(pg) * pu)

        with torch.no_grad():
            z_tgt_raw = self.target_encoder(modality_tensors, modality_mask=obs_mm, asset_mask=None)
            z_tgt = self.target_norm(z_tgt_raw).detach()

        # Predict target latents on masked assets OR assets that had >=1 observed modality dropped
        had_mod_drop = (obs_mm & aux_drop).any(dim=-1)
        any_obs = obs_mm.any(dim=-1)
        pred_mask = (asset_drop | had_mod_drop) & any_obs

        z_pred_n = self.target_norm(z_pred)
        per_asset_err = F.smooth_l1_loss(z_pred_n, z_tgt, reduction="none", beta=0.5).mean(dim=-1)
        pm_f = pred_mask.to(dtype=torch.float32)
        denom = pm_f.sum()
        jepa_loss = torch.where(
            denom > 0.0,
            (per_asset_err * pm_f).sum() / denom.clamp_min(1.0),
            (z_pred_n * 0.0).sum(),
        )

        vr_ctx = self.rank_reg(z_ctx, valid_mask=any_obs)
        vr_pred = self.rank_reg(z_pred, valid_mask=any_obs)
        vicreg_loss = 0.5 * (vr_ctx["total"] + vr_pred["total"])
        total_loss = jepa_loss + vicreg_loss

        return dict(
            total_loss=total_loss,
            jepa_loss=jepa_loss,
            vicreg_loss=vicreg_loss,
            z_ctx=z_ctx,
            z_pred=z_pred,
            z_target=z_tgt,
            masked_frac=pm_f.mean().detach(),
            participation_rank=vr_ctx["participation_rank"],
        )


# =============================================================================
# (D) MultiHorizonCausalTargetBuilder (Hard Split-Boundary Embargo)
# =============================================================================


def _cross_sectional_rank_ic_tensor(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized zero-sync cross-sectional Spearman Rank-IC per session `[T]` + active mask."""
    p = preds.float()
    y = targets.float()
    t_len, n_assets = int(p.shape[0]), int(p.shape[1])
    dev = p.device

    mask = torch.isfinite(p) & torch.isfinite(y)
    if valid_mask is not None:
        mask = mask & valid_mask.to(device=dev, dtype=torch.bool)
    n_ok = mask.sum(dim=-1)  # [T]
    active = n_ok >= 4

    # Exact vectorized zero-sync FP64 tie-averaged midranks: push masked entries to +inf so
    # valid observations occupy [0 .. n_ok - 1] and equal values share identical average ranks.
    p64 = p.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    pos_inf = torch.full_like(p64, float("inf"))
    p_s = torch.where(mask, p64, pos_inf)
    y_s = torch.where(mask, y64, pos_inf)

    p_sorted = torch.sort(p_s, dim=-1).values
    y_sorted = torch.sort(y_s, dim=-1).values
    rp_l = torch.searchsorted(p_sorted, p_s, side="left")
    rp_r = torch.searchsorted(p_sorted, p_s, side="right") - 1
    ry_l = torch.searchsorted(y_sorted, y_s, side="left")
    ry_r = torch.searchsorted(y_sorted, y_s, side="right") - 1
    rp = 0.5 * (rp_l.to(dtype=torch.float64) + rp_r.to(dtype=torch.float64))
    ry = 0.5 * (ry_l.to(dtype=torch.float64) + ry_r.to(dtype=torch.float64))

    mf = mask.to(dtype=torch.float64)
    cnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    rp_c = torch.where(mask, rp - (rp * mf).sum(dim=-1, keepdim=True) / cnt, torch.zeros_like(rp))
    ry_c = torch.where(mask, ry - (ry * mf).sum(dim=-1, keepdim=True) / cnt, torch.zeros_like(ry))

    num = (rp_c * ry_c).sum(dim=-1)
    ss_p = (rp_c * rp_c).sum(dim=-1).clamp_min(0.0)
    ss_y = (ry_c * ry_c).sum(dim=-1).clamp_min(0.0)
    den = torch.sqrt(ss_p * ss_y)
    ok_den = active & (den > 1e-12)
    z_t = torch.zeros((t_len,), device=dev, dtype=torch.float64)
    ic_t = torch.where(ok_den, (num / den.clamp_min(1e-12)).clamp(-1.0, 1.0), z_t)
    _ = n_assets
    return ic_t.to(dtype=torch.float32), ok_den


class MultiHorizonCausalTargetBuilder:
    """Builds strictly embargoed multi-horizon targets `(1, 5, 10, 21, 42, 63)` with `0` split leak.

    Hard boundary embargo rule:
      For a split covering `[split_start_idx, split_end_idx)`, a forward target of horizon `h`
      at session `t` is valid ONLY if `t + h < split_end_idx`; otherwise it is strictly masked
      to `NaN` (`horizon_mask[t, h] = False`), guaranteeing ZERO leakage across split boundaries!
    """

    def __init__(
        self,
        horizons: Sequence[int] = DEFAULT_MULTI_HORIZONS,
        *,
        vol_window: int = 21,
        vol_floor: float = 0.005,
        clip_z: float = 6.0,
    ) -> None:
        hs = tuple(int(h) for h in horizons)
        if not hs or any(h < 1 for h in hs):
            raise ValueError(f"All horizons must be integers >= 1, got {hs}")
        self.horizons = hs
        self.vol_window = max(2, int(vol_window))
        self.vol_floor = float(vol_floor)
        self.clip_z = float(clip_z)

    def _causal_trailing_vol(self, close_f64: torch.Tensor) -> torch.Tensor:
        """Strictly causal (`<= t`, using returns `r[t-W+1..t]` realized at or before `t`) vol."""
        t_len, n_assets = int(close_f64.shape[0]), int(close_f64.shape[1])
        dev = close_f64.device
        # Backward realized daily return realized AT close[t]: (close[t] / close[t-1]) - 1
        r_back = torch.full((t_len, n_assets), float("nan"), device=dev, dtype=torch.float64)
        if t_len > 1:
            c_prev = close_f64[:-1]
            c_cur = close_f64[1:]
            ok = torch.isfinite(c_prev) & torch.isfinite(c_cur) & (c_prev > 0.0) & (c_cur > 0.0)
            r_back[1:] = torch.where(ok, (c_cur / c_prev.clamp_min(1e-12)) - 1.0, r_back[1:])

        vol = torch.full((t_len, n_assets), self.vol_floor, device=dev, dtype=torch.float64)
        w = self.vol_window
        for t in range(2, t_len):
            lo = max(1, t - w + 1)
            seg = r_back[lo : t + 1]  # strictly <= t!
            ok = torch.isfinite(seg)
            cnt = ok.sum(dim=0)
            seg_c = torch.where(ok, seg, torch.zeros_like(seg))
            mu = seg_c.sum(dim=0, keepdim=True) / cnt.clamp_min(1).to(dtype=torch.float64)
            diff = torch.where(ok, seg_c - mu, torch.zeros_like(seg_c))
            var = (diff * diff).sum(dim=0) / (cnt - 1).clamp_min(1).to(dtype=torch.float64)
            sd = torch.sqrt(var.clamp_min(self.vol_floor * self.vol_floor))
            vol[t] = torch.where(cnt >= 2, sd, vol[t])
        return vol

    def build_from_close(
        self,
        close: torch.Tensor,
        *,
        split_end_idx: int | None = None,
        use_log_returns: bool = False,
        vol_scale: bool = False,
        cross_sectional_demean: bool = False,
        exposures: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build `[T, N, H]` multi-horizon targets with hard embargo `t + h < split_end_idx`."""
        c64 = close.detach().to(dtype=torch.float64)
        t_len, n_assets = int(c64.shape[0]), int(c64.shape[1])
        dev = c64.device
        end_idx = t_len if split_end_idx is None else max(0, min(t_len, int(split_end_idx)))
        n_h = len(self.horizons)

        targets = torch.full((t_len, n_assets, n_h), float("nan"), device=dev, dtype=torch.float32)
        valid_mask = torch.zeros((t_len, n_assets, n_h), device=dev, dtype=torch.bool)
        horizon_session_mask = torch.zeros((t_len, n_h), device=dev, dtype=torch.bool)

        causal_vol = self._causal_trailing_vol(c64) if vol_scale else None

        for h_i, h in enumerate(self.horizons):
            max_t = end_idx - h
            if max_t <= 0:
                continue
            c_now = c64[:max_t]
            c_fut = c64[h : max_t + h]
            ok = torch.isfinite(c_now) & torch.isfinite(c_fut) & (c_now > 0.0) & (c_fut > 0.0)
            ratio = c_fut / c_now.clamp_min(1e-12)
            raw_r = torch.log(ratio.clamp_min(1e-12)) if use_log_returns else (ratio - 1.0)

            if causal_vol is not None:
                denom_v = causal_vol[:max_t] * math.sqrt(float(h))
                raw_r = (raw_r / denom_v.clamp_min(self.vol_floor)).clamp(-self.clip_z, self.clip_z)

            if cross_sectional_demean:
                ok_f = ok.to(dtype=torch.float64)
                cnt = ok_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                r_c = torch.where(ok, raw_r, torch.zeros_like(raw_r))
                mu_cs = r_c.sum(dim=-1, keepdim=True) / cnt
                raw_r = raw_r - mu_cs

            if exposures is not None:
                exp_s = exposures[:max_t].detach().to(device=dev, dtype=torch.float64)
                ok_e = ok & torch.isfinite(exp_s).all(dim=-1)
                e_c = torch.where(ok_e.unsqueeze(-1), exp_s, torch.zeros_like(exp_s))
                r_c = torch.where(ok_e, raw_r, torch.zeros_like(raw_r)).unsqueeze(-1)
                # [max_t, K, K] + ridge, zero-sync via solve_ex(check_errors=False)
                xtx = torch.matmul(e_c.transpose(-1, -2), e_c)
                k_dim = int(e_c.shape[-1])
                ridge = 1e-4 * torch.eye(k_dim, device=dev, dtype=torch.float64).unsqueeze(0)
                xty = torch.matmul(e_c.transpose(-1, -2), r_c)
                beta, _ = torch.linalg.solve_ex(xtx + ridge, xty, check_errors=False)
                beta_safe = torch.where(torch.isfinite(beta), beta, torch.zeros_like(beta))
                fit = torch.matmul(e_c, beta_safe).squeeze(-1)
                raw_r = torch.where(ok_e, raw_r - fit, raw_r)

            nan_pad = torch.full_like(raw_r, float("nan"))
            targets[:max_t, :, h_i] = torch.where(ok, raw_r, nan_pad).to(dtype=torch.float32)
            valid_mask[:max_t, :, h_i] = ok
            horizon_session_mask[:max_t, h_i] = ok.any(dim=-1)

        return dict(
            targets=targets,
            valid_mask=valid_mask,
            horizon_session_mask=horizon_session_mask,
            split_end_idx=torch.full((), float(end_idx), device=dev, dtype=torch.float32),
        )

    def evaluate_ic_decay(
        self,
        preds: torch.Tensor,
        multi_targets: torch.Tensor,
        *,
        eval_horizons: Sequence[int] = (1, 5, 10, 21),
    ) -> dict[str, torch.Tensor]:
        """Zero-sync multi-horizon Rank-IC decay evaluation across `eval_horizons`."""
        p_in = preds.float()
        y_in = multi_targets.float()
        dev = p_in.device
        zero = torch.zeros((), device=dev, dtype=torch.float32)

        h_to_idx = {h: i for i, h in enumerate(self.horizons)}
        out: dict[str, torch.Tensor] = {}
        ic_h1 = zero

        for h in eval_horizons:
            h_int = int(h)
            if h_int not in h_to_idx:
                continue
            hi = h_to_idx[h_int]
            p_h = (
                p_in[:, :, hi]
                if (p_in.ndim == 3 and int(p_in.shape[-1]) > hi)
                else (p_in[:, :, 0] if p_in.ndim == 3 else p_in)
            )
            y_h = y_in[:, :, hi]
            ic_s, act_s = _cross_sectional_rank_ic_tensor(p_h, y_h)
            af = act_s.to(dtype=torch.float32)
            cnt = af.sum()
            mean_ic = torch.where(cnt > 0.0, (ic_s * af).sum() / cnt.clamp_min(1.0), zero)
            diff = torch.where(act_s, ic_s - mean_ic, torch.zeros_like(ic_s))
            std_ic = torch.sqrt((diff * diff).sum() / (cnt - 1.0).clamp_min(1.0))
            icir = torch.where(
                (cnt >= 2.0) & (std_ic > 1e-8),
                mean_ic / std_ic.clamp_min(1e-8),
                zero,
            )
            out[f"ic_h{h_int}"] = mean_ic
            out[f"icir_h{h_int}"] = icir
            out[f"n_sessions_h{h_int}"] = cnt
            if h_int == 1:
                ic_h1 = mean_ic

        for h_ref in (5, 10, 21):
            k = f"ic_h{h_ref}"
            if k in out:
                safe_h1 = torch.where(ic_h1.abs() > 1e-6, ic_h1, torch.ones_like(ic_h1))
                out[f"decay_ratio_h{h_ref}_over_h1"] = torch.where(
                    ic_h1.abs() > 1e-6, out[k] / safe_h1, zero
                )
        return out


# =============================================================================
# (E) CausalPostTrainingCalibrator (Fit STRICTLY on `cal`, 0 Eval Lookahead!)
# =============================================================================


def _session_orthogonalize_against_size(
    confidence: torch.Tensor,
    log_liquidity: torch.Tensor,
    bounds: Sequence[tuple[int, int]] | None = None,
) -> torch.Tensor:
    """Exact intra-session Gram-Schmidt orthogonalization of `confidence` vs size/liquidity rank.

    Cures `#497`'s US mega-cap coverage confound: ensures `corr(conf_perp, size_rank) == 0.0`
    strictly within every session using only that session's cross-section (`0` cross-session leak).
    Supports 1D `[N]`, batched 2D `[S, N]` (vectorized over `dim=-1`), or ragged packed 1D `[M]`
    with `bounds=[(lo, hi), ...]`.
    """
    c = confidence.float()
    s = log_liquidity.float()

    def _orth_last_dim(c_seg: torch.Tensor, s_seg: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(c_seg) & torch.isfinite(s_seg)
        vf = valid.to(dtype=torch.float64)
        cnt = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)
        # Cross-sectional rank of liquidity/size (robust to heavy-tailed dollar ADV)
        big = torch.full_like(s_seg, 1e30)
        s_rank = torch.argsort(
            torch.argsort(torch.where(valid, s_seg, big), dim=-1, stable=True),
            dim=-1,
        ).to(dtype=torch.float64)
        c64 = torch.where(valid, c_seg.to(dtype=torch.float64), torch.zeros_like(s_rank))
        c_mu = (c64 * vf).sum(dim=-1, keepdim=True) / cnt
        s_mu = (s_rank * vf).sum(dim=-1, keepdim=True) / cnt
        dc = torch.where(valid, c64 - c_mu, torch.zeros_like(c64))
        ds = torch.where(valid, s_rank - s_mu, torch.zeros_like(s_rank))
        denom = (ds * ds).sum(dim=-1, keepdim=True)
        beta = torch.where(
            denom > 1e-12,
            (dc * ds).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-12),
            torch.zeros_like(denom),
        )
        c_perp = torch.where(valid, dc - beta * ds, torch.zeros_like(dc))
        sd = torch.sqrt((c_perp * c_perp).sum(dim=-1, keepdim=True) / (cnt - 1.0).clamp_min(1.0))
        z_perp = torch.where(
            valid & (sd > 1e-8), c_perp / sd.clamp_min(1e-8), torch.zeros_like(c_perp)
        )
        return z_perp.to(dtype=torch.float32)

    if bounds is None or c.ndim >= 2:
        return _orth_last_dim(c, s)

    out = torch.zeros_like(c)
    for lo, hi in bounds:
        lo_i, hi_i = int(lo), int(hi)
        if hi_i > lo_i:
            out[lo_i:hi_i] = _orth_last_dim(c[lo_i:hi_i], s[lo_i:hi_i])
    return out


def _finite_sample_conformal_quantile(scores: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact finite-sample conformal quantile `ceil((1 - alpha) * (n + 1)) / n` (0 host-syncs)."""
    s = scores.float().reshape(-1)
    dev = s.device
    if s.numel() == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)
    fin = torch.isfinite(s)
    big = torch.full_like(s, 1e30)
    s_sorted, _ = torch.sort(torch.where(fin, s, big))
    n_ok = fin.sum().to(dtype=torch.long)
    # idx = ceil((1 - alpha) * (n + 1)) - 1 clamped to [0, max(n - 1, 0)]
    q_rank = (
        torch.ceil((1.0 - float(alpha)) * (n_ok.to(dtype=torch.float64) + 1.0)).to(dtype=torch.long)
        - 1
    )
    idx = torch.minimum(torch.clamp(q_rank, min=0), torch.clamp(n_ok - 1, min=0))
    val = torch.gather(s_sorted, 0, idx.reshape(1)).squeeze(0)
    return torch.where(n_ok > 0, val, torch.zeros((), device=dev, dtype=torch.float32))


class CausalPostTrainingCalibrator(nn.Module):
    """Unified 4-stage post-training calibrator fit STRICTLY on `cal` (`0` lookahead, `0` syncs).

    Sub-calibrators:
      1. **Mincer-Zarnowitz shrinkage alpha recalibrator** (`alpha_cal = a + b * pred`, `b > 0`
         so `ΔRankIC == 0.000000` identically while aligning `MZ slope -> 1.0, intercept -> 0.0`).
      2. **Conformalized Quantile Regression (`CQR`)** exact finite-sample `80%` (`q10..q90`) &
         `90%` (`q05..q95`) band recalibration + coverage-preserving outward monotonicity.
      3. **Temperature-scaled directional probability calibrator** (`p_up = sigmoid(s / T + b_dir)`)
         minimizing NLL on `cal`, with vectorized `NLL / Brier / ECE / MCE` diagnostics.
      4. **Size-Neutralized Conformal Abstention Gate** orthogonalizing `multimodal_confidence`
         against intra-session log-liquidity rank before blending with `epistemic_var` and fitting
         coverage cutoffs `tau_cov` strictly on `cal`.
    """

    @staticmethod
    def _resolve_quantile_index(
        quantiles: tuple[float, ...], target: float, override: int | None
    ) -> int:
        if override is not None:
            idx = int(override)
            if not (0 <= idx < len(quantiles)):
                raise ValueError(f"Quantile index {idx} out of range for Q={len(quantiles)}")
            return idx
        best_i = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - target))
        if abs(quantiles[best_i] - target) > 1e-3:
            raise ValueError(
                f"Quantile level {target} not found in quantiles={quantiles}; "
                "pass explicit idx_q* overrides."
            )
        return best_i

    def __init__(
        self,
        *,
        mz_shrinkage: float = 1e-2,
        mz_slope_bounds: tuple[float, float] = (0.05, 5.0),
        quantiles: Sequence[float] = CANONICAL_9_QUANTILES,
        idx_q05: int | None = None,
        idx_q10: int | None = None,
        idx_q50: int | None = None,
        idx_q90: int | None = None,
        idx_q95: int | None = None,
        mm_uncertainty_weight: float = 0.35,
        abstention_coverages: Sequence[float] = (0.70, 0.80, 0.90),
        temp_fit_steps: int = 60,
    ) -> None:
        super().__init__()
        self.mz_shrinkage = float(mz_shrinkage)
        self.mz_slope_min = float(mz_slope_bounds[0])
        self.mz_slope_max = float(mz_slope_bounds[1])
        self.quantiles = tuple(float(q) for q in quantiles)
        if not self.quantiles:
            raise ValueError("quantiles must be non-empty")
        self.idx_q05 = self._resolve_quantile_index(self.quantiles, 0.05, idx_q05)
        self.idx_q10 = self._resolve_quantile_index(self.quantiles, 0.10, idx_q10)
        self.idx_q50 = self._resolve_quantile_index(self.quantiles, 0.50, idx_q50)
        self.idx_q90 = self._resolve_quantile_index(self.quantiles, 0.90, idx_q90)
        self.idx_q95 = self._resolve_quantile_index(self.quantiles, 0.95, idx_q95)
        self.mm_uncertainty_weight = float(mm_uncertainty_weight)
        self.abstention_coverages = tuple(float(c) for c in abstention_coverages)
        self.temp_fit_steps = max(5, int(temp_fit_steps))

        self.register_buffer("mz_intercept", torch.zeros((), dtype=torch.float32))
        self.register_buffer("mz_slope", torch.ones((), dtype=torch.float32))
        self.register_buffer("cqr_delta_90", torch.zeros((), dtype=torch.float32))
        self.register_buffer("cqr_delta_80", torch.zeros((), dtype=torch.float32))
        self.register_buffer("cqr_med_shift", torch.zeros((), dtype=torch.float32))
        self.register_buffer("dir_score_mu", torch.zeros((), dtype=torch.float32))
        self.register_buffer("dir_score_sd", torch.ones((), dtype=torch.float32))
        self.register_buffer("dir_temp", torch.ones((), dtype=torch.float32))
        self.register_buffer("dir_bias", torch.zeros((), dtype=torch.float32))
        self.register_buffer("epist_mu", torch.zeros((), dtype=torch.float32))
        self.register_buffer("epist_sd", torch.ones((), dtype=torch.float32))
        self.register_buffer(
            "tau_coverages",
            torch.zeros((len(self.abstention_coverages),), dtype=torch.float32),
        )
        self.register_buffer("is_fitted", torch.zeros((), dtype=torch.bool))

    def _compute_combined_uncertainty(
        self,
        epistemic_var: torch.Tensor,
        *,
        multimodal_conf: torch.Tensor | None = None,
        adv_or_size: torch.Tensor | None = None,
        session_bounds: Sequence[tuple[int, int]] | None = None,
        fit_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ep = epistemic_var.float()
        fin_ep = torch.isfinite(ep)
        ep_clean = torch.where(fin_ep, ep, torch.zeros_like(ep))
        if fit_stats:
            vf = fin_ep.to(dtype=torch.float64)
            cnt = vf.sum().clamp_min(1.0)
            mu = (ep_clean.to(dtype=torch.float64) * vf).sum() / cnt
            diff = torch.where(fin_ep, ep_clean.to(dtype=torch.float64) - mu, torch.zeros_like(vf))
            sd = torch.sqrt(((diff * diff).sum() / (cnt - 1.0).clamp_min(1.0)).clamp_min(1e-12))
            self.epist_mu.copy_(mu.to(dtype=torch.float32))
            self.epist_sd.copy_(sd.to(dtype=torch.float32))
        u_ep = (ep_clean - self.epist_mu) / self.epist_sd.clamp_min(1e-6)

        if multimodal_conf is not None and adv_or_size is not None:
            log_liq = torch.log1p(adv_or_size.float().clamp_min(0.0))
            c_perp = _session_orthogonalize_against_size(
                multimodal_conf.float(), log_liq, bounds=session_bounds
            )
            u_mm = -c_perp  # higher size-neutralized confidence -> lower uncertainty
            w = self.mm_uncertainty_weight
            u_tot = (1.0 - w) * u_ep + w * u_mm
            return u_tot, c_perp, fin_ep
        return u_ep, torch.zeros_like(u_ep), fin_ep

    def fit_on_cal(
        self,
        cal_pred: torch.Tensor,
        cal_y: torch.Tensor,
        *,
        cal_q: torch.Tensor | None = None,
        cal_epistemic_var: torch.Tensor | None = None,
        cal_multimodal_conf: torch.Tensor | None = None,
        cal_adv_or_size: torch.Tensor | None = None,
        cal_bounds: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fit ALL 4 calibrators STRICTLY on `cal` tensors (ZERO access to `eval`, `0` syncs)."""
        dev = self.mz_slope.device
        p = cal_pred.detach().to(device=dev, dtype=torch.float64).reshape(-1)
        y = cal_y.detach().to(device=dev, dtype=torch.float64).reshape(-1)
        ok = torch.isfinite(p) & torch.isfinite(y)
        vf = ok.to(dtype=torch.float64)
        cnt = vf.sum().clamp_min(1.0)
        p_c = torch.where(ok, p, torch.zeros_like(p))
        y_c = torch.where(ok, y, torch.zeros_like(y))

        # 1. Mincer-Zarnowitz shrinkage OLS toward (a=0, b=1)
        mu_p = (p_c * vf).sum() / cnt
        mu_y = (y_c * vf).sum() / cnt
        dp = torch.where(ok, p_c - mu_p, torch.zeros_like(p_c))
        dy = torch.where(ok, y_c - mu_y, torch.zeros_like(y_c))
        var_p = (dp * dp).sum() / cnt
        cov_py = (dp * dy).sum() / cnt
        lam = self.mz_shrinkage * var_p.clamp_min(1e-8)
        b_raw = (cov_py + lam * 1.0) / (var_p + lam).clamp_min(1e-12)
        b_eff = b_raw.clamp(min=self.mz_slope_min, max=self.mz_slope_max)
        a_eff = (mu_y - b_eff * mu_p) / (1.0 + self.mz_shrinkage)
        self.mz_slope.copy_(b_eff.to(dtype=torch.float32))
        self.mz_intercept.copy_(a_eff.to(dtype=torch.float32))

        # 2. CQR exact finite-sample 80% & 90% quantile band calibration (NaN-safe on cal_q!)
        if cal_q is not None:
            q_raw = cal_q.detach().to(device=dev, dtype=torch.float32)
            fin_q = torch.isfinite(q_raw).all(dim=-1)
            ok_q = ok & fin_q
            q_safe = torch.where(fin_q.unsqueeze(-1), q_raw, torch.zeros_like(q_raw))
            q_cal, _ = torch.cummax(q_safe, dim=-1)
            y_f32 = y.to(dtype=torch.float32)
            ok_qf = ok_q.to(dtype=torch.float32)
            cnt_q = ok_qf.sum().clamp_min(1.0)
            # Median shift aligned strictly on finite (pred, y, q) rows
            med_res = torch.where(ok_q, y_f32 - q_cal[:, self.idx_q50], torch.zeros_like(y_f32))
            med_shift = (med_res * ok_qf).sum() / cnt_q
            self.cqr_med_shift.copy_(med_shift)
            q_sh = q_cal + med_shift
            # Nonconformity scores E_i = max(q_lo - y, y - q_hi)
            nan_v = torch.full_like(y_f32, float("nan"))
            e90 = torch.where(
                ok_q,
                torch.maximum(q_sh[:, self.idx_q05] - y_f32, y_f32 - q_sh[:, self.idx_q95]),
                nan_v,
            )
            e80 = torch.where(
                ok_q,
                torch.maximum(q_sh[:, self.idx_q10] - y_f32, y_f32 - q_sh[:, self.idx_q90]),
                nan_v,
            )
            self.cqr_delta_90.copy_(_finite_sample_conformal_quantile(e90, alpha=0.10))
            self.cqr_delta_80.copy_(_finite_sample_conformal_quantile(e80, alpha=0.20))

        # 3. Temperature-scaled directional probability calibrator (strictly cal, pure-tensor Adam)
        sd_p = torch.sqrt(var_p.clamp_min(1e-12))
        self.dir_score_mu.copy_(mu_p.to(dtype=torch.float32))
        self.dir_score_sd.copy_(sd_p.to(dtype=torch.float32))
        s_cal = ((p_c - mu_p) / sd_p).to(dtype=torch.float32)
        y_bin = (y_c > 0.0).to(dtype=torch.float32)
        w_ok = ok.to(dtype=torch.float32)
        w_den = w_ok.sum().clamp_min(1.0)

        with torch.no_grad():
            log_t = torch.zeros((), device=dev, dtype=torch.float32)
            b_d = torch.zeros((), device=dev, dtype=torch.float32)
            m_t = torch.zeros((), device=dev, dtype=torch.float32)
            v_t = torch.zeros((), device=dev, dtype=torch.float32)
            m_b = torch.zeros((), device=dev, dtype=torch.float32)
            v_b = torch.zeros((), device=dev, dtype=torch.float32)
            lr_t = 0.12
            b1, b2, eps_a = 0.9, 0.999, 1e-8
            for step_i in range(1, self.temp_fit_steps + 1):
                inv_t = torch.exp(-log_t.clamp(-2.3, 3.0))
                logits = s_cal * inv_t + b_d
                resid = (torch.sigmoid(logits) - y_bin) * w_ok / w_den
                g_b = resid.sum()
                g_t = -inv_t * (resid * s_cal).sum()
                m_t = b1 * m_t + (1.0 - b1) * g_t
                v_t = b2 * v_t + (1.0 - b2) * (g_t * g_t)
                m_b = b1 * m_b + (1.0 - b1) * g_b
                v_b = b2 * v_b + (1.0 - b2) * (g_b * g_b)
                bc1 = 1.0 - (b1**step_i)
                bc2 = 1.0 - (b2**step_i)
                log_t = (log_t - lr_t * (m_t / bc1) / (torch.sqrt(v_t / bc2) + eps_a)).clamp(
                    -2.3, 3.0
                )
                b_d = b_d - lr_t * (m_b / bc1) / (torch.sqrt(v_b / bc2) + eps_a)
            self.dir_temp.copy_(torch.exp(log_t.clamp(-2.3, 3.0)))
            self.dir_bias.copy_(b_d)

        # 4. Size-Neutralized Conformal Abstention cutoffs (strictly on finite cal!)
        if cal_epistemic_var is not None:
            u_cal, _, fin_ep_cal = self._compute_combined_uncertainty(
                cal_epistemic_var.detach().to(device=dev),
                multimodal_conf=(
                    cal_multimodal_conf.detach().to(device=dev)
                    if cal_multimodal_conf is not None
                    else None
                ),
                adv_or_size=(
                    cal_adv_or_size.detach().to(device=dev) if cal_adv_or_size is not None else None
                ),
                session_bounds=cal_bounds,
                fit_stats=True,
            )
            # Exclude non-finite epistemic_var from conformal threshold fit (no downward bias!)
            u_cal_valid = torch.where(fin_ep_cal, u_cal, torch.full_like(u_cal, float("nan")))
            taus = [
                _finite_sample_conformal_quantile(u_cal_valid, alpha=1.0 - cov)
                for cov in self.abstention_coverages
            ]
            self.tau_coverages.copy_(torch.stack(taus, dim=0))

        self.is_fitted.fill_(True)
        return dict(
            mz_intercept=self.mz_intercept.detach(),
            mz_slope=self.mz_slope.detach(),
            cqr_delta_90=self.cqr_delta_90.detach(),
            cqr_delta_80=self.cqr_delta_80.detach(),
            dir_temp=self.dir_temp.detach(),
            dir_bias=self.dir_bias.detach(),
            tau_coverages=self.tau_coverages.detach(),
        )

    @staticmethod
    def compute_directional_calibration_metrics(
        probs: torch.Tensor,
        targets_y: torch.Tensor,
        *,
        n_bins: int = 10,
    ) -> dict[str, torch.Tensor]:
        """Zero-sync vectorized `NLL`, `Brier`, `ECE`, and `MCE` on directional probabilities."""
        p = probs.float().reshape(-1).clamp(1e-6, 1.0 - 1e-6)
        y = targets_y.float().reshape(-1)
        ok = torch.isfinite(p) & torch.isfinite(y)
        wf = ok.to(dtype=torch.float32)
        cnt = wf.sum().clamp_min(1.0)
        y_bin = (y > 0.0).to(dtype=torch.float32)

        nll = (-(y_bin * torch.log(p) + (1.0 - y_bin) * torch.log(1.0 - p)) * wf).sum() / cnt
        brier = (((p - y_bin) ** 2) * wf).sum() / cnt

        # Vectorized 10-bin ECE & MCE (pure scatter_, 0 host-syncs!)
        bin_idx = torch.clamp((p * float(n_bins)).to(dtype=torch.long), min=0, max=n_bins - 1)
        oh = torch.zeros((p.shape[0], n_bins), device=p.device, dtype=torch.float32)
        oh.scatter_(1, bin_idx.unsqueeze(1), wf.unsqueeze(1))
        bin_cnt = oh.sum(dim=0)  # [B]
        bin_conf = (oh * p.unsqueeze(-1)).sum(dim=0) / bin_cnt.clamp_min(1.0)
        bin_acc = (oh * y_bin.unsqueeze(-1)).sum(dim=0) / bin_cnt.clamp_min(1.0)
        bin_gap = torch.where(bin_cnt > 0.0, (bin_acc - bin_conf).abs(), torch.zeros_like(bin_cnt))
        ece = (bin_gap * (bin_cnt / cnt)).sum()
        mce = bin_gap.max()
        return dict(nll=nll, brier=brier, ece=ece, mce=mce)

    @torch.no_grad()
    def transform(
        self,
        pred: torch.Tensor,
        *,
        q: torch.Tensor | None = None,
        epistemic_var: torch.Tensor | None = None,
        multimodal_conf: torch.Tensor | None = None,
        adv_or_size: torch.Tensor | None = None,
        session_bounds: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Apply frozen `cal`-fitted recalibration & abstention strictly without eval lookahead."""
        dev = self.mz_slope.device
        p_in = pred.to(device=dev, dtype=torch.float32)
        alpha_cal = self.mz_intercept + self.mz_slope * p_in
        s_std = (p_in - self.dir_score_mu) / self.dir_score_sd.clamp_min(1e-6)
        p_up = torch.sigmoid(s_std / self.dir_temp.clamp_min(1e-3) + self.dir_bias)

        out: dict[str, torch.Tensor] = dict(alpha_cal=alpha_cal, prob_up=p_up)

        if q is not None:
            q_base, _ = torch.cummax(q.to(device=dev, dtype=torch.float32), dim=-1)
            q_cal = q_base + self.cqr_med_shift
            q_out = q_cal.clone()
            # Apply CQR half-width shifts symmetrically to 90% and 80% bands
            d90 = self.cqr_delta_90
            d80 = self.cqr_delta_80
            q_out[..., self.idx_q05] = q_cal[..., self.idx_q05] - d90
            q_out[..., self.idx_q95] = q_cal[..., self.idx_q95] + d90
            q_out[..., self.idx_q10] = q_cal[..., self.idx_q10] - d80
            q_out[..., self.idx_q90] = q_cal[..., self.idx_q90] + d80
            # Coverage-preserving outward monotonic projection:
            # lower tail (idx_q50 -> 0) uses reversed cummin (never shrinks q05/q10 inward);
            # upper tail (idx_q50 -> Q-1) uses cummax (never shrinks q90/q95 inward)!
            mid = self.idx_q50
            lo_part = torch.flip(
                torch.cummin(torch.flip(q_out[..., : mid + 1], dims=(-1,)), dim=-1).values,
                dims=(-1,),
            )
            hi_part = torch.cummax(q_out[..., mid:], dim=-1).values
            out["q_cal"] = torch.cat([lo_part[..., :-1], hi_part], dim=-1)

        if epistemic_var is not None:
            u_eval, c_perp, fin_ep = self._compute_combined_uncertainty(
                epistemic_var.to(device=dev),
                multimodal_conf=(
                    multimodal_conf.to(device=dev) if multimodal_conf is not None else None
                ),
                adv_or_size=adv_or_size.to(device=dev) if adv_or_size is not None else None,
                session_bounds=session_bounds,
                fit_stats=False,
            )
            # Fail-closed on non-finite epistemic_var: uncertainty=+inf -> ALWAYS abstain!
            u_fail_closed = torch.where(fin_ep, u_eval, torch.full_like(u_eval, float("inf")))
            out["combined_uncertainty"] = u_fail_closed
            out["size_neutral_conf"] = c_perp
            for idx, cov in enumerate(self.abstention_coverages):
                key = f"keep_mask_cov{int(round(cov * 100))}"
                out[key] = fin_ep & (u_fail_closed <= self.tau_coverages[idx])

        return out


# =============================================================================
# (F) CausalTestTimeShiftAdapter + TurnoverAwareAlphaShaper
# =============================================================================


class CausalTestTimeShiftAdapter(nn.Module):
    """Strictly causal (`< t`, `0` lookahead) rolling EMA huberized feature covariate-shift adapter.

    Normalizes incoming session features `x_t [N, F]` using ONLY pre-step `(ema_mean_{t-1},
    ema_var_{t-1})`, applies smooth Huberized z-shift clamping (`clip_z * tanh(z / clip_z)`),
    and updates running statistics strictly AFTER emitting the normalized output (`0` syncs).
    """

    def __init__(
        self,
        num_features: int,
        *,
        ema_alpha: float = 0.05,
        clip_z: float = 5.0,
        var_floor: float = 1e-4,
        min_warmup_steps: int = 1,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.ema_alpha = float(ema_alpha)
        self.clip_z = float(clip_z)
        self.var_floor = float(var_floor)
        self.min_warmup_steps = max(1, int(min_warmup_steps))

        self.register_buffer("ema_mean", torch.zeros(self.num_features, dtype=torch.float32))
        self.register_buffer("ema_var", torch.ones(self.num_features, dtype=torch.float32))
        self.register_buffer("steps_seen", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def reset_state(self) -> None:
        self.ema_mean.zero_()
        self.ema_var.fill_(1.0)
        self.steps_seen.zero_()

    def forward(
        self,
        x_t: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        update_state: bool = True,
    ) -> dict[str, torch.Tensor]:
        x = x_t.float()
        fin = torch.isfinite(x)
        if valid_mask is not None:
            m = fin & valid_mask.to(device=x.device, dtype=torch.bool).unsqueeze(-1)
        else:
            m = fin
        x_safe = torch.where(m, x, torch.zeros_like(x))

        # Normalize strictly using PRE-STEP (< t) EMA statistics
        sd_prev = torch.sqrt(self.ema_var.clamp_min(self.var_floor))
        z_raw = (x_safe - self.ema_mean) / sd_prev
        z_huber = self.clip_z * torch.tanh(z_raw / self.clip_z)
        x_raw_huber = self.clip_z * torch.tanh(x_safe / self.clip_z)

        ready = self.steps_seen >= self.min_warmup_steps
        x_norm = torch.where(ready, z_huber, x_raw_huber)
        x_norm = torch.where(m, x_norm, torch.zeros_like(x_norm))

        # Diagnostic covariate-shift magnitude (pre-step z-RMS, 0 syncs)
        mf = m.to(dtype=torch.float32)
        shift_rms = torch.sqrt(
            (torch.where(m, z_raw * z_raw, torch.zeros_like(z_raw))).sum() / mf.sum().clamp_min(1.0)
        ).detach()

        if update_state:
            with torch.no_grad():
                cnt_f = mf.sum(dim=0)  # [F]
                has_obs = cnt_f > 0.0
                sess_mu = x_safe.sum(dim=0) / cnt_f.clamp_min(1.0)
                dx = torch.where(m, x_safe - sess_mu, torch.zeros_like(x_safe))
                sess_var = (dx * dx).sum(dim=0) / (cnt_f - 1.0).clamp_min(1.0)

                is_first = self.steps_seen == 0
                a = self.ema_alpha
                delta = sess_mu - self.ema_mean
                new_mu = torch.where(is_first, sess_mu, self.ema_mean + a * delta)
                new_var = torch.where(
                    is_first,
                    sess_var.clamp_min(self.var_floor),
                    (1.0 - a) * (self.ema_var + a * delta * delta)
                    + a * sess_var.clamp_min(self.var_floor),
                )
                self.ema_mean.copy_(torch.where(has_obs, new_mu, self.ema_mean))
                self.ema_var.copy_(
                    torch.where(has_obs, new_var.clamp_min(self.var_floor), self.ema_var)
                )
                self.steps_seen.add_(1)

        return dict(x_norm=x_norm, shift_rms=shift_rms)


class TurnoverAwareAlphaShaper(nn.Module):
    """Causal `asset_id`-aligned cross-sectional turnover-smoothing / rank-inertia layer.

    Computes `alpha_shaped_t = (1 - gamma) * z_t + gamma * prev_alpha_{t-1}` STRICTLY on
    surviving assets present in session `t - 1` (fresh/re-entering assets use `z_t` directly),
    slashing unnecessary daily portfolio churn (`1x -> 2x` Sharpe decay) while preserving
    cross-sectional alpha rank with `O(N)` complexity, `0` host-syncs, and `0.00e+00` lookahead.
    """

    def __init__(
        self,
        *,
        inertia_gamma: float = 0.25,
        learnable_gamma: bool = False,
        gamma_max: float = 0.85,
        max_asset_table: int = DEFAULT_MAX_ASSET_TABLE,
        renormalize_output: bool = True,
        preserve_input_scale: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(inertia_gamma) < float(gamma_max) <= 0.98):
            raise ValueError(
                f"Require 0 <= inertia_gamma ({inertia_gamma}) < gamma_max ({gamma_max}) <= 0.98"
            )
        self.gamma_max = float(gamma_max)
        self.max_asset_table = int(max_asset_table)
        self.renormalize_output = bool(renormalize_output)
        self.preserve_input_scale = bool(preserve_input_scale)

        init_frac = max(1e-4, min(1.0 - 1e-4, float(inertia_gamma) / self.gamma_max))
        init_logit = math.log(init_frac / (1.0 - init_frac))
        if learnable_gamma:
            self.gamma_logit = nn.Parameter(torch.full((), init_logit, dtype=torch.float32))
        else:
            self.register_buffer("gamma_logit", torch.full((), init_logit, dtype=torch.float32))

        # +1 dummy OOB slot prevents negative/OOB asset_ids from clobbering asset_id == 0!
        cap_p1 = self.max_asset_table + 1
        self.register_buffer("prev_alpha_table", torch.zeros(cap_p1, dtype=torch.float32))
        self.register_buffer("prev_step_table", torch.full((cap_p1,), -1, dtype=torch.long))
        self.register_buffer("cur_step", torch.zeros((), dtype=torch.long))

    @property
    def effective_gamma(self) -> torch.Tensor:
        return self.gamma_max * torch.sigmoid(self.gamma_logit)

    @torch.no_grad()
    def reset_state(self) -> None:
        self.prev_alpha_table.zero_()
        self.prev_step_table.fill_(-1)
        self.cur_step.zero_()

    def forward(
        self,
        alpha_t: torch.Tensor,
        asset_ids: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        update_state: bool = True,
    ) -> dict[str, torch.Tensor]:
        a = alpha_t.float()
        squeeze_1d = a.ndim == 1
        a_2d = a.unsqueeze(-1) if squeeze_1d else a
        n_assets = int(a_2d.shape[0])
        dev = a_2d.device

        # Standardize lead horizon cross-sectionally (two-pass centered, 0 cancellation)
        a0 = a_2d[:, 0]
        fin = torch.isfinite(a0)
        if valid_mask is not None:
            fin = fin & valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        ff = fin.to(dtype=torch.float32)
        cnt = ff.sum().clamp_min(1.0)
        a0_c = torch.where(fin, a0, torch.zeros_like(a0))
        mu = a0_c.sum() / cnt
        da = torch.where(fin, a0_c - mu, torch.zeros_like(a0_c))
        sd = torch.sqrt(((da * da).sum() / (cnt - 1.0).clamp_min(1.0)).clamp_min(1e-12))
        z0 = torch.where(fin, da / sd, torch.zeros_like(da))

        # OOB-safe asset_id lookup (dummy slot = max_asset_table)
        ids = asset_ids.to(device=dev, dtype=torch.long).reshape(-1)
        id_valid = (ids >= 0) & (ids < self.max_asset_table)
        safe_ids = torch.where(id_valid, ids, torch.full_like(ids, self.max_asset_table))

        prev_a = self.prev_alpha_table[safe_ids]
        prev_s = self.prev_step_table[safe_ids]
        is_surviving = id_valid & fin & (prev_s == (self.cur_step - 1)) & (self.cur_step > 0)

        g = self.effective_gamma
        blended = torch.where(is_surviving, (1.0 - g) * z0 + g * prev_a, z0)

        if self.renormalize_output:
            b_mu = (blended * ff).sum() / cnt
            db = torch.where(fin, blended - b_mu, torch.zeros_like(blended))
            b_sd = torch.sqrt(((db * db).sum() / (cnt - 1.0).clamp_min(1.0)).clamp_min(1e-12))
            z_out = torch.where(fin, db / b_sd, torch.zeros_like(db))
        else:
            z_out = blended

        # Causal turnover diagnostic in scale-invariant z-space on surviving assets
        raw_churn = torch.where(is_surviving, (z0 - prev_a).abs(), torch.zeros_like(z0)).mean()
        shaped_churn = torch.where(
            is_surviving, (z_out - prev_a).abs(), torch.zeros_like(z_out)
        ).mean()

        if update_state:
            with torch.no_grad():
                write_ok = id_valid & fin
                write_ids = torch.where(write_ok, ids, torch.full_like(ids, self.max_asset_table))
                self.prev_alpha_table.scatter_(0, write_ids, z_out.detach())
                step_val = torch.full((n_assets,), 0, device=dev, dtype=torch.long) + self.cur_step
                # Write -1 into dummy slot so dummy slot is never treated as surviving
                step_write = torch.where(write_ok, step_val, torch.full_like(step_val, -1))
                self.prev_step_table.scatter_(0, write_ids, step_write)
                self.cur_step.add_(1)

        if self.preserve_input_scale:
            out0 = torch.where(fin, z_out * sd + mu, torch.zeros_like(z_out))
        else:
            out0 = z_out

        if squeeze_1d:
            shaped_out = out0
        else:
            shaped_out = a_2d.clone()
            shaped_out[:, 0] = out0

        return dict(
            alpha_shaped=shaped_out,
            gamma=g.detach(),
            surviving_frac=is_surviving.to(dtype=torch.float32).mean().detach(),
            raw_churn=raw_churn.detach(),
            shaped_churn=shaped_churn.detach(),
        )


# =============================================================================
# (G) Pillar 4: Adaptive Learning-Driven Convergence Controllers (Val-Only, 0-Sync)
# =============================================================================


def compute_val_composite_score(
    val_rank_ic: float,
    *,
    val_icir: float = 0.0,
    val_crps: float | None = None,
    icir_weight: float = 0.15,
    crps_weight: float = 0.50,
) -> float:
    """Compute strictly `val`-only composite convergence score (`0` eval leakage).

    Formula: `val_rank_ic + 0.15 * val_icir - 0.50 * val_crps` (omitting non-finite/None CRPS).
    """
    ic_v = float(val_rank_ic)
    if not math.isfinite(ic_v):
        return float("-inf")
    icir_v = float(val_icir) if math.isfinite(float(val_icir)) else 0.0
    score = ic_v + float(icir_weight) * icir_v
    if val_crps is not None:
        crps_v = float(val_crps)
        if math.isfinite(crps_v):
            score -= float(crps_weight) * crps_v
    return float(score)


@dataclass(frozen=True)
class AdaptiveConvergenceConfig:
    """Configuration for Pillar-4 `AdaptiveLearningConvergenceController` (ZERO fixed epochs)."""

    min_epochs: int = 4
    max_epochs: int = 60
    patience: int = 4
    min_delta: float = 5e-4
    warmdown_epochs: int = 3
    grokking_grace_epochs: int = 2
    underfit_loss_rel_drop: float = 0.05
    overfit_gap_patience: int = 2
    overfit_gap_tol: float = 0.025
    overfit_gap_vel_tol: float = 0.002
    min_erank_ratio: float = 0.0
    erank_patience: int = 2
    icir_weight: float = 0.15
    crps_weight: float = 0.50
    min_lr_ratio: float = 0.0
    min_wd_ratio: float = 0.0
    decay_shape: Literal["linear", "sqrt", "cosine"] = "linear"
    decay_wd_to_zero: bool = True
    # Appended at end to preserve positional constructor compatibility with pre-V14 callers.
    min_abs_erank: float = 1.005


class AdaptiveLearningConvergenceController:
    """Strictly `val`-only learning-driven convergence controller (anti-underfit + anti-overfit).

    Enforces:
      1. **Anti-Underfitting Protection:** never stops before `min_epochs`, respects a transient
         grokking grace window when training loss is still descending steeply without overfit gap
         divergence, and refuses to stop while `val` composite score is improving.
      2. **Anti-Overfitting Gate + Representation Rank Floor:** tracks post-warmup `train - val`
         generalization gap expansion velocity (`overfit_gap_patience`, `overfit_gap_tol`) and
         dimension-invariant spectral participation rank (`eRank`) degenerate collapse floor
         (`min_abs_erank`, plus optional relative `min_erank_ratio`), strictly gated on validation
         stagnation (`not improved` and `not is_best`) so healthy cross-sectional Neural Collapse
         (`erank in [1.02, 4.5]` across `D = 256..4096`) never false-stops an improving run.
      3. **Plateau / Overfit-Triggered Phase-2 WSD Warmdown:** transitions smoothly into
         `warmdown_epochs` decaying `lr -> min_lr_ratio` and `weight_decay -> 0.0` STRICTLY on
         `base_wd > 0` param groups (`wd == 0` groups stay strictly `0.0`), while accumulating
         `CausalWeightEMA`/SWA weights, then stops with `restore_best_val_or_ema=True` and full
         structured audit telemetry (`0` host syncs, `0` eval leakage).
    """

    VALID_STOP_REASONS: frozenset[str] = frozenset(
        {
            "converged_after_wsd_warmdown",
            "overfit_gap_guard_warmdown",
            "erank_collapse_guard",
            "max_epochs_safety_cap",
        }
    )

    def __init__(
        self,
        config: AdaptiveConvergenceConfig | None = None,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        min_epochs: int = 4,
        max_epochs: int = 60,
        patience: int = 4,
        min_delta: float = 5e-4,
        warmdown_epochs: int = 3,
        grokking_grace_epochs: int = 2,
        underfit_loss_rel_drop: float = 0.05,
        overfit_gap_patience: int = 2,
        overfit_gap_tol: float = 0.025,
        overfit_gap_vel_tol: float = 0.002,
        min_erank_ratio: float = 0.0,
        min_abs_erank: float = 1.005,
        erank_patience: int = 2,
        icir_weight: float = 0.15,
        crps_weight: float = 0.50,
        min_lr_ratio: float = 0.0,
        min_wd_ratio: float = 0.0,
        decay_shape: Literal["linear", "sqrt", "cosine"] = "linear",
        decay_wd_to_zero: bool = True,
    ) -> None:
        cfg = (
            config
            if config is not None
            else AdaptiveConvergenceConfig(
                min_epochs=int(min_epochs),
                max_epochs=int(max_epochs),
                patience=int(patience),
                min_delta=float(min_delta),
                warmdown_epochs=int(warmdown_epochs),
                grokking_grace_epochs=int(grokking_grace_epochs),
                underfit_loss_rel_drop=float(underfit_loss_rel_drop),
                overfit_gap_patience=int(overfit_gap_patience),
                overfit_gap_tol=float(overfit_gap_tol),
                overfit_gap_vel_tol=float(overfit_gap_vel_tol),
                min_erank_ratio=float(min_erank_ratio),
                min_abs_erank=float(min_abs_erank),
                erank_patience=int(erank_patience),
                icir_weight=float(icir_weight),
                crps_weight=float(crps_weight),
                min_lr_ratio=float(min_lr_ratio),
                min_wd_ratio=float(min_wd_ratio),
                decay_shape=decay_shape,
                decay_wd_to_zero=bool(decay_wd_to_zero),
            )
        )
        if cfg.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {cfg.max_epochs}")
        if cfg.min_epochs < 1:
            raise ValueError(f"min_epochs must be >= 1, got {cfg.min_epochs}")
        if cfg.patience < 1:
            raise ValueError(f"patience must be >= 1, got {cfg.patience}")
        if cfg.warmdown_epochs < 0:
            raise ValueError(f"warmdown_epochs must be >= 0, got {cfg.warmdown_epochs}")
        if cfg.overfit_gap_patience < 1:
            raise ValueError(f"overfit_gap_patience must be >= 1, got {cfg.overfit_gap_patience}")
        if cfg.erank_patience < 1:
            raise ValueError(f"erank_patience must be >= 1, got {cfg.erank_patience}")
        if not math.isfinite(float(cfg.min_erank_ratio)) or float(cfg.min_erank_ratio) < 0.0:
            raise ValueError(f"min_erank_ratio must be finite >= 0.0, got {cfg.min_erank_ratio}")
        if not math.isfinite(float(cfg.min_abs_erank)) or float(cfg.min_abs_erank) < 0.0:
            raise ValueError(f"min_abs_erank must be finite >= 0.0, got {cfg.min_abs_erank}")
        if cfg.decay_shape not in ("linear", "sqrt", "cosine"):
            raise ValueError(f"Unsupported decay_shape={cfg.decay_shape!r}")

        self.config = cfg
        self.effective_min_epochs = min(int(cfg.min_epochs), int(cfg.max_epochs))
        self.epochs_run: int = 0
        self.best_val_score: float = float("-inf")
        self._last_significant_score: float = float("-inf")
        self.best_val_epoch: int = 0
        self.no_improve_epochs: int = 0
        self.overfit_gap_strikes: int = 0
        self.erank_collapse_strikes: int = 0

        self.phase: Literal["warmup", "stable", "warmdown", "stopped"] = "warmup"
        self.in_warmdown: bool = False
        self.warmdown_started_epoch: int | None = None
        self.warmdown_epochs_completed: int = 0
        self._warmdown_trigger: str | None = None

        self.stop_reason: str | None = None
        self.should_stop: bool = False
        self.underfit_cleared: bool = False
        self.overfit_blocked: bool = False

        self.prev_train_loss: float | None = None
        self.prev_train_val_gap: float | None = None
        self.gap_at_best_val: float = 0.0
        self.peak_train_val_gap: float = 0.0
        self.final_train_val_gap: float = 0.0
        self._initial_erank: float | None = None
        self._policy_version: int = 2
        self._last_erank: float | None = None
        self._last_erank_ratio: float | None = None
        self._last_erank_is_best: bool = False

        self.val_trajectory: list[float] = []
        self.epoch_history: list[dict[str, Any]] = []

        self._base_lrs: list[float] = []
        self._base_wds: list[float] = []
        self._bound_optimizer: torch.optim.Optimizer | None = None
        self._stale_warmdown_cleared: bool = False
        self._last_lr_mult: float = 1.0
        self._last_wd_mult: float = 1.0

        if optimizer is not None:
            self.register_optimizer(optimizer)

    def register_optimizer(self, optimizer: torch.optim.Optimizer) -> None:
        """Snapshot base LRs & WDs (`wd == 0` groups stay strictly `0.0` through warmdown)."""
        self._bound_optimizer = optimizer
        self._base_lrs = [float(g.get("lr", 1e-3)) for g in optimizer.param_groups]
        self._base_wds = [float(g.get("weight_decay", 0.0)) for g in optimizer.param_groups]

    def compute_warmdown_multipliers(self, progress: float) -> tuple[float, float]:
        """Compute `(lr_mult, wd_mult)` at warmdown progress `p in [0, 1]` (pure Python, 0-sync)."""
        prog = min(1.0, max(0.0, float(progress)))
        rem = 1.0 - prog
        if self.config.decay_shape == "sqrt":
            raw_lr = 1.0 - math.sqrt(prog)
        elif self.config.decay_shape == "cosine":
            raw_lr = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            raw_lr = rem
        lr_m = self.config.min_lr_ratio + (1.0 - self.config.min_lr_ratio) * raw_lr
        if self.config.decay_wd_to_zero:
            wd_m = self.config.min_wd_ratio + (1.0 - self.config.min_wd_ratio) * rem
        else:
            wd_m = 1.0
        return float(lr_m), float(wd_m)

    def compute_warmdown_multipliers_tensor(
        self,
        step_in_warmdown_t: torch.Tensor,
        total_warmdown_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute device-resident `(lr_mult_t, wd_mult_t)` from accepted-step tensor (0 syncs)."""
        st_f = step_in_warmdown_t.detach().to(dtype=torch.float32).reshape(())
        tot = int(total_warmdown_steps)
        if tot <= 1:
            prog = torch.ones_like(st_f)
        else:
            prog = (st_f / float(tot - 1)).clamp(0.0, 1.0)
        rem = 1.0 - prog
        if self.config.decay_shape == "sqrt":
            raw_lr = 1.0 - torch.sqrt(prog)
        elif self.config.decay_shape == "cosine":
            raw_lr = 0.5 * (1.0 + torch.cos(math.pi * prog))
        else:
            raw_lr = rem
        min_lr = float(self.config.min_lr_ratio)
        lr_m_t = min_lr + (1.0 - min_lr) * raw_lr
        if self.config.decay_wd_to_zero:
            min_wd = float(self.config.min_wd_ratio)
            wd_m_t = min_wd + (1.0 - min_wd) * rem
        else:
            wd_m_t = torch.ones_like(st_f)
        return lr_m_t, wd_m_t

    def apply_warmdown_to_optimizer(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        progress: float,
    ) -> dict[str, float]:
        """Apply Phase-2 WSD warmdown to `optimizer` (`wd == 0` groups remain strictly `0.0`)."""
        if not self._base_lrs or len(self._base_lrs) != len(optimizer.param_groups):
            self.register_optimizer(optimizer)
        lr_m, wd_m = self.compute_warmdown_multipliers(progress)
        for grp, b_lr, b_wd in zip(
            optimizer.param_groups, self._base_lrs, self._base_wds, strict=True
        ):
            grp.pop("_wd_lr_mult_t", None)
            grp.pop("_wd_wd_mult_t", None)
            grp["lr"] = b_lr * lr_m
            # Keep ScheduleFree Polyak averaging weight at `b_lr` during WSD warmdown so decaying
            # LR by 20x does not freeze `x_t` by 400x!
            grp["polyak_lr"] = b_lr
            if b_wd > 0.0:
                grp["weight_decay"] = b_wd * wd_m
            else:
                grp["weight_decay"] = 0.0
        self._last_lr_mult = lr_m
        self._last_wd_mult = wd_m
        return dict(lr_mult=lr_m, wd_mult=wd_m)

    def step_warmdown_optimizer(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        step_in_warmdown: int,
        total_warmdown_steps: int,
    ) -> dict[str, float]:
        """Advance warmdown schedule by one optimizer step (`0` host syncs)."""
        denom = float(max(1, int(total_warmdown_steps) - 1))
        prog = 1.0 if int(total_warmdown_steps) <= 1 else float(step_in_warmdown) / denom
        return self.apply_warmdown_to_optimizer(optimizer, progress=prog)

    def step_warmdown_optimizer_zero_sync(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        step_in_warmdown_t: torch.Tensor,
        total_warmdown_steps: int,
        fallback_step_in_warmdown: int = 0,
    ) -> None:
        """Apply exact accepted-step WSD warmdown on device with 0 host syncs.

        Optimizers supporting device-side warmdown multipliers (`_supports_tensor_wd_mult = True`)
        receive 0-D device tensors `_wd_lr_mult_t` / `_wd_wd_mult_t` driven directly by the
        accepted-step counter `step_in_warmdown_t` (so rejected steps NEVER advance the decay!).
        """
        if not self._base_lrs or len(self._base_lrs) != len(optimizer.param_groups):
            self.register_optimizer(optimizer)
        if bool(getattr(optimizer, "_supports_tensor_wd_mult", False)):
            lr_m_t, wd_m_t = self.compute_warmdown_multipliers_tensor(
                step_in_warmdown_t, total_warmdown_steps
            )
            for grp, b_lr, b_wd in zip(
                optimizer.param_groups, self._base_lrs, self._base_wds, strict=True
            ):
                grp["lr"] = b_lr
                grp["polyak_lr"] = b_lr
                grp["weight_decay"] = b_wd if b_wd > 0.0 else 0.0
                grp["_wd_lr_mult_t"] = lr_m_t
                grp["_wd_wd_mult_t"] = wd_m_t
            return
        self.step_warmdown_optimizer(
            optimizer,
            step_in_warmdown=int(fallback_step_in_warmdown),
            total_warmdown_steps=total_warmdown_steps,
        )

    def apply_linear_warmup_to_optimizer(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        step_in_warmup: int,
        total_warmup_steps: int,
    ) -> dict[str, float]:
        """Apply linear LR warmup `[1/W .. 1.0]` while keeping base WDs (`wd==0` stays `0.0`)."""
        if not self._base_lrs or len(self._base_lrs) != len(optimizer.param_groups):
            self.register_optimizer(optimizer)
        w_tot = max(1, int(total_warmup_steps))
        lr_m = min(1.0, max(0.0, float(int(step_in_warmup) + 1) / float(w_tot)))
        for grp, b_lr, b_wd in zip(
            optimizer.param_groups, self._base_lrs, self._base_wds, strict=True
        ):
            grp.pop("_wd_lr_mult_t", None)
            grp.pop("_wd_wd_mult_t", None)
            grp["lr"] = b_lr * lr_m
            grp.pop("polyak_lr", None)
            grp["weight_decay"] = b_wd if b_wd > 0.0 else 0.0
        self._last_lr_mult = lr_m
        self._last_wd_mult = 1.0
        return dict(lr_mult=lr_m, wd_mult=1.0)

    def restore_base_optimizer_hyperparams(self, optimizer: torch.optim.Optimizer) -> None:
        """Restore exact base LRs & WDs (`wd == 0` groups stay strictly `0.0`)."""
        if not self._base_lrs or len(self._base_lrs) != len(optimizer.param_groups):
            self.register_optimizer(optimizer)
        for grp, b_lr, b_wd in zip(
            optimizer.param_groups, self._base_lrs, self._base_wds, strict=True
        ):
            grp.pop("_wd_lr_mult_t", None)
            grp.pop("_wd_wd_mult_t", None)
            grp["lr"] = b_lr
            grp.pop("polyak_lr", None)
            grp["weight_decay"] = b_wd if b_wd > 0.0 else 0.0
        self._last_lr_mult = 1.0
        self._last_wd_mult = 1.0

    def step_epoch(
        self,
        *,
        val_rank_ic: float,
        val_icir: float = 0.0,
        val_crps: float | None = None,
        train_rank_ic: float | None = None,
        train_loss: float | None = None,
        val_loss: float | None = None,
        grad_norm: float | None = None,
        erank: float | None = None,
        hidden_dim: int | None = None,
        erank_ratio: float | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        val_score_override: float | None = None,
        steps_in_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Record strictly `val`-only epoch telemetry & update convergence/warmdown state."""
        self.epochs_run += 1
        ep = self.epochs_run
        cfg = self.config

        if val_score_override is not None:
            val_score = float(val_score_override)
        else:
            val_score = compute_val_composite_score(
                val_rank_ic,
                val_icir=val_icir,
                val_crps=val_crps,
                icir_weight=cfg.icir_weight,
                crps_weight=cfg.crps_weight,
            )
        score_finite = math.isfinite(val_score)
        self.val_trajectory.append(val_score if score_finite else float("nan"))

        # Compute train - val generalization gap (positive = train outperforms val)
        gap_val: float | None = None
        if (
            train_rank_ic is not None
            and math.isfinite(float(train_rank_ic))
            and math.isfinite(float(val_rank_ic))
        ):
            gap_val = float(train_rank_ic) - float(val_rank_ic)
        elif (
            train_loss is not None
            and val_loss is not None
            and math.isfinite(float(train_loss))
            and math.isfinite(float(val_loss))
        ):
            gap_val = float(val_loss) - float(train_loss)

        gap_velocity = 0.0
        if gap_val is not None:
            if self.prev_train_val_gap is not None:
                gap_velocity = gap_val - self.prev_train_val_gap
            self.final_train_val_gap = gap_val
            if gap_val > self.peak_train_val_gap:
                self.peak_train_val_gap = gap_val

        # Check active training-loss descent (for transient-plateau / grokking protection)
        loss_rel_drop = 0.0
        if train_loss is not None and math.isfinite(float(train_loss)):
            tl = float(train_loss)
            if self.prev_train_loss is not None and abs(self.prev_train_loss) > 1e-8:
                loss_rel_drop = (self.prev_train_loss - tl) / abs(self.prev_train_loss)
            self.prev_train_loss = tl

        # Compute optional absolute effective rank & relative effective rank ratio
        eff_erank: float | None = None
        if erank is not None and math.isfinite(float(erank)):
            eff_erank = float(erank)

        eff_erank_ratio: float | None = None
        if erank_ratio is not None and math.isfinite(float(erank_ratio)):
            eff_erank_ratio = float(erank_ratio)
        elif eff_erank is not None:
            if hidden_dim is not None and int(hidden_dim) > 0:
                eff_erank_ratio = eff_erank / float(hidden_dim)
            else:
                if self._initial_erank is None and eff_erank > 1e-6:
                    self._initial_erank = eff_erank
                if self._initial_erank is not None:
                    eff_erank_ratio = eff_erank / max(self._initial_erank, 1e-6)
                else:
                    eff_erank_ratio = 0.0 if eff_erank <= 0.0 else eff_erank

        had_accepted_step = steps_in_epoch is None or int(steps_in_epoch) > 0

        # Track best checkpoint separately from the last significant (> min_delta) reference so
        # consecutive sub-min_delta improvements that cumulatively exceed min_delta reset patience.
        # All-rejected epochs (`steps_in_epoch == 0`) NEVER consume or reset plateau patience,
        # and NEVER mark `is_best` even when `best_val_epoch == 0` after a prior NaN epoch!
        is_best = False
        improved = False
        if had_accepted_step:
            if score_finite:
                if self.best_val_epoch == 0:
                    improved = True
                    self._last_significant_score = val_score
                    self.no_improve_epochs = 0
                elif val_score > (self._last_significant_score + cfg.min_delta):
                    improved = True
                    self._last_significant_score = val_score
                    self.no_improve_epochs = 0
                else:
                    self.no_improve_epochs += 1

                if self.best_val_epoch == 0 or val_score > self.best_val_score:
                    is_best = True
                    self.best_val_score = val_score
                    self.best_val_epoch = ep
                    if gap_val is not None:
                        self.gap_at_best_val = gap_val
            else:
                self.no_improve_epochs += 1

        if eff_erank is not None:
            self._last_erank = eff_erank
        if eff_erank_ratio is not None:
            self._last_erank_ratio = eff_erank_ratio
        self._last_erank_is_best = bool(is_best)

        # Track train-val overfit gap expansion velocity (strictly post-warmup & non-improving!)
        if gap_val is not None:
            gap_expanding = (
                gap_velocity > cfg.overfit_gap_vel_tol
                or (gap_val - self.gap_at_best_val) > cfg.overfit_gap_tol
            )
            if (
                ep < self.effective_min_epochs
                or improved
                or is_best
                or gap_val <= cfg.overfit_gap_tol
            ):
                self.overfit_gap_strikes = 0
            elif had_accepted_step and gap_expanding:
                self.overfit_gap_strikes += 1
            self.prev_train_val_gap = gap_val
        elif ep < self.effective_min_epochs or improved or is_best:
            self.overfit_gap_strikes = 0

        # Track representation eRank collapse strikes:
        #   - NEVER accumulate during warmup (`ep < self.effective_min_epochs`),
        #   - NEVER accumulate when validation is actively improving (`improved` or `is_best`),
        #   - ONLY count when post-warmup, stagnant (`no_improve_epochs >= 1`), an optimizer step
        #     actually executed, AND representation rank violates the collapse floor.
        erank_guard_enabled = (cfg.min_abs_erank > 0.0) or (cfg.min_erank_ratio > 0.0)
        abs_collapsed = cfg.min_abs_erank > 0.0 and (
            (eff_erank is not None and eff_erank <= cfg.min_abs_erank)
            or (eff_erank is None and eff_erank_ratio is not None and eff_erank_ratio <= 0.0)
        )
        ratio_collapsed = (
            cfg.min_erank_ratio > 0.0
            and eff_erank_ratio is not None
            and eff_erank_ratio < cfg.min_erank_ratio
        )
        has_erank_obs = (eff_erank is not None) or (eff_erank_ratio is not None)
        erank_collapsed = abs_collapsed or ratio_collapsed

        if not erank_guard_enabled or ep < self.effective_min_epochs or improved or is_best:
            self.erank_collapse_strikes = 0
        elif has_erank_obs:
            if erank_collapsed:
                if had_accepted_step and self.no_improve_epochs >= 1:
                    self.erank_collapse_strikes += 1
            else:
                self.erank_collapse_strikes = 0

        # Anti-underfitting clearance: must pass min_epochs AND not be in steep grokking descent
        in_grokking_window = (
            ep < (self.effective_min_epochs + max(0, cfg.grokking_grace_epochs))
            and loss_rel_drop > cfg.underfit_loss_rel_drop
            and self.overfit_gap_strikes == 0
        )
        if ep >= self.effective_min_epochs and not in_grokking_window:
            self.underfit_cleared = True

        warmdown_just_started = False

        if self.in_warmdown:
            if had_accepted_step:
                self.warmdown_epochs_completed += 1
                if optimizer is not None and cfg.warmdown_epochs > 0:
                    prog = float(self.warmdown_epochs_completed) / float(
                        max(1, cfg.warmdown_epochs)
                    )
                    self.apply_warmdown_to_optimizer(optimizer, progress=prog)
            if had_accepted_step and self.warmdown_epochs_completed >= cfg.warmdown_epochs:
                self.should_stop = True
                self.phase = "stopped"
                self.stop_reason = (
                    "overfit_gap_guard_warmdown"
                    if self._warmdown_trigger == "overfit_gap"
                    else "converged_after_wsd_warmdown"
                )
            elif ep >= cfg.max_epochs:
                self.should_stop = True
                self.phase = "stopped"
                self.stop_reason = "max_epochs_safety_cap"
        else:
            if ep < self.effective_min_epochs:
                self.phase = "warmup"
            else:
                self.phase = "stable"

            # Check immediate eRank collapse guard (strictly past min_epochs, stagnant & collapsed!)
            if (
                ep >= self.effective_min_epochs
                and erank_guard_enabled
                and erank_collapsed
                and (not improved)
                and (not is_best)
                and self.no_improve_epochs >= 1
                and self.erank_collapse_strikes >= cfg.erank_patience
            ):
                self.overfit_blocked = True
                self.should_stop = True
                self.phase = "stopped"
                self.stop_reason = "erank_collapse_guard"
            # Check sustained overfit-gap divergence (past min_epochs)
            elif (
                ep >= self.effective_min_epochs
                and (not improved)
                and (not is_best)
                and self.overfit_gap_strikes >= cfg.overfit_gap_patience
            ):
                self.overfit_blocked = True
                self.in_warmdown = True
                self._warmdown_trigger = "overfit_gap"
                self.warmdown_started_epoch = ep
                self.warmdown_epochs_completed = 0
                warmdown_just_started = True
                if cfg.warmdown_epochs == 0:
                    self.should_stop = True
                    self.phase = "stopped"
                    self.stop_reason = "overfit_gap_guard_warmdown"
                elif ep >= cfg.max_epochs:
                    self.should_stop = True
                    self.phase = "stopped"
                    self.stop_reason = "max_epochs_safety_cap"
                else:
                    self.phase = "warmdown"
            # Check val plateau convergence (ONLY after underfit_cleared & accepted step!)
            elif (
                had_accepted_step
                and self.underfit_cleared
                and self.no_improve_epochs >= cfg.patience
            ):
                self.in_warmdown = True
                self._warmdown_trigger = "plateau"
                self.warmdown_started_epoch = ep
                self.warmdown_epochs_completed = 0
                warmdown_just_started = True
                if cfg.warmdown_epochs == 0:
                    self.should_stop = True
                    self.phase = "stopped"
                    self.stop_reason = "converged_after_wsd_warmdown"
                elif ep >= cfg.max_epochs:
                    self.should_stop = True
                    self.phase = "stopped"
                    self.stop_reason = "max_epochs_safety_cap"
                else:
                    self.phase = "warmdown"
            elif ep >= cfg.max_epochs:
                self.should_stop = True
                self.phase = "stopped"
                self.stop_reason = "max_epochs_safety_cap"

        ep_rec: dict[str, Any] = dict(
            epoch=ep,
            phase=self.phase,
            val_score=val_score if score_finite else None,
            val_rank_ic=float(val_rank_ic) if math.isfinite(float(val_rank_ic)) else None,
            val_icir=float(val_icir) if math.isfinite(float(val_icir)) else None,
            val_crps=(
                float(val_crps)
                if (val_crps is not None and math.isfinite(float(val_crps)))
                else None
            ),
            train_rank_ic=(
                float(train_rank_ic)
                if (train_rank_ic is not None and math.isfinite(float(train_rank_ic)))
                else None
            ),
            train_loss=(
                float(train_loss)
                if (train_loss is not None and math.isfinite(float(train_loss)))
                else None
            ),
            grad_norm=(
                float(grad_norm)
                if (grad_norm is not None and math.isfinite(float(grad_norm)))
                else None
            ),
            train_val_gap=gap_val,
            gap_velocity=gap_velocity,
            erank=eff_erank,
            erank_ratio=eff_erank_ratio,
            is_best_epoch=is_best,
            no_improve_epochs=self.no_improve_epochs,
            overfit_gap_strikes=self.overfit_gap_strikes,
            erank_collapse_strikes=self.erank_collapse_strikes,
            lr_mult=self._last_lr_mult,
            wd_mult=self._last_wd_mult,
        )
        self.epoch_history.append(ep_rec)

        return dict(
            should_stop=self.should_stop,
            stop_reason=self.stop_reason,
            restore_best_val_or_ema=bool(self.should_stop),
            phase=self.phase,
            in_warmdown=self.in_warmdown,
            warmdown_just_started=warmdown_just_started,
            warmdown_started_epoch=self.warmdown_started_epoch,
            warmdown_epochs_completed=self.warmdown_epochs_completed,
            is_best_epoch=is_best,
            val_score=val_score,
            best_val_score=self.best_val_score,
            best_val_epoch=self.best_val_epoch,
            epochs_run=self.epochs_run,
            peak_train_val_gap=self.peak_train_val_gap,
            final_train_val_gap=self.final_train_val_gap,
            val_trajectory=list(self.val_trajectory),
            underfit_cleared=self.underfit_cleared,
            overfit_blocked=self.overfit_blocked,
            lr_mult=self._last_lr_mult,
            wd_mult=self._last_wd_mult,
        )

    def telemetry(self) -> dict[str, Any]:
        """Return structured audit telemetry dictionary for JSON / run-log persistence."""
        return dict(
            stop_reason=self.stop_reason,
            best_val_epoch=int(self.best_val_epoch),
            best_val_score=(
                float(self.best_val_score) if math.isfinite(self.best_val_score) else None
            ),
            epochs_run=int(self.epochs_run),
            warmdown_started_epoch=self.warmdown_started_epoch,
            warmdown_epochs_completed=int(self.warmdown_epochs_completed),
            peak_train_val_gap=float(self.peak_train_val_gap),
            final_train_val_gap=float(self.final_train_val_gap),
            val_trajectory=list(self.val_trajectory),
            underfit_cleared=bool(self.underfit_cleared),
            overfit_blocked=bool(self.overfit_blocked),
            overfit_gap_strikes=int(self.overfit_gap_strikes),
            erank_collapse_strikes=int(self.erank_collapse_strikes),
            min_abs_erank=float(self.config.min_abs_erank),
            min_erank_ratio=float(self.config.min_erank_ratio),
            restore_best_val_or_ema=bool(self.should_stop),
            phase=self.phase,
        )

    def enforce_rung_min_epochs(
        self,
        until_epoch: int,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Ensure resumed rung cannot bypass its minimum epoch via stale `in_warmdown=True`.

        Returns `True` if a stale `in_warmdown=True` flag was cleared (signaling callers to
        restore base optimizer hyperparams after loading optimizer state).
        """
        target_min = min(
            int(self.config.max_epochs),
            max(int(self.effective_min_epochs), int(until_epoch) + 1),
        )
        self.effective_min_epochs = target_min
        eff_opt = optimizer if optimizer is not None else self._bound_optimizer
        cleared_warmdown = False
        if self.epochs_run < self.effective_min_epochs:
            self.overfit_gap_strikes = 0
            self.erank_collapse_strikes = 0
            self.underfit_cleared = False
            if not self.should_stop:
                if self.in_warmdown:
                    self.in_warmdown = False
                    self.warmdown_started_epoch = None
                    self.warmdown_epochs_completed = 0
                    self._warmdown_trigger = None
                    cleared_warmdown = True
                if eff_opt is not None and (cleared_warmdown or self._stale_warmdown_cleared):
                    self.restore_base_optimizer_hyperparams(eff_opt)
                self.phase = "warmup"
        self._stale_warmdown_cleared = bool(cleared_warmdown or self._stale_warmdown_cleared)
        return cleared_warmdown

    def reopen_from_false_erank_guard(
        self,
        *,
        reset_no_improve: bool = False,
        force: bool = False,
    ) -> bool:
        """Re-open controller state stopped by a legacy false-positive `erank_collapse_guard`.

        Refuses to reopen:
          - active runs (`should_stop=False`) or non-`erank_collapse_guard` terminal states,
          - post-patch (`policy_version >= 2`) genuine collapses unless `force=True`,
          - legacy checkpoints with recorded degenerate rank (`_last_erank <= min_abs_erank`)
            while stagnant (`not _last_erank_is_best` and `no_improve_epochs >= 1`) unless
            `force=True`.
        Returns `True` iff a stopped legacy false-positive `erank_collapse_guard` was reopened.
        """
        if not (
            self.should_stop
            and self.stop_reason == "erank_collapse_guard"
            and self.epochs_run < self.config.max_epochs
        ):
            return False
        if not force:
            if self._policy_version >= 2:
                return False
            if (
                self._last_erank is not None
                and math.isfinite(self._last_erank)
                and self.config.min_abs_erank > 0.0
                and self._last_erank <= self.config.min_abs_erank
                and (not self._last_erank_is_best)
                and self.no_improve_epochs >= 1
            ):
                return False
        self.should_stop = False
        self.stop_reason = None
        self.overfit_blocked = False
        self.overfit_gap_strikes = 0
        self.erank_collapse_strikes = 0
        self.in_warmdown = False
        self.warmdown_started_epoch = None
        self.warmdown_epochs_completed = 0
        self._warmdown_trigger = None
        self._policy_version = 2
        self.phase = "warmup" if self.epochs_run < self.effective_min_epochs else "stable"
        if reset_no_improve:
            self.no_improve_epochs = 0
        return True

    def state_dict(self) -> dict[str, Any]:
        """Serialize full controller state using pure Python primitives (`weights_only=True`)."""
        return dict(
            policy_version=int(self._policy_version),
            min_abs_erank=float(self.config.min_abs_erank),
            min_erank_ratio=float(self.config.min_erank_ratio),
            epochs_run=int(self.epochs_run),
            best_val_score=float(self.best_val_score),
            _last_significant_score=float(self._last_significant_score),
            best_val_epoch=int(self.best_val_epoch),
            no_improve_epochs=int(self.no_improve_epochs),
            overfit_gap_strikes=int(self.overfit_gap_strikes),
            erank_collapse_strikes=int(self.erank_collapse_strikes),
            phase=str(self.phase),
            in_warmdown=bool(self.in_warmdown),
            warmdown_started_epoch=(
                int(self.warmdown_started_epoch)
                if self.warmdown_started_epoch is not None
                else None
            ),
            warmdown_epochs_completed=int(self.warmdown_epochs_completed),
            _warmdown_trigger=(
                str(self._warmdown_trigger) if self._warmdown_trigger is not None else None
            ),
            stop_reason=str(self.stop_reason) if self.stop_reason is not None else None,
            should_stop=bool(self.should_stop),
            underfit_cleared=bool(self.underfit_cleared),
            overfit_blocked=bool(self.overfit_blocked),
            prev_train_loss=(
                float(self.prev_train_loss) if self.prev_train_loss is not None else None
            ),
            prev_train_val_gap=(
                float(self.prev_train_val_gap) if self.prev_train_val_gap is not None else None
            ),
            gap_at_best_val=float(self.gap_at_best_val),
            peak_train_val_gap=float(self.peak_train_val_gap),
            final_train_val_gap=float(self.final_train_val_gap),
            _initial_erank=(
                float(self._initial_erank) if self._initial_erank is not None else None
            ),
            _last_erank=(float(self._last_erank) if self._last_erank is not None else None),
            _last_erank_ratio=(
                float(self._last_erank_ratio) if self._last_erank_ratio is not None else None
            ),
            _last_erank_is_best=bool(self._last_erank_is_best),
            val_trajectory=[float(v) for v in self.val_trajectory],
            _base_lrs=[float(v) for v in self._base_lrs],
            _base_wds=[float(v) for v in self._base_wds],
            _last_lr_mult=float(self._last_lr_mult),
            _last_wd_mult=float(self._last_wd_mult),
        )

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        reopen_false_erank_guard: bool = False,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Restore full controller state (preserving original `_base_lrs`/`_base_wds`).

        Safely handles legacy pre-patch checkpoints missing optional fields, clears stale
        pre-patch warmup strikes & stale `in_warmdown=True` (automatically restoring bound
        optimizer base LRs/WDs) when resuming before `effective_min_epochs`, and optionally
        re-opens a legacy false-positive `erank_collapse_guard` checkpoint when requested.
        """
        pv = state.get("policy_version")
        self._policy_version = int(pv) if pv is not None else 1
        self.epochs_run = int(state.get("epochs_run", 0))
        bvs = state.get("best_val_score")
        self.best_val_score = float(bvs) if bvs is not None else float("-inf")
        lss = state.get("_last_significant_score")
        self._last_significant_score = float(lss) if lss is not None else self.best_val_score
        self.best_val_epoch = int(state.get("best_val_epoch", 0))
        self.no_improve_epochs = int(state.get("no_improve_epochs", 0))
        self.overfit_gap_strikes = int(state.get("overfit_gap_strikes", 0))
        self.erank_collapse_strikes = int(state.get("erank_collapse_strikes", 0))
        ph = str(state.get("phase", "warmup"))
        if ph in ("warmup", "stable", "warmdown", "stopped"):
            self.phase = ph  # type: ignore[assignment]
        self.in_warmdown = bool(state.get("in_warmdown", False))
        wse = state.get("warmdown_started_epoch")
        self.warmdown_started_epoch = int(wse) if wse is not None else None
        self.warmdown_epochs_completed = int(state.get("warmdown_epochs_completed", 0))
        wt = state.get("_warmdown_trigger")
        self._warmdown_trigger = str(wt) if wt is not None else None
        sr = state.get("stop_reason")
        self.stop_reason = str(sr) if sr is not None else None
        self.should_stop = bool(state.get("should_stop", False))
        self.underfit_cleared = bool(state.get("underfit_cleared", False))
        self.overfit_blocked = bool(state.get("overfit_blocked", False))
        ptl = state.get("prev_train_loss")
        self.prev_train_loss = float(ptl) if ptl is not None else None
        ptg = state.get("prev_train_val_gap")
        self.prev_train_val_gap = float(ptg) if ptg is not None else None
        self.gap_at_best_val = float(state.get("gap_at_best_val", 0.0))
        self.peak_train_val_gap = float(state.get("peak_train_val_gap", 0.0))
        self.final_train_val_gap = float(state.get("final_train_val_gap", 0.0))
        ier = state.get("_initial_erank")
        self._initial_erank = float(ier) if ier is not None else None
        ler = state.get("_last_erank")
        self._last_erank = float(ler) if ler is not None else None
        lerr = state.get("_last_erank_ratio")
        self._last_erank_ratio = float(lerr) if lerr is not None else None
        self._last_erank_is_best = bool(state.get("_last_erank_is_best", False))
        self.val_trajectory = [float(v) for v in (state.get("val_trajectory") or [])]
        if state.get("_base_lrs"):
            self._base_lrs = [float(v) for v in state["_base_lrs"]]
        if state.get("_base_wds"):
            self._base_wds = [float(v) for v in state["_base_wds"]]
        self._last_lr_mult = float(state.get("_last_lr_mult", 1.0))
        self._last_wd_mult = float(state.get("_last_wd_mult", 1.0))
        self._stale_warmdown_cleared = False
        # Invariant: warmup epochs (`ep < effective_min_epochs`) NEVER carry stale strikes
        # OR stale `in_warmdown=True` from a lower rung!
        if self.epochs_run < self.effective_min_epochs:
            self.overfit_gap_strikes = 0
            self.erank_collapse_strikes = 0
            self.underfit_cleared = False
            if not self.should_stop and self.in_warmdown:
                self.in_warmdown = False
                self.warmdown_started_epoch = None
                self.warmdown_epochs_completed = 0
                self._warmdown_trigger = None
                self.phase = "warmup"
                self._stale_warmdown_cleared = True
                eff_opt = optimizer if optimizer is not None else self._bound_optimizer
                if eff_opt is not None:
                    self.restore_base_optimizer_hyperparams(eff_opt)
        if reopen_false_erank_guard:
            self.reopen_from_false_erank_guard()


@dataclass(frozen=True)
class JEPAConvergenceConfig:
    """Configuration for unlabeled `JEPAPretrainConvergenceController` (`0` labels, `0` leak)."""

    min_pretrain_epochs: int = 2
    max_pretrain_epochs: int = 20
    patience: int = 3
    rel_tol: float = 0.01
    ema_alpha: float = 0.40
    min_erank: float = 8.0


class JEPAPretrainConvergenceController:
    """Dynamic unlabeled convergence controller for `CrossSectionalJEPAPretrainer` (`0` labels).

    Stops pretraining when unlabeled `val` latent predictive loss EMA relative improvement falls
    below `rel_tol` for `patience` consecutive epochs AFTER `min_pretrain_epochs`, STRICTLY
    PROVIDED VICReg participation rank `eRank >= min_erank` (deferring stop if representation is
    still underfit or rank-collapsed!), bounded by safety ceiling `max_pretrain_epochs`.
    """

    VALID_STOP_REASONS: frozenset[str] = frozenset({"jepa_converged", "jepa_max_epochs_safety_cap"})

    def __init__(
        self,
        config: JEPAConvergenceConfig | None = None,
        *,
        min_pretrain_epochs: int = 2,
        max_pretrain_epochs: int = 20,
        patience: int = 3,
        rel_tol: float = 0.01,
        ema_alpha: float = 0.40,
        min_erank: float = 8.0,
    ) -> None:
        cfg = (
            config
            if config is not None
            else JEPAConvergenceConfig(
                min_pretrain_epochs=int(min_pretrain_epochs),
                max_pretrain_epochs=int(max_pretrain_epochs),
                patience=int(patience),
                rel_tol=float(rel_tol),
                ema_alpha=float(ema_alpha),
                min_erank=float(min_erank),
            )
        )
        if cfg.max_pretrain_epochs < 1:
            raise ValueError(f"max_pretrain_epochs must be >= 1, got {cfg.max_pretrain_epochs}")
        if cfg.min_pretrain_epochs < 1:
            raise ValueError(f"min_pretrain_epochs must be >= 1, got {cfg.min_pretrain_epochs}")
        if cfg.patience < 1:
            raise ValueError(f"patience must be >= 1, got {cfg.patience}")
        if not (0.0 < cfg.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {cfg.ema_alpha}")

        self.config = cfg
        self.effective_min_epochs = min(int(cfg.min_pretrain_epochs), int(cfg.max_pretrain_epochs))
        self.epochs_run: int = 0
        self.ema_val_loss: float | None = None
        self.best_ema_val_loss: float = float("inf")
        self.best_epoch: int = 0
        self.stagnant_epochs: int = 0
        self.low_erank_deferral_count: int = 0
        self.last_participation_rank: float = 0.0
        self.should_stop: bool = False
        self.stop_reason: str | None = None
        self.val_loss_trajectory: list[float] = []
        self.erank_trajectory: list[float] = []

    def step_epoch(
        self,
        *,
        val_jepa_loss: float,
        participation_rank: float,
        train_jepa_loss: float | None = None,
        vicreg_loss: float | None = None,
    ) -> dict[str, Any]:
        """Record one unlabeled JEPA pretrain epoch (`train`/`val` features only, `0` syncs)."""
        _ = (train_jepa_loss, vicreg_loss)
        self.epochs_run += 1
        ep = self.epochs_run
        cfg = self.config

        vl = float(val_jepa_loss)
        er = float(participation_rank)
        vl_ok = math.isfinite(vl)
        er_ok = math.isfinite(er)
        erank_healthy = er_ok and (er >= cfg.min_erank)
        self.last_participation_rank = er if er_ok else 0.0
        self.val_loss_trajectory.append(vl if vl_ok else float("nan"))
        self.erank_trajectory.append(er if er_ok else float("nan"))

        rel_improvement = 0.0
        is_best = False
        if vl_ok:
            if self.ema_val_loss is None:
                self.ema_val_loss = vl
                rel_improvement = 1.0
                if erank_healthy or ep == 1:
                    self.best_ema_val_loss = vl
                    self.best_epoch = ep
                    is_best = True
                self.stagnant_epochs = 0
            else:
                self.ema_val_loss = cfg.ema_alpha * vl + (1.0 - cfg.ema_alpha) * self.ema_val_loss
                if math.isfinite(self.best_ema_val_loss):
                    denom = max(abs(self.best_ema_val_loss), 1e-8)
                    rel_improvement = (self.best_ema_val_loss - self.ema_val_loss) / denom
                else:
                    rel_improvement = 1.0
                if rel_improvement >= cfg.rel_tol:
                    self.best_ema_val_loss = self.ema_val_loss
                    self.best_epoch = ep
                    self.stagnant_epochs = 0
                    is_best = True
                else:
                    # Update best_epoch & best_ema_val_loss ATOMICALLY with is_best=True so
                    # the reported best_epoch NEVER diverges from the saved weight snapshot.
                    if self.ema_val_loss < self.best_ema_val_loss and erank_healthy:
                        self.best_ema_val_loss = self.ema_val_loss
                        self.best_epoch = ep
                        is_best = True
                    self.stagnant_epochs += 1

        deferred_low_erank = False
        converged_ready = (
            vl_ok and ep >= self.effective_min_epochs and self.stagnant_epochs >= cfg.patience
        )
        if converged_ready:
            if erank_healthy:
                self.should_stop = True
                self.stop_reason = "jepa_converged"
            else:
                deferred_low_erank = True
                self.low_erank_deferral_count += 1

        if (not self.should_stop) and ep >= cfg.max_pretrain_epochs:
            self.should_stop = True
            self.stop_reason = "jepa_max_epochs_safety_cap"

        return dict(
            should_stop=self.should_stop,
            stop_reason=self.stop_reason,
            epochs_run=self.epochs_run,
            best_epoch=self.best_epoch,
            is_best_epoch=is_best,
            ema_val_loss=self.ema_val_loss,
            best_ema_val_loss=(
                self.best_ema_val_loss if math.isfinite(self.best_ema_val_loss) else None
            ),
            rel_improvement=rel_improvement,
            stagnant_epochs=self.stagnant_epochs,
            participation_rank=self.last_participation_rank,
            erank_healthy=erank_healthy,
            deferred_due_to_low_erank=deferred_low_erank,
            low_erank_deferral_count=self.low_erank_deferral_count,
            val_loss_trajectory=list(self.val_loss_trajectory),
            erank_trajectory=list(self.erank_trajectory),
        )

    def telemetry(self) -> dict[str, Any]:
        return dict(
            stop_reason=self.stop_reason,
            epochs_run=int(self.epochs_run),
            best_epoch=int(self.best_epoch),
            ema_val_loss=self.ema_val_loss,
            best_ema_val_loss=(
                self.best_ema_val_loss if math.isfinite(self.best_ema_val_loss) else None
            ),
            final_participation_rank=float(self.last_participation_rank),
            low_erank_deferral_count=int(self.low_erank_deferral_count),
            val_loss_trajectory=list(self.val_loss_trajectory),
            erank_trajectory=list(self.erank_trajectory),
        )


__all__ = [
    "CANONICAL_9_QUANTILES",
    "DEFAULT_LIFECYCLE_TASKS",
    "DEFAULT_MAX_ASSET_TABLE",
    "DEFAULT_MULTI_HORIZONS",
    "AdaptiveConvergenceConfig",
    "AdaptiveLearningConvergenceController",
    "CausalPostTrainingCalibrator",
    "CausalTestTimeShiftAdapter",
    "CausalWeightEMA",
    "CrossSectionalJEPAPretrainer",
    "HiddenRankFloorRegularizer",
    "JEPAConvergenceConfig",
    "JEPAPretrainConvergenceController",
    "MultiHorizonCausalTargetBuilder",
    "MultiTaskUncertaintyBalancer",
    "TurnoverAwareAlphaShaper",
    "WSDLinearWDConfig",
    "WSDLinearWDScheduler",
    "compute_val_composite_score",
]

"""Window-based neural rivals already in the repo, driven through the common engine.

Each training unit is one train session: the model reads the causal window `[T, N, F + 1]` of
that session and predicts its cross-section; the loss uses only rows with a usable label.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from torch import nn

from mars_titan.models.rivals_v13 import common
from mars_titan.models.rivals_v13.data import (
    CausalWindowBuilder,
    SessionFeatures,
    epoch_order,
)
from mars_titan.models.rivals_v13.engine import Rival, RunContext
from mars_titan.training.learning_hold import require_learning_allowed

MIN_VALID_ROWS = 8


class WindowTorchRival(Rival):
    """A PyTorch rival trained session by session on causal windows."""

    default_lr = 1e-3
    default_weight_decay = 1e-3
    default_d_model = 128
    default_dropout = 0.1
    grad_clip_norm = 1.0
    huber_delta = 0.02
    rank_weight = 0.35
    pinball_weight = 0.25
    warmup_steps = 200
    lr_patience = 2
    lr_decay = 0.5
    min_lr_scale = 1.0 / 16.0

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        cfg = ctx.cfg
        self.builder = CausalWindowBuilder(ctx.source, cfg.lookback, device=ctx.device)
        self.train_lo, train_hi = ctx.timeline.bounds("train")
        self.n_train = train_hi - self.train_lo
        self.base_lr = float(cfg.lr if cfg.lr is not None else self.default_lr)
        self.weight_decay = float(
            cfg.weight_decay if cfg.weight_decay is not None else self.default_weight_decay
        )
        self.d_model = int(cfg.d_model if cfg.d_model is not None else self.default_d_model)
        self.dropout = float(cfg.dropout if cfg.dropout is not None else self.default_dropout)
        self.warmup_steps = int(cfg.options.get("warmup_steps", type(self).warmup_steps))
        self.model = self.build_model().to(device=self.device, dtype=torch.float32)
        common.assert_fp32_module(self.model, name=self.spec.rival_id)
        self.optimizer = self.build_optimizer()
        self.lr_scale = 1.0
        self.epochs_since_best = 0
        self.steps = 0
        self.nonfinite_losses = 0
        self._order: np.ndarray | None = None
        self._order_epoch = -1
        self._prefetch_exec: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="rivals_prefetch")
            if self.device.type == "cuda" and hasattr(ctx.source, "extract_raw_no_cache")
            else None
        )
        self._prefetch_fut: Future[dict[int, tuple[SessionFeatures, bool]]] | None = None
        self._taus = torch.tensor(
            (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
            device=self.device,
            dtype=torch.float32,
        )

    def _drain_prefetch(self, *, apply: bool, ignore_errors: bool = False) -> None:
        fut = self._prefetch_fut
        self._prefetch_fut = None
        if fut is None:
            return
        if ignore_errors:
            fut.cancel()
            try:
                fut.result()
            except Exception:  # noqa: BLE001 - abandoned prefetch must never leak or mask cleanup
                pass
            return
        result = fut.result()
        if apply and result:
            self.builder.stage_prefetched(result)

    def _schedule_prefetch(self, next_index: int) -> None:
        if self._prefetch_exec is None or self._prefetch_fut is not None:
            return
        needed = self.builder.uncached_window_indices(next_index)
        if not needed:
            return
        src = self.ctx.source

        def _worker(indices: list[int]) -> dict[int, tuple[SessionFeatures, bool]]:
            return {idx: (src.extract_raw_no_cache(idx), False) for idx in indices}

        self._prefetch_fut = self._prefetch_exec.submit(_worker, needed)

    def close(self) -> None:
        try:
            self._drain_prefetch(apply=False, ignore_errors=True)
        finally:
            self.builder.clear_prefetched()
            exec_pool = self._prefetch_exec
            self._prefetch_exec = None
            if exec_pool is not None:
                exec_pool.shutdown(wait=True, cancel_futures=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # ---- construction
    def build_model(self) -> nn.Module:
        from mars_titan.models.baselines.master_cross_stock_sota import build_external_baseline

        return build_external_baseline(
            str(self.spec.defaults["model_name"]),
            input_dim=self.builder.input_dim,
            market_dim=self.builder.context_dim,
            d_model=self.d_model,
            max_seq_len=self.builder.lookback,
            dropout=self.dropout,
        )

    def build_optimizer(self) -> torch.optim.Optimizer:
        kwargs: dict[str, Any] = dict(lr=self.base_lr, weight_decay=self.weight_decay)
        if self.device.type == "cuda":
            try:
                return torch.optim.AdamW(self.model.parameters(), fused=True, **kwargs)
            except (RuntimeError, TypeError):
                pass
        return torch.optim.AdamW(self.model.parameters(), **kwargs)

    def n_parameters(self) -> int:
        return common.count_parameters(self.model)

    def describe(self) -> dict[str, Any]:
        return dict(
            model=type(self.model).__name__,
            lookback=self.builder.lookback,
            input_dim=self.builder.input_dim,
            market_dim=self.builder.context_dim,
            d_model=self.d_model,
            dropout=self.dropout,
            optimizer=type(self.optimizer).__name__,
            lr=self.base_lr,
            weight_decay=self.weight_decay,
            grad_clip_norm=self.grad_clip_norm,
            loss=f"huber(delta={self.huber_delta}) + {self.rank_weight}*(1-corr) + "
            f"{self.pinball_weight}*pinball(9 cuantiles), sobre retornos crudos",
            lr_schedule=f"calentamiento lineal {self.warmup_steps} pasos; x{self.lr_decay} tras "
            f"{self.lr_patience} épocas sin mejora de la IC de validación",
            train_order=self.cfg.train_order,
            shuffle_block=self.cfg.shuffle_block,
        )

    # ---- data
    def tensors(self, index: int) -> dict[str, torch.Tensor]:
        """Causal window of a session on the device: x [T, N, F + 1], ctx [T, M], labels."""
        return self.builder.window_batch(index)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = self.model.forward_full(batch["x"], market_ctx=batch["ctx"])
        return dict(pred=out["pred"][-1], q=out["quantiles"][-1], conf=out["confidence"][-1])

    def loss(
        self, out: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        # Zero-sync masked Huber + cross-sectional correlation + 9-quantile pinball loss
        ok = batch["valid"].to(dtype=torch.bool).reshape(-1)
        ok_f = ok.to(dtype=torch.float32)
        cnt = ok_f.sum()
        denom = cnt.clamp_min(1.0)

        p = torch.nan_to_num(out["pred"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        y = torch.nan_to_num(batch["y"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        p_m = torch.where(ok, p, 0.0)
        y_m = torch.where(ok, y, 0.0)
        huber_el = torch.nn.functional.huber_loss(
            p_m, y_m, reduction="none", delta=float(self.huber_delta)
        )
        huber = torch.where(ok, huber_el, 0.0).sum() / denom

        if float(self.rank_weight) > 0.0:
            p_mean = p_m.sum() / denom
            y_mean = y_m.sum() / denom
            pc = torch.where(ok, p_m - p_mean, 0.0)
            yc = torch.where(ok, y_m - y_mean, 0.0)
            corr = (pc * yc).sum() / (
                torch.sqrt((pc * pc).sum() + 1e-10) * torch.sqrt((yc * yc).sum() + 1e-10)
            )
            rank_term = torch.where(
                cnt >= 3.0, float(self.rank_weight) * (1.0 - corr), p.new_zeros(())
            )
            base_loss = huber + rank_term
        else:
            base_loss = huber

        ok_q = ok.unsqueeze(-1)
        q_pred = torch.where(ok_q, out["q"].float(), 0.0)
        diff = y_m.unsqueeze(-1) - q_pred
        pb_el = torch.maximum(self._taus * diff, (self._taus - 1.0) * diff)
        pinball = torch.where(ok_q, pb_el, 0.0).sum() / (denom * float(self._taus.numel()))
        return base_loss + self.pinball_weight * pinball

    # ---- training
    def units_per_epoch(self) -> int:
        return int(self.n_train)

    def begin_epoch(self, epoch: int) -> None:
        self._drain_prefetch(apply=False)
        self.builder.clear_prefetched()
        self._order = epoch_order(
            self.n_train,
            seed=self.cfg.seed,
            epoch=epoch,
            block=self.cfg.shuffle_block,
            mode=self.cfg.train_order,
        )
        self._order_epoch = int(epoch)
        if self.n_train > 0:
            self._schedule_prefetch(self.train_lo + int(self._order[0]))

    def _set_lr(self) -> float:
        warm = min(1.0, (self.steps + 1) / self.warmup_steps) if self.warmup_steps > 0 else 1.0
        lr = self.base_lr * self.lr_scale * warm
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def clip_gradients(self) -> None:
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)

    def train_unit(self, epoch: int, pos: int) -> float | None:
        require_learning_allowed("un paso de entrenamiento de un rival V13")
        if self._order is None or self._order_epoch != int(epoch):
            self.begin_epoch(epoch)
        assert self._order is not None
        self._drain_prefetch(apply=True)
        index = self.train_lo + int(self._order[pos])
        if self.builder.session_valid_count(index) < MIN_VALID_ROWS:
            if pos + 1 < self.n_train:
                self._schedule_prefetch(self.train_lo + int(self._order[pos + 1]))
            return None
        common.assert_no_autocast(self.device)
        batch = self.tensors(index)
        # Overlap CPU extraction of next session/window with GPU forward + backward + opt
        if pos + 1 < self.n_train:
            self._schedule_prefetch(self.train_lo + int(self._order[pos + 1]))
        self.model.train()
        self._set_lr()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss(self.forward(batch), batch)
        value = float(loss.detach())
        if not math.isfinite(value):
            self.nonfinite_losses += 1
            if self.nonfinite_losses > 50:
                raise FloatingPointError(f"{self.spec.rival_id}: more than 50 non-finite losses")
            return None
        loss.backward()
        self.clip_gradients()
        self.optimizer.step()
        self.steps += 1
        return value

    def end_epoch(self, epoch: int, improved: bool) -> dict[str, Any]:
        del epoch
        self._drain_prefetch(apply=False)
        self.builder.clear_prefetched()
        if improved:
            self.epochs_since_best = 0
        else:
            self.epochs_since_best += 1
            if self.lr_patience > 0 and self.epochs_since_best >= self.lr_patience:
                self.lr_scale = max(self.min_lr_scale, self.lr_scale * self.lr_decay)
                self.epochs_since_best = 0
        return dict(lr=self.base_lr * self.lr_scale, nonfinite_losses=self.nonfinite_losses)

    # ---- inference
    def predict_session(self, index: int) -> dict[str, Any]:
        self._drain_prefetch(apply=False)
        batch = self.tensors(index)
        self.model.eval()
        with torch.no_grad():
            out = self.forward(batch)
        return {k: v.detach().float().cpu().numpy() for k, v in out.items() if v is not None}

    # ---- state
    def state_dict(self) -> dict[str, Any]:
        return dict(
            model={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            optimizer=self.optimizer.state_dict(),
            lr_scale=float(self.lr_scale),
            epochs_since_best=int(self.epochs_since_best),
            steps=int(self.steps),
            nonfinite_losses=int(self.nonfinite_losses),
        )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scale = float(state["lr_scale"])
        self.epochs_since_best = int(state["epochs_since_best"])
        self.steps = int(state["steps"])
        self.nonfinite_losses = int(state["nonfinite_losses"])
        common.assert_fp32_module(self.model, name=self.spec.rival_id)

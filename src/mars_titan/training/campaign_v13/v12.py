"""Adapters of the V12 line: V12.5 (Sparse MoE + loops), its size ladder, V12.6 and V12.7.

V12.5 and V12.6 take an optional hooks object (V12Hooks) that gives the launcher what it needs
without changing their default path: the model for telemetry, every loss with its components,
an automatic stop for the self-supervised stage, a checkpoint per epoch, clean pauses and resume.
V12.7 is called through whatever its current signature accepts.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import inspect
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from mars_titan.training.campaign_v13.family import (
    CandidateTooSlow,
    ThroughputGuard,
    model_parameter_counts,
    scripts_on_path,
)
from mars_titan.training.campaign_v13.jobs import KIND_V12_5_LADDER, V12_5_SIZE_CONFIGS
from mars_titan.training.campaign_v13.kernel_gate import EXPECTED_BY_KIND
from mars_titan.training.campaign_v13.ladder import (
    LadderConfig,
    LadderResult,
    StretchOutcome,
    run_size_ladder,
)
from mars_titan.training.campaign_v13.oom_guard import (
    OOMExhaustedError,
    free_gpu_memory,
    run_with_oom_guard,
)
from mars_titan.training.campaign_v13.receipts import file_record
from mars_titan.training.campaign_v13.sessions import plan_sessions, worst_case_session
from mars_titan.training.campaign_v13.worker import JobOutcome, JobPaused

if TYPE_CHECKING:
    from mars_titan.training.campaign_v13.worker import JobContext

# Order of the six task losses returned by StrictFP32MultiTaskLosses.forward.
TASK_LOSS_NAMES: tuple[str, ...] = (
    "huber_market",
    "rank_ic",
    "mcc_bce",
    "soft_f1",
    "pinball",
    "student_t_nll",
)


class V12Hooks:
    """Campaign hooks of the V12.5, V12.6, and V12.7 trainers (see their hooks argument)."""

    def __init__(
        self,
        ctx: JobContext,
        *,
        candidate: str,
        ckpt_dir: Path,
        until_epoch: int | None,
        val_sessions: Any,
        meta: dict[str, Any],
        d_model: int,
    ) -> None:
        self.ctx = ctx
        self.candidate = str(candidate)
        self.until_epoch = until_epoch
        self.val_sessions = val_sessions
        self.meta = dict(meta)
        self.d_model = int(d_model)
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.last_path = self.ckpt_dir / "last_checkpoint.pt"
        self.pretrain_path = self.ckpt_dir / "pretrain_done.pt"
        self.rid = ""
        self.params: dict[str, Any] = {}
        self.diag: dict[str, Any] = {}
        self.forced_reason: str | None = None
        self.resumed_from_epoch = 0
        self.last_epoch = 0
        self.best_val_ic = float("-inf")
        self.best_val_score = float("-inf")
        self.best_epoch = 0
        self.epoch_seconds: list[float] = []
        self.pretrain_epochs = 0
        self.jepa: dict[str, Any] = {}
        self.jepa_reused = False
        self.kernels_verified = False
        self.t0 = time.perf_counter()
        self.t_pre0: float | None = None
        self.t_pre1: float | None = None
        self.t_train0: float | None = None
        self.t_epoch_last: float | None = None
        self._jepa_ctrl: Any = None
        self._jepa_best_sd: dict[str, torch.Tensor] | None = None
        self._last_saved: dict[str, Any] | None = None
        self._last_checked = False

    # ---- saved state
    def _load_last(self) -> dict[str, Any] | None:
        if not self._last_checked:
            self._last_checked = True
            if self.last_path.is_file():
                with contextlib.suppress(Exception):
                    saved = torch.load(self.last_path, map_location="cpu", weights_only=True)
                    if saved.get("meta") == self.meta:
                        self._last_saved = saved
        return self._last_saved

    def _save(self, path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    # ---- hooks called by the trainers
    def on_model(self, model: torch.nn.Module, *, rid: str, diag: dict[str, Any]) -> None:
        self.rid = str(rid)
        self.diag = {k: v for k, v in dict(diag).items() if isinstance(v, int | float | str)}
        self.params = model_parameter_counts(model)
        self.ctx.steps.attach_model(model, candidate=self.candidate)
        self.ctx.set_phase("build", candidate=self.candidate)

    def skip_pretrain(self, model: torch.nn.Module) -> bool:
        """True when the self-supervised stage is already done (its weights are restored)."""
        saved = self._load_last()
        if saved is not None:
            self.jepa = dict(saved.get("jepa") or {})
            self.jepa_reused = True
            return True  # the epoch checkpoint already contains the pre-trained weights
        if self.pretrain_path.is_file():
            with contextlib.suppress(Exception):
                from mars_titan.models.mmarrs.pareto_v12_sota import load_state_dict_inplace_cpu

                snap = torch.load(self.pretrain_path, map_location="cpu", weights_only=True)
                if snap.get("meta") == self.meta:
                    load_state_dict_inplace_cpu(
                        model, snap["model_state"], allow_missing_pre_cal=True
                    )
                    self.jepa = dict(snap.get("telemetry") or {})
                    self.jepa_reused = True
                    return True
        reason = self.ctx.stop_reason()
        if reason is not None and reason != "job_soft_cap":
            raise JobPaused(reason)
        from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
            JEPAConvergenceConfig,
            JEPAPretrainConvergenceController,
        )

        ctx = self.ctx
        self._jepa_ctrl = JEPAPretrainConvergenceController(
            JEPAConvergenceConfig(
                min_pretrain_epochs=max(1, int(ctx.knob("v12_jepa_min_epochs"))),
                max_pretrain_epochs=max(1, int(ctx.knob("v12_jepa_max_epochs"))),
                patience=max(1, int(ctx.knob("v12_jepa_patience"))),
                rel_tol=0.01,
                ema_alpha=0.45,
                min_erank=min(8.0, max(2.0, 0.15 * float(self.d_model))),
            )
        )
        self.t_pre0 = time.perf_counter()
        ctx.set_phase("pretrain", candidate=self.candidate)
        return False

    def on_loss(self, phase: str, total: torch.Tensor, components: Any) -> None:
        parts: dict[str, Any] = {}
        for key, value in dict(components).items():
            if key == "total_loss":
                continue
            if key == "task_losses" and isinstance(value, torch.Tensor) and value.ndim == 1:
                named = zip(TASK_LOSS_NAMES, value.unbind(0), strict=False)
                parts.update({f"task/{name}": item for name, item in named})
            else:
                parts[str(key)] = value
        self.ctx.steps.observe_loss(total, parts)

    def _jepa_validation(self, pretrainer: Any, model: Any) -> tuple[float, float]:
        """Unlabelled latent-prediction loss and participation rank on recent validation data."""
        import inspect

        from run_dgx_500m_1b_all_sessions_fp32 import _extract_session_x
        from run_v12_pareto_arena_and_gpu_train_fp32 import _extract_macro

        from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
            HiddenRankFloorRegularizer,
        )

        device = self.ctx.device
        probe = HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0).to(device)
        was_training = bool(pretrainer.training)
        pretrainer.eval()
        losses: list[torch.Tensor] = []
        ranks: list[torch.Tensor] = []
        sessions = self.val_sessions[-64:] if len(self.val_sessions) > 64 else self.val_sessions
        # Fixed deterministic seed across pretrain epochs eliminates mask variance in early stopping
        val_seed = int(self.meta.get("seed", 42)) + 70001
        val_gen = torch.Generator(device=device).manual_seed(val_seed)
        accepts_gen = "generator" in inspect.signature(pretrainer.forward_pretrain_step).parameters
        with torch.no_grad():
            for sess in sessions:
                x = _extract_session_x(sess, device)
                if int(x.shape[0]) < 8:
                    continue
                if accepts_gen:
                    out = pretrainer.forward_pretrain_step(
                        x, macro=_extract_macro(sess, device), generator=val_gen
                    )
                else:
                    out = pretrainer.forward_pretrain_step(x, macro=_extract_macro(sess, device))
                val_obj = out.get("total_loss", out["mc_jepa_loss"])
                losses.append(val_obj.detach().float())
                ranks.append(
                    probe(model.encode_trunk(x), rank_only=True)["participation_rank"]
                    .detach()
                    .float()
                )
        pretrainer.train(was_training)
        if not losses:
            return float("nan"), float("inf")
        return float(torch.stack(losses).mean()), float(torch.stack(ranks).mean())

    def on_pretrain_epoch(self, epoch: int, mean_loss: float, pretrainer: Any, model: Any) -> bool:
        ctx = self.ctx
        self.pretrain_epochs = int(epoch)
        val_loss, rank = self._jepa_validation(pretrainer, model)
        # Never fall back to training loss when validation is non-finite; update snapshot
        # strictly atomically with finite validation `is_best_epoch`.
        result = self._jepa_ctrl.step_epoch(
            val_jepa_loss=val_loss, participation_rank=rank, train_jepa_loss=float(mean_loss)
        )
        if math.isfinite(val_loss) and result["is_best_epoch"]:
            self._jepa_best_sd = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        ctx.epoch_record(
            candidate=self.candidate,
            stage="pretrain",
            epoch=int(epoch),
            train_jepa_loss=float(mean_loss),
            val_jepa_loss=val_loss,
            participation_rank=rank,
            stagnant_epochs=result["stagnant_epochs"],
            natural_stop=bool(result["should_stop"]),
            stop_reason_trainer=result["stop_reason"],
        )
        if result["should_stop"]:
            return True
        elapsed = time.perf_counter() - (self.t_pre0 or time.perf_counter())
        reason = ctx.stop_reason(next_unit_s=elapsed / float(max(1, epoch)))
        if reason is not None and reason != "job_soft_cap":
            raise JobPaused(reason)  # a half-done self-supervised stage is not kept
        return False

    def on_pretrain_end(self, model: torch.nn.Module, losses: list[float]) -> None:
        self.t_pre1 = time.perf_counter()
        if self._jepa_best_sd is not None:
            from mars_titan.models.mmarrs.pareto_v12_sota import load_state_dict_inplace_cpu

            load_state_dict_inplace_cpu(model, self._jepa_best_sd, allow_missing_pre_cal=True)
            self._jepa_best_sd = None
        ctrl = self._jepa_ctrl.telemetry() if self._jepa_ctrl is not None else {}
        self.jepa = dict(
            pretrain_epochs_run=int(self.pretrain_epochs),
            jepa_stop_reason=ctrl.get("stop_reason") or "max_epochs",
            jepa_best_epoch=ctrl.get("best_epoch"),
            jepa_final_erank=ctrl.get("final_participation_rank"),
            train_losses=[float(v) for v in losses],
        )
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        self._save(self.pretrain_path, dict(meta=self.meta, telemetry=self.jepa, model_state=state))
        self.ctx.add_phase_seconds("pretrain", self.t_pre1 - (self.t_pre0 or self.t_pre1))

    def on_train_start(self, model: Any, optimizer: Any, famo: Any) -> dict[str, Any] | None:
        from mars_titan.models.mmarrs.pareto_v12_sota import (
            _PRE_CAL_PARAM_NAMES,
            load_state_dict_inplace_cpu,
        )

        self.t_train0 = time.perf_counter()
        self.ctx.set_phase("train", candidate=self.candidate)
        saved = self._load_last()
        if saved is None:
            return None
        # Fail-closed CPU in-place restore: permits missing optional detached PRE calibration
        # scalars (`g_cal`/`a_cal_raw`/`b_cal`) ONLY for authentic legacy `7b4902a9` checkpoints.
        load_state_dict_inplace_cpu(model, saved["model_state"], allow_missing_pre_cal=True)
        opt_state = saved["optimizer_state"]
        saved_groups = opt_state.get("param_groups") if isinstance(opt_state, dict) else None
        cal_param_ids = {
            id(mp)
            for mn, mp in model.named_parameters()
            if mn.rsplit(".", 1)[-1] in _PRE_CAL_PARAM_NAMES
        }
        non_cal_named = [
            (mn, mp)
            for mn, mp in model.named_parameters()
            if mp.requires_grad and id(mp) not in cal_param_ids
        ]
        if (
            isinstance(saved_groups, list)
            and len(saved_groups) + 1 == len(optimizer.param_groups)
            and all(id(p) in cal_param_ids for p in optimizer.param_groups[-1]["params"])
            and all(
                len(saved_groups[i]["params"]) == len(optimizer.param_groups[i]["params"])
                for i in range(len(saved_groups))
            )
        ):
            # Legacy pre-V14 checkpoint lacks the appended detached calibration param group.
            cal_grp = optimizer.param_groups[-1]
            n_prev = sum(len(g["params"]) for g in saved_groups)
            cal_ids = list(range(n_prev, n_prev + len(cal_grp["params"])))
            patched_groups = [
                *saved_groups,
                {
                    **{k: v for k, v in cal_grp.items() if k != "params"},
                    "params": cal_ids,
                },
            ]
            optimizer.load_state_dict({"state": opt_state["state"], "param_groups": patched_groups})
        elif (
            isinstance(saved_groups, list)
            and len(saved_groups) == 1
            and len(optimizer.param_groups) > 1
            and len(saved_groups[0]["params"]) == len(non_cal_named)
        ):
            # Authentic legacy `7b4902a9` single-group optimizer (e.g. V12.7 PARETO_APEX)
            # remapped into split V14 groups (decay / 1D no-decay / detached pre_cal).
            legacy_id_of_param = {
                id(mp): saved_groups[0]["params"][idx] for idx, (_, mp) in enumerate(non_cal_named)
            }
            live_non_cal_seen: set[int] = set()
            valid_layout = True
            for grp in optimizer.param_groups:
                for p in grp["params"]:
                    pid = id(p)
                    if pid in legacy_id_of_param:
                        if pid in live_non_cal_seen:
                            valid_layout = False
                            break
                        live_non_cal_seen.add(pid)
                    elif pid not in cal_param_ids:
                        valid_layout = False
                        break
                if not valid_layout:
                    break
            if not valid_layout or len(live_non_cal_seen) != len(non_cal_named):
                raise ValueError(
                    "Legacy 1->K optimizer param-group remapping failed layout validation."
                )
            saved_state_map = opt_state.get("state") or {}
            remapped_state: dict[int, Any] = {}
            remapped_groups: list[dict[str, Any]] = []
            next_id = 0
            for grp in optimizer.param_groups:
                g_ids: list[int] = []
                for p in grp["params"]:
                    pid = id(p)
                    if pid in legacy_id_of_param:
                        old_id = legacy_id_of_param[pid]
                        if old_id in saved_state_map:
                            remapped_state[next_id] = saved_state_map[old_id]
                    g_ids.append(next_id)
                    next_id += 1
                remapped_groups.append(
                    {**{k: v for k, v in grp.items() if k != "params"}, "params": g_ids}
                )
            optimizer.load_state_dict({"state": remapped_state, "param_groups": remapped_groups})
        else:
            optimizer.load_state_dict(opt_state)
        fam = saved["famo"]
        with torch.no_grad():
            famo.xi.copy_(fam["xi"].to(famo.xi.device))
            famo.min_losses.copy_(fam["min_losses"].to(famo.min_losses.device))
        famo.opt.load_state_dict(fam["opt"])
        prev = fam.get("prev_ema_log")
        famo.prev_ema_log = prev.to(famo.xi.device) if isinstance(prev, torch.Tensor) else None
        self.resumed_from_epoch = int(saved["epoch"])
        self.last_epoch = int(saved["epoch"])
        self.best_val_ic = float(saved["best_val_ic"])
        self.best_val_score = float(saved.get("best_val_score", saved["best_val_ic"]))
        self.best_epoch = int(saved["best_epoch"])
        return dict(
            next_epoch=int(saved["epoch"]) + 1,
            best_val_ic=float(saved["best_val_ic"]),
            best_val_score=float(self.best_val_score),
            best_epoch=int(saved["best_epoch"]),
            no_improve=int(saved["no_improve"]),
            conv_ctrl_state=saved.get("conv_ctrl_state"),
            weight_ema_state=saved.get("weight_ema_state"),
            extra_state=saved.get("extra_state"),
        )

    def persist_resumed_state(
        self,
        *,
        epoch: int,
        best_val_ic: float,
        best_epoch: int,
        no_improve: int,
        model: Any,
        optimizer: Any,
        famo: Any,
        best_val_score: float | None = None,
        conv_ctrl_state: dict[str, Any] | None = None,
        weight_ema_state: dict[str, Any] | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        """Persist updated resume metadata (legacy rescore/invalidation) without a fake epoch."""
        self.last_epoch = int(epoch)
        self.best_val_ic = float(best_val_ic)
        eff_best_score = float(best_val_ic if best_val_score is None else best_val_score)
        self.best_val_score = eff_best_score
        self.best_epoch = int(best_epoch)
        prev = famo.prev_ema_log
        payload: dict[str, Any] = dict(
            meta=self.meta,
            epoch=int(epoch),
            best_val_ic=float(best_val_ic),
            best_val_score=eff_best_score,
            best_epoch=int(best_epoch),
            no_improve=int(no_improve),
            jepa=self.jepa,
            model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            optimizer_state=optimizer.state_dict(),
            famo=dict(
                xi=famo.xi.detach().cpu(),
                min_losses=famo.min_losses.detach().cpu(),
                opt=famo.opt.state_dict(),
                prev_ema_log=prev.detach().cpu() if isinstance(prev, torch.Tensor) else None,
            ),
        )
        if conv_ctrl_state is not None:
            payload["conv_ctrl_state"] = conv_ctrl_state
        if weight_ema_state is not None:
            payload["weight_ema_state"] = weight_ema_state
        if extra_state is not None:
            payload["extra_state"] = extra_state
        self._save(self.last_path, payload)
        self._last_saved = payload
        self._last_checked = True

    def on_epoch_end(
        self,
        *,
        epoch: int,
        val_ic: float,
        best_val_ic: float,
        best_epoch: int,
        no_improve: int,
        converged: bool,
        model: Any,
        optimizer: Any,
        famo: Any,
        val_score: float | None = None,
        best_val_score: float | None = None,
        train_loss: float | None = None,
        grad_norm: float | None = None,
        erank: float | None = None,
        val_crps: float | None = None,
        lr_mult: float | None = None,
        conv_ctrl_state: dict[str, Any] | None = None,
        weight_ema_state: dict[str, Any] | None = None,
        extra_state: dict[str, Any] | None = None,
        epoch_extra: dict[str, Any] | None = None,
    ) -> bool:
        ctx = self.ctx
        now = time.perf_counter()
        last = self.t_epoch_last or self.t_train0 or self.t0
        epoch_s = now - last
        self.t_epoch_last = now
        self.epoch_seconds.append(epoch_s)
        ctx.note_epoch_seconds(epoch_s)
        self.last_epoch = int(epoch)
        self.best_val_ic = float(best_val_ic)
        eff_val_score = float(val_ic if val_score is None else val_score)
        eff_best_score = float(best_val_ic if best_val_score is None else best_val_score)
        self.best_val_score = eff_best_score
        self.best_epoch = int(best_epoch)
        prev = famo.prev_ema_log
        payload: dict[str, Any] = dict(
            meta=self.meta,
            epoch=int(epoch),
            best_val_ic=float(best_val_ic),
            best_val_score=eff_best_score,
            best_epoch=int(best_epoch),
            no_improve=int(no_improve),
            jepa=self.jepa,
            model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            optimizer_state=optimizer.state_dict(),
            famo=dict(
                xi=famo.xi.detach().cpu(),
                min_losses=famo.min_losses.detach().cpu(),
                opt=famo.opt.state_dict(),
                prev_ema_log=prev.detach().cpu() if isinstance(prev, torch.Tensor) else None,
            ),
        )
        if conv_ctrl_state is not None:
            payload["conv_ctrl_state"] = conv_ctrl_state
        if weight_ema_state is not None:
            payload["weight_ema_state"] = weight_ema_state
        if extra_state is not None:
            payload["extra_state"] = extra_state
        self._save(self.last_path, payload)
        ex_ep = dict(epoch_extra or {})
        eff_train_loss = ex_ep.get("train_loss") if train_loss is None else train_loss
        eff_grad_norm = ex_ep.get("grad_norm") if grad_norm is None else grad_norm
        eff_erank = ex_ep.get("erank") if erank is None else erank
        eff_val_crps = ex_ep.get("val_crps") if val_crps is None else val_crps
        eff_lr_mult = ex_ep.get("lr_mult", 1.0) if lr_mult is None else lr_mult
        ep_kwargs: dict[str, Any] = dict(
            candidate=self.candidate,
            stage="train",
            epoch=int(epoch),
            epoch_seconds=epoch_s,
            train_loss=float(eff_train_loss) if eff_train_loss is not None else None,
            grad_norm=float(eff_grad_norm) if eff_grad_norm is not None else None,
            erank=float(eff_erank) if eff_erank is not None else None,
            val_crps=float(eff_val_crps) if eff_val_crps is not None else None,
            lr_mult=float(eff_lr_mult) if eff_lr_mult is not None else 1.0,
            val_rank_ic=float(val_ic),
            val_score=eff_val_score,
            best_val_score=eff_best_score,
            best_val_epoch=int(best_epoch),
            no_improve_epochs=int(no_improve),
            optimizer_steps=ctx.steps.steps_in_phase("train"),
            natural_stop=bool(converged),
        )
        if ex_ep:
            for k, v in ex_ep.items():
                if k not in ep_kwargs:
                    ep_kwargs[k] = v
        ctx.epoch_record(**ep_kwargs)
        if not self.kernels_verified:
            self.kernels_verified = True
            ctx.kernels.verify()
        if converged:
            return False
        if self.until_epoch is not None and int(epoch) >= int(self.until_epoch):
            self.forced_reason = "ladder_rung"
            return True
        reason = ctx.stop_reason(next_unit_s=max(self.epoch_seconds[-2:]) * 1.15)
        if reason is not None:
            self.forced_reason = reason
            return True
        return False

    # ---- summary for the adapter
    def status(self) -> str:
        if self.forced_reason is None:
            return "finished"
        return "paused" if self.forced_reason == "ladder_rung" else "interrupted"

    def train_seconds(self) -> float:
        if self.t_train0 is None:
            return 0.0
        return max(0.0, (self.t_epoch_last or self.t_train0) - self.t_train0)


def _config_class() -> Any:
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import CompletePScalingLawConfig

    return CompletePScalingLawConfig


class V12Runner:
    """Runs V12.5 candidates (one size or the scale ladder) and builds the receipt."""

    def __init__(self, ctx: JobContext, splits: Any, fingerprint: dict[str, Any]) -> None:
        scripts_on_path()
        self.ctx = ctx
        self.job = ctx.job
        self.fingerprint = fingerprint
        self.n_train = len(splits["train"])
        target = str(getattr(ctx.bw_profile, "target", "cpu"))
        self.trainer_splits, self.data_plan = plan_sessions(
            splits,
            device_type=ctx.device.type,
            hardware_target=target,
            vram_budget_gb=ctx.vram_budget_gb(),
            host_list_max_gb=ctx.host_list_budget_gb(),
            prefetch_depth=int(ctx.knob("prefetch_depth")),
            allow_gpu_preload=False,  # these trainers read one session at a time
            workers=int(ctx.cfg.workers),
            on_load_ms=getattr(ctx.steps, "record_data_load", None),
        )
        self.sample_session = worst_case_session(splits)
        self.n_assets = int(self.sample_session["target_returns"].shape[0])
        self.attempt_sessions = 0
        custom = dict(self.job.params.get("size_configs") or {})
        self.size_configs: dict[str, dict[str, Any]] = {**V12_5_SIZE_CONFIGS, **custom}

    def config(self, size: str, grad_ckpt: bool) -> Any:
        params = self.job.params
        if size not in self.size_configs:
            raise ValueError(f"unknown V12.5 size {size!r}; known: {sorted(self.size_configs)}")
        kwargs = dict(self.size_configs[size])
        kwargs.setdefault("use_symplectic_loop", bool(params.get("symplectic", True)))
        kwargs.setdefault("use_fisher_shrinkage", bool(params.get("fisher", True)))
        if int(kwargs.get("n_loops", 1)) > 3:
            raise ValueError(f"size {size!r} uses {kwargs['n_loops']} loops; the limit is 3")
        if grad_ckpt:
            kwargs["use_grad_ckpt"] = True
        return _config_class()(**kwargs)

    def _inputs(self, session: Any, device: torch.device) -> tuple[torch.Tensor, Any]:
        from run_dgx_500m_1b_all_sessions_fp32 import _extract_session_x
        from run_v12_pareto_arena_and_gpu_train_fp32 import _extract_macro

        return _extract_session_x(session, device), _extract_macro(session, device)

    def memory_note(self, size: str) -> dict[str, Any]:
        """Why a size was dropped by the trial step: exact parameter count and FP32 byte budget.

        FactoredCautiousAdamWFP32 keeps a full first-moment buffer, so weights, gradients and
        optimizer state need 12 bytes per parameter before any activation is stored.
        """
        from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
            MarsTitanScalableMoELoopNet,
        )

        x, macro = self._inputs(self.sample_session, torch.device("cpu"))
        d_macro = int(macro.shape[-1]) if macro is not None else 0
        with torch.device("meta"):
            net = MarsTitanScalableMoELoopNet(
                d_in=int(x.shape[-1]), d_macro=d_macro, cfg=self.config(size, True)
            )
        total, active = net.count_total_and_active_params()
        gib = 1024.0**3
        budget = self.ctx.vram_budget_gb()
        return dict(
            fits=False,
            reason="does not fit in the GPU budget with this optimizer at strict FP32",
            params_total_millions=total / 1e6,
            params_active_millions=active / 1e6,
            weights_gib=total * 4.0 / gib,
            gradients_gib=total * 4.0 / gib,
            optimizer_first_moment_gib=total * 4.0 / gib,
            weights_gradients_optimizer_gib=total * 12.0 / gib,
            gpu_budget_gib=budget,
            oom_events=[e for e in self.ctx.oom_events if e.get("size") == str(size)],
        )

    def probe(self, size: str, grad_ckpt: bool) -> dict[str, Any]:
        """One real optimizer step of this size on a full session: memory, time, kernels."""
        from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
            FactoredCautiousAdamWFP32,
            MarsTitanScalableMoELoopNet,
        )

        ctx, device = self.ctx, self.ctx.device
        cuda = device.type == "cuda"
        cfg = self.config(size, grad_ckpt)
        free_gpu_memory()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        x, macro = self._inputs(self.sample_session, device)
        d_macro = int(macro.shape[-1]) if macro is not None else 0
        net = MarsTitanScalableMoELoopNet(d_in=int(x.shape[-1]), d_macro=d_macro, cfg=cfg)
        try:
            net = net.to(device=device, dtype=torch.float32)
            counts = model_parameter_counts(net)
            opt = FactoredCautiousAdamWFP32(net.parameters(), lr=1e-4, weight_decay=1e-3)
            net.train()
            step_s = 0.0
            for _ in range(2):
                start = time.perf_counter()
                out = net(x, macro=macro)
                loss = (out["y_hat"] ** 2).mean() + 0.01 * out["gib_loss"]
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.synchronize(device)
                step_s = time.perf_counter() - start
            mb = 1024.0**2
            peak_alloc = torch.cuda.max_memory_allocated(device) / mb if cuda else 0.0
            peak_reserved = torch.cuda.max_memory_reserved(device) / mb if cuda else 0.0
        finally:
            del net
            free_gpu_memory()
        budget = ctx.vram_budget_gb()
        headroom = float(ctx.knob("probe_headroom"))
        if budget is not None and peak_reserved / 1024.0 > headroom * budget:
            raise torch.cuda.OutOfMemoryError(
                f"CUDA out of memory (probe): one step reserved {peak_reserved / 1024.0:.1f} GiB, "
                f"more than {headroom:.0%} of the {budget:.1f} GiB worker budget"
            )
        called = [n for n, c in ctx.kernels.monitor.counts().items() if c["calls"] > 0]
        expected = sorted(set(called) | set(EXPECTED_BY_KIND.get(self.job.kind, ())))
        gate = ctx.kernels.gate(
            n=self.n_assets,
            d=int(cfg.d_model),
            expected=expected,
            bench_iters=int(ctx.knob("kernel_bench_iters")),
        )
        return dict(
            size=size,
            grad_ckpt=bool(grad_ckpt),
            params_millions=counts,
            step_seconds=step_s,
            projected_epoch_hours=step_s * self.n_train / 3600.0,
            peak_alloc_mb=peak_alloc,
            peak_reserved_mb=peak_reserved,
            kernels_called=called,
            kernel_gate_ok=bool(gate["ok"]),
        )

    def segment(self, size: str, until_epoch: int | None, grad_ckpt: bool, guard: bool) -> dict:
        v125 = importlib.import_module("run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32")
        ctx, job = self.ctx, self.job
        cfg = self.config(size, grad_ckpt)
        identity = {k: v for k, v in dataclasses.asdict(cfg).items() if k != "use_grad_ckpt"}
        meta = dict(
            job_id=job.job_id,
            size=size,
            seed=int(job.seed),
            data_sha256=str(self.fingerprint.get("sha256")),
            n_train=self.n_train,
            cfg=identity,
        )
        hooks = V12Hooks(
            ctx,
            candidate=size,
            ckpt_dir=ctx.paths.checkpoints_dir / job.job_id / size,
            until_epoch=until_epoch,
            val_sessions=self.trainer_splits["val"],
            meta=meta,
            d_model=int(cfg.d_model),
        )
        mcjepa = int(ctx.knob("v12_jepa_max_epochs")) if job.params.get("mcjepa") else 0
        steps_before = ctx.steps.steps_in_phase("train")
        slow_guard: Any = contextlib.nullcontext()
        if guard:
            slow_guard = ThroughputGuard(
                ctx,
                n_train=self.n_train,
                limit_s=float(ctx.knob("ladder_max_stretch_hours")) * 3600.0,
                stretch_epochs=int(ctx.knob("ladder_stretch_epochs")),
            )
        # TFM Parity Boundary:
        # - Single-size V12.5 triad keeps all V14 upgrades OFF by default (100% parity Jobs #1-#4).
        # - V12_5_SCALE_LADDER enables ONLY use_adaptive_wsd=True + uniform CPU-SWA across all rungs
        #   through 4B (pure scaling-law isolation, zero GPU EMA discrepancy across sizes).
        is_ladder = job.kind == KIND_V12_5_LADDER
        use_adaptive_wsd = bool(job.params.get("use_adaptive_wsd", is_ladder))
        pre_scale_align = bool(job.params.get("pre_scale_align", False))
        pre_proper_prob_head = bool(job.params.get("pre_proper_prob_head", False))
        vol_equivariant_tail = bool(job.params.get("vol_equivariant_tail", False))
        gpu_ema_max_params = int(
            job.params.get("gpu_ema_max_params", 0 if is_ladder else 250_000_000)
        )
        with slow_guard:
            pre_npz, rec = v125._train_one_v12_5(
                tag=f"{job.model_id}__{size}",
                market=job.market,
                dataset_arm=job.arm,
                cfg=cfg,
                mcjepa_epochs=mcjepa,
                min_epochs=int(ctx.knob("v12_min_epochs")),
                max_epochs=int(ctx.knob("max_epochs_safety")),
                patience=int(ctx.knob("v12_patience")),
                pool_sessions=int(ctx.knob("v12_pool_sessions")),
                splits=self.trainer_splits,
                out_dir=ctx.paths.node_dir,
                device=ctx.device,
                seed=int(job.seed),
                hooks=hooks,
                use_adaptive_wsd=use_adaptive_wsd,
                warmdown_epochs=int(ctx.knob("warmdown_epochs")),
                overfit_gap_patience=int(ctx.knob("overfit_gap_patience")),
                pre_scale_align=pre_scale_align,
                pre_proper_prob_head=pre_proper_prob_head,
                vol_equivariant_tail=vol_equivariant_tail,
                gpu_ema_max_params=gpu_ema_max_params,
            )
        end = time.perf_counter()
        if ctx.sampler is not None:
            ctx.sampler.note_peaks()
        train_s = hooks.train_seconds()
        ctx.add_phase_seconds("train", train_s)
        ctx.add_phase_seconds("posttrain", max(0.0, end - (hooks.t_epoch_last or end)))
        epochs_now = len(hooks.epoch_seconds)
        sessions = epochs_now * self.n_train
        self.attempt_sessions += sessions
        rec_sel_score = rec.get("selected_val_score", rec.get("best_val_score"))
        if rec_sel_score is not None and math.isfinite(float(rec_sel_score)):
            best = float(rec_sel_score)
        else:
            best = (
                hooks.best_val_score if math.isfinite(hooks.best_val_score) else hooks.best_val_ic
            )
        return dict(
            status=hooks.status(),
            stop_reason=hooks.forced_reason,
            trainer_stop_reason=str(rec.get("stop_reason", "")),
            val_score=best if math.isfinite(best) else None,
            epochs_run=int(rec.get("epochs_ran", hooks.last_epoch)),
            best_val_epoch=int(rec.get("best_val_epoch", hooks.best_epoch)),
            resumed_from_epoch=int(hooks.resumed_from_epoch),
            pretrain_epochs_run=int(hooks.jepa.get("pretrain_epochs_run", 0) or 0),
            jepa=dict(hooks.jepa),
            jepa_reused_from_snapshot=bool(hooks.jepa_reused),
            record_id=str(rec.get("record_id", hooks.rid)),
            npz_path=str(rec.get("pre_npz_path", pre_npz)),
            post_npz_path=rec.get("post_npz_path"),
            best_checkpoint=rec.get("ckpt_path"),
            config_path=rec.get("config_path"),
            last_checkpoint=str(hooks.last_path),
            params_millions=dict(hooks.params),
            trainer_diag=dict(hooks.diag),
            grad_ckpt=bool(cfg.use_grad_ckpt),
            metrics_pre=rec.get("pretrain_metrics"),
            metrics_post=rec.get("posttrain_metrics"),
            posttrain_alignment=rec.get("posttrain_cfg"),
            config=dataclasses.asdict(cfg),
            v14_pre_upgrades=rec.get("v14_pre_upgrades"),
            convergence_telemetry=rec.get("convergence_telemetry"),
            segment=dict(
                epochs=epochs_now,
                train_seconds=train_s,
                optimizer_steps=ctx.steps.steps_in_phase("train") - steps_before,
                sessions=sessions,
                epoch_seconds=[round(s, 3) for s in hooks.epoch_seconds],
            ),
        )

    def _save_candidate(self, key: str, summary: dict[str, Any]) -> None:
        candidates = dict(self.ctx.state.get("candidates") or {})
        candidates[key] = summary
        self.ctx.save_state(candidates=candidates)

    def stretch(self, size: str, until_epoch: int | None) -> StretchOutcome:
        ctx = self.ctx
        key = str(size)
        prev = dict((ctx.state.get("candidates") or {}).get(key) or {})
        done_epochs = int(prev.get("epochs_run", 0) or 0)
        has_npz = bool(prev.get("npz_path")) and Path(str(prev.get("npz_path"))).is_file()
        score = prev.get("val_score")
        prev_score = float(score) if score is not None else float("-inf")
        if prev.get("status") == "finished" and has_npz:
            from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024

            assert_npz_strictly_pre_2024(str(prev["npz_path"]))
            post_p = prev.get("post_npz_path")
            if post_p is not None and str(post_p).strip():
                if not Path(str(post_p)).is_file():
                    raise RuntimeError(
                        f"missing declared post_npz_path for V12.5 candidate {key!r}: {post_p}"
                    )
                assert_npz_strictly_pre_2024(str(post_p))
            return StretchOutcome("finished", prev_score, done_epochs, detail=prev)
        if until_epoch is not None and has_npz and done_epochs >= int(until_epoch):
            from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024

            assert_npz_strictly_pre_2024(str(prev["npz_path"]))
            post_p = prev.get("post_npz_path")
            if post_p is not None and str(post_p).strip():
                if not Path(str(post_p)).is_file():
                    raise RuntimeError(
                        f"missing declared post_npz_path for V12.5 candidate {key!r}: {post_p}"
                    )
                assert_npz_strictly_pre_2024(str(post_p))
            return StretchOutcome("paused", prev_score, done_epochs, detail=prev)
        first_time = done_epochs == 0
        probes: list[dict[str, Any]] = []

        def probe(name: str, grad_ckpt: bool) -> None:
            if first_time:
                with ctx.phase("probe", candidate=key):
                    probes.append(self.probe(name, grad_ckpt))

        def run(name: str, grad_ckpt: bool) -> dict[str, Any]:
            # Put the kernels of this size in force (also for a size resumed without probe).
            ctx.kernels.gate(
                n=self.n_assets,
                d=int(self.config(name, grad_ckpt).d_model),
                expected=list(prev.get("kernels_called") or EXPECTED_BY_KIND[self.job.kind]),
                bench_iters=int(ctx.knob("kernel_bench_iters")),
            )
            return self.segment(
                name, until_epoch, grad_ckpt, until_epoch is not None and first_time
            )

        base = bool(self.size_configs[key].get("use_grad_ckpt", False))
        try:
            guarded = run_with_oom_guard(
                run,
                sizes=[key],
                grad_ckpt_initial=bool(prev.get("grad_ckpt", base)),
                probe_fn=probe,
                on_event=ctx.oom_event,
            )
        except OOMExhaustedError:
            summary = dict(prev, status="oom", size=key, probes=probes, fit=self.memory_note(key))
            self._save_candidate(key, summary)
            ctx.event("size_does_not_fit", candidate=key, **summary["fit"])
            return StretchOutcome("oom", float("-inf"), done_epochs, detail=summary)
        except CandidateTooSlow as slow:
            too_slow = dict(
                phase=slow.phase,
                projected_epoch_hours=slow.projected_epoch_s / 3600.0,
                limit_hours=slow.limit_s / 3600.0,
            )
            summary = dict(prev, status="too_slow", size=key, probes=probes, too_slow=too_slow)
            self._save_candidate(key, summary)
            ctx.event("candidate_too_slow", candidate=key, **too_slow)
            free_gpu_memory()
            return StretchOutcome("too_slow", float("-inf"), done_epochs, detail=summary)
        result = dict(guarded.result)
        segment = result.pop("segment")
        totals = dict(prev.get("totals") or {})
        for name in ("train_seconds", "optimizer_steps", "sessions"):
            totals[name] = float(totals.get(name, 0.0)) + float(segment[name])
        summary = dict(prev)
        summary.update(result)
        summary.update(
            size=key,
            totals=totals,
            probes=(prev.get("probes") or []) + probes,
            segments=(prev.get("segments") or []) + [segment],
        )
        if probes:
            summary["kernels_called"] = list(probes[-1]["kernels_called"])
        if summary.get("val_score") is None and score is not None:
            summary["val_score"] = score
        self._save_candidate(key, summary)
        value = summary.get("val_score")
        return StretchOutcome(
            str(summary["status"]),
            float(value) if value is not None else float("-inf"),
            int(summary["epochs_run"]),
            detail=dict(summary, stop_reason=result.get("stop_reason")),
        )

    def finish(self, sizes: list[str], ladder: LadderResult) -> JobOutcome:
        ctx = self.ctx
        candidates = ctx.state.get("candidates") or {}
        keep = (
            "status",
            "val_score",
            "epochs_run",
            "best_val_epoch",
            "trainer_stop_reason",
            "stop_reason",
            "grad_ckpt",
            "params_millions",
            "totals",
            "probes",
            "too_slow",
            "npz_path",
            "record_id",
            "jepa",
            "config",
            "resumed_from_epoch",
            "pretrain_epochs_run",
            "jepa_reused_from_snapshot",
            "fit",
            "v14_pre_upgrades",
            "convergence_telemetry",
        )
        receipt: dict[str, Any] = dict(
            trainer="run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32._train_one_v12_5",
            data_fingerprint=self.fingerprint,
            data_plan=self.data_plan,
            sizing=dict(source="job_sizes", candidates=sizes),
            ladder=dict(
                config=dict(
                    stretch_epochs=int(ctx.knob("ladder_stretch_epochs")),
                    keep=list(ctx.knob("ladder_keep")),
                    max_stretch_hours=float(ctx.knob("ladder_max_stretch_hours")),
                ),
                rungs=ladder.rungs,
                losers=ladder.losers,
                status=ladder.status,
            ),
            candidates={k: {f: v.get(f) for f in keep} for k, v in candidates.items()},
            train_sessions_seen=int(self.attempt_sessions),
        )
        usable = {
            k: v
            for k, v in candidates.items()
            if v.get("npz_path")
            and Path(str(v["npz_path"])).is_file()
            and v.get("val_score") is not None
        }
        key: str | None = None
        stop_reason = ""
        converged = False
        if ladder.status == "finished":
            key = str(ladder.winner)
            stop_reason = str(candidates[key].get("trainer_stop_reason") or "patience")
            converged = True
        elif ladder.status == "paused":
            reason = str(ladder.stop_reason)
            if reason == "job_soft_cap" and usable:
                key = max(usable, key=lambda k: float(usable[k]["val_score"]))
                stop_reason = reason
            else:
                state: dict[str, Any] = {}
                current = [str(ladder.winner)] if ladder.winner is not None else list(usable)
                for cand in current:
                    value = candidates.get(cand) or {}
                    if (
                        value.get("last_checkpoint")
                        and Path(str(value["last_checkpoint"])).is_file()
                    ):
                        receipt["checkpoint"] = file_record(value["last_checkpoint"])
                        receipt["epochs_run"] = int(value.get("epochs_run", 0))
                        state.update(
                            checkpoint=str(value["last_checkpoint"]),
                            epochs_run=int(value.get("epochs_run", 0)),
                        )
                        break
                return JobOutcome("paused", receipt=receipt, state=state, stop_reason=reason)
        else:
            if ladder.losers and all(v == "oom" for v in ladder.losers.values()):
                raise OOMExhaustedError(list(ctx.oom_events))
            raise RuntimeError(f"no V12.5 size could be trained: {ladder.losers}")
        summary = dict(candidates[key])
        from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024

        if not summary.get("npz_path") or not Path(str(summary["npz_path"])).is_file():
            raise RuntimeError(f"missing winner NPZ for V12.5 candidate {key!r}")
        assert_npz_strictly_pre_2024(str(summary["npz_path"]))
        post_npz_p = summary.get("post_npz_path")
        if post_npz_p is not None and str(post_npz_p).strip():
            if not Path(str(post_npz_p)).is_file():
                raise RuntimeError(
                    f"missing declared post_npz_path for V12.5 candidate {key!r}: {post_npz_p}"
                )
            assert_npz_strictly_pre_2024(str(post_npz_p))
        totals = dict(summary.get("totals") or {})
        steps = float(totals.get("optimizer_steps", 0.0))
        train_s = float(totals.get("train_seconds", 0.0))
        receipt.update(
            size=key,
            gradient_checkpointing=bool(summary.get("grad_ckpt")),
            params_millions=summary.get("params_millions"),
            epochs_run=int(summary["epochs_run"]),
            pretrain_epochs_run=int(summary.get("pretrain_epochs_run", 0)),
            best_val_epoch=int(summary.get("best_val_epoch", 0)),
            best_val_score=summary.get("val_score"),
            stop_reason_trainer=summary.get("trainer_stop_reason"),
            converged=converged,
            jepa=summary.get("jepa"),
            record_id=summary.get("record_id"),
            model_config=summary.get("config"),
            config_file=file_record(summary.get("config_path"))
            if summary.get("config_path")
            else None,
            checkpoint=file_record(summary.get("best_checkpoint")),
            last_checkpoint=file_record(summary.get("last_checkpoint")),
            npz=dict(
                pre=file_record(summary.get("npz_path")),
                post=file_record(summary.get("post_npz_path")),
            ),
            metrics_pre=summary.get("metrics_pre"),
            metrics_post=summary.get("metrics_post"),
            posttrain_alignment=summary.get("posttrain_alignment"),
            winner_ms_per_step=(1000.0 * train_s / steps) if steps else None,
            winner_sessions_per_s=(float(totals.get("sessions", 0.0)) / train_s)
            if train_s
            else None,
            winner_totals=totals,
            v14_pre_upgrades=summary.get("v14_pre_upgrades"),
            convergence_telemetry=summary.get("convergence_telemetry"),
        )
        state = dict(
            chosen_size=key,
            epochs_run=int(summary["epochs_run"]),
            checkpoint=str(summary.get("best_checkpoint")),
        )
        return JobOutcome("done", receipt=receipt, state=state, stop_reason=stop_reason)


def _run_v12_5(ctx: JobContext, sizes: list[str]) -> JobOutcome:
    splits, fingerprint = ctx.load_splits()
    runner = V12Runner(ctx, splits, fingerprint)
    config = LadderConfig(
        stretch_epochs=int(ctx.knob("ladder_stretch_epochs")),
        keep=tuple(int(k) for k in ctx.knob("ladder_keep")),
    )
    ladder = run_size_ladder(
        sizes,
        run_stretch=runner.stretch,
        config=config,
        should_stop=ctx.stop_reason,
        state=ctx.state.get("ladder"),
        on_state=lambda st: ctx.save_state(ladder=st),
    )
    return runner.finish(sizes, ladder)


def run_v12_5_job(ctx: JobContext) -> JobOutcome:
    """One V12.5 configuration: pre-train (when asked), train to the stop, post-train."""
    return _run_v12_5(ctx, [str(ctx.job.params.get("size", "S_17M"))])


def run_v12_5_ladder_job(ctx: JobContext) -> JobOutcome:
    """V12.5 scale ladder: equal stretches per size, the best continue, the winner finishes."""
    return _run_v12_5(ctx, [str(s) for s in ctx.job.params["sizes"]])


def _v12_receipt(ctx: JobContext, rec: dict[str, Any], hooks: V12Hooks | None) -> dict[str, Any]:
    node = ctx.paths.node_dir
    rid = str(rec.get("record_id", ""))
    pre = rec.get("pre_npz_path") or node / "npz" / ctx.job.market / f"{rid}.npz"
    post = (
        rec.get("post_npz_path") or node / "npz" / ctx.job.market / f"{rid}__posttrain_aligned.npz"
    )
    best = rec.get("ckpt_path") or node / "checkpoints" / f"{rid}.best.pt"
    cfg_p = Path(rec.get("config_path") or node / "checkpoints" / f"{rid}.config.json")
    model_cfg = rec.get("config") or rec.get("model_config")
    out: dict[str, Any] = dict(
        record_id=rid,
        checkpoint=file_record(best),
        config_file=file_record(cfg_p) if cfg_p.is_file() else None,
        npz=dict(pre=file_record(pre), post=file_record(post)),
        metrics_pre=rec.get("pretrain_metrics"),
        metrics_post=rec.get("posttrain_metrics"),
        best_val_epoch=rec.get("best_val_epoch", hooks.best_epoch if hooks else None),
        best_val_score=rec.get("best_val_score", rec.get("val_rank_ic", rec.get("best_val_ic"))),
        stop_reason_trainer=rec.get("stop_reason"),
        trainer_record={k: v for k, v in rec.items() if isinstance(v, int | float | str | bool)},
    )
    if isinstance(model_cfg, dict):
        out["model_config"] = dict(model_cfg)
    if isinstance(rec.get("v14_pre_upgrades"), dict):
        out["v14_pre_upgrades"] = dict(rec["v14_pre_upgrades"])
    if isinstance(rec.get("convergence_telemetry"), dict):
        out["convergence_telemetry"] = dict(rec["convergence_telemetry"])
    return out


def run_v12_6_job(ctx: JobContext) -> JobOutcome:
    """V12.6 orthogonal dual-path net at its reference size (or the size given in the job)."""
    scripts_on_path()
    v126 = importlib.import_module("run_v12_6_dualpath_gpu_cn_us_crypto_fp32")
    job = ctx.job
    splits, fingerprint = ctx.load_splits()
    target = str(getattr(ctx.bw_profile, "target", "cpu"))
    trainer_splits, data_plan = plan_sessions(
        splits,
        device_type=ctx.device.type,
        hardware_target=target,
        vram_budget_gb=ctx.vram_budget_gb(),
        host_list_max_gb=ctx.host_list_budget_gb(),
        prefetch_depth=int(ctx.knob("prefetch_depth")),
        allow_gpu_preload=False,
        workers=int(ctx.cfg.workers),
        on_load_ms=getattr(ctx.steps, "record_data_load", None),
    )
    custom = job.params.get("cfg")
    cfg = _config_class()(**custom) if custom else None
    d_model = int(cfg.d_model) if cfg is not None else 256
    n_train = len(splits["train"])
    n_assets = int(worst_case_session(splits)["target_returns"].shape[0])
    ctx.kernels.gate(
        n=n_assets,
        d=d_model,
        expected=EXPECTED_BY_KIND[job.kind],
        bench_iters=int(ctx.knob("kernel_bench_iters")),
    )
    meta = dict(
        job_id=job.job_id,
        seed=int(job.seed),
        data_sha256=str(fingerprint.get("sha256")),
        n_train=n_train,
        cfg=dataclasses.asdict(cfg) if cfg is not None else "reference_d256",
    )
    hooks = V12Hooks(
        ctx,
        candidate=f"D{d_model}",
        ckpt_dir=ctx.paths.checkpoints_dir / job.job_id,
        until_epoch=None,
        val_sessions=trainer_splits["val"],
        meta=meta,
        d_model=d_model,
    )
    reason = ctx.stop_reason(next_unit_s=ctx.epoch_prior())
    if reason is not None and reason != "job_soft_cap":
        raise JobPaused(reason)

    def run(_size: str, _grad_ckpt: bool) -> dict[str, Any]:
        return v126._train_one_dualpath(
            market=job.market,
            dataset_arm=job.arm,
            phase2_dir=Path(ctx.cfg.data_root),
            out_dir=ctx.paths.node_dir,
            device=ctx.device,
            seed=int(job.seed),
            max_epochs=int(ctx.knob("v12_6_max_epochs")),
            pool_sessions=int(ctx.knob("v12_pool_sessions")),
            splits=trainer_splits,
            cfg=cfg,
            min_epochs=int(ctx.knob("v12_min_epochs")),
            patience=int(ctx.knob("v12_patience")),
            hooks=hooks,
            use_adaptive_wsd=bool(job.params.get("use_adaptive_wsd", True)),
            warmdown_epochs=int(ctx.knob("warmdown_epochs")),
            overfit_gap_patience=int(ctx.knob("overfit_gap_patience")),
            vol_equivariant_tail=bool(job.params.get("vol_equivariant_tail", True)),
            pre_scale_align=bool(job.params.get("pre_scale_align", True)),
            pre_proper_prob_head=bool(job.params.get("pre_proper_prob_head", True)),
            pre_churn_weight=float(job.params.get("pre_churn_weight", 0.025)),
        )

    guarded = run_with_oom_guard(
        run,
        sizes=[f"D{d_model}"],
        grad_ckpt_initial=True,  # this trainer has no checkpointing switch: one attempt per size
        on_event=ctx.oom_event,
    )
    rec = dict(guarded.result)
    ctx.add_phase_seconds("train", hooks.train_seconds())
    sessions = len(hooks.epoch_seconds) * n_train
    receipt = dict(
        trainer="run_v12_6_dualpath_gpu_cn_us_crypto_fp32._train_one_dualpath",
        data_fingerprint=fingerprint,
        data_plan=data_plan,
        size=f"D{d_model}",
        params_millions=dict(hooks.params),
        epochs_run=int(hooks.last_epoch),
        resumed_from_epoch=int(hooks.resumed_from_epoch),
        pretrain_epochs_run=0,
        converged=hooks.forced_reason is None,
        train_sessions_seen=sessions,
        last_checkpoint=file_record(hooks.last_path),
    )
    receipt.update(_v12_receipt(ctx, rec, hooks))
    state = dict(epochs_run=int(hooks.last_epoch), checkpoint=str(hooks.last_path))
    forced = hooks.forced_reason
    if forced is not None and forced != "job_soft_cap":
        return JobOutcome("paused", receipt=receipt, state=state, stop_reason=forced)
    stop = forced or str(rec.get("stop_reason") or "patience")
    return JobOutcome("done", receipt=receipt, state=state, stop_reason=stop)


def run_v12_7_job(ctx: JobContext) -> JobOutcome:
    """V12.7 decision-focused trainer, called with whatever its signature accepts today."""
    scripts_on_path()
    v127 = importlib.import_module("run_v12_7_dfl_sharpe_symplectic_gpu_fp32")
    job = ctx.job
    splits, fingerprint = ctx.load_splits()
    target = str(getattr(ctx.bw_profile, "target", "cpu"))
    trainer_splits, data_plan = plan_sessions(
        splits,
        device_type=ctx.device.type,
        hardware_target=target,
        vram_budget_gb=ctx.vram_budget_gb(),
        host_list_max_gb=ctx.host_list_budget_gb(),
        prefetch_depth=int(ctx.knob("prefetch_depth")),
        allow_gpu_preload=False,
        workers=int(ctx.cfg.workers),
        on_load_ms=getattr(ctx.steps, "record_data_load", None),
    )
    fn = v127._train_dfl_model
    accepted = inspect.signature(fn).parameters
    n_train = len(splits["train"])
    n_assets = int(worst_case_session(splits)["target_returns"].shape[0])
    ctx.kernels.gate(
        n=n_assets,
        d=384,
        expected=EXPECTED_BY_KIND[job.kind],
        bench_iters=int(ctx.knob("kernel_bench_iters")),
    )
    reason = ctx.stop_reason(next_unit_s=ctx.epoch_prior())
    if reason is not None and reason != "job_soft_cap":
        raise JobPaused(reason)
    hooks: V12Hooks | None = None
    arch_name = str(job.params.get("arch", "PARETO_APEX"))
    window_sessions = int(ctx.knob("v12_7_window_sessions"))
    if "hooks" in accepted:
        hooks = V12Hooks(
            ctx,
            candidate=arch_name,
            ckpt_dir=ctx.paths.checkpoints_dir / job.job_id,
            until_epoch=None,
            val_sessions=trainer_splits["val"],
            meta=dict(
                job_id=job.job_id,
                arch=arch_name,
                seed=int(job.seed),
                data_sha256=str(fingerprint.get("sha256")),
                n_train=n_train,
                window_sessions=window_sessions,
            ),
            d_model=384,
        )
    # The trainer receives the sessions this campaign already loaded, verified and fingerprinted.
    if "splits" not in accepted:
        raise RuntimeError(
            "run_v12_7_dfl_sharpe_symplectic_gpu_fp32._train_dfl_model no longer accepts "
            "'splits': the campaign adapter needs it to hand over the verified sessions"
        )
    uncapped = "patience" in accepted  # max_epochs <= 0 lets the trainer's patience decide
    cap = ctx.knob("v12_7_max_epochs")
    max_epochs = int(cap) if cap is not None else (0 if uncapped else 40)
    dataset = str(ctx.knob("arm_datasets").get(job.arm, job.arm))
    wanted: dict[str, Any] = dict(
        arch=arch_name,
        market=job.market,
        dataset_arm=dataset,
        phase2_dir=Path(ctx.cfg.data_root),
        out_dir=ctx.paths.node_dir,
        device=ctx.device,
        window_sessions=window_sessions,
        max_epochs=max_epochs,
        min_epochs=int(ctx.knob("v12_7_min_epochs")),
        patience=int(ctx.knob("v12_7_patience")),
        seed=int(job.seed),
        splits=trainer_splits,
        hooks=hooks,
        use_adaptive_wsd=bool(job.params.get("use_adaptive_wsd", True)),
        warmdown_epochs=int(ctx.knob("warmdown_epochs")),
        overfit_gap_patience=int(ctx.knob("overfit_gap_patience")),
        vol_equivariant_tail=bool(job.params.get("vol_equivariant_tail", True)),
        pre_scale_align=bool(job.params.get("pre_scale_align", True)),
        pre_proper_prob_head=bool(job.params.get("pre_proper_prob_head", True)),
        dfl_warmup_epochs=int(job.params.get("dfl_warmup_epochs", 2)),
    )
    kwargs = {k: v for k, v in wanted.items() if k in accepted}
    if hooks is None:
        ctx.set_phase("train", candidate=arch_name)
    start = time.perf_counter()
    guarded = run_with_oom_guard(
        lambda _size, _gc: fn(**kwargs),
        sizes=[arch_name],
        grad_ckpt_initial=True,
        on_event=ctx.oom_event,
    )
    rec = dict(guarded.result)
    train_s = hooks.train_seconds() if hooks is not None else (time.perf_counter() - start)
    ctx.add_phase_seconds("train", train_s)
    if hooks is None or not hooks.kernels_verified:
        ctx.kernels.verify()
    steps = ctx.steps.steps_in_phase("train")
    window = max(1, int(window_sessions))
    per_epoch = max(1, math.ceil(n_train / window))
    epochs = rec.get("epochs_ran", rec.get("epochs_run", hooks.last_epoch if hooks else None))
    params_m = (
        dict(hooks.params)
        if hooks is not None and hooks.params
        else dict(total=rec.get("params_m"), trainable=rec.get("params_m"), active=None)
    )
    receipt = dict(
        trainer="run_v12_7_dfl_sharpe_symplectic_gpu_fp32._train_dfl_model",
        trainer_arguments=sorted(kwargs),
        sessions_given_by="splits argument",
        data_fingerprint=fingerprint,
        data_plan=data_plan,
        size=arch_name,
        params_millions=params_m,
        epochs_run=int(epochs) if epochs is not None else None,
        resumed_from_epoch=int(hooks.resumed_from_epoch) if hooks is not None else 0,
        epochs_run_estimated_from_steps=round(steps / per_epoch, 2),
        pretrain_epochs_run=0,
        converged=(hooks.forced_reason is None) if hooks is not None else True,
        train_sessions_seen=(
            len(hooks.epoch_seconds) * n_train if hooks is not None else int(steps * window)
        ),
        last_checkpoint=file_record(hooks.last_path) if hooks is not None else None,
    )
    receipt.update(_v12_receipt(ctx, rec, hooks))
    state: dict[str, Any] = dict(epochs_run=receipt["epochs_run"])
    if hooks is not None:
        state["checkpoint"] = str(hooks.last_path)
    forced = hooks.forced_reason if hooks is not None else None
    if forced is not None and forced != "job_soft_cap":
        return JobOutcome("paused", receipt=receipt, state=state, stop_reason=forced)
    stop = forced or str(rec.get("stop_reason") or "trainer_patience_or_max_epochs")
    return JobOutcome("done", receipt=receipt, state=state, stop_reason=stop)

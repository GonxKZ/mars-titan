"""Adapter of the five-family trainer (train_and_certify_5families_fp32.run_super_champion_trial).

The trainer is reused untouched. Four of its module-level names are wrapped while a segment runs
so the launcher can attach telemetry, time the phases, skip a pre-training that is already
saved, pause at an epoch boundary and avoid a full pass over lazy sessions for the seal check:

  build_super_champion_model            -> model captured for telemetry and parameter counts
  _run_causal_jepa_pretraining          -> timed; its result is saved and reused on a resume
  AdaptiveLearningConvergenceController -> subclass that can request a clean stop after an epoch
  _assert_pre2024_and_fm8               -> answered from the days already verified at load time

A stop requested this way leaves the trainer's own last_checkpoint.pt in place, and the next call
with the same arguments resumes from it.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from mars_titan.training.campaign_v13.jobs import ARM_CONTINUOUS
from mars_titan.training.campaign_v13.ladder import (
    LadderConfig,
    LadderResult,
    StretchOutcome,
    propose_width_candidates,
    run_size_ladder,
)
from mars_titan.training.campaign_v13.oom_guard import (
    OOMExhaustedError,
    free_gpu_memory,
    run_with_oom_guard,
)
from mars_titan.training.campaign_v13.receipts import (
    REPO_ROOT,
    file_record,
    is_trusted_lazy_session_store,
    verify_npz_pre2024,
)
from mars_titan.training.campaign_v13.sessions import plan_sessions, worst_case_session
from mars_titan.training.campaign_v13.worker import JobOutcome, JobPaused

if TYPE_CHECKING:
    from mars_titan.training.campaign_v13.worker import JobContext

REGIMES: dict[str, str] = {"CN": "CN_2013", "US": "US_2013", "CRYPTO": "CRYPTO_2017"}


def _resolve_cumulative_n_trials(ctx: JobContext, job: Any) -> int:
    """Count cumulative unique market trials in the campaign for honest Deflated Sharpe Ratio."""
    explicit = job.params.get("n_trials_dsr")
    if explicit is not None:
        return max(1, int(explicit))
    mkt = str(job.market).upper()
    seen: set[str] = {str(job.job_id)}
    with contextlib.suppress(Exception):
        for q_job in ctx.queue.jobs():
            if str(q_job.market).upper() != mkt:
                continue
            st = ctx.queue.state(q_job.job_id)
            status = str(st.get("status") or "")
            if status in ("done", "running", "paused") or q_job.job_id == job.job_id:
                seen.add(str(q_job.job_id))
    with contextlib.suppress(Exception):
        receipts_path = ctx.paths.receipts_path
        if receipts_path.is_file():
            for line in receipts_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if str(rec.get("market", "")).upper() == mkt and rec.get("job_id"):
                    seen.add(str(rec["job_id"]))
    return max(1, len(seen))


WRAPPED_NAMES: tuple[str, ...] = (
    "build_super_champion_model",
    "_run_causal_jepa_pretraining",
    "AdaptiveLearningConvergenceController",
    "_assert_pre2024_and_fm8",
)
RELAY_REASONS_KEEP_JOB = ("job_soft_cap",)


class CandidateTooSlow(Exception):  # noqa: N818 - a measured decision, not an error
    """A ladder candidate whose projected stretch does not fit the per-candidate time limit."""

    def __init__(self, phase: str, projected_epoch_s: float, limit_s: float) -> None:
        super().__init__(
            f"{phase}: projected {projected_epoch_s / 3600.0:.2f} h per epoch exceeds the "
            f"{limit_s / 3600.0:.2f} h stretch limit"
        )
        self.phase = phase
        self.projected_epoch_s = float(projected_epoch_s)
        self.limit_s = float(limit_s)


def scripts_on_path() -> None:
    for folder in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def model_parameter_counts(model: torch.nn.Module) -> dict[str, Any]:
    """Total, trainable and active parameters (active = sparse-routing aware when available)."""
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    active, source = trainable, "trainable (the model has no sparse-activity counter)"
    counter = getattr(model, "count_total_and_active_params", None)
    if callable(counter):
        with contextlib.suppress(Exception):
            active = int(counter()[1])
            source = "count_total_and_active_params"
    return dict(
        total=total / 1e6, trainable=trainable / 1e6, active=active / 1e6, active_source=source
    )


class ThroughputGuard:
    """Stops a ladder candidate early when its measured pace cannot fit the stretch limit.

    It runs as an optimizer pre-step hook, so nothing is modified when it fires. Progress is
    counted in optimizer steps during pre-training (one per session) and in model forward
    passes during training; the projection needs min_seconds of real work before it is trusted.
    """

    def __init__(
        self,
        ctx: JobContext,
        *,
        n_train: int,
        limit_s: float,
        stretch_epochs: int,
        min_seconds: float = 90.0,
        min_units: int = 24,
    ) -> None:
        self.ctx = ctx
        self.n_train = max(1, int(n_train))
        self.limit_s = float(limit_s)
        self.stretch_epochs = max(1, int(stretch_epochs))
        self.min_seconds = float(min_seconds)
        self.min_units = int(min_units)
        self._phase: str | None = None
        self._t0 = 0.0
        self._units0 = 0
        self._handle: Any = None

    def _units(self, phase: str) -> int:
        if phase == "pretrain":
            return self.ctx.steps.steps_in_phase("pretrain")
        return self.ctx.steps.forward_count("train")

    def _hook(self, _optimizer: Any, _args: Any, _kwargs: Any) -> None:
        phase = str(self.ctx.steps.summary_phase())
        if phase not in ("pretrain", "train"):
            return
        now = time.perf_counter()
        if phase != self._phase:
            self._phase, self._t0, self._units0 = phase, now, self._units(phase)
            return
        elapsed = now - self._t0
        units = self._units(phase) - self._units0
        if elapsed < self.min_seconds or units < self.min_units:
            return
        projected = elapsed / float(units) * float(self.n_train)
        if projected * self.stretch_epochs > self.limit_s:
            raise CandidateTooSlow(phase, projected, self.limit_s)

    def __enter__(self) -> ThroughputGuard:
        from torch.optim.optimizer import register_optimizer_step_pre_hook

        self._handle = register_optimizer_step_pre_hook(self._hook)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@dataclass
class Segment:
    """Everything observed during one call of the trainer."""

    width: int
    until_epoch: int | None
    stop_after: int | None = None
    t0: float = field(default_factory=time.perf_counter)
    t_jepa0: float | None = None
    t_jepa1: float | None = None
    t_ctrl: float | None = None
    t_epoch_last: float | None = None
    epoch_seconds: list[float] = field(default_factory=list)
    first_epoch: int | None = None
    ctrl_epochs: int = 0
    best_val_score: float = float("-inf")
    best_val_epoch: int = 0
    forced_reason: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    jepa: dict[str, Any] = field(default_factory=dict)
    jepa_reused: bool = False
    kernels_verified: bool = False


@contextlib.contextmanager
def instrument_trainer(
    s6: Any,
    ctx: JobContext,
    seg: Segment,
    *,
    splits: Any,
    verified_max_day: int,
    snapshot: Path,
    snapshot_meta: dict[str, Any],
) -> Iterator[None]:
    """Wrap the four trainer names for one segment and restore them afterwards."""
    missing = [name for name in WRAPPED_NAMES if not hasattr(s6, name)]
    if missing:
        raise RuntimeError(
            f"train_and_certify_5families_fp32 no longer exposes {missing}: "
            "the campaign adapter cannot instrument it"
        )
    originals = {name: getattr(s6, name) for name in WRAPPED_NAMES}
    width = seg.width

    def build(*args: Any, **kwargs: Any) -> Any:
        model, handles = originals["build_super_champion_model"](*args, **kwargs)
        seg.params = model_parameter_counts(model)
        ctx.steps.attach_model(model, hidden_dim=width)
        return model, handles

    def pretrain(model: Any, **kwargs: Any) -> dict[str, Any]:
        reason = ctx.stop_reason()
        if reason is not None and reason not in RELAY_REASONS_KEEP_JOB:
            raise JobPaused(reason)  # nothing to save yet: do not start an unsaveable stage
        seg.t_jepa0 = time.perf_counter()
        ctx.set_phase("pretrain", candidate=str(width))
        telemetry: dict[str, Any] | None = None
        if snapshot.is_file():
            with contextlib.suppress(Exception):
                saved = torch.load(snapshot, map_location="cpu", weights_only=True)
                if saved.get("meta") == snapshot_meta:
                    model.load_state_dict(saved["model_state"], strict=True)
                    telemetry = dict(saved["telemetry"])
                    seg.jepa_reused = True
        if telemetry is None:
            jepa_train_losses: list[float] = []
            jepa_val_losses: list[float] = []
            jepa_eranks: list[float] = []
            orig_jepa_cls = getattr(s6, "CrossSectionalJEPAPretrainer", None)
            orig_jepa_ctrl = getattr(s6, "JEPAPretrainConvergenceController", None)
            jepa_ep_t = [time.perf_counter()]

            if isinstance(orig_jepa_cls, type):

                class _InstrumentedJEPAPretrainer(orig_jepa_cls):  # type: ignore[misc, valid-type]
                    def forward(self, *f_args: Any, **f_kwargs: Any) -> Any:
                        out = super().forward(*f_args, **f_kwargs)
                        if self.training and isinstance(out, Mapping):
                            comps = {k: v for k, v in out.items() if k != "total_loss"}
                            ctx.steps.observe_loss(out.get("total_loss"), comps)
                        return out

                s6.CrossSectionalJEPAPretrainer = _InstrumentedJEPAPretrainer

            if isinstance(orig_jepa_ctrl, type):

                class _InstrumentedJEPACtrl(orig_jepa_ctrl):  # type: ignore[misc, valid-type]
                    def step_epoch(self, *c_args: Any, **c_kwargs: Any) -> dict[str, Any]:
                        res = super().step_epoch(*c_args, **c_kwargs)
                        now = time.perf_counter()
                        ep_s = max(0.0, now - jepa_ep_t[0])
                        jepa_ep_t[0] = now
                        val_l = c_kwargs.get("val_jepa_loss")
                        if val_l is None and len(c_args) >= 1:
                            val_l = c_args[0]
                        erank_v = c_kwargs.get("participation_rank")
                        if erank_v is None and len(c_args) >= 2:
                            erank_v = c_args[1]
                        tr_l = c_kwargs.get("train_jepa_loss")
                        if tr_l is None and len(c_args) >= 3:
                            tr_l = c_args[2]
                        if tr_l is not None and math.isfinite(float(tr_l)):
                            jepa_train_losses.append(round(float(tr_l), 6))
                        if val_l is not None and math.isfinite(float(val_l)):
                            jepa_val_losses.append(round(float(val_l), 6))
                        if erank_v is not None and math.isfinite(float(erank_v)):
                            jepa_eranks.append(round(float(erank_v), 4))
                        ep_num = int(getattr(self, "epochs_run", len(jepa_val_losses)))
                        ctx.epoch_record(
                            candidate=str(width),
                            stage="pretrain",
                            epoch=ep_num,
                            train_jepa_loss=(float(tr_l) if tr_l is not None else None),
                            val_jepa_loss=(float(val_l) if val_l is not None else None),
                            participation_rank=(float(erank_v) if erank_v is not None else None),
                            epoch_seconds=ep_s,
                            is_best_epoch=bool(res.get("is_best_epoch")),
                            stagnant_epochs=int(res.get("stagnant_epochs", 0)),
                            natural_stop=bool(res.get("should_stop")),
                            stop_reason_trainer=res.get("stop_reason"),
                        )
                        tr_fmt = f"{float(tr_l):.6f}" if tr_l is not None else "n/a"
                        vl_fmt = f"{float(val_l):.6f}" if val_l is not None else "n/a"
                        er_fmt = f"{float(erank_v):.3f}" if erank_v is not None else "n/a"
                        print(
                            f"[JEPA-PRETRAIN][D={width}][ep={ep_num}] "
                            f"train_loss={tr_fmt} val_loss={vl_fmt} erank={er_fmt} "
                            f"ep_s={ep_s:.1f}s best={bool(res.get('is_best_epoch'))}",
                            flush=True,
                        )
                        return res

                s6.JEPAPretrainConvergenceController = _InstrumentedJEPACtrl

            try:
                telemetry = dict(originals["_run_causal_jepa_pretraining"](model, **kwargs))
            finally:
                if orig_jepa_cls is not None:
                    s6.CrossSectionalJEPAPretrainer = orig_jepa_cls
                if orig_jepa_ctrl is not None:
                    s6.JEPAPretrainConvergenceController = orig_jepa_ctrl
            if jepa_train_losses and "train_losses" not in telemetry:
                telemetry["train_losses"] = jepa_train_losses
            if jepa_val_losses and "val_losses" not in telemetry:
                telemetry["val_losses"] = jepa_val_losses
            if jepa_eranks and "eranks" not in telemetry:
                telemetry["eranks"] = jepa_eranks
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            tmp = snapshot.with_name(snapshot.name + ".tmp")
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(dict(meta=snapshot_meta, telemetry=telemetry, model_state=state), tmp)
            os.replace(tmp, snapshot)
        seg.t_jepa1 = time.perf_counter()
        seg.jepa = telemetry
        ctx.set_phase("train", candidate=str(width))
        return telemetry

    base_controller = originals["AdaptiveLearningConvergenceController"]

    class CampaignController(base_controller):  # type: ignore[misc, valid-type]
        """The trainer's own controller plus ladder rung guard & clean-stop request."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # Ladder Rung Guard (parity with V12.5): candidates pausing at rung boundaries stay at
            # constant LR without altering record_id; ONLY the surviving winner enters warmdown!
            if seg.until_epoch is not None:
                self.enforce_rung_min_epochs(int(seg.until_epoch))
            seg.t_ctrl = time.perf_counter()  # built right before the supervised epochs start

        def load_state_dict(self, state: Any, **kwargs: Any) -> None:
            super().load_state_dict(state, **kwargs)
            # Re-verify rung minimum epoch AFTER restoring checkpoint so a stale `in_warmdown=True`
            # can NEVER bypass the current rung's minimum epoch!
            if seg.until_epoch is not None:
                self.enforce_rung_min_epochs(int(seg.until_epoch))

        def step_epoch(self, **kwargs: Any) -> dict[str, Any]:
            out = super().step_epoch(**kwargs)
            return _after_epoch(ctx, seg, self, kwargs, out)

    def seal(splits_arg: Any, expected_market: str) -> int:
        same = splits_arg is splits and str(splits_arg.get("market", "")).upper() == expected_market
        is_lazy = same and all(
            is_trusted_lazy_session_store(splits_arg.get(k))
            for k in ("train", "val", "cal", "eval")
        )
        if is_lazy:
            return int(verified_max_day)  # lazy store index already verified strictly at load time
        return originals["_assert_pre2024_and_fm8"](splits_arg, expected_market)

    replacements = {
        "build_super_champion_model": build,
        "_run_causal_jepa_pretraining": pretrain,
        "AdaptiveLearningConvergenceController": CampaignController,
        "_assert_pre2024_and_fm8": seal,
    }
    try:
        for name, value in replacements.items():
            setattr(s6, name, value)
        yield
    finally:
        for name, value in originals.items():
            setattr(s6, name, value)


def _after_epoch(
    ctx: JobContext, seg: Segment, ctrl: Any, kwargs: dict[str, Any], out: dict[str, Any]
) -> dict[str, Any]:
    now = time.perf_counter()
    last = seg.t_epoch_last or seg.t_ctrl or seg.t_jepa1 or seg.t0
    epoch_s = now - last
    seg.t_epoch_last = now
    seg.epoch_seconds.append(epoch_s)
    ctx.note_epoch_seconds(epoch_s)
    seg.ctrl_epochs = int(ctrl.epochs_run)
    if seg.first_epoch is None:
        seg.first_epoch = seg.ctrl_epochs
    best = float(ctrl.best_val_score)
    seg.best_val_score = best if math.isfinite(best) else float("-inf")
    seg.best_val_epoch = int(ctrl.best_val_epoch)
    history = ctrl.epoch_history[-1] if getattr(ctrl, "epoch_history", None) else {}
    keep = (
        "phase",
        "val_score",
        "val_rank_ic",
        "val_icir",
        "val_crps",
        "train_rank_ic",
        "train_loss",
        "grad_norm",
        "train_val_gap",
        "erank_ratio",
        "is_best_epoch",
        "no_improve_epochs",
        "overfit_gap_strikes",
        "erank_collapse_strikes",
        "lr_mult",
        "wd_mult",
    )
    record = {key: history.get(key) for key in keep}
    record.update(
        candidate=str(seg.width),
        epoch=seg.ctrl_epochs,
        epoch_seconds=epoch_s,
        erank=kwargs.get("erank"),
        optimizer_steps=ctx.steps.steps_in_phase("train"),
        best_val_score=seg.best_val_score if math.isfinite(seg.best_val_score) else None,
        best_val_epoch=seg.best_val_epoch,
        natural_stop=bool(out.get("should_stop")),
        stop_reason_trainer=out.get("stop_reason"),
    )
    ctx.epoch_record(**record)
    if not seg.kernels_verified:
        seg.kernels_verified = True
        ctx.kernels.verify()  # a kernel that fell back during real steps stops the job here
    if out.get("should_stop"):
        return out
    if seg.stop_after is not None and seg.ctrl_epochs >= seg.stop_after:
        reason: str | None = "fixed_stretch"  # equal stretches of a controlled comparison
    elif seg.until_epoch is not None and seg.ctrl_epochs >= seg.until_epoch:
        reason = "ladder_rung"
    else:
        reason = ctx.stop_reason(next_unit_s=max(seg.epoch_seconds[-2:]) * 1.15)
    if reason is not None:
        seg.forced_reason = reason
        out = dict(out, should_stop=True)
    return out


class FamilyRunner:
    """Runs the candidates of one family job and builds its receipt."""

    def __init__(
        self, ctx: JobContext, s6: Any, d10: Any, splits: Any, fingerprint: dict[str, Any]
    ) -> None:
        self.ctx = ctx
        self.s6 = s6
        self.d10 = d10
        self.fingerprint = fingerprint
        self.job = ctx.job
        # A queue file may label two jobs of one champion differently (controlled comparisons).
        self.champion = str(self.job.params.get("champion_id") or self.job.model_id)
        self.regime = REGIMES[self.job.market]
        self.n_train = len(splits["train"])
        self.verified_max_day = int(fingerprint["splits"]["max_day"])
        target = str(getattr(ctx.bw_profile, "target", "cpu"))
        self.trainer_splits, self.data_plan = plan_sessions(
            splits,
            device_type=ctx.device.type,
            hardware_target=target,
            vram_budget_gb=ctx.vram_budget_gb(),
            host_list_max_gb=ctx.host_list_budget_gb(),
            gpu_preload_max_fraction=float(ctx.knob("gpu_preload_max_fraction")),
            prefetch_depth=int(ctx.knob("prefetch_depth")),
            workers=int(ctx.cfg.workers),
            on_load_ms=getattr(ctx.steps, "record_data_load", None),
        )
        # Probe on the true worst-case cross-section (argmax rows across all splits) for OOM safety
        self.sample_session = worst_case_session(splits)
        self.n_assets = int(self.sample_session["target_returns"].shape[0])
        self.attempt_sessions = 0

    # ------------------------------------------------------------------ sizing
    def sizing(self) -> dict[str, Any]:
        ctx, params = self.ctx, self.job.params
        ladder_on = bool(params.get("ladder", ctx.knob("ladder")))
        limit = int(ctx.knob("ladder_candidates")) if ladder_on else 1
        cap = ctx.knob("max_width")
        defaults = sorted(int(w) for w in ctx.knob("fallback_widths"))

        def below(widths: list[int], lowest: int) -> list[int]:
            return [w for w in sorted(set(widths), reverse=True) if w < lowest]

        explicit = params.get("candidate_widths")
        if explicit:
            widths = sorted(int(w) for w in explicit)[: max(1, limit)] if ladder_on else None
            widths = widths or [sorted(int(w) for w in explicit)[-1]]
            return dict(
                source="job_candidate_widths",
                candidates=widths,
                fallback=below(defaults, widths[0]),
            )
        if params.get("hidden_dim"):
            width = int(params["hidden_dim"])
            return dict(
                source="job_hidden_dim", candidates=[width], fallback=below(defaults, width)
            )
        reference = params.get("size_from")
        if reference:
            state = ctx.queue.state(str(reference))
            if state.get("status") == "done" and state.get("chosen_width"):
                width = int(state["chosen_width"])
                return dict(
                    source=f"size_from:{reference}",
                    candidates=[width],
                    fallback=below(defaults, width),
                )
        try:
            az = importlib.import_module("full_dataset_autosize_hpo_fp32")
            splits = self.trainer_splits
            n_pre = int(splits.get("continuous_century_prepended", 0) or 0)
            total = sum(len(splits[name]) for name in ("train", "val", "cal", "eval"))
            target = str(getattr(ctx.bw_profile, "target", "cpu"))
            dims = dict(splits.get("dims") or {})
            calibration = az.calibrate_unbiased_full_dataset_scaling(
                market=self.job.market,
                dataset_version="v10_continuo" if self.job.arm == ARM_CONTINUOUS else "v10",
                champion_id=self.champion,
                hardware_target=target if target in ("sm_120", "sm_121", "sm_90") else "sm_120",
                usable_vram_gb=ctx.vram_budget_gb(),
                tabm_k=int(params.get("tabm_k", 16)),
                modern_sessions=total - n_pre,
                century_pre_sessions=n_pre,
                n_assets=self.n_assets,
                phys_dim=int(dims["physics_dim"]) if dims.get("physics_dim") else None,
                refuse_short_window_bias=not bool(ctx.knob("allow_short_history")),
            )
            widths = propose_width_candidates(
                calibration,
                max_candidates=limit,
                max_width=cap,
                geometry=str(ctx.knob("ladder_geometry")),
            )
            ladder_all = [int(w) for w in calibration["recommended_widths_ladder"]]
            compact = {
                key: calibration.get(key)
                for key in (
                    "calibrator_version",
                    "recommended_width",
                    "recommended_depth",
                    "recommended_mup_lr",
                    "recommended_widths_ladder",
                    "recommended_erank",
                    "intrinsic_erank_ceiling",
                    "usable_vram_cap_gb",
                    "max_feasible_width_tested",
                )
            }
            compact["n_eff_total"] = calibration["effective_sample_size"].get("n_eff_total")
            return dict(
                source="calibrator",
                candidates=widths,
                fallback=below(ladder_all + defaults, widths[0]),
                calibration=compact,
            )
        except Exception as exc:  # noqa: BLE001 - the calibrator is advisory: fall back, noted
            usable = [w for w in defaults if not cap or w <= int(cap)] or defaults[:1]
            widths = usable[-max(1, limit) :]
            return dict(
                source="fallback_widths",
                calibrator_error=f"{type(exc).__name__}: {exc}"[:400],
                candidates=widths,
                fallback=below(usable, widths[0]),
            )

    def lr_policy(self) -> str:
        """ "spec": the trainer applies muP once from its own base LR (default).

        "dgx10h" reproduces the earlier campaign, which also pre-scaled the base LR by 128 / D
        before the trainer's own muP groups scaled it again (hidden matrices at (128 / D)^2).
        """
        policy = str(self.job.params.get("lr_policy") or self.ctx.knob("lr_policy"))
        if policy not in ("spec", "dgx10h"):
            raise ValueError(f"unknown lr_policy {policy!r}; valid: spec, dgx10h")
        return policy

    def learning_rates(self, width: int) -> tuple[float, float]:
        """(base_lr_override, weight_decay_override) for the trainer; (0, -1) leaves its spec."""
        if self.lr_policy() == "spec":
            return 0.0, -1.0
        base = float(self.job.params.get("base_lr_128", 4.5e-4))
        return round(base * 128.0 / float(max(width, 64)), 7), (1.5e-2 if width >= 384 else 1.0e-2)

    # ------------------------------------------------------------------ probe
    def probe(self, width: int, grad_ckpt: bool) -> dict[str, Any]:
        """One real forward and backward on a full session: memory, time and kernels used."""
        ctx, s6, job = self.ctx, self.s6, self.job
        device = ctx.device
        cuda = device.type == "cuda"
        free_gpu_memory()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        spec = s6.resolve_champion_spec(self.champion, self.regime, job.market)
        model, handles = s6.build_super_champion_model(
            spec,
            market=job.market,
            dims=self.trainer_splits["dims"],
            hidden_dim=int(width),
            seed=int(job.seed),
            is_cuda=cuda,
            tabm_k=int(job.params.get("tabm_k", 16)),
            enable_apex_synthesis=bool(job.params.get("enable_apex", False)),
            gross_floor=float(ctx.knob("gross_floor")),
        )
        try:
            model = model.to(device=device, dtype=torch.float32)
            if grad_ckpt:
                for module in model.modules():
                    if hasattr(module, "use_gradient_checkpointing"):
                        module.use_gradient_checkpointing = True
                s6._enable_selective_submodule_checkpointing(model)
            counts = model_parameter_counts(model)
            batch = {
                key: (
                    value.to(device=device, dtype=torch.float32)
                    if isinstance(value, torch.Tensor) and value.is_floating_point()
                    else (value.to(device=device) if isinstance(value, torch.Tensor) else value)
                )
                for key, value in self.sample_session.items()
            }
            model.train()
            step_s = 0.0
            for _ in range(2):  # the second pass is timed (the first pays one-off set-up costs)
                model.zero_grad(set_to_none=True)
                start = time.perf_counter()
                out = model(batch)
                loss = (out["alpha"][:, 0] ** 2).mean()
                loss.backward()
                if cuda:
                    torch.cuda.synchronize(device)
                step_s = time.perf_counter() - start
            mb = 1024.0**2
            peak_alloc = torch.cuda.max_memory_allocated(device) / mb if cuda else 0.0
            peak_reserved = torch.cuda.max_memory_reserved(device) / mb if cuda else 0.0
        finally:
            for handle in handles:
                with contextlib.suppress(Exception):
                    handle.remove()
            del model
            free_gpu_memory()
        budget = ctx.vram_budget_gb()
        headroom = float(ctx.knob("probe_headroom"))
        if budget is not None and peak_reserved / 1024.0 > headroom * budget:
            raise torch.cuda.OutOfMemoryError(
                f"CUDA out of memory (probe): one step reserved {peak_reserved / 1024.0:.1f} GiB, "
                f"more than {headroom:.0%} of the {budget:.1f} GiB worker budget"
            )
        used = [name for name, c in ctx.kernels.monitor.counts().items() if c["calls"] > 0]
        gate = ctx.kernels.gate(
            n=self.n_assets,
            d=int(width),
            expected=used,
            bench_iters=int(ctx.knob("kernel_bench_iters")),
        )
        return dict(
            width=int(width),
            grad_ckpt=bool(grad_ckpt),
            params_millions=counts,
            step_seconds=step_s,
            projected_epoch_hours=step_s * self.n_train / 3600.0,
            peak_alloc_mb=peak_alloc,
            peak_reserved_mb=peak_reserved,
            kernels_called=used,
            kernel_gate_ok=bool(gate["ok"]),
        )

    # ------------------------------------------------------------------ one trainer call
    def segment(self, width: int, until_epoch: int | None, grad_ckpt: bool, guard: bool) -> dict:
        ctx, job = self.ctx, self.job
        fixed = job.params.get("stop_after_epochs")
        seg = Segment(
            width=int(width),
            until_epoch=until_epoch,
            stop_after=int(fixed) if fixed else None,
        )
        lr, wd = self.learning_rates(int(width))
        job_dir = ctx.paths.checkpoints_dir / job.job_id
        snapshot = job_dir / f"jepa_done_D{int(width)}.pt"
        meta = dict(
            job_id=job.job_id,
            width=int(width),
            seed=int(job.seed),
            data_sha256=str(self.fingerprint.get("sha256")),
            n_train=self.n_train,
            jepa=[int(ctx.knob("jepa_min_epochs")), int(ctx.knob("jepa_max_epochs"))],
        )
        fraction = ctx.vram_budget_gb()
        mem_fraction = 0.0
        if fraction is not None and ctx.cfg.hardware != "dgx_gb10":
            total = torch.cuda.get_device_properties(ctx.device).total_memory / 1024.0**3
            mem_fraction = min(1.0, fraction / total)
        steps_before = ctx.steps.steps_in_phase("train")
        max_epochs = int(ctx.knob("max_epochs_safety"))
        slow_guard: Any = contextlib.nullcontext()
        if guard:
            slow_guard = ThroughputGuard(
                ctx,
                n_train=self.n_train,
                limit_s=float(ctx.knob("ladder_max_stretch_hours")) * 3600.0,
                stretch_epochs=int(ctx.knob("ladder_stretch_epochs")),
            )
        ctx.set_phase("build", candidate=str(width))
        instrumented = instrument_trainer(
            self.s6,
            ctx,
            seg,
            splits=self.trainer_splits,
            verified_max_day=self.verified_max_day,
            snapshot=snapshot,
            snapshot_meta=meta,
        )
        with instrumented, slow_guard:
            raw = self.s6.run_super_champion_trial(
                champion_id=self.champion,
                regime=self.regime,
                splits=self.trainer_splits,
                bw_profile=ctx.bw_profile,
                device_str=str(ctx.device),
                hidden_dim=int(width),
                epochs=max_epochs,
                seed=int(job.seed),
                n_trials_dsr=_resolve_cumulative_n_trials(ctx, job),
                jsonl_path=None,
                npz_dir=ctx.paths.npz_dir / job.market,
                tabm_k=int(job.params.get("tabm_k", 16)),
                base_lr_override=lr,
                weight_decay_override=wd,
                stop_mode="adaptive_learning",
                min_epochs=int(ctx.knob("min_epochs")),
                max_epochs=max_epochs,
                patience=int(ctx.knob("patience")),
                warmdown_epochs=int(ctx.knob("warmdown_epochs")),
                overfit_gap_patience=int(ctx.knob("overfit_gap_patience")),
                enable_jepa_pretrain=bool(job.params.get("jepa", True)),
                jepa_min_epochs=int(ctx.knob("jepa_min_epochs")),
                jepa_max_epochs=int(ctx.knob("jepa_max_epochs")),
                jepa_patience=int(ctx.knob("jepa_patience")),
                enable_apex_synthesis=bool(job.params.get("enable_apex", False)),
                gradient_checkpointing=bool(grad_ckpt),
                cuda_memory_fraction=float(mem_fraction),
                gross_floor=float(ctx.knob("gross_floor")),
                node_id=f"{ctx.cfg.node}_{job.market.lower()}_{job.arm}",
                gpu_preload_sessions=bool(self.data_plan["gpu_preload"]),
                record_id_prefix=job.job_id,
                artifact_dir=job_dir,
                reopen_false_erank_guard=bool(job.params.get("reopen_false_erank_guard", False)),
            )
        end = time.perf_counter()
        if ctx.sampler is not None:
            ctx.sampler.note_peaks()
        jepa_s = (seg.t_jepa1 - seg.t_jepa0) if seg.t_jepa0 and seg.t_jepa1 else 0.0
        build_s = max(0.0, (seg.t_jepa0 or seg.t_ctrl or end) - seg.t0)
        train_start = seg.t_ctrl or seg.t_jepa1 or seg.t0
        train_s = max(0.0, (seg.t_epoch_last or train_start) - train_start)
        eval_s = max(0.0, end - (seg.t_epoch_last or end))
        for name, seconds in (
            ("build", build_s),
            ("pretrain", jepa_s),
            ("train", train_s),
            ("final_eval", eval_s),
        ):
            ctx.add_phase_seconds(name, seconds)
        epochs_now = len(seg.epoch_seconds)
        sessions = epochs_now * self.n_train
        self.attempt_sessions += sessions
        forced = seg.forced_reason
        if forced in (None, "fixed_stretch"):
            status = "finished"
        elif forced == "ladder_rung":
            status = "paused"
        else:
            status = "interrupted"
        run_dir = raw.get("artifact_run_dir")
        return dict(
            status=status,
            stop_reason=forced,
            trainer_stop_reason=str(raw.get("stop_reason", "")),
            policy_version=2,
            val_score=seg.best_val_score if math.isfinite(seg.best_val_score) else None,
            epochs_run=int(raw.get("epochs_run", seg.ctrl_epochs)),
            best_val_epoch=int(raw.get("best_val_epoch", seg.best_val_epoch)),
            pretrain_epochs_run=int(raw.get("pretrain_epochs_run", 0)),
            jepa=dict(seg.jepa),
            jepa_reused_from_snapshot=bool(seg.jepa_reused),
            record_id=str(raw.get("record_id", "")),
            npz_path=raw.get("npz_path"),
            artifact_run_dir=run_dir,
            selected_weights_source=str(raw.get("selected_weights_source", "best_val")),
            params_millions=dict(seg.params),
            n_params_trainer=int(raw.get("n_params", 0)),
            grad_ckpt=bool(grad_ckpt),
            grad_ckpt_blocks=int(raw.get("gradient_checkpointing_blocks", 0) or 0),
            base_lr_override=lr,
            weight_decay_override=wd,
            val_rank_ic=raw.get("val_rank_ic"),
            oos_rank_ic=raw.get("oos_rank_ic"),
            allow_tf32=raw.get("allow_tf32"),
            autocast_enabled=raw.get("autocast_enabled"),
            strictly_pre_2024=raw.get("strictly_pre_2024"),
            segment=dict(
                epochs=epochs_now,
                train_seconds=train_s,
                pretrain_seconds=jepa_s,
                final_eval_seconds=eval_s,
                optimizer_steps=ctx.steps.steps_in_phase("train") - steps_before,
                sessions=sessions,
                epoch_seconds=[round(s, 3) for s in seg.epoch_seconds],
            ),
        )

    # ------------------------------------------------------------------ ladder stretch
    def _save_candidate(self, key: str, summary: dict[str, Any]) -> None:
        candidates = dict(self.ctx.state.get("candidates") or {})
        candidates[key] = summary
        self.ctx.save_state(candidates=candidates)

    def stretch(self, width: int, until_epoch: int | None) -> StretchOutcome:
        ctx = self.ctx
        key = str(int(width))
        prev = dict((ctx.state.get("candidates") or {}).get(key) or {})
        done_epochs = int(prev.get("epochs_run", 0) or 0)
        has_npz = bool(prev.get("npz_path")) and Path(str(prev.get("npz_path"))).is_file()
        score = prev.get("val_score")
        prev_score = float(score) if score is not None else float("-inf")
        reopen_legacy = bool(ctx.job.params.get("reopen_false_erank_guard", False))
        prev_legacy_false_erank = (
            reopen_legacy
            and prev.get("trainer_stop_reason") == "erank_collapse_guard"
            and int(prev.get("policy_version", 1)) < 2
        )
        if prev.get("status") == "finished" and has_npz and not prev_legacy_false_erank:
            verify_npz_pre2024(Path(str(prev["npz_path"])))
            return StretchOutcome("finished", prev_score, done_epochs, detail=prev)
        if until_epoch is not None and has_npz and done_epochs >= int(until_epoch):
            verify_npz_pre2024(Path(str(prev["npz_path"])))
            return StretchOutcome("paused", prev_score, done_epochs, detail=prev)
        first_time = done_epochs == 0
        probes: list[dict[str, Any]] = []

        def probe(size: int, grad_ckpt: bool) -> None:
            if first_time:
                with ctx.phase("probe", candidate=key):
                    probes.append(self.probe(size, grad_ckpt))

        def run(size: int, grad_ckpt: bool) -> dict[str, Any]:
            # Put the kernels of this width in force (also for a candidate resumed without probe).
            ctx.kernels.gate(
                n=self.n_assets,
                d=int(size),
                expected=list(prev.get("kernels_called") or []),
                bench_iters=int(ctx.knob("kernel_bench_iters")),
            )
            guard = until_epoch is not None and first_time
            return self.segment(size, until_epoch, grad_ckpt, guard)

        # Checkpointing recomputes activations in the backward pass: it only saves memory, at a
        # cost in time. It starts off unless the knob asks for it; the guard below turns it on
        # for this job if one step does not fit in the worker's memory budget.
        from_width = ctx.knob("grad_ckpt_from_width")
        default_ckpt = from_width is not None and int(width) >= int(from_width)
        grad0 = bool(prev.get("grad_ckpt", default_ckpt))
        try:
            guarded = run_with_oom_guard(
                run,
                sizes=[int(width)],
                grad_ckpt_initial=grad0,
                probe_fn=probe,
                on_event=ctx.oom_event,
            )
        except OOMExhaustedError:
            summary = dict(prev, status="oom", width=int(width), probes=probes)
            self._save_candidate(key, summary)
            return StretchOutcome("oom", float("-inf"), done_epochs, detail=summary)
        except CandidateTooSlow as slow:
            summary = dict(
                prev,
                status="too_slow",
                width=int(width),
                probes=probes,
                too_slow=dict(
                    phase=slow.phase,
                    projected_epoch_hours=slow.projected_epoch_s / 3600.0,
                    limit_hours=slow.limit_s / 3600.0,
                ),
            )
            self._save_candidate(key, summary)
            ctx.event("candidate_too_slow", candidate=key, **summary["too_slow"])
            free_gpu_memory()
            return StretchOutcome("too_slow", float("-inf"), done_epochs, detail=summary)
        result = dict(guarded.result)
        segment = result.pop("segment")
        totals = dict(prev.get("totals") or {})
        for name in (
            "train_seconds",
            "pretrain_seconds",
            "final_eval_seconds",
            "optimizer_steps",
            "sessions",
        ):
            totals[name] = float(totals.get(name, 0.0)) + float(segment[name])
        summary = dict(prev)
        summary.update(result)
        summary.update(
            width=int(width),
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
        detail = dict(summary, stop_reason=result.get("stop_reason"))
        return StretchOutcome(
            str(summary["status"]),
            float(value) if value is not None else float("-inf"),
            int(summary["epochs_run"]),
            detail=detail,
        )

    # ------------------------------------------------------------------ receipt
    def _compact_candidates(self) -> dict[str, Any]:
        keep = (
            "status",
            "width",
            "val_score",
            "epochs_run",
            "best_val_epoch",
            "trainer_stop_reason",
            "stop_reason",
            "grad_ckpt",
            "base_lr_override",
            "weight_decay_override",
            "params_millions",
            "totals",
            "probes",
            "too_slow",
            "npz_path",
            "record_id",
            "jepa",
            "pretrain_epochs_run",
            "jepa_reused_from_snapshot",
            "selected_weights_source",
        )
        candidates = self.ctx.state.get("candidates") or {}
        return {key: {k: value.get(k) for k in keep} for key, value in candidates.items()}

    def _base_receipt(self, sizing: dict[str, Any], ladder: LadderResult) -> dict[str, Any]:
        return dict(
            trainer="train_and_certify_5families_fp32.run_super_champion_trial",
            regime=self.regime,
            data_fingerprint=self.fingerprint,
            data_plan=self.data_plan,
            sizing=sizing,
            ladder=dict(
                config=dict(
                    stretch_epochs=int(self.ctx.knob("ladder_stretch_epochs")),
                    keep=list(self.ctx.knob("ladder_keep")),
                    max_stretch_hours=float(self.ctx.knob("ladder_max_stretch_hours")),
                ),
                rungs=ladder.rungs,
                losers=ladder.losers,
                status=ladder.status,
            ),
            candidates=self._compact_candidates(),
            champion_id=self.champion,
            lr_policy=self.lr_policy(),
            optimizer_groups=self.ctx.steps.optimizer_groups(),
            train_sessions_seen=int(self.attempt_sessions),
        )

    def finalize(
        self,
        key: str,
        sizing: dict[str, Any],
        ladder: LadderResult,
        *,
        stop_reason: str,
        converged: bool,
    ) -> JobOutcome:
        ctx, job = self.ctx, self.job
        summary = dict((ctx.state.get("candidates") or {})[key])
        npz = Path(str(summary["npz_path"]))
        verify_npz_pre2024(npz)
        with ctx.phase("audit"):
            metrics_pre = self.d10._audit_full_metrics(npz, market=job.market)
        post_npz = npz.with_name(f"{npz.stem}__posttrain_aligned.npz")
        with ctx.phase("posttrain"):
            post = self.d10._run_aligned_posttraining_from_parent_npz(
                npz,
                post_npz,
                market=job.market,
                regime=self.regime,
                champion_id=self.champion,
                record_id=f"{summary['record_id']}__posttrain_aligned",
            )
        run_dir = Path(str(summary["artifact_run_dir"]))
        averaged = summary.get("selected_weights_source") in ("ema", "soup")
        used = run_dir / ("swa_model.pt" if averaged else "best_model.pt")
        totals = dict(summary.get("totals") or {})
        steps = float(totals.get("optimizer_steps", 0.0))
        train_s = float(totals.get("train_seconds", 0.0))
        receipt = self._base_receipt(sizing, ladder)
        receipt.update(
            chosen_width=int(summary["width"]),
            size=key,
            gradient_checkpointing=bool(summary.get("grad_ckpt")),
            params_millions=summary.get("params_millions"),
            epochs_run=int(summary["epochs_run"]),
            pretrain_epochs_run=int(summary.get("pretrain_epochs_run", 0)),
            best_val_epoch=int(summary.get("best_val_epoch", 0)),
            best_val_score=summary.get("val_score"),
            stop_reason_trainer=summary.get("trainer_stop_reason"),
            converged=bool(converged),
            jepa=summary.get("jepa"),
            base_lr_override=summary.get("base_lr_override"),
            weight_decay_override=summary.get("weight_decay_override"),
            record_id=summary.get("record_id"),
            selected_weights_source=summary.get("selected_weights_source"),
            checkpoint=file_record(used),
            last_checkpoint=file_record(run_dir / "last_checkpoint.pt"),
            trainer_epoch_telemetry=str(run_dir / "epoch_telemetry.jsonl.gz"),
            npz=dict(pre=file_record(npz), post=file_record(post["npz_path"])),
            metrics_pre=metrics_pre,
            metrics_post=post["metrics"],
            posttrain_alignment=post["selected_posttrain_cfg"],
            winner_ms_per_step=(1000.0 * train_s / steps) if steps else None,
            winner_sessions_per_s=(float(totals.get("sessions", 0.0)) / train_s)
            if train_s
            else None,
            winner_totals=totals,
        )
        state = dict(
            chosen_width=int(summary["width"]),
            epochs_run=int(summary["epochs_run"]),
            checkpoint=str(used),
            npz_pre=str(npz),
        )
        return JobOutcome("done", receipt=receipt, state=state, stop_reason=stop_reason)

    def finish(self, sizing: dict[str, Any], ladder: LadderResult) -> JobOutcome:
        ctx = self.ctx
        candidates = ctx.state.get("candidates") or {}
        if ladder.status == "finished":
            key = str(int(ladder.winner))
            forced = candidates[key].get("stop_reason")  # "fixed_stretch" or None
            reason = str(forced or candidates[key].get("trainer_stop_reason") or "converged")
            return self.finalize(key, sizing, ladder, stop_reason=reason, converged=forced is None)
        usable = {
            key: value
            for key, value in candidates.items()
            if value.get("npz_path")
            and Path(str(value["npz_path"])).is_file()
            and value.get("val_score") is not None
        }
        if ladder.status == "paused":
            reason = str(ladder.stop_reason)
            if reason == "job_soft_cap" and usable:
                best = max(usable, key=lambda k: float(usable[k]["val_score"]))
                return self.finalize(best, sizing, ladder, stop_reason=reason, converged=False)
            receipt = self._base_receipt(sizing, ladder)
            state: dict[str, Any] = {}
            current = ladder.winner if ladder.winner is not None else None
            keys = [str(int(current))] if current is not None else list(usable)
            for key in keys:
                value = candidates.get(key) or {}
                if value.get("artifact_run_dir"):
                    last = Path(str(value["artifact_run_dir"])) / "last_checkpoint.pt"
                    receipt["checkpoint"] = file_record(last)
                    state.update(checkpoint=str(last), epochs_run=int(value.get("epochs_run", 0)))
                    receipt["epochs_run"] = int(value.get("epochs_run", 0))
                    receipt["best_val_score"] = value.get("val_score")
                    break
            return JobOutcome("paused", receipt=receipt, state=state, stop_reason=reason)
        if ladder.losers and all(v == "oom" for v in ladder.losers.values()):
            raise OOMExhaustedError(list(ctx.oom_events))
        raise RuntimeError(f"no candidate size could be trained: {ladder.losers}")


def run_family_job(ctx: JobContext) -> JobOutcome:
    """Size, pre-train, train to the automatic stop, post-train and report one family job."""
    scripts_on_path()
    s6 = importlib.import_module("train_and_certify_5families_fp32")
    d10 = importlib.import_module("run_dgx_10h_full_dataset_large_models_fp32")
    splits, fingerprint = ctx.load_splits()
    runner = FamilyRunner(ctx, s6, d10, splits, fingerprint)
    with ctx.phase("sizing"):
        sizing = ctx.state.get("sizing") or runner.sizing()
        ctx.save_state(sizing=sizing)
    config = LadderConfig(
        stretch_epochs=int(ctx.knob("ladder_stretch_epochs")),
        keep=tuple(int(k) for k in ctx.knob("ladder_keep")),
    )
    while True:
        ladder = run_size_ladder(
            list(sizing["candidates"]),
            run_stretch=runner.stretch,
            config=config,
            should_stop=ctx.stop_reason,
            state=ctx.state.get("ladder"),
            on_state=lambda st: ctx.save_state(ladder=st),
        )
        fallback = list(sizing.get("fallback") or [])
        if ladder.status != "failed" or not fallback:
            break
        smaller = int(fallback.pop(0))
        ctx.event(
            "size_step_down", from_candidates=sizing["candidates"], to=smaller, losers=ladder.losers
        )
        history = list(sizing.get("stepped_down") or [])
        history.append(dict(candidates=sizing["candidates"], losers=ladder.losers))
        sizing = dict(sizing, candidates=[smaller], fallback=fallback, stepped_down=history)
        ctx.save_state(sizing=sizing, ladder=None)
    return runner.finish(sizing, ladder)

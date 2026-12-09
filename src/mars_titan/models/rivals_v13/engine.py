"""Engine shared by every V13 rival.

The same steps for all of them: every train session each epoch, early stopping by validation
rank IC (patience, no fixed number of epochs), atomic checkpoints with resume, JSONL telemetry,
strict FP32 and the canonical prediction archive of the audit for cal and eval.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import time
import traceback
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mars_titan.models.rivals_v13 import common
from mars_titan.models.rivals_v13.common import Clock, JsonlTelemetry
from mars_titan.models.rivals_v13.data import (
    RobustScaler,
    SessionFeatureSource,
    Timeline,
    stack_rows,
)

CHECKPOINT_SCHEMA = "rivals_v13_checkpoint_v1"
DEFAULT_TOOLS_DIR = "/home/gpic/.local/share/mars-titan/tools"
DEFAULT_WEIGHTS_DIR = "/home/gpic/.local/state/mars-titan/rivals_v13/weights"
STATUS_DONE = "done"
STATUS_PAUSED = "paused"


class Paused(Exception):  # noqa: N818 - control flow, not an error
    """The run saved its state and stops; launching the same command again resumes it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = str(reason)


@dataclass
class RunConfig:
    """One rival on one market and dataset arm with one seed."""

    rival: str
    market: str
    dataset_arm: str
    data_root: str
    out_root: str
    seed: int = 42
    tag: str = ""
    # the stopping rule, the same for every rival
    min_epochs: int = 6
    patience: int = 4
    min_delta: float = 5e-4
    max_epochs: int = 200
    # model and optimisation (None keeps the default of the rival)
    lookback: int = 8
    lr: float | None = None
    weight_decay: float | None = None
    d_model: int | None = None
    dropout: float | None = None
    train_order: str = "block_shuffle"
    shuffle_block: int = 64
    scale_calibration: str = "auto"
    blocks: str = "auto"  # feature blocks joined to physics_v4: auto (all verified), none, a,b
    options: dict[str, Any] = field(default_factory=dict)
    # operation (may change between a run and its resume)
    max_hours: float | None = None
    device: str = "cpu"
    hardware: str = "dgx_gb10"
    ckpt_every_min: float = 15.0
    cache_sessions: int = 96
    threads: int = 4
    gpu_mem_fraction: float | None = None
    tools_dir: str = DEFAULT_TOOLS_DIR
    weights_dir: str = DEFAULT_WEIGHTS_DIR

    OPERATION_FIELDS = (
        "data_root",
        "out_root",
        "max_hours",
        "device",
        "hardware",
        "ckpt_every_min",
        "cache_sessions",
        "threads",
        "gpu_mem_fraction",
        "tools_dir",
        "weights_dir",
    )

    def identity(self) -> dict[str, Any]:
        """The fields that define the result; a resume must match them exactly."""
        raw = asdict(self)
        return {k: v for k, v in raw.items() if k not in self.OPERATION_FIELDS}


@dataclass
class EarlyStopper:
    """Patience on the validation rank IC: the single stopping rule of every rival."""

    min_epochs: int
    patience: int
    min_delta: float
    max_epochs: int
    best_score: float = float("-inf")
    best_epoch: int = 0
    bad_epochs: int = 0
    epochs_done: int = 0
    stop_reason: str | None = None

    def update(self, score: float) -> bool:
        """Record the validation score of one more epoch; True when it is the new best."""
        self.epochs_done += 1
        finite = math.isfinite(score)
        improved = self.best_epoch == 0 or (finite and score > self.best_score + self.min_delta)
        if improved:
            self.best_score = float(score) if finite else float("-inf")
            self.best_epoch = self.epochs_done
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        if self.epochs_done >= self.min_epochs and self.bad_epochs >= self.patience:
            self.stop_reason = "patience_on_val_ic"
        elif self.epochs_done >= self.max_epochs:
            self.stop_reason = "max_epochs_safety"
        return improved

    @property
    def should_stop(self) -> bool:
        return self.stop_reason is not None

    def state(self) -> dict[str, Any]:
        return dict(
            best_score=float(self.best_score),
            best_epoch=int(self.best_epoch),
            bad_epochs=int(self.bad_epochs),
            epochs_done=int(self.epochs_done),
            stop_reason=self.stop_reason,
        )

    def load(self, state: Mapping[str, Any]) -> None:
        self.best_score = float(state["best_score"])
        self.best_epoch = int(state["best_epoch"])
        self.bad_epochs = int(state["bad_epochs"])
        self.epochs_done = int(state["epochs_done"])
        self.stop_reason = state.get("stop_reason")


class RunContext:
    """Handles a rival uses while it runs."""

    def __init__(
        self,
        *,
        cfg: RunConfig,
        spec: Any,
        run_dir: Path,
        device: torch.device,
        timeline: Timeline,
        source: SessionFeatureSource,
        telemetry: JsonlTelemetry,
        clock: Clock,
        pause_flag: threading.Event | None,
    ) -> None:
        self.cfg = cfg
        self.spec = spec
        self.run_dir = run_dir
        self.device = device
        self.timeline = timeline
        self.source = source
        self.telemetry = telemetry
        self.clock = clock
        self._pause_flag = pause_flag
        self._started = float(clock())
        self._last_save = self._started
        self.prior_elapsed_s = 0.0

    # ---- time and pauses
    def run_elapsed_s(self) -> float:
        return max(0.0, float(self.clock()) - self._started)

    def total_elapsed_s(self) -> float:
        return self.prior_elapsed_s + self.run_elapsed_s()

    def pause_reason(self) -> str | None:
        if self._pause_flag is not None and self._pause_flag.is_set():
            return "signal"
        if (self.run_dir / "STOP").exists():
            return "stop_file"
        if self.cfg.max_hours is not None and self.run_elapsed_s() >= self.cfg.max_hours * 3600.0:
            return "max_hours"
        return None

    def save_due(self) -> bool:
        return float(self.clock()) - self._last_save >= float(self.cfg.ckpt_every_min) * 60.0

    def mark_saved(self) -> None:
        self._last_save = float(self.clock())

    # ---- files
    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    def save_state(self, name: str, state: Mapping[str, Any]) -> Path:
        path = self.checkpoints_dir / f"{name}.pt"
        payload = dict(state, schema=CHECKPOINT_SCHEMA, identity=self.cfg.identity())
        common.atomic_write(path, lambda fh: torch.save(payload, fh))
        self.mark_saved()
        return path

    def load_state(self, name: str) -> dict[str, Any] | None:
        path = self.checkpoints_dir / f"{name}.pt"
        if not path.is_file():
            return None
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("schema") != CHECKPOINT_SCHEMA:
            raise RuntimeError(f"{path}: unexpected checkpoint schema {state.get('schema')!r}")
        if state.get("identity") != common.json_safe(self.cfg.identity()):
            raise RuntimeError(f"{path}: the checkpoint belongs to another configuration")
        return state

    def drop_state(self, name: str) -> None:
        path = self.checkpoints_dir / f"{name}.pt"
        if path.is_file():
            path.unlink()


class Rival:
    """What the engine needs from a rival. Iterative rivals train unit by unit, epoch by epoch."""

    iterative = True

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.spec = ctx.spec
        self.device = ctx.device

    def n_parameters(self) -> int:
        return 0

    def describe(self) -> dict[str, Any]:
        """Hyperparameters really used, for the receipt."""
        return {}

    # ---- iterative rivals
    def units_per_epoch(self) -> int:
        raise NotImplementedError

    def begin_epoch(self, epoch: int) -> None:
        del epoch

    def train_unit(self, epoch: int, pos: int) -> float | None:
        raise NotImplementedError

    def end_epoch(self, epoch: int, improved: bool) -> dict[str, Any]:
        del epoch, improved
        return {}

    # ---- one-shot rivals (closed form or no training); may raise Paused after saving progress
    def fit_once(self) -> dict[str, Any]:
        return {}

    # ---- every rival
    def predict_session(self, index: int) -> dict[str, Any]:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        del state


# ---------------------------------------------------------------------------
# Predictions of a split
# ---------------------------------------------------------------------------


@dataclass
class SplitPredictions:
    name: str
    preds: dict[str, np.ndarray]  # candidate name -> [rows]
    q: np.ndarray | None  # [rows, 9] in the units of the candidate "pred", when the rival has it
    conf: np.ndarray | None
    covered: np.ndarray  # [rows] bool: the rival really produced a prediction for the row
    y: np.ndarray
    valid: np.ndarray
    vol: np.ndarray
    adv: np.ndarray
    exp: np.ndarray
    aid: np.ndarray
    day: np.ndarray
    bounds: np.ndarray  # [sessions, 2]
    nonfinite_pred: int
    nonfinite_y: int
    investable: np.ndarray | None = None  # [rows] bool: causal investability mask (V14)
    is_crypto: np.ndarray | None = None  # [rows] bool: unified crypto asset tag (V14)

    def ic(self, candidate: str) -> dict[str, Any]:
        pred = self.preds[candidate]
        ics = [
            common.rank_ic(pred[lo:hi], self.y[lo:hi], self.valid[lo:hi])
            for lo, hi in self.bounds.tolist()
        ]
        return common.summarize_ics(ics)


def _to_np(value: Any, dtype: Any = np.float32) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def predict_split(ctx: RunContext, rival: Rival, name: str, *, resumable: bool) -> SplitPredictions:
    """Run the rival over every session of a split in chronological order, all rows kept."""
    lo, hi = ctx.timeline.bounds(name)
    key = f"predict_{name}"
    saved = ctx.load_state(key) if resumable else None
    preds: dict[str, list[np.ndarray]] = {}
    qs: list[np.ndarray] = []
    confs: list[np.ndarray] = []
    covs: list[np.ndarray] = []
    start = lo
    nonfinite = 0
    if saved is not None:
        start = int(saved["next_index"])
        preds = {k: [v.numpy()] for k, v in saved["preds"].items()}
        qs = [saved["q"].numpy()] if saved.get("q") is not None else []
        confs = [saved["conf"].numpy()] if saved.get("conf") is not None else []
        covs = [saved["covered"].numpy()]
        nonfinite = int(saved["nonfinite_pred"])

    def progress(next_index: int) -> dict[str, Any]:
        return dict(
            next_index=int(next_index),
            preds={k: torch.from_numpy(stack_rows(v)) for k, v in preds.items()},
            q=torch.from_numpy(stack_rows(qs, width=9)) if qs else None,
            conf=torch.from_numpy(stack_rows(confs)) if confs else None,
            covered=torch.from_numpy(np.concatenate(covs) if covs else np.zeros(0, dtype=bool)),
            nonfinite_pred=int(nonfinite),
        )

    for i in range(start, hi):
        n = ctx.source.get(i).n_assets
        out = rival.predict_session(i)
        cands = out.get("candidates") or {"pred": out["pred"]}
        if preds and set(cands) != set(preds):
            raise RuntimeError(f"session {i}: prediction heads changed: {sorted(cands)}")
        for cname, value in cands.items():
            arr = _to_np(value).reshape(-1)
            if arr.shape[0] != n:
                raise RuntimeError(f"session {i}: {cname} has {arr.shape[0]} rows, expected {n}")
            nonfinite += int((~np.isfinite(arr)).sum())
            preds.setdefault(cname, []).append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
        if out.get("q") is not None:
            q = _to_np(out["q"]).reshape(n, 9)
            qs.append(np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0))
        if out.get("conf") is not None:
            confs.append(np.nan_to_num(_to_np(out["conf"]).reshape(-1), nan=0.5))
        cov = out.get("covered")
        covs.append(np.ones(n, dtype=bool) if cov is None else _to_np(cov, bool).reshape(-1))
        if resumable and i + 1 < hi:
            reason = ctx.pause_reason()
            if reason is not None:
                ctx.save_state(key, progress(i + 1))
                raise Paused(reason)
            if ctx.save_due():
                ctx.save_state(key, progress(i + 1))

    ys, valids, invs, is_cryptos, vols, advs, exps, aids, days = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    bounds: list[tuple[int, int]] = []
    cursor = 0
    nonfinite_y = 0
    for i in range(lo, hi):
        feats = ctx.source.get(i)
        n = feats.n_assets
        ys.append(feats.y)
        valids.append(feats.valid)
        invs.append(feats.investable if feats.investable is not None else np.ones(n, dtype=bool))
        is_cryptos.append(
            feats.is_crypto if feats.is_crypto is not None else np.zeros(n, dtype=bool)
        )
        vols.append(feats.vol)
        advs.append(feats.adv)
        exps.append(feats.exp)
        aids.append(feats.ids)
        days.append(np.full(n, feats.day, dtype=np.int64))
        bounds.append((cursor, cursor + n))
        cursor += n
        nonfinite_y += feats.nonfinite_y
    out_preds = {k: stack_rows(v) for k, v in preds.items()}
    for cname, arr in out_preds.items():
        if arr.shape[0] != cursor:
            raise RuntimeError(f"{name}: {cname} has {arr.shape[0]} rows, the split has {cursor}")
    return SplitPredictions(
        name=name,
        preds=out_preds,
        q=stack_rows(qs, width=9) if qs else None,
        conf=stack_rows(confs) if confs else None,
        covered=np.concatenate(covs) if covs else np.zeros(0, dtype=bool),
        y=stack_rows(ys),
        valid=np.concatenate(valids) if valids else np.zeros(0, dtype=bool),
        vol=stack_rows(vols),
        adv=stack_rows(advs),
        exp=np.concatenate(exps, axis=0) if exps else np.zeros((0, 0), dtype=np.float32),
        aid=np.concatenate(aids) if aids else np.zeros(0, dtype=np.int64),
        day=np.concatenate(days) if days else np.zeros(0, dtype=np.int64),
        bounds=np.asarray(bounds, dtype=np.int64).reshape(-1, 2),
        nonfinite_pred=int(nonfinite),
        nonfinite_y=int(nonfinite_y),
        investable=np.concatenate(invs) if invs else np.zeros(0, dtype=bool),
        is_crypto=np.concatenate(is_cryptos) if is_cryptos else np.zeros(0, dtype=bool),
    )


def fit_val_scale(pred: np.ndarray, y: np.ndarray, valid: np.ndarray) -> tuple[float, bool]:
    """Least-squares slope through the origin of the label on the score, on validation only.

    It puts a score in return units without changing any ranking. A slope that is not positive
    is replaced by a tiny positive one (the sign of a rival is never flipped).
    """
    ok = np.asarray(valid, dtype=bool) & np.isfinite(pred) & np.isfinite(y)
    p = np.asarray(pred, dtype=np.float64)[ok]
    t = np.asarray(y, dtype=np.float64)[ok]
    den = float(np.dot(p, p))
    beta = float(np.dot(p, t) / den) if den > 1e-30 else float("nan")
    if math.isfinite(beta) and beta > 0.0:
        return beta, False
    sd_p = float(p.std()) if p.size else 0.0
    sd_t = float(t.std()) if t.size else 0.0
    return (1e-3 * sd_t / sd_p if sd_p > 1e-12 and sd_t > 0.0 else 1e-6), True


def canonical_arrays(
    split: SplitPredictions, *, candidate: str, scale: float, native_q: bool
) -> dict[str, np.ndarray]:
    """Arrays of one split in the layout `save_canonical_20key_npz` expects (all rows kept)."""
    pred = (split.preds[candidate].astype(np.float64) * float(scale)).astype(np.float32)
    if native_q and split.q is not None:
        q = split.q.astype(np.float32)
    else:
        z9 = np.asarray(common.Z9_FALLBACK, dtype=np.float32)
        q = pred[:, None] + split.vol[:, None] * z9[None, :]
    conf = split.conf if split.conf is not None else np.ones_like(pred, dtype=np.float32)
    inv = (
        split.investable.astype(bool)
        if split.investable is not None
        else np.ones_like(split.valid, dtype=bool)
    )
    ic = (
        split.is_crypto.astype(bool)
        if split.is_crypto is not None
        else np.zeros_like(split.valid, dtype=bool)
    )
    return dict(
        pred=pred,
        y=split.y.astype(np.float32),
        q=q.astype(np.float32),
        vol=split.vol.astype(np.float32),
        adv=split.adv.astype(np.float32),
        exp=split.exp.astype(np.float32),
        aid=split.aid.astype(np.int64),
        day=split.day.astype(np.int64),
        bounds=split.bounds.astype(np.int64),
        conf=conf.astype(np.float32),
        target_valid=split.valid.astype(bool),
        investable=inv,
        is_crypto=ic,
        raw_nan_count=int(split.nonfinite_pred),
    )


def save_canonical_npz(
    path: Path,
    *,
    cal: Mapping[str, np.ndarray],
    ev: Mapping[str, np.ndarray],
    market: str,
    regime: str,
    champion_id: str,
    record_id: str,
) -> Path:
    """Write the archive with the very function our models use, so the audit reads both alike."""
    threads = torch.get_num_threads()
    import train_and_certify_5families_fp32 as s6  # scripts/ must be on sys.path

    torch.set_num_threads(threads)  # importing that script lowers the thread count
    for arr in (cal, ev):
        common.assert_days_sealed(arr["day"], where="canonical archive")
    return s6.save_canonical_20key_npz(
        Path(path),
        cal_arr=cal,
        ev_arr=ev,
        market=market,
        regime=regime,
        champion_id=champion_id,
        record_id=record_id,
        precision=common.PRECISION_TAG,
    )


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run_dir_of(cfg: RunConfig, rival_id: str) -> Path:
    tag = f"__{cfg.tag}" if cfg.tag else ""
    return Path(cfg.out_root) / cfg.market / cfg.dataset_arm / f"{rival_id}__s{cfg.seed}{tag}"


def npz_path_of(cfg: RunConfig, rival_id: str) -> Path:
    tag = f"__{cfg.tag}" if cfg.tag else ""
    name = f"RIVAL__{rival_id}__{cfg.dataset_arm}__s{cfg.seed}{tag}.npz"
    return Path(cfg.out_root) / "npz" / cfg.market / name


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_fingerprint() -> dict[str, str]:
    """SHA-256 of the files that define a rival run."""
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py"))
    launcher = here.parents[3] / "scripts" / "run_rivals_v13_fp32.py"
    if launcher.is_file():
        files.append(launcher)
    return {p.name: _sha256_file(p) for p in files}


def _set_threads(n: int) -> None:
    torch.set_num_threads(max(1, int(n)))


def _resolve_device(cfg: RunConfig) -> torch.device:
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is not available")
    return device


def _train_iterative(
    ctx: RunContext, rival: Rival, stopper: EarlyStopper, resume: dict[str, Any] | None
) -> None:
    """Epochs over every train unit with validation, checkpoints and the stopping rule."""
    epoch, pos = 0, 0
    loss_sum, loss_n, skipped, steps = 0.0, 0, 0, 0
    epoch_train_s = 0.0
    if resume is not None:
        rival.load_state_dict(resume["rival"])
        stopper.load(resume["early"])
        epoch, pos = int(resume["epoch"]), int(resume["pos"])
        loss_sum, loss_n = float(resume["loss_sum"]), int(resume["loss_n"])
        skipped, steps = int(resume["skipped"]), int(resume["steps"])
        epoch_train_s = float(resume["epoch_train_s"])
        torch.set_rng_state(resume["torch_rng"])
        if ctx.device.type == "cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"], ctx.device)

    def snapshot() -> dict[str, Any]:
        return dict(
            epoch=epoch,
            pos=pos,
            rival=rival.state_dict(),
            early=stopper.state(),
            loss_sum=loss_sum,
            loss_n=loss_n,
            skipped=skipped,
            steps=steps,
            epoch_train_s=epoch_train_s + (float(ctx.clock()) - tick),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(ctx.device) if ctx.device.type == "cuda" else None,
            elapsed_s=ctx.total_elapsed_s(),
        )

    while not stopper.should_stop:
        n_units = int(rival.units_per_epoch())
        rival.begin_epoch(epoch)
        tick = float(ctx.clock())
        while pos < n_units:
            loss = rival.train_unit(epoch, pos)
            pos += 1
            if loss is None:
                skipped += 1
            else:
                loss_sum += float(loss)
                loss_n += 1
                steps += 1
            if pos < n_units:
                reason = ctx.pause_reason()
                if reason is not None:
                    ctx.save_state("last", snapshot())
                    raise Paused(reason)
                if ctx.save_due():
                    path = ctx.save_state("last", snapshot())
                    ctx.telemetry.write("checkpoint", epoch=epoch + 1, pos=pos, path=str(path))
        train_s = epoch_train_s + (float(ctx.clock()) - tick)
        t_val = float(ctx.clock())
        val = predict_split(ctx, rival, "val", resumable=False)
        scores = {name: val.ic(name) for name in val.preds}
        head = max(scores, key=lambda k: _finite_or(scores[k]["ic"], float("-inf")))
        val_ic = float(scores[head]["ic"])
        val_s = float(ctx.clock()) - t_val
        improved = stopper.update(val_ic)
        extra = rival.end_epoch(epoch, improved)
        train_loss = loss_sum / loss_n if loss_n else float("nan")
        record = dict(
            epoch=epoch + 1,
            train_loss=train_loss,
            val_ic=val_ic,
            val_icir=scores[head]["icir"],
            val_ic_std=scores[head]["ic_std"],
            val_sessions=scores[head]["sessions"],
            val_head=head,
            val_ic_by_head={k: v["ic"] for k, v in scores.items()},
            improved=bool(improved),
            best_val_ic=stopper.best_score,
            best_epoch=stopper.best_epoch,
            epochs_without_improvement=stopper.bad_epochs,
            units=n_units,
            units_skipped=skipped,
            optimizer_steps_total=steps,
            train_seconds=train_s,
            val_seconds=val_s,
            epoch_seconds=train_s + val_s,
            elapsed_total_s=ctx.total_elapsed_s(),
            **extra,
            **common.memory_snapshot(ctx.device),
        )
        ctx.telemetry.write("epoch", **record)
        epoch += 1
        pos = 0
        loss_sum, loss_n, skipped, epoch_train_s = 0.0, 0, 0, 0.0
        tick = float(ctx.clock())
        if improved:
            ctx.save_state(
                "best",
                dict(epoch=epoch, val_ic=val_ic, val_head=head, rival=rival.state_dict()),
            )
        ctx.save_state("last", snapshot())
        if not stopper.should_stop:
            reason = ctx.pause_reason()
            if reason is not None:
                raise Paused(reason)
    ctx.telemetry.write(
        "early_stop",
        reason=stopper.stop_reason,
        epochs=stopper.epochs_done,
        best_epoch=stopper.best_epoch,
        best_val_ic=stopper.best_score,
    )


def preflight_archive_inputs(source: SessionFeatureSource, timeline: Timeline) -> dict[str, int]:
    """Fail before any training if cal or eval hold values the canonical archive cannot store."""
    rows: dict[str, int] = {}
    for name in ("cal", "eval"):
        lo, hi = timeline.bounds(name)
        total = 0
        for i in range(lo, hi):
            feats = source.get(i)
            for key in ("vol", "adv", "exp"):
                if not bool(np.isfinite(getattr(feats, key)).all()):
                    raise RuntimeError(
                        f"{name} session {i} (day {feats.day}): non-finite {key}; the canonical "
                        "archive only accepts finite values"
                    )
            total += feats.n_assets
        rows[name] = total
    return rows


def _finite_or(value: Any, default: float) -> float:
    return float(value) if value is not None and math.isfinite(float(value)) else default


def run_rival(
    cfg: RunConfig,
    *,
    clock: Clock = time.monotonic,
    pause_flag: threading.Event | None = None,
) -> dict[str, Any]:
    """Train (or resume) one rival and leave its telemetry, checkpoints, archive and receipt."""
    from mars_titan.models.rivals_v13.registry import get_spec
    from mars_titan.training.learning_hold import require_learning_allowed

    require_learning_allowed("el entrenamiento de rivales V13")
    common.refuse_sealed_paths(cfg.data_root, cfg.out_root, cfg.tools_dir, cfg.weights_dir)
    spec = get_spec(cfg.rival)
    cfg.market = cfg.market.strip().upper()
    run_dir = run_dir_of(cfg, spec.rival_id)
    try:
        return _run(cfg, spec, run_dir, clock=clock, pause_flag=pause_flag)
    except Exception as exc:
        if run_dir.is_dir():  # leave the failure in the telemetry of the run, then re-raise
            JsonlTelemetry(run_dir / "telemetry.jsonl").write(
                "error",
                rival=spec.rival_id,
                market=cfg.market,
                dataset_arm=cfg.dataset_arm,
                seed=cfg.seed,
                tag=cfg.tag,
                type=type(exc).__name__,
                message=str(exc)[:2000],
                traceback=traceback.format_exc()[-6000:],
            )
        raise


def _run(
    cfg: RunConfig,
    spec: Any,
    run_dir: Path,
    *,
    clock: Clock,
    pause_flag: threading.Event | None,
) -> dict[str, Any]:
    from mars_titan.data.dataset_v13 import build_block_transforms, load_v13_splits
    from mars_titan.models.rivals_v13.registry import build_rival

    npz_path = npz_path_of(cfg, spec.rival_id)
    receipt_path = run_dir / "receipt.json"
    identity = common.json_safe(cfg.identity())

    stored = common.read_json(run_dir / "config.json")
    if stored is not None and stored.get("identity") != identity:
        raise RuntimeError(
            f"{run_dir} holds a run with another configuration; use a different --tag "
            "instead of mixing two runs in one folder"
        )
    previous = common.read_json(receipt_path)
    if previous is not None and previous.get("status") == STATUS_DONE and npz_path.is_file():
        from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024

        # Fail-closed `< 2024-01-01` seal check BEFORE reusing any cached canonical NPZ
        assert_npz_strictly_pre_2024(npz_path)
        rec_npz = previous.get("npz")
        rec_sha = rec_npz.get("sha256") if isinstance(rec_npz, dict) else None
        if not rec_sha:
            raise RuntimeError(
                f"{run_dir}: cached receipt missing npz.sha256; refusing unverified reuse"
            )
        actual_sha = _sha256_file(npz_path)
        if str(actual_sha) != str(rec_sha):
            raise RuntimeError(
                f"{run_dir}: cached NPZ SHA-256 mismatch ({actual_sha} != {rec_sha}); "
                "refusing tampered or replaced archive"
            )
        # Fail-closed identity & dataset integrity check (even when config.json is absent)
        if previous.get("identity") != identity:
            raise RuntimeError(
                f"{run_dir}: cached receipt identity mismatch or missing; refusing reuse"
            )
        rec_data = previous.get("data")
        if not isinstance(rec_data, dict):
            raise RuntimeError(
                f"{run_dir}: cached receipt missing dataset summary (`data`); refusing reuse"
            )
        if stored is not None and "data" in stored and stored.get("data") != rec_data:
            raise RuntimeError(
                f"{run_dir}: config.json dataset summary disagrees with receipt.json; "
                "refusing reuse"
            )
        wanted_c = str(cfg.blocks).strip()
        transforms_c: list[Any] = []
        if wanted_c != "none":
            names_c = (
                None
                if wanted_c == "auto"
                else [b.strip() for b in wanted_c.split(",") if b.strip()]
            )
            transforms_c = list(
                build_block_transforms(
                    cfg.market, cfg.data_root, names_c, dataset_arm=cfg.dataset_arm
                )
            )
        splits_c = load_v13_splits(
            cfg.market, cfg.dataset_arm, cfg.data_root, transforms=transforms_c
        )
        # Verify on-disk store & block file bytes match recorded SHA-256 digests
        seen_stores: set[int] = set()
        for sp_name in common.SPLIT_NAMES:
            seq_c = splits_c.get(sp_name)
            for st_part, _ in getattr(seq_c, "_parts", ()):
                if id(st_part) not in seen_stores and callable(
                    getattr(st_part, "verify_files", None)
                ):
                    seen_stores.add(id(st_part))
                    st_part.verify_files()
        for fn_c in transforms_c:
            for blk_c in getattr(fn_c, "blocks", ()):
                if callable(getattr(blk_c, "verify_files", None)):
                    blk_c.verify_files()
        cur_data_summary = common.json_safe(Timeline(splits_c).summary())
        if rec_data != cur_data_summary:
            raise RuntimeError(
                f"{run_dir}: dataset changed since cached receipt was produced; "
                "refusing stale cached NPZ"
            )
        return dict(previous, already_done=True)

    device = _resolve_device(cfg)
    _set_threads(cfg.threads)
    fp32 = common.enforce_strict_fp32(device, hardware=cfg.hardware)
    if device.type == "cuda" and cfg.gpu_mem_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(float(cfg.gpu_mem_fraction), device)
    common.seed_everything(cfg.seed)

    # Same data as our models: the verified feature blocks are joined to physics_v4.
    wanted = str(cfg.blocks).strip()
    transforms: list[Any] = []
    if wanted != "none":
        names = None if wanted == "auto" else [b.strip() for b in wanted.split(",") if b.strip()]
        transforms = list(
            build_block_transforms(cfg.market, cfg.data_root, names, dataset_arm=cfg.dataset_arm)
        )
    splits = load_v13_splits(cfg.market, cfg.dataset_arm, cfg.data_root, transforms=transforms)
    timeline = Timeline(splits)
    for name in common.SPLIT_NAMES:
        lo, hi = timeline.bounds(name)
        if hi <= lo:
            raise RuntimeError(f"the split {name!r} is empty")
    data_summary = timeline.summary()
    if stored is not None and stored.get("data") != common.json_safe(data_summary):
        raise RuntimeError(f"{run_dir}: the dataset changed since this run started")
    run_dir.mkdir(parents=True, exist_ok=True)
    if stored is None:
        common.atomic_write_json(
            run_dir / "config.json",
            dict(identity=identity, data=data_summary, rival_id=spec.rival_id),
        )

    scaler: RobustScaler | None = None
    if spec.normalize == "robust_train":
        scaler_path = run_dir / "scaler.pt"
        if scaler_path.is_file():
            scaler = RobustScaler.from_state(
                torch.load(scaler_path, map_location="cpu", weights_only=True)
            )
        else:
            scaler = RobustScaler.fit(timeline, seed=cfg.seed)
            state = scaler.state()
            common.atomic_write(scaler_path, lambda fh: torch.save(state, fh))
    source = SessionFeatureSource(timeline, cache_sessions=cfg.cache_sessions, scaler=scaler)
    archive_rows = preflight_archive_inputs(source, timeline)

    telemetry = JsonlTelemetry(
        run_dir / "telemetry.jsonl",
        base=dict(
            rival=spec.rival_id,
            market=cfg.market,
            dataset_arm=cfg.dataset_arm,
            seed=cfg.seed,
            tag=cfg.tag,
        ),
    )
    ctx = RunContext(
        cfg=cfg,
        spec=spec,
        run_dir=run_dir,
        device=device,
        timeline=timeline,
        source=source,
        telemetry=telemetry,
        clock=clock,
        pause_flag=pause_flag,
    )
    rival = build_rival(spec, ctx)
    n_params = int(rival.n_parameters())
    stopper = EarlyStopper(cfg.min_epochs, cfg.patience, cfg.min_delta, cfg.max_epochs)
    resume = ctx.load_state("last") if rival.iterative else None
    ctx.prior_elapsed_s = float(
        (resume or {}).get("elapsed_s", (previous or {}).get("elapsed_total_s", 0.0)) or 0.0
    )
    telemetry.write(
        "resume" if (resume is not None or previous is not None) else "start",
        device=str(device),
        fp32=fp32,
        n_parameters=n_params,
        origin=spec.origin,
        inputs=spec.inputs,
        data=data_summary,
        hyperparameters=rival.describe(),
        threads=torch.get_num_threads(),
        pid=os.getpid(),
        **common.memory_snapshot(device),
    )

    base_receipt: dict[str, Any] = dict(
        receipt_version=1,
        rival=spec.rival_id,
        cli_name=spec.name,
        origin=spec.origin,
        reference=spec.reference,
        inputs=spec.inputs,
        market=cfg.market,
        dataset_arm=cfg.dataset_arm,
        seed=cfg.seed,
        tag=cfg.tag,
        identity=identity,
        data=data_summary,
        feature_dim=source.feature_dim,
        context_dim=source.context_dim,
        archive_rows=archive_rows,
        n_parameters=n_params,
        hyperparameters=rival.describe(),
        device=str(device),
        fp32_strict=fp32,
        precision=common.PRECISION_TAG,
        stopping_rule=dict(
            metric="mean per-session Spearman rank IC on validation",
            min_epochs=cfg.min_epochs,
            patience=cfg.patience,
            min_delta=cfg.min_delta,
            max_epochs_safety=cfg.max_epochs,
        ),
        telemetry=str(run_dir / "telemetry.jsonl"),
        run_dir=str(run_dir),
        code_sha256=code_fingerprint(),
    )

    def paused(reason: str) -> dict[str, Any]:
        receipt = dict(
            base_receipt,
            status=STATUS_PAUSED,
            stop_reason=reason,
            epochs=stopper.epochs_done,
            best_epoch=stopper.best_epoch,
            best_val_ic=_finite_or(stopper.best_score, float("nan")),
            elapsed_total_s=ctx.total_elapsed_s(),
        )
        common.atomic_write_json(receipt_path, receipt)
        telemetry.write("paused", reason=reason, epochs=stopper.epochs_done)
        return receipt

    fit_info: dict[str, Any] = {}
    try:
        if rival.iterative:
            if (resume or {}).get("early", {}).get("stop_reason"):
                stopper.load(resume["early"])  # training had ended; only the archive is missing
            else:
                _train_iterative(ctx, rival, stopper, resume)
            best = ctx.load_state("best")
            if best is None:
                raise RuntimeError("training ended without a best checkpoint")
            rival.load_state_dict(best["rival"])
        else:
            fit_info = dict(rival.fit_once() or {})

        common.assert_no_autocast(device)
        val = predict_split(ctx, rival, "val", resumable=True)
        val_scores = {name: val.ic(name) for name in val.preds}
        head = max(val_scores, key=lambda k: _finite_or(val_scores[k]["ic"], float("-inf")))
        scale, fallback = 1.0, False
        calibrate = spec.output_units == "score" and cfg.scale_calibration == "auto"
        if calibrate:
            scale, fallback = fit_val_scale(val.preds[head], val.y, val.valid)
        cal = predict_split(ctx, rival, "cal", resumable=True)
        ev = predict_split(ctx, rival, "eval", resumable=True)
    except Paused as pause:
        return paused(pause.reason)

    native_q = spec.output_units == "return"
    cal_arr = canonical_arrays(cal, candidate=head, scale=scale, native_q=native_q)
    ev_arr = canonical_arrays(ev, candidate=head, scale=scale, native_q=native_q)
    record_id = f"rivals_v13__{spec.rival_id}__{cfg.market}__{cfg.dataset_arm}__s{cfg.seed}"
    if cfg.tag:
        record_id += f"__{cfg.tag}"
    save_canonical_npz(
        npz_path,
        cal=cal_arr,
        ev=ev_arr,
        market=cfg.market,
        regime=f"{cfg.market}_{cfg.dataset_arm}",
        champion_id=spec.rival_id,
        record_id=record_id,
    )
    from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import (
        load_canonical_eval_arrays,
    )

    audit_view = load_canonical_eval_arrays(npz_path)
    for key in ("predict_val", "predict_cal", "predict_eval"):
        ctx.drop_state(key)

    def split_report(split: SplitPredictions) -> dict[str, Any]:
        return dict(
            split.ic(head),
            rows=int(split.y.shape[0]),
            rows_without_prediction=int((~split.covered).sum()),
            nonfinite_predictions=int(split.nonfinite_pred),
            nonfinite_labels=int(split.nonfinite_y),
            first_day=int(split.day.min()) if split.day.size else None,
            last_day=int(split.day.max()) if split.day.size else None,
        )

    receipt = dict(
        base_receipt,
        status=STATUS_DONE,
        stop_reason=stopper.stop_reason if rival.iterative else "one_shot_fit",
        epochs=stopper.epochs_done,
        best_epoch=stopper.best_epoch,
        best_val_ic=_finite_or(stopper.best_score, float("nan")),
        fit=fit_info,
        hyperparameters=rival.describe(),
        selected_head=head,
        val_ic_by_head={k: v["ic"] for k, v in val_scores.items()},
        scale_calibration=dict(applied=bool(calibrate), slope=float(scale), fallback=fallback),
        val=split_report(val),
        cal=split_report(cal),
        eval=split_report(ev),
        eval_note="la IC de eval es informativa: nunca interviene en ninguna selección",
        npz=dict(path=str(npz_path), bytes=npz_path.stat().st_size, sha256=_sha256_file(npz_path)),
        audit_loader=dict(
            ok=True,
            sessions=len(audit_view["bounds"]),
            rows=int(audit_view["pred"].shape[0]),
            max_day=int(audit_view["max_day"]),
            nan_count=int(audit_view["nan_count"]),
        ),
        elapsed_total_s=ctx.total_elapsed_s(),
        **common.memory_snapshot(device),
    )
    common.atomic_write_json(receipt_path, receipt)
    telemetry.write(
        "done",
        npz=str(npz_path),
        val_ic=receipt["val"]["ic"],
        cal_ic=receipt["cal"]["ic"],
        eval_ic=receipt["eval"]["ic"],
        selected_head=head,
        elapsed_total_s=receipt["elapsed_total_s"],
    )
    return receipt

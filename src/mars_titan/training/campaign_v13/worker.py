"""Worker process of the V13 campaign: claim a job, run it guarded, write its receipt.

One job can never take the node down: any error is caught, recorded with its traceback and the
worker moves on. A pause requested by the budget ends the worker after the running job has saved
its checkpoint, and the next launch resumes that job first.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mars_titan.training.campaign_v13.budget import RelayBudget
from mars_titan.training.campaign_v13.jobs import (
    ARM_CONTINUOUS,
    DEFAULT_ARM_DATASETS,
    KIND_FAMILY,
    KIND_V12_5,
    KIND_V12_5_LADDER,
    KIND_V12_6,
    KIND_V12_7,
    JobSpec,
)
from mars_titan.training.campaign_v13.kernel_gate import (
    BENCH_ALPHA,
    BENCH_MIN_REPEAT_MS,
    BENCH_REPEATS,
    DECISION_SCHEMA,
    SLOWER_MARGIN,
    KernelGateError,
    KernelMonitor,
    KernelSession,
    activate_custom_kernels,
    arch_tag_for_device,
    clamp_shape,
    configure_persistent_triton_cache,
    decide_activation,
    decision_key,
    decision_mismatch,
    format_decision,
    gpu_contention,
    kernel_code_fingerprint,
    measure_rows,
)
from mars_titan.training.campaign_v13.oom_guard import (
    OOMExhaustedError,
    free_gpu_memory,
    is_oom_error,
)
from mars_titan.training.campaign_v13.queue import (
    FINAL_STATUSES,
    JobQueue,
    read_json,
    write_json_atomic,
)
from mars_titan.training.campaign_v13.receipts import (
    ablation_fingerprint,
    append_jsonl_locked,
    code_fingerprint,
    data_fingerprint,
    sha256_file,
    verify_splits,
)
from mars_titan.training.campaign_v13.sessions import ablate_blocks
from mars_titan.training.campaign_v13.telemetry import HostSampler, RotatingJsonlGz, StepTelemetry
from mars_titan.training.learning_hold import LearningHoldError, require_learning_allowed

SEALED_NAME = "holdout_2024"
# Pauses decided by a trainer itself (not by the relay budget): the job waits for the next relay
# and the worker goes on with the rest of the queue.
JOB_LEVEL_PAUSES: tuple[str, ...] = ("command_paused",)
HARDWARE_CHOICES: tuple[str, ...] = ("rtx_pro_6000", "dgx_gb10", "h100_80gb")
# Loss modules whose forward output is recorded per component (hooked at construction).
LOSS_CLASSES: tuple[str, ...] = (
    "mars_titan.models.mmarrs.granular_heads:MMARRSMultiTaskLoss",
    "mars_titan.models.mmarrs.pareto_v12_sota:StrictFP32MultiTaskLosses",
    "mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7:DecisionFocusedNetSharpeLoss",
)

DEFAULT_KNOBS: dict[str, Any] = dict(
    arm_datasets=dict(DEFAULT_ARM_DATASETS),
    # 5-family trainer (adaptive stop: these are floors, patience and a safety ceiling)
    min_epochs=6,
    max_epochs_safety=200,
    patience=4,
    warmdown_epochs=3,
    overfit_gap_patience=3,
    jepa_min_epochs=2,
    jepa_max_epochs=6,
    jepa_patience=2,
    gross_floor=0.65,
    lr_policy="spec",  # "spec": muP once (trainer's own); "dgx10h": also pre-scaled by 128 / D
    # size ladder
    ladder=True,
    ladder_candidates=3,
    ladder_geometry="geometric",  # recommended width, about half and about a quarter of it
    ladder_stretch_epochs=1,
    ladder_keep=[2, 1],
    ladder_max_stretch_hours=2.0,
    max_width=None,
    fallback_widths=[512, 384, 256],
    allow_short_history=False,
    # V12 line
    v12_min_epochs=3,
    v12_patience=4,
    v12_pool_sessions=8,
    v12_jepa_min_epochs=2,
    v12_jepa_max_epochs=8,
    v12_jepa_patience=2,
    v12_6_max_epochs=200,
    v12_7_max_epochs=None,  # None: no cap when the trainer supports it (patience decides)
    v12_7_min_epochs=4,
    v12_7_patience=3,
    v12_7_window_sessions=12,
    max_attempts=2,
    # data
    blocks="verificados",  # feature blocks: "verificados" (all verified), "ninguno" or "a,b,c"
    host_list_max_gb=None,  # small lazy splits held in host memory (default 6 GB, DGX 2 GB)
    gpu_preload_max_fraction=0.2,
    prefetch_depth=4,
    probe_headroom=0.9,
    # None: gradient checkpointing starts off and only the out-of-memory guard turns it on;
    # an integer turns it on from that width upwards (it trades time for memory, same gradients)
    grad_ckpt_from_width=None,
    # custom kernels
    allow_kernel_fallback=False,
    kernel_policy="measured",  # "measured": clearly-slower kernels use the reference path
    kernel_bench_iters=3,  # least calls per timed repeat (every repeat lasts >= 15 ms)
    kernel_decision_timeout_min=30.0,  # limit of the one-off measurement before the workers
)


class JobPaused(Exception):  # noqa: N818 - a control-flow signal, not an error
    """Raised by a trainer adapter to stop a job cleanly when nothing new has to be saved."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = str(reason)


@dataclass
class WorkerConfig:
    """Everything a worker process needs; it travels to the subprocess as JSON."""

    node: str
    hardware: str
    data_root: str
    out_root: str
    campaign_id: str
    session_id: str
    session_start: float
    relay_hours: float
    worker_index: int = 0
    workers: int = 1
    max_job_hours: float | None = None
    ccu_rate: float = 0.0
    ccu_budget: float | None = None
    ccu_prior: float = 0.0
    stop_margin_s: float = 600.0
    only: str | None = None
    dry_run: bool = False
    gpu_mem_fraction: float | None = None
    telemetry_every: int = 50
    host_interval_s: float = 20.0
    query_gpu: bool = True
    parent_pid: int | None = None
    max_jobs: int | None = None
    kernel_decision: str | None = None  # the campaign's kernel table, measured by the launcher
    knobs: dict[str, Any] = field(default_factory=dict)

    def knob(self, name: str) -> Any:
        return self.knobs.get(name, DEFAULT_KNOBS[name])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WorkerConfig:
        names = cls.__dataclass_fields__
        return cls(**{key: raw[key] for key in names if key in raw})


@dataclass(frozen=True)
class CampaignPaths:
    """<out-root>/<campaign-id>/<node>/{status.json,receipts.jsonl,telemetry,checkpoints,npz}."""

    node_dir: Path

    @classmethod
    def from_config(cls, cfg: WorkerConfig) -> CampaignPaths:
        from mars_titan.data.crypto_context_v13 import SEALED_MODE_B_PATH_TOKENS

        for label, raw in (("data root", cfg.data_root), ("out root", cfg.out_root)):
            p = Path(str(raw))
            candidates = (str(p),)
            try:
                resolved = str(p.resolve(strict=False))
                if resolved != candidates[0]:
                    candidates = (candidates[0], resolved)
            except OSError:
                pass
            for cand in candidates:
                low = cand.lower().replace("\\", "/")
                for tok in SEALED_MODE_B_PATH_TOKENS:
                    if tok in low:
                        raise ValueError(
                            f"the {label} {raw!r} matches sealed token {tok!r}: sealed data is refused"
                        )
        node_dir = Path(cfg.out_root) / cfg.campaign_id / cfg.node
        return cls(node_dir / "dry_run" if cfg.dry_run else node_dir)

    @property
    def queue_dir(self) -> Path:
        return self.node_dir / "queue"

    @property
    def telemetry_dir(self) -> Path:
        return self.node_dir / "telemetry"

    @property
    def checkpoints_dir(self) -> Path:
        return self.node_dir / "checkpoints"

    @property
    def npz_dir(self) -> Path:
        return self.node_dir / "npz"

    @property
    def workers_dir(self) -> Path:
        return self.node_dir / "workers"

    @property
    def logs_dir(self) -> Path:
        return self.node_dir / "logs"

    @property
    def sessions_dir(self) -> Path:
        return self.node_dir / "sessions"

    @property
    def receipts_path(self) -> Path:
        return self.node_dir / "receipts.jsonl"

    @property
    def status_path(self) -> Path:
        return self.node_dir / "status.json"

    @property
    def kernels_dir(self) -> Path:
        return self.node_dir / "kernels"

    @property
    def stop_file(self) -> Path:
        return self.node_dir / "STOP"

    @property
    def ledger_path(self) -> Path:
        return self.node_dir / "ccu_ledger.json"

    @property
    def config_path(self) -> Path:
        return self.node_dir / "campaign_config.json"


@dataclass
class JobOutcome:
    """What an adapter returns: final status, receipt fields and state to keep for a resume."""

    status: str  # done | paused
    receipt: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None


class SplitsCache:
    """Sessions of the last arms a worker used, verified once (seal and FP32) when loaded."""

    def __init__(self, loader: Callable[[str, str], Mapping[str, Any]], cfg: WorkerConfig) -> None:
        self._loader = loader
        self._cfg = cfg
        self._entries: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
        self._order: list[tuple[str, str]] = []

    def current_key(self) -> tuple[str, str] | None:
        return self._order[-1] if self._order else None

    def get(self, market: str, arm: str) -> tuple[Any, dict[str, Any]]:
        key = (market, arm)
        if key in self._entries:
            self._order.remove(key)
            self._order.append(key)
            return self._entries[key]
        capacity = 2 if market == "CN" else 1  # US sessions are several times larger
        while self._order and (len(self._order) >= capacity or self._order[0][0] != market):
            self._entries.pop(self._order.pop(0), None)
            free_gpu_memory()
        splits = self._loader(market, arm)
        verified = verify_splits(splits, market=market)
        dataset = str(self._cfg.knob("arm_datasets").get(arm, arm))
        fingerprint = data_fingerprint(
            splits, market=market, arm=arm, dataset=dataset, verified=verified
        )
        self._entries[key] = (splits, fingerprint)
        self._order.append(key)
        return self._entries[key]


def verified_blocks(data_root: Path, market: str) -> list[dict[str, Any]]:
    """Feature blocks under <data_root>/blocks/<MKT>/ that carry a VERIFIED.json, with its hash."""
    folder = Path(data_root) / "blocks" / market
    found: list[dict[str, Any]] = []
    if not folder.is_dir():
        return found
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if SEALED_NAME in entry.name or not entry.is_dir():
            continue
        marker = entry / "VERIFIED.json"
        if not marker.is_file():
            continue
        declared: dict[str, Any] = {}
        with contextlib.suppress(OSError, ValueError):
            raw = json.loads(marker.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                declared = {k: v for k, v in raw.items() if isinstance(v, str | int | float | bool)}
        found.append(dict(block=entry.name, verified_sha256=sha256_file(marker), declared=declared))
    return found


def resolve_block_transforms(
    cfg: WorkerConfig,
    market: str,
    *,
    dataset_arm: str | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Session transforms of the requested feature blocks and what the receipt says about them."""
    mode = str(cfg.knob("blocks") or "verificados").strip()
    info: dict[str, Any] = dict(requested=mode, loaded=[], status="disabled")
    if mode.lower() in ("ninguno", "none", "off", ""):
        return (), info
    from mars_titan.data import dataset_v13

    info["verified_on_disk"] = verified_blocks(Path(cfg.data_root), market)
    builder = getattr(dataset_v13, "build_block_transforms", None)
    if builder is None:
        info["status"] = "builder_unavailable"
        return (), info
    names = None
    if mode.lower() not in ("verificados", "verified", "all", "todos"):
        names = [part.strip() for part in mode.split(",") if part.strip()]
    transforms = tuple(builder(market, Path(cfg.data_root), blocks=names, dataset_arm=dataset_arm))
    for fn in transforms:
        layout = getattr(fn, "layout", None)
        fingerprint = getattr(fn, "fingerprint", None)
        if isinstance(layout, Mapping):  # dataset_v13.BlockAugmenter: one entry per joined block
            info["mode"] = getattr(fn, "mode", None)
            info["scale"] = getattr(fn, "scale", None)
            info["transform_sha256"] = str(fingerprint()) if callable(fingerprint) else None
            for name, entry in layout.items():
                info["loaded"].append(
                    dict(
                        name=str(name),
                        sha256=entry.get("sha256"),
                        scaler_sha256=entry.get("scaler_sha256"),
                        physics_offset=entry.get("physics_offset"),
                        feature_width=entry.get("physics_feature_width"),
                        mask_width=entry.get("physics_mask_width"),
                        keys=entry.get("keys"),
                    )
                )
        else:
            name = getattr(fn, "name", None) or getattr(fn, "__name__", type(fn).__name__)
            info["loaded"].append(dict(name=str(name), sha256=getattr(fn, "sha256", None)))
    info["status"] = "loaded" if info["loaded"] else "no_verified_blocks"
    return transforms, info


STORE_KINDS: tuple[str, ...] = (KIND_FAMILY, KIND_V12_5, KIND_V12_5_LADDER, KIND_V12_6, KIND_V12_7)


def missing_store_parts(data_root: str | Path, job: JobSpec) -> list[str]:
    """Session stores a job needs that are not finalised under data_root (empty when ready)."""
    if job.kind not in STORE_KINDS:
        return []
    root = Path(data_root) / "store" / job.market
    parts = ["modern", "century"] if job.arm == ARM_CONTINUOUS else ["modern"]
    return [
        f"{job.market}/{part}" for part in parts if not (root / part / "manifest.json").is_file()
    ]


def default_splits_loader(cfg: WorkerConfig) -> Callable[[str, str], Mapping[str, Any]]:
    """Loader backed by mars_titan.data.dataset_v13.load_v13_splits (lazy session sequences)."""

    def load(market: str, arm: str) -> Mapping[str, Any]:
        from mars_titan.data.dataset_v13 import load_v13_splits

        dataset = str(cfg.knob("arm_datasets").get(arm, arm))
        transforms, blocks = resolve_block_transforms(cfg, market, dataset_arm=dataset)
        splits = dict(load_v13_splits(market, dataset, Path(cfg.data_root), transforms=transforms))
        splits["campaign_blocks"] = blocks
        return splits

    return load


class JobContext:
    """Handles a trainer adapter uses while it runs one job."""

    def __init__(
        self,
        *,
        job: JobSpec,
        cfg: WorkerConfig,
        paths: CampaignPaths,
        budget: RelayBudget,
        queue: JobQueue,
        state: dict[str, Any],
        steps: StepTelemetry,
        writers: dict[str, RotatingJsonlGz],
        sampler: HostSampler | None,
        heartbeat: dict[str, Any],
        splits_cache: SplitsCache,
        device: Any,
        bw_profile: Any,
        epoch_priors: dict[tuple[str, str], float],
        kernels: KernelSession,
    ) -> None:
        self.kernels = kernels
        self.job = job
        self.cfg = cfg
        self.paths = paths
        self.budget = budget
        self.queue = queue
        self.state = state
        self.steps = steps
        self.sampler = sampler
        self.device = device
        self.bw_profile = bw_profile
        self._writers = writers
        self._heartbeat = heartbeat
        self._splits_cache = splits_cache
        self._epoch_priors = epoch_priors
        self.clock = budget.clock
        self._claimed_at = float(self.clock())
        self.prior_elapsed_s = float(state.get("elapsed_s", 0.0) or 0.0)
        self.phase_seconds: dict[str, float] = {}
        self.oom_events: list[dict[str, Any]] = []
        self.worker = f"w{cfg.worker_index}"

    def knob(self, name: str) -> Any:
        return self.cfg.knob(name)

    # ---- time and budget
    def attempt_elapsed_s(self) -> float:
        return max(0.0, float(self.clock()) - self._claimed_at)

    def job_elapsed_s(self) -> float:
        return self.prior_elapsed_s + self.attempt_elapsed_s()

    def stop_reason(self, *, next_unit_s: float = 0.0) -> str | None:
        return self.budget.job_stop_reason(
            job_elapsed_s=self.job_elapsed_s(), next_unit_s=next_unit_s
        )

    def epoch_prior(self) -> float:
        """Last epoch duration seen on this market and arm (0 when unknown)."""
        return float(self._epoch_priors.get((self.job.market, self.job.arm), 0.0))

    def note_epoch_seconds(self, seconds: float) -> None:
        if seconds > 0.0:
            self._epoch_priors[(self.job.market, self.job.arm)] = float(seconds)

    # ---- phases and telemetry
    def set_phase(self, phase: str, **fields: Any) -> None:
        self.steps.set_context(phase=phase, **fields)
        self._heartbeat.update(phase=phase, **fields)

    @contextlib.contextmanager
    def phase(self, name: str, **fields: Any) -> Iterator[None]:
        previous = self._heartbeat.get("phase")
        self.set_phase(name, **fields)
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add_phase_seconds(name, time.perf_counter() - start)
            if previous is not None:
                self.set_phase(str(previous))

    def add_phase_seconds(self, name: str, seconds: float) -> None:
        self.phase_seconds[name] = self.phase_seconds.get(name, 0.0) + max(0.0, float(seconds))

    def _base(self) -> dict[str, Any]:
        return dict(
            ts=time.time(),
            job_id=self.job.job_id,
            model_id=self.job.model_id,
            market=self.job.market,
            arm=self.job.arm,
            seed=self.job.seed,
            worker=self.worker,
        )

    def epoch_record(self, **fields: Any) -> None:
        self._writers["epochs"].write(dict(self._base(), kind="epoch", **fields))
        progress = {k: fields[k] for k in ("epoch", "val_score", "candidate") if k in fields}
        self._heartbeat.update(progress)
        if self.sampler is not None:
            self.sampler.note_peaks()

    def event(self, event: str, **fields: Any) -> None:
        self._writers["events"].write(dict(self._base(), kind="event", event=event, **fields))

    def oom_event(self, event: dict[str, Any]) -> None:
        self.oom_events.append(dict(event))
        self.event("oom", **{k: v for k, v in event.items() if k != "event"})

    def save_state(self, **fields: Any) -> None:
        self.state.update(fields)
        self.queue.update(self.job.job_id, **fields)

    def load_splits(self) -> tuple[Any, dict[str, Any]]:
        """Sessions and data fingerprint of this job (with its ablated blocks zeroed, if any)."""
        with self.phase("load_data"):
            splits, fingerprint = self._splits_cache.get(self.job.market, self.job.arm)
            blocks = [str(block) for block in self.job.params.get("ablate_blocks") or []]
            if blocks:
                splits, record = ablate_blocks(splits, blocks)
                fingerprint = ablation_fingerprint(fingerprint, record)
                self.event("blocks_ablated", blocks=blocks, columns=record["columns"])
            return splits, fingerprint

    def vram_budget_gb(self) -> float | None:
        """GPU memory this worker may use for the running job (None without a GPU or a cap)."""
        if getattr(self.device, "type", "cpu") != "cuda":
            return None
        import torch

        total = torch.cuda.get_device_properties(self.device).total_memory / 1024.0**3
        fraction = resolve_gpu_fraction(self.cfg, self.bw_profile, exclusive=self.job.exclusive)
        return float(total) * float(fraction) if fraction is not None else float(total)

    def host_list_budget_gb(self) -> float:
        value = self.knob("host_list_max_gb")
        if value is not None:
            return float(value)
        return 2.0 if self.cfg.hardware == "dgx_gb10" else 6.0


def setup_runtime(cfg: WorkerConfig) -> tuple[Any, Any, dict[str, Any]]:
    """Strict FP32 runtime for this process: no TF32, no autocast, profile and custom kernels."""
    import torch

    from mars_titan.ops.blackwell_fp32_profile import (
        apply_blackwell_fp32_profile,
        build_blackwell_profile,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    profile = build_blackwell_profile(
        cfg.hardware if device.type == "cuda" else "cpu", precision="fp32_strict"
    )
    apply_blackwell_fp32_profile(profile)
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("strict FP32 violated: TF32 is enabled after applying the profile")
    if device.type == "cuda":
        cache_root = (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mars_titan" / "triton"
        )
        configure_persistent_triton_cache(cache_root, cfg.hardware, device)
        fraction = resolve_gpu_fraction(cfg, profile)
        if fraction is not None:
            torch.cuda.set_per_process_memory_fraction(float(fraction), 0)
    kernel_env = activate_custom_kernels(cfg.hardware, device)
    return device, profile, kernel_env


# Assets of the last modern session when the store manifest cannot be read.
NOMINAL_ROWS: dict[str, int] = {"CN": 810, "US": 4158, "CRYPTO": 431}


def _block_feature_mask_widths(bdir: Path, bm: Mapping[str, Any]) -> tuple[int, int]:
    """Read `(feat_width, mask_width)` for a V13/V14 feature block (CSR or dense)."""
    lead = 2 if bm.get("per_asset") else 1
    feat_shape = bm.get("feat_shape")
    if isinstance(feat_shape, list | tuple) and feat_shape:
        fw = int(math.prod(int(x) for x in feat_shape))
    else:
        shape = bm.get("shape")
        if isinstance(shape, list | tuple) and len(shape) > lead:
            fw = int(math.prod(int(x) for x in shape[lead:]))
        else:
            fw = int(
                bm.get("feature_width") or bm.get("width") or len(bm.get("feature_names") or ())
            )

    mask_shape = bm.get("mask_shape")
    if isinstance(mask_shape, list | tuple) and mask_shape:
        mw = int(math.prod(int(x) for x in mask_shape))
    elif bm.get("mask_width") is not None:
        mw = int(bm["mask_width"])
    else:
        mask_file = bdir / "mask.npy"
        mw = -1
        if mask_file.is_file():
            with contextlib.suppress(Exception):
                import numpy as np

                m_arr = np.load(mask_file, mmap_mode="r")
                mw = (
                    int(math.prod(int(x) for x in m_arr.shape[lead:]))
                    if len(m_arr.shape) > lead
                    else 1
                )
        if mw < 0:
            mw = fw if bm.get("dtype_mask") else 0
    return max(0, fw), max(0, mw)


def market_shape_stats(
    data_root: str | Path,
    market: str,
    *,
    include_century: bool = False,
) -> dict[str, Any]:
    """Read real per-session row distribution and physics_dim from store + block manifests."""
    root = Path(data_root)
    counts: list[int] = []
    n_last = 0
    base_phys_dim: int | None = None
    kinds = ("modern", "century") if include_century else ("modern",)
    for kind in kinds:
        manifest_path = root / "store" / str(market) / kind / "manifest.json"
        with contextlib.suppress(OSError, ValueError, KeyError, IndexError, TypeError):
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            sessions = raw.get("sessions") or []
            kind_counts = [max(0, int(s[2]) - int(s[1])) for s in sessions if len(s) >= 3]
            if kind_counts:
                counts.extend(kind_counts)
                if kind == "modern":
                    n_last = kind_counts[-1]
            if base_phys_dim is None:
                dims = (
                    raw.get("dims")
                    or (raw.get("meta") or {}).get("splits_meta", {}).get("dims")
                    or {}
                )
                if dims.get("physics_dim"):
                    base_phys_dim = int(dims["physics_dim"])
    # Add verified feature-block physics widths (V14 canonical `<root>/blocks/<market>/`
    # with fallback to legacy `<root>/store/<market>/blocks/`).
    extra_phys = 0
    primary_blocks_dir = root / "blocks" / str(market)
    legacy_blocks_dir = root / "store" / str(market) / "blocks"
    use_primary = primary_blocks_dir.is_dir()
    blocks_dir = primary_blocks_dir if use_primary else legacy_blocks_dir
    if blocks_dir.is_dir():
        for bdir in sorted(blocks_dir.iterdir()):
            if not bdir.is_dir():
                continue
            bman = bdir / "manifest.json"
            if not bman.is_file():
                continue
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                bm = json.loads(bman.read_text(encoding="utf-8"))
                if bm.get("verified") is False:
                    continue
                if use_primary and not (
                    (bdir / "VERIFIED.json").is_file() or bm.get("verified") is True
                ):
                    continue
                if bm.get("join_mode", "physics_concat") != "physics_concat":
                    continue
                fw, mw = _block_feature_mask_widths(bdir, bm)
                extra_phys += fw + mw
    physics_dim = (base_phys_dim + extra_phys) if base_phys_dim is not None else None
    if not counts:
        nom = NOMINAL_ROWS.get(str(market).upper(), 810)
        return dict(
            n_last=nom,
            n_median=nom,
            n_p95=nom,
            n_max=nom,
            n_sessions=0,
            physics_dim=physics_dim,
        )
    s_counts = sorted(counts)
    n_s = len(s_counts)
    n_med = s_counts[n_s // 2]
    n_p95 = s_counts[min(n_s - 1, int(0.95 * (n_s - 1)))]
    n_max = s_counts[-1]
    return dict(
        n_last=n_last if n_last > 0 else n_max,
        n_median=n_med,
        n_p95=n_p95,
        n_max=n_max,
        n_sessions=n_s,
        physics_dim=physics_dim,
    )


def resolve_data_physics_signature(
    data_root: str | Path,
    markets: Sequence[str] = ("CN", "US", "CRYPTO"),
) -> tuple[int | None, str | None]:
    """Return `(max_physics_dim, per_market_signature)` across available store markets."""
    dims: dict[str, int] = {}
    for mkt in markets:
        stats = market_shape_stats(data_root, str(mkt))
        pdim = stats.get("physics_dim")
        if pdim is not None and int(pdim) > 0:
            dims[str(mkt).upper()] = int(pdim)
    if not dims:
        return None, None
    sig = ",".join(f"{m}:{dims[m]}" for m in sorted(dims))
    return max(dims.values()), sig


def market_rows(
    data_root: str | Path,
    market: str,
    *,
    include_century: bool = False,
) -> int:
    """Maximum cross-section N of a market from store manifests (falls back to nominal)."""
    stats = market_shape_stats(data_root, market, include_century=include_century)
    return int(stats["n_max"])


def _utc_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensure_kernel_decision(
    cfg: WorkerConfig,
    shapes: Sequence[tuple[int, int]],
    *,
    remeasure: bool = False,
    runtime: tuple[Any, Any, dict[str, Any]] | None = None,
    monitor: KernelMonitor | None = None,
    on_gpu: bool | None = None,
    contention: Callable[..., dict[str, Any]] | None = None,
    min_repeat_ms: float = BENCH_MIN_REPEAT_MS,
    physics_dim: int | None = None,
    shape_signature: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """Measure the custom kernels once for this campaign and GPU, or reuse the stored table.

    It runs before any worker starts, alone on the GPU. The table lives in
    <node>/kernels/decision.json and is reused as it is while the campaign, the hardware, the
    kernel code and the software stack stay the same; only shapes that were never measured are
    added. remeasure discards it and measures every shape again. Returns None without a GPU.
    """
    paths = CampaignPaths.from_config(cfg)
    device, _profile, kernel_env = runtime if runtime is not None else setup_runtime(cfg)
    gpu = device.type == "cuda" if on_gpu is None else bool(on_gpu)
    if not gpu:
        return None
    path = paths.kernels_dir / "decision.json"
    arch_tag = arch_tag_for_device(cfg.hardware, device)
    arch_path = paths.kernels_dir / f"decision_{arch_tag}.json"
    eff_phys_dim = physics_dim
    eff_shape_sig = shape_signature
    if eff_phys_dim is None and eff_shape_sig is None:
        eff_phys_dim, eff_shape_sig = resolve_data_physics_signature(cfg.data_root)
    key = decision_key(
        cfg.hardware,
        device,
        physics_dim=eff_phys_dim,
        shape_signature=eff_shape_sig,
    )
    policy = str(cfg.knob("kernel_policy"))
    wanted: list[tuple[int, int]] = []
    for n, d in shapes:
        shape = clamp_shape(int(n), int(d))
        if shape not in wanted:
            wanted.append(shape)
    # Keep both decision.json (active) and decision_<sm>.json (per-arch cache across G4 <-> H100).
    # If decision.json belongs to the current hardware, treat it as authoritative so external
    # invalidation/edits trigger re-measurement; otherwise fall back to the cached per-arch table.
    stored_arch = read_json(arch_path, default=None)
    stored_main = read_json(path, default=None)
    main_hw = (
        str(stored_main.get("hardware") or dict(stored_main.get("key") or {}).get("hardware") or "")
        if isinstance(stored_main, dict)
        else ""
    )
    if stored_main is not None and (main_hw == cfg.hardware or stored_arch is None):
        stored = stored_main
    else:
        stored = stored_arch if stored_arch is not None else stored_main
    problem: str | None = None
    if stored is not None:
        problem = (
            "remeasure requested"
            if remeasure
            else decision_mismatch(stored, campaign_id=cfg.campaign_id, key=key)
        )
    if stored is not None and problem is None:
        decision = stored
        have = {(int(row["n"]), int(row["d"])) for row in decision["rows"]}
        missing = [shape for shape in wanted if shape not in have]
        if not missing:
            # Keep active decision.json & per-arch decision_<sm>.json synchronized on relay switch
            if stored_main is None or decision_mismatch(
                stored_main, campaign_id=cfg.campaign_id, key=key
            ):
                write_json_atomic(path, decision)
            if stored_arch is None:
                write_json_atomic(arch_path, decision)
            log(
                f"[V13][KERNELS] reusing {arch_path} (measured {decision.get('measured_utc')}, "
                f"{len(decision['rows'])} shapes): nothing is measured again"
            )
            return decision
    else:
        decision = dict(
            schema=DECISION_SCHEMA,
            campaign_id=cfg.campaign_id,
            node=cfg.node,
            hardware=cfg.hardware,
            policy=policy,
            path=str(path),
            key=key,
            kernel_code=kernel_code_fingerprint(),
            code_fingerprint={k: v for k, v in code_fingerprint().items() if k != "files"},
            environment=dict(kernel_env),
            rule=dict(
                parity=(
                    "|fused - reference| <= atol + rtol*|reference| on every element, with "
                    "the tolerances of the kernel tests, plus their relative L2 bound"
                ),
                speed=(
                    f"off only when the upper confidence bound of the median speed-up over "
                    f"{BENCH_REPEATS} interleaved repeats is below {SLOWER_MARGIN} and the GPU "
                    "was not shared during the measurement"
                ),
                confidence=1.0 - 2.0 * BENCH_ALPHA,
            ),
            rows=[],
            measurements=[],
        )
        if stored is not None:
            history = paths.kernels_dir / "history"
            count = len(list(history.glob("decision-*.json")))
            archived = history / f"decision-{count + 1:03d}.json"
            write_json_atomic(archived, stored)
            decision["replaced"] = dict(
                reason=problem,
                archived=str(archived),
                measured_utc=stored.get("measured_utc") if isinstance(stored, dict) else None,
            )
            log(f"[V13][KERNELS] stored table set aside ({problem}): {archived}")
        missing = wanted
    probe = contention if contention is not None else gpu_contention
    before = probe(use_utilization=True)
    if before.get("exclusive") is False:
        log(
            "[V13][KERNELS] WARNING: the GPU is shared right now "
            f"(processes {before.get('other_compute_processes')}, "
            f"load {before.get('utilization_gpu_pct')} %): "
            "no kernel will be switched off for speed on this measurement"
        )
    watcher = monitor if monitor is not None else KernelMonitor()
    started = time.time()
    number = len(decision["measurements"]) + 1
    log(f"[V13][KERNELS] measuring {len(missing)} shapes (N, D): {missing}")
    with watcher:
        rows = measure_rows(
            missing,
            device=device,
            monitor=watcher,
            bench_iters=int(cfg.knob("kernel_bench_iters")),
            bench_repeats=BENCH_REPEATS,
            min_repeat_ms=float(min_repeat_ms),
            on_gpu=gpu,
            progress=lambda row: log(
                f"[V13][KERNELS] measured N={row['n']} D={row['d']} in {row['seconds']:.1f} s"
            ),
        )
        after = probe(use_utilization=False)
        seen = (before.get("exclusive"), after.get("exclusive"))
        exclusive = False if False in seen else (True if True in seen else None)
        stamp = _utc_stamp()
        for row in rows:
            row.update(exclusive=exclusive, measured_utc=stamp, measurement=number)
            row["kernels"] = [
                decide_activation(
                    entry,
                    policy=policy,
                    exclusive=exclusive,
                    can_force=watcher.can_force_reference(entry["name"]),
                )
                for entry in row["kernels"]
            ]
    decision["rows"].extend(rows)
    decision["measurements"].append(
        dict(
            number=number,
            measured_utc=stamp,
            session_id=cfg.session_id,
            pid=os.getpid(),
            shapes=[[row["n"], row["d"]] for row in rows],
            seconds=time.time() - started,
            gpu_before=before,
            gpu_after=after,
            exclusive=exclusive,
        )
    )
    decision.setdefault("measured_utc", stamp)
    decision["updated_utc"] = stamp
    decision["arch_tag"] = arch_tag
    decision["arch_path"] = str(arch_path)
    write_json_atomic(arch_path, decision)
    write_json_atomic(path, decision)
    decision = read_json(path, default=decision)  # exactly what later readers will see
    log(
        f"[V13][KERNELS] table written to {arch_path} & {path} (GPU exclusive: {exclusive})\n"
        + format_decision(decision, policy=policy)
    )
    return decision


def load_kernel_decision(
    cfg: WorkerConfig,
    device: Any,
    *,
    physics_dim: int | None = None,
    shape_signature: str | None = None,
) -> dict[str, Any] | None:
    """The kernel table of the campaign for this worker (None when the launcher made none)."""
    if not cfg.kernel_decision:
        return None
    decision = read_json(Path(cfg.kernel_decision), default=None)
    eff_phys_dim = physics_dim
    eff_shape_sig = shape_signature
    if eff_phys_dim is None and eff_shape_sig is None:
        eff_phys_dim, eff_shape_sig = resolve_data_physics_signature(cfg.data_root)
    problem = decision_mismatch(
        decision,
        campaign_id=cfg.campaign_id,
        key=decision_key(
            cfg.hardware,
            device,
            physics_dim=eff_phys_dim,
            shape_signature=eff_shape_sig,
        ),
    )
    if problem is not None:
        raise RuntimeError(
            f"the kernel decision {cfg.kernel_decision} cannot be used by this worker "
            f"({problem}); launch the campaign again so that it is measured before the workers"
        )
    return decision


def resolve_gpu_fraction(
    cfg: WorkerConfig, profile: Any, *, exclusive: bool = False
) -> float | None:
    """Share of the GPU memory one worker may use (the usable part split across workers)."""
    if cfg.gpu_mem_fraction is not None:
        base = float(cfg.gpu_mem_fraction)
        return min(0.98, base * (max(1, cfg.workers) if exclusive else 1))
    if cfg.hardware == "dgx_gb10":
        return None  # unified memory: the trainers keep their own tested sm_121 caps
    spec = getattr(profile, "spec", None)
    total = float(getattr(spec, "vram_gb", 0.0) or 0.0)
    usable = float(getattr(spec, "usable_vram_gb", 0.0) or 0.0)
    if total <= 0.0 or usable <= 0.0:
        return None
    share = usable / total
    return share if exclusive else share / float(max(1, cfg.workers))


def _fp32_flags() -> dict[str, bool]:
    import torch

    return dict(
        allow_tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
        allow_tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
    )


def _flatten_steps(summary: Mapping[str, Any]) -> dict[str, int]:
    return {
        phase: int(sum(by_opt.values()))
        for phase, by_opt in dict(summary.get("optimizer_steps", {})).items()
    }


def run_worker(
    cfg: WorkerConfig,
    *,
    runner: Callable[[JobContext], JobOutcome] | None = None,
    splits_loader: Callable[[str, str], Mapping[str, Any]] | None = None,
    budget: RelayBudget | None = None,
) -> dict[str, Any]:
    """Run jobs of the node queue until it is empty or the budget asks to stop."""
    if not cfg.dry_run:
        try:
            # First thing, before anything that can fit is even imported: with the training hold
            # on, the worker claims nothing and writes nothing. It is checked again per job.
            require_learning_allowed("la campaña V13")
        except LearningHoldError:
            return dict(
                done=0,
                paused=0,
                failed=0,
                interrupted=0,
                deferred=0,
                worker=f"w{cfg.worker_index}",
                stop_reason="learning_hold",
                budget=budget.snapshot() if budget is not None else None,
            )
    paths = CampaignPaths.from_config(cfg)
    for folder in (paths.telemetry_dir, paths.checkpoints_dir, paths.npz_dir, paths.workers_dir):
        folder.mkdir(parents=True, exist_ok=True)
    if runner is None:
        from mars_titan.training.campaign_v13.adapters import run_job as runner
    assert runner is not None
    if budget is None:
        budget = RelayBudget(
            session_start=cfg.session_start,
            relay_hours=cfg.relay_hours,
            max_job_hours=cfg.max_job_hours,
            ccu_rate=cfg.ccu_rate,
            ccu_budget=cfg.ccu_budget,
            ccu_prior=cfg.ccu_prior,
            stop_margin_s=cfg.stop_margin_s,
            stop_file=paths.stop_file,
        )
    worker = f"w{cfg.worker_index}"
    queue = JobQueue(paths.queue_dir, session_id=cfg.session_id)
    device, profile, kernel_env = setup_runtime(cfg)
    kernel_decision = load_kernel_decision(cfg, device)
    writers = {
        name: RotatingJsonlGz(paths.telemetry_dir, f"{name}-{worker}")
        for name in ("steps", "epochs", "host", "events")
    }
    heartbeat: dict[str, Any] = dict(worker=worker, session_id=cfg.session_id, phase="idle")

    def on_tick() -> None:
        if cfg.parent_pid is not None and os.getppid() != int(cfg.parent_pid):
            budget.request_stop("parent_died")

    sampler = HostSampler(
        writers["host"],
        interval_s=cfg.host_interval_s,
        heartbeat_path=paths.workers_dir / f"worker-{cfg.worker_index}.json",
        context_fn=lambda: dict(heartbeat),
        query_gpu=cfg.query_gpu and device.type == "cuda",
        on_tick=on_tick,
    )
    check_store = splits_loader is None and not cfg.dry_run  # the default loader reads the store
    cache = SplitsCache(splits_loader or default_splits_loader(cfg), cfg)
    epoch_priors: dict[tuple[str, str], float] = {}
    kernel_cache: dict[tuple[int, int], list[dict[str, Any]]] = {}
    kernel_announced: set[tuple[int, int]] = set()
    counts = dict(done=0, paused=0, failed=0, interrupted=0, deferred=0)
    stop_reason: str | None = None
    restore_signals = _install_signal_handlers(budget)
    sampler.start()
    try:
        while True:
            stop_reason = budget.stop_reason()
            if stop_reason is not None:
                break
            if not cfg.dry_run:
                try:
                    require_learning_allowed("la campaña V13")
                except LearningHoldError:
                    stop_reason = "learning_hold"
                    break
            job = queue.claim_next(worker, only=cfg.only, prefer=cache.current_key())
            if job is None:
                if _work_left(queue, cfg.only):
                    time.sleep(min(30.0, max(0.05, cfg.host_interval_s)))
                    continue
                stop_reason = "queue_empty"
                break
            missing = missing_store_parts(cfg.data_root, job) if check_store else []
            if missing:
                # Data not on this machine (yet): no attempt is spent, the next relay tries again.
                state = queue.state(job.job_id)
                queue.release(
                    job.job_id,
                    "pending",
                    attempts=max(0, int(state["attempts"]) - 1),
                    deferred_session=cfg.session_id,
                    stop_reason="data_missing",
                    missing_store=missing,
                )
                writers["events"].write(
                    dict(
                        kind="event",
                        event="job_deferred_data_missing",
                        ts=time.time(),
                        job_id=job.job_id,
                        worker=worker,
                        missing=missing,
                    )
                )
                counts["deferred"] += 1
                continue
            status, reason = _run_claimed_job(
                job,
                cfg=cfg,
                paths=paths,
                budget=budget,
                queue=queue,
                runner=runner,
                writers=writers,
                sampler=sampler,
                heartbeat=heartbeat,
                cache=cache,
                device=device,
                profile=profile,
                epoch_priors=epoch_priors,
                kernel_env=kernel_env,
                kernel_cache=kernel_cache,
                kernel_decision=kernel_decision,
                kernel_announced=kernel_announced,
            )
            counts[status] = counts.get(status, 0) + 1
            if status == "paused" and reason not in (None, "job_soft_cap", *JOB_LEVEL_PAUSES):
                budget.request_stop(str(reason))
            if cfg.max_jobs is not None and sum(counts.values()) >= int(cfg.max_jobs):
                stop_reason = "max_jobs"
                break
    finally:
        heartbeat.update(phase="stopped", stop_reason=stop_reason)
        sampler.stop()
        with contextlib.suppress(Exception):
            sampler.heartbeat_path and sampler.sample()
        for writer in writers.values():
            writer.close()
        restore_signals()
    return dict(counts, worker=worker, stop_reason=stop_reason, budget=budget.snapshot())


def _work_left(queue: JobQueue, only: str | None) -> bool:
    """True while some job is neither finished nor failed but could not be claimed just now."""
    from mars_titan.training.campaign_v13.jobs import match_only

    active = set(queue.active_claims())
    for job in queue.jobs():
        if not match_only(job.job_id, only) or job.job_id in active:
            continue
        state = queue.state(job.job_id)
        if state.get("deferred_session") == queue.session_id:
            continue  # waits for the next relay
        if state["status"] not in FINAL_STATUSES:
            return bool(active)  # only worth waiting when another worker blocks it
    return False


def _install_signal_handlers(budget: RelayBudget) -> Callable[[], None]:
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    previous: dict[int, Any] = {}

    def handler(signum: int, _frame: Any) -> None:
        if budget.stop_reason() == "signal":
            raise KeyboardInterrupt  # second signal: stop now
        budget.request_stop("signal")

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError, OSError):
            previous[sig] = signal.signal(sig, handler)

    def restore() -> None:
        for sig, old in previous.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, old)

    return restore


def _run_claimed_job(
    job: JobSpec,
    *,
    cfg: WorkerConfig,
    paths: CampaignPaths,
    budget: RelayBudget,
    queue: JobQueue,
    runner: Callable[[JobContext], JobOutcome],
    writers: dict[str, RotatingJsonlGz],
    sampler: HostSampler,
    heartbeat: dict[str, Any],
    cache: SplitsCache,
    device: Any,
    profile: Any,
    epoch_priors: dict[tuple[str, str], float],
    kernel_env: dict[str, Any],
    kernel_cache: dict[tuple[int, int], list[dict[str, Any]]],
    kernel_decision: dict[str, Any] | None = None,
    kernel_announced: set[tuple[int, int]] | None = None,
) -> tuple[str, str | None]:
    state = queue.state(job.job_id)
    kernels = KernelSession(
        hardware=cfg.hardware,
        device=device,
        allow_fallback=bool(cfg.knob("allow_kernel_fallback")) or bool(cfg.dry_run),
        policy=str(cfg.knob("kernel_policy")),
        environment=dict(kernel_env),
        cache=kernel_cache,
        decision=kernel_decision,
        announced=kernel_announced,
    )
    worker = f"w{cfg.worker_index}"
    steps = StepTelemetry(
        writers["steps"],
        every_n_steps=cfg.telemetry_every,
        context=dict(
            job_id=job.job_id,
            model_id=job.model_id,
            market=job.market,
            arm=job.arm,
            seed=job.seed,
            worker=worker,
            phase="setup",
        ),
        loss_classes=() if cfg.dry_run else LOSS_CLASSES,
    )
    ctx = JobContext(
        job=job,
        cfg=cfg,
        paths=paths,
        budget=budget,
        queue=queue,
        state=state,
        steps=steps,
        writers=writers,
        sampler=sampler,
        heartbeat=heartbeat,
        splits_cache=cache,
        device=device,
        bw_profile=profile,
        epoch_priors=epoch_priors,
        kernels=kernels,
    )
    heartbeat.update(job_id=job.job_id, model_id=job.model_id, phase="setup", epoch=None)
    sampler.reset_peaks()
    _set_exclusive_fraction(cfg, profile, device, exclusive=job.exclusive)
    started = time.time()
    ctx.event("job_start", attempt=int(state["attempts"]), kind_of_job=job.kind, tier=job.tier)
    outcome: JobOutcome | None = None
    error: dict[str, Any] | None = None
    interrupted = False
    try:
        with steps, kernels.installed():
            outcome = runner(ctx)
    except JobPaused as pause:
        outcome = JobOutcome("paused", stop_reason=pause.reason)
    except KeyboardInterrupt:
        interrupted = True
        outcome = JobOutcome("paused", stop_reason="signal")
    except BaseException as exc:  # noqa: BLE001 - one job must never take the node down
        oom = isinstance(exc, OOMExhaustedError) or is_oom_error(exc)
        if isinstance(exc, OOMExhaustedError) and not ctx.oom_events:
            ctx.oom_events.extend(exc.events)
        error = dict(
            type=type(exc).__name__,
            message=str(exc)[:2000],
            oom=bool(oom),
            kernel_gate=isinstance(exc, KernelGateError),
            traceback=traceback.format_exc()[-6000:],
        )
    finally:
        free_gpu_memory()
        _set_exclusive_fraction(cfg, profile, device, exclusive=False)

    if error is not None:
        fatal = bool(error["oom"]) or bool(error["kernel_gate"])
        retry = (not fatal) and int(state["attempts"]) < int(cfg.knob("max_attempts"))
        status = "interrupted" if retry else "failed"
        outcome = JobOutcome(status, stop_reason="error")
    assert outcome is not None
    status = outcome.status
    summary = steps.summary()
    steps_now = _flatten_steps(summary)
    train_steps_total = int(state.get("train_steps_total", 0) or 0) + int(steps_now.get("train", 0))
    phase_total = dict(state.get("phase_seconds") or {})
    for name, seconds in ctx.phase_seconds.items():
        phase_total[name] = float(phase_total.get(name, 0.0)) + float(seconds)
    sessions_total = int(state.get("train_sessions_total", 0) or 0) + int(
        outcome.receipt.get("train_sessions_seen", 0) or 0
    )
    train_s = float(phase_total.get("train", 0.0))
    elapsed_total = ctx.job_elapsed_s()
    peaks = sampler.peaks()
    receipt: dict[str, Any] = dict(
        receipt_version=1,
        campaign_id=cfg.campaign_id,
        node=cfg.node,
        hardware=cfg.hardware,
        session_id=cfg.session_id,
        worker=worker,
        dry_run=bool(cfg.dry_run),
        job_id=job.job_id,
        job=job.to_dict(),
        model_id=job.model_id,
        market=job.market,
        arm=job.arm,
        seed=job.seed,
        ablated_blocks=[str(block) for block in job.params.get("ablate_blocks") or []],
        status=status,
        final=status in FINAL_STATUSES,
        stop_reason=outcome.stop_reason,
        attempt=int(state["attempts"]),
        started_epoch=started,
        ended_epoch=time.time(),
        wall_s=time.time() - started,
        elapsed_total_s=elapsed_total,
        phase_seconds=phase_total,
        phase_seconds_attempt=dict(ctx.phase_seconds),
        optimizer_steps=steps_now,
        optimizer_steps_total=train_steps_total,
        ms_per_step=(1000.0 * train_s / train_steps_total) if train_steps_total else None,
        sessions_per_s=(sessions_total / train_s) if train_s > 0.0 and sessions_total else None,
        train_sessions_total=sessions_total,
        peaks=peaks,
        telemetry=summary,
        oom_events=list(ctx.oom_events),
        fp32_strict=_fp32_flags(),
        kernels=kernels.receipt(),
        code_fingerprint={k: v for k, v in code_fingerprint().items() if k != "files"},
        budget=budget.snapshot(),
        error=error,
    )
    receipt.update(outcome.receipt)
    if "data_fingerprint" not in receipt:
        receipt["data_fingerprint"] = None
    append_jsonl_locked(paths.receipts_path, receipt)
    if kernels.gate_report is not None:
        gate = kernels.gate_report
        write_json_atomic(
            paths.kernels_dir / f"{worker}.json",
            dict(
                worker=worker,
                job_id=job.job_id,
                hardware=cfg.hardware,
                policy=kernels.policy,
                shape=gate.get("shape"),
                ok=gate.get("ok"),
                blocking=gate.get("blocking"),
                table=receipt["kernels"]["table"],
                runtime=receipt["kernels"]["runtime"],
            ),
        )
    ctx.event("job_end", status=status, stop_reason=outcome.stop_reason, wall_s=receipt["wall_s"])
    keep = dict(outcome.state)
    keep.update(
        elapsed_s=elapsed_total,
        phase_seconds=phase_total,
        train_steps_total=train_steps_total,
        train_sessions_total=sessions_total,
        stop_reason=outcome.stop_reason,
        last_error=error,
    )
    if error is not None and status == "failed":
        keep["reason"] = (
            "oom_exhausted"
            if error["oom"]
            else ("kernel_gate" if error["kernel_gate"] else "error")
        )
    own_pause = status == "paused" and outcome.stop_reason in JOB_LEVEL_PAUSES
    keep["deferred_session"] = cfg.session_id if own_pause else None
    queue.release(job.job_id, status, **keep)
    heartbeat.update(job_id=None, phase="idle")
    if interrupted:
        budget.request_stop("signal")
    return status, outcome.stop_reason


def _set_exclusive_fraction(
    cfg: WorkerConfig, profile: Any, device: Any, *, exclusive: bool
) -> None:
    if getattr(device, "type", "cpu") != "cuda" or cfg.workers <= 1:
        return
    import torch

    fraction = resolve_gpu_fraction(cfg, profile, exclusive=exclusive)
    if fraction is not None:
        torch.cuda.set_per_process_memory_fraction(float(fraction), 0)

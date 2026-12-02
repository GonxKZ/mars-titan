"""Job catalogue and per-node priority queues of the V13 family campaign.

Pure data: importing this module loads neither torch nor any trainer.

Priority inside a node, highest first:
  tier 0  the node champion on the four arms (CN modern, CN continuous, US modern, US continuous)
  tier 1  every variation on the CN arms
  tier 2  every variation on the US arms
  tier 3  the same jobs again with additional seeds
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

PRE_2024_DAY_LIMIT = 19723  # 2024-01-01 as an epoch day: every session must be earlier
NODES: tuple[str, ...] = ("f1", "f2", "f3", "f4", "f5", "dgx")
ARM_MODERN = "moderno"
ARM_CONTINUOUS = "continuo"
ARM_CRYPTO = "crypto_24x7"
ARM_WINDOW_2020 = "window_2020_2023"
ARMS: tuple[str, ...] = (ARM_MODERN, ARM_CONTINUOUS)
ALL_ARMS: tuple[str, ...] = (ARM_MODERN, ARM_CONTINUOUS, ARM_CRYPTO, ARM_WINDOW_2020)
MARKETS: tuple[str, ...] = ("CN", "US")
ALL_MARKETS: tuple[str, ...] = ("CN", "US", "CRYPTO")
FOUR_ARMS: tuple[tuple[str, str], ...] = (
    ("CN", ARM_MODERN),
    ("CN", ARM_CONTINUOUS),
    ("US", ARM_MODERN),
    ("US", ARM_CONTINUOUS),
)
# Name each arm has in mars_titan.data.dataset_v13 (overridable from the CLI).
DEFAULT_ARM_DATASETS: dict[str, str] = {
    ARM_MODERN: "v13_moderno_2000",
    ARM_CONTINUOUS: "v13_continuo_1926",
    ARM_CRYPTO: "v14_crypto_24x7",
    ARM_WINDOW_2020: "v14_window_2020_2023",
}
DEFAULT_SEED = 42
DEFAULT_EXTRA_SEEDS: tuple[int, ...] = (101, 7)
TIER_NAMES: tuple[str, ...] = (
    "champion_four_arms",
    "variations_cn",
    "variations_us",
    "more_seeds",
    "block_ablations",
)
ABLATION_TIER = 4

KIND_FAMILY = "family"
KIND_V12_5 = "v12_5"
KIND_V12_5_LADDER = "v12_5_ladder"
KIND_V12_6 = "v12_6"
KIND_V12_7 = "v12_7"
KIND_CALLABLE = "callable"
KIND_COMMAND = "command"
KIND_SYNTHETIC = "synthetic"
KINDS: tuple[str, ...] = (
    KIND_FAMILY,
    KIND_V12_5,
    KIND_V12_5_LADDER,
    KIND_V12_6,
    KIND_V12_7,
    KIND_CALLABLE,
    KIND_COMMAND,
    KIND_SYNTHETIC,
)

# V12.5 Sparse MoE + loops size ladder (keyword arguments of CompletePScalingLawConfig).
# Exact totals with d_in=64, d_macro=16: 16.7 M, 135.1 M, 1 030 M, 4 046 M, 7 268 M.
# The 7.27 B rung is the build_7b_moe_loop_blueprint() configuration; no rung exceeds 3 loops.
V12_5_SIZE_CONFIGS: dict[str, dict[str, Any]] = {
    "S_17M": dict(
        d_model=384,
        d_ff_shared=512,
        d_ff_expert=512,
        n_layers=3,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
    ),
    "M_135M": dict(
        d_model=768,
        d_ff_shared=1024,
        d_ff_expert=1024,
        n_layers=4,
        n_loops=2,
        n_shared_experts=2,
        n_routed_experts=12,
        top_k=2,
        use_grad_ckpt=True,
    ),
    "L_1_1B": dict(
        d_model=1536,
        d_ff_shared=2048,
        d_ff_expert=2048,
        n_layers=6,
        n_loops=3,
        n_shared_experts=2,
        n_routed_experts=16,
        top_k=2,
        use_grad_ckpt=True,
    ),
    "XL_4B": dict(
        d_model=2048,
        d_ff_shared=4096,
        d_ff_expert=4096,
        n_layers=8,
        n_loops=3,
        n_shared_experts=2,
        n_routed_experts=18,
        top_k=2,
        use_grad_ckpt=True,
    ),
    "XXL_7_27B": dict(
        d_model=2048,
        d_ff_shared=4096,
        d_ff_expert=4096,
        n_layers=12,
        n_loops=3,
        n_shared_experts=2,
        n_routed_experts=22,
        top_k=2,
        use_grad_ckpt=True,
    ),
}
V12_5_SCALE_LADDER: tuple[str, ...] = ("S_17M", "M_135M", "L_1_1B", "XL_4B", "XXL_7_27B")

_FAMILY_BASE_LR_128: dict[str, float] = {
    "F1": 5.0e-4,
    "F2": 5.0e-4,
    "F3": 5.0e-4,
    "F4": 4.0e-4,
    "F5": 4.5e-4,
    "3MEM": 4.5e-4,
    "MARS": 4.0e-4,
}


@dataclass(frozen=True)
class JobSpec:
    """One unit of work: a model on one market and arm with one seed."""

    job_id: str
    node: str
    tier: int
    order: int
    kind: str
    model_id: str
    market: str
    arm: str
    seed: int
    params: dict[str, Any] = field(default_factory=dict)
    exclusive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> JobSpec:
        names = cls.__dataclass_fields__
        return cls(**{key: raw[key] for key in names if key in raw})


@dataclass(frozen=True)
class ModelEntry:
    """A model of a node queue before it is expanded over markets, arms and seeds."""

    kind: str
    model_id: str
    params: dict[str, Any] = field(default_factory=dict)
    markets: tuple[str, ...] = MARKETS
    arms: tuple[str, ...] = ARMS
    exclusive: bool = False
    extra_seeds: bool = True


def family_defaults(champion_id: str) -> dict[str, Any]:
    """Per-family settings of the previous full-dataset campaign."""
    family = champion_id.split("_", 1)[0]
    if family not in _FAMILY_BASE_LR_128:
        raise ValueError(f"unknown family prefix in champion id {champion_id!r}")
    return dict(
        tabm_k=8 if family == "F2" else 16,
        base_lr_128=_FAMILY_BASE_LR_128[family],
        enable_apex=champion_id.endswith("_apex_synthesis"),
    )


def _family(champion_id: str) -> ModelEntry:
    return ModelEntry(KIND_FAMILY, champion_id, family_defaults(champion_id))


def _v12_5(model_id: str, *, symplectic: bool, fisher: bool, mcjepa: bool) -> ModelEntry:
    params = dict(size="S_17M", symplectic=symplectic, fisher=fisher, mcjepa=mcjepa)
    return ModelEntry(KIND_V12_5, model_id, params)


_NODE_MODELS: dict[str, tuple[ModelEntry, ...]] = {
    "f1": tuple(
        _family(cid)
        for cid in (
            "F1_apex_synthesis",
            "F1_super_champ",
            "F1_interloop",
            "F1_conscious",
            "F1_gauge",
        )
    ),
    "f2": tuple(
        _family(cid)
        for cid in (
            "F2_holonic_apex",
            "F2_super_champ",
            "F2_holonic_multiscale",
            "F2_interloop",
            "F2_conscious",
            "F2_gauge",
        )
    ),
    "f3": (
        _family("F3_apex_synthesis"),
        _v12_5("V12_5_BASE_NO_INNOV", symplectic=False, fisher=False, mcjepa=False),
        _v12_5("V12_5_SYMPLECTIC_FISHER", symplectic=True, fisher=True, mcjepa=False),
        _v12_5("V12_5_SYMPLECTIC_FISHER_MCJEPA", symplectic=True, fisher=True, mcjepa=True),
        ModelEntry(KIND_V12_6, "V12_6_DUALPATH"),
        ModelEntry(KIND_V12_7, "V12_7_DFL_PARETO_APEX", {"arch": "PARETO_APEX"}),
        ModelEntry(KIND_V12_7, "V12_7_DFL_SYMP_MOE", {"arch": "SYMP_MOE"}),
        ModelEntry(
            KIND_V12_5_LADDER,
            "V12_5_SCALE_LADDER",
            {"sizes": list(V12_5_SCALE_LADDER), "symplectic": True, "fisher": True, "mcjepa": True},
            exclusive=True,
            extra_seeds=False,
        ),
        _family("F3_super_champ"),
        _family("F3_interloop"),
        _family("F3_conscious"),
        _family("F3_gauge"),
    ),
    "f4": tuple(
        _family(cid)
        for cid in (
            "F4_apex_synthesis",
            "F4_super_champ",
            "F4_arsenal32",
            "F4_interloop",
            "F4_conscious",
            "F4_gauge",
        )
    ),
    "f5": tuple(
        _family(cid)
        for cid in (
            "F5_apex_synthesis",
            "MARS_TITAN_OMNI_5FAM_APEX",
            "3MEM_M8_apex_synthesis",
            "3MEM_M8_super_crown",
            "F5_super_champ",
            "F5_apex_ultimate_sota",
            "F5_apex_noise_disentangled",
            "F5_apex_holonic",
            "F5_apex_arsenal32",
            "F5_apex_interloop",
            "F5_apex_conscious",
            "F5_apex_gauge",
            "3MEM_M7_crown",
            "3MEM_M5_baseline",
        )
    ),
    "dgx": (),
}


def node_models(node: str) -> list[ModelEntry]:
    """Built-in model list of a node, champion first."""
    if node not in _NODE_MODELS:
        raise ValueError(f"unknown node {node!r}; valid: {NODES}")
    return list(_NODE_MODELS[node])


def _entry_from_raw(raw: Mapping[str, Any]) -> ModelEntry:
    kind = str(raw.get("kind", ""))
    if kind not in KINDS:
        raise ValueError(f"unknown job kind {kind!r}; valid: {KINDS}")
    model_id = str(raw["model_id"])
    params = dict(raw.get("params") or {})
    if kind == KIND_FAMILY:
        params = {**family_defaults(model_id), **params}
    markets = tuple(str(m).upper() for m in raw.get("markets", MARKETS))
    arms = tuple(str(a) for a in raw.get("arms", ARMS))
    for market in markets:
        if market not in ALL_MARKETS:
            raise ValueError(f"unknown market {market!r} for {model_id}; valid: {ALL_MARKETS}")
    for arm in arms:
        if arm not in ALL_ARMS:
            raise ValueError(f"unknown arm {arm!r} for {model_id}; valid: {ALL_ARMS}")
    return ModelEntry(
        kind,
        model_id,
        params,
        markets=markets,
        arms=arms,
        exclusive=bool(raw.get("exclusive", kind == KIND_V12_5_LADDER)),
        extra_seeds=bool(raw.get("extra_seeds", kind != KIND_V12_5_LADDER)),
    )


def load_queue_file(path: Path) -> dict[str, Any]:
    """Read a node queue file: {"models": [...], "seed": 42, "extra_seeds": [...]}."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise ValueError(f"{path}: a queue file needs a 'models' list")
    return raw


def queue_file_models(path: Path) -> list[ModelEntry]:
    """Model entries of a node queue file."""
    return [_entry_from_raw(item) for item in load_queue_file(Path(path))["models"]]


def job_id_for(node: str, model_id: str, market: str, arm: str, seed: int) -> str:
    return f"{node}__{model_id}__{market}__{arm}__s{int(seed)}"


def build_node_queue(
    node: str,
    *,
    seed: int = DEFAULT_SEED,
    extra_seeds: Sequence[int] = DEFAULT_EXTRA_SEEDS,
    queue_file: Path | None = None,
    champion_cn_seeds_first: bool = True,
) -> list[JobSpec]:
    """Expand a node model list into its ordered job queue.

    A queue file replaces the built-in list of any node and is the only source for "dgx".

    Order: the champion on the four arms; then (champion_cn_seeds_first) the champion's extra
    seeds on the two CN arms, because seed-to-seed spread is the largest noise source measured
    and a champion without it cannot be compared with anything; then the variations on CN, the
    variations on US and every remaining extra seed.
    """
    if node not in NODES:
        raise ValueError(f"unknown node {node!r}; valid: {NODES}")
    if queue_file is not None:
        raw = load_queue_file(Path(queue_file))
        models = [_entry_from_raw(item) for item in raw["models"]]
        seed = int(raw.get("seed", seed))
        extra_seeds = tuple(int(s) for s in raw.get("extra_seeds", extra_seeds))
    else:
        models = node_models(node)
    if not models:
        return []

    planned: list[tuple[int, ModelEntry, str, str, int]] = []

    def add(tier: int, entry: ModelEntry, market: str, arm: str, job_seed: int) -> None:
        if market in entry.markets and arm in entry.arms:
            planned.append((tier, entry, market, arm, job_seed))

    all_pairs: tuple[tuple[str, str], ...] = (
        *FOUR_ARMS,
        ("CN", ARM_WINDOW_2020),
        ("US", ARM_WINDOW_2020),
        ("CRYPTO", ARM_CRYPTO),
        ("CRYPTO", ARM_MODERN),
    )
    champion, variations = models[0], models[1:]
    for market, arm in all_pairs:
        add(0, champion, market, arm, seed)
    early_seed_jobs: set[tuple[str, str, int]] = set()
    if champion_cn_seeds_first and champion.extra_seeds:
        for extra in extra_seeds:
            if int(extra) == int(seed):
                continue
            for arm in (*ARMS, ARM_WINDOW_2020):
                add(1, champion, "CN", arm, int(extra))
                early_seed_jobs.add(("CN", arm, int(extra)))
    for tier, market, market_arms in (
        (1, "CN", (*ARMS, ARM_WINDOW_2020)),
        (2, "US", (*ARMS, ARM_WINDOW_2020)),
        (2, "CRYPTO", (ARM_CRYPTO, ARM_MODERN)),
    ):
        for entry in variations:
            for arm in market_arms:
                add(tier, entry, market, arm, seed)
    for extra in extra_seeds:
        if int(extra) == int(seed):
            continue
        for entry in models:
            if not entry.extra_seeds:
                continue
            for market, arm in all_pairs:
                if entry is champion and (market, arm, int(extra)) in early_seed_jobs:
                    continue
                add(3, entry, market, arm, int(extra))

    queue: list[JobSpec] = []
    for order, (tier, entry, market, arm, job_seed) in enumerate(
        sorted(planned, key=lambda item: item[0])
    ):
        params = dict(entry.params)
        if int(job_seed) != int(seed) and entry.kind == KIND_FAMILY:
            # Extra seeds reuse the size chosen by the base-seed job instead of a new ladder.
            params["size_from"] = job_id_for(node, entry.model_id, market, arm, seed)
            if tier < 3:
                # An early extra seed waits for its base-seed job, so every seed of the
                # champion is trained at the same size (seed spread at a fixed architecture).
                params["after"] = params["size_from"]
        queue.append(
            JobSpec(
                job_id=job_id_for(node, entry.model_id, market, arm, job_seed),
                node=node,
                tier=tier,
                order=order,
                kind=entry.kind,
                model_id=entry.model_id,
                market=market,
                arm=arm,
                seed=int(job_seed),
                params=params,
                exclusive=entry.exclusive,
            )
        )
    ids = [job.job_id for job in queue]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate job ids in the {node} queue")
    return queue


def merge_node_queues(queues: Sequence[Sequence[JobSpec]]) -> list[JobSpec]:
    """One queue for a GPU that hosts several nodes: tiers stay strict, nodes alternate.

    Inside a tier the jobs are interleaved by their position in their own node queue, so every
    hosted family advances at the same pace. Job ids, parameters and the "after" / "size_from"
    links are untouched; only "order" is renumbered.
    """
    seen: set[str] = set()
    keyed: list[tuple[int, int, int, JobSpec]] = []
    for which, queue in enumerate(queues):
        rank_in_tier: dict[int, int] = {}
        for job in queue:
            if job.job_id in seen:
                raise ValueError(f"job {job.job_id!r} appears in two hosted queues")
            seen.add(job.job_id)
            rank = rank_in_tier.get(job.tier, 0)
            rank_in_tier[job.tier] = rank + 1
            keyed.append((job.tier, rank, which, job))
    keyed.sort(key=lambda item: item[:3])
    return [replace(job, order=index) for index, (_t, _r, _w, job) in enumerate(keyed)]


def parse_extra_nodes(text: str | None, host: str) -> tuple[str, ...]:
    """Nodes hosted next to `host` on the same GPU (comma separated; never "dgx", never twice)."""
    names = tuple(part.strip() for part in str(text or "").split(",") if part.strip())
    for name in names:
        if name not in NODES or name == "dgx":
            raise ValueError(
                f"unknown hosted node {name!r}; valid: {[n for n in NODES if n != 'dgx']}"
            )
    if host in names or len(set(names)) != len(names):
        raise ValueError(f"hosted nodes must differ from each other and from {host!r}: {names}")
    return names


def lr_policy_ab_queue(
    node: str,
    champion_id: str,
    *,
    market: str = "CN",
    arm: str = ARM_MODERN,
    seed: int = DEFAULT_SEED,
    epochs: int = 3,
    hidden_dim: int | None = None,
) -> list[JobSpec]:
    """Two jobs that differ only in the learning-rate policy (same model, seed, data, epochs).

    Both train one width (the given one, else the calibrator's recommendation, never a ladder)
    for the same number of epochs, so their validation curves and receipts are comparable.
    """
    if node not in NODES:
        raise ValueError(f"unknown node {node!r}; valid: {NODES}")
    queue: list[JobSpec] = []
    for order, policy in enumerate(("spec", "dgx10h")):
        params = dict(
            family_defaults(champion_id),
            champion_id=champion_id,
            lr_policy=policy,
            stop_after_epochs=int(epochs),
            ladder=False,
        )
        if hidden_dim:
            params["hidden_dim"] = int(hidden_dim)
        label = f"{champion_id}__LR_{policy.upper()}"
        queue.append(
            JobSpec(
                job_id=job_id_for(node, label, market, arm, seed),
                node=node,
                tier=0,
                order=order,
                kind=KIND_FAMILY,
                model_id=label,
                market=market,
                arm=arm,
                seed=int(seed),
                params=params,
            )
        )
    return queue


def find_model_entry(model_id: str, models: Sequence[ModelEntry] = ()) -> ModelEntry:
    """Entry of a model by its id: the given list first, then the built-in nodes, else a family."""
    builtin = [entry for group in _NODE_MODELS.values() for entry in group]
    for entry in [*models, *builtin]:
        if entry.model_id == model_id:
            return entry
    return _family(model_id)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-") or "block"


def block_ablation_queue(
    node: str,
    champion_id: str,
    blocks: Sequence[str],
    *,
    market: str = "CN",
    arm: str = ARM_MODERN,
    seed: int = DEFAULT_SEED,
    tier: int = ABLATION_TIER,
    entry: ModelEntry | None = None,
) -> list[JobSpec]:
    """The baseline job of a champion and one job per feature block with that block absent.

    A "without block X" job trains and evaluates the same model on the same sessions with the
    columns of X in physics_v4 (features and mask) set to zero. It waits for the baseline
    (params["after"]) and takes its width from it (params["size_from"]), so the missing block
    is the only difference between the two receipts.
    """
    if node not in NODES:
        raise ValueError(f"unknown node {node!r}; valid: {NODES}")
    names = list(dict.fromkeys(str(block) for block in blocks))
    if not names:
        raise ValueError("a block ablation needs at least one block name")
    base = entry if entry is not None else find_model_entry(champion_id)
    baseline_id = job_id_for(node, champion_id, market, arm, seed)
    common = dict(node=node, tier=int(tier), kind=base.kind, market=market, arm=arm, seed=int(seed))
    queue = [
        JobSpec(
            job_id=baseline_id,
            order=0,
            model_id=champion_id,
            params=dict(base.params),
            exclusive=base.exclusive,
            **common,
        )
    ]
    for order, block in enumerate(names, start=1):
        label = f"{champion_id}__NO_{_slug(block)}"
        params = dict(base.params, ablate_blocks=[block], after=baseline_id, size_from=baseline_id)
        if base.kind == KIND_FAMILY:
            params["champion_id"] = champion_id
        queue.append(
            JobSpec(
                job_id=job_id_for(node, label, market, arm, seed),
                order=order,
                model_id=label,
                params=params,
                exclusive=base.exclusive,
                **common,
            )
        )
    ids = [job.job_id for job in queue]
    if len(ids) != len(set(ids)):
        raise ValueError(f"two blocks of {names} map to the same job id: rename one of them")
    return queue


def match_only(job_id: str, pattern: str | None) -> bool:
    """True when a job passes --only: a glob if it has wildcards, otherwise a substring."""
    if not pattern:
        return True
    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatchcase(job_id, pattern)
    return pattern in job_id


def filter_only(queue: list[JobSpec], pattern: str | None) -> list[JobSpec]:
    if not pattern:
        return queue
    return [job for job in queue if match_only(job.job_id, pattern)]

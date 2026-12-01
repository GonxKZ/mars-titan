"""Real minimal passes of the reused trainers through the V13 launcher (CPU, tiny data).

Sessions come from a real session_store_v13 store written from the synthetic Stage-6 factory, so
the trainers run on the lazy SessionSequence the campaign loader returns, not on Python lists.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from mars_titan.training.campaign_v13 import jobs as J
from mars_titan.training.campaign_v13.budget import RelayBudget
from mars_titan.training.campaign_v13.queue import JobQueue
from mars_titan.training.campaign_v13.receipts import read_jsonl
from mars_titan.training.campaign_v13.sessions import PrefetchSessions, plan_sessions
from mars_titan.training.campaign_v13.telemetry import read_stream
from mars_titan.training.campaign_v13.worker import CampaignPaths, WorkerConfig, run_worker

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TINY_MOE = dict(
    d_model=32,
    d_ff_shared=48,
    d_ff_expert=48,
    n_layers=1,
    n_loops=1,
    n_shared_experts=1,
    n_routed_experts=4,
    top_k=2,
)


@pytest.fixture(scope="module")
def lazy_splits(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Train/val/cal/eval as lazy SessionSequence views over a real on-disk store."""
    import train_and_certify_5families_fp32 as s6

    from mars_titan.data.session_store_v13 import SessionSequence, SessionStore, SessionStoreWriter

    sizes = dict(train=8, val=4, cal=6, eval=8)
    flat = s6.build_synthetic_regime_splits(
        "CN_2013",
        n_train=sizes["train"],
        n_val=sizes["val"],
        n_cal=sizes["cal"],
        n_eval=sizes["eval"],
        n_assets=24,
        seed=7,
    )
    root = tmp_path_factory.mktemp("store") / "store" / "CN" / "modern"
    writer = SessionStoreWriter(root, meta={"market": "CN"})
    for name in ("train", "val", "cal", "eval"):
        for session in flat[name]:
            writer.append(session)
    writer.close()
    store = SessionStore(root)
    splits: dict[str, Any] = {k: v for k, v in flat.items() if k not in sizes}
    start = 0
    for name, count in sizes.items():
        splits[name] = SessionSequence.from_store(store, start, start + count)
        start += count
    splits["dataset_sha256"] = hashlib.sha256(b"tiny-cn-store").hexdigest()
    assert not isinstance(splits["train"], list)
    return splits


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _job(kind: str, model_id: str, **params: Any) -> J.JobSpec:
    return J.JobSpec(
        job_id=f"t__{model_id}__CN__moderno__s42",
        node="f3",
        tier=0,
        order=0,
        kind=kind,
        model_id=model_id,
        market="CN",
        arm="moderno",
        seed=42,
        params=params,
    )


def _launch(
    tmp_path: Path,
    session: str,
    jobs: list[J.JobSpec],
    splits: dict[str, Any],
    *,
    budget_kw: dict[str, Any] | None = None,
    stop_after_epochs: int | None = None,
    **knobs: Any,
):
    base_knobs: dict[str, Any] = dict(
        min_epochs=1,
        patience=1,
        warmdown_epochs=1,
        max_epochs_safety=4,
        jepa_min_epochs=1,
        jepa_max_epochs=2,
        jepa_patience=1,
        v12_min_epochs=1,
        v12_patience=1,
        v12_pool_sessions=4,
        v12_jepa_min_epochs=1,
        v12_jepa_max_epochs=2,
        v12_jepa_patience=1,
        allow_short_history=True,
        kernel_bench_iters=0,
    )
    base_knobs.update(knobs)
    cfg = WorkerConfig(
        node="f3",
        hardware="rtx_pro_6000",
        data_root=str(tmp_path / "data"),
        out_root=str(tmp_path / "out"),
        campaign_id="camp",
        session_id=session,
        session_start=Clock().now,
        relay_hours=22.5,
        host_interval_s=0.2,
        query_gpu=False,
        telemetry_every=4,
        knobs=base_knobs,
    )
    paths = CampaignPaths.from_config(cfg)
    queue = JobQueue(paths.queue_dir, session_id=session)
    queue.sync(jobs)
    queue.recover_stale()
    clock = Clock()
    budget = RelayBudget(
        session_start=clock.now, relay_hours=22.5, clock=clock, **(budget_kw or {})
    )
    if stop_after_epochs is not None:
        # Ask for a relay stop once the trainer has reported that many epochs in this launch.
        seen = {"n": 0}
        original = budget.stop_reason

        def stop_reason(*, next_unit_s: float = 0.0) -> str | None:
            if next_unit_s > 0.0:  # only the end-of-epoch check passes an epoch estimate
                seen["n"] += 1
                if seen["n"] >= stop_after_epochs:
                    budget.request_stop("relay_deadline")
            return original(next_unit_s=next_unit_s)

        budget.stop_reason = stop_reason  # type: ignore[method-assign]
    summary = run_worker(cfg, budget=budget, splits_loader=lambda market, arm: splits)
    return summary, paths, queue


def test_lazy_sequences_keep_their_contract_through_the_read_ahead_view(
    lazy_splits: dict[str, Any],
) -> None:
    base = lazy_splits["train"]
    view = PrefetchSessions(base, depth=2)
    assert len(view) == len(base) == 8 and not isinstance(view, list)
    assert [int(s["day_int"]) for s in view] == [int(d) for d in base.day_ints()]
    assert torch.equal(view[-1]["prices"], base[-1]["prices"])
    tail = view[-3:]
    assert isinstance(tail, PrefetchSessions) and len(tail) == 3
    assert view.n_rows() == base.n_rows() == 8 * 24
    both = [(int(a["day_int"]), int(b["day_int"])) for a, b in zip(view, view, strict=True)]
    assert all(a == b for a, b in both) and len(both) == 8  # two iterators at once stay aligned
    planned, plan = plan_sessions(
        lazy_splits, device_type="cpu", hardware_target="cpu", vram_budget_gb=None
    )
    assert plan["train"]["mode"] == "lazy_prefetch" and isinstance(
        planned["train"], PrefetchSessions
    )
    assert plan["val"]["mode"] == plan["eval"]["mode"] == "host_list"
    assert isinstance(planned["eval"], list) and len(planned["eval"]) == 8
    assert plan["gpu_preload"] is False and plan["train"]["rows"] == 8 * 24
    assert plan["train"]["bytes"] > 0 and planned["dims"] == lazy_splits["dims"]
    _, gpu_plan = plan_sessions(
        lazy_splits, device_type="cuda", hardware_target="sm_120", vram_budget_gb=40.0
    )
    assert gpu_plan["gpu_preload"] is True  # a few megabytes fit any budget with margin
    _, unified = plan_sessions(
        lazy_splits, device_type="cuda", hardware_target="sm_121", vram_budget_gb=40.0
    )
    assert unified["gpu_preload"] is False


def test_family_job_runs_the_real_trainer_and_reports_real_work(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    job = _job(J.KIND_FAMILY, "F1_super_champ", hidden_dim=32, tabm_k=4, base_lr_128=5e-4)
    summary, paths, queue = _launch(tmp_path, "s1", [job], lazy_splits)
    assert summary["done"] == 1 and summary["failed"] == 0, read_jsonl(paths.receipts_path)[-1][
        "error"
    ]
    (rec,) = read_jsonl(paths.receipts_path)
    assert rec["status"] == "done" and rec["final"] is True and rec["converged"] is True
    assert rec["trainer"].endswith("run_super_champion_trial") and rec["chosen_width"] == 32
    assert 1 <= rec["epochs_run"] <= 4 and 1 <= rec["best_val_epoch"] <= rec["epochs_run"]
    assert rec["pretrain_epochs_run"] >= 1 and rec["jepa"]["jepa_stop_reason"]
    assert rec["stop_reason"] in ("converged_after_wsd_warmdown", "max_epochs_safety_cap")
    # Real optimizer steps: 8 train sessions per epoch, both stages counted by the hooks.
    assert rec["optimizer_steps"]["train"] == 8 * rec["epochs_run"]
    assert rec["optimizer_steps"]["pretrain"] == 8 * rec["pretrain_epochs_run"]
    assert rec["optimizer_steps_total"] == rec["optimizer_steps"]["train"]
    assert rec["train_sessions_total"] == 8 * rec["epochs_run"]
    assert rec["ms_per_step"] > 0.0 and rec["sessions_per_s"] > 0.0
    assert rec["winner_ms_per_step"] > 0.0
    for phase in (
        "load_data",
        "sizing",
        "probe",
        "pretrain",
        "train",
        "final_eval",
        "audit",
        "posttrain",
    ):
        assert rec["phase_seconds"][phase] >= 0.0, phase
    assert rec["phase_seconds"]["train"] > 0.0 and rec["phase_seconds"]["pretrain"] > 0.0
    params = rec["params_millions"]
    assert 0.0 < params["trainable"] <= params["total"] and params["active"] > 0.0
    assert rec["data_fingerprint"]["sha256"] == lazy_splits["dataset_sha256"]
    assert rec["data_fingerprint"]["splits"]["strictly_pre_2024"] is True
    assert rec["data_plan"]["train"]["mode"] == "lazy_prefetch"
    assert rec["sizing"]["source"] == "job_hidden_dim" and rec["ladder"]["rungs"] == []
    assert rec["lr_policy"] == "spec" and rec["champion_id"] == "F1_super_champ"
    (optimizer,) = rec["optimizer_groups"]  # effective LR of every parameter group
    assert optimizer["phase"] == "train" and len(optimizer["groups"]) >= 2
    assert all(g["lr"] > 0.0 and g["elements"] > 0 for g in optimizer["groups"])
    assert {g.get("mup_role") for g in optimizer["groups"]} - {None}
    ckpt = Path(rec["checkpoint"]["path"])
    assert ckpt.name in ("best_model.pt", "swa_model.pt") and ckpt.parent.name == rec["record_id"]
    assert rec["checkpoint"]["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert Path(rec["last_checkpoint"]["path"]).name == "last_checkpoint.pt"
    for stage in ("pre", "post"):
        npz = Path(rec["npz"][stage]["path"])
        assert (
            npz.is_file()
            and rec["npz"][stage]["sha256"] == hashlib.sha256(npz.read_bytes()).hexdigest()
        )
    assert Path(rec["npz"]["post"]["path"]).name.endswith("__posttrain_aligned.npz")
    assert "oos_rank_ic" in rec["metrics_pre"] and "oos_sr_1x" in rec["metrics_post"]
    assert rec["fp32_strict"] == {"allow_tf32_matmul": False, "allow_tf32_cudnn": False}
    kernels = rec["kernels"]
    assert kernels["gate"]["on_gpu"] is False and kernels["gate"]["ok"] is True
    assert len(kernels["gate"]["kernels"]) >= 12 and kernels["gate"]["blocking"] == []
    assert kernels["runtime"]["fallbacks"] == []
    probe = rec["candidates"]["32"]["probes"][0]
    assert probe["step_seconds"] > 0.0 and probe["params_millions"]["total"] == params["total"]
    assert set(probe["kernels_called"]) <= set(
        kernels["runtime"]["used"]
    )  # the gate is not counted
    steps = read_stream(paths.telemetry_dir, "steps-w0")
    assert {s["phase"] for s in steps} == {"pretrain", "train"}
    train_steps = [s for s in steps if s["phase"] == "train"]
    assert "recursive_core" in train_steps[-1]["grad_norm_blocks"]
    assert any(key.startswith("MMARRSMultiTaskLoss/") for key in train_steps[-1]["loss"])
    epochs = read_stream(paths.telemetry_dir, "epochs-w0")
    train_epochs = [e for e in epochs if e.get("stage", "train") == "train"]
    pretrain_epochs = [e for e in epochs if e.get("stage") == "pretrain"]
    assert [e["epoch"] for e in train_epochs] == list(range(1, rec["epochs_run"] + 1))
    assert all(e["val_rank_ic"] is not None and e["erank"] is not None for e in train_epochs)
    assert len(pretrain_epochs) >= 1 and all(
        e.get("train_jepa_loss") is not None for e in pretrain_epochs
    )
    assert queue.state(job.job_id)["chosen_width"] == 32


def test_family_job_pauses_at_an_epoch_boundary_and_resumes_from_its_checkpoint(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    job = _job(J.KIND_FAMILY, "F1_super_champ", hidden_dim=32, tabm_k=4, base_lr_128=5e-4)
    knobs = dict(min_epochs=3, patience=3, max_epochs_safety=3)
    summary, paths, queue = _launch(
        tmp_path, "s1", [job], lazy_splits, stop_after_epochs=1, **knobs
    )
    assert summary["paused"] == 1 and summary["stop_reason"] == "relay_deadline"
    state = queue.state(job.job_id)
    assert state["status"] == "paused" and state["epochs_run"] == 1
    last = Path(state["checkpoint"])
    assert last.name == "last_checkpoint.pt" and last.is_file()
    first = read_jsonl(paths.receipts_path)[0]
    assert first["status"] == "paused" and first["final"] is False
    assert first["optimizer_steps"]["train"] == 8 and first["checkpoint"]["sha256"]

    summary2, paths2, queue2 = _launch(tmp_path, "s2", [job], lazy_splits, **knobs)
    assert summary2["done"] == 1
    second = read_jsonl(paths2.receipts_path)[1]
    assert second["status"] == "done" and second["attempt"] == 2 and second["epochs_run"] == 3
    assert second["optimizer_steps"]["train"] == 16  # epochs 2 and 3 only
    assert second["optimizer_steps_total"] == 24
    assert second["optimizer_steps"].get("pretrain", 0) == 0  # the saved pre-training is reused
    assert second["candidates"]["32"]["jepa"]["pretrain_epochs_run"] >= 1
    epochs = [
        e["epoch"]
        for e in read_stream(paths2.telemetry_dir, "epochs-w0")
        if e.get("stage", "train") == "train"
    ]
    assert epochs == [1, 2, 3]


def test_family_size_ladder_trains_equal_stretches_and_records_the_loser(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    job = _job(
        J.KIND_FAMILY, "F1_super_champ", candidate_widths=[32, 48], tabm_k=4, base_lr_128=5e-4
    )
    summary, paths, _ = _launch(
        tmp_path,
        "s1",
        [job],
        lazy_splits,
        min_epochs=2,
        patience=1,
        max_epochs_safety=3,
        ladder_stretch_epochs=1,
        ladder_keep=[1],
    )
    assert summary["done"] == 1, read_jsonl(paths.receipts_path)[-1]["error"]
    (rec,) = read_jsonl(paths.receipts_path)
    assert rec["sizing"]["candidates"] == [32, 48]
    (rung,) = rec["ladder"]["rungs"]
    assert rung["target_epochs"] == 1 and {c["size"] for c in rung["candidates"]} == {"32", "48"}
    assert all(c["epochs_run"] == 1 and c["status"] == "paused" for c in rung["candidates"])
    winner = str(rec["chosen_width"])
    (loser,) = rung["eliminated"]
    assert {winner, loser} == {"32", "48"} and rec["ladder"]["losers"] == {
        loser: "rung_0_validation"
    }
    scores = {c["size"]: c["val_score"] for c in rung["candidates"]}
    assert scores[winner] >= scores[loser]
    assert rec["candidates"][loser]["epochs_run"] == 1  # the loser stays in the record
    assert rec["candidates"][winner]["epochs_run"] == rec["epochs_run"] >= 2
    assert (
        rec["candidates"][loser]["npz_path"]
        and rec["candidates"][winner]["totals"]["sessions"] >= 16
    )


def test_lr_policy_ab_trains_equal_stretches_and_records_the_effective_rates(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    import train_and_certify_5families_fp32 as s6

    jobs = J.lr_policy_ab_queue("f1", "F1_super_champ", epochs=1, hidden_dim=128)
    jobs = [J.JobSpec(**{**j.to_dict(), "params": {**j.params, "tabm_k": 4}}) for j in jobs]
    summary, paths, _ = _launch(tmp_path, "s1", jobs, lazy_splits, min_epochs=3, patience=3)
    assert summary["done"] == 2, read_jsonl(paths.receipts_path)[-1]["error"]
    spec, dgx = read_jsonl(paths.receipts_path)
    assert (spec["lr_policy"], dgx["lr_policy"]) == ("spec", "dgx10h")
    for rec in (spec, dgx):
        assert rec["champion_id"] == "F1_super_champ" and rec["chosen_width"] == 128
        assert rec["stop_reason"] == "fixed_stretch" and rec["converged"] is False
        assert rec["epochs_run"] == 1 and rec["seed"] == 42 and rec["ladder"]["rungs"] == []
        assert rec["data_fingerprint"]["sha256"] == lazy_splits["dataset_sha256"]
    assert spec["base_lr_override"] == 0.0 and dgx["base_lr_override"] == pytest.approx(5e-4)
    base = s6.resolve_champion_spec("F1_super_champ", "CN_2013", "CN").base_lr
    by_role = [
        {g["mup_role"]: g["lr"] for g in rec["optimizer_groups"][0]["groups"]}
        for rec in (spec, dgx)
    ]
    assert by_role[0].keys() == by_role[1].keys() and len(by_role[0]) >= 2
    for role, lr in by_role[0].items():
        assert by_role[1][role] / lr == pytest.approx(5e-4 / base, rel=1e-6), role


def test_v12_5_job_reports_loss_components_and_resumes(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    job = _job(
        J.KIND_V12_5,
        "V12_5_SYMPLECTIC_FISHER_MCJEPA",
        size="TINY",
        size_configs={"TINY": TINY_MOE},
        symplectic=True,
        fisher=True,
        mcjepa=True,
    )
    knobs = dict(v12_min_epochs=3, v12_patience=3, max_epochs_safety=3)
    # Budget checks with an epoch estimate: one after the first of the two self-supervised
    # epochs, then one per training epoch. The stop therefore lands after training epoch 1.
    summary, paths, queue = _launch(
        tmp_path, "s1", [job], lazy_splits, stop_after_epochs=2, **knobs
    )
    assert summary["paused"] == 1, read_jsonl(paths.receipts_path)[-1]["error"]
    assert queue.state(job.job_id)["epochs_run"] == 1
    summary2, paths2, _ = _launch(tmp_path, "s2", [job], lazy_splits, **knobs)
    assert summary2["done"] == 1, read_jsonl(paths2.receipts_path)[-1]["error"]
    first, second = read_jsonl(paths2.receipts_path)
    assert first["status"] == "paused" and second["status"] == "done"
    assert second["epochs_run"] == 3 and second["size"] == "TINY"
    assert second["candidates"]["TINY"]["resumed_from_epoch"] == 1
    assert second["pretrain_epochs_run"] >= 1 and second["optimizer_steps"].get("pretrain", 0) == 0
    assert first["optimizer_steps"]["pretrain"] >= 1
    assert first["optimizer_steps"]["train"] == 2 and second["optimizer_steps"]["train"] == 4
    assert second["params_millions"]["active"] < second["params_millions"]["total"]
    assert second["model_config"]["d_model"] == 32 and second["model_config"]["n_loops"] <= 3
    assert Path(second["checkpoint"]["path"]).name.endswith(".best.pt")
    v125_cfg_path = Path(second["config_file"]["path"])
    assert v125_cfg_path.is_file() and v125_cfg_path.name.endswith(".config.json")
    assert second["config_file"]["sha256"] == hashlib.sha256(v125_cfg_path.read_bytes()).hexdigest()
    assert json.loads(v125_cfg_path.read_text(encoding="utf-8"))["model_config"]["d_model"] == 32
    assert (paths2.checkpoints_dir / job.job_id / "TINY" / "config.json").is_file()
    assert (
        Path(second["npz"]["pre"]["path"]).is_file()
        and Path(second["npz"]["post"]["path"]).is_file()
    )
    assert "oos_rank_ic" in second["metrics_pre"] and "oos_rank_ic" in second["metrics_post"]
    assert second["kernels"]["gate"]["expected"] == ["k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"]
    assert {"k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"} <= set(
        second["kernels"]["runtime"]["used"]
    )
    steps = read_stream(paths2.telemetry_dir, "steps-w0")
    train = [s for s in steps if s["phase"] == "train"]
    assert {"total", "gib_loss", "task/rank_ic", "task/pinball", "task/huber_market"} <= set(
        train[-1]["loss"]
    )
    pretrain = [s for s in steps if s["phase"] == "pretrain"]
    assert {"mc_jepa_loss", "denoise_loss", "infonce_loss"} <= set(pretrain[-1]["loss"])
    assert {"layers.0", "head", "cascade"} <= set(train[-1]["grad_norm_blocks"])
    stages = [(e["stage"], e["epoch"]) for e in read_stream(paths2.telemetry_dir, "epochs-w0")]
    assert [s for s in stages if s[0] == "train"] == [("train", 1), ("train", 2), ("train", 3)]
    assert stages[0][0] == "pretrain"


def test_v12_5_scale_ladder_keeps_the_best_size_and_notes_the_others(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    bigger = dict(TINY_MOE, d_model=48, d_ff_shared=64, d_ff_expert=64)
    job = _job(
        J.KIND_V12_5_LADDER,
        "V12_5_SCALE_LADDER",
        sizes=["A", "B"],
        size_configs={"A": TINY_MOE, "B": bigger},
        mcjepa=False,
    )
    summary, paths, _ = _launch(
        tmp_path,
        "s1",
        [job],
        lazy_splits,
        v12_min_epochs=2,
        v12_patience=1,
        max_epochs_safety=3,
        ladder_stretch_epochs=1,
        ladder_keep=[1],
    )
    assert summary["done"] == 1, read_jsonl(paths.receipts_path)[-1]["error"]
    (rec,) = read_jsonl(paths.receipts_path)
    (rung,) = rec["ladder"]["rungs"]
    assert {c["size"] for c in rung["candidates"]} == {"A", "B"}
    winner, (loser,) = rec["size"], rung["eliminated"]
    assert {winner, loser} == {"A", "B"} and rec["ladder"]["losers"] == {loser: "rung_0_validation"}
    assert rec["candidates"][loser]["epochs_run"] == 1 and rec["epochs_run"] >= 2
    assert (
        rec["candidates"]["B"]["params_millions"]["total"]
        > rec["candidates"]["A"]["params_millions"]["total"]
    )


def test_v12_6_and_v12_7_run_on_the_lazy_sessions(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    dual = _job(J.KIND_V12_6, "V12_6_DUALPATH", cfg=dict(TINY_MOE, use_symplectic_loop=True))
    summary, paths, _ = _launch(
        tmp_path, "s1", [dual], lazy_splits, v12_min_epochs=1, v12_patience=1, v12_6_max_epochs=2
    )
    assert summary["done"] == 1, read_jsonl(paths.receipts_path)[-1]["error"]
    (rec,) = read_jsonl(paths.receipts_path)
    assert rec["trainer"].endswith("_train_one_dualpath") and 1 <= rec["epochs_run"] <= 2
    assert rec["optimizer_steps"]["train"] == 2 * rec["epochs_run"]
    assert Path(rec["npz"]["pre"]["path"]).is_file() and "oos_rank_ic" in rec["metrics_post"]
    assert rec["model_config"]["d_model"] == 32 and rec["model_config"]["use_symplectic_loop"]
    v126_cfg_path = Path(rec["config_file"]["path"])
    assert v126_cfg_path.is_file() and v126_cfg_path.name.endswith(".config.json")
    assert rec["config_file"]["sha256"] == hashlib.sha256(v126_cfg_path.read_bytes()).hexdigest()
    assert json.loads(v126_cfg_path.read_text(encoding="utf-8"))["model_config"]["d_model"] == 32
    assert (paths.checkpoints_dir / dual.job_id / "config.json").is_file()
    steps = [s for s in read_stream(paths.telemetry_dir, "steps-w0") if s["phase"] == "train"]
    assert {"total", "linear_aux", "task/rank_ic"} <= set(steps[-1]["loss"])

    dfl = _job(J.KIND_V12_7, "V12_7_DFL_SYMP_MOE", arch="SYMP_MOE")
    summary7, paths7, _ = _launch(
        tmp_path / "v127", "s1", [dfl], lazy_splits, v12_7_max_epochs=1, v12_7_window_sessions=4
    )
    assert summary7["done"] == 1, read_jsonl(paths7.receipts_path)[-1]["error"]
    (rec7,) = read_jsonl(paths7.receipts_path)
    assert rec7["trainer"].endswith("_train_dfl_model") and rec7["optimizer_steps"]["train"] >= 1
    assert Path(rec7["npz"]["pre"]["path"]).is_file() and "oos_rank_ic" in rec7["metrics_pre"]
    assert rec7["data_plan"]["train"]["mode"] == "lazy_prefetch"
    assert rec7["model_config"]["arch"] == "SYMP_MOE" and rec7["model_config"]["d_model"] == 384
    v127_cfg_path = Path(rec7["config_file"]["path"])
    assert v127_cfg_path.is_file() and v127_cfg_path.name.endswith(".config.json")
    assert rec7["config_file"]["sha256"] == hashlib.sha256(v127_cfg_path.read_bytes()).hexdigest()
    assert (paths7.checkpoints_dir / dfl.job_id / "config.json").is_file()
    assert Path(rec7["last_checkpoint"]["path"]).name == "last_checkpoint.pt"


def test_v12_7_pauses_at_epoch_boundary_and_resumes_from_checkpoint(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    dfl = _job(J.KIND_V12_7, "V12_7_DFL_SYMP_MOE", arch="SYMP_MOE")
    knobs = dict(v12_7_min_epochs=3, v12_7_patience=3, v12_7_max_epochs=3, v12_7_window_sessions=4)
    summary1, paths1, queue1 = _launch(
        tmp_path, "s1", [dfl], lazy_splits, stop_after_epochs=1, **knobs
    )
    assert summary1["paused"] == 1 and summary1["stop_reason"] == "relay_deadline"
    state1 = queue1.state(dfl.job_id)
    assert state1["status"] == "paused" and state1["epochs_run"] == 1
    last_ckpt = Path(state1["checkpoint"])
    assert last_ckpt.name == "last_checkpoint.pt" and last_ckpt.is_file()
    first = read_jsonl(paths1.receipts_path)[0]
    assert first["status"] == "paused" and first["converged"] is False
    assert first["resumed_from_epoch"] == 0 and first["epochs_run"] == 1
    assert first["model_config"]["arch"] == "SYMP_MOE"
    assert (paths1.checkpoints_dir / dfl.job_id / "config.json").is_file()

    summary2, paths2, _ = _launch(tmp_path, "s2", [dfl], lazy_splits, **knobs)
    assert summary2["done"] == 1, read_jsonl(paths2.receipts_path)[-1]["error"]
    _, second = read_jsonl(paths2.receipts_path)
    assert second["status"] == "done" and second["attempt"] == 2
    assert second["resumed_from_epoch"] == 1 and second["epochs_run"] == 3
    assert second["converged"] is True
    assert first["optimizer_steps"]["train"] == 2 and second["optimizer_steps"]["train"] == 4
    assert second["optimizer_steps_total"] == 6
    steps = [s for s in read_stream(paths2.telemetry_dir, "steps-w0") if s["phase"] == "train"]
    assert {"total", "dfl_loss", "huber_anchor", "gib_loss", "task/rank_ic"} <= set(
        steps[-1]["loss"]
    )
    epochs = [
        e["epoch"]
        for e in read_stream(paths2.telemetry_dir, "epochs-w0")
        if e.get("stage", "train") == "train"
    ]
    assert epochs == [1, 2, 3]


def test_block_ablation_trains_the_same_model_without_the_block_after_its_baseline(
    tmp_path: Path, lazy_splits: dict[str, Any]
) -> None:
    physics_dim = int(lazy_splits["eval"][-1]["physics_v4"].shape[-1])
    layout = {
        "tail": dict(
            physics_offset=physics_dim - 4,
            physics_feature_width=3,
            physics_mask_width=1,
            sha256="ab" * 32,
        )
    }
    splits = dict(lazy_splits, block_layout=layout)
    stored = lazy_splits["train"][0]["physics_v4"].clone()
    jobs = []
    for job in J.block_ablation_queue("f1", "F1_super_champ", ["tail"]):
        params = dict(job.params, tabm_k=4, stop_after_epochs=1, ladder=False)
        if "ablate_blocks" not in params:
            params["hidden_dim"] = 128  # the ablation takes its width from this baseline
        jobs.append(J.JobSpec(**{**job.to_dict(), "params": params}))
    summary, paths, _ = _launch(tmp_path, "s1", jobs, splits, min_epochs=3, patience=3)
    assert summary["done"] == 2, read_jsonl(paths.receipts_path)[-1]["error"]
    base, ablated = read_jsonl(paths.receipts_path)
    assert base["model_id"] == "F1_super_champ" and base["ablated_blocks"] == []
    assert ablated["model_id"] == "F1_super_champ__NO_tail"
    assert ablated["ablated_blocks"] == ["tail"] and ablated["champion_id"] == "F1_super_champ"
    assert ablated["chosen_width"] == base["chosen_width"] == 128
    assert ablated["sizing"]["source"] == f"size_from:{base['job_id']}"
    assert ablated["epochs_run"] == base["epochs_run"] == 1 and ablated["seed"] == base["seed"]
    fingerprint = ablated["data_fingerprint"]
    assert fingerprint["ablation"]["blocks"] == ["tail"]
    assert fingerprint["ablation"]["zeroed_columns"] == 4
    assert fingerprint["ablation"]["columns"][0]["start"] == physics_dim - 4
    assert fingerprint["unablated_sha256"] == base["data_fingerprint"]["sha256"]
    assert fingerprint["sha256"] != base["data_fingerprint"]["sha256"]
    assert "ablation" not in base["data_fingerprint"]
    # Same model, same sessions, one block missing: the validation curves are not the same.
    assert ablated["best_val_score"] != base["best_val_score"]
    assert torch.equal(lazy_splits["train"][0]["physics_v4"], stored)  # the store is untouched

"""Queue composition and priority order of the V13 family campaign nodes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mars_titan.training.campaign_v13 import jobs as J


def _ids(queue: list[J.JobSpec]) -> list[str]:
    return [job.job_id for job in queue]


def test_every_node_starts_with_its_champion_on_the_four_arms() -> None:
    champions = {
        "f1": "F1_apex_synthesis",
        "f2": "F2_holonic_apex",
        "f3": "F3_apex_synthesis",
        "f4": "F4_apex_synthesis",
        "f5": "F5_apex_synthesis",
    }
    for node, champion in champions.items():
        queue = J.build_node_queue(node)
        head = queue[:4]
        assert [job.model_id for job in head] == [champion] * 4
        assert [(job.market, job.arm) for job in head] == list(J.FOUR_ARMS)
        assert {job.tier for job in head} == {0}
        assert {job.seed for job in head} == {J.DEFAULT_SEED}
        assert len(set(_ids(queue))) == len(queue)
        assert [job.order for job in queue] == list(range(len(queue)))


def test_tiers_are_strictly_ordered_and_split_by_market() -> None:
    queue = J.build_node_queue("f1")
    tiers = [job.tier for job in queue]
    assert tiers == sorted(tiers)
    assert {job.market for job in queue if job.tier == 1} == {"CN"}
    assert {job.market for job in queue if job.tier == 2} == {"US"}
    tier_d = [job for job in queue if job.tier == 3]
    assert tier_d and {job.seed for job in tier_d} == set(J.DEFAULT_EXTRA_SEEDS)
    early = [job for job in queue if job.tier < 3 and job.seed != J.DEFAULT_SEED]
    # the champion's extra seeds on the two CN arms open tier 1, ahead of every variation
    first_tier_1 = [job for job in queue if job.tier == 1][: len(early)]
    assert early == first_tier_1 and len(early) == 2 * len(J.DEFAULT_EXTRA_SEEDS)
    assert {(job.model_id, job.market) for job in early} == {("F1_apex_synthesis", "CN")}
    assert all(job.params["size_from"].endswith(f"__s{J.DEFAULT_SEED}") for job in early)
    assert all(job.params["after"] == job.params["size_from"] for job in early)
    assert all("after" not in job.params for job in tier_d)
    assert not [j for j in tier_d if j.model_id == "F1_apex_synthesis" and j.market == "CN"]
    variations = [
        job.model_id
        for job in queue
        if job.tier == 1 and job.arm == J.ARM_MODERN and job.seed == J.DEFAULT_SEED
    ]
    assert variations == ["F1_super_champ", "F1_interloop", "F1_conscious", "F1_gauge"]
    plain = J.build_node_queue("f1", champion_cn_seeds_first=False)
    assert all(job.seed == J.DEFAULT_SEED for job in plain if job.tier < 3)
    assert sorted(_ids(plain)) == sorted(_ids(queue))  # same jobs, only the order differs


def test_node_model_lists_match_the_campaign_brief() -> None:
    def models(node: str) -> list[str]:
        return [entry.model_id for entry in J.node_models(node)]

    assert models("f2") == [
        "F2_holonic_apex",
        "F2_super_champ",
        "F2_holonic_multiscale",
        "F2_interloop",
        "F2_conscious",
        "F2_gauge",
    ]
    assert models("f4") == [
        "F4_apex_synthesis",
        "F4_super_champ",
        "F4_arsenal32",
        "F4_interloop",
        "F4_conscious",
        "F4_gauge",
    ]
    f3 = models("f3")
    assert f3[0] == "F3_apex_synthesis"
    line = [
        "V12_5_BASE_NO_INNOV",
        "V12_5_SYMPLECTIC_FISHER",
        "V12_5_SYMPLECTIC_FISHER_MCJEPA",
        "V12_6_DUALPATH",
        "V12_7_DFL_PARETO_APEX",
        "V12_7_DFL_SYMP_MOE",
        "V12_5_SCALE_LADDER",
    ]
    assert f3[1 : 1 + len(line)] == line
    assert f3[1 + len(line) :] == ["F3_super_champ", "F3_interloop", "F3_conscious", "F3_gauge"]
    f5 = models("f5")
    assert f5[:4] == [
        "F5_apex_synthesis",
        "MARS_TITAN_OMNI_5FAM_APEX",
        "3MEM_M8_apex_synthesis",
        "3MEM_M8_super_crown",
    ]
    rest = set(f5[4:])
    assert {"F5_super_champ", "F5_apex_ultimate_sota", "3MEM_M5_baseline", "3MEM_M7_crown"} <= rest
    assert all(m.startswith(("F5_", "3MEM_")) for m in rest)
    assert len(f5) == len(set(f5))


def test_scale_ladder_is_five_rungs_with_at_most_three_loops_and_runs_exclusive() -> None:
    assert J.V12_5_SCALE_LADDER == ("S_17M", "M_135M", "L_1_1B", "XL_4B", "XXL_7_27B")
    assert all(J.V12_5_SIZE_CONFIGS[name]["n_loops"] <= 3 for name in J.V12_5_SCALE_LADDER)
    widths = [J.V12_5_SIZE_CONFIGS[name]["d_model"] for name in J.V12_5_SCALE_LADDER]
    assert widths == sorted(widths)
    ladder_jobs = [j for j in J.build_node_queue("f3") if j.kind == J.KIND_V12_5_LADDER]
    assert ladder_jobs and all(job.exclusive for job in ladder_jobs)
    assert all(job.params["sizes"] == list(J.V12_5_SCALE_LADDER) for job in ladder_jobs)


def test_scale_ladder_parameter_counts_are_exact() -> None:
    torch = pytest.importorskip("torch")
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
        CompletePScalingLawConfig,
        MarsTitanScalableMoELoopNet,
    )

    expected_millions = {
        "S_17M": (16.0, 17.5),
        "M_135M": (133.0, 137.0),
        "L_1_1B": (1000.0, 1100.0),
        "XL_4B": (3900.0, 4100.0),
        "XXL_7_27B": (7200.0, 7300.0),
    }
    for name, (low, high) in expected_millions.items():
        cfg = CompletePScalingLawConfig(**J.V12_5_SIZE_CONFIGS[name])
        with torch.device("meta"):
            net = MarsTitanScalableMoELoopNet(d_in=64, d_macro=16, cfg=cfg)
        total, active = net.count_total_and_active_params()
        assert low <= total / 1e6 <= high, (name, total)
        assert 0 < active < total


def test_only_pattern_filters_by_substring_or_glob() -> None:
    queue = J.build_node_queue("f1")
    assert all("interloop" in j.job_id for j in J.filter_only(queue, "interloop"))
    globbed = J.filter_only(queue, "f1__F1_apex_synthesis__CN__*__s42")
    assert [(j.market, j.seed) for j in globbed] == [("CN", 42), ("CN", 42)]
    assert J.filter_only(queue, None) == queue


def test_dgx_queue_comes_from_a_file_and_is_empty_without_one(tmp_path: Path) -> None:
    assert J.build_node_queue("dgx") == []
    spec = {
        "seed": 7,
        "extra_seeds": [],
        "models": [
            {"kind": "family", "model_id": "F5_apex_ultimate_sota", "markets": ["CN"]},
            {
                "kind": "callable",
                "model_id": "RIVAL_X",
                "params": {"entry": "pkg.mod:train"},
                "markets": ["US"],
                "arms": ["moderno"],
            },
        ],
    }
    path = tmp_path / "dgx_queue.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    queue = J.build_node_queue("dgx", queue_file=path)
    assert [(j.model_id, j.market, j.arm, j.seed, j.tier) for j in queue] == [
        ("F5_apex_ultimate_sota", "CN", "moderno", 7, 0),
        ("F5_apex_ultimate_sota", "CN", "continuo", 7, 0),
        ("RIVAL_X", "US", "moderno", 7, 2),
    ]
    assert queue[2].params["entry"] == "pkg.mod:train"


def test_lr_policy_ab_queue_differs_only_in_the_policy() -> None:
    spec, dgx = J.lr_policy_ab_queue("f3", "F3_apex_synthesis", epochs=2, hidden_dim=512)
    assert (spec.params["lr_policy"], dgx.params["lr_policy"]) == ("spec", "dgx10h")
    assert spec.job_id != dgx.job_id and "LR_SPEC" in spec.job_id and "LR_DGX10H" in dgx.job_id
    same = lambda job: {k: v for k, v in job.params.items() if k != "lr_policy"}  # noqa: E731
    assert same(spec) == same(dgx)
    assert spec.params["champion_id"] == "F3_apex_synthesis" and spec.params["ladder"] is False
    assert spec.params["stop_after_epochs"] == 2 and spec.params["hidden_dim"] == 512
    assert (
        (spec.market, spec.arm, spec.seed)
        == (dgx.market, dgx.arm, dgx.seed)
        == ("CN", "moderno", 42)
    )


def test_job_spec_round_trips_through_json() -> None:
    job = J.build_node_queue("f3")[5]
    again = J.JobSpec.from_dict(json.loads(json.dumps(job.to_dict())))
    assert again == job


def test_unknown_node_and_unknown_kind_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="node"):
        J.build_node_queue("f9")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"models": [{"kind": "nope", "model_id": "X"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        J.build_node_queue("dgx", queue_file=path)


def test_block_ablation_queue_has_a_baseline_and_one_job_per_block() -> None:
    queue = J.block_ablation_queue("f5", "F5_apex_synthesis", ["flows", "macro us/eu"])
    baseline, no_flows, no_macro = queue
    assert baseline.job_id == "f5__F5_apex_synthesis__CN__moderno__s42"
    assert baseline.params == J.family_defaults("F5_apex_synthesis")
    assert no_flows.job_id == "f5__F5_apex_synthesis__NO_flows__CN__moderno__s42"
    assert no_macro.model_id == "F5_apex_synthesis__NO_macro-us-eu"
    for job, block in ((no_flows, "flows"), (no_macro, "macro us/eu")):
        assert job.kind == J.KIND_FAMILY and job.seed == 42
        assert job.params["ablate_blocks"] == [block]
        assert job.params["after"] == baseline.job_id == job.params["size_from"]
        assert job.params["champion_id"] == "F5_apex_synthesis"
        assert {key: job.params[key] for key in baseline.params} == baseline.params
    assert [job.order for job in queue] == [0, 1, 2] and {job.tier for job in queue} == {4}
    assert J.TIER_NAMES[J.ABLATION_TIER] == "block_ablations"
    # Another kind of champion keeps its own trainer and parameters.
    v12 = J.block_ablation_queue(
        "f3", "V12_5_SYMPLECTIC_FISHER", ["flows"], market="US", arm="continuo", seed=7, tier=1
    )
    assert [job.kind for job in v12] == [J.KIND_V12_5] * 2 and {job.tier for job in v12} == {1}
    assert v12[1].params["symplectic"] is True and "champion_id" not in v12[1].params
    assert v12[1].job_id == "f3__V12_5_SYMPLECTIC_FISHER__NO_flows__US__continuo__s7"
    with pytest.raises(ValueError, match="at least one block"):
        J.block_ablation_queue("f5", "F5_apex_synthesis", [])
    with pytest.raises(ValueError, match="same job"):
        J.block_ablation_queue("f5", "F5_apex_synthesis", ["a b", "a/b"])
    with pytest.raises(ValueError, match="unknown node"):
        J.block_ablation_queue("zz", "F5_apex_synthesis", ["flows"])


def test_hosted_nodes_share_one_queue_with_strict_tiers_and_alternating_nodes() -> None:
    f1, f2 = J.build_node_queue("f1"), J.build_node_queue("f2")
    merged = J.merge_node_queues([f1, f2])
    assert sorted(_ids(merged)) == sorted(_ids(f1) + _ids(f2))
    assert [job.order for job in merged] == list(range(len(merged)))
    tiers = [job.tier for job in merged]
    assert tiers == sorted(tiers)
    # Tier 0: the two champions alternate arm by arm, so both families start at once.
    head = merged[:8]
    assert [job.node for job in head] == ["f1", "f2"] * 4
    assert [(job.market, job.arm) for job in head[0::2]] == list(J.FOUR_ARMS)
    assert [(job.market, job.arm) for job in head[1::2]] == list(J.FOUR_ARMS)
    # Every node keeps its own relative order, and nothing but "order" changes.
    for node, original in (("f1", f1), ("f2", f2)):
        mine = [job for job in merged if job.node == node]
        assert _ids(mine) == _ids(original)
        for before, after in zip(original, mine, strict=True):
            assert J.JobSpec.from_dict({**after.to_dict(), "order": before.order}) == before
    # A dependency always points to a job of the same merged queue.
    known = set(_ids(merged))
    assert all(job.params.get("after", job.job_id) in known for job in merged)
    assert J.merge_node_queues([f1]) == f1
    with pytest.raises(ValueError, match="two hosted queues"):
        J.merge_node_queues([f1, f1])


def test_extra_nodes_are_validated() -> None:
    assert J.parse_extra_nodes(None, "f1") == ()
    assert J.parse_extra_nodes(" f2, f4 ", "f1") == ("f2", "f4")
    for bad in ("f9", "dgx", "f1", "f2,f2"):
        with pytest.raises(ValueError):
            J.parse_extra_nodes(bad, "f1")

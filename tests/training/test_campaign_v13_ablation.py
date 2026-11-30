"""Block ablations of the V13 campaign: zeroed physics columns over lazy sessions (CPU)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from mars_titan.training.campaign_v13.receipts import ablation_fingerprint
from mars_titan.training.campaign_v13.sessions import (
    AblatedSessions,
    PrefetchSessions,
    ablate_blocks,
    block_columns,
    plan_sessions,
)

LAYOUT: dict[str, dict[str, Any]] = {
    "flows": dict(physics_offset=6, physics_feature_width=3, physics_mask_width=1, sha256="aa"),
    "macro": dict(physics_offset=10, physics_feature_width=2, physics_mask_width=2, sha256="bb"),
    "keyed": dict(keys=["flow_feat", "flow_mask"], sha256="cc"),
}
SPLIT_NAMES = ("train", "val", "cal", "eval")


class LazyList:
    """Stand-in of the loader's lazy sequence: index, slice, iteration, +, day_ints, n_rows."""

    def __init__(self, sessions: list[dict[str, Any]]) -> None:
        self.sessions = sessions

    def __len__(self) -> int:
        return len(self.sessions)

    def __getitem__(self, item: int | slice) -> Any:
        if isinstance(item, slice):
            return LazyList(self.sessions[item])
        return self.sessions[item]

    def __iter__(self) -> Any:
        return (self[i] for i in range(len(self)))

    def __add__(self, other: LazyList) -> LazyList:
        return LazyList(self.sessions + other.sessions)

    def day_ints(self) -> np.ndarray:
        return np.array([int(s["day_int"]) for s in self.sessions], dtype=np.int64)

    def n_rows(self) -> int:
        return sum(int(s["physics_v4"].shape[0]) for s in self.sessions)


def _sessions(count: int, first_day: int = 19000) -> list[dict[str, Any]]:
    gen = torch.Generator().manual_seed(first_day)
    return [
        dict(
            day_int=first_day + i,
            physics_v4=torch.randn(5, 14, generator=gen) + 30.0,  # no value is zero by chance
            target_returns=torch.randn(5, generator=gen),
        )
        for i in range(count)
    ]


def _splits() -> dict[str, Any]:
    return dict(
        train=LazyList(_sessions(4)),
        val=LazyList(_sessions(2, 19100)),
        cal=LazyList(_sessions(2, 19200)),
        eval=LazyList(_sessions(3, 19300)),
        block_layout=LAYOUT,
        dataset_sha256="d" * 64,
    )


def test_ablated_view_zeroes_exactly_the_columns_of_the_block_in_every_session() -> None:
    splits = _splits()
    stored = {
        name: [s["physics_v4"].clone() for s in splits[name].sessions] for name in SPLIT_NAMES
    }
    ablated, record = ablate_blocks(splits, ["flows"])
    assert record["blocks"] == ["flows"] and record["zeroed_columns"] == 4
    assert record["columns"] == [
        dict(block="flows", start=6, stop=10, feature_width=3, mask_width=1, sha256="aa")
    ]
    assert record["kept_blocks"] == ["macro", "keyed"] and ablated["ablation"] == record
    for name, originals in stored.items():
        view = ablated[name]
        assert isinstance(view, AblatedSessions) and len(view) == len(originals)
        for index, original in enumerate(originals):
            session = view[index]
            phys = session["physics_v4"]
            assert phys.dtype == torch.float32 and phys.shape == original.shape
            assert torch.count_nonzero(phys[:, 6:10]) == 0  # features and mask of the block
            assert torch.equal(phys[:, :6], original[:, :6])
            assert torch.equal(phys[:, 10:], original[:, 10:])
            # The stored session is never written: the view hands out a copy of the physics.
            source = splits[name].sessions[index]
            assert torch.equal(source["physics_v4"], original)
            assert session["target_returns"] is source["target_returns"]
            assert session["day_int"] == source["day_int"]
    assert "ablation" not in splits and isinstance(splits["train"], LazyList)


def test_ablated_view_keeps_the_contract_of_the_lazy_sequences() -> None:
    ablated, _ = ablate_blocks(_splits(), ["flows", "macro"])
    train, val = ablated["train"], ablated["val"]

    def clean(session: dict[str, Any]) -> bool:
        return int(torch.count_nonzero(session["physics_v4"][:, 6:14])) == 0

    assert list(train.day_ints()) == [19000, 19001, 19002, 19003] and train.n_rows() == 20
    head = train[1:3]
    assert isinstance(head, AblatedSessions) and len(head) == 2 and clean(head[0])
    joined = train + val
    assert isinstance(joined, AblatedSessions) and len(joined) == 6 and clean(joined[5])
    assert [int(s["day_int"]) for s in joined] == [19000, 19001, 19002, 19003, 19100, 19101]
    assert all(clean(s) for s in train) and clean(train[-1])
    # The read-ahead view and the access plan of the campaign work on top of it.
    assert all(clean(s) for s in PrefetchSessions(train, depth=2))
    planned, _plan = plan_sessions(
        ablated, device_type="cpu", hardware_target="cpu", vram_budget_gb=None
    )
    assert all(clean(s) for name in SPLIT_NAMES for s in planned[name])
    # Views with different columns do not concatenate silently.
    other, _ = ablate_blocks(_splits(), ["flows"])
    with pytest.raises(TypeError):
        _ = train + other["val"]
    # Plain lists (in-memory splits) are handled the same way and claim no lazy extras.
    listed, _ = ablate_blocks(dict(train=_sessions(2), block_layout=LAYOUT), ["macro"])
    assert int(torch.count_nonzero(listed["train"][1]["physics_v4"][:, 10:14])) == 0
    assert getattr(listed["train"], "n_rows", None) is None


def test_ablation_fails_closed_on_unknown_keyed_or_out_of_range_blocks() -> None:
    splits = _splits()
    with pytest.raises(KeyError, match="nope"):
        ablate_blocks(splits, ["nope"])
    with pytest.raises(ValueError, match="keyed"):
        ablate_blocks(splits, ["keyed"])  # joined as separate keys, not as physics columns
    with pytest.raises(ValueError, match="at least one block"):
        ablate_blocks(splits, [])
    with pytest.raises(KeyError, match="flows"):
        ablate_blocks(dict(train=_sessions(1)), ["flows"])  # data loaded without blocks
    beyond = dict(flows=dict(physics_offset=12, physics_feature_width=3, physics_mask_width=1))
    view, _ = ablate_blocks(dict(splits, block_layout=beyond), ["flows"])
    with pytest.raises(ValueError, match="14 columns"):
        _ = view["train"][0]
    assert block_columns(LAYOUT, ["macro"])[0]["stop"] == 14


def test_the_data_fingerprint_of_an_ablated_job_names_the_block_and_changes() -> None:
    base = dict(sha256="d" * 64, source="loader_dataset_sha256", market="CN")
    _, flows = ablate_blocks(_splits(), ["flows"])
    _, macro = ablate_blocks(_splits(), ["macro"])
    one, two = ablation_fingerprint(base, flows), ablation_fingerprint(base, macro)
    assert one["unablated_sha256"] == "d" * 64 and one["ablation"]["blocks"] == ["flows"]
    assert one["source"] == "loader_dataset_sha256+ablation" and one["market"] == "CN"
    assert len({base["sha256"], one["sha256"], two["sha256"]}) == 3
    assert ablation_fingerprint(base, flows)["sha256"] == one["sha256"]
    assert base["sha256"] == "d" * 64 and "ablation" not in base

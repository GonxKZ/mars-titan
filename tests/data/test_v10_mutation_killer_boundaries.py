"""Mutation-Killer Boundary & Exact-Formula Tests (Round 2 -> >=90% AST Mutation Score)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn as nn

from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits
from mars_titan.data.financial_news_lake_v10 import (
    assign_causal_effective_session,
    score_financial_headline_cn,
    score_financial_headline_en,
)
from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    _lag_ym_by_1_month,
    compute_leave_one_out_sector_spillover,
)
from mars_titan.models.mmarrs.century_pretraining_v10 import run_century_stage1_pretraining


def test_kill_lag_ym_and_loo_exact_boundaries() -> None:
    assert _lag_ym_by_1_month(2023, 1) == "2023-02-01"
    assert _lag_ym_by_1_month(2023, 11) == "2023-12-01"
    assert _lag_ym_by_1_month(2023, 12) == "2024-01-01"
    assert _lag_ym_by_1_month(1999, 12) == "2000-01-01"

    # Single-stock sector -> peer_n == 0 -> peer_sent_1d == 0.0 & has_peer_news == False
    df = pd.DataFrame(
        {
            "ticker": ["SOLO", "P1", "P2"],
            "effective_session_date": ["2023-05-01"] * 3,
            "sentiment": [0.9, 0.8, -0.4],
            "n_articles": [5, 2, 3],
        }
    )
    out = compute_leave_one_out_sector_spillover(
        df, {"SOLO": "energy", "P1": "financials", "P2": "financials"}
    )
    assert out.loc[0, "peer_news_count_1d"] == 0
    assert float(out.loc[0, "peer_sent_1d"]) == 0.0
    assert bool(out.loc[0, "has_peer_news"]) is False
    assert out.loc[1, "peer_news_count_1d"] == 3
    assert math.isclose(float(out.loc[1, "peer_sent_1d"]), -0.4, abs_tol=1e-5)
    assert bool(out.loc[1, "has_peer_news"]) is True


def test_kill_after_hours_exact_minute_and_weekday_boundaries() -> None:
    # US exact minute boundaries (EDT UTC-4 in June):
    #   09:29 EDT = 13:29Z (pre, +0d)
    #   09:30 EDT = 13:30Z (rth, +0d)
    #   15:59 EDT = 19:59Z (rth, +0d)
    #   16:00 EDT = 20:00Z on Thu 2023-06-15 -> post, +1d -> Fri 2023-06-16!
    #   16:00 EDT = 20:00Z on Fri 2023-06-16 -> post, +3d -> Mon 2023-06-19!
    #   Sat 2023-06-17 -> weekend, +2d -> Mon 2023-06-19!
    #   Sun 2023-06-18 -> weekend, +1d -> Mon 2023-06-19!
    us_ts = pd.Series(
        [
            "2023-06-15T13:29:00Z",
            "2023-06-15T13:30:00Z",
            "2023-06-15T19:59:00Z",
            "2023-06-15T20:00:00Z",
            "2023-06-16T20:00:00Z",
            "2023-06-17T15:00:00Z",
            "2023-06-18T15:00:00Z",
        ]
    )
    eff_u, bkt_u = assign_causal_effective_session(us_ts, "US")
    assert bkt_u.tolist() == ["pre", "rth", "rth", "post", "post", "weekend", "weekend"]
    assert eff_u.tolist() == [
        "2023-06-15",
        "2023-06-15",
        "2023-06-15",
        "2023-06-16",
        "2023-06-19",
        "2023-06-19",
        "2023-06-19",
    ]

    # CN exact minute boundaries (CST UTC+8):
    #   09:29 CST = 01:29Z (pre), 09:30 CST = 01:30Z (rth),
    #   14:59 CST = 06:59Z (rth), 15:00 CST = 07:00Z (post +1d Thu / +3d Fri)
    cn_ts = pd.Series(
        [
            "2023-06-15T01:29:00Z",
            "2023-06-15T01:30:00Z",
            "2023-06-15T06:59:00Z",
            "2023-06-15T07:00:00Z",
            "2023-06-16T07:00:00Z",
        ]
    )
    eff_c, bkt_c = assign_causal_effective_session(cn_ts, "CN")
    assert bkt_c.tolist() == ["pre", "rth", "rth", "post", "post"]
    assert eff_c.tolist() == ["2023-06-15", "2023-06-15", "2023-06-15", "2023-06-16", "2023-06-19"]

    # Exact lexicon polarity formulas (2 pos + 1 neg -> (2-1)/3 = +1/3)
    assert math.isclose(score_financial_headline_en("beat surge miss"), 1.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(score_financial_headline_en("crash plunge beat"), -1.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(score_financial_headline_cn("买入增持亏损"), 1.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(score_financial_headline_cn("亏损暴跌买入"), -1.0 / 3.0, abs_tol=1e-9)


def test_kill_prepend_continuous_exact_boundaries_and_tensor_formulas(tmp_path: Path) -> None:
    dims = {
        "prices_dim": 7,
        "fundamentals_dim": 4,
        "macro_dim": 6,
        "news_dim": 2,
        "charts_dim": 2,
        "physics_dim": 40,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 5,
    }
    mod_sess = {
        "day_int": torch.tensor(10959, dtype=torch.int64),  # 2000-01-03
        "asset_ids": torch.arange(20, dtype=torch.int64),
        "prices": torch.zeros((20, 7)),
        "fundamentals": torch.zeros((20, 4)),
        "macro": torch.zeros((20, 6)),
        "news": torch.zeros((20, 2)),
        "charts": torch.zeros((20, 2)),
        "physics_v4": torch.zeros((20, 40)),
        "high_snr_context": torch.zeros((20, 8)),
        "context": torch.zeros((20, 8)),
        "exposures": torch.zeros((20, 4)),
        "rmt_loadings": torch.zeros((20, 5)),
        "modality_mask": torch.ones((20, 5), dtype=torch.bool),
        "modality_present": torch.ones((20, 5), dtype=torch.bool),
        "modality_age": torch.ones((20, 5)),
        "horizon_mask": torch.ones((6,), dtype=torch.float32),
        "realized_vol": torch.full((20,), 0.02),
        "adv_usd": torch.full((20,), 1e7),
        "target_returns": torch.zeros((20, 6)),
    }

    # Exact cut boundary: "2000-01-01" MUST raise ValueError (kills >= -> > mutant!)
    p_cut = tmp_path / "exact_cut.pt"
    torch.save(
        {
            "market": "US",
            "sessions": [
                {"date": "2000-01-01", "x": torch.ones(16, 19), "y": torch.ones(16) * 0.01}
            ],
        },
        p_cut,
    )
    with pytest.raises(ValueError, match="Century temporal leak"):
        prepend_continuous_century_to_splits(
            {"train": [mod_sess], "dims": dims}, p_cut, market="US"
        )

    # Exact asset count boundary (15 skipped, 16 kept!), exact day_int fallback (no day_int key),
    # exact max_pre_sessions striding, exact v10 regime alignment in physics_v4, exact r_vol & y6!
    sessions_data = []
    # 1 session with 15 assets (skipped) + 20 sessions with 16 assets (strided by max_pre=10)
    sessions_data.append(
        {"date": "1999-11-01", "x": torch.ones(15, 19), "y": torch.full((15,), 0.02)}
    )
    for k in range(20):
        x_k = torch.zeros((16, 19), dtype=torch.float32)
        x_k[:, :7] = 1.5
        x_k[:, 5] = 2.0  # r_vol = |2.0| * 0.02 + 0.01 = 0.05!
        x_k[:, 7:9] = 0.75
        x_k[:, 9:19] = 3.25  # 10 v10 regime cols!
        y_k = torch.full((16,), 0.02, dtype=torch.float32)
        sessions_data.append(
            {
                "date": f"1999-12-{1 + k:02d}",
                "assets": [f"T{j:02d}" for j in range(10)] + [f"OLD_{j}" for j in range(6)],
                "x": x_k,
                "y": y_k,
            }
        )
    p_ok = tmp_path / "ok.pt"
    torch.save({"market": "US", "sessions": sessions_data}, p_ok)

    sp = {
        "train": [mod_sess],
        "dims": dims,
        "tickers": [f"T{j:02d}" for j in range(20)],
        "daily_v9_dims": (12, 8),  # physics_v4 ends with [12 reg | 8 asset] -> v10_reg_end = 32!
    }
    sp_out = prepend_continuous_century_to_splits(sp, p_ok, market="US", max_pre_sessions=10)
    # 21 raw -> strided to 10 chosen; verify exact striding + non-empty + exact formulas!
    assert 9 <= sp_out["continuous_century_prepended"] <= 10
    s0 = sp_out["train"][0]
    # Verify exact r_vol formula (kills + -> - and * -> / mutants!)
    assert float(s0["realized_vol"][0].item()) == pytest.approx(0.05, abs=1e-5)
    # Verify exact multi-horizon target scaling y * sqrt(h) (kills * -> / mutant!)
    assert float(s0["target_returns"][0, 0].item()) == pytest.approx(0.02, abs=1e-5)
    assert float(s0["target_returns"][0, 5].item()) == pytest.approx(
        0.02 * math.sqrt(63.0), abs=1e-4
    )
    # Verify exact v10 regime placement at physics_v4[:, 22:32] (v10_reg_end=32, n_reg_copy=10)
    assert float(s0["physics_v4"][0, 22].item()) == pytest.approx(3.25, abs=1e-5)
    assert float(s0["physics_v4"][0, 31].item()) == pytest.approx(3.25, abs=1e-5)
    assert float(s0["physics_v4"][0, 32].item()) == pytest.approx(0.0, abs=1e-5)
    # Verify canonical asset_id continuity for T00..T09 (0..9) and non-overlapping >=10000 for OLD_*
    assert s0["asset_ids"][:10].tolist() == list(range(10))
    assert int(s0["asset_ids"][10].item()) >= 10_000
    # Verify macro, context, horizon_mask, modality_present populated
    assert float(s0["macro"][0, 0].item()) == pytest.approx(0.75, abs=1e-5)
    assert float(s0["horizon_mask"][0].item()) == 1.0 and float(s0["horizon_mask"][1].item()) == 0.0
    assert bool(s0["modality_present"][:, 0].all()) and not bool(s0["modality_present"][:, 1].any())

    # Round-3 boundary killers for prepend_continuous_century_to_splits:
    # (a) Empty raw_sessions returns splits unchanged; empty train returns splits unchanged
    p_empty = tmp_path / "empty.pt"
    torch.save({"market": "US", "sessions": []}, p_empty)
    sp_e1 = prepend_continuous_century_to_splits(
        {"train": [mod_sess], "dims": dims}, p_empty, market="US"
    )
    assert len(sp_e1["train"]) == 1
    sp_e2 = prepend_continuous_century_to_splits({"train": [], "dims": dims}, p_ok, market="US")
    assert len(sp_e2["train"]) == 0

    # (b) Session with day_int == first_modern_day (10959) MUST NOT be prepended;
    #     max_pre_sessions=0 keeps all eligible; omitted assets -> exact arange(10000, 10000+16);
    #     in_d=12 (in_d-9=3 < 10) & exact phys_dim == r9+a9 boundary!
    p_edge = tmp_path / "edge.pt"
    x12 = torch.zeros((16, 12), dtype=torch.float32)
    x12[:, :7] = 0.5
    x12[:, 7:9] = 0.25
    x12[:, 9:12] = 2.5  # 3 regime cols!
    torch.save(
        {
            "market": "US",
            "sessions": [
                {"date": "1999-12-30", "day_int": 10955, "x": x12, "y": torch.full((16,), 0.01)},
                {"date": "1999-12-31", "day_int": 10959, "x": x12, "y": torch.full((16,), 0.01)},
            ],
        },
        p_edge,
    )
    dims_eq = dict(dims, physics_dim=18)
    mod_eq = dict(mod_sess, physics_v4=torch.zeros((20, 18)))
    sp_edge = prepend_continuous_century_to_splits(
        {"train": [mod_eq], "dims": dims_eq, "daily_v9_dims": (10, 8)},
        p_edge,
        market="US",
        max_pre_sessions=0,
    )
    assert sp_edge["continuous_century_prepended"] == 1  # day_int==10959 excluded!
    se0 = sp_edge["train"][0]
    assert se0["asset_ids"].tolist() == list(range(10_000, 10_016))
    # v10_reg_end == 18 - 8 == 10, n_reg_copy == min(10, 12-9, 10) == 3 -> cols [7:10] == 2.5!
    assert float(se0["physics_v4"][0, 7].item()) == pytest.approx(2.5, abs=1e-5)
    assert float(se0["physics_v4"][0, 9].item()) == pytest.approx(2.5, abs=1e-5)
    assert float(se0["physics_v4"][0, 10].item()) == pytest.approx(0.0, abs=1e-5)

    # (c) in_d == 7 (no macro, no v10 reg) & daily_v9_dims=(0, 8) (r9_dim==0 -> no reg copy)
    p_d7 = tmp_path / "d7.pt"
    torch.save(
        {
            "market": "US",
            "sessions": [
                {"date": "1999-12-20", "x": torch.ones(16, 7), "y": torch.ones(16) * 0.01}
            ],
        },
        p_d7,
    )
    sp_d7 = prepend_continuous_century_to_splits(
        {"train": [mod_sess], "dims": dims, "daily_v9_dims": (0, 8)},
        p_d7,
        market="US",
        max_pre_sessions=1,
    )
    assert sp_d7["continuous_century_prepended"] == 1
    assert float(sp_d7["train"][0]["macro"].abs().sum().item()) == 0.0


def test_kill_century_pretraining_exact_boundaries_and_ic_learning(tmp_path: Path) -> None:
    class _LinearProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(19, 1, bias=True)
            nn.init.zeros_(self.w.weight)
            nn.init.constant_(self.w.bias, 5.0)  # Non-zero mean offset kills centering mutants!

        def forward(
            self, batch: dict[str, torch.Tensor], state: object = None
        ) -> dict[str, torch.Tensor]:
            # Check exact r_vol, y6 multi-horizon scaling, macro, prices shapes & values
            y0 = batch["target_returns"][:, 0]
            y5 = batch["target_returns"][:, 5]
            assert torch.allclose(y5, y0 * math.sqrt(63.0), atol=1e-4)
            assert float(batch["realized_vol"].min().item()) >= 1e-3
            pred = self.w(batch["physics_v4"][:, :19]).expand(-1, 6)
            return {"alpha": pred, "state": None}

    # Exact cut boundary: "2000-01-01" MUST raise ValueError (kills >= -> > mutant!)
    p_cut = tmp_path / "cut_exact.pt"
    torch.save(
        {
            "market": "US",
            "sessions": [{"date": "2000-01-01", "x": torch.randn(10, 19), "y": torch.randn(10)}],
        },
        p_cut,
    )
    with pytest.raises(ValueError, match="Century era leak"):
        run_century_stage1_pretraining(
            _LinearProbe(),
            century_pt_path=p_cut,
            market="US",
            dims={"physics_dim": 24},
            dev=torch.device("cpu"),
            forward_fn=lambda m, b, st: m(b, st),
        )

    # Exact n_a < 8 boundary (7 skipped, exact 8 kept!) + non-zero mean target (10.0 + 0.05*x0)
    # kills pred-mean -> pred+mean, y-mean -> y+mean, 1-ic -> 1+ic, denom * -> /!
    torch.manual_seed(7)
    sessions = [
        {"date": "1980-01-01", "x": torch.randn(7, 19), "y": torch.randn(7)},  # 7 < 8 -> skipped!
        {
            "date": "1980-01-02",
            "x": torch.randn(8, 19),
            "y": 10.0 + 0.05 * torch.randn(8),
        },  # 8 kept!
    ]
    for i in range(11):
        x = torch.randn(16, 19)
        y = 10.0 + 0.05 * x[:, 0]  # Non-zero mean + perfectly predictable linear signal!
        sessions.append({"date": f"1985-05-{10 + i:02d}", "x": x, "y": y})
    p_learn = tmp_path / "learn.pt"
    torch.save({"market": "US", "sessions": sessions}, p_learn)

    m = _LinearProbe()
    tel = run_century_stage1_pretraining(
        m,
        century_pt_path=p_learn,
        market="US",
        dims={"physics_dim": 24, "macro_dim": 4},
        dev=torch.device("cpu"),
        forward_fn=lambda mod, b, st: mod(b, st),
        epochs=3,
        lr=2e-2,
        max_sessions=10,
        grad_accum_steps=2,
        seed=42,
    )
    assert tel["century_sessions_used"] == 10
    assert tel["century_mean_ic"] > 0.35
    assert tel["century_mean_loss"] < 0.65
    assert 0.0 <= tel["wall_s"] < 60.0  # Kills time.time() - t0 -> time.time() + t0!

    # Exact divisible accum (4 steps, accum=2 -> EXACTLY 2 opt_updates, kills pending>0 -> >=0!)
    # + max_sessions=0 keeps all + in_dim=5 fallback r_vol==0.02 & no macro!
    p_small = tmp_path / "small5.pt"
    torch.save(
        {
            "market": "US",
            "sessions": [
                {
                    "date": f"1981-01-0{1 + i}",
                    "x": torch.ones(8, 5),
                    "y": torch.linspace(0.0, 0.1, 8),
                }
                for i in range(4)
            ],
        },
        p_small,
    )

    class _SmallProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(8, 6)

        def forward(self, b: dict[str, torch.Tensor], st: object = None) -> dict[str, torch.Tensor]:
            assert float(b["macro"].abs().sum().item()) == 0.0
            assert torch.allclose(b["realized_vol"], torch.full((8,), 0.02))
            return {"alpha": self.w(b["physics_v4"][:, :8]), "state": None}

    tel_s = run_century_stage1_pretraining(
        _SmallProbe(),
        century_pt_path=p_small,
        market="US",
        dims={"physics_dim": 12, "macro_dim": 4},
        dev=torch.device("cpu"),
        forward_fn=lambda mod, b, st: mod(b, st),
        epochs=1,
        max_sessions=0,
        grad_accum_steps=2,
    )
    assert tel_s["century_steps"] == 4
    assert tel_s["century_opt_updates"] == 2  # Exactly 4/2 = 2, zero extra flush!

    # in_dim=9 (mc_k = min(4, 9-7) = 2) verifies exact macro copy slice 7:9!
    p_d9 = tmp_path / "d9.pt"
    x9 = torch.zeros(8, 9)
    x9[:, 7:9] = 1.75
    torch.save(
        {
            "market": "US",
            "sessions": [{"date": "1982-01-02", "x": x9, "y": torch.linspace(0.0, 0.1, 8)}],
        },
        p_d9,
    )

    class _Macro9Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(8, 6)

        def forward(self, b: dict[str, torch.Tensor], st: object = None) -> dict[str, torch.Tensor]:
            assert float(b["macro"][0, 0].item()) == pytest.approx(1.75)
            assert float(b["macro"][0, 1].item()) == pytest.approx(1.75)
            assert float(b["macro"][0, 2].item()) == pytest.approx(0.0)
            return {"alpha": self.w(b["physics_v4"][:, :8]), "state": None}

    tel_9 = run_century_stage1_pretraining(
        _Macro9Probe(),
        century_pt_path=p_d9,
        market="US",
        dims={"physics_dim": 12, "macro_dim": 4},
        dev=torch.device("cpu"),
        forward_fn=lambda mod, b, st: mod(b, st),
        epochs=1,
        max_sessions=1,
        grad_accum_steps=1,
    )
    assert tel_9["century_steps"] == 1

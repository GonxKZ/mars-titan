"""Comprehensive CPU FP32 unit tests for Wave-11 QuantMind enrichment, External SOTA rivals,
and the Wave-11 Apex-vs-Rivals benchmark orchestrator.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch

from mars_titan.data.quantmind_knowledge_enrichment_v11 import (
    ENRICHMENT_FEATURE_NAMES,
    PRE_2024_EPOCH_DAY_LIMIT,
    QUANTMIND_EVENT_TAXONOMY,
    CausalQuantMindKnowledgeIndex,
    CausalViolationError,
    CitationRecord,
    FactorRecord,
    NewsRecord,
    PaperStructureTreeRecord,
    QuantMindSubprocessBridge,
    SourceRefRecord,
    ThesisRecord,
    TreeNodeRecord,
    assign_strictly_causal_session_date,
    date_to_epoch_day,
    default_quantmind_python,
    extract_causal_news_factor_enrichment,
)
from mars_titan.models.baselines.master_cross_stock_sota import (
    BoostingCrossSectionBaseline,
    MasterCrossStockSOTA,
    RidgeCrossSectionBaseline,
    ZeroBaseline,
    build_external_baseline,
    huber_rank_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WAVE11_SCRIPT = REPO_ROOT / "scripts" / "run_wave11_apex_vs_external_sota_gpu_fp32.py"


def _sample_source(seed: str = "paper1") -> SourceRefRecord:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return SourceRefRecord(
        kind="arxiv",
        uri=f"https://arxiv.org/abs/{seed}",
        fetched_at=dt.datetime(2023, 12, 20, 12, 0, tzinfo=dt.UTC),
        content_hash=digest,
    )


def _sample_paper_tree(as_of: dt.datetime) -> PaperStructureTreeRecord:
    root_id = str(uuid4())
    leaf_id = str(uuid4())
    src = _sample_source("2312.15235v1")
    nodes = {
        root_id: TreeNodeRecord(
            node_id=root_id,
            parent_id=None,
            position=0,
            title="MASTER: Market-Guided Stock Transformer",
            summary="Market-guided temporal and cross-stock attention for equity forecasting.",
            citations=(
                CitationRecord(source_id="2312.15235v1", page=1, quote="MASTER"),
                CitationRecord(source_id="2312.15235v1", page=3, quote="Market-Guided Gating"),
            ),
            children_ids=(leaf_id,),
        ),
        leaf_id: TreeNodeRecord(
            node_id=leaf_id,
            parent_id=root_id,
            position=0,
            title="Market-Guided Gating",
            summary="Softmax feature gating conditioned on market status.",
            content="F_hat = F * softmax(W m / beta).",
            citations=(CitationRecord(source_id="2312.15235v1", page=3, quote="Eq. 1"),),
            children_ids=(),
        ),
    }
    return PaperStructureTreeRecord(
        as_of=as_of,
        source=src,
        source_title="MASTER: Market-Guided Stock Transformer",
        source_content_hash=src.content_hash or "",
        root_node_id=root_id,
        nodes=nodes,
        tags=("transformer", "cross_stock"),
    )


# ---------------------------------------------------------------------------
# 1. QuantMind Knowledge Index & Fail-Closed Causality Tests
# ---------------------------------------------------------------------------


def test_quantmind_index_fail_closed_pre2024_and_asof_causality() -> None:
    idx = CausalQuantMindKnowledgeIndex(strictly_pre_2024=True, require_citations=True)

    t_2022 = dt.datetime(2022, 6, 15, 14, 0, tzinfo=dt.UTC)
    t_2023 = dt.datetime(2023, 11, 10, 18, 30, tzinfo=dt.UTC)
    t_2024 = dt.datetime(2024, 1, 1, 0, 0, tzinfo=dt.UTC)

    cit = (CitationRecord(source_id="src_1", page=2, quote="Verified pre-2024 evidence"),)
    tree_rec = _sample_paper_tree(t_2022)
    fac_rec = FactorRecord(
        as_of=t_2022,
        source=_sample_source("fac_mom"),
        factor_name="cross_sectional_momentum_21d",
        universe="US",
        citations=cit,
        tags=("momentum", "US"),
    )
    thesis_rec = ThesisRecord(
        as_of=t_2023,
        source=_sample_source("thesis_1"),
        claim="Rate hikes tighten valuation multiples for long-duration equities.",
        citations=cit,
        tags=("macro", "US"),
    )
    news_rec = NewsRecord(
        as_of=t_2023,
        source=_sample_source("news_aapl"),
        headline="AAPL beats quarterly earnings and raises guidance",
        event_type="earnings_surprise",
        timestamp=t_2023,
        entities=("AAPL",),
        sentiment="positive",
        materiality="high",
        citations=cit,
        tags=("earnings",),
    )

    e1 = idx.ingest(tree_rec)
    e2 = idx.ingest(fac_rec)
    e3 = idx.ingest(thesis_rec)
    e4 = idx.ingest(news_rec)
    assert len(idx) == 4
    assert len({e1.record_sha256, e2.record_sha256, e3.record_sha256, e4.record_sha256}) == 4

    # Strict point-in-time query: 2022 cutoff must NEVER see 2023 records
    q_2022 = idx.query_as_of(dt.datetime(2022, 12, 31, 23, 59, tzinfo=dt.UTC))
    assert {e.record.item_type for e in q_2022} == {"paper_structure_tree", "factor"}
    q_2023 = idx.query_as_of(dt.datetime(2023, 12, 31, 23, 59, tzinfo=dt.UTC))
    assert len(q_2023) == 4

    # Fail-closed rejections:
    # (a) post-2023 as_of
    with pytest.raises(CausalViolationError):
        idx.ingest(
            ThesisRecord(
                as_of=t_2024,
                source=_sample_source("leak_2024"),
                claim="Leaked 2024 thesis",
                citations=cit,
            )
        )
    # (b) pre-2024 as_of with post-2023 available_at
    with pytest.raises(CausalViolationError):
        idx.ingest(
            FactorRecord(
                as_of=t_2023,
                available_at=dt.datetime(2024, 2, 1, 0, 0, tzinfo=dt.UTC),
                source=_sample_source("leak_avail"),
                factor_name="post2024_release",
                citations=cit,
            )
        )
    # (c) naive timestamp without timezone
    with pytest.raises(CausalViolationError):
        FactorRecord(
            as_of=dt.datetime(2023, 5, 1, 12, 0),  # naive!
            source=_sample_source("naive"),
            factor_name="bad_ts",
            citations=cit,
        )
    # (d) missing citations when require_citations=True
    with pytest.raises(CausalViolationError):
        idx.ingest(
            ThesisRecord(
                as_of=t_2023,
                source=_sample_source("uncited"),
                claim="No citation",
                citations=(),
            )
        )
    # (e) query cutoff >= 2024 fails closed
    with pytest.raises(CausalViolationError):
        idx.query_as_of(t_2024)

    man = idx.export_manifest()
    assert man["strictly_pre_2024"] is True
    assert man["total_records"] == 4
    assert man["cited_records"] == 4
    assert len(man["index_sha256"]) == 64


def test_quantmind_causal_news_enrichment_t_plus_1_and_zero_synthetic_fill() -> None:
    # 10 consecutive weekdays in Dec 2023 (all strictly < 2024-01-01)
    dates = [
        dt.date(2023, 12, 4),
        dt.date(2023, 12, 5),
        dt.date(2023, 12, 6),
        dt.date(2023, 12, 7),
        dt.date(2023, 12, 8),
        dt.date(2023, 12, 11),
        dt.date(2023, 12, 12),
        dt.date(2023, 12, 13),
        dt.date(2023, 12, 14),
        dt.date(2023, 12, 15),
    ]
    epoch_days = np.asarray([date_to_epoch_day(d) for d in dates], dtype=np.int64)
    assets = ("AAPL", "MSFT", "NVDA")

    # Verify US close cutoff (16:00 ET = 21:00 UTC in Dec) & CN cutoff (15:00 CST = 07:00 UTC)
    assert assign_strictly_causal_session_date(
        dt.datetime(2023, 12, 4, 15, 0, tzinfo=dt.UTC), market="US"
    ) == dt.date(2023, 12, 4)
    assert assign_strictly_causal_session_date(
        dt.datetime(2023, 12, 4, 21, 30, tzinfo=dt.UTC), market="US"
    ) == dt.date(2023, 12, 5)
    assert assign_strictly_causal_session_date(
        dt.datetime(2023, 12, 4, 7, 30, tzinfo=dt.UTC), market="CN"
    ) == dt.date(2023, 12, 5)

    base_events = [
        {
            "headline": "AAPL beats quarterly earnings and raises guidance",
            "event_type": "earnings_surprise",
            "as_of": "2023-12-04T14:00:00Z",  # during US trading on day 0 -> T+1 lands on day 1!
            "entities": ["AAPL"],
            "sentiment": "positive",
            "materiality": "high",
        },
        {
            "headline": "Federal Reserve FOMC warns of rate hike inflation risk",
            "event_type": "macro_central_bank_shock",
            "as_of": "2023-12-05T21:15:00Z",  # after-hours day 1 -> base day 2 -> T+1 lands day 3!
            "entities": [],
            "sentiment": "negative",
            "materiality": "high",
        },
        {
            "headline": (
                "Regulatory antitrust investigation probe into NVDA semiconductor supply chain"
            ),
            "event_type": "regulatory_policy_shock",
            "as_of": "2023-12-07T15:00:00Z",  # day 3 -> T+1 lands day 4!
            "entities": ["NVDA"],
            "sentiment": "negative",
            "materiality": "medium",
        },
    ]

    res = extract_causal_news_factor_enrichment(
        base_events,
        session_epoch_days=epoch_days,
        asset_ids=assets,
        market="US",
        causal_shift_sessions=1,
        strictly_pre_2024=True,
    )
    assert res.features.shape == (len(dates), len(assets), len(ENRICHMENT_FEATURE_NAMES))
    assert res.features.dtype == np.float32
    assert res.observed_mask.shape == (len(dates), len(assets))
    assert bool(np.isfinite(res.features).all())
    assert len(QUANTMIND_EVENT_TAXONOMY) == 6
    assert len(res.provenance_sha256) == 64

    # Strict T+1 check: day 0 MUST be completely unobserved (0.0 everywhere)!
    assert not bool(res.observed_mask[0].any())
    assert float(np.max(np.abs(res.features[0]))) == 0.0

    # Day 1: ONLY AAPL observed with positive earnings_surprise (channel 0)
    assert bool(res.observed_mask[1, 0]) is True
    assert bool(res.observed_mask[1, 1]) is False
    assert bool(res.observed_mask[1, 2]) is False
    assert float(res.features[1, 0, 0]) > 0.0
    assert float(np.max(np.abs(res.features[1, 1]))) == 0.0

    # Day 3: macro shock broadcasts across all 3 assets (negative channel 1)
    assert bool(res.observed_mask[3].all())
    assert bool(np.all(res.features[3, :, 1] < 0.0))

    # Zero synthetic backfill invariant: every unobserved cell is EXACTLY 0.0
    assert float(np.max(np.abs(res.features[~res.observed_mask]))) == 0.0

    # P2-3 regression: pre-range events (base_day < days_arr[0]) drop cleanly instead of
    # landing on days_arr[1] via searchsorted == 0!
    pre_range_events = list(base_events) + [
        {
            "headline": "Ancient pre-range bankruptcy shock in 2022",
            "event_type": "mna_distress",
            "as_of": "2022-05-10T14:00:00Z",
            "entities": ["MSFT"],
            "sentiment": "negative",
            "materiality": "high",
        }
    ]
    res_pre = extract_causal_news_factor_enrichment(
        pre_range_events,
        session_epoch_days=epoch_days,
        asset_ids=assets,
        market="US",
        causal_shift_sessions=1,
        strictly_pre_2024=True,
    )
    assert res_pre.metadata["n_events_dropped_out_of_range"] >= 1
    assert np.array_equal(res_pre.features, res.features)
    assert np.array_equal(res_pre.observed_mask, res.observed_mask)

    # Strict causality under future mutation: day 6 crisis must NOT alter <= 5!
    mutated_events = list(base_events) + [
        {
            "headline": "Massive bankruptcy default war crisis crash across AAPL MSFT NVDA",
            "event_type": "mna_distress",
            "as_of": "2023-12-12T15:00:00Z",
            "entities": ["AAPL", "MSFT", "NVDA"],
            "sentiment": "negative",
            "materiality": "high",
        }
    ]
    res_mut = extract_causal_news_factor_enrichment(
        mutated_events,
        session_epoch_days=epoch_days,
        asset_ids=assets,
        market="US",
        causal_shift_sessions=1,
        strictly_pre_2024=True,
    )
    assert float(np.max(np.abs(res_mut.features[:6] - res.features[:6]))) == 0.0
    assert np.array_equal(res_mut.observed_mask[:6], res.observed_mask[:6])
    assert res_mut.provenance_sha256 != res.provenance_sha256

    # Fail-closed on causal_shift_sessions < 1 and on 2024 events or 2024 target days
    with pytest.raises(CausalViolationError):
        extract_causal_news_factor_enrichment(
            base_events, session_epoch_days=epoch_days, asset_ids=assets, causal_shift_sessions=0
        )
    with pytest.raises(CausalViolationError):
        extract_causal_news_factor_enrichment(
            [{"headline": "2024 leak", "as_of": "2024-01-02T10:00:00Z", "entities": ["AAPL"]}],
            session_epoch_days=epoch_days,
            asset_ids=assets,
            strictly_pre_2024=True,
        )
    with pytest.raises(CausalViolationError):
        extract_causal_news_factor_enrichment(
            base_events,
            session_epoch_days=np.asarray([PRE_2024_EPOCH_DAY_LIMIT], dtype=np.int64),
            asset_ids=assets,
            strictly_pre_2024=True,
        )


def test_quantmind_venv_subprocess_bridge_smoke() -> None:
    py_exe = default_quantmind_python()
    bridge = QuantMindSubprocessBridge(quantmind_python=py_exe)
    if not bridge.is_available():
        pytest.skip("QuantMind isolated virtualenv not present on this host")

    probe = bridge.probe()
    assert probe["ok"] is True
    for model_name in ("News", "Factor", "Thesis", "PaperStructureTree", "Citation", "SourceRef"):
        assert model_name in probe["available_models"]

    t_2023 = dt.datetime(2023, 10, 15, 13, 0, tzinfo=dt.UTC)
    records = [
        NewsRecord(
            as_of=t_2023,
            source=_sample_source("qm_news"),
            headline="PBOC cuts reserve requirement ratio 央行降准释放流动性",
            event_type="macro_central_bank_shock",
            timestamp=t_2023,
            entities=("600519.SH",),
            sentiment="positive",
            materiality="high",
            citations=(CitationRecord(source_id="pboc_2023", page=1, quote="RRR cut"),),
        ),
        FactorRecord(
            as_of=t_2023,
            source=_sample_source("qm_fac"),
            factor_name="earnings_revision_breadth",
            universe="CN_CSI800",
        ),
        ThesisRecord(
            as_of=t_2023,
            source=_sample_source("qm_th"),
            claim="Liquidity easing lifts A-share cyclical leaders over 21-day horizons.",
        ),
        _sample_paper_tree(t_2023),
    ]
    res = bridge.validate_records(records)
    assert res["ok"] is True
    assert res["count"] == 4
    assert all(item["validated"] is True for item in res["results"])


# ---------------------------------------------------------------------------
# 2. External SOTA & Entregable-2 Baselines: Causality, Edge Cases, Strict FP32
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_name,kwargs",
    [
        ("MASTER_CrossStock", {"d_model": 32, "cross_attn_mode": "landmark", "n_landmarks": 8}),
        ("MASTER_CrossStock", {"d_model": 32, "cross_attn_mode": "exact"}),
        ("CompactTransformer", {"d_model": 32}),
        ("RNN", {"d_model": 32}),
        ("LSTM", {"d_model": 32}),
        ("GRU", {"d_model": 32}),
        ("DLinear", {"d_model": 32}),
        ("iTransformer", {"d_model": 32}),
        ("PatchTST", {"d_model": 32}),
        ("TimeMixer", {"d_model": 32}),
        ("MambaStock", {"d_model": 32}),
    ],
)
def test_external_pytorch_baselines_causality_fp32_edge_cases_and_zero_sync(
    model_name: str, kwargs: dict[str, object]
) -> None:
    torch.manual_seed(42)
    f_dim = 16
    mkt_dim = 8
    model = build_external_baseline(
        model_name,
        input_dim=f_dim,
        market_dim=mkt_dim,
        dropout=0.0,
        max_seq_len=8,
        **kwargs,  # type: ignore[arg-type]
    ).eval()

    # (a) Exact 0.00e+00 future-mutation causality on (T, N, F)
    t_len, n_assets = 10, 12
    x = torch.randn(t_len, n_assets, f_dim, dtype=torch.float32)
    m_ctx = torch.randn(t_len, mkt_dim, dtype=torch.float32)
    x_mut = x.clone()
    m_mut = m_ctx.clone()
    t_cut = 4
    x_mut[t_cut + 1 :] = x_mut[t_cut + 1 :] + 1e6
    m_mut[t_cut + 1 :] = m_mut[t_cut + 1 :] - 1e6

    with torch.no_grad():
        y_base = model(x, market_ctx=m_ctx)
        y_mut = model(x_mut, market_ctx=m_mut)

    assert y_base.shape == (t_len, n_assets)
    assert y_base.dtype == torch.float32
    assert bool(torch.isfinite(y_base).all())
    prefix_diff = float((y_base[: t_cut + 1] - y_mut[: t_cut + 1]).abs().max().item())
    assert prefix_diff == 0.0, f"{model_name} leaked future info: max_diff={prefix_diff}"

    # (b) Single cross-section (N, F) interface + backward pass + Huber/Rank loss
    x_2d = torch.randn(n_assets, f_dim, dtype=torch.float32)
    m_1d = torch.randn(mkt_dim, dtype=torch.float32)
    y_target = torch.randn(n_assets, dtype=torch.float32) * 0.02
    model.train()
    out_2d = model.forward_full(x_2d, market_ctx=m_1d)
    pred_2d = out_2d["pred"]
    assert pred_2d.shape == (n_assets,)
    assert pred_2d.dtype == torch.float32
    loss = huber_rank_loss(pred_2d, y_target) + 0.01 * out_2d["quantiles"].pow(2).mean()
    loss.backward()
    assert bool(torch.isfinite(loss).all())
    # P2-2 regression: 100% of registered parameters MUST receive live non-None gradients!
    dead_params = [
        name for name, p in model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not dead_params, f"{model_name} has dead/unused parameters: {dead_params}"

    # (c) Edge-case safety: N=0, N=1, NaN / +Inf / -Inf inputs
    model.eval()
    with torch.no_grad():
        for n_edge in (0, 1):
            x_e = torch.randn(n_edge, f_dim, dtype=torch.float32)
            out_e = model(x_e, market_ctx=m_1d)
            assert out_e.shape == (n_edge,)
            assert out_e.dtype == torch.float32
            assert bool(torch.isfinite(out_e).all())

            x_seq_e = torch.randn(4, n_edge, f_dim, dtype=torch.float32)
            out_seq_e = model(x_seq_e, market_ctx=m_ctx[:4])
            assert out_seq_e.shape == (4, n_edge)
            assert bool(torch.isfinite(out_seq_e).all())

        x_nan = x_2d.clone()
        x_nan[0, 0] = float("nan")
        x_nan[1, 2] = float("inf")
        x_nan[2, 3] = float("-inf")
        m_nan = m_1d.clone()
        m_nan[0] = float("nan")
        out_nan = model(x_nan, market_ctx=m_nan)
        assert out_nan.shape == (n_assets,)
        assert bool(torch.isfinite(out_nan).all())

    # (d) Zero host syncs during forward (monkeypatch .item / .tolist)
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError(f"Host sync forbidden inside {model_name}.forward()")

    try:
        torch.Tensor.item = _forbid  # type: ignore[method-assign]
        torch.Tensor.tolist = _forbid  # type: ignore[method-assign]
        with torch.no_grad():
            _ = model(x, market_ctx=m_ctx)
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]


@pytest.mark.parametrize(
    "model_name",
    ["MASTER_CrossStock", "iTransformer", "PatchTST", "TimeMixer", "MambaStock"],
)
def test_sota_rivals_large_panel_n4213_fp32_no_oom(model_name: str) -> None:
    """Verify MASTER + all 4 2024-2026 SOTA rivals handle US N=4,213 cleanly in CPU FP32."""
    torch.manual_seed(7)
    if model_name == "MASTER_CrossStock":
        model: torch.nn.Module = MasterCrossStockSOTA(
            input_dim=24,
            market_dim=12,
            d_model=32,
            n_heads=4,
            n_temporal_layers=1,
            n_cross_layers=1,
            cross_attn_mode="landmark",
            n_landmarks=16,
        ).eval()
    else:
        model = build_external_baseline(
            model_name,
            input_dim=24,
            market_dim=12,
            d_model=32,
            max_seq_len=8,
            dropout=0.0,
        ).eval()
    x = torch.randn(4213, 24, dtype=torch.float32)
    m = torch.randn(12, dtype=torch.float32)
    with torch.no_grad():
        out = model.forward_full(x, market_ctx=m)
    assert out["pred"].shape == (4213,)
    assert out["quantiles"].shape == (4213, 9)
    assert out["pred"].dtype == torch.float32
    assert bool(torch.isfinite(out["pred"]).all())
    # Quantiles must be monotonically non-decreasing across all 9 levels
    q_diff = out["quantiles"][:, 1:] - out["quantiles"][:, :-1]
    assert bool((q_diff >= -1e-6).all())


def test_wave11_tracks_a2_and_b2_smoke_and_legacy_compat(tmp_path: Path) -> None:
    """Verify optional Track A2 (2024-2026 SOTA) & Track B2 (F2_holonic_apex + closed-loop v2)."""
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import run_wave11_apex_vs_external_sota_gpu_fp32 as w11

    # Default Track A,B must remain 100% backward-compatible (no A2/B2 bleed)
    ab_specs = w11.build_wave11_campaign_specs(
        markets=("US",),
        dataset_arms=("v10",),
        tracks=("A", "B"),
        source="synthetic_smoke",
        smoke=True,
    )
    assert {s.track for s in ab_specs} <= {
        "A_external_rival",
        "B_family_parent",
        "B_apex_synthesis",
        "B_ablation",
    }

    # Track A2 + B2 specs
    a2b2_specs = w11.build_wave11_campaign_specs(
        markets=("US",),
        dataset_arms=("v10",),
        tracks=("A2", "B2"),
        source="synthetic_smoke",
        smoke=True,
    )
    a2_ids = {s.model_id for s in a2b2_specs if s.track == "A2_sota_2024_2026"}
    assert a2_ids == {"iTransformer", "PatchTST", "TimeMixer", "MambaStock"}
    b2_specs = [s for s in a2b2_specs if s.track == "B2_wave11_v2"]
    assert {s.model_id for s in b2_specs} == {
        "F2_holonic_apex",
        "F5_apex_synthesis",
        "MARS_TITAN_OMNI_5FAM_APEX",
    }
    f5_b2 = next(s for s in b2_specs if s.model_id == "F5_apex_synthesis")
    assert f5_b2.enable_closed_loop_noise_coupling is True

    # Live CPU FP32 execution of 1 Track A2 rival (MambaStock) + Track B2 arms (incl. OMNI #37)
    out_gz = tmp_path / "w11_a2b2.jsonl.gz"
    npz_dir = tmp_path / "npz"
    selected = [next(s for s in a2b2_specs if s.model_id == "MambaStock"), *b2_specs]
    for sp in selected:
        rec = w11.run_single_wave11_trial(
            sp,
            device_str="cpu",
            hardware_target="cpu",
            multiyear_panel_dir=None,
            full_d3_dir=None,
            external_multimodal_dir=None,
            dataset_modern_dir=None,
            dataset_continuous_dir=None,
            out_gz=out_gz,
            npz_dir=npz_dir,
            gross_floor=0.65,
            require_apex_synthesis=True,
        )
        assert rec["oos_nan_count"] == 0
        assert rec["gross_floor_passed"] is True
        assert rec["strictly_pre_2024"] is True
        if sp.model_id == "F2_holonic_apex":
            assert rec["apex_synthesis_status"] == "native_holonic_apex"
        if sp.model_id == "F5_apex_synthesis":
            assert rec["apex_synthesis_status"] == "native_apex_synthesis_v2_closed_loop"
            assert rec["enable_closed_loop_noise_coupling"] is True
        if sp.model_id == "MARS_TITAN_OMNI_5FAM_APEX":
            assert rec["apex_synthesis_status"] == "native_omni_5fam_apex"
            assert rec["backend"] == "mars_titan_s6_strict_fp32"


def test_tabular_rivals_zero_ridge_boosting_val_only_fit() -> None:
    rng = np.random.default_rng(42)
    n_tr, n_va, n_ev, f_dim = 400, 120, 120, 10
    x_tr = rng.normal(size=(n_tr, f_dim)).astype(np.float32)
    x_va = rng.normal(size=(n_va, f_dim)).astype(np.float32)
    x_ev = rng.normal(size=(n_ev, f_dim)).astype(np.float32)
    w_true = np.array([0.005, -0.004, 0.003] + [0.0] * (f_dim - 3), dtype=np.float32)
    y_tr = x_tr @ w_true + rng.normal(0.0, 0.01, size=n_tr).astype(np.float32)
    y_va = x_va @ w_true + rng.normal(0.0, 0.01, size=n_va).astype(np.float32)
    b_tr = [(i, i + 20) for i in range(0, n_tr, 20)]
    b_va = [(i, i + 20) for i in range(0, n_va, 20)]

    z = ZeroBaseline()
    z.fit()
    assert float(np.max(np.abs(z.predict(x_ev)))) == 0.0

    ridge = RidgeCrossSectionBaseline(alphas=(1.0, 100.0, 1000.0))
    r_info = ridge.fit(x_tr, y_tr, b_tr, x_va, y_va, b_va)
    assert r_info["backend"] == "sklearn_ridge_cholesky"
    r_pred = ridge.predict(x_ev)
    assert (
        r_pred.shape == (n_ev,)
        and r_pred.dtype == np.float32
        and bool(np.isfinite(r_pred).all())
    )

    boost = BoostingCrossSectionBaseline(seed=42)
    b_info = boost.fit(
        x_tr,
        y_tr,
        b_tr,
        x_va,
        y_va,
        b_va,
        hp_grid=[{"max_depth": 3, "learning_rate": 0.05, "n_estimators": 20, "l2_reg": 5.0}],
    )
    assert b_info["backend"] in ("lightgbm", "xgboost", "sklearn_hgb")
    b_pred = boost.predict(x_ev)
    assert (
        b_pred.shape == (n_ev,)
        and b_pred.dtype == np.float32
        and bool(np.isfinite(b_pred).all())
    )


# ---------------------------------------------------------------------------
# 3. Wave-11 Orchestrator `--smoke` End-to-End Dry-Run + Resume + Track C
# ---------------------------------------------------------------------------


def test_wave11_orchestrator_smoke_dry_run_and_resume(tmp_path: Path) -> None:
    out_gz = tmp_path / "wave11_smoke.jsonl.gz"
    npz_dir = tmp_path / "npz"
    summary_json = tmp_path / "summary.json"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'scripts'}"

    cmd = [
        sys.executable,
        str(WAVE11_SCRIPT),
        "--smoke",
        "--markets",
        "US",
        "--dataset-arms",
        "v10,v10_continuo",
        "--tracks",
        "A,B,C",
        "--bootstrap-block-len",
        "4",
        "--bootstrap-replicates",
        "200",
        "--require-apex-synthesis",
        "--out-gz",
        str(out_gz),
        "--npz-dir",
        str(npz_dir),
        "--summary-json",
        str(summary_json),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    assert out_gz.is_file()
    assert summary_json.is_file()

    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    # 2 arms * (8 Track A rivals + 2 Track B parent/apex + 2 Track B ablations) = 24 records
    assert len(rows) == 24
    model_ids = {r["model_id"] for r in rows}
    for expected in (
        "Zero",
        "Ridge",
        "Boosting",
        "DLinear",
        "LSTM",
        "GRU",
        "CompactTransformer",
        "MASTER_CrossStock",
        "F5_super_champ",
        "F5_apex_synthesis",
        "F5_equal_param_dense",
        "F5_equal_compute_depth",
    ):
        assert expected in model_ids

    for r in rows:
        assert r["precision"] == "fp32_strict"
        assert r["allow_tf32"] is False
        assert r["autocast_enabled"] is False
        assert r["strictly_pre_2024"] is True
        assert r["oos_nan_count"] == 0
        assert r["gross_floor_passed"] is True
        if not r["is_null_zero_baseline"]:
            assert float(r["oos_mean_gross"]) >= 0.65
            assert set(r["s228_calibration_ablation"].keys()) == {
                "RAW_EXACT",
                "CLIP_2.5s",
                "LIQ_CLIP",
                "LIQ_RANK",
            }
        if r["model_id"] == "F5_apex_synthesis":
            assert r["apex_synthesis_status"] == "native_apex_synthesis_sota"
            assert r["backend"] == "mars_titan_s6_strict_fp32"
        # Zero forbidden local paths in compact trace
        raw_json = json.dumps(r, sort_keys=True)
        for bad in ("/home/", "/Users/", "scratch/", "/tmp/"):
            assert bad not in raw_json

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["total_trials"] == 24
    assert len(summary["multiplicity_dsr_by_record"]) == 24
    assert len(summary["paired_comparisons"]) > 0
    assert len(summary["matched_vs_expanded_universe_attribution"]) == 12
    assert set(summary["win_tie_loss_ci95_rank_ic"].keys()) == {"WIN", "TIE", "LOSS"}
    assert set(summary["win_tie_loss_point_rank_ic"].keys()) == {"WIN", "TIE", "LOSS"}

    # Verify resumability: second invocation skips all 24 completed records cleanly
    proc2 = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0
    assert proc2.stdout.count("[W11][RESUME-SKIP]") == 24

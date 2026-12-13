"""Phase 1 (P0.3 + P0.4) Permanent Red-Green Property Suite: DATA-01/02, Exp A2, F4-01..05, CN-01, HOR-01.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), deterministic, zero Mode B parquet reads.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.data.crypto_context_v13 import (
    SEALED_MODE_B_PATH_TOKENS,
    SealViolationError as V13SealViolationError,
    refuse_sealed_path,
)
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import build_mars_titan_f5_apex_agentic
from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
    CANONICAL_FM8_PART_IDS_9,
    MASSIVE_TOOL_CATALOG_32,
    VERIFIED_6_TOOL_CODES,
    VERIFIED_6_TOOL_INDICES,
    MassiveArsenal32Config,
    MassiveQuantToolArsenal32,
    VectorizedMarketSignalBank32,
)
from mars_titan.models.rivals_v13.common import (
    SealViolationError as RivalsSealViolationError,
    refuse_sealed_paths,
)
from mars_titan.training.campaign_v13.worker import CampaignPaths, WorkerConfig
from mars_titan.v15.contracts.horizon_labels import (
    HORIZON_DEFINITIONS,
    HorizonId,
    resolve_horizon_id,
)
from mars_titan.v15.contracts.mode_a_allowlist import (
    ModeAAllowlist,
    assert_mode_a_path_tokens_safe,
)
from mars_titan.v15.contracts.paths import (
    resolve_sealed_dataset_root,
    resolve_state_root,
    resolve_sublayer_root,
)
from mars_titan.v15.contracts.types import (
    AMBIGUOUS_BARE_TOOL_IDS,
    SEAL_CUTOFF_TS_NS,
    SealViolationError as V15SealViolationError,
)
from mars_titan.v15.data_pipeline.eastmoney_allowlist import (
    _iso_utc_to_ns,
    _next_xshg_session_iso,
    sanitize_eastmoney_dataframe,
)
from mars_titan.v15.data_pipeline.multiscale_phd_context import HORIZON_BAND_SPECS

REPO_ROOT = Path(__file__).resolve().parents[2]
ARSENAL_SRC = (
    REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "massive_tool_arsenal_32_sota.py"
)


def _make_batch(
    n: int,
    *,
    seed: int = 17,
    charts_dim: int = 32,
    prices_dim: int = 46,
    funds_dim: int = 32,
    fm8_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    b: dict[str, torch.Tensor] = dict(
        prices=torch.randn((n, prices_dim), generator=g) * 0.1,
        fundamentals=torch.randn((n, funds_dim), generator=g) * 0.1,
        macro=torch.randn((n, 24), generator=g) * 0.1,
        news=torch.randn((n, 32), generator=g) * 0.1,
        charts=torch.randn((n, charts_dim), generator=g) * 0.1,
        physics=torch.randn((n, 24), generator=g) * 0.1,
        context=torch.randn((n, 12), generator=g) * 0.1,
        exposures=torch.randn((n, 9), generator=g) * 0.1,
        rmt_loadings=torch.randn((n, 5), generator=g) * 0.1,
        asset_ids=torch.arange(n, dtype=torch.int64),
        modality_mask=torch.ones((n, 5), dtype=torch.float32),
        modality_present=torch.ones((n, 5), dtype=torch.float32),
        modality_age=torch.rand((n, 5), generator=g) * 30.0,
        realized_vol=torch.full((n,), 0.02, dtype=torch.float32),
        adv_usd=torch.exp(torch.randn((n,), generator=g) + 15.0),
        target_returns=torch.randn((n, 6), generator=g) * 0.01,
    )
    if fm8_ids is not None:
        b["fm8_partition_id"] = fm8_ids
    return b


# ---------------------------------------------------------------------------
# 1. DATA-01: Mode A Manifest Allowlist + Token/Symlink Defense-in-Depth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_rel",
    [
        "holdout_2024_purified/continuo/a.parquet",
        "v15_clean_data_layer/modeB_2024plus/macro_fred/x.parquet",
        "intraday_1m_rescued/modeB_live_t0/x.parquet",
        "wave2_overlays/repairs/cn_modeB_daily_2024_2026_clean.parquet",
        "wave2_overlays/repairs/us_modeB_sp500_2024_2025_clean.parquet",
        "wave2_overlays/raw_harvest/cboe/VIX_History.csv",
        "encyclopedia_overlays/MODE_B_2024PLUS/foo.parquet",
        "some\\windows\\path\\modeB_2024plus\\bar.parquet",
    ],
)
def test_data_01_defense_in_depth_token_guards_reject_all_mode_b_paths(bad_rel: str) -> None:
    """All 3 path guards + V15 token guard fail closed on every Mode B / raw_harvest path."""
    with pytest.raises(V13SealViolationError, match="sealed path"):
        refuse_sealed_path(bad_rel)
    with pytest.raises(RivalsSealViolationError, match="sealed Mode B token"):
        refuse_sealed_paths(bad_rel)
    with pytest.raises(V15SealViolationError, match="MODE_B_PATH_VIOLATION"):
        assert_mode_a_path_tokens_safe(bad_rel)
    cfg = WorkerConfig(
        node="n0",
        hardware="rtx_5050",
        data_root=bad_rel,
        out_root="/tmp/out_ok",
        campaign_id="c0",
        session_id="s0",
        session_start=0.0,
        relay_hours=1.0,
    )
    with pytest.raises(ValueError, match="sealed"):
        CampaignPaths.from_config(cfg)


def test_data_01_symlink_escape_and_legitimate_sealed_root_paths(tmp_path: Path) -> None:
    """Symlink to Mode B fails closed; legitimate Mode A paths inside dataset_v15_purified_sealed pass."""
    mb_dir = tmp_path / "modeB_2024plus"
    mb_dir.mkdir()
    mb_file = mb_dir / "secret.parquet"
    mb_file.write_bytes(b"sealed")
    benign_link = tmp_path / "benign_training_input.parquet"
    benign_link.symlink_to(mb_file)

    with pytest.raises(V13SealViolationError, match="sealed path"):
        refuse_sealed_path(benign_link)
    with pytest.raises(RivalsSealViolationError, match="sealed Mode B token"):
        refuse_sealed_paths(benign_link)
    with pytest.raises(V15SealViolationError, match="MODE_B_PATH_VIOLATION"):
        assert_mode_a_path_tokens_safe(benign_link)

    # Legitimate Mode A paths inside `dataset_v15_purified_sealed` MUST NOT be false-positived!
    for ok_path in (
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed/dataset_v14_complete/panels/US/meta.json",
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed/century_purified/US/chunk_00000/prices.npy",
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed/v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet",
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed/wave2_overlays/repairs/macro_shiller_gold_live_repaired_modeA.parquet",
    ):
        assert refuse_sealed_path(ok_path) == Path(ok_path)
        assert_mode_a_path_tokens_safe(ok_path)


def test_data_01_manifest_allowlist_blocks_renamed_unlisted_mixed_dir_and_quarantined(
    tmp_path: Path,
) -> None:
    """Manifest-backed allowlist catches renamed Mode B files, mixed dirs, and quarantined artifacts."""
    root = tmp_path / "dataset_v15_purified_sealed"
    (root / "manifests").mkdir(parents=True)
    (root / "wave2_overlays" / "repairs").mkdir(parents=True)
    (root / "v15_clean_data_layer" / "modeA_pre2024").mkdir(parents=True)

    ok_a = root / "wave2_overlays" / "repairs" / "clean_modeA.parquet"
    ok_a.write_bytes(b"modeA_clean_bytes")
    # Renamed unlisted Mode B copy with benign name inside mixed dir (blacklist alone would miss!)
    renamed_evil = root / "wave2_overlays" / "repairs" / "totally_benign_renamed.parquet"
    renamed_evil.write_bytes(b"smuggled_modeB_bytes")
    quar_f = root / "v15_clean_data_layer" / "modeA_pre2024" / "fred_NFCI.parquet"
    quar_f.write_bytes(b"nfci_bytes")

    import hashlib

    sha_ok = hashlib.sha256(ok_a.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "v15.test",
        "entries": [
            {
                "rel_path": "wave2_overlays/repairs/clean_modeA.parquet",
                "data_mode": "MODE_A_PRE2024",
                "sha256": sha_ok,
                "tags": ["MODE_A_SEALED"],
            },
            {
                "rel_path": "v15_clean_data_layer/modeA_pre2024/fred_NFCI.parquet",
                "data_mode": "MODE_A_PRE2024",
                "sha256": hashlib.sha256(quar_f.read_bytes()).hexdigest(),
                "tags": ["NON_STRICT_PIT_QUARANTINE"],
            },
            {
                "rel_path": "wave2_overlays/repairs/cn_modeB_daily.parquet",
                "data_mode": "MODE_B_LIVE_T0",
                "sha256": "0" * 64,
                "tags": ["MODE_B_SEALED"],
            },
        ],
    }
    (root / "manifests" / "manifest_modeA_pre2024_sha256.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    al = ModeAAllowlist.from_manifests(root, ("manifests/manifest_modeA_pre2024_sha256.json",))
    # Authorized file passes with SHA-256 verification
    assert al.assert_authorized(ok_a, verify_sha256=True) == ok_a.resolve()
    # Renamed unlisted file inside mixed dir fails BEFORE opening!
    with pytest.raises(V15SealViolationError, match="unlisted"):
        al.assert_authorized(renamed_evil)
    # Mixed directory opened as directory fails BEFORE listing/opening!
    with pytest.raises(V15SealViolationError, match="mixed/unsplit"):
        al.assert_authorized(root / "wave2_overlays" / "repairs")
    # Quarantined artifact rejected by default, permitted only with explicit allow_quarantined=True
    with pytest.raises(V15SealViolationError, match="quarantined"):
        al.assert_authorized(quar_f)
    assert al.assert_authorized(quar_f, allow_quarantined=True) == quar_f.resolve()
    # Tampered SHA-256 rejected
    ok_a.write_bytes(b"tampered!")
    with pytest.raises(V15SealViolationError, match="SHA256_MISMATCH"):
        al.assert_authorized(ok_a, verify_sha256=True)

    # Path traversal & absolute paths MUST fail closed (Neon #65 P0 regression lock!)
    for bad_rel in (
        "../../modeA/ok.parquet",
        "./../modeA/ok.parquet",
        "modeA/../modeA/ok.parquet",
        "/etc/passwd",
        "C:\\windows\\system32\\cmd.exe",
    ):
        with pytest.raises(V15SealViolationError, match="traversal|absolute|empty"):
            ModeAAllowlist.from_explicit_relpaths(root, [bad_rel])
    bad_man = root / "manifests" / "bad_traversal.json"
    bad_man.write_text(
        json.dumps(
            {
                "entries": [
                    {"rel_path": "../../modeA/ok.parquet", "data_mode": "MODE_A_PRE2024"}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(V15SealViolationError, match="traversal"):
        ModeAAllowlist.from_manifests(root, ("manifests/bad_traversal.json",))


def test_data_01_live_manifests_allowlist_zero_mode_b_entries() -> None:
    """Load real Mode A manifests (metadata only, 0 Mode B reads) and verify strict isolation."""
    sealed = resolve_sealed_dataset_root()
    if not (sealed / "manifests" / "manifest_modeA_pre2024_sha256.json").is_file():
        pytest.skip(f"Sealed dataset root not present at {sealed}")
    al = ModeAAllowlist.from_manifests(sealed)
    assert len(al.allowed_relpaths) >= 2000
    for rel in al.allowed_relpaths:
        low = rel.lower()
        assert not any(tok in low for tok in SEALED_MODE_B_PATH_TOKENS), f"Leaked Mode B: {rel}"
    # Legitimate Mode A metadata file passes
    assert al.assert_authorized(sealed / "dataset_v14_complete/panels/US/meta.json").is_file()
    # Mode B & raw_harvest & mixed repairs dir fail closed pre-open
    for forbidden in (
        sealed / "holdout_2024_purified/holdout_2024_forensic_audit.json",
        sealed / "wave2_overlays/raw_harvest",
        sealed / "wave2_overlays/repairs",
        sealed / "v15_clean_data_layer/modeB_2024plus",
    ):
        with pytest.raises(V15SealViolationError, match="MODE_B_PATH_VIOLATION|MODE_A_ALLOWLIST_VIOLATION"):
            al.assert_authorized(forbidden)


# ---------------------------------------------------------------------------
# 2. Exp A2: 100 Random FM-8 & Mode B Seal Perturbations (Exact 0-ULP Proof!)
# ---------------------------------------------------------------------------


def test_exp_a2_100_random_fm8_and_seal_perturbations_zero_ulp() -> None:
    """Astra Exp A2: 100 random FM-8 perturbations yield exact 0-ULP US invariance + 100% seal blocks."""
    torch.manual_seed(2026)
    cfg = MassiveArsenal32Config(hidden_dim=32, market="US", top_k=8, tool_rank=12)
    ars = MassiveQuantToolArsenal32(cfg)

    rng = np.random.default_rng(1337)
    # 100 randomized mixed-market FM-8 perturbations across ALL 9 canonical partitions!
    for trial in range(100):
        n_us = int(rng.integers(3, 8))
        n_other = int(rng.integers(4, 10))
        n_tot = n_us + n_other
        us_pids = rng.choice([17, 18, 22, 23], size=n_us)
        other_pids = rng.choice([35, 38, 39, 52, 53], size=n_other)
        pids = torch.from_numpy(np.concatenate([us_pids, other_pids]).astype(np.int64))
        b_base = _make_batch(n_tot, seed=1000 + trial, fm8_ids=pids)
        h_base = torch.randn((n_tot, 32), generator=torch.Generator().manual_seed(5000 + trial))

        b_mut = {k: v.clone() for k, v in b_base.items()}
        h_mut = h_base.clone()
        # Violently mutate non-US rows across ALL modalities (including NaN/Inf on odd trials!)
        for k in ("prices", "fundamentals", "macro", "news", "charts", "physics", "context", "exposures", "rmt_loadings"):
            b_mut[k][n_us:] = b_mut[k][n_us:] * float(rng.uniform(-50.0, 50.0)) + float(rng.uniform(-200.0, 200.0))
        b_mut["adv_usd"][n_us:] *= float(rng.uniform(1e-3, 1e5))
        b_mut["realized_vol"][n_us:] = float(rng.uniform(0.001, 0.49))
        h_mut[n_us:] = h_mut[n_us:] * 25.0 - 40.0
        if trial % 3 == 0:
            h_mut[n_us, 0] = float("nan")
            b_mut["prices"][n_us, 0] = float("inf")
            b_mut["adv_usd"][n_us] = float("nan")

        # Exercise BOTH train (multi-step balance_bias_fm8 + inertia_fm8) & eval modes!
        if trial % 2 == 0:
            ars.train()
        else:
            ars.eval()
        ars.reset_memory()
        ars.reset_grpo_loto_prior()
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o1_a = ars(h_base, batch=b_base)
            o2_a = ars(h_base, batch=b_base)
            ema_a = ars.domain_logit_ema_traces_fm8[:4].clone()
            bal_a = ars.router_balance_bias_fm8[:4].clone()

        ars.reset_memory()
        ars.reset_grpo_loto_prior()
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o1_b = ars(h_mut, batch=b_mut)
            o2_b = ars(h_mut, batch=b_mut)
            ema_b = ars.domain_logit_ema_traces_fm8[:4].clone()
            bal_b = ars.router_balance_bias_fm8[:4].clone()

        for key in ("tool_signals_32", "domain_weights", "tool_weights", "h_arsenal", "delta_alpha"):
            d1 = float((o1_a[key][:n_us] - o1_b[key][:n_us]).abs().max())
            d2 = float((o2_a[key][:n_us] - o2_b[key][:n_us]).abs().max())
            assert d1 == 0.0, f"Trial {trial} step1 FM-8 bleed on {key}: {d1}"
            assert d2 == 0.0, f"Trial {trial} step2 FM-8 bleed on {key}: {d2}"
        assert float((ema_a - ema_b).abs().max()) == 0.0, f"Trial {trial} FM-8 inertia bleed"
        assert float((bal_a - bal_b).abs().max()) == 0.0, f"Trial {trial} FM-8 balance_bias bleed"

    # Backward-grad 0-ULP FM-8 isolation + anti-vacuity positive control
    pids_g = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35, 52, 52], dtype=torch.int64)
    b_g1 = _make_batch(10, seed=777, fm8_ids=pids_g)
    b_g2 = {k: v.clone() for k, v in b_g1.items()}
    b_g2["prices"][4:] += 200.0
    b_g2["adv_usd"][4:] *= 1e4
    h_g1 = torch.randn((10, 32), generator=torch.Generator().manual_seed(778), requires_grad=True)
    h_g2 = h_g1.detach().clone()
    h_g2[4:] -= 50.0
    h_g2.requires_grad_(True)
    ars.train()
    ars.reset_memory()
    ars.reset_grpo_loto_prior()
    ars.zero_grad(set_to_none=True)
    og1 = ars(h_g1, batch=b_g1)
    (og1["h_arsenal"][:4].square().sum() + og1["delta_alpha"][:4].square().sum()).backward()
    grad_us_1 = h_g1.grad[:4].detach().clone()
    assert float(ars.router_balance_bias_fm8[0].abs().max()) > 0.0  # anti-vacuity US balance active

    ars.reset_memory()
    ars.reset_grpo_loto_prior()
    ars.zero_grad(set_to_none=True)
    og2 = ars(h_g2, batch=b_g2)
    (og2["h_arsenal"][:4].square().sum() + og2["delta_alpha"][:4].square().sum()).backward()
    grad_us_2 = h_g2.grad[:4].detach().clone()
    assert float((grad_us_1 - grad_us_2).abs().max()) == 0.0  # 0-ULP backward FM-8 isolation

    # Positive control: mutating US row 0 MUST perturb US outputs (> 1e-4)!
    b_pos = {k: v.clone() for k, v in b_g1.items()}
    b_pos["prices"][:4] += 5.0
    ars.eval()
    ars.reset_memory()
    with torch.no_grad():
        op1 = ars(h_g1.detach(), batch=b_g1)
        ars.reset_memory()
        op2 = ars(h_g1.detach(), batch=b_pos)
    assert float((op1["tool_signals_32"][:4] - op2["tool_signals_32"][:4]).abs().max()) > 1e-4

    # 100 randomized Mode B / unlisted path seal attacks -> 100% rejection!
    al = ModeAAllowlist.from_explicit_relpaths("/tmp/fake_sealed_root", ["modeA/ok.parquet"])
    tokens = ("holdout_2024", "modeB_2024plus", "modeB_live_t0", "raw_harvest", "cn_modeB", "2024plus", "unlisted_renamed")
    for trial in range(100):
        tok = tokens[trial % len(tokens)]
        attack = f"/tmp/fake_sealed_root/sub_{trial}/{tok}_{trial}.parquet"
        with pytest.raises(V15SealViolationError, match="MODE_B_PATH_VIOLATION|MODE_A_ALLOWLIST_VIOLATION"):
            al.assert_authorized(attack)


def test_f4_fm8_grpo_loto_pad_abstention_and_router_z_loss_isolation() -> None:
    """Neon #65 P1 locks: FM-8 GRPO-LOTO 0-ULP, abstention 0-drift, PAD -1/99 abstain, 0 inactive Z-loss grad."""
    torch.manual_seed(314)
    cfg = MassiveArsenal32Config(hidden_dim=32, market="US", top_k=8, tool_rank=12)
    ars = MassiveQuantToolArsenal32(cfg)
    ars.train()

    # 1. FM-8 update_grpo_loto_prior updates grpo_loto_prior_bias_fm8 with 0-ULP cross-market isolation!
    pids = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.int64)
    b = _make_batch(8, seed=410, fm8_ids=pids)
    h = torch.randn(8, 32)
    sa = ars(h, batch=b)["spec_alphas"].detach()
    y1 = torch.randn(8)
    y2 = y1.clone()
    y2[4:] = float("nan")
    sa2 = sa.clone()
    sa2[4:] = 1e30

    ars.reset_grpo_loto_prior()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        ars.update_grpo_loto_prior(sa, y1, fm8_partition_id=pids)
    us_loto_1 = ars.grpo_loto_prior_bias_fm8[0].clone()
    assert float(us_loto_1.abs().max()) > 0.0  # live update on bucket 0 (pid=17)

    ars.reset_grpo_loto_prior()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        ars.update_grpo_loto_prior(sa2, y2, fm8_partition_id=pids)
    us_loto_2 = ars.grpo_loto_prior_bias_fm8[0].clone()
    assert float((us_loto_1 - us_loto_2).abs().max()) == 0.0  # 0-ULP FM-8 GRPO-LOTO isolation

    # 2. active_tool_indices=() + fm8_partition_id in train() -> literal 0.0 drift on ALL buffers!
    ars0 = MassiveQuantToolArsenal32(
        MassiveArsenal32Config(hidden_dim=32, market="US", top_k=2, tool_rank=12, active_tool_indices=())
    )
    ars0.train()
    ema0 = ars0.tool_usage_ema_fm8.clone()
    bal0 = ars0.router_balance_bias_fm8.clone()
    dom0 = ars0.domain_logit_ema_traces_fm8.clone()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o0 = ars0(h, batch=b)
    assert bool(o0["all_tools_abstained"].all())
    assert float(o0["delta_alpha"].detach().abs().max()) == 0.0
    assert float(o0["router_z_loss"].detach().abs()) == 0.0
    assert float((ars0.tool_usage_ema_fm8 - ema0).abs().max()) == 0.0
    assert float((ars0.router_balance_bias_fm8 - bal0).abs().max()) == 0.0
    assert float((ars0.domain_logit_ema_traces_fm8 - dom0).abs().max()) == 0.0

    # 3. PAD (-1) and non-canonical (99) rows cleanly abstain (delta_alpha=0, h_arsenal=0, 0 buffer mut)
    for bad_pids in (
        torch.tensor([17, 17, 17, 17, 17, 17, -1, -1], dtype=torch.int64),
        torch.tensor([99, 99, 99, 99, 99, 99, 99, 99], dtype=torch.int64),
    ):
        b_pad = _make_batch(8, seed=420, fm8_ids=bad_pids)
        ars.reset_memory()
        ars.reset_grpo_loto_prior()
        ema_pre = ars.tool_usage_ema_fm8.clone()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            op = ars(h, batch=b_pad)
        pad_mask = (bad_pids < 0) | (bad_pids == 99)
        assert bool(op["all_tools_abstained"][pad_mask].all())
        assert float(op["delta_alpha"].detach()[pad_mask].abs().max()) == 0.0
        assert float(op["h_arsenal"].detach()[pad_mask].abs().max()) == 0.0
        if bool(pad_mask.all()):
            assert float((ars.tool_usage_ema_fm8 - ema_pre).abs().max()) == 0.0

    # 4. VERIFIED_6_TOOL_INDICES: router_z_loss.backward() leaks literal 0.0 grad into inactive 26 tools!
    ars6 = MassiveQuantToolArsenal32(
        MassiveArsenal32Config(
            hidden_dim=32, market="US", top_k=6, tool_rank=12, active_tool_indices=VERIFIED_6_TOOL_INDICES
        )
    )
    ars6.train()
    ars6.zero_grad(set_to_none=True)
    o6 = ars6(h, batch=b)
    o6["router_z_loss"].backward()
    inact = [i for i in range(32) if i not in VERIFIED_6_TOOL_INDICES]
    assert ars6.tool_router.weight.grad is not None
    assert ars6.tool_router.bias.grad is not None
    assert float(ars6.tool_router.weight.grad[inact].abs().max()) == 0.0
    assert float(ars6.tool_router.bias.grad[inact].abs().max()) == 0.0
    assert float(ars6.tool_router.weight.grad[list(VERIFIED_6_TOOL_INDICES)].abs().max()) > 0.0
    # Zero host syncs on subset FM-8 update_grpo_loto_prior (Neon #70 regression lock!)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        ars6.update_grpo_loto_prior(o6["spec_alphas"].detach(), y1, fm8_partition_id=pids)
    assert float(ars6.grpo_loto_prior_bias_fm8[0, inact].abs().max()) == 0.0
    assert float(ars6.grpo_loto_prior_bias_fm8[0, list(VERIFIED_6_TOOL_INDICES)].abs().max()) > 0.0


# ---------------------------------------------------------------------------
# 3. F4-01..05: T16 Mask, T27 Orientation, _safe_col, T12, STALE_PIT, 6-Tools, F4-05, Dynamo
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    bad_adv=st.sampled_from([1e18, 1e-12, float("nan"), float("inf"), -999.0]),
)
def test_f4_02_t16_pre_arithmetic_invalid_row_zero_bleed(seed: int, bad_adv: float) -> None:
    """Mutating adv_usd (incl. NaN/Inf/1e18) on an invalid row produces 0-ULP diff on valid rows."""
    bank = VectorizedMarketSignalBank32(hidden_dim=32, market="US").eval()
    g = torch.Generator().manual_seed(seed)
    h = torch.randn((12, 32), generator=g)
    h[11, 0] = float("nan")  # marks row 11 invalid (w_row[11] == 0)
    b1 = _make_batch(12, seed=seed)
    b2 = {k: v.clone() for k, v in b1.items()}
    b2["adv_usd"][11] = bad_adv
    with torch.no_grad():
        s1 = bank(h, batch=b1)
        s2 = bank(h, batch=b2)
        s_omit = bank(h[:11], batch={k: v[:11] for k, v in b1.items()})
    assert torch.isfinite(s1).all() and torch.isfinite(s2).all() and torch.isfinite(s_omit).all()
    assert float((s1[:11] - s2[:11]).abs().max()) == 0.0
    # Appending an invalid row matches omitting it within <= 1e-6 (SIMD reduction tree order;
    # kills unmasked N vs N-1 denominator mutant M3 which shifts T16 by > 1e-2!)
    assert float((s1[:11] - s_omit).abs().max()) <= 1e-6
    assert float((s1[:11, 15] - s_omit[:, 15]).abs().max()) <= 1e-6


def test_f4_03_t27_orientation_no_modulo_wrap_no_t21_t22_dup_and_honest_t12() -> None:
    """Verify T27 16-col invariance, no modulo wrapping, 1-col funds T21!=T22, and real/disabled T12."""
    bank = VectorizedMarketSignalBank32(hidden_dim=32, market="US").eval()
    h = torch.randn(16, 32, generator=torch.Generator().manual_seed(33))

    # 1. 16-col v14 charts.npy: v15_coupling_enabled=False vs True must NOT flip sign (0-ULP match!)
    b16 = _make_batch(16, seed=33, charts_dim=16)
    with torch.no_grad():
        s_v14 = bank(h, batch=b16, v15_coupling_enabled=False)
        s_v15 = bank(h, batch=b16, v15_coupling_enabled=True)
    assert float((s_v14[:, 26] - s_v15[:, 26]).abs().max()) == 0.0
    # Explicit T27 sign orientation (Astra §1.5): body > wick -> T27 > 0; wick > body -> T27 < 0
    b_ori = _make_batch(16, seed=33, charts_dim=16)
    b_ori["charts"][:8, 0:8] = 2.0
    b_ori["charts"][:8, 8:16] = 0.0
    b_ori["charts"][8:, 0:8] = 0.0
    b_ori["charts"][8:, 8:16] = 2.0
    with torch.no_grad():
        s_ori_14 = bank(h, batch=b_ori, v15_coupling_enabled=False)
        s_ori_15 = bank(h, batch=b_ori, v15_coupling_enabled=True)
    assert float(s_ori_14[:8, 26].min()) > 0.0 and float(s_ori_14[8:, 26].max()) < 0.0
    assert float((s_ori_14[:, 26] - s_ori_15[:, 26]).abs().max()) == 0.0

    # 2. 1-col US fundamentals.npy: T22 uses orthogonal h_s[5], NOT duplicate of T21!
    b1f = _make_batch(16, seed=34, funds_dim=1)
    with torch.no_grad():
        s_1f = bank(h, batch=b1f)
    assert float((s_1f[:, 20] - s_1f[:, 21]).abs().max()) > 1e-3

    # 3. Narrow prices (4 cols): out-of-range p5..p9 must NOT modulo-wrap onto p0..p3!
    b_nar = _make_batch(16, seed=35, prices_dim=4)
    with torch.no_grad():
        s_nar = bank(h, batch=b_nar)
    # T10 uses col 7 -> out-of-range -> literal 0.0 (not wrapped col 3!)
    assert float(s_nar[:, 9].abs().max()) == 0.0

    # 4. T12: disabled (0.0) without corwin_schultz_hl2; real Corwin-Schultz (2012) with 2-bar H/L!
    assert float(s_v14[:, 11].abs().max()) == 0.0
    b_cs = _make_batch(16, seed=36)
    # Construct varied 2-bar high/low pairs with non-zero Corwin-Schultz spread
    hl2 = torch.zeros((16, 4), dtype=torch.float32)
    for i in range(16):
        spr = 0.01 + 0.005 * i
        hl2[i, 0] = 100.0 * (1.0 + spr)  # H_t
        hl2[i, 1] = 100.0 * (1.0 - spr)  # L_t
        hl2[i, 2] = 100.0 * (1.0 + spr)  # H_{t-1}
        hl2[i, 3] = 100.0 * (1.0 - spr)  # L_{t-1}
    b_cs["corwin_schultz_hl2"] = hl2
    with torch.no_grad():
        s_cs = bank(h, batch=b_cs)
    assert float(s_cs[:, 11].abs().max()) > 0.1
    # Monotonic in spread width (larger H/L spread -> larger T12)
    assert float(s_cs[-1, 11]) > float(s_cs[0, 11])


def test_f4_04_tristate_stale_pit_canonical_ids_verified_6_tools_abstention_and_dynamo() -> None:
    """Verify explicit STALE_PIT policy, ARSENAL32_T* IDs, 6-tool subset, abstention, 0 syncs/breaks."""
    # Canonical IDs avoid bare T11..T14 collision
    for spec in MASSIVE_TOOL_CATALOG_32:
        assert spec.canonical_id == f"ARSENAL32_{spec.code}"
        assert spec.canonical_id not in AMBIGUOUS_BARE_TOOL_IDS

    # Static zero host syncs + zero runtime torch.tensor(...)
    rep = audit_zero_host_syncs(ARSENAL_SRC)
    assert rep["clean"] and rep["total_findings"] == 0, f"Host-sync findings: {rep}"
    tree = ast.parse(ARSENAL_SRC.read_text(encoding="utf-8"))
    tensor_calls = [
        int(node.lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "tensor"
    ]
    assert tensor_calls == [], f"Runtime torch.tensor calls: {tensor_calls}"

    # Explicit STALE_PIT (0) semantics
    h = torch.randn(12, 32, generator=torch.Generator().manual_seed(44))
    b_stale = _make_batch(12, seed=44)
    b_stale["modality_era_tags"] = torch.zeros((12, 5), dtype=torch.int8)  # EraTag.STALE_PIT == 0
    bank_strict = VectorizedMarketSignalBank32(hidden_dim=32, allow_stale_pit=False).eval()
    bank_allow = VectorizedMarketSignalBank32(hidden_dim=32, allow_stale_pit=True).eval()
    with torch.no_grad():
        s_strict = bank_strict(h, batch=b_stale)
        s_allow = bank_allow(h, batch=b_stale)
    assert float(s_strict[:, 20:27].abs().max()) == 0.0  # STALE_PIT disabled by default
    assert float(s_allow[:, 20:27].abs().max()) > 0.1  # STALE_PIT explicitly enabled
    b_abs = _make_batch(12, seed=44)
    b_abs["modality_era_tags"] = torch.full((12, 5), -1, dtype=torch.int8)  # ERA_ABSENT == -1
    with torch.no_grad():
        s_abs = bank_allow(h, batch=b_abs)
    assert float(s_abs[:, 20:27].abs().max()) == 0.0  # ERA_ABSENT always zeroed

    # Verified 6-tool subset (Exp B) + explicit abstention
    assert len(VERIFIED_6_TOOL_CODES) == len(VERIFIED_6_TOOL_INDICES) == 6
    cfg6 = MassiveArsenal32Config(
        hidden_dim=32,
        market="US",
        top_k=6,
        tool_rank=12,
        active_tool_indices=VERIFIED_6_TOOL_INDICES,
    )
    ars6 = MassiveQuantToolArsenal32(cfg6).eval()
    pids = torch.tensor([17] * 6 + [35] * 6, dtype=torch.int64)
    b6 = _make_batch(12, seed=55, fm8_ids=pids)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o6 = ars6(h, batch=b6)
    inact = [i for i in range(32) if i not in VERIFIED_6_TOOL_INDICES]
    assert float(o6["tool_weights"][:, inact].abs().max()) == 0.0
    assert float(o6["tool_signals_32"][:, inact].abs().max()) == 0.0
    assert not bool(o6["all_tools_abstained"].any())

    # Empty tool subset -> explicit abstention & 0 delta_alpha
    cfg0 = MassiveArsenal32Config(
        hidden_dim=32, market="US", top_k=2, tool_rank=12, active_tool_indices=()
    )
    ars0 = MassiveQuantToolArsenal32(cfg0).eval()
    with torch.no_grad():
        o0 = ars0(h, batch=b6)
    assert bool(o0["all_tools_abstained"].all())
    assert float(o0["delta_alpha"].abs().max()) == 0.0

    # Zero torch._dynamo graph breaks WITH fm8_partition_id active!
    ars_dyn = MassiveQuantToolArsenal32(
        MassiveArsenal32Config(hidden_dim=32, market="US", top_k=8, tool_rank=12)
    ).eval()
    explanation = torch._dynamo.explain(ars_dyn)(h, batch=b6)
    assert explanation.graph_break_count == 0, f"Dynamo breaks: {explanation.break_reasons}"


def test_f4_05_eval_causal_inertia_resettable_and_train_stats_frozen() -> None:
    """F5_apex_arsenal32 commits resettable causal inertia in eval() while freezing balance/GRPO stats."""
    torch.manual_seed(99)
    m_f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_arsenal32", market="CN", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    assert m_f5.arsenal32 is not None
    m_f5.eval()
    m_f5.reset_memory()
    bal0 = m_f5.arsenal32.router_balance_bias.clone()
    loto0 = m_f5.arsenal32.grpo_loto_prior_bias.clone()
    b1 = _make_batch(16, seed=901)
    b2 = _make_batch(16, seed=902)
    with torch.no_grad():
        o1 = m_f5(b1)
        o2 = m_f5(b2, state=o1["state"])
    assert float(m_f5.arsenal32.domain_logit_init_traces.max()) == 1.0
    # Train-only mutable stats MUST remain 0-ULP frozen during eval()!
    assert float((m_f5.arsenal32.router_balance_bias - bal0).abs().max()) == 0.0
    assert float((m_f5.arsenal32.grpo_loto_prior_bias - loto0).abs().max()) == 0.0
    # Reset reproduces exact 0-ULP rollout
    m_f5.reset_memory()
    assert float(m_f5.arsenal32.domain_logit_init_traces.abs().max()) == 0.0
    with torch.no_grad():
        o1_r = m_f5(b1)
        o2_r = m_f5(b2, state=o1_r["state"])
    assert float((o1["alpha"] - o1_r["alpha"]).abs().max()) == 0.0
    assert float((o2["alpha"] - o2_r["alpha"]).abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 4. CN-01, HOR-01 & DATA-02 Portable Paths
# ---------------------------------------------------------------------------


def test_cn_01_xshg_holiday_calendar_and_exact_integer_ns() -> None:
    """Eastmoney availability skips CN statutory holidays (Golden Week, Spring Festival) with 0 ns drift."""
    # National Day Golden Week 2023 (Sep 29 - Oct 6 closed -> opens Mon 2023-10-09)
    assert _next_xshg_session_iso("2023-09-28") == "2023-10-09"
    # Spring Festival 2023 (Jan 21 - Jan 27 closed -> opens Mon 2023-01-30)
    assert _next_xshg_session_iso("2023-01-20") == "2023-01-30"
    # Exact integer nanosecond seal boundary (zero float64 rounding drift)
    assert _iso_utc_to_ns("2024-01-01") == SEAL_CUTOFF_TS_NS
    assert _iso_utc_to_ns("2023-10-09", hour=1, minute=30) % 1_000_000_000 == 0

    df = pd.DataFrame(
        {
            "SECURITY_CODE": ["600519", "000001"],
            "NOTICE_DATE": ["2023-09-28", "2023-12-29"],
            "REPORT_DATE": ["2023-06-30", "2023-09-30"],
            "EX_DIVIDEND_DATE": ["2023-10-12", "2024-01-05"],
        }
    )
    clean_a, _rep = sanitize_eastmoney_dataframe(df, "dividends", mode="modeA_pre2024")
    # Row 0 available on 2023-10-09 01:30 UTC (after Golden Week); Row 1 sealed out (>= 2024-01-01)
    assert len(clean_a) == 1
    assert str(clean_a.loc[0, "avail_date"]) == "2023-10-09"
    assert int(clean_a.loc[0, "avail_ts_ns"]) == _iso_utc_to_ns("2023-10-09", hour=1, minute=30)


def test_hor_01_h_o2o_min_era_year_reconciled_and_o20_rejected_at_contract() -> None:
    """H_O2O min_era_year reconciled to 1992 across contracts & multiscale; O20 banned everywhere."""
    assert HORIZON_DEFINITIONS[HorizonId.H_O2O].min_era_year == 1992
    assert HORIZON_BAND_SPECS["H_O2O"].min_era_year_us == 1992
    assert resolve_horizon_id("H_O2O") == HorizonId.H_O2O
    for vocab in ("strict", "10_slot", "12_slot"):
        for typo in ("O20", "H_O20", "o20", "h_o20"):
            with pytest.raises(ValueError, match="H_O2O"):
                resolve_horizon_id(typo, vocabulary=vocab)  # type: ignore[arg-type]


def test_data_02_portable_paths_env_override_and_zero_fabrication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """paths.py resolves cleanly via env/home without hardcoded /home/gpic or directory fabrication."""
    assert "/home/gpic" not in str(resolve_state_root())
    assert "/home/gpic" not in str(resolve_sealed_dataset_root())

    monkeypatch.setenv("MARS_TITAN_STATE_DIR", str(tmp_path / "custom_state"))
    monkeypatch.setenv("MARS_TITAN_SEALED_ROOT", str(tmp_path / "custom_sealed"))
    assert resolve_state_root() == tmp_path / "custom_state"
    assert resolve_sealed_dataset_root() == tmp_path / "custom_sealed"
    # Never fabricates missing uncloned DGX stores!
    missing_sub = resolve_sublayer_root("uncloned_dgx_store_US")
    assert not missing_sub.exists()

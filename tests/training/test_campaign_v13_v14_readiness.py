"""V14 dataset/schema readiness tests for campaign_v13, mmarrs config, V12 scripts & autosize."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _write_v14_synthetic_root(
    root: Path,
    *,
    market: str = "US",
    base_phys: int = 253,
    csr_feat_shape: tuple[int, ...] = (34,),
    csr_mask_shape: tuple[int, ...] = (34,),
    dense_width: int = 50,
    include_unverified: bool = True,
) -> None:
    """Create a minimal V14-layout store + blocks directory tree."""
    mod_dir = root / "store" / market / "modern"
    mod_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.joinpath("manifest.json").write_text(
        json.dumps(
            {
                "sessions": [[10959, 0, 100], [10960, 100, 220], [10961, 220, 360]],
                "meta": {"splits_meta": {"dims": {"physics_dim": base_phys}}},
            }
        ),
        encoding="utf-8",
    )

    # 1. Verified CSR per-asset block
    b_csr = root / "blocks" / market / "quant34_v2"
    b_csr.mkdir(parents=True, exist_ok=True)
    b_csr.joinpath("manifest.json").write_text(
        json.dumps(
            {
                "storage_format": "csr",
                "per_asset": True,
                "join_mode": "physics_concat",
                "feat_shape": list(csr_feat_shape),
                "mask_shape": list(csr_mask_shape),
            }
        ),
        encoding="utf-8",
    )
    b_csr.joinpath("VERIFIED.json").write_text('{"ok": true}', encoding="utf-8")

    # 2. Verified dense session-level block (like crypto_context_v2 / macro_global_v14)
    b_dense = root / "blocks" / market / "crypto_context_v2"
    b_dense.mkdir(parents=True, exist_ok=True)
    b_dense.joinpath("manifest.json").write_text(
        json.dumps(
            {
                "per_asset": False,
                "join_mode": "physics_concat",
                "shape": [3, dense_width],
                "dtype_mask": "uint8",
            }
        ),
        encoding="utf-8",
    )
    np.save(b_dense / "mask.npy", np.ones((3, dense_width), dtype=np.uint8))
    b_dense.joinpath("VERIFIED.json").write_text('{"ok": true}', encoding="utf-8")

    # 3. Unverified block (no VERIFIED.json -> MUST be ignored!)
    if include_unverified:
        b_unv = root / "blocks" / market / "wip_unverified"
        b_unv.mkdir(parents=True, exist_ok=True)
        b_unv.joinpath("manifest.json").write_text(
            json.dumps(
                {
                    "per_asset": True,
                    "join_mode": "physics_concat",
                    "feat_shape": [99],
                    "mask_shape": [99],
                }
            ),
            encoding="utf-8",
        )


def test_market_shape_stats_and_kernel_decision_key_invalidation(tmp_path: Path) -> None:
    """`market_shape_stats` reads V14 `blocks/<market>` + `VERIFIED.json` and invalidates keys."""
    from mars_titan.training.campaign_v13.worker import (
        WorkerConfig,
        ensure_kernel_decision,
        load_kernel_decision,
        market_shape_stats,
        resolve_data_physics_signature,
    )

    data_root = tmp_path / "dataset_v14"
    _write_v14_synthetic_root(
        data_root,
        market="US",
        base_phys=253,
        csr_feat_shape=(34,),
        csr_mask_shape=(34,),
        dense_width=50,
    )
    _write_v14_synthetic_root(
        data_root,
        market="CRYPTO",
        base_phys=80,
        csr_feat_shape=(10, 16),
        csr_mask_shape=(10,),
        dense_width=20,
    )

    us_stats = market_shape_stats(data_root, "US")
    assert us_stats["physics_dim"] == 253 + 68 + 100  # 421 (unverified 198 ignored!)
    assert us_stats["n_max"] == 140

    cr_stats = market_shape_stats(data_root, "CRYPTO")
    assert cr_stats["physics_dim"] == 80 + 170 + 40  # 290

    max_dim, sig = resolve_data_physics_signature(data_root)
    assert max_dim == 421
    assert sig == "CRYPTO:290,US:421"

    cfg = WorkerConfig(
        campaign_id="v14_test",
        node="f1",
        hardware="rtx_pro_6000",
        data_root=str(data_root),
        out_root=str(tmp_path / "out"),
        session_id="s1",
        session_start=0.0,
        relay_hours=1.0,
    )
    dec = ensure_kernel_decision(
        cfg,
        [(140, 256)],
        runtime=(torch.device("cpu"), None, {}),
        on_gpu=True,
        contention=lambda **_kw: dict(
            exclusive=True, other_compute_processes=[], utilization_gpu_pct=0.0
        ),
        log=lambda _line: None,
    )
    assert dec is not None
    assert dec["key"]["physics_dim"] == 421
    assert dec["key"]["shape_signature"] == "CRYPTO:290,US:421"

    dec_path = tmp_path / "out" / "v14_test" / "f1" / "kernels" / "decision.json"
    cfg_with_dec = WorkerConfig(**{**cfg.to_dict(), "kernel_decision": str(dec_path)})
    loaded = load_kernel_decision(cfg_with_dec, torch.device("cpu"))
    assert loaded is not None

    # Now mutate a verified block width -> load_kernel_decision MUST reject stale table!
    b_csr = data_root / "blocks" / "US" / "quant34_v2" / "manifest.json"
    b_csr.write_text(
        json.dumps(
            {
                "storage_format": "csr",
                "per_asset": True,
                "join_mode": "physics_concat",
                "feat_shape": [74],
                "mask_shape": [74],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="physics_dim|shape_signature"):
        load_kernel_decision(cfg_with_dec, torch.device("cpu"))


def test_mmarrs_config_and_campaign_jobs_launcher_family_crypto_and_dsr(tmp_path: Path) -> None:
    """CRYPTO support in config/jobs/launcher/family without altering default 4-arm equity queue."""
    from mars_titan.models.mmarrs.config import VALID_MARKETS, MMARRSConfig
    from mars_titan.training.campaign_v13 import family as F
    from mars_titan.training.campaign_v13 import jobs as J
    from mars_titan.training.campaign_v13 import launcher as L
    from mars_titan.training.campaign_v13.queue import JobQueue

    assert "CRYPTO" in VALID_MARKETS
    cfg_cr = MMARRSConfig(market="CRYPTO")
    assert cfg_cr.market == "CRYPTO"
    with pytest.raises(ValueError):
        MMARRSConfig(market="US+CN")  # type: ignore[arg-type]

    # Default equity queue remains strictly CN + US (4 arms)
    eq_queue = J.build_node_queue("f1")
    assert {job.market for job in eq_queue} == {"CN", "US"}
    assert J.DEFAULT_ARM_DATASETS[J.ARM_CRYPTO] == "v14_crypto_24x7"

    # Explicit CRYPTO queue file parses and plans cleanly
    q_file = tmp_path / "crypto_queue.json"
    q_file.write_text(
        json.dumps(
            {
                "seed": 42,
                "extra_seeds": [],
                "models": [
                    {
                        "kind": "family",
                        "model_id": "F1_super_champ",
                        "markets": ["CRYPTO"],
                        "arms": ["crypto_24x7"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cr_queue = J.build_node_queue("f1", queue_file=q_file)
    assert len(cr_queue) == 1
    assert cr_queue[0].market == "CRYPTO"
    assert cr_queue[0].arm == "crypto_24x7"

    # Launcher CLI accepts CRYPTO + crypto_24x7
    ns = L.parse_args(
        [
            "--node",
            "f1",
            "--hardware",
            "dgx_gb10",
            "--campaign-id",
            "c_v14",
            "--data-root",
            str(tmp_path),
            "--out-root",
            str(tmp_path / "out"),
            "--relay-hours",
            "1.0",
            "--lr-ab-market",
            "CRYPTO",
            "--ablate-market",
            "CRYPTO",
            "--ablate-arm",
            "crypto_24x7",
            "--arm-dataset",
            "crypto_24x7=v14_crypto_24x7",
        ]
    )
    assert ns.lr_ab_market == "CRYPTO"
    assert ns.ablate_market == "CRYPTO"
    assert ns.ablate_arm == "crypto_24x7"
    knobs = L.build_knobs(ns, None)
    assert knobs["arm_datasets"]["crypto_24x7"] == "v14_crypto_24x7"

    # Family REGIMES + cumulative DSR trial counter
    assert F.REGIMES["CRYPTO"] == "CRYPTO_2017"
    queue = JobQueue(tmp_path / "q", session_id="s1")
    j1 = J.JobSpec(
        job_id="f1__F1__US__moderno__s42",
        node="f1",
        tier=0,
        order=0,
        kind="family",
        model_id="F1_super_champ",
        market="US",
        arm="moderno",
        seed=42,
    )
    j2 = J.JobSpec(
        job_id="f1__F2__US__moderno__s42",
        node="f1",
        tier=1,
        order=1,
        kind="family",
        model_id="F2_super_champ",
        market="US",
        arm="moderno",
        seed=42,
    )
    j_cn = J.JobSpec(
        job_id="f1__F1__CN__moderno__s42",
        node="f1",
        tier=0,
        order=2,
        kind="family",
        model_id="F1_super_champ",
        market="CN",
        arm="moderno",
        seed=42,
    )
    queue.sync([j1, j2, j_cn])
    queue.update(j1.job_id, status="done")
    queue.update(j2.job_id, status="running")
    receipts = tmp_path / "receipts.jsonl"
    receipts.write_text(
        json.dumps({"job_id": "f1__F0_prev__US__moderno__s42", "market": "US"}) + "\n",
        encoding="utf-8",
    )

    class _FakePaths:
        receipts_path = receipts

    class _FakeCtx:
        def __init__(self) -> None:
            self.queue = queue
            self.paths = _FakePaths()

    # US has j1 (done) + j2 (running) + F0_prev (receipt) = 3 unique US trials; CN is isolated!
    assert F._resolve_cumulative_n_trials(_FakeCtx(), j2) == 3  # type: ignore[arg-type]
    assert F._resolve_cumulative_n_trials(_FakeCtx(), j_cn) == 1  # type: ignore[arg-type]


def test_autosize_v14_preload_scaling_and_crypto_365_days() -> None:
    """`resolve_preload_gb` scales with V14 `phys_dim`/`n_assets`, and CRYPTO uses 365 d/yr."""
    import full_dataset_autosize_hpo_fp32 as az

    # Legacy behavior preserved when phys_dim is None
    assert az.resolve_preload_gb("US", "v10") == 23.0
    assert az.resolve_preload_gb("CN", "v10") == 5.3
    assert az.resolve_preload_gb("CRYPTO", "v10") == 2.2

    # V14 full dims (US 15300 assets x 2147 phys_dim, CN 5333 x 2147, CRYPTO 431 x 666)
    us_v14 = az.resolve_preload_gb("US", "v10", n_assets=15300, phys_dim=2147)
    cn_v14 = az.resolve_preload_gb("CN", "v10", n_assets=5333, phys_dim=2147)
    cr_v14 = az.resolve_preload_gb("CRYPTO", "v10", n_assets=431, phys_dim=666)
    assert us_v14 > 500.0
    assert cn_v14 > 200.0
    assert cr_v14 > 25.0

    # V14 US must select ZeroCopySessionStore rather than OOMing with eager preload
    budget = az.compute_autosize_vram_guard(
        hidden_dim=256,
        backbone_layers=4,
        tabm_k=16,
        num_experts=8,
        n_assets=15300,
        phys_dim=2147,
        market="US",
        dataset_version="v10",
        hardware_target="sm_120",
        usable_vram_gb=85.0,
    )
    assert budget["gpu_preload_sessions"] is False
    assert budget["session_streaming_backend"] == "ZeroCopySessionStore"

    # CRYPTO 2190 sessions == exact 6.0 years (365.0 days/yr, NOT 252.0!)
    dof = az.compute_effective_sample_size(
        market="CRYPTO",
        dataset_version="v10",
        modern_sessions=2190,
        century_pre_sessions=0,
        n_assets=431,
        phys_dim=666,
    )
    assert dof["modern_span_years"] == pytest.approx(6.0, abs=1e-6)


def test_v12_and_dgx10h_scripts_handle_crypto_regime_and_365_ppy() -> None:
    """Verify V12 scripts map CRYPTO -> CRYPTO_2017 and dgx10h preserves CRYPTO + 365 ppy."""
    for fname in (
        "run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py",
        "run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py",
        "run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py",
    ):
        src = (REPO_ROOT / "scripts" / fname).read_text(encoding="utf-8")
        assert '"CRYPTO_2017"' in src, f"{fname} missing CRYPTO_2017 regime mapping"

    dgx_src = (REPO_ROOT / "scripts" / "run_dgx_10h_full_dataset_large_models_fp32.py").read_text(
        encoding="utf-8"
    )
    assert '("CN", "US", "CRYPTO")' in dgx_src
    assert "periods_per_year=ppy" in dgx_src
    assert '365.0 if mkt == "CRYPTO" else 252.0' in dgx_src

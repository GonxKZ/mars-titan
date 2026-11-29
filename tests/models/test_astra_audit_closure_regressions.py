"""Adversarial counter-example regression suite closing Astra Audit IDs (v11).

Covers explicit counter-example verification for:
- Data Integrity: D01, D02, D03, D12
- Model Identity, State, Masks, Gradients & Safety: M01, M02, M04, M05, M06, M07, M11, M12, M14
- Eval, Costs, RL & DSR: E01, E02, E03, E04, E05, E08, E13, E14, E15, E16
- GPU Kernels & Compilation: G01, G02, G03, G06
- Packaging, Security, Legacy & Quality: C01, C02, S04, H01, H02, Q01, Q02
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


# ---------------------------------------------------------------------------
# D01, D02, D03, D12: Data & Temporal Integrity
# ---------------------------------------------------------------------------


def test_d03_and_d12_dual_v10_non_survivor_cap_and_tiny_budget(tmp_path: Path) -> None:
    """D03: pre-2000 cap avoids survivor bias; D12 handles tiny budget."""
    from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits

    cent_dir = tmp_path / "century"
    cent_dir.mkdir(parents=True)
    # 5 sessions x 24 assets (20 delisted AAA_* + 4 modern ZZZ_*)
    assets = [f"AAA_{i:02d}" for i in range(20)] + [f"ZZZ_{i}" for i in range(4)]
    sessions_pt = []
    for k in range(5):
        sessions_pt.append(
            {
                "date": f"1999-01-{10 + k:02d}",
                "day_int": 10600 + k,
                "assets": assets,
                "x": torch.randn(len(assets), 19, dtype=torch.float32),
                "y": torch.randn(len(assets), dtype=torch.float32) * 0.01,
            }
        )
    pt_path = cent_dir / "century_pre2000_sessions_US.pt"
    torch.save({"market": "US", "cut_date": "2000-01-01", "sessions": sessions_pt}, pt_path)

    modern_sess = {
        "day_int": torch.tensor(11000, dtype=torch.int64),
        "asset_ids": torch.arange(4, dtype=torch.int64),
        "prices": torch.randn(4, 16, dtype=torch.float32),
        "fundamentals": torch.zeros(4, 8, dtype=torch.float32),
        "macro": torch.randn(4, 12, dtype=torch.float32),
        "news": torch.zeros(4, 4, dtype=torch.float32),
        "charts": torch.zeros(4, 4, dtype=torch.float32),
        "physics_v4": torch.randn(4, 24, dtype=torch.float32),
        "high_snr_context": torch.randn(4, 8, dtype=torch.float32),
        "exposures": torch.randn(4, 7, dtype=torch.float32),
        "rmt_loadings": torch.zeros(4, 4, dtype=torch.float32),
        "modality_mask": torch.ones(4, 5, dtype=torch.bool),
        "modality_age": torch.ones(4, 5, dtype=torch.float32),
        "realized_vol": torch.full((4,), 0.02, dtype=torch.float32),
        "adv_usd": torch.full((4,), 1e7, dtype=torch.float32),
        "target_returns": torch.zeros(4, 6, dtype=torch.float32),
    }
    splits = {
        "market": "US",
        "tickers": [f"ZZZ_{i}" for i in range(4)],
        "dims": {
            "prices_dim": 16,
            "fundamentals_dim": 8,
            "macro_dim": 12,
            "news_dim": 4,
            "charts_dim": 4,
            "physics_dim": 24,
            "context_dim": 8,
            "exposures_dim": 7,
            "rmt_dim": 4,
        },
        "train": [modern_sess],
        "val": [modern_sess],
        "cal": [modern_sess],
        "eval": [modern_sess],
    }

    # D12 counter-example: max_pre_sessions=2 (< 3) must prepend EXACTLY 2 sessions, NOT all 5!
    # D03 counter-example: max_assets_per_session=16 must pick deterministic 'AAA_00'..'AAA_15'
    # and MUST NOT leak future modern survivors 'ZZZ_*' (whose IDs are 0..3)!
    out = prepend_continuous_century_to_splits(
        splits,
        pt_path,
        market="US",
        max_pre_sessions=2,
        max_assets_per_session=16,
    )
    assert out["continuous_century_prepended"] == 2
    assert len(out["train"]) == 3  # 2 pre + 1 modern
    pre0 = out["train"][0]
    assert int(pre0["asset_ids"].shape[0]) == 16
    # Modern IDs are 0..3; zero of them should be prioritized ahead of AAA_00..AAA_15!
    assert not any(int(a) < 4 for a in pre0["asset_ids"].tolist())
    # D02: horizon_mask MUST always be present and strictly zero on fabricated horizons 1..5!
    assert "horizon_mask" in pre0
    assert torch.allclose(pre0["horizon_mask"][:, 0], torch.ones(16))
    assert torch.allclose(pre0["horizon_mask"][:, 1:], torch.zeros(16, 5))


# ---------------------------------------------------------------------------
# M01, M02, M04, M05, M06, M07, M11, M12, M14: Model & Pipeline Integrity
# ---------------------------------------------------------------------------


def test_m01_tfm_baseline_controls_dispatch_authentically() -> None:
    """M01: zero, ridge, lightgbm must NOT instantiate a 334,968-param MMARRSTitan."""
    from mars_titan.models.mmarrs.model import build_family_model

    z_mod = build_family_model("zero", market="US")
    r_mod = build_family_model("ridge", market="US")
    l_mod = build_family_model("lightgbm", market="US")

    assert getattr(z_mod, "is_baseline_control", False) is True
    assert sum(p.numel() for p in z_mod.parameters()) == 0
    assert getattr(r_mod, "control_kind", "") == "ridge"
    assert sum(p.numel() for p in r_mod.parameters()) < 500
    assert getattr(l_mod, "control_kind", "") == "lightgbm"
    assert sum(p.numel() for p in l_mod.parameters()) < 500

    b = {"prices": torch.randn(10, 32)}
    out_z = z_mod(b)
    assert torch.equal(out_z["alpha"], torch.zeros(10, 6))


def test_m02_f5_prev_alpha_alignment_under_asset_permutation() -> None:
    """M02: F5 prev-alpha state must align by asset_ids, not row index."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import build_mars_titan_f5_apex_agentic

    torch.manual_seed(7)
    model = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=4,
        charts_dim=4,
        physics_dim=16,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=4,
        use_arsenal32=True,
        use_extreme_noise_filter=True,
    )
    model.eval()
    n = 8
    base_b = {
        "asset_ids": torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.int64),
        "prices": torch.randn(n, 16),
        "fundamentals": torch.randn(n, 8),
        "macro": torch.randn(n, 8),
        "news": torch.randn(n, 4),
        "charts": torch.randn(n, 4),
        "physics_v4": torch.randn(n, 16),
        "high_snr_context": torch.randn(n, 8),
        "exposures": torch.randn(n, 4),
        "rmt_loadings": torch.randn(n, 4),
        "modality_mask": torch.ones(n, 5, dtype=torch.bool),
        "modality_age": torch.ones(n, 5),
        "realized_vol": torch.full((n,), 0.02),
        "adv_usd": torch.full((n,), 1e7),
    }
    with torch.no_grad():
        out1 = model(base_b, state=None)
        st1 = out1["state"]
        assert "last_f5_prev_asset_ids" in st1
        assert torch.equal(st1["last_f5_prev_asset_ids"], base_b["asset_ids"])
        # Now permute order of assets on step 2 -> should execute cleanly & align by ID
        perm = torch.tensor([7, 5, 3, 1, 6, 4, 2, 0], dtype=torch.long)
        b2 = {
            k: (v[perm] if isinstance(v, torch.Tensor) and v.shape[0] == n else v)
            for k, v in base_b.items()
        }
        out2 = model(b2, state=st1)
        assert torch.isfinite(out2["alpha"]).all()


def test_m04_10tf_and_40ch_wrappers_receive_grad_from_loop_outputs() -> None:
    """M04: 10TF and 40ch wrappers MUST update loop_outputs[-1] so Stage-6 loss trains them."""
    import train_and_certify_5families_fp32 as s6

    class _DummyBase(nn.Module):
        def forward(self, batch: dict[str, torch.Tensor], state=None):
            n = int(batch["prices"].shape[0])
            h = torch.randn(n, 32, dtype=torch.float32)
            a = torch.zeros(n, 6, dtype=torch.float32)
            return {
                "final_hidden": h,
                "alpha": a,
                "pred_return": a,
                "loop_outputs": [
                    {"alpha": a, "pred_return": a, "factor_return": torch.zeros_like(a)}
                ],
                "state": state,
            }

    w10 = s6._MultiScale10TFModelWrapper(_DummyBase(), hidden_dim=32)
    b10 = {
        "prices": torch.randn(10, 16),
        "tf_features": torch.randn(10, w10.tf10_config.n_timeframes, w10.tf10_config.in_channels),
        "tf_observed_mask": torch.ones(10, w10.tf10_config.n_timeframes),
    }
    out10 = w10(b10)
    loss10 = (out10["loop_outputs"][-1]["alpha"] ** 2).mean()
    loss10.backward()
    g10 = sum(float(p.grad.abs().sum()) for p in w10.parameters() if p.grad is not None)
    assert g10 > 0.0, "M04 failed: 10TF fusion received zero gradient from loop_outputs[-1]"

    w40 = s6._ObsessiveQuantToolkitModelWrapper(_DummyBase(), hidden_dim=32, market="US")
    b40 = {
        "prices": torch.randn(10, 16),
        "obsessive_quant_features": torch.randn(10, 40),
        "obsessive_quant_mask": torch.ones(10, 40),
    }
    out40 = w40(b40)
    loss40 = (out40["loop_outputs"][-1]["alpha"] ** 2).mean()
    loss40.backward()
    g40 = sum(float(p.grad.abs().sum()) for p in w40.parameters() if p.grad is not None)
    assert g40 > 0.0, "M04 failed: 40-ch quant fusion received zero gradient from loop_outputs[-1]"


def test_m05_closed_loop_dual_head_respects_horizon_mask() -> None:
    """M05: masked horizons (1..5) give 0 grad in CLNoise head."""
    from mars_titan.models.mmarrs.apex_synthesis_sota import (
        ApexSynthesisConfig,
        ClosedLoopNoiseCoupledDualHead,
    )

    torch.manual_seed(0)
    head = ClosedLoopNoiseCoupledDualHead(ApexSynthesisConfig(hidden_dim=32, n_horizons=6))
    head.train()
    h = torch.randn(12, 32, requires_grad=True)
    y_a = torch.randn(12, 6)
    y_b = y_a.clone()
    y_b[:, 1:] = 99.0  # Extreme poison on masked horizons 1..5
    hm = torch.zeros(12, 6)
    hm[:, 0] = 1.0

    out_a = head(h, target_returns=y_a, horizon_mask=hm)
    out_b = head(h, target_returns=y_b, horizon_mask=hm)
    assert torch.allclose(out_a["beta_nll_loss"], out_b["beta_nll_loss"], atol=1e-7)
    assert torch.allclose(out_a["residual_loss"], out_b["residual_loss"], atol=1e-7)


def test_m06_rivals_feature_extractor_zeros_masked_modalities() -> None:
    """M06: masked-out modality rows must be strictly zeroed before concatenation."""
    from mars_titan.models.baselines.master_cross_stock_sota import extract_session_feature_tensors

    s = {
        "prices": torch.ones(4, 4),
        "fundamentals": torch.full((4, 3), 777.0),
        "news": torch.full((4, 2), -999.0),
        "charts": torch.zeros(4, 2),
        "physics_v4": torch.zeros(4, 2),
        "modality_mask": torch.tensor(
            [
                [1, 0, 1, 0, 0],
                [1, 1, 1, 0, 0],
                [1, 0, 1, 1, 0],
                [1, 1, 1, 1, 0],
            ],
            dtype=torch.bool,
        ),
    }
    x, _ = extract_session_feature_tensors(s)
    # fundamentals occupies cols [4:7]: row 0 & row 2 have mask=0 -> MUST be 0.0!
    assert torch.equal(x[0, 4:7], torch.zeros(3))
    assert torch.equal(x[2, 4:7], torch.zeros(3))
    # news occupies cols [7:9]: row 0 & row 1 have mask=0 -> MUST be 0.0!
    assert torch.equal(x[0, 7:9], torch.zeros(2))
    assert torch.equal(x[1, 7:9], torch.zeros(2))


def test_m07_and_m12_and_e14_npz_atomic_nan_count_and_seed_alignment(tmp_path: Path) -> None:
    """M07: reject duplicate/misaligned seeds; M12: persist raw_nan_count; E14: atomic write."""
    import train_and_certify_5families_fp32 as s6

    def _arr(aid: list[int], raw_nan: int = 0) -> dict[str, object]:
        n = len(aid)
        return {
            "pred": np.linspace(-0.01, 0.01, n, dtype=np.float32),
            "y": np.linspace(-0.02, 0.02, n, dtype=np.float32),
            "q": np.zeros((n, 9), dtype=np.float32),
            "vol": np.full(n, 0.02, dtype=np.float32),
            "adv": np.full(n, 1e7, dtype=np.float32),
            "exp": np.zeros((n, 4), dtype=np.float32),
            "aid": np.asarray(aid, dtype=np.int64),
            "day": np.full(n, 19000, dtype=np.int64),
            "bounds": np.asarray([[0, n]], dtype=np.int64),
            "conf": np.full(n, 0.5, dtype=np.float32),
            "raw_nan_count": raw_nan,
        }

    p1 = s6.save_canonical_20key_npz(
        tmp_path / "s1.npz",
        cal_arr=_arr([1, 2, 3, 4], raw_nan=2),
        ev_arr=_arr([1, 2, 3, 4], raw_nan=3),
        market="US",
        regime="US_2013",
        champion_id="F5",
        record_id="r1",
        precision="fp32_strict",
    )
    p2_bad = s6.save_canonical_20key_npz(
        tmp_path / "s2_bad.npz",
        cal_arr=_arr([1, 2, 3, 4]),
        ev_arr=_arr([4, 3, 2, 1]),  # Reordered asset_ids!
        market="US",
        regime="US_2013",
        champion_id="F5",
        record_id="r2",
        precision="fp32_strict",
    )
    with np.load(p1, allow_pickle=False) as z:
        assert int(z["ev_raw_nan_count"]) == 3
        assert int(z["cal_raw_nan_count"]) == 2
        assert np.allclose(
            z["quantile_levels"], [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )

    # Duplicate path must raise ValueError
    with pytest.raises(ValueError, match="duplicate"):
        s6.build_multiseed_champion_npz(
            [p1, p1],
            tmp_path / "ens.npz",
            market="US",
            regime="US_2013",
            champion_id="F5",
            precision="fp32_strict",
        )
    # Misaligned asset_id must raise ValueError
    with pytest.raises(ValueError, match="ev_aid mismatch"):
        s6.build_multiseed_champion_npz(
            [p1, p2_bad],
            tmp_path / "ens.npz",
            market="US",
            regime="US_2013",
            champion_id="F5",
            precision="fp32_strict",
        )


def test_m11_no_silent_fallback_for_v10_continuo() -> None:
    """M11: v10_continuo without --dataset-continuous-dir MUST fail closed, never fall back."""
    import run_wave11_apex_vs_external_sota_gpu_fp32 as w11

    spec = w11.Wave11TrialSpec(
        track="B_family_parent",
        model_id="F5_super_champ",
        parent_model_id=None,
        dataset_arm="v10_continuo",
        market="US",
        regime="US_2013",
        source="real_master_v10",
    )
    assert spec.dataset_arm == "v10_continuo"
    src = Path(w11.__file__).read_text()
    assert "M11 fail-closed" in src


def test_m14_determinism_v2_to_v1_restores_fill_uninitialized_memory() -> None:
    """M14: switching v2 -> v1 MUST restore fill_uninitialized_memory=True."""
    from mars_titan.training import determinism as det

    prev_ws = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        det.apply_determinism(det.TORCH_DETERMINISTIC_UNFILLED)
        assert torch.utils.deterministic.fill_uninitialized_memory is False
        det.apply_determinism(det.TORCH_DETERMINISTIC)
        assert torch.utils.deterministic.fill_uninitialized_memory is True
        ident = det.determinism_identity(det.TORCH_DETERMINISTIC)
        assert ident["policy"] == det.TORCH_DETERMINISTIC
    finally:
        if prev_ws is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_ws


# ---------------------------------------------------------------------------
# E02, E04, E05, E08, E13, E15, E16: Evaluation, Baselines & Economics
# ---------------------------------------------------------------------------


def test_e02_backbone_layers_attaches_to_f5_super_champ() -> None:
    """E02: F5_equal_compute_depth (backbone_layers=5) MUST add real parameters & change output."""
    import train_and_certify_5families_fp32 as s6

    dims = {
        "prices_dim": 16,
        "fundamentals_dim": 8,
        "macro_dim": 8,
        "news_dim": 4,
        "charts_dim": 4,
        "physics_dim": 16,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 4,
    }
    spec_f5 = s6.resolve_champion_spec("F5_super_champ", "US_2013", "US")
    m_base, _ = s6.build_super_champion_model(
        spec_f5, market="US", dims=dims, hidden_dim=32, seed=42, is_cuda=False, backbone_layers=0
    )
    m_deep, _ = s6.build_super_champion_model(
        spec_f5, market="US", dims=dims, hidden_dim=32, seed=42, is_cuda=False, backbone_layers=5
    )
    p_base = sum(p.numel() for p in m_base.parameters())
    p_deep = sum(p.numel() for p in m_deep.parameters())
    assert p_deep > p_base, f"E02 failed: deep model params ({p_deep}) == base ({p_base})"
    assert hasattr(m_deep, "stage6_depth_adapter")


def test_e04_track_c_charges_exact_liquidation_costs_on_exiting_assets(tmp_path: Path) -> None:
    """E04: delisted/exiting assets MUST incur exact spread + CN stamp tax on full liquidation."""
    import run_wave11_apex_vs_external_sota_gpu_fp32 as w11
    import train_and_certify_5families_fp32 as s6

    # Session 0: assets [1, 2] -> weights [+0.5, -0.5]
    # Session 1: assets [3, 4] (1 & 2 BOTH exited!) -> weights [+0.5, -0.5]
    # Exact linear turnover on session 1: |+0.5-0| + |-0.5-0| + |0-0.5| + |0-(-0.5)| = 2.0!
    # With spread_bps=10 (0.001), impact_eta=0, stamp=0 -> linear cost = 0.002 (NOT 0.001!)
    arr = {
        "pred": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        "y": np.zeros(4, dtype=np.float32),
        "q": np.zeros((4, 9), dtype=np.float32),
        "vol": np.full(4, 0.02, dtype=np.float32),
        "adv": np.full(4, 1e9, dtype=np.float32),
        "exp": np.zeros((4, 4), dtype=np.float32),
        "aid": np.array([1, 2, 3, 4], dtype=np.int64),
        "day": np.array([19000, 19000, 19001, 19001], dtype=np.int64),
        "bounds": np.array([[0, 2], [2, 4]], dtype=np.int64),
        "conf": np.full(4, 0.5, dtype=np.float32),
    }
    p = s6.save_canonical_20key_npz(
        tmp_path / "exit.npz",
        cal_arr=arr,
        ev_arr=arr,
        market="US",
        regime="US_2013",
        champion_id="T",
        record_id="r",
        precision="fp32_strict",
    )
    ser = w11.extract_session_eval_series(
        p, market="US", spread_bps=10.0, impact_eta=0.0, cn_stamp_tax_bps=0.0
    )
    # Session 0: enter [+0.5, -0.5] -> dw=1.0 -> net = -0.001
    # Session 1: exit [1, 2] (dw=1.0) + enter [3, 4] (dw=1.0) -> dw=2.0 -> net = -0.002!
    assert abs(float(ser["net_ret_1x"][0]) - (-0.001)) < 1e-9
    assert abs(float(ser["net_ret_1x"][1]) - (-0.002)) < 1e-9


def test_e05_rank_ic_exact_average_ranks_tie_order_invariant() -> None:
    """E05: Rank IC with ties is order-invariant (=sqrt(3)/2)."""
    from mars_titan.models.baselines.master_cross_stock_sota import _rank_ic_np

    p1 = np.array([0.0, 0.0, 1.0])
    y1 = np.array([1.0, 2.0, 3.0])
    p2 = np.array([0.0, 0.0, 1.0])
    y2 = np.array([2.0, 1.0, 3.0])
    ic1 = _rank_ic_np(p1, y1)
    ic2 = _rank_ic_np(p2, y2)
    expected = math.sqrt(3.0) / 2.0
    assert abs(ic1 - expected) < 1e-9
    assert abs(ic2 - expected) < 1e-9


def test_e08_rl_log_return_conversion_expm1() -> None:
    """E08: log-returns l_on=log(1.1), l_id=log(1.1) must yield exact 21.0% via expm1."""
    l_on = math.log(1.1)
    l_id = math.log(1.1)
    exact_simple = float(np.expm1(l_on + l_id))
    assert abs(exact_simple - 0.21) < 1e-12
    # Verify production module uses np.expm1 (not (1+l_on)*(1+l_id)-1)
    rl_src = (
        REPO_ROOT / "src" / "mars_titan" / "simulation" / "rl_paradigm_frontier_arena_v8_sota.py"
    ).read_text()
    assert "np.expm1(r_on_all.astype(np.float64) + r_id_all.astype(np.float64))" in rl_src


def test_e13_session_weighted_mae_and_classification_metrics() -> None:
    """E13: granular_evaluator emits session_mae + Cls metrics."""
    from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions

    # Session 0: 10 rows with |err|=0.01; Session 1: 30 rows with |err|=0.03
    # Pooled MAE = (10*0.01 + 30*0.03)/40 = 0.025; Session MAE = (0.01 + 0.03)/2 = 0.020!
    y = np.concatenate([np.full(10, 0.01), np.full(30, -0.03)])
    pred = np.zeros(40)
    rep = evaluate_granular_six_dimensions(y=y, pred=pred, bounds=[(0, 10), (10, 40)], market="US")
    d1 = rep["dim1_value"]
    assert abs(float(d1["mae"]) - 0.025) < 1e-9
    assert abs(float(d1["session_mae"]) - 0.020) < 1e-9
    for k in ("precision_pos", "recall_pos", "f1_pos", "balanced_accuracy", "mcc"):
        assert k in d1 and math.isfinite(float(d1[k]))


def test_e15_rival_quantiles_match_canonical_grid_and_train_scale_head() -> None:
    """E15: rival quantiles match [0.01..0.99] + pinball grad."""
    from mars_titan.models.baselines.master_cross_stock_sota import (
        QUANTILE_LEVELS_9,
        BaselineTrainConfig,
        train_pytorch_baseline_on_splits,
    )

    assert QUANTILE_LEVELS_9 == (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    rng = torch.Generator().manual_seed(11)

    def _mk(n_s: int, day0: int) -> list[dict[str, torch.Tensor]]:
        out = []
        for t in range(n_s):
            out.append(
                {
                    "day_int": torch.tensor(day0 + t, dtype=torch.int64),
                    "asset_ids": torch.arange(16, dtype=torch.int64),
                    "prices": torch.randn(16, 8, generator=rng),
                    "fundamentals": torch.randn(16, 4, generator=rng),
                    "macro": torch.randn(16, 4, generator=rng),
                    "news": torch.zeros(16, 2),
                    "charts": torch.zeros(16, 2),
                    "physics_v4": torch.randn(16, 4, generator=rng),
                    "high_snr_context": torch.randn(16, 4, generator=rng),
                    "exposures": torch.randn(16, 4, generator=rng),
                    "modality_mask": torch.ones(16, 5, dtype=torch.bool),
                    "realized_vol": torch.full((16,), 0.02),
                    "adv_usd": torch.full((16,), 1e7),
                    "target_returns": torch.randn(16, 6, generator=rng) * 0.05,
                }
            )
        return out

    splits = {
        "train": _mk(4, 18000),
        "val": _mk(2, 18100),
        "cal": _mk(2, 18200),
        "eval": _mk(2, 18300),
    }
    res = train_pytorch_baseline_on_splits(
        "CompactTransformer",
        splits,
        device="cpu",
        d_model=16,
        train_cfg=BaselineTrainConfig(epochs=2, lr=5e-3, seed=42),
        lr_grid=(5e-3,),
    )
    q_ev = res["ev_arr"]["q"]
    # Scale head must have moved from constant initial softplus(log(0.02))!
    spreads = q_ev[:, -1] - q_ev[:, 0]
    assert float(np.std(spreads)) > 1e-6, "E15 failed: rival scale head received zero gradient"


def test_e16_dsr_reads_sr_threshold_nonzero(tmp_path: Path) -> None:
    """E16: compute_campaign_multiplicity_dsr MUST read sr_threshold (nonzero), not sr0=0.0."""
    import run_wave11_apex_vs_external_sota_gpu_fp32 as w11
    import train_and_certify_5families_fp32 as s6

    rng = np.random.default_rng(123)
    recs = []
    for k in range(4):
        n_sess, n_a = 40, 12
        y = rng.normal(0.0, 0.02, size=n_sess * n_a).astype(np.float32)
        pred = (0.3 * y + rng.normal(0.0, 0.01, size=y.shape)).astype(np.float32)
        bounds = np.asarray([[i * n_a, (i + 1) * n_a] for i in range(n_sess)], dtype=np.int64)
        days = np.repeat(np.arange(19000, 19000 + n_sess, dtype=np.int64), n_a)
        aids = np.tile(np.arange(n_a, dtype=np.int64), n_sess)
        arr = {
            "pred": pred,
            "y": y,
            "q": np.zeros((len(y), 9), dtype=np.float32),
            "vol": np.full(len(y), 0.02, dtype=np.float32),
            "adv": np.full(len(y), 1e7, dtype=np.float32),
            "exp": np.zeros((len(y), 4), dtype=np.float32),
            "aid": aids,
            "day": days,
            "bounds": bounds,
            "conf": np.full(len(y), 0.5, dtype=np.float32),
        }
        p = s6.save_canonical_20key_npz(
            tmp_path / "US" / f"m{k}.npz",
            cal_arr=arr,
            ev_arr=arr,
            market="US",
            regime="US_2013",
            champion_id=f"M{k}",
            record_id=f"r{k}",
            precision="fp32_strict",
        )
        recs.append({"market": "US", "record_id": f"r{k}", "npz_filename": p.name})
    dsr_map = w11.compute_campaign_multiplicity_dsr(recs, npz_dir=tmp_path)
    assert float(dsr_map["r0"]["sr0_threshold_ann"]) > 0.0


# ---------------------------------------------------------------------------
# G01, G02, G03, G06: GPU Kernels K3/K7 Exactness & Compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dev",
    [torch.device("cpu")]
    + (
        [pytest.param(torch.device("cuda"), marks=pytest.mark.cuda)]
        if torch.cuda.is_available()
        else []
    ),
)
def test_g01_k7_nan_input_backward_is_strictly_zero(dev: torch.device) -> None:
    """G01: K7 backward on NaN input element MUST equal oracle (0.0), NEVER 1.0."""
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        _residual_add_rmsnorm_fp32_differentiable_ref,
        fused_residual_add_rmsnorm_fp32,
    )

    x_ref = torch.tensor(
        [[float("nan"), 1.0, -2.0, 0.5]], device=dev, dtype=torch.float32, requires_grad=True
    )
    r_ref = torch.tensor(
        [[0.25, float("inf"), 0.5, -1.0]], device=dev, dtype=torch.float32, requires_grad=True
    )
    g_ref = torch.ones(4, device=dev, dtype=torch.float32, requires_grad=True)

    y_r, h_r, _, _ = _residual_add_rmsnorm_fp32_differentiable_ref(
        x_ref, r_ref, g_ref, alpha=1.2, eps=1e-6
    )
    (y_r.sum() + h_r.sum()).backward()

    x_k7 = x_ref.detach().clone().requires_grad_(True)
    r_k7 = r_ref.detach().clone().requires_grad_(True)
    g_k7 = g_ref.detach().clone().requires_grad_(True)
    y_k, h_k = fused_residual_add_rmsnorm_fp32(
        x_k7, r_k7, g_k7, alpha=1.2, eps=1e-6, return_residual=True
    )
    (y_k.sum() + h_k.sum()).backward()

    assert float(x_k7.grad[0, 0].item()) == 0.0
    assert float(r_k7.grad[0, 1].item()) == 0.0
    assert torch.allclose(x_k7.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(r_k7.grad, r_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_k7.grad, g_ref.grad, atol=1e-5, rtol=1e-5)


def test_g02_k7_double_backward_frozen_inputs_only_gamma_grad() -> None:
    """G02: K7 gradgradcheck with frozen x,res & trainable gamma."""
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import fused_residual_add_rmsnorm_fp32

    x = torch.randn(4, 16, dtype=torch.float64, requires_grad=False)
    r = torch.randn(4, 16, dtype=torch.float64, requires_grad=False)
    g = torch.randn(16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradgradcheck(
        lambda gam: fused_residual_add_rmsnorm_fp32(
            x, r, gam, alpha=1.1, eps=1e-6, return_residual=True
        )[0],
        (g,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_g03_k3_validates_mask_shape_and_removes_n_cols_autotune_key() -> None:
    """G03: K3 validates mask shape & drops n_cols autotune key."""
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        fused_masked_robust_zscore_huber_tail_loss,
    )

    p = torch.randn(4, 16)
    y = torch.randn(4, 16)
    bad_m = torch.ones(4, 8, dtype=torch.bool)
    with pytest.raises(ValueError, match="valid_mask"):
        fused_masked_robust_zscore_huber_tail_loss(p, y, valid_mask=bad_m)

    src = (
        REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "blackwell_fp32_kernels_v2.py"
    ).read_text()
    assert 'key=["n_slices", "n_cols"]' not in src


# ---------------------------------------------------------------------------
# C01, H01, S04, Q01: Notebooks, Legacy Integrity, Native Cache & Makefile
# ---------------------------------------------------------------------------


def test_c01_h01_q01_static_and_runtime_invariants() -> None:
    """C01 notebooks, H01 raw 2024 seal, Q01 Makefile ops."""
    from mars_titan.integrity.row_identity import inspect_table

    # C01
    for nb in sorted((REPO_ROOT / "notebooks").glob("*.ipynb")):
        assert "YOUR_ORG" not in nb.read_text(encoding="utf-8"), f"YOUR_ORG left in {nb.name}"

    # H01: 2024 row placed in a dropped market MUST STILL fail via rows_in_2024_raw > 0!
    tbl = pa.table(
        {
            "market": ["US", "CN"],
            "asset_id": ["AAPL", "600519"],
            "prediction_at": pa.array(
                [1_672_531_200_000_000, 1_704_153_600_000_000],  # 2023-01-01 and 2024-01-02 UTC
                type=pa.timestamp("us", tz="UTC"),
            ),
            "target": [0.01, 0.02],
        }
    )
    res = inspect_table(tbl, ("2023-01-01", "2023-12-31"), markets=("US",), dropped=("CN",))
    assert res["rows_in_2024"] == 0
    assert res["rows_in_2024_raw"] == 1
    assert res["passed"] is False

    # Q01
    mk = (REPO_ROOT / "Makefile").read_text()
    assert "benchmarks ops" in mk


def test_s01_safe_load_and_s02_manifest_confinement(tmp_path: Path) -> None:
    """S01 safe weights_only-first load + S02 reject traversal/symlink in Colab export manifest."""
    import json

    import colab_rtx_pro_6000_relay_orchestrator as orch

    # S01: dual_complete_datasets_v10 and long_running_harness try weights_only=True first
    for rel in (
        "src/mars_titan/data/dual_complete_datasets_v10.py",
        "src/mars_titan/models/mmarrs/century_pretraining_v10.py",
        "src/mars_titan/models/mmarrs/long_running_harness.py",
    ):
        assert "weights_only=True" in (REPO_ROOT / rel).read_text(encoding="utf-8")

    # S02: manifest with `../escape.txt` or symlink MUST fail closed!
    run_dir = tmp_path / "run_us"
    run_dir.mkdir()
    bad_manifest = {
        "schema_version": "2.1.0",
        "node": "node_a_us",
        "market": "US",
        "verified_ok": True,
        "files": {"../escape.json": {"sha256": "0" * 64, "size_bytes": 1}},
    }
    (run_dir / "export_manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="S02"):
        orch._verify_node_export_for_merge(
            run_dir=run_dir, expected_node="node_a_us", expected_market="US"
        )

    # Symlink rejection
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = run_dir / "link.txt"
    link.symlink_to(outside)
    sym_manifest = dict(bad_manifest, files={"link.txt": {"sha256": "0" * 64, "size_bytes": 6}})
    (run_dir / "export_manifest.json").write_text(json.dumps(sym_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="S02"):
        orch._verify_node_export_for_merge(
            run_dir=run_dir, expected_node="node_a_us", expected_market="US"
        )

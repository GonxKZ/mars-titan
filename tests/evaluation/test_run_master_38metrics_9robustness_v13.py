"""Regression tests for V13 Master 38+ Metrics & 9-Robustness-Protocol Runner (P0-3)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import run_master_38metrics_9robustness_v13_fp32 as v13_runner
import torch
from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet

from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import SEALED_HOLDOUT_EPOCH_DAY
from mars_titan.models.baselines.master_cross_stock_sota import QUANTILE_LEVELS_9


def _write_synthetic_v13_npz(
    path: Path,
    *,
    seed: int,
    signal_strength: float = 0.25,
    include_prob_up: bool = False,
    n_cal_sess: int = 32,
    n_ev_sess: int = 32,
    n_assets: int = 30,
    base_day: int = 19100,
) -> None:
    rng = np.random.default_rng(seed)
    z_q = np.array([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])

    def _split(n_s: int, day0: int) -> dict[str, np.ndarray]:
        n = n_s * n_assets
        y = rng.normal(0.0005, 0.02, size=n).astype(np.float32)
        if signal_strength == 0.0:
            pred = np.zeros(n, dtype=np.float32)
        else:
            pred = (signal_strength * y + rng.normal(0.0, 0.015, size=n)).astype(np.float32)
        vol = np.full(n, 0.02, dtype=np.float32)
        q = (pred[:, None] + vol[:, None] * z_q[None, :]).astype(np.float32)
        out: dict[str, np.ndarray] = {
            "pred": pred,
            "y": y,
            "q": q,
            "vol": vol,
            "adv": np.full(n, 5e7, dtype=np.float32),
            "exp": rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float32),
            "aid": np.tile(np.arange(n_assets, dtype=np.int64), n_s),
            "day": np.repeat(np.arange(day0, day0 + n_s, dtype=np.int64), n_assets),
            "bounds": np.array(
                [[i * n_assets, (i + 1) * n_assets] for i in range(n_s)], dtype=np.int64
            ),
        }
        if include_prob_up:
            out["prob_up"] = (1.0 / (1.0 + np.exp(-np.clip(pred / 0.01, -8.0, 8.0)))).astype(
                np.float32
            )
        return out

    # Use a shared deterministic RNG for `y`, `exp`, `aid`, `day` across models via base_day
    cal = _split(n_cal_sess, base_day)
    ev = _split(n_ev_sess, base_day + n_cal_sess + 2)

    # Make `y`, `vol`, `adv`, `exp` identical across models for the same panel (fixed seed 999)
    rng_panel = np.random.default_rng(base_day)
    for split, n_s in ((cal, n_cal_sess), (ev, n_ev_sess)):
        n = n_s * n_assets
        y_p = rng_panel.normal(0.0005, 0.02, size=n).astype(np.float32)
        split["y"] = y_p
        split["exp"] = rng_panel.normal(0.0, 1.0, size=(n, 4)).astype(np.float32)
        if signal_strength == 0.0:
            split["pred"] = np.zeros(n, dtype=np.float32)
        else:
            split["pred"] = (signal_strength * y_p + rng.normal(0.0, 0.015, size=n)).astype(
                np.float32
            )
        split["q"] = (split["pred"][:, None] + split["vol"][:, None] * z_q[None, :]).astype(
            np.float32
        )
        if include_prob_up:
            split["prob_up"] = (
                1.0 / (1.0 + np.exp(-np.clip(split["pred"] / 0.01, -8.0, 8.0)))
            ).astype(np.float32)

    payload = {f"cal_{k}": v for k, v in cal.items()}
    payload.update({f"ev_{k}": v for k, v in ev.items()})
    payload["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), **payload)


def test_p0_3_v13_discovery_seal_and_end_to_end_38metrics_9protocols(tmp_path: Path) -> None:
    camp = tmp_path / "campaign_v13"
    rivals = tmp_path / "rivals_v13" / "runs" / "npz"
    out_dir = tmp_path / "audit_out"

    # Build CN moderno: F1, 3-seed V12_6, V12_7, __NO_intraday_10tf ablation, + posttrain (ignored)
    f1_fname = (
        "f1__F1_apex_synthesis__CN__moderno__s42__"
        "CN_2013__F1_apex_synthesis__fp32_strict__D512_s42_abc.npz"
    )
    cn_f1 = camp / "runs" / "v13-test" / "f1" / "npz" / "CN" / f1_fname
    cn_f1_post = cn_f1.with_name(cn_f1.stem + "__posttrain_aligned.npz")
    cn_f1_noblk = (
        camp
        / "runs"
        / "v13-test"
        / "f1"
        / "npz"
        / "CN"
        / "f1__F1_apex_synthesis__NO_intraday_10tf__CN__moderno__s42__CN_2013__D512_s42_def.npz"
    )
    _write_synthetic_v13_npz(cn_f1, seed=10, signal_strength=0.45, base_day=19100)
    _write_synthetic_v13_npz(cn_f1_post, seed=10, signal_strength=0.45, base_day=19100)
    _write_synthetic_v13_npz(cn_f1_noblk, seed=11, signal_strength=0.35, base_day=19100)

    for s_idx, sd in enumerate((42, 101, 7)):
        p_v126 = (
            camp
            / "ensayo_v126_cn"
            / "f3"
            / "npz"
            / "CN"
            / f"v12_6__DUALPATH_ORTHO_SYMP__CN__moderno__s{sd}.npz"
        )
        _write_synthetic_v13_npz(
            p_v126, seed=20 + s_idx, signal_strength=0.50, include_prob_up=True, base_day=19100
        )

    p_v127 = (
        camp
        / "dgx_v12_7_base"
        / "npz"
        / "CN"
        / "v12_7__DFL_SHARPE_PARETO_APEX__CN__v13_moderno_2000__s42.npz"
    )
    _write_synthetic_v13_npz(
        p_v127, seed=30, signal_strength=0.55, include_prob_up=True, base_day=19100
    )

    # External rivals on CN moderno (including Kronos temporal disclosure + Zero control)
    _write_synthetic_v13_npz(
        rivals / "CN" / "RIVAL__MASTER_Official__v13_moderno_2000__s42.npz",
        seed=40,
        signal_strength=0.20,
        base_day=19100,
    )
    _write_synthetic_v13_npz(
        rivals / "CN" / "RIVAL__Kronos_ZeroShot__v13_moderno_2000__s42.npz",
        seed=41,
        signal_strength=0.15,
        base_day=19100,
    )
    _write_synthetic_v13_npz(
        rivals / "CN" / "RIVAL__Zero__v13_moderno_2000__s42.npz",
        seed=42,
        signal_strength=0.0,
        base_day=19100,
    )

    # Also US continuo cell to test Protocol 3 Cross-Market / Multi-Arm
    _write_synthetic_v13_npz(
        camp
        / "runs"
        / "v13-test"
        / "f3"
        / "npz"
        / "US"
        / "v12_7__DFL_SHARPE_PARETO_APEX__US__v13_continuo_1926__s42.npz",
        seed=50,
        signal_strength=0.48,
        include_prob_up=True,
        base_day=19200,
    )
    _write_synthetic_v13_npz(
        rivals / "US" / "RIVAL__Ridge__v13_continuo_1926__s42.npz",
        seed=51,
        signal_strength=0.15,
        base_day=19200,
    )

    # 1. Verify discovery ignores `__posttrain_aligned.npz`, parses ablation & Kronos disclosure
    disc = v13_runner.discover_v13_npzs(campaign_dirs=[camp], rivals_root=rivals)
    cn_mod = disc[("CN", "moderno")]
    assert (
        len(cn_mod["ours"]) == 6
    )  # F1, F1__NO_intraday_10tf, 3x V12_6, V12_7 (posttrain excluded!)
    assert len(cn_mod["rivals"]) == 3
    assert any(r.ablated_block == "intraday_10tf" for r in cn_mod["ours"])
    kronos_run = next(r for r in cn_mod["rivals"] if r.base_model_id == "Kronos_ZeroShot")
    assert kronos_run.temporal_disclosure is not None

    # 2. Verify fail-closed < 2024 seal check on BOTH cal and ev
    leaky = tmp_path / "leaky.npz"
    _write_synthetic_v13_npz(leaky, seed=99, base_day=SEALED_HOLDOUT_EPOCH_DAY - 10)
    with pytest.raises(ValueError, match="SEALED 2024"):
        v13_runner.load_and_verify_sealed_npz(leaky)

    # 3. Run full CLI end-to-end (workers=1 for deterministic fast unit test)
    rc = v13_runner.main(
        [
            "--campaign-root",
            str(camp),
            "--rivals-root",
            str(rivals),
            "--out-dir",
            str(out_dir),
            "--markets",
            "CN,US",
            "--arms",
            "moderno,continuo",
            "--workers",
            "1",
        ]
    )
    assert rc == 0

    gz_p = out_dir / "master_38metrics_9robustness_v13_fp32.json.gz"
    summary_p = out_dir / "summary_report_v13.json"
    md_p = out_dir / "summary_table_v13.md"
    assert gz_p.is_file() and summary_p.is_file() and md_p.is_file()

    with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)

    assert payload["strict_fp32"] is True
    assert payload["sealed_holdout_verified_lt_2024"] is True
    assert set(payload["protocol_3_cross_market_generalization"].keys()) == {
        "CN__moderno",
        "US__continuo",
    }

    cn_res = payload["market_arms"]["CN__moderno"]
    assert cn_res["total_nan_count"] == 0
    assert cn_res["total_quantile_crossings"] == 0
    assert len(cn_res["alignment_manifest"]["skipped"]) == 0
    assert "MARS_TITAN_GRAND_V13_ENSEMBLE" in {m["model_id"] for m in cn_res["our_models"]}

    # Scoreboard includes ALL 44 metrics including VaR05 backtesting
    sb_clean = cn_res["dominance_scoreboard_clean_pre2024"]
    assert sb_clean["total_metrics_compared"] >= 44
    for vk in ("var05_rate", "var05_kupiec_p", "var05_christoffersen_p"):
        assert vk in sb_clean["per_metric"]

    # Protocol 7 (Ablations: architectural + --ablate-blocks; s42 must beat s101 as primary seed!)
    p7 = cn_res["protocol_7_ablation_testing"]
    assert p7["n_feature_block_ablations"] == 1
    assert p7["feature_block_ablations"][0]["ablated_block"] == "intraday_10tf"
    assert "delta_rank_ic" in p7["feature_block_ablations"][0]["delta_ablated_minus_baseline"]
    v126_arch = p7["architectural_variations"]["V12_6"]
    assert v126_arch["baseline_model_id"] == "V12_6_DUALPATH_ORTHO_SYMP__s42"
    assert [v["model_id"] for v in v126_arch["variants"]] == ["V12_6_DUALPATH_ORTHO_SYMP__s42"]

    # Strict `cal < min_ev_day` manifest verification for BOTH ours and rivals
    for m_entry in cn_res["alignment_manifest"]["aligned"]:
        assert int(m_entry["max_cal_day"]) < 19100 + 32 + 2

    # Protocol 8 (3-seed stability on V12_6)
    p8 = cn_res["protocol_8_seed_stability"]
    assert "V12_6_DUALPATH_ORTHO_SYMP" in p8
    assert p8["V12_6_DUALPATH_ORTHO_SYMP"]["n_seeds"] == 3


def test_p0_3_real_input_x_perturbation_and_checkpoint_loading(tmp_path: Path) -> None:
    """Protocol 9b: input-X Gaussian noise + feature dropout via checkpoint forward inference."""
    torch.manual_seed(42)
    d_in, d_macro = 24, 6
    model = MarsTitanV12ParetoApexNet(d_in=d_in, d_macro=d_macro, d_model=32, d_ff=64, n_layers=2)
    ckpt = tmp_path / "v12_7__DFL_SHARPE_PARETO_APEX__CN__v13_moderno_2000__s42.best.pt"
    torch.save(model.state_dict(), ckpt)

    reloaded, info = v13_runner.load_v13_model_from_checkpoint(ckpt, device=torch.device("cpu"))
    assert info["arch"] == "MarsTitanV12ParetoApexNet"
    assert info["d_in"] == d_in
    assert info["d_macro"] == d_macro

    # Build strict pre-2024 synthetic sessions
    rng = np.random.default_rng(123)
    sessions = []
    for s in range(10):
        n_a = 24
        x_t = torch.from_numpy(rng.normal(0.0, 1.0, size=(n_a, d_in)).astype(np.float32))
        mac_t = torch.from_numpy(rng.normal(0.0, 1.0, size=(n_a, d_macro)).astype(np.float32))
        y_t = torch.from_numpy(rng.normal(0.0, 0.02, size=(n_a, 1)).astype(np.float32))
        sessions.append(
            {
                "day_int": torch.tensor(19500 + s, dtype=torch.int64),
                "x": x_t,
                "macro": mac_t,
                "target_returns": y_t,
                "realized_vol": torch.full((n_a,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((n_a,), 5e7, dtype=torch.float32),
                "asset_ids": torch.arange(n_a, dtype=torch.int64),
            }
        )

    res = v13_runner.run_real_input_x_perturbation(
        reloaded,
        sessions,
        market="CN",
        device=torch.device("cpu"),
        noise_sigmas=(0.01, 0.10, 0.50),
        dropout_rates=(0.05, 0.30),
        seed=2026,
    )
    assert res["strict_fp32"] is True
    assert res["clean_baseline"]["nan_count"] == 0
    pert = res["perturbations"]
    assert set(pert.keys()) == {
        "input_x_gauss_1pct",
        "input_x_gauss_10pct",
        "input_x_gauss_50pct",
        "input_x_feature_dropout_5pct",
        "input_x_feature_dropout_30pct",
    }
    for v in pert.values():
        assert v["nan_count"] == 0
    # Stronger input-X noise and higher feature dropout genuinely degrade prediction correlation!
    assert (
        pert["input_x_gauss_1pct"]["pred_corr_vs_clean"]
        > pert["input_x_gauss_50pct"]["pred_corr_vs_clean"]
    )
    assert (
        pert["input_x_feature_dropout_5pct"]["pred_corr_vs_clean"]
        > pert["input_x_feature_dropout_30pct"]["pred_corr_vs_clean"]
    )

    # Fail-closed < 2024 seal check inside Protocol 9b (both >=2024 and missing day_int!)
    bad_sess = [
        dict(sessions[0], day_int=torch.tensor(SEALED_HOLDOUT_EPOCH_DAY, dtype=torch.int64))
    ]
    with pytest.raises(ValueError, match="SEALED 2024"):
        v13_runner.run_real_input_x_perturbation(
            reloaded, bad_sess, market="CN", device=torch.device("cpu")
        )
    missing_day_sess = [{k: v for k, v in sessions[0].items() if k != "day_int"}]
    with pytest.raises(ValueError, match="missing 'day_int'"):
        v13_runner.run_real_input_x_perturbation(
            reloaded, missing_day_sess, market="CN", device=torch.device("cpu")
        )
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False

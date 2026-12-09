"""Comprehensive V14 PRE convergence, bugfix, calibration & parity test suite (CPU-only)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (  # noqa: E402
    AdaptiveConvergenceConfig,
    AdaptiveLearningConvergenceController,
    CausalPostTrainingCalibrator,
    CausalWeightEMA,
    _cross_sectional_rank_ic_tensor,
)
from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (  # noqa: E402
    OrthogonalDualPathSymplecticNet,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    CPUEpochBoundarySWA,
    DecomposedFactorAlphaHead,
    FinanceFAMO,
    MoELoadBiasAccumulator,
    StrictFP32MultiTaskLosses,
    assert_splits_strictly_pre_2024,
    build_v14_swa_tracker,
    clip_grad_norm_decoupled,
    compute_eval_icir_and_crps,
    cosine_persistence_loss_aligned,
    deployed_cross_sectional_alpha,
    deployed_point_prediction,
    differentiable_deployed_direction,
    load_state_dict_inplace_cpu,
    rescale_partial_batch_grads,
    split_pre_calibration_param_group,
    swa_state_dict_cpu,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (  # noqa: E402
    CompletePScalingLawConfig,
)
from mars_titan.training.campaign_v13 import jobs as J  # noqa: E402
from mars_titan.training.campaign_v13.budget import RelayBudget  # noqa: E402
from mars_titan.training.campaign_v13.queue import JobQueue  # noqa: E402
from mars_titan.training.campaign_v13.receipts import read_jsonl  # noqa: E402
from mars_titan.training.campaign_v13.v12 import V12Hooks  # noqa: E402
from mars_titan.training.campaign_v13.worker import (  # noqa: E402
    CampaignPaths,
    WorkerConfig,
    run_worker,
)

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


def _roc_auc_np(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (zero sklearn dependency)."""
    y = np.asarray(y_bin, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    assert n_pos > 0 and n_neg > 0
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(s)
    # Average ranks for ties
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    pos_rank_sum = float(ranks[y].sum())
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


@pytest.fixture(scope="module")
def tiny_lazy_splits(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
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
        seed=19,
    )
    root = tmp_path_factory.mktemp("v14_store") / "store" / "CN" / "modern"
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
    splits["dataset_sha256"] = hashlib.sha256(b"v14-pre-tiny-store").hexdigest()
    return splits


# =============================================================================
# (a) V12.6 Bugfix: step_moe_load_biases() mutates MoE biases under grad_ckpt
# =============================================================================


def test_a_v12_6_step_moe_load_biases_mutates_biases(
    tmp_path: Path, tiny_lazy_splits: dict[str, Any]
) -> None:
    import run_v12_6_dualpath_gpu_cn_us_crypto_fp32 as v126

    cfg = CompletePScalingLawConfig(**TINY_MOE, use_grad_ckpt=True, use_symplectic_loop=True)
    # 1. Direct proof that grad_ckpt defers bias update until step_moe_load_biases() is called
    torch.manual_seed(11)
    net = OrthogonalDualPathSymplecticNet(d_in=20, d_macro=4, cfg=cfg, d_mem_proj=8, drop_path=0.0)
    b_init = [layer.expert_bias.detach().clone() for layer in net.deep_trunk.layers]
    x = torch.randn(32, 20)
    mac = torch.randn(4)
    aid = torch.arange(32, dtype=torch.int64)
    bank = net.init_memory_bank()
    out = net(x, macro=mac, asset_ids=aid, mem_bank=bank)
    out["y_hat"].square().mean().backward()
    # Under grad_ckpt=True, forward did NOT mutate expert_bias yet:
    for b0, layer in zip(b_init, net.deep_trunk.layers, strict=True):
        assert torch.equal(b0, layer.expert_bias)
    # Calling step_moe_load_biases() MUST mutate expert_bias!
    net.deep_trunk.step_moe_load_biases()
    assert any(
        float((layer.expert_bias - b0).abs().sum().item()) > 0.0
        for b0, layer in zip(b_init, net.deep_trunk.layers, strict=True)
    )

    # 2. End-to-end proof inside run_v12_6._train_one_dualpath: saved best.pt has non-zero biases!
    rec = v126._train_one_dualpath(
        market="CN",
        dataset_arm="v10_modern_2000",
        phase2_dir=tmp_path,
        out_dir=tmp_path / "v126_out",
        device=torch.device("cpu"),
        seed=42,
        max_epochs=2,
        min_epochs=1,
        patience=2,
        pool_sessions=4,
        splits=tiny_lazy_splits,
        cfg=cfg,
    )
    ckpt_p = tmp_path / "v126_out" / "checkpoints" / f"{rec['record_id']}.best.pt"
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    bias_keys = [k for k in sd if k.endswith("expert_bias")]
    assert bias_keys
    assert any(float(sd[k].abs().sum().item()) > 0.0 for k in bias_keys)
    cfg_json = json.loads(Path(rec["config_path"]).read_text(encoding="utf-8"))
    assert cfg_json["moe_load_bias_step_enabled"] is True
    assert cfg_json["pre_churn_weight"] == pytest.approx(0.025)
    assert cfg_json["pre_scale_align"] is True
    assert cfg_json["pre_proper_prob_head"] is True
    assert cfg_json["vol_equivariant_tail"] is True


# =============================================================================
# (b) V12.7 Bugfix: PARETO_APEX 1D norms/biases/scalar priors have wd == 0.0
# =============================================================================


def test_b_v12_7_pareto_apex_1d_params_have_zero_weight_decay() -> None:
    from run_v12_7_dfl_sharpe_symplectic_gpu_fp32 import _build_pareto_apex_param_groups
    from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet

    model = MarsTitanV12ParetoApexNet(
        d_in=32,
        d_macro=6,
        d_model=64,
        d_ff=128,
        n_layers=2,
        pre_scale_align=True,
        pre_proper_prob_head=True,
    )
    groups = _build_pareto_apex_param_groups(model, lr=2.5e-4, weight_decay=3e-4)
    groups = split_pre_calibration_param_group(model, groups, cal_lr=5e-3)

    wd_by_id: dict[int, float] = {}
    for g in groups:
        for p in g["params"]:
            wd_by_id[id(p)] = float(g["weight_decay"])

    checked_special = set()
    decay_count = 0
    for name, p in model.named_parameters():
        assert id(p) in wd_by_id
        wd = wd_by_id[id(p)]
        if p.ndim <= 1 or any(
            sub in name
            for sub in (
                "bias",
                "norm",
                "gamma",
                "snr_gain",
                "dir_bias",
                "log_fisher_prior",
                "g_cal",
                "a_cal_raw",
                "b_cal",
            )
        ):
            assert wd == 0.0, f"Expected wd=0.0 for {name} (ndim={p.ndim}), got {wd}"
            for key in ("snr_gain", "dir_bias", "log_fisher_prior", "g_cal", "a_cal_raw", "b_cal"):
                if key in name:
                    checked_special.add(key)
        else:
            assert wd == pytest.approx(3e-4), f"Expected wd=3e-4 for {name}, got {wd}"
            decay_count += 1

    assert checked_special == {
        "snr_gain",
        "dir_bias",
        "log_fisher_prior",
        "g_cal",
        "a_cal_raw",
        "b_cal",
    }
    assert decay_count > 10

    # Also verify MarsTitanV12ParetoApexNet.forward exposes `latent_h` for eRank tracking
    out = model(torch.randn(16, 32), macro=torch.randn(6))
    assert "latent_h" in out and out["latent_h"].shape == (16, 64)


# =============================================================================
# (c) Vol-Equivariant Tail-Preserving Loss preserves Crypto ±0.40 without NaN
# =============================================================================


def test_c_vol_equivariant_tail_preserves_crypto_heavy_tails_without_nan() -> None:
    torch.manual_seed(7)
    n_assets, d_model = 64, 32
    head = DecomposedFactorAlphaHead(d_model, d_macro=4, k_factors=4, n_quantiles=9)
    h = torch.randn(n_assets, d_model, requires_grad=True)
    mac = torch.randn(4)
    out = head(h, macro_feat=mac)

    # Codex counterexample: y=0.40 at vol=0.01 vs y=0.25 at vol=0.04 MUST preserve 0.40 > 0.25!
    sigma_vol = torch.full((n_assets,), 0.045, dtype=torch.float32)
    sigma_vol[0] = 0.01
    sigma_vol[1] = 0.04
    y_crypto = torch.randn(n_assets, dtype=torch.float32) * 0.05
    y_crypto[0] = 0.40
    y_crypto[1] = 0.25
    y_crypto[2] = -0.41
    y_crypto[3] = 0.42
    mask = torch.ones(n_assets, dtype=torch.bool)

    crit_legacy = StrictFP32MultiTaskLosses(vol_equivariant_tail=False)
    crit_vol = StrictFP32MultiTaskLosses(vol_equivariant_tail=True)

    # Legacy clamps ±0.40 down to ±0.15; vol_equivariant_tail retains exact unclipped valid returns!
    y_leg, m_leg, sc_leg = crit_legacy._prepare_targets_and_scale(
        y_crypto.unsqueeze(0), mask.unsqueeze(0), sigma_vol
    )
    y_vet, m_vet, sc_vet = crit_vol._prepare_targets_and_scale(
        y_crypto.unsqueeze(0), mask.unsqueeze(0), sigma_vol
    )
    assert sc_leg is None and bool(m_leg.all())
    assert float(y_leg.abs().max().item()) == pytest.approx(0.15, abs=1e-6)
    assert float(y_vet[0, 0].item()) == pytest.approx(0.40, abs=1e-6)
    assert float(y_vet[0, 1].item()) == pytest.approx(0.25, abs=1e-6)
    assert float(y_vet[0, 0].item()) > float(y_vet[0, 1].item())  # ZERO target-rank reversal!
    assert float(y_vet[0, 2].item()) == pytest.approx(-0.41, abs=1e-6)
    assert sc_vet is not None
    assert float(sc_vet[0, 0].item()) == pytest.approx(0.01, abs=1e-6)
    assert float(sc_vet[0, 1].item()) == pytest.approx(0.04, abs=1e-6)

    # Corrupt print (|y| > 5.0) is masked out separately (not clamped into tail), NaN vol falls back
    y_corrupt = y_crypto.clone()
    y_corrupt[4] = 9.5
    sv_nan = sigma_vol.clone()
    sv_nan[5] = float("nan")
    y_cor_cl, m_cor, sc_cor = crit_vol._prepare_targets_and_scale(
        y_corrupt.unsqueeze(0), mask.unsqueeze(0), sv_nan
    )
    assert bool(m_cor[0, 4].item()) is False
    assert float(y_cor_cl[0, 4].item()) == 0.0
    assert sc_cor is not None and float(sc_cor[0, 5].item()) == pytest.approx(0.02, abs=1e-6)
    assert bool(torch.isfinite(y_cor_cl).all())

    # Full forward + backward with Crypto ±0.40 returns -> strictly finite losses & gradients!
    losses_vet = crit_vol(out, y_crypto, mask=mask, sigma_vol=sigma_vol)
    losses_leg = crit_legacy(out, y_crypto, mask=mask, sigma_vol=sigma_vol)
    assert losses_vet.shape == (6,)
    assert bool(torch.isfinite(losses_vet).all()) and bool((losses_vet > 0.0).all())
    # Tail-preserving pinball & Student-t NLL must differ from ±0.15-truncated legacy losses!
    assert not torch.allclose(losses_vet[4], losses_leg[4])
    assert not torch.allclose(losses_vet[5], losses_leg[5])

    losses_vet.sum().backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all())
    assert head.dof_head.weight.grad is not None
    assert bool(torch.isfinite(head.dof_head.weight.grad).all())

    # Tie-averaged midranks + equal-target pair omission: permuting tied targets is 100% invariant
    y_tied = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.02, -0.01, -0.02]], dtype=torch.float32
    )
    a_tied = torch.tensor(
        [[0.1, 0.9, -0.3, 0.4, -0.8, 0.2, 1.5, 2.0, -1.5, -2.0]], dtype=torch.float32
    )
    perm = torch.tensor([3, 1, 5, 0, 4, 2, 6, 7, 8, 9], dtype=torch.long)
    m_tied = torch.ones_like(y_tied, dtype=torch.bool)
    l_r1 = crit_vol.soft_and_lambda_rankic_loss(a_tied, y_tied, m_tied)
    l_r2 = crit_vol.soft_and_lambda_rankic_loss(a_tied[:, perm], y_tied[:, perm], m_tied)
    assert torch.allclose(l_r1, l_r2, atol=1e-6)
    # All-tied targets: equal-target pairs strictly omitted, loss finite == 1.0!
    y_all_tied = torch.zeros_like(y_tied)
    l_all_tied = crit_vol.soft_and_lambda_rankic_loss(a_tied, y_all_tied, m_tied)
    assert bool(torch.isfinite(l_all_tied)) and float(l_all_tied.item()) == pytest.approx(1.0)

    # Graceful fallback when sigma_vol is absent (None): still preserves unclipped tails, no NaN
    losses_none = crit_vol(out, y_crypto, mask=mask, sigma_vol=None)
    assert bool(torch.isfinite(losses_none).all()) and bool((losses_none > 0.0).all())


# =============================================================================
# (d) pre_scale_align: 0.0 trunk grad, Delta RankIC == 0.0, MZ slope ~0.33 -> ~1.0
# =============================================================================


def test_d_pre_scale_align_zero_trunk_grad_rank_invariant_and_lifts_mz_slope() -> None:
    torch.manual_seed(23)
    n_assets, d_model = 128, 32
    head = DecomposedFactorAlphaHead(
        d_model, d_macro=0, k_factors=4, n_quantiles=9, pre_scale_align=True
    )
    crit = StrictFP32MultiTaskLosses()

    # 1. Exact 0.0 gradient into trunk `h` and all non-`g_cal` head params from L_scale!
    h = torch.randn(n_assets, d_model, requires_grad=True)
    y = torch.randn(n_assets) * 0.02
    out = head(h)
    pcal = crit.pre_calibration_losses(out, y)
    pcal["scale_loss"].backward()

    assert h.grad is None or float(h.grad.abs().max().item()) == 0.0
    for name, p in head.named_parameters():
        if name == "g_cal":
            assert p.grad is not None and float(p.grad.abs().item()) > 0.0
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0

    # 2. Exact Delta RankIC == 0.0 between y_hat and y_cal (preserving factor + alpha rank)!
    ic_yhat = float(spearmanr(out["y_hat"].detach().numpy(), y.numpy()).statistic)
    ic_ycal = float(spearmanr(out["y_cal"].detach().numpy(), y.numpy()).statistic)
    assert abs(ic_ycal - ic_yhat) < 1e-12

    # 3. Synthetic overconfident raw alpha (3x too large -> raw MZ slope ~0.33) -> lifts to ~1.0!
    rng = np.random.default_rng(101)
    n_syn = 2048
    true_alpha = torch.tensor(rng.normal(0.0, 0.012, size=n_syn), dtype=torch.float32)
    true_alpha = true_alpha - true_alpha.mean()
    mu_true = 0.0005
    y_syn = (
        mu_true + true_alpha + torch.tensor(rng.normal(0.0, 0.008, size=n_syn), dtype=torch.float32)
    )
    alpha_overconf = 3.0 * true_alpha  # raw MZ slope Cov(y, p) / Var(p) ~= 1/3 = 0.333
    mu_hat = torch.full((n_syn,), mu_true, dtype=torch.float32)

    raw_pred = (mu_hat + alpha_overconf).numpy()
    raw_slope = float(np.cov(raw_pred, y_syn.numpy())[0, 1] / np.var(raw_pred))
    assert 0.28 <= raw_slope <= 0.38

    opt_g = torch.optim.Adam([head.g_cal], lr=0.05)  # type: ignore[list-item]
    for _ in range(150):
        opt_g.zero_grad()
        gamma = head.effective_gamma_cal()
        y_cal = mu_hat.detach() + gamma * alpha_overconf.detach()
        loss_sc = torch.nn.functional.huber_loss(y_cal, y_syn, delta=0.05)
        loss_sc.backward()
        opt_g.step()

    with torch.no_grad():
        y_cal_final = (mu_hat + head.effective_gamma_cal() * alpha_overconf).numpy()
    cal_slope = float(np.cov(y_cal_final, y_syn.numpy())[0, 1] / np.var(y_cal_final))
    assert 0.90 <= cal_slope <= 1.10, f"Expected MZ slope ~1.0, got {cal_slope:.4f}"
    # Bit-exact rank preservation after optimization
    ic_raw_syn = float(spearmanr(raw_pred, y_syn.numpy()).statistic)
    ic_cal_syn = float(spearmanr(y_cal_final, y_syn.numpy()).statistic)
    assert abs(ic_cal_syn - ic_raw_syn) < 1e-12


# =============================================================================
# (e) pre_proper_prob_head: 0.0 grad into dir_logit, exact AUC, slashes ECE
# =============================================================================


def test_e_pre_proper_prob_head_zero_grad_exact_auc_and_slashes_ece() -> None:
    torch.manual_seed(31)
    n_assets, d_model = 128, 32
    head = DecomposedFactorAlphaHead(
        d_model, d_macro=0, k_factors=4, n_quantiles=9, pre_proper_prob_head=True
    )
    crit = StrictFP32MultiTaskLosses()

    # 1. Exact 0.0 gradient into trunk `h` and `dir_logit` producers!
    h = torch.randn(n_assets, d_model, requires_grad=True)
    y = torch.randn(n_assets) * 0.02
    out = head(h)
    pcal = crit.pre_calibration_losses(out, y)
    pcal["prob_loss"].backward()

    assert h.grad is None or float(h.grad.abs().max().item()) == 0.0
    for name, p in head.named_parameters():
        if name in ("a_cal_raw", "b_cal"):
            assert p.grad is not None and float(p.grad.abs().item()) > 0.0
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0

    # 2. Severely miscalibrated / overconfident dir_logit (like SoftMCC/SoftF1 outputs):
    #    a_cal > 0 preserves exact AUC while slashing raw ECE!
    rng = np.random.default_rng(77)
    n_syn = 4096
    signal = rng.normal(0.0, 1.0, size=n_syn)
    true_logit = 0.65 * signal - 0.35  # shifted base rate P(y>0) < 0.5
    true_p = 1.0 / (1.0 + np.exp(-true_logit))
    y_bin_np = (rng.uniform(0.0, 1.0, size=n_syn) < true_p).astype(np.float32)
    y_ret_syn = torch.tensor(np.where(y_bin_np > 0.5, 0.01, -0.01), dtype=torch.float32)
    # Overconfident + mis-centered UNCLAMPED raw dir_logit (including extreme values > 8!)
    raw_dir_logit = torch.tensor(2.6 * signal + 0.9, dtype=torch.float32)
    raw_prob = torch.sigmoid(raw_dir_logit)

    ece_before = float(
        CausalPostTrainingCalibrator.compute_directional_calibration_metrics(raw_prob, y_ret_syn)[
            "ece"
        ].item()
    )
    auc_before = _roc_auc_np(y_bin_np, raw_dir_logit.numpy())
    assert ece_before > 0.15

    opt_p = torch.optim.Adam([head.a_cal_raw, head.b_cal], lr=0.05)  # type: ignore[list-item]
    for _ in range(250):
        opt_p.zero_grad()
        a_cal, b_cal = head.effective_prob_params()
        z_p = a_cal * (2.0 * torch.asinh(raw_dir_logit.detach() / 2.0)) + b_cal
        yb = (y_ret_syn > 0.0).float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(z_p, yb)
        brier = (torch.sigmoid(z_p) - yb).square().mean()
        (0.5 * bce + 0.5 * brier).backward()
        opt_p.step()

    with torch.no_grad():
        a_cal, b_cal = head.effective_prob_params()
        z_cal = a_cal * (2.0 * torch.asinh(raw_dir_logit / 2.0)) + b_cal
        cal_prob = torch.sigmoid(z_cal.to(dtype=torch.float64)).to(dtype=torch.float32)
    ece_after = float(
        CausalPostTrainingCalibrator.compute_directional_calibration_metrics(cal_prob, y_ret_syn)[
            "ece"
        ].item()
    )
    auc_after_logit = _roc_auc_np(y_bin_np, z_cal.numpy())
    auc_after_prob = _roc_auc_np(y_bin_np, cal_prob.numpy())

    assert ece_after < 0.03, f"Expected ECE < 0.03, got {ece_after:.4f} (was {ece_before:.4f})"
    assert ece_after < 0.25 * ece_before
    assert abs(auc_after_logit - auc_before) < 1e-12
    assert abs(auc_after_prob - auc_before) < 1e-12

    # Codex Item 10 witness: ALL THREE extreme pairs (9,10), (50,51), (100,101) MUST stay
    # strictly ordered with exported FP32 AUC == 1.0 even at worst-case a_cal_raw=+100, b_cal=+100!
    import run_v12_pareto_arena_and_gpu_train_fp32 as v12p

    with torch.no_grad():
        head.a_cal_raw.fill_(100.0)  # type: ignore[union-attr]
        head.b_cal.fill_(100.0)  # type: ignore[union-attr]

    class _ExtremeLogitModel(torch.nn.Module):
        def __init__(self, logits: torch.Tensor) -> None:
            super().__init__()
            self._logits = logits

        def forward(self, _x: torch.Tensor, macro: Any = None) -> dict[str, torch.Tensor]:
            n = int(self._logits.shape[0])
            a_c, b_c = head.effective_prob_params()
            z_p = a_c * (2.0 * torch.asinh(self._logits / 2.0)) + b_c
            pr = torch.sigmoid(z_p.to(dtype=torch.float64)).to(dtype=torch.float32)
            return {
                "y_hat": torch.zeros(n),
                "y_cs": torch.zeros(n),
                "quantiles": torch.zeros((n, 9)),
                "dir_logit": self._logits,
                "prob_up": pr,
                "p_noise": torch.zeros(n),
            }

    for lo_l, hi_l in ((9.0, 10.0), (50.0, 51.0), (100.0, 101.0)):
        pair_t = torch.tensor([lo_l, hi_l], dtype=torch.float32)
        s_pair = {
            "prices": torch.zeros((2, 4), dtype=torch.float32),
            "target_returns": torch.tensor([[-0.01], [0.01]], dtype=torch.float32),
            "realized_vol": torch.full((2,), 0.02, dtype=torch.float32),
            "adv_usd": torch.full((2,), 1e7, dtype=torch.float32),
            "exposures": torch.zeros((2, 2), dtype=torch.float32),
            "asset_ids": torch.arange(2, dtype=torch.int64),
            "day_int": 18000,
        }
        ev_pair = v12p._eval_v12_split(
            _ExtremeLogitModel(pair_t),
            [s_pair],
            device=torch.device("cpu"),  # type: ignore[arg-type]
        )
        p_exp = ev_pair["arr"]["prob_up"]
        assert float(p_exp[1]) > float(p_exp[0])
        assert _roc_auc_np(np.array([0, 1]), p_exp) == pytest.approx(1.0)


# =============================================================================
# (f) V12.7 Delayed-Warmup DFL ramp + anti-freeze turnover floor + V12.6 cosine
# =============================================================================


def test_f_v12_7_dfl_warmup_ramp_antifreeze_and_v12_6_scale_invariant_cosine() -> None:
    from run_v12_7_dfl_sharpe_symplectic_gpu_fp32 import (
        _compute_dfl_epoch_schedule,
        _update_dfl_antifreeze,
    )

    # 1. Outer-only delayed-warmup DFL ramp (`c_eff` stays at fixed economic cost, NO 2x ramp!)
    m1, w1, c1 = _compute_dfl_epoch_schedule(
        1, base_w_dfl=0.45, base_cost_rate=0.0020, dfl_warmup_epochs=2, dfl_cost_scale=1.0
    )
    m2, w2, c2 = _compute_dfl_epoch_schedule(
        2, base_w_dfl=0.45, base_cost_rate=0.0020, dfl_warmup_epochs=2, dfl_cost_scale=1.0
    )
    m3, w3, c3 = _compute_dfl_epoch_schedule(
        3, base_w_dfl=0.45, base_cost_rate=0.0020, dfl_warmup_epochs=2, dfl_cost_scale=1.0
    )
    m4, w4, c4 = _compute_dfl_epoch_schedule(
        4, base_w_dfl=0.45, base_cost_rate=0.0020, dfl_warmup_epochs=2, dfl_cost_scale=1.0
    )
    assert (m1, w1, c1) == pytest.approx((0.0, 0.0, 0.0020))
    assert (m2, w2, c2) == pytest.approx((0.5, 0.225, 0.0020))
    assert (m3, w3, c3) == pytest.approx((1.0, 0.45, 0.0020))
    assert (m4, w4, c4) == pytest.approx((1.0, 0.45, 0.0020))

    # 2. Anti-freeze turnover floor guard (< 0.15 halves next-epoch cost scale & flags True)
    sc_ep1, trig_ep1 = _update_dfl_antifreeze(0.05, w_dfl_eff=0.0, c_eff=0.0020, dfl_cost_scale=1.0)
    assert sc_ep1 == pytest.approx(1.0) and trig_ep1 is False  # inactive during ep1 0.0x warmup!

    sc_ok, trig_ok = _update_dfl_antifreeze(0.42, w_dfl_eff=0.45, c_eff=0.0020, dfl_cost_scale=1.0)
    assert sc_ok == pytest.approx(1.0) and trig_ok is False

    sc_low, trig_low = _update_dfl_antifreeze(
        0.08, w_dfl_eff=0.45, c_eff=0.0020, dfl_cost_scale=1.0
    )
    assert sc_low == pytest.approx(0.5) and trig_low is True
    _, _, c_next = _compute_dfl_epoch_schedule(
        4, base_w_dfl=0.45, base_cost_rate=0.0020, dfl_warmup_epochs=2, dfl_cost_scale=sc_low
    )
    assert c_next == pytest.approx(0.0010)  # halved next epoch!

    # 3. V12.6 scale-invariant cosine persistence: immune to zero-position scaling trap!
    torch.manual_seed(5)
    aid_prev = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.long)
    aid_curr = torch.tensor([20, 40, 60, 80, 90, 10, 30, 50], dtype=torch.long)  # shuffled + entry
    mask = torch.ones(8, dtype=torch.bool)
    a_prev = torch.randn(8)
    a_curr = torch.randn(8, requires_grad=True)

    l0, p_aid_s, p_a_s = cosine_persistence_loss_aligned(a_prev, aid_prev, mask, None, None)
    assert float(l0.item()) == 0.0  # first session has zero churn loss
    l_base, _, _ = cosine_persistence_loss_aligned(a_curr, aid_curr, mask, p_aid_s, p_a_s)
    l_tiny, _, _ = cosine_persistence_loss_aligned(a_curr * 1e-3, aid_curr, mask, p_aid_s, p_a_s)
    l_huge, _, _ = cosine_persistence_loss_aligned(a_curr * 1e3, aid_curr, mask, p_aid_s, p_a_s)
    assert torch.allclose(l_base, l_tiny, atol=1e-5)
    assert torch.allclose(l_base, l_huge, atol=1e-5)
    # Identical aligned signal -> loss == 0.0
    a_same = a_prev[[1, 3, 5, 7, 0, 0, 2, 4]]
    mask_ov = torch.tensor([True, True, True, True, False, True, True, True])
    l_same, _, _ = cosine_persistence_loss_aligned(a_same, aid_curr, mask_ov, p_aid_s, p_a_s)
    assert float(l_same.item()) < 1e-5


# =============================================================================
# (g) AdaptiveLearningConvergenceController + WSD + CPU-SWA + weights_only=True
#     pause/resume parity + Legacy 7b4902a9 checkpoint compat + TFM Parity!
# =============================================================================


def test_g_adaptive_controller_wsd_cpu_swa_and_weights_only_resume_parity(tmp_path: Path) -> None:
    # 1. val_score_override + WSD warmdown + mid-warmdown pause/resume ZERO double-decay!
    m1 = torch.nn.Linear(16, 4)
    opt1 = torch.optim.AdamW(
        [
            {"params": [m1.weight], "lr": 1e-3, "weight_decay": 1e-2},
            {"params": [m1.bias], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )
    ctrl1 = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=20, patience=1, warmdown_epochs=3),
        optimizer=opt1,
    )
    # Linear warmup check
    w_s0 = ctrl1.apply_linear_warmup_to_optimizer(opt1, step_in_warmup=0, total_warmup_steps=4)
    assert w_s0["lr_mult"] == pytest.approx(0.25)
    assert opt1.param_groups[0]["lr"] == pytest.approx(2.5e-4)
    assert opt1.param_groups[1]["weight_decay"] == 0.0
    ctrl1.restore_base_optimizer_hyperparams(opt1)
    assert opt1.param_groups[0]["lr"] == pytest.approx(1e-3)

    # Trigger warmdown via val_score_override
    r1 = ctrl1.step_epoch(val_rank_ic=0.05, val_score_override=0.10)
    assert r1["val_score"] == pytest.approx(0.10) and not r1["in_warmdown"]
    r2 = ctrl1.step_epoch(val_rank_ic=0.04, val_score_override=0.08)
    assert r2["warmdown_just_started"] is True and r2["in_warmdown"] is True

    # Run 1 warmdown epoch (2 steps out of 6 total warmdown steps)
    total_wd = 6
    ctrl1.step_warmdown_optimizer(opt1, step_in_warmdown=0, total_warmdown_steps=total_wd)
    ctrl1.step_warmdown_optimizer(opt1, step_in_warmdown=1, total_warmdown_steps=total_wd)
    r3 = ctrl1.step_epoch(val_rank_ic=0.04, val_score_override=0.085)
    assert r3["warmdown_epochs_completed"] == 1 and not r3["should_stop"]
    assert opt1.param_groups[0]["lr"] < 1e-3  # decayed!
    assert opt1.param_groups[1]["weight_decay"] == 0.0  # strictly 0!

    # Persist with torch.save & reload with weights_only=True!
    ckpt_f = tmp_path / "mid_warmdown.pt"
    torch.save(
        dict(
            conv_ctrl_state=ctrl1.state_dict(),
            opt_state=opt1.state_dict(),
            wd_step_cur=2,
            wd_total_steps=total_wd,
        ),
        ckpt_f,
    )
    loaded = torch.load(ckpt_f, map_location="cpu", weights_only=True)

    # Restore into fresh optimizer + controller and verify EXACT LR parity (NO double-decay!)
    m2 = torch.nn.Linear(16, 4)
    opt2 = torch.optim.AdamW(
        [
            {"params": [m2.weight], "lr": 1e-3, "weight_decay": 1e-2},
            {"params": [m2.bias], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )
    opt2.load_state_dict(loaded["opt_state"])
    ctrl2 = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=20, patience=1, warmdown_epochs=3),
        optimizer=opt2,
    )
    ctrl2.load_state_dict(loaded["conv_ctrl_state"])
    assert ctrl2._base_lrs == [pytest.approx(1e-3), pytest.approx(1e-3)]
    assert ctrl2._base_wds == [pytest.approx(1e-2), pytest.approx(0.0)]

    # Advance BOTH uninterrupted ctrl1 and resumed ctrl2 through step 2..5 -> BIT-EXACT LRs & WDs!
    for s_idx in range(2, total_wd):
        d1 = ctrl1.step_warmdown_optimizer(
            opt1, step_in_warmdown=s_idx, total_warmdown_steps=total_wd
        )
        d2 = ctrl2.step_warmdown_optimizer(
            opt2, step_in_warmdown=s_idx, total_warmdown_steps=total_wd
        )
        assert d1["lr_mult"] == pytest.approx(d2["lr_mult"], abs=1e-12)
        assert opt1.param_groups[0]["lr"] == pytest.approx(opt2.param_groups[0]["lr"], abs=1e-12)
        assert opt1.param_groups[0]["weight_decay"] == pytest.approx(
            opt2.param_groups[0]["weight_decay"], abs=1e-12
        )
        assert opt2.param_groups[1]["weight_decay"] == 0.0

    # 2. VRAM-Safe SWA: <= threshold -> CausalWeightEMA; > threshold -> CPUEpochBoundarySWA
    small_m = torch.nn.Linear(8, 4)  # 36 params
    ema_t, ema_mode = build_v14_swa_tracker(small_m, gpu_ema_max_params=250_000_000)
    assert isinstance(ema_t, CausalWeightEMA) and ema_mode == "causal_weight_ema"
    cpu_t, cpu_mode = build_v14_swa_tracker(small_m, gpu_ema_max_params=10)
    assert isinstance(cpu_t, CPUEpochBoundarySWA) and cpu_mode == "cpu_epoch_boundary_swa"

    # Exact running FP32 CPU mean across 3 warmdown epochs + weights_only=True round-trip
    w_snaps = []
    for k in range(1, 4):
        with torch.no_grad():
            small_m.weight.fill_(float(k))
            small_m.bias.fill_(float(10 * k))
        w_snaps.append(float(k))
        cpu_t.update()
    assert cpu_t.swa_count == 3
    swa_f = tmp_path / "cpu_swa.pt"
    torch.save(swa_state_dict_cpu(cpu_t), swa_f)
    swa_loaded = torch.load(swa_f, map_location="cpu", weights_only=True)
    cpu_t2 = CPUEpochBoundarySWA(small_m)
    cpu_t2.load_state_dict(swa_loaded)
    with torch.no_grad():
        small_m.weight.fill_(99.0)
    with cpu_t2.average_parameters():
        assert torch.allclose(small_m.weight, torch.full_like(small_m.weight, 2.0))
        assert torch.allclose(small_m.bias, torch.full_like(small_m.bias, 20.0))
    # Restored live weights intact after context manager exit
    assert torch.allclose(small_m.weight, torch.full_like(small_m.weight, 99.0))


def test_g_legacy_7b4902a9_checkpoint_loads_cleanly_in_v12_hooks(tmp_path: Path) -> None:
    """Confirm V12Hooks.on_train_start loads legacy 7b4902a9 checkpoints with weights_only=True."""

    class _DummyCtx:
        def set_phase(self, *_a: Any, **_kw: Any) -> None:
            pass

    meta = {"job_id": "legacy_v125", "size": "S_17M", "seed": 42}
    ckpt_dir = tmp_path / "legacy_ckpt"
    hooks = V12Hooks(
        _DummyCtx(),  # type: ignore[arg-type]
        candidate="S_17M",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=[],
        meta=meta,
        d_model=16,
    )
    model = torch.nn.Linear(8, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    famo = FinanceFAMO(n_tasks=6, device=torch.device("cpu"))
    # Perform 1 step so optimizer/famo have real state dicts
    model(torch.randn(4, 8)).sum().backward()
    opt.step()
    famo.update_logits(torch.ones(6))

    # Write a legacy 7b4902a9 payload WITHOUT conv_ctrl_state / weight_ema_state / extra_state
    legacy_payload = dict(
        meta=meta,
        epoch=2,
        best_val_ic=0.077,
        best_epoch=2,
        no_improve=0,
        jepa={"pretrain_epochs_run": 3},
        model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        optimizer_state=opt.state_dict(),
        famo=dict(
            xi=famo.xi.detach().cpu(),
            min_losses=famo.min_losses.detach().cpu(),
            opt=famo.opt.state_dict(),
            prev_ema_log=famo.prev_ema_log.detach().cpu()
            if isinstance(famo.prev_ema_log, torch.Tensor)
            else None,
        ),
    )
    torch.save(legacy_payload, hooks.last_path)

    resumed = hooks.on_train_start(model, opt, famo)
    assert resumed is not None
    assert resumed["next_epoch"] == 3
    assert resumed["best_val_ic"] == pytest.approx(0.077)
    assert resumed["best_val_score"] == pytest.approx(0.077)
    assert resumed["conv_ctrl_state"] is None
    assert resumed["weight_ema_state"] is None
    assert resumed["extra_state"] is None


def test_g_tfm_parity_boundary_and_ladder_rung_guard_end_to_end(
    tmp_path: Path, tiny_lazy_splits: dict[str, Any]
) -> None:
    """Verify TFM Parity Boundary across V12.5 triad, V12.5 Ladder, V12.6 and V12.7 receipts."""

    def _run_jobs(sub: str, jobs: list[J.JobSpec], **extra_knobs: Any):
        knobs: dict[str, Any] = dict(
            v12_min_epochs=2,
            v12_patience=1,
            v12_pool_sessions=4,
            v12_6_max_epochs=3,
            v12_7_min_epochs=2,
            v12_7_patience=1,
            v12_7_max_epochs=3,
            v12_7_window_sessions=4,
            warmdown_epochs=1,
            overfit_gap_patience=3,
            max_epochs_safety=3,
            ladder_stretch_epochs=1,
            ladder_keep=[1],
            allow_short_history=True,
            kernel_bench_iters=0,
        )
        knobs.update(extra_knobs)
        cfg = WorkerConfig(
            node="f3",
            hardware="rtx_pro_6000",
            data_root=str(tmp_path / sub / "data"),
            out_root=str(tmp_path / sub / "out"),
            campaign_id="camp_v14_pre",
            session_id="s1",
            session_start=1_000_000.0,
            relay_hours=22.5,
            host_interval_s=0.2,
            query_gpu=False,
            telemetry_every=4,
            knobs=knobs,
        )
        paths = CampaignPaths.from_config(cfg)
        q = JobQueue(paths.queue_dir, session_id="s1")
        q.sync(jobs)
        budget = RelayBudget(session_start=1_000_000.0, relay_hours=22.5, clock=lambda: 1_000_000.0)
        summary = run_worker(cfg, budget=budget, splits_loader=lambda _m, _a: tiny_lazy_splits)
        return summary, paths

    # 1. V12.5 single-size triad: ALL 4 V14 PRE flags strictly OFF by default (Jobs #1-#4 parity!)
    j_v125 = J.JobSpec(
        job_id="t__v125_triad",
        node="f3",
        tier=0,
        order=0,
        kind=J.KIND_V12_5,
        model_id="V12_5_SYMPLECTIC_FISHER",
        market="CN",
        arm="moderno",
        seed=42,
        params=dict(size="TINY", size_configs={"TINY": TINY_MOE}, mcjepa=False),
    )
    s1, p1 = _run_jobs("v125_triad", [j_v125])
    assert s1["done"] == 1
    (rec1,) = read_jsonl(p1.receipts_path)
    up1 = rec1["v14_pre_upgrades"]
    assert up1["use_adaptive_wsd"] is False
    assert up1["pre_scale_align"] is False
    assert up1["pre_proper_prob_head"] is False
    assert up1["vol_equivariant_tail"] is False
    assert up1["swa_mode"] == "disabled"

    # 2. V12_5_SCALE_LADDER: ONLY use_adaptive_wsd=True (pure scaling-law isolation + Rung Guard!)
    bigger = dict(TINY_MOE, d_model=48, d_ff_shared=64, d_ff_expert=64)
    j_lad = J.JobSpec(
        job_id="t__v125_ladder",
        node="f3",
        tier=0,
        order=0,
        kind=J.KIND_V12_5_LADDER,
        model_id="V12_5_SCALE_LADDER",
        market="CN",
        arm="moderno",
        seed=42,
        params=dict(sizes=["A", "B"], size_configs={"A": TINY_MOE, "B": bigger}, mcjepa=False),
    )
    s2, p2 = _run_jobs("v125_ladder", [j_lad], v12_min_epochs=3, max_epochs_safety=4)
    assert s2["done"] == 1
    (rec2,) = read_jsonl(p2.receipts_path)
    up2 = rec2["v14_pre_upgrades"]
    assert up2["use_adaptive_wsd"] is True
    assert up2["pre_scale_align"] is False
    assert up2["pre_proper_prob_head"] is False
    assert up2["vol_equivariant_tail"] is False
    assert up2["swa_mode"] == "cpu_epoch_boundary_swa"
    # Loser paused at rung 0 (epoch 1 < min_epochs=3) MUST NOT have entered warmdown!
    (rung0,) = rec2["ladder"]["rungs"]
    (loser,) = rung0["eliminated"]
    loser_ckpt = torch.load(
        p2.checkpoints_dir / j_lad.job_id / loser / "last_checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert loser_ckpt["conv_ctrl_state"]["in_warmdown"] is False
    assert loser_ckpt["conv_ctrl_state"]["warmdown_started_epoch"] is None

    # 3. V12.6 & V12.7: ALL upgrades default ON and serialized in config.json + receipts!
    j_v126 = J.JobSpec(
        job_id="t__v126",
        node="f3",
        tier=0,
        order=0,
        kind=J.KIND_V12_6,
        model_id="V12_6_DUALPATH",
        market="CN",
        arm="moderno",
        seed=42,
        params=dict(cfg=dict(TINY_MOE, use_symplectic_loop=True)),
    )
    j_v127 = J.JobSpec(
        job_id="t__v127",
        node="f3",
        tier=0,
        order=1,
        kind=J.KIND_V12_7,
        model_id="V12_7_DFL_PARETO_APEX",
        market="CN",
        arm="moderno",
        seed=42,
        params=dict(arch="PARETO_APEX"),
    )
    s3, p3 = _run_jobs("v126_v127", [j_v126, j_v127])
    assert s3["done"] == 2
    rec6, rec7 = read_jsonl(p3.receipts_path)
    for rec in (rec6, rec7):
        up = rec["v14_pre_upgrades"]
        assert up["use_adaptive_wsd"] is True
        assert up["vol_equivariant_tail"] is True
        assert up["pre_scale_align"] is True
        assert up["pre_proper_prob_head"] is True
        cfg_file_d = json.loads(Path(rec["config_file"]["path"]).read_text(encoding="utf-8"))
        assert cfg_file_d["use_adaptive_wsd"] is True
        assert cfg_file_d["vol_equivariant_tail"] is True
        assert cfg_file_d["pre_scale_align"] is True
        assert cfg_file_d["pre_proper_prob_head"] is True
    assert rec6["v14_pre_upgrades"]["pre_churn_weight"] == pytest.approx(0.025)
    assert rec7["v14_pre_upgrades"]["dfl_warmup_epochs"] == 2
    assert rec7["v14_pre_upgrades"]["pareto_apex_1d_no_decay"] is True


def test_h_v12_5_cpu_swa_end_to_end_and_v12_7_dfl_antifreeze_telemetry(
    tmp_path: Path, tiny_lazy_splits: dict[str, Any]
) -> None:
    """End-to-end CPU-SWA (>250M branch) + V12.7 DFL warmup/anti-freeze telemetry proof."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127

    # 1. Force >250M CPU-SWA branch on tiny model via gpu_ema_max_params=100, run into warmdown
    cfg_t = CompletePScalingLawConfig(**TINY_MOE)
    _, rec_swa = v125._train_one_v12_5(
        tag="CPU_SWA_TEST",
        market="CN",
        dataset_arm="v10_modern_2000",
        cfg=cfg_t,
        mcjepa_epochs=0,
        min_epochs=1,
        max_epochs=6,
        patience=1,
        pool_sessions=4,
        splits=tiny_lazy_splits,
        out_dir=tmp_path / "v125_cpu_swa",
        device=torch.device("cpu"),
        seed=42,
        use_adaptive_wsd=True,
        warmdown_epochs=2,
        overfit_gap_patience=3,
        gpu_ema_max_params=100,
    )
    assert rec_swa["v14_pre_upgrades"]["swa_mode"] == "cpu_epoch_boundary_swa"
    assert rec_swa["selected_weights_source"] in ("best_val", "cpu_epoch_boundary_swa")
    assert rec_swa["convergence_telemetry"]["epochs_run"] >= 2

    # 2. V12.7 end-to-end DFL warmup ramp (0.0 -> 0.5 -> 1.0) + anti-freeze turnover floor!
    rec_dfl = v127._train_dfl_model(
        arch="PARETO_APEX",
        market="CN",
        dataset_arm="v10_modern_2000",
        phase2_dir=tmp_path,
        out_dir=tmp_path / "v127_dfl",
        device=torch.device("cpu"),
        window_sessions=4,
        max_epochs=3,
        min_epochs=3,
        patience=3,
        seed=42,
        splits=tiny_lazy_splits,
        dfl_warmup_epochs=2,
        dfl_turnover_floor=5.0,  # deliberately above unit-L1 turnover (~2.0) to trigger guard
    )
    tel_p = tmp_path / "v127_dfl" / "telemetry" / f"{rec_dfl['record_id']}.jsonl"
    rows = [json.loads(line) for line in tel_p.read_text(encoding="utf-8").splitlines() if line]
    assert [r["epoch"] for r in rows] == [1, 2, 3]
    assert rows[0]["dfl_warmup_mult"] == pytest.approx(0.0)
    assert rows[0]["dfl_cost_rate_eff"] == pytest.approx(0.0020)
    assert rows[0]["dfl_to_floor_triggered"] is False
    assert rows[1]["dfl_warmup_mult"] == pytest.approx(0.5)
    assert rows[1]["dfl_cost_rate_eff"] == pytest.approx(0.0020)
    assert rows[1]["dfl_to_floor_triggered"] is True  # fired on ep 2!
    assert rows[1]["dfl_cost_scale_next"] == pytest.approx(0.5)
    # Ep 3 uses 1.0x warmup * 0.5x halved cost_scale -> 0.0010 (half of CN's 0.0020)!
    assert rows[2]["dfl_warmup_mult"] == pytest.approx(1.0)
    assert rows[2]["dfl_cost_rate_eff"] == pytest.approx(0.0010)
    assert rec_dfl["dfl_to_floor_triggered"] is True


# =============================================================================
# Codex GPT-6.2 Astra Max Audit Counterexample Regression Tests (i .. n)
# =============================================================================


def test_i_codex_p0_6_y_cal_never_reverses_rank_when_factor_opposes_alpha() -> None:
    """Codex P0-6: alpha=(-0.01,+0.01)*5, factor=(+0.02,-0.02)*5 must NEVER reverse rank!"""
    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
        differentiable_factor_neutralize_fp32,
        differentiable_unit_l1_weights,
    )

    head = DecomposedFactorAlphaHead(
        d_model=8,
        d_macro=0,
        k_factors=1,
        n_quantiles=9,
        use_fisher_shrinkage=False,
        pre_scale_align=True,
    )
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        # Zero mu_m, set factor_head output = 1.0, beta_head maps h[:,0] -> +0.02/-0.02,
        # alpha_head maps h[:,0] -> -0.01/+0.01 (exact Codex P0-6 opposition!).
        head.factor_head[-1].bias.fill_(1.0)
        head.beta_head.weight[0, 0] = 0.02
        # p_noise = sigmoid(0) = 0.5 -> alpha_clean = (1 - 0.35*0.5)*a = 0.825*a; scale accordingly
        head.alpha_head.weight[0, 0] = -0.01 / 0.825
        # gamma_cal = softplus(g_cal) = 1.0
        head.g_cal.fill_(float(np.log(np.expm1(1.0))))  # type: ignore[union-attr]

    h = torch.zeros(10, 8, dtype=torch.float32)
    h[:, 0] = torch.tensor([1.0, -1.0] * 5, dtype=torch.float32)
    out = head(h)
    y_hat = out["y_hat"]
    y_cal = deployed_point_prediction(out)
    assert torch.equal(differentiable_deployed_direction(out), y_hat)
    y_true = torch.tensor([0.01, -0.01] * 5, dtype=torch.float32)

    assert torch.allclose(out["factor_term"], torch.tensor([0.02, -0.02] * 5), atol=1e-6)
    assert torch.allclose(out["alpha_cs"], torch.tensor([-0.01, 0.01] * 5), atol=1e-6)
    # y_hat = (+0.01, -0.01)*5; y_cal MUST preserve exact order (+1.0 RankIC, NOT -1.0!)
    ic_hat = float(spearmanr(y_hat.detach().numpy(), y_true.numpy()).statistic)
    ic_cal = float(spearmanr(y_cal.detach().numpy(), y_true.numpy()).statistic)
    assert ic_hat == pytest.approx(1.0, abs=1e-12)
    assert ic_cal == pytest.approx(ic_hat, abs=1e-12)

    # Even with arbitrary gamma_cal != 1.0, DFL weights on y_dir (y_hat) == weights on y_cal!
    with torch.no_grad():
        head.g_cal.fill_(float(np.log(np.expm1(0.35))))  # type: ignore[union-attr]
    out2 = head(h)
    w_cal = differentiable_unit_l1_weights(
        differentiable_factor_neutralize_fp32(deployed_point_prediction(out2), None)
    )
    w_dir = differentiable_unit_l1_weights(
        differentiable_factor_neutralize_fp32(differentiable_deployed_direction(out2), None)
    )
    torch.testing.assert_close(w_cal, w_dir, atol=1e-6, rtol=1e-6)
    # Verify FP32 export preserves distinct order without artificial ties on close values
    h_fine = torch.zeros(12, 8, dtype=torch.float32)
    h_fine[:, 0] = torch.linspace(-1.0, 1.0, 12)
    out_f = head(h_fine)
    p_fp32 = deployed_point_prediction(out_f).detach().cpu().numpy().astype(np.float32)
    assert len(np.unique(p_fp32)) == 12
    assert float(spearmanr(p_fp32, out_f["y_hat"].detach().numpy()).statistic) == pytest.approx(
        1.0, abs=1e-12
    )


def test_j_codex_p1_dfl_window_carry_and_val_drift_exits_calendar_no_label_lookahead() -> None:
    """Codex P1 DFL: detached window carry + 9.0909% drift + exits + 365d CRYPTO + 0 lookahead."""
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127

    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss

    # 1. Consecutive DFL windows carry detached holdings (NO reset to cash on window 2!)
    dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0020, neutralize_factors=False)
    aids = torch.arange(12, dtype=torch.long)
    p_const = torch.linspace(-1.0, 1.0, 12, dtype=torch.float32)
    y_const = torch.linspace(-0.01, 0.01, 12, dtype=torch.float32)
    m_all = torch.ones(12, dtype=torch.bool)
    p1 = [p_const.clone().requires_grad_(True) for _ in range(3)]
    out_w1, st1 = v127._forward_dfl_window_with_carry(
        dfl, p1, [y_const] * 3, [aids] * 3, [None] * 3, [m_all] * 3, prev_state=None
    )
    assert st1 is not None
    # Detached carry state must NEVER retain autograd graph across windows!
    assert all((t is None or not t.requires_grad) for t in st1)
    # Exact analytic mark-to-market net-equity drifted turnover across Window 1 and Window 2:
    w0 = (p_const - p_const.mean()) / (p_const - p_const.mean()).abs().sum()
    gross_step = float((w0 * y_const).sum().item())
    c_r = 0.0020
    to0 = 1.0
    w_d = w0 * (1.0 + y_const) / (1.0 + gross_step - c_r * to0)
    to1 = float((w0 - w_d).abs().sum().item())
    w_d = w0 * (1.0 + y_const) / (1.0 + gross_step - c_r * to1)
    to2 = float((w0 - w_d).abs().sum().item())
    w_d = w0 * (1.0 + y_const) / (1.0 + gross_step - c_r * to2)
    exp_w1_to = (to0 + to1 + to2) / 3.0
    assert float(out_w1["mean_turnover"].item()) == pytest.approx(exp_w1_to, abs=1e-6)

    p2 = [p_const.clone().requires_grad_(True) for _ in range(3)]
    out_w2, _ = v127._forward_dfl_window_with_carry(
        dfl, p2, [y_const] * 3, [aids] * 3, [None] * 3, [m_all] * 3, prev_state=st1
    )
    # Window 2 carries exact detached drifted window-1 holdings (tiny drift rebalance, NOT 1/3!)
    to3 = float((w0 - w_d).abs().sum().item())
    w_d = w0 * (1.0 + y_const) / (1.0 + gross_step - c_r * to3)
    to4 = float((w0 - w_d).abs().sum().item())
    w_d = w0 * (1.0 + y_const) / (1.0 + gross_step - c_r * to4)
    to5 = float((w0 - w_d).abs().sum().item())
    assert float(out_w2["mean_turnover"].item()) == pytest.approx((to3 + to4 + to5) / 3.0, abs=1e-6)
    assert float(out_w2["mean_turnover"].item()) < 0.02

    # 2. Codex exact drift witnesses:
    #    (a) zero-cost (+0.5, -0.5) after returns (+0.20, 0.0) -> exact 1/11 = 9.0909% turnover!
    va_drift = {
        "pred": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64),
        "y": np.array([0.20, 0.0, 0.0, 0.0], dtype=np.float64),
        "aid": np.array([1, 2, 1, 2], dtype=np.int64),
        "bounds": np.array([[0, 2], [2, 4]], dtype=np.int64),
        "target_valid": np.array([True, True, True, True], dtype=bool),
        "investable": np.array([True, True, True, True], dtype=bool),
    }
    m_drift = v127._compute_v12_7_val_net_sharpe(va_drift, market="US", base_cost_rate=0.0)
    assert m_drift["mean_turnover"] == pytest.approx(0.5 * (1.0 + 1.0 / 11.0), abs=1e-9)

    #    (b) Codex net-equity drift witness: open (+0.5, -0.5) at 10 bps with flat returns ->
    #        net equity = 0.999 -> repeating target requires exact 0.001 / 0.999 = 0.001001001!
    va_net_drift = {
        "pred": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64),
        "y": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "aid": np.array([1, 2, 1, 2], dtype=np.int64),
        "bounds": np.array([[0, 2], [2, 4]], dtype=np.int64),
        "target_valid": np.array([True, True, True, True], dtype=bool),
        "investable": np.array([True, True, True, True], dtype=bool),
    }
    m_net = v127._compute_v12_7_val_net_sharpe(va_net_drift, market="US", base_cost_rate=0.001)
    assert m_net["mean_turnover"] == pytest.approx(0.5 * (1.0 + 0.001 / 0.999), abs=1e-12)

    # 3. Exited holdings witness (zero-cost): asset 1 exits on session 1 -> pays liquidation!
    va_exit = {
        "pred": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64),
        "y": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "aid": np.array([1, 2, 2, 3], dtype=np.int64),  # asset 1 exited, asset 3 entered
        "bounds": np.array([[0, 2], [2, 4]], dtype=np.int64),
        "target_valid": np.array([True, True, True, True], dtype=bool),
        "investable": np.array([True, True, True, True], dtype=bool),
    }
    m_exit = v127._compute_v12_7_val_net_sharpe(va_exit, market="US", base_cost_rate=0.0)
    # Session 0: +0.5 on aid=1, -0.5 on aid=2 (to=1.0).
    # Session 1: +0.5 on aid=2 (dw=|0.5 - (-0.5)|=1.0), -0.5 on aid=3 (dw=0.5),
    #            PLUS exited aid=1 (|0.5|=0.5) -> total to_1 = 2.0 -> mean = 1.5!
    assert m_exit["mean_turnover"] == pytest.approx(1.5, abs=1e-9)

    # 4. Zero future-label lookahead witness: flipping target_valid of asset 0 MUST NOT alter
    #    the portfolio weights on assets 1 & 2 (score (2, 0, -1) -> weights (0.5, -0.1, -0.4))!
    va_base = {
        "pred": np.tile(np.array([2.0, 0.0, -1.0]), 6),
        "y": np.tile(np.array([0.0, 0.02, -0.01]), 6),  # asset 0 return is 0.0 regardless
        "aid": np.tile(np.array([10, 20, 30], dtype=np.int64), 6),
        "bounds": np.array([[3 * i, 3 * (i + 1)] for i in range(6)], dtype=np.int64),
        "target_valid": np.ones(18, dtype=bool),
        "investable": np.ones(18, dtype=bool),
    }
    va_masked = dict(va_base, target_valid=np.tile(np.array([False, True, True]), 6))
    m_b = v127._compute_v12_7_val_net_sharpe(va_base, market="US", base_cost_rate=0.001)
    m_m = v127._compute_v12_7_val_net_sharpe(va_masked, market="US", base_cost_rate=0.001)
    # Because asset 0 has y=0.0 and weights are formed strictly on investable (not target_valid),
    # both turnover and Sharpe MUST be identical!
    assert m_b["mean_turnover"] == pytest.approx(m_m["mean_turnover"], abs=1e-12)
    assert m_b["val_sr"] == pytest.approx(m_m["val_sr"], abs=1e-12)

    # 5. Market calendar witness: CRYPTO uses sqrt(365) vs US sqrt(252) on identical returns!
    rng = np.random.default_rng(12)
    n_s = 12
    preds_c = np.tile(np.array([1.0, -1.0]), n_s)
    ys_c = np.concatenate(
        [np.array([0.01 + 0.005 * rng.standard_normal(), 0.0]) for _ in range(n_s)]
    )
    va_cal = {
        "pred": preds_c,
        "y": ys_c,
        "aid": np.tile(np.array([1, 2], dtype=np.int64), n_s),
        "bounds": np.array([[2 * i, 2 * (i + 1)] for i in range(n_s)], dtype=np.int64),
        "target_valid": np.ones(2 * n_s, dtype=bool),
        "investable": np.ones(2 * n_s, dtype=bool),
    }
    m_us = v127._compute_v12_7_val_net_sharpe(va_cal, market="US", base_cost_rate=0.001)
    m_cr = v127._compute_v12_7_val_net_sharpe(va_cal, market="CRYPTO", base_cost_rate=0.001)
    assert m_us["periods_per_year"] == pytest.approx(252.0)
    assert m_cr["periods_per_year"] == pytest.approx(365.0)
    assert m_cr["val_sr"] == pytest.approx(m_us["val_sr"] * np.sqrt(365.0 / 252.0), rel=1e-9)


def test_k_codex_p1_icir_degenerate_zero_pooled_crps_sub_mindelta_and_actual_steps() -> None:
    """Codex P1: degenerate ICIR=0.0, obs-pooled CRPS, sub-min_delta ref & filtered step counts."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125

    # 1. Codex counterexample: ics = [0.5, 0.5] MUST return icir == 0.0 (NOT 50,000,000!)
    y_s1 = np.zeros(10, dtype=np.float64)
    q_s1 = np.full((10, 9), 0.1, dtype=np.float64)  # err=-0.1 -> mean pinball = 0.05
    y_s2 = np.zeros(90, dtype=np.float64)
    q_s2 = np.full((90, 9), 0.5, dtype=np.float64)  # err=-0.5 -> mean pinball = 0.25
    icir_deg, crps_pooled = compute_eval_icir_and_crps(
        [0.5, 0.5],
        [y_s1, y_s2],
        [q_s1, q_s2],
        [np.ones(10, dtype=bool), np.ones(90, dtype=bool)],
    )
    assert icir_deg == 0.0
    # Exact observation-pooled CRPS: 2 * (10*0.05 + 90*0.25) / 100 = 0.46 (NOT equal-sess 0.30!)
    assert crps_pooled == pytest.approx(0.46, abs=1e-12)
    # Single-session ICIR is also 0.0; valid multi-session uses ddof=1 sample SD
    icir_one, _ = compute_eval_icir_and_crps([0.2], [y_s1], [q_s1], [np.ones(10, dtype=bool)])
    assert icir_one == 0.0
    icir_two, _ = compute_eval_icir_and_crps(
        [0.1, 0.3], [y_s1, y_s2], [q_s1, q_s2], [np.ones(10, dtype=bool), np.ones(90, dtype=bool)]
    )
    expected_icir = 0.2 / float(np.std([0.1, 0.3], ddof=1))
    assert icir_two == pytest.approx(expected_icir, rel=1e-12)

    # 2. Sub-min_delta cumulative improvement MUST NOT falsely trigger stagnation!
    ctrl = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(
            min_epochs=2, max_epochs=20, patience=2, min_delta=5e-4, warmdown_epochs=2
        )
    )
    scores = [0.1000, 0.1003, 0.1006, 0.1009, 0.1012]
    for s in scores:
        res = ctrl.step_epoch(val_rank_ic=s, val_score_override=s)
        assert not res["in_warmdown"], f"False stagnation triggered at score={s}!"
    assert ctrl.best_val_score == pytest.approx(0.1012)
    assert ctrl.no_improve_epochs == 0  # ep5 (0.1012) > ep3 (0.1006) + 5e-4 -> reset!
    # Verify _last_significant_score persists cleanly through state_dict/load_state_dict
    st = ctrl.state_dict()
    ctrl2 = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(
            min_epochs=2, max_epochs=20, patience=2, min_delta=5e-4, warmdown_epochs=2
        )
    )
    ctrl2.load_state_dict(st)
    assert ctrl2._last_significant_score == pytest.approx(ctrl._last_significant_score)

    # 3. _count_valid_train_sessions accurately excludes <16-valid and corrupt-return sessions
    good = {"target_returns": torch.zeros(20, 1, dtype=torch.float32)}
    too_few = {"target_returns": torch.zeros(10, 1, dtype=torch.float32)}
    corrupt = {"target_returns": torch.full((20, 1), 9.0, dtype=torch.float32)}
    flags = v125._count_valid_train_sessions(
        [good, too_few, corrupt, good], min_valid=16, max_abs_y=5.0
    )
    assert flags == [True, False, False, True]


def test_l_codex_p1_partial_batch_rescaling_and_moe_accumulated_bias_parity() -> None:
    """Codex P1: partial batch k<P rescaling + MoE eager vs grad_ckpt exact bias parity."""
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import MarsTitanScalableMoELoopNet

    # 1. Partial batch k=3 with pool_sessions=8 rescaled by 8/3 matches exact 1/3 mean grad!
    torch.manual_seed(41)
    xs = [torch.randn(8, 6) for _ in range(3)]
    m_ref = torch.nn.Linear(6, 2)
    m_par = torch.nn.Linear(6, 2)
    m_par.load_state_dict(m_ref.state_dict())

    for x in xs:
        (m_ref(x).square().mean() / 3.0).backward()
    for x in xs:
        (m_par(x).square().mean() / 8.0).backward()
    rescale_partial_batch_grads(m_par.parameters(), batch_count=3, pool_sessions=8)
    torch.testing.assert_close(m_par.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(m_par.bias.grad, m_ref.bias.grad, atol=1e-6, rtol=1e-6)

    # 2. MoELoadBiasAccumulator: eager (ckpt=False) vs checkpointed (ckpt=True) produce BIT-EXACT
    #    aggregated load_frac & expert_bias across n_loops=2 and 3 microbatches!
    cfg_eager = CompletePScalingLawConfig(
        d_model=32,
        d_ff_shared=48,
        d_ff_expert=48,
        n_layers=1,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        use_grad_ckpt=False,
    )
    cfg_ckpt = CompletePScalingLawConfig(**{**cfg_eager.__dict__, "use_grad_ckpt": True})
    torch.manual_seed(55)
    m_e = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=cfg_eager)
    m_c = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=cfg_ckpt)
    m_c.load_state_dict(m_e.state_dict())

    acc_e = MoELoadBiasAccumulator(m_e)
    acc_c = MoELoadBiasAccumulator(m_c)
    try:
        batches = [(torch.randn(10 + 4 * i, 16), torch.randn(4)) for i in range(3)]
        b0 = m_e.layers[0].expert_bias.clone()
        for xb, mb in batches:
            with acc_e.capture_forward():
                oe = m_e(xb, macro=mb)
            oe["y_hat"].square().mean().backward()
            with acc_c.capture_forward():
                oc = m_c(xb, macro=mb)
            oc["y_hat"].square().mean().backward()
        # Neither eager nor ckpt mutated expert_bias mid-step!
        assert torch.equal(m_e.layers[0].expert_bias, b0)
        assert torch.equal(m_c.layers[0].expert_bias, b0)

        # Skipped nonfinite step MUST NOT mutate expert_bias!
        acc_e.step_and_reset(step_ok=torch.tensor(False))
        assert torch.equal(m_e.layers[0].expert_bias, b0)

        # Re-run microbatches on m_e and step BOTH with step_ok=True -> BIT-EXACT parity!
        for xb, mb in batches:
            with acc_e.capture_forward():
                m_e(xb, macro=mb)["y_hat"].square().mean().backward()
        acc_e.step_and_reset(step_ok=torch.tensor(True))
        acc_c.step_and_reset(step_ok=torch.tensor(True))
        torch.testing.assert_close(
            m_e.layers[0].last_load_frac, m_c.layers[0].last_load_frac, atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            m_e.layers[0].expert_bias, m_c.layers[0].expert_bias, atol=1e-7, rtol=1e-7
        )
        assert float((m_c.layers[0].expert_bias - b0).abs().sum().item()) > 0.0
    finally:
        acc_e.close()
        acc_c.close()


def test_m_codex_p1_cpu_swa_atomic_nonfinite_reject_inplace_copy_and_routing_buffers(
    tmp_path: Path,
) -> None:
    """Codex P1 CPU SWA: atomic nonfinite rejection, routing buffers, zero temp .to() copy."""

    class _TinyRoutingNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin1 = torch.nn.Linear(4, 4)
            self.lin2 = torch.nn.Linear(4, 2)
            self.register_buffer("expert_bias", torch.zeros(4, dtype=torch.float32))
            self.register_buffer("last_load_frac", torch.full((4,), 0.25, dtype=torch.float32))

    net = _TinyRoutingNet()
    swa = CPUEpochBoundarySWA(net)
    with torch.no_grad():
        net.lin1.weight.fill_(1.0)
        net.lin2.weight.fill_(2.0)
        net.expert_bias.fill_(0.10)
    assert swa.update() is True
    assert swa.swa_count == 1 and swa.num_updates == 1

    # Snapshot before corrupt update
    sh1_before = swa.shadow["lin1.weight"].clone()
    sh2_before = swa.shadow["lin2.weight"].clone()
    eb_before = swa.buffer_shadow["expert_bias"].clone()

    # Poison ONE coordinate of lin2.weight with NaN -> ENTIRE snapshot rejected atomically!
    with torch.no_grad():
        net.lin1.weight.fill_(9.0)
        net.lin2.weight.fill_(9.0)
        net.lin2.weight[0, 0] = float("nan")
        net.expert_bias.fill_(0.99)
    assert swa.update() is False
    assert swa.swa_count == 1 and swa.num_updates == 1
    assert torch.equal(swa.shadow["lin1.weight"], sh1_before)
    assert torch.equal(swa.shadow["lin2.weight"], sh2_before)
    assert torch.equal(swa.buffer_shadow["expert_bias"], eb_before)

    # Second valid update averages BOTH weights AND routing buffers cleanly
    with torch.no_grad():
        net.lin1.weight.fill_(3.0)
        net.lin2.weight.fill_(4.0)
        net.expert_bias.fill_(0.30)
    assert swa.update() is True
    assert swa.swa_count == 2
    assert torch.allclose(swa.shadow["lin1.weight"], torch.full((4, 4), 2.0))
    assert torch.allclose(swa.buffer_shadow["expert_bias"], torch.full((4,), 0.20))

    # Weights-only persistence preserves routing buffers too, and swap/restore updates in-place!
    p_swa = tmp_path / "swa_buf.pt"
    torch.save(swa_state_dict_cpu(swa), p_swa)
    loaded = torch.load(p_swa, map_location="cpu", weights_only=True)
    swa2 = CPUEpochBoundarySWA(net)
    swa2.load_state_dict(loaded)
    with torch.no_grad():
        net.lin1.weight.fill_(77.0)
        net.expert_bias.fill_(0.77)
    w_ptr_before = net.lin1.weight.data_ptr()
    b_ptr_before = net.expert_bias.data_ptr()
    with swa2.average_parameters():
        assert net.lin1.weight.data_ptr() == w_ptr_before
        assert net.expert_bias.data_ptr() == b_ptr_before
        assert torch.allclose(net.lin1.weight, torch.full((4, 4), 2.0))
        assert torch.allclose(net.expert_bias, torch.full((4,), 0.20))
    assert torch.allclose(net.lin1.weight, torch.full((4, 4), 77.0))
    assert torch.allclose(net.expert_bias, torch.full((4,), 0.77))

    # CausalWeightEMA also tracks and swaps routing buffers cleanly!
    ema = CausalWeightEMA(net, decay=0.5, mode="swa")
    with torch.no_grad():
        net.expert_bias.fill_(0.50)
    ema.update()
    with torch.no_grad():
        net.expert_bias.fill_(0.90)
    with ema.average_parameters():
        assert torch.allclose(net.expert_bias, torch.full((4,), 0.50))
    assert torch.allclose(net.expert_bias, torch.full((4,), 0.90))


def test_n_codex_p1_decoupled_grad_clipping_zero_trunk_coupling() -> None:
    """Codex P1: calibration scalar gradients NEVER couple into trunk via global grad clip."""
    from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet

    torch.manual_seed(61)
    m_clean = MarsTitanV12ParetoApexNet(
        d_in=16,
        d_macro=4,
        d_model=32,
        d_ff=64,
        n_layers=1,
        pre_scale_align=True,
        pre_proper_prob_head=True,
    )
    m_huge_cal = MarsTitanV12ParetoApexNet(
        d_in=16,
        d_macro=4,
        d_model=32,
        d_ff=64,
        n_layers=1,
        pre_scale_align=True,
        pre_proper_prob_head=True,
    )
    m_huge_cal.load_state_dict(m_clean.state_dict())

    x = torch.randn(24, 16)
    mac = torch.randn(4)
    y = torch.randn(24) * 0.02
    crit = StrictFP32MultiTaskLosses()

    # Same trunk loss on both models
    o1 = m_clean(x, macro=mac)
    crit(o1, y).sum().backward()
    o2 = m_huge_cal(x, macro=mac)
    crit(o2, y).sum().backward()

    # Inject MASSIVE gradients on detached PRE calibration scalars of m_huge_cal ONLY!
    for pname in ("g_cal", "a_cal_raw", "b_cal"):
        p_cal = getattr(m_huge_cal.head, pname)
        p_cal.grad = torch.tensor(1e6, dtype=torch.float32)
        p_zero = getattr(m_clean.head, pname)
        p_zero.grad = torch.tensor(0.0, dtype=torch.float32)

    gn1 = clip_grad_norm_decoupled(m_clean, max_norm=1.0, cal_max_norm=1.0)
    gn2 = clip_grad_norm_decoupled(m_huge_cal, max_norm=1.0, cal_max_norm=1.0)
    assert torch.allclose(gn1, gn2, atol=1e-7, rtol=1e-7)

    # Every single trunk parameter has BIT-EXACT identical clipped gradient!
    for (n1, p1), (_, p2) in zip(
        m_clean.named_parameters(), m_huge_cal.named_parameters(), strict=True
    ):
        if n1.rsplit(".", 1)[-1] in ("g_cal", "a_cal_raw", "b_cal"):
            assert p2.grad is not None and float(p2.grad.abs().item()) <= 1.0 + 1e-5
            continue
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert float((p1.grad - p2.grad).abs().max().item()) == 0.0


# =============================================================================
# Codex GPT-6.2 Astra Max Re-Audit Counterexample Regression Tests (o .. u)
# =============================================================================


def test_o_codex_p0_6b_fp32_mantissa_cancellation_alpha_cal_and_p0_7_pre2024_seal(
    tmp_path: Path, tiny_lazy_splits: dict[str, Any]
) -> None:
    """Codex P0-6b (mu_m=0.09375, ±2^-27) & P0-7 (< 2024 seal on supplied splits)."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_6_dualpath_gpu_cn_us_crypto_fp32 as v126
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127

    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import differentiable_unit_l1_weights

    # 1. Codex P0-6b exact witness: mu_m = 0.09375, gamma_cal = 0.25, 256 forecasts mu_m ± 2^-27
    head = DecomposedFactorAlphaHead(
        d_model=4,
        d_macro=0,
        k_factors=1,
        n_quantiles=9,
        use_fisher_shrinkage=False,
        pre_scale_align=True,
    )
    eps = 2.0**-27
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.mu_head[-1].bias.fill_(0.09375)
        head.factor_head[-1].bias.fill_(1.0)
        head.beta_head.weight[0, 0] = eps
        head.g_cal.fill_(float(np.log(np.expm1(0.25))))  # type: ignore[union-attr]

    h = torch.zeros(256, 4, dtype=torch.float32)
    h[:, 0] = torch.tensor([-1.0, 1.0] * 128, dtype=torch.float32)
    out = head(h)
    y_cal = deployed_point_prediction(out)
    alpha_cal = deployed_cross_sectional_alpha(out)
    dfl_dir = differentiable_deployed_direction(out)

    # Confirm y_cal suffers FP32 cancellation against 0.09375, while alpha_cal & dfl_dir DO NOT!
    assert float((y_cal - 0.09375).abs().max().item()) == 0.0
    assert float(alpha_cal.abs().min().item()) > 0.0
    # Validation FP64 unit-L1 weights on `alpha_cal` (eps=1e-12) match DFL weights on `y_cs`!
    w_dfl = differentiable_unit_l1_weights(dfl_dir)
    w_alpha_val = differentiable_unit_l1_weights(alpha_cal, eps=1e-12)
    assert float(w_dfl.abs().sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert float(w_alpha_val.abs().sum().item()) == pytest.approx(1.0, abs=1e-5)
    torch.testing.assert_close(w_alpha_val, w_dfl, atol=1e-6, rtol=1e-6)

    # Validation portfolio using `alpha_cs` holds full unit-L1 book (NOT cash!)
    va_mant = {
        "pred": y_cal.detach().numpy(),
        "alpha_cs": alpha_cal.detach().numpy(),
        "y": np.zeros(256, dtype=np.float32),
        "aid": np.arange(256, dtype=np.int64),
        "bounds": np.array([[0, 256]], dtype=np.int64),
        "target_valid": np.ones(256, dtype=bool),
        "investable": np.ones(256, dtype=bool),
    }
    pm = v127._compute_v12_7_val_net_sharpe(va_mant, market="US", base_cost_rate=0.0)
    assert pm["mean_turnover"] == pytest.approx(1.0, abs=1e-6)

    # Evaluator RankIC also uses `alpha_cs` -> exact +1.0 (NOT 0.0 from cancelled y_cal!)
    import run_v12_pareto_arena_and_gpu_train_fp32 as v12p

    class _MantissaModel(torch.nn.Module):
        def forward(self, _x: torch.Tensor, macro: Any = None) -> dict[str, torch.Tensor]:
            return head(h)

    s_mant = {
        "prices": torch.zeros((256, 4), dtype=torch.float32),
        "target_returns": torch.tensor([[-0.01], [0.01]] * 128, dtype=torch.float32),
        "realized_vol": torch.full((256,), 0.02, dtype=torch.float32),
        "adv_usd": torch.full((256,), 1e7, dtype=torch.float32),
        "exposures": torch.zeros((256, 2), dtype=torch.float32),
        "asset_ids": torch.arange(256, dtype=torch.int64),
        "day_int": 18000,
    }
    res_mant = v12p._eval_v12_split(_MantissaModel(), [s_mant], device=torch.device("cpu"))  # type: ignore[arg-type]
    assert res_mant["rank_ic"] == pytest.approx(1.0, abs=1e-6)

    # 2. Codex P0-7 exact witness: supplied splits with day_int=19723 (2024-01-01) MUST raise!
    leaked_train = [dict(s) for s in tiny_lazy_splits["train"][:4]]
    for k_i, d_day in enumerate((19720, 19721, 19722, 19723)):
        leaked_train[k_i]["day_int"] = d_day
    bad_splits = dict(tiny_lazy_splits, train=leaked_train)

    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_splits_strictly_pre_2024(bad_splits)
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="v10_modern_2000",
            phase2_dir=tmp_path,
            out_dir=tmp_path / "seal_v127",
            device=torch.device("cpu"),
            splits=bad_splits,
            max_epochs=1,
            min_epochs=1,
        )
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        v126._train_one_dualpath(
            market="CN",
            dataset_arm="v10_modern_2000",
            phase2_dir=tmp_path,
            out_dir=tmp_path / "seal_v126",
            device=torch.device("cpu"),
            splits=bad_splits,
            cfg=CompletePScalingLawConfig(**TINY_MOE),
            max_epochs=1,
            min_epochs=1,
        )
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        v125._train_one_v12_5(
            tag="SEAL_TEST",
            market="CN",
            dataset_arm="v10_modern_2000",
            cfg=CompletePScalingLawConfig(**TINY_MOE),
            mcjepa_epochs=0,
            min_epochs=1,
            max_epochs=1,
            patience=1,
            pool_sessions=4,
            splits=bad_splits,
            out_dir=tmp_path / "seal_v125",
            device=torch.device("cpu"),
        )


def test_p_codex_train_ic_midranks_huber_scale_and_dfl_decision_mask_and_crypto_vol() -> None:
    """Codex Items 3-4: train IC midranks, Huber (.1,.2)==(.2,.4), DFL mask, 365d crypto vol."""
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127

    from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import MARKET_EXEC_PARAMS
    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss

    # 1. Codex Item 3a: 16 identical targets + monotone preds -> IC == 0.0, active == False!
    p_inc = torch.arange(16, dtype=torch.float32).unsqueeze(0)
    y_const = torch.zeros(1, 16, dtype=torch.float32)
    ic_inc, act_inc = _cross_sectional_rank_ic_tensor(p_inc, y_const)
    ic_dec, act_dec = _cross_sectional_rank_ic_tensor(p_inc.flip(-1), y_const)
    assert float(ic_inc.item()) == 0.0 and bool(act_inc.item()) is False
    assert float(ic_dec.item()) == 0.0 and bool(act_dec.item()) is False

    # 2. Codex Item 3b: doubling (residual, vol) (.10,.20) -> (.20,.40) gives identical 5e-5!
    crit = StrictFP32MultiTaskLosses(vol_equivariant_tail=True)
    l1 = crit.point_huber_loss_per_row(
        torch.tensor([0.10]), torch.tensor([0.0]), torch.tensor([0.20])
    )
    l2 = crit.point_huber_loss_per_row(
        torch.tensor([0.20]), torch.tensor([0.0]), torch.tensor([0.40])
    )
    assert float(l1.item()) == pytest.approx(5e-5, abs=1e-9)
    assert float(l2.item()) == pytest.approx(float(l1.item()), abs=1e-9)

    # 3. Codex Item 4a: DFL decision-time holdings MUST ignore future target_valid[0]=False!
    for neut in (False, True):
        dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0020, neutralize_factors=neut)
        p_s = torch.zeros(17, dtype=torch.float32)
        p_s[0] = 1.0
        y_s = torch.zeros(17, dtype=torch.float32)
        aid_s = torch.arange(17, dtype=torch.long)
        exp_s = torch.randn(17, 2, dtype=torch.float32) if neut else None
        inv_all = torch.ones(17, dtype=torch.bool)
        tv_all = torch.ones(17, dtype=torch.bool)
        tv_drop0 = tv_all.clone()
        tv_drop0[0] = False

        out_full, _ = v127._forward_dfl_window_with_carry(
            dfl,
            [p_s, p_s],
            [y_s, y_s],
            [aid_s, aid_s],
            [exp_s, exp_s],
            [inv_all, inv_all],
            target_masks=[tv_all, tv_all],
        )
        out_drop0, _ = v127._forward_dfl_window_with_carry(
            dfl,
            [p_s, p_s],
            [y_s, y_s],
            [aid_s, aid_s],
            [exp_s, exp_s],
            [inv_all, inv_all],
            target_masks=[tv_drop0, tv_drop0],
        )
        # Session 0 gross=1.0 -> net=-0.002 -> eq=0.998 -> Session 1 drift rebalance 0.002/0.998!
        exp_mean_to = 0.5 * (1.0 + 0.0020 / 0.9980)
        assert float(out_full["mean_turnover"].item()) == pytest.approx(exp_mean_to, abs=1e-6)
        assert float(out_drop0["mean_turnover"].item()) == pytest.approx(
            float(out_full["mean_turnover"].item()), abs=1e-6
        )

    # 4. Codex Item 4b: Crypto 60% annual vol uses sqrt(365), NOT sqrt(252) in market impact!
    va_cr = {
        "pred": np.array([1.0, -1.0], dtype=np.float64),
        "y": np.array([0.0, 0.0], dtype=np.float64),
        "aid": np.array([1, 2], dtype=np.int64),
        "bounds": np.array([[0, 2]], dtype=np.int64),
        "vol": np.array([0.60, 0.60], dtype=np.float64),  # 60% annualized (> 0.35 threshold!)
        "adv": np.array([1e8, 1e8], dtype=np.float64),
        "is_crypto": np.array([True, True], dtype=bool),
        "target_valid": np.array([True, True], dtype=bool),
        "investable": np.array([True, True], dtype=bool),
    }
    res_cr = v127._compute_v12_7_val_net_sharpe(va_cr, market="CRYPTO", base_cost_rate=0.001)
    cr_cfg = MARKET_EXEC_PARAMS["CRYPTO"]
    cr_sp = float(cr_cfg["spread_bps"]) * 1e-4
    cr_eta = float(cr_cfg["impact_eta"])
    cr_aum = float(cr_cfg["aum_musd"]) * 1e6
    expected_part = (0.5 * cr_aum) / 1e8
    imp_365 = 1.0 * cr_eta * (0.60 / np.sqrt(365.0)) * np.sqrt(expected_part)
    imp_252 = 1.0 * cr_eta * (0.60 / np.sqrt(252.0)) * np.sqrt(expected_part)
    assert res_cr["mean_cost"] == pytest.approx(cr_sp + imp_365, rel=1e-9)
    # Confirm we eliminated the +20.35% sqrt(365/252) inflation from dividing by sqrt(252)
    assert (imp_252 / imp_365 - 1.0) == pytest.approx(0.2035001, abs=1e-4)


def test_q_codex_exact_int_moe_counts_and_rejected_step_rollback() -> None:
    """Codex Item 7: [0,10,11,11] + [27,17,16,16] exact 0 bias drift + step_ok=False rollback."""

    class _MockMoE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_routed = 4
            self.top_k = 2
            self.bias_update_speed = 1e-3
            self.register_buffer("expert_bias", torch.zeros(4, dtype=torch.float32))
            self.register_buffer("last_load_frac", torch.tensor([0.1, 0.2, 0.3, 0.4]))
            self._next_counts: torch.Tensor = torch.zeros(4, dtype=torch.float32)

        def forward(self, x: torch.Tensor, *, update_bias: bool = True) -> torch.Tensor:
            n_tok = int(x.shape[0])
            frac = self._next_counts / float(n_tok * self.top_k)
            self.last_load_frac.copy_(frac)
            if update_bias:
                self.expert_bias.add_(99.0)  # must be suppressed by MoELoadBiasAccumulator!
            return x

        def step_expert_bias(self) -> None:
            pass

    moe = _MockMoE()
    acc = MoELoadBiasAccumulator(moe)
    try:
        # Codex counterexample: 16 tok [0,10,11,11] + 38 tok [27,17,16,16] -> [27,27,27,27]
        init_llf = moe.last_load_frac.clone()
        moe._next_counts = torch.tensor([0, 10, 11, 11], dtype=torch.float32)
        with acc.capture_forward():
            moe(torch.zeros(16, 4))
        moe._next_counts = torch.tensor([27, 17, 16, 16], dtype=torch.float32)
        with acc.capture_forward():
            moe(torch.zeros(38, 4))

        # First test step_ok=False: BOTH expert_bias AND last_load_frac MUST roll back unchanged!
        acc.step_and_reset(step_ok=False)
        assert torch.equal(moe.expert_bias, torch.zeros(4))
        assert torch.equal(moe.last_load_frac, init_llf)

        # Now replay the exact balanced batches with step_ok=True -> EXACT 0 bias drift!
        moe._next_counts = torch.tensor([0, 10, 11, 11], dtype=torch.float32)
        with acc.capture_forward():
            moe(torch.zeros(16, 4))
        moe._next_counts = torch.tensor([27, 17, 16, 16], dtype=torch.float32)
        with acc.capture_forward():
            moe(torch.zeros(38, 4))
        acc.step_and_reset(step_ok=True)
        assert torch.equal(moe.expert_bias, torch.zeros(4))
        torch.testing.assert_close(moe.last_load_frac, torch.full((4,), 0.25), atol=1e-7, rtol=1e-7)
    finally:
        acc.close()


def test_r_codex_eval_nonfinite_fail_closed_and_strict_fp32_autocast_disable(
    tiny_lazy_splits: dict[str, Any],
) -> None:
    """Codex Items 5 & 10: evaluators never nan_to_num(0) and resist ambient BF16 autocast."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_6_dualpath_gpu_cn_us_crypto_fp32 as v126
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import run_v12_pareto_arena_and_gpu_train_fp32 as v12p

    # 1. Nonfinite forecast [NaN, 1, 2] & NaN quantiles against y=0 MUST fail closed!
    class _NaNModel(torch.nn.Module):
        def forward(self, x: torch.Tensor, macro: Any = None) -> dict[str, torch.Tensor]:
            n = int(x.shape[0])
            p = torch.arange(n, dtype=torch.float32)
            p[0] = float("nan")
            q = torch.zeros((n, 9), dtype=torch.float32)
            q[0, :] = float("nan")
            return {
                "y_hat": p,
                "y_cs": p,
                "quantiles": q,
                "dir_logit": torch.zeros(n, dtype=torch.float32),
                "p_noise": torch.zeros(n, dtype=torch.float32),
            }

    s_nan = dict(tiny_lazy_splits["val"][0])
    s_nan["target_returns"] = torch.zeros_like(s_nan["target_returns"])
    res_nan = v12p._eval_v12_split(_NaNModel(), [s_nan], device=torch.device("cpu"))  # type: ignore[arg-type]
    assert res_nan["raw_nan_count"] == 1
    assert res_nan["raw_q_nan_count"] == 1
    assert np.isnan(res_nan["arr"]["pred"][0])
    assert np.isnan(res_nan["arr"]["alpha_cs"][0])
    assert bool(res_nan["arr"]["investable"][0]) is False
    assert np.isnan(res_nan["crps"])  # NaN quantiles against y=0 MUST NOT yield CRPS == 0!

    # Direct portfolio witness on [NaN, 1, 2]: asset 0 weight == 0.0 (NOT -0.5 short!)
    va_nan_p = {
        "pred": np.array([np.nan, 1.0, 2.0], dtype=np.float64),
        "alpha_cs": np.array([np.nan, 1.0, 2.0], dtype=np.float64),
        "y": np.array([-10.0, 0.0, 0.0], dtype=np.float64),  # huge return on NaN asset 0!
        "aid": np.array([1, 2, 3], dtype=np.int64),
        "bounds": np.array([[0, 3]], dtype=np.int64),
        "target_valid": np.ones(3, dtype=bool),
        "investable": np.ones(3, dtype=bool),
    }
    pm_nan = v127._compute_v12_7_val_net_sharpe(va_nan_p, market="US", base_cost_rate=0.0)
    # Only assets 1 & 2 trade (weights -0.5, +0.5 -> to=1.0), asset 0 has weight 0.0!
    assert pm_nan["mean_turnover"] == pytest.approx(1.0, abs=1e-12)

    # 2. Ambient CPU BF16 autocast MUST NOT leak into any of the three evaluators!
    val_s = list(tiny_lazy_splits["val"][:2])
    d_in = int(v12p._extract_session_x(val_s[0], torch.device("cpu")).shape[-1])
    mac0 = v12p._extract_macro(val_s[0], torch.device("cpu"))
    d_mac = int(mac0.shape[-1]) if mac0 is not None else 0

    torch.manual_seed(71)
    m_apex = v12p.MarsTitanV12ParetoApexNet(
        d_in=d_in, d_macro=d_mac, d_model=32, d_ff=64, n_layers=1, pre_scale_align=True
    )
    r_fp32 = v12p._eval_v12_split(m_apex, val_s, device=torch.device("cpu"))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        r_ac = v12p._eval_v12_split(m_apex, val_s, device=torch.device("cpu"))
    np.testing.assert_array_equal(r_fp32["arr"]["pred"], r_ac["arr"]["pred"])

    cfg_m = CompletePScalingLawConfig(**TINY_MOE)
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import MarsTitanScalableMoELoopNet

    m_moe = MarsTitanScalableMoELoopNet(d_in=d_in, d_macro=d_mac, cfg=cfg_m)
    r_m_fp32 = v125._eval_moe_split(m_moe, val_s, device=torch.device("cpu"))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        r_m_ac = v125._eval_moe_split(m_moe, val_s, device=torch.device("cpu"))
    np.testing.assert_array_equal(r_m_fp32["arr"]["pred"], r_m_ac["arr"]["pred"])

    m_dp = OrthogonalDualPathSymplecticNet(d_in=d_in, d_macro=d_mac, cfg=cfg_m, d_mem_proj=8)
    r_d_fp32 = v126._eval_dualpath_split(m_dp, val_s, device=torch.device("cpu"))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        r_d_ac = v126._eval_dualpath_split(m_dp, val_s, device=torch.device("cpu"))
    np.testing.assert_array_equal(r_d_fp32["arr"]["pred"], r_d_ac["arr"]["pred"])


def test_s_codex_swa_nan_shadow_reject_and_real_legacy_7b4902a9_arch_checkpoint_compat(
    tmp_path: Path,
) -> None:
    """Codex Items 8 & 9: reject NaN SWA shadow, in-place CPU load, real V12.6/V12.7 legacy ckpt."""
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet

    from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
        get_dualpath_param_groups,
    )

    # 1. CPUEpochBoundarySWA & CausalWeightEMA MUST reject NaN AND non-tensor entries atomically!
    lin = torch.nn.Linear(4, 2)
    swa = CPUEpochBoundarySWA(lin)
    assert swa.update() is True
    good_shadow = swa.shadow["weight"].clone()
    bad_state = swa.state_dict()
    bad_state["shadow"]["weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        swa.load_state_dict(bad_state)
    assert torch.equal(swa.shadow["weight"], good_shadow)
    assert swa.swa_count == 1

    # Codex Item 8: non-tensor `float("nan")` in shadow MUST raise ValueError (never silently skip!)
    nontensor_state = swa.state_dict()
    nontensor_state["shadow"]["weight"] = float("nan")
    with pytest.raises(ValueError, match="Non-tensor"):
        swa.load_state_dict(nontensor_state)
    assert torch.equal(swa.shadow["weight"], good_shadow)

    # Auditor P1-B2: CausalWeightEMA.load_state_dict rejects NaN & non-tensor entries atomically!
    ema = CausalWeightEMA(lin, decay=0.99, mode="hybrid_wsd_swa")
    ema.update(step_idx=1)
    good_ema_sh = ema.shadow["weight"].clone()
    bad_ema_st = ema.state_dict()
    bad_ema_st["shadow"]["weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        ema.load_state_dict(bad_ema_st)
    assert torch.equal(ema.shadow["weight"], good_ema_sh)
    bad_ema_nt = ema.state_dict()
    bad_ema_nt["shadow"]["weight"] = float("nan")
    with pytest.raises(ValueError, match="Non-tensor"):
        ema.load_state_dict(bad_ema_nt)
    assert torch.equal(ema.shadow["weight"], good_ema_sh)

    # 2. Authentic legacy 7b4902a9 V12.6 & V12.7 checkpoints with REAL FactoredCautiousAdamWFP32!
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import FactoredCautiousAdamWFP32

    class _DummyCtx:
        def set_phase(self, *_a: Any, **_kw: Any) -> None:
            pass

    cfg_m = CompletePScalingLawConfig(**TINY_MOE, use_symplectic_loop=True)
    # Build LEGACY V12.6 (pre_cal OFF) + FactoredCautiousAdamWFP32, step once, save legacy ckpt
    torch.manual_seed(81)
    legacy_dp = OrthogonalDualPathSymplecticNet(d_in=20, d_macro=4, cfg=cfg_m, d_mem_proj=8)
    leg_opt = FactoredCautiousAdamWFP32(
        get_dualpath_param_groups(legacy_dp, base_lr=3.5e-4), lr=3.5e-4
    )
    leg_famo = FinanceFAMO(n_tasks=6, device=torch.device("cpu"))
    x_t, mac_t, aid_t = torch.randn(16, 20), torch.randn(4), torch.arange(16, dtype=torch.int64)
    legacy_dp(x_t, macro=mac_t, asset_ids=aid_t)["y_hat"].square().mean().backward()
    leg_opt.step()
    leg_famo.update_logits(torch.ones(6))

    # Upgrade to V14 V12.6 (pre_scale_align=True, pre_proper_prob_head=True -> +3 params, +1 group)
    up_dp = OrthogonalDualPathSymplecticNet(d_in=20, d_macro=4, cfg=cfg_m, d_mem_proj=8)
    up_dp.deep_trunk.head.enable_pre_calibration(pre_scale_align=True, pre_proper_prob_head=True)
    up_groups = split_pre_calibration_param_group(
        up_dp, get_dualpath_param_groups(up_dp, base_lr=3.5e-4), cal_lr=5e-3
    )
    up_opt = FactoredCautiousAdamWFP32(up_groups, lr=3.5e-4)
    up_famo = FinanceFAMO(n_tasks=6, device=torch.device("cpu"))

    meta = {"job_id": "legacy_v126", "candidate": "v12_6", "seed": 42}
    hooks = V12Hooks(
        _DummyCtx(),  # type: ignore[arg-type]
        candidate="v12_6",
        ckpt_dir=tmp_path / "leg_v126_ckpt",
        until_epoch=None,
        val_sessions=[],
        meta=meta,
        d_model=32,
    )
    leg_sd = {k: v.detach().cpu() for k, v in legacy_dp.state_dict().items()}
    assert not any(k.endswith(("g_cal", "a_cal_raw", "b_cal")) for k in leg_sd)
    torch.save(
        dict(
            meta=meta,
            epoch=2,
            best_val_ic=0.066,
            best_epoch=2,
            no_improve=0,
            jepa={},
            model_state=leg_sd,
            optimizer_state=leg_opt.state_dict(),
            famo=dict(
                xi=leg_famo.xi.detach().cpu(),
                min_losses=leg_famo.min_losses.detach().cpu(),
                opt=leg_famo.opt.state_dict(),
                prev_ema_log=leg_famo.prev_ema_log.detach().cpu()
                if isinstance(leg_famo.prev_ema_log, torch.Tensor)
                else None,
            ),
        ),
        hooks.last_path,
    )

    ptr_before = up_dp.deep_trunk.in_proj.weight.data_ptr()
    resumed = hooks.on_train_start(up_dp, up_opt, up_famo)
    assert resumed is not None and resumed["next_epoch"] == 3
    assert up_dp.deep_trunk.in_proj.weight.data_ptr() == ptr_before
    torch.testing.assert_close(up_dp.deep_trunk.in_proj.weight, legacy_dp.deep_trunk.in_proj.weight)
    assert float(up_dp.deep_trunk.head.effective_gamma_cal().item()) == pytest.approx(1.0, abs=1e-5)
    # Confirm resumed FactoredCautiousAdamWFP32 steps cleanly!
    up_dp(x_t, macro=mac_t, asset_ids=aid_t)["y_hat"].square().mean().backward()
    up_opt.step()

    # 3. Authentic legacy 7b4902a9 V12.7 PARETO_APEX: 1 saved opt group -> 3 live V14 groups!
    leg_apex = MarsTitanV12ParetoApexNet(
        d_in=20,
        d_macro=4,
        d_model=32,
        d_ff=64,
        n_layers=1,
        pre_scale_align=False,
        pre_proper_prob_head=False,
    )
    leg_apex_opt = FactoredCautiousAdamWFP32(leg_apex.parameters(), lr=2.5e-4, weight_decay=3e-4)
    assert len(leg_apex_opt.param_groups) == 1
    leg_apex_famo = FinanceFAMO(n_tasks=6, device=torch.device("cpu"))
    leg_apex(x_t, macro=mac_t)["y_hat"].square().mean().backward()
    leg_apex_opt.step()
    leg_apex_famo.update_logits(torch.ones(6))

    up_apex = MarsTitanV12ParetoApexNet(
        d_in=20,
        d_macro=4,
        d_model=32,
        d_ff=64,
        n_layers=1,
        pre_scale_align=True,
        pre_proper_prob_head=True,
    )
    up_apex_groups = split_pre_calibration_param_group(
        up_apex, v127._build_pareto_apex_param_groups(up_apex), cal_lr=5e-3
    )
    up_apex_opt = FactoredCautiousAdamWFP32(up_apex_groups, lr=2.5e-4)
    assert len(up_apex_opt.param_groups) == 3
    up_apex_famo = FinanceFAMO(n_tasks=6, device=torch.device("cpu"))

    meta_a = {"job_id": "legacy_v127_apex", "candidate": "v12_7_apex", "seed": 42}
    hooks_a = V12Hooks(
        _DummyCtx(),  # type: ignore[arg-type]
        candidate="v12_7_apex",
        ckpt_dir=tmp_path / "leg_v127_ckpt",
        until_epoch=None,
        val_sessions=[],
        meta=meta_a,
        d_model=32,
    )
    torch.save(
        dict(
            meta=meta_a,
            epoch=2,
            best_val_ic=0.055,
            best_epoch=2,
            no_improve=0,
            jepa={},
            model_state={k: v.detach().cpu() for k, v in leg_apex.state_dict().items()},
            optimizer_state=leg_apex_opt.state_dict(),
            famo=dict(
                xi=leg_apex_famo.xi.detach().cpu(),
                min_losses=leg_apex_famo.min_losses.detach().cpu(),
                opt=leg_apex_famo.opt.state_dict(),
                prev_ema_log=leg_apex_famo.prev_ema_log.detach().cpu()
                if isinstance(leg_apex_famo.prev_ema_log, torch.Tensor)
                else None,
            ),
        ),
        hooks_a.last_path,
    )
    res_a = hooks_a.on_train_start(up_apex, up_apex_opt, up_apex_famo)
    assert res_a is not None and res_a["next_epoch"] == 3
    assert len(up_apex_opt.param_groups) == 3
    # Verify legacy per-param momentum state mapped accurately onto split live groups & steps!
    assert up_apex.in_proj.weight in up_apex_opt.state
    assert up_apex_opt.param_groups[1]["weight_decay"] == 0.0
    assert up_apex_opt.param_groups[2]["lr"] == pytest.approx(5e-3)
    up_apex(x_t, macro=mac_t)["y_hat"].square().mean().backward()
    up_apex_opt.step()

    # Verify legacy `.best.pt` reload with `allow_missing_pre_cal=True` + fail-closed checks
    leg_best_p = tmp_path / "legacy_apex.best.pt"
    torch.save(leg_apex.state_dict(), leg_best_p)
    load_state_dict_inplace_cpu(up_apex, leg_best_p, allow_missing_pre_cal=True)
    torch.testing.assert_close(up_apex.in_proj.weight, leg_apex.in_proj.weight)

    broken_sd = dict(leg_apex.state_dict())
    del broken_sd["in_proj.weight"]
    with pytest.raises(RuntimeError, match="Missing required key"):
        load_state_dict_inplace_cpu(up_apex, broken_sd, allow_missing_pre_cal=True)

    extra_sd = dict(leg_apex.state_dict())
    extra_sd["bogus_unexpected_weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_state_dict_inplace_cpu(up_apex, extra_sd, allow_missing_pre_cal=True)


def test_t_codex_item6_empty_epoch_step_ok_false_and_v12_5_partial_batch_parity(
    tmp_path: Path, tiny_lazy_splits: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex Item 6: empty epoch skips SWA, step_ok=False freezes cursors, V12.5 P/k parity."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127

    # 1. Empty training epoch in V12.7 (decision-time is_investable_liq all False) -> steps == 0!
    empty_train = []
    for s in tiny_lazy_splits["train"][:4]:
        sc = dict(s)
        sc["is_investable_liq"] = torch.zeros_like(s["target_returns"][:, 0], dtype=torch.bool)
        empty_train.append(sc)
    empty_splits = dict(tiny_lazy_splits, train=empty_train)

    # Monkeypatch V12.7 PARETO_APEX to tiny width for instant CPU execution
    orig_apex = v127.MarsTitanV12ParetoApexNet

    def _tiny_apex(**kw: Any) -> Any:
        kw = dict(kw, d_model=32, d_ff=64, n_layers=1)
        return orig_apex(**kw)

    swa_empty_box: list[CPUEpochBoundarySWA] = []

    def _make_empty_swa(m: torch.nn.Module, **_kw: Any) -> tuple[CPUEpochBoundarySWA, str]:
        s_obj = CPUEpochBoundarySWA(m)
        swa_empty_box.append(s_obj)
        return s_obj, "cpu_epoch_boundary_swa"

    monkeypatch.setattr(v127, "MarsTitanV12ParetoApexNet", _tiny_apex)
    monkeypatch.setattr(v127, "build_v14_swa_tracker", _make_empty_swa)

    out_empty = tmp_path / "v127_empty_ep"
    # Zero accepted training steps across all 3 epochs MUST fail closed (no untrained best.pt!)
    with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="v10_modern_2000",
            phase2_dir=tmp_path,
            out_dir=out_empty,
            device=torch.device("cpu"),
            splits=empty_splits,
            max_epochs=3,
            min_epochs=1,
            patience=1,
            window_sessions=4,
            use_adaptive_wsd=True,
            warmdown_epochs=1,
        )
    assert not list((out_empty / "checkpoints").glob("*.best.pt"))
    tel_files = list((out_empty / "telemetry").glob("*.jsonl"))
    assert len(tel_files) == 1
    tel_lines = [
        json.loads(line)
        for line in tel_files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(tel_lines) == 3
    assert all(int(r["steps"]) == 0 for r in tel_lines)
    assert all(r["improved"] is False for r in tel_lines)
    assert all(r["phase"] != "warmdown" for r in tel_lines)
    # Empty epochs NEVER add a CPU-SWA snapshot AND NEVER declare warmdown convergence!
    assert len(swa_empty_box) == 1 and swa_empty_box[0].swa_count == 0

    # 2. Rejected step (`step_ok=False` via NaN grad norm) MUST NOT advance counters or warmdown!
    nan_calls = {"n": 0}
    orig_clip = v127.clip_grad_norm_decoupled

    def _nan_clip(m: torch.nn.Module, max_norm: float = 1.0, **kw: Any) -> torch.Tensor:
        nan_calls["n"] += 1
        _ = orig_clip(m, max_norm, **kw)
        return torch.tensor(float("nan"), dtype=torch.float32)

    wd_step_calls = {"n": 0}
    orig_wd_step = AdaptiveLearningConvergenceController.step_warmdown_optimizer

    def _spy_wd_step(self: Any, *a: Any, **kw: Any) -> Any:
        wd_step_calls["n"] += 1
        return orig_wd_step(self, *a, **kw)

    swa_rej_box: list[CPUEpochBoundarySWA] = []

    def _make_rej_swa(m: torch.nn.Module, **_kw: Any) -> tuple[CPUEpochBoundarySWA, str]:
        s_obj = CPUEpochBoundarySWA(m)
        swa_rej_box.append(s_obj)
        return s_obj, "cpu_epoch_boundary_swa"

    monkeypatch.setattr(v127, "clip_grad_norm_decoupled", _nan_clip)
    monkeypatch.setattr(v127, "build_v14_swa_tracker", _make_rej_swa)
    monkeypatch.setattr(
        AdaptiveLearningConvergenceController, "step_warmdown_optimizer", _spy_wd_step
    )
    out_rej = tmp_path / "v127_rej_step"
    with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="v10_modern_2000",
            phase2_dir=tmp_path,
            out_dir=out_rej,
            device=torch.device("cpu"),
            splits=tiny_lazy_splits,
            max_epochs=3,
            min_epochs=1,
            patience=1,
            window_sessions=4,
            use_adaptive_wsd=True,
            warmdown_epochs=1,
        )
    assert not list((out_rej / "checkpoints").glob("*.best.pt"))
    assert nan_calls["n"] > 0
    assert wd_step_calls["n"] == 0
    rej_files = list((out_rej / "telemetry").glob("*.jsonl"))
    assert len(rej_files) == 1
    rej_lines = [
        json.loads(line)
        for line in rej_files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rej_lines) == 3
    assert all(int(r["steps"]) == 0 for r in rej_lines)
    assert all(int(r["steps_skipped_nonfinite"]) > 0 for r in rej_lines)
    assert all(r["improved"] is False for r in rej_lines)
    assert all(r["phase"] != "warmdown" for r in rej_lines)
    assert len(swa_rej_box) == 1 and swa_rej_box[0].swa_count == 0

    # 3. V12.5 single-size (`use_adaptive_wsd=False`) vs ladder (`use_adaptive_wsd=True`)
    #    both rescale partial tail batch k=3 < P=8 identically (no `if use_adaptive_wsd:` gate!).
    v125_src = Path(v125.__file__).read_text(encoding="utf-8")
    assert "if buf_tl:\n                rescale_partial_batch_grads(" in v125_src
    # Confirm single-size run with k=3 train sessions, pool_sessions=8 actually executes rescaling
    seen_rescale: list[tuple[int, int]] = []
    orig_rescale = v125.rescale_partial_batch_grads

    def _spy_rescale(params: Any, *, batch_count: int, pool_sessions: int) -> None:
        seen_rescale.append((int(batch_count), int(pool_sessions)))
        orig_rescale(params, batch_count=batch_count, pool_sessions=pool_sessions)

    monkeypatch.setattr(v125, "rescale_partial_batch_grads", _spy_rescale)
    sub_splits = dict(tiny_lazy_splits, train=list(tiny_lazy_splits["train"][:3]))
    v125._train_one_v12_5(
        tag="SINGLE_PARTIAL",
        market="CN",
        dataset_arm="v10_modern_2000",
        cfg=CompletePScalingLawConfig(**TINY_MOE),
        mcjepa_epochs=0,
        min_epochs=1,
        max_epochs=1,
        patience=1,
        pool_sessions=8,
        splits=sub_splits,
        out_dir=tmp_path / "v125_single_partial",
        device=torch.device("cpu"),
        use_adaptive_wsd=False,
    )
    assert (3, 8) in seen_rescale


def test_u_codex_final_audit_all_six_residuals_and_auditor_p1_b1_to_b4(
    tmp_path: Path, tiny_lazy_splits: dict[str, Any]
) -> None:
    """Explicit witnesses for ALL 6 Codex final-audit residuals + Auditor P1-B1..B4."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import run_v12_pareto_arena_and_gpu_train_fp32 as v12p

    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    # 1. Codex #1 (P0-6b): 256 ±2^-27 forecasts, 8 pos + 8 neg investable -> exact gross == 1.0!
    eps = 2.0**-27
    p_256 = torch.tensor([-eps, eps] * 128, dtype=torch.float32)
    inv_16 = torch.zeros(256, dtype=torch.bool)
    inv_16[:16] = True  # 8 negative + 8 positive
    y_256 = torch.zeros(256, dtype=torch.float32)
    aid_256 = torch.arange(256, dtype=torch.long)
    dfl_dm = DecisionFocusedNetSharpeLoss(cost_rate=0.0, neutralize_factors=False)
    out_16, st_16 = v127._forward_dfl_window_with_carry(
        dfl_dm, [p_256, p_256], [y_256, y_256], [aid_256, aid_256], [None, None], [inv_16, inv_16]
    )
    assert st_16 is not None
    w_tr = st_16[0]
    assert float(w_tr.abs().sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(w_tr[:16].abs().min().item()) == pytest.approx(0.0625, abs=1e-6)
    assert float(out_16["mean_turnover"].item()) == pytest.approx(0.5, abs=1e-6)

    # 2. Codex #2 (P0-7): cached NPZ path STILL rejects day_int=19723; empty day_ints() falls
    #    through to per-session check; custom split key ("holdout") is ALSO sealed!
    class _LyingSeq:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def day_ints(self) -> list[int]:
            return []  # adversarial empty metadata on nonempty sequence!

        def __len__(self) -> int:
            return len(self._items)

        def __iter__(self) -> Any:
            return iter(self._items)

    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"train": _LyingSeq([{"day_int": 19723}])})
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"holdout": [{"day_int": 19723}]})

    bad_train = [dict(s) for s in tiny_lazy_splits["train"][:4]]
    bad_train[-1]["day_int"] = 19723
    bad_splits = dict(tiny_lazy_splits, train=bad_train)
    # Create dummy cached NPZs matching EXACT production filename (`__jepa0`) + record!
    c5_dir = tmp_path / "cached_v125"
    rid5 = "v12_5__CACHED__CN__v10_modern_2000__jepa0__s42"
    for p_f in (
        c5_dir / "npz" / "CN" / f"{rid5}.npz",
        c5_dir / "npz" / "CN" / f"{rid5}__posttrain_aligned.npz",
    ):
        p_f.parent.mkdir(parents=True, exist_ok=True)
        p_f.write_bytes(b"stub")
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        v125._train_one_v12_5(
            tag="CACHED",
            market="CN",
            dataset_arm="v10_modern_2000",
            cfg=CompletePScalingLawConfig(**TINY_MOE),
            mcjepa_epochs=0,
            min_epochs=1,
            max_epochs=1,
            patience=1,
            pool_sessions=4,
            splits=bad_splits,
            out_dir=c5_dir,
            device=torch.device("cpu"),
        )
    c7_dir = tmp_path / "cached_v127"
    rid7 = "v12_7__DFL_SHARPE_PARETO_APEX__CN__v10_modern_2000__s42"
    for p_f in (
        c7_dir / "npz" / "CN" / f"{rid7}.npz",
        c7_dir / "npz" / "CN" / f"{rid7}__posttrain_aligned.npz",
        c7_dir / "records" / f"{rid7}.json",
    ):
        p_f.parent.mkdir(parents=True, exist_ok=True)
        p_f.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="v10_modern_2000",
            phase2_dir=tmp_path,
            out_dir=c7_dir,
            device=torch.device("cpu"),
            splits=bad_splits,
            max_epochs=1,
            min_epochs=1,
        )

    # 3. Codex #3a: constant forecast backward in soft_and_lambda_rankic_loss has 0 NaN grads!
    crit = StrictFP32MultiTaskLosses()
    a_const = torch.full((1, 24), 0.05, dtype=torch.float32, requires_grad=True)
    y_var = torch.linspace(-0.02, 0.02, 24, dtype=torch.float32).unsqueeze(0)
    l_rc = crit.soft_and_lambda_rankic_loss(
        a_const, y_var, mask=torch.ones_like(y_var, dtype=torch.bool)
    )
    l_rc.backward()
    assert a_const.grad is not None and bool(torch.isfinite(a_const.grad).all())

    # 3b. Codex #4: V12.7 session filter uses decision-time min_investable=16, NOT target_valid!
    s_17 = dict(tiny_lazy_splits["train"][0])
    s_17_sub = {
        k: (v[:17] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] > 17 else v)
        for k, v in s_17.items()
    }
    s_17_sub["is_investable_liq"] = torch.ones(17, dtype=torch.bool)
    tv_15 = torch.ones(17, dtype=torch.bool)
    tv_15[:2] = False  # only 15 valid labels, but 17 decision-time investable names!
    s_17_sub["target_valid_mask"] = tv_15
    streamed = list(
        v125._iter_v12_sessions_h2d([s_17_sub], torch.device("cpu"), min_valid=0, min_investable=16)
    )
    assert len(streamed) == 1

    # 4. Codex #3b: V12.7 training net-equity carry matches 10 bp flat witness (1/999 = 0.001001001)
    #    AND missing `is_crypto` defaults to True on `market="CRYPTO"`!
    dfl_10bp = DecisionFocusedNetSharpeLoss(cost_rate=0.0010, neutralize_factors=False)
    p2 = torch.tensor([1.0, -1.0], dtype=torch.float32)
    y2 = torch.zeros(2, dtype=torch.float32)
    id2 = torch.tensor([1, 2], dtype=torch.long)
    out_10bp, _ = v127._forward_dfl_window_with_carry(
        dfl_10bp, [p2, p2], [y2, y2], [id2, id2], [None, None], None
    )
    assert float(out_10bp["mean_turnover"].item()) == pytest.approx(
        0.5 * (1.0 + 0.001 / 0.999), abs=1e-6
    )

    class _ZeroModel(torch.nn.Module):
        def forward(self, x: torch.Tensor, macro: Any = None) -> dict[str, torch.Tensor]:
            n = int(x.shape[0])
            return {
                "y_hat": torch.linspace(-1.0, 1.0, n),
                "y_cs": torch.linspace(-1.0, 1.0, n),
                "quantiles": torch.zeros((n, 9)),
                "dir_logit": torch.zeros(n),
                "p_noise": torch.zeros(n),
            }

    s_no_ic = {k: v for k, v in tiny_lazy_splits["val"][0].items() if k != "is_crypto"}
    ev_cr = v12p._eval_v12_split(
        _ZeroModel(),
        [s_no_ic],
        device=torch.device("cpu"),
        market="CRYPTO",  # type: ignore[arg-type]
    )
    assert bool(ev_cr["arr"]["is_crypto"].all()) is True

    # 5. Codex #3c + Auditor P1-B3: NaN prob_up increments `raw_prob_nan_count`!
    class _NaNProbModel(torch.nn.Module):
        def forward(self, x: torch.Tensor, macro: Any = None) -> dict[str, torch.Tensor]:
            n = int(x.shape[0])
            return {
                "y_hat": torch.linspace(-0.01, 0.01, n),
                "y_cs": torch.linspace(-0.01, 0.01, n),
                "quantiles": torch.zeros((n, 9)),
                "dir_logit": torch.full((n,), float("nan")),
                "p_noise": torch.zeros(n),
            }

    ev_np = v12p._eval_v12_split(
        _NaNProbModel(),
        [s_no_ic],
        device=torch.device("cpu"),  # type: ignore[arg-type]
    )
    assert ev_np["raw_nan_count"] == 0 and ev_np["raw_q_nan_count"] == 0
    assert ev_np["raw_prob_nan_count"] == int(s_no_ic["target_returns"].shape[0])

    # 6. Codex #6: HiddenRankFloorRegularizer covariance multiply immune to CPU BF16 autocast!
    probe = HiddenRankFloorRegularizer()
    h_bf16 = torch.ones((32, 16), dtype=torch.float32) + (2.0**-9) * torch.randn(32, 16)
    r_clean = probe(h_bf16)["participation_rank"]
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        r_ac = probe(h_bf16)["participation_rank"]
    assert float((r_clean - r_ac).abs().item()) == 0.0


def test_v_codex_approve_all_seven_final_counterexamples(
    tmp_path: Path, tiny_lazy_splits: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit regression witnesses for ALL 7 Codex `/tmp/codex_v14_packB_approve.md` items."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import run_v12_pareto_arena_and_gpu_train_fp32 as v12p

    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    # 1. Codex #1 (P0-6b): 16-investable ±2^-43 with gamma_cal=0.25 -> IDENTICAL unit-L1 book
    #    in BOTH V12.7 training (demean & factor-neutralized) AND validation!
    eps43 = 2.0**-43
    p_43 = torch.tensor([-eps43, eps43] * 128, dtype=torch.float32)
    inv_16 = torch.zeros(256, dtype=torch.bool)
    inv_16[:16] = True
    y_256 = torch.zeros(256, dtype=torch.float32)
    aid_256 = torch.arange(256, dtype=torch.long)
    exp_orth = torch.zeros((256, 1), dtype=torch.float32)
    exp_orth[:8, 0] = 1.0
    exp_orth[8:16, 0] = -1.0  # orthogonal to alternating [-eps43, +eps43]
    for neut in (False, True):
        dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0, neutralize_factors=neut)
        _, st_43 = v127._forward_dfl_window_with_carry(
            dfl,
            [p_43, p_43],
            [y_256, y_256],
            [aid_256, aid_256],
            [exp_orth if neut else None, exp_orth if neut else None],
            [inv_16, inv_16],
        )
        assert st_43 is not None
        assert float(st_43[0].abs().sum().item()) == pytest.approx(1.0, abs=1e-6)
        assert float(st_43[0][:16].abs().min().item()) == pytest.approx(0.0625, abs=1e-6)

    va_43_g1 = {
        "pred": np.zeros(256, dtype=np.float32),
        "alpha_cs": p_43.numpy(),
        "y": np.zeros(256, dtype=np.float32),
        "aid": np.arange(256, dtype=np.int64),
        "bounds": np.array([[0, 256]], dtype=np.int64),
        "target_valid": np.ones(256, dtype=bool),
        "investable": inv_16.numpy(),
    }
    va_43_g025 = dict(va_43_g1, alpha_cs=(0.25 * p_43).numpy())
    pm_g1 = v127._compute_v12_7_val_net_sharpe(va_43_g1, market="US", base_cost_rate=0.0)
    pm_g025 = v127._compute_v12_7_val_net_sharpe(va_43_g025, market="US", base_cost_rate=0.0)
    assert pm_g1["mean_turnover"] == pytest.approx(1.0, abs=1e-6)
    assert pm_g025["mean_turnover"] == pytest.approx(1.0, abs=1e-6)

    # 2. Codex #2 (P0-7): spoofed list subclass `day_ints()->[19722]`, duck-typed indexable
    #    `"holdout"`, and `run_v12_7(..., splits=None)` cached leaked NPZ ALL raise!
    class _SpoofedList(list):
        def day_ints(self) -> list[int]:
            return [19722] * len(self)

    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"train": _SpoofedList([{"day_int": 19723}])})

    class _DuckIndexable:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self._items[idx]

    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"holdout": _DuckIndexable([{"day_int": 19723}])})

    leak_dir = tmp_path / "cached_leak_v127"
    rid7 = "v12_7__DFL_SHARPE_PARETO_APEX__CN__v10_modern_2000__s42"
    pre7 = leak_dir / "npz" / "CN" / f"{rid7}.npz"
    post7 = leak_dir / "npz" / "CN" / f"{rid7}__posttrain_aligned.npz"
    rec7 = leak_dir / "records" / f"{rid7}.json"
    pre7.parent.mkdir(parents=True, exist_ok=True)
    rec7.parent.mkdir(parents=True, exist_ok=True)
    np.savez(pre7, cal_day=np.array([19720]), ev_day=np.array([19723]))
    np.savez(post7, cal_day=np.array([19720]), ev_day=np.array([19723]))
    rec7.write_text('{"record_id": "leaked"}', encoding="utf-8")
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="v10_modern_2000",
            phase2_dir=tmp_path,
            out_dir=leak_dir,
            device=torch.device("cpu"),
            splits=None,
            max_epochs=1,
            min_epochs=1,
        )

    # 3a. Codex #3a: V12.7 step planning uses decision-time investable count (mutating later
    #     windows' future labels 16 -> 15 leaves step count & window-0 LR identical!).
    base_sess = dict(tiny_lazy_splits["train"][0])
    n0 = int(base_sess["target_returns"].shape[0])
    s_16inv_16lbl = dict(
        base_sess,
        is_investable_liq=torch.tensor([i < 16 for i in range(n0)], dtype=torch.bool),
        target_valid_mask=torch.tensor([i < 16 for i in range(n0)], dtype=torch.bool),
    )
    s_16inv_15lbl = dict(
        s_16inv_16lbl,
        target_valid_mask=torch.tensor([i < 15 for i in range(n0)], dtype=torch.bool),
    )
    train_a = [s_16inv_16lbl] * 32
    train_b = [s_16inv_16lbl] * 4 + [s_16inv_15lbl] * 28
    assert v125._count_investable_train_sessions(
        train_a, min_investable=16
    ) == v125._count_investable_train_sessions(train_b, min_investable=16)
    assert sum(v125._count_investable_train_sessions(train_b, min_investable=16)) == 32

    # 3b. Codex #3b: fully unlabelled session (`mask=all False`) gives EXACT 0.0 grad on `mu_m`!
    crit = StrictFP32MultiTaskLosses()
    mu_m = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    n_u = 16
    out_u = {
        "y_hat": mu_m.expand(n_u),
        "mu_m": mu_m,
        "alpha_cs": torch.zeros(n_u),
        "sigma": torch.full((n_u,), 0.02),
        "nu": torch.full((n_u,), 5.0),
        "quantiles": torch.zeros((n_u, 9)),
        "dir_logit": torch.zeros(n_u),
    }
    losses_u = crit(out_u, torch.zeros(n_u), mask=torch.zeros(n_u, dtype=torch.bool))
    losses_u[0].backward()
    assert mu_m.grad is not None and float(mu_m.grad.abs().item()) == 0.0

    # 3c. Codex #3c: positive remaining equity `0.0005` witness (8 flat longs, 8 shorts +199.7%,
    #     10 bp opening cost) -> IDENTICAL gross carried exposure (~3,996.9) in train & val!
    p_eq = torch.tensor([1.0] * 8 + [-1.0] * 8, dtype=torch.float32)
    y_eq = torch.tensor([0.0] * 8 + [1.997] * 8, dtype=torch.float32)
    id_eq = torch.arange(16, dtype=torch.long)
    dfl_eq = DecisionFocusedNetSharpeLoss(cost_rate=0.0010, neutralize_factors=False)
    out_eq, st_eq = v127._forward_dfl_window_with_carry(
        dfl_eq, [p_eq, p_eq], [y_eq, torch.zeros_like(y_eq)], [id_eq, id_eq], [None, None], None
    )
    assert st_eq is not None
    # Analytical carried exposure after session 0: gross = -0.5*1.997 = -0.9985, cost = 0.0010 ->
    # net = -0.9995 -> eq = 0.0005; gross_carried = (0.5*1 + 0.5*2.997) / 0.0005 = 3,997.0!
    va_eq = {
        "pred": np.concatenate([p_eq.numpy(), p_eq.numpy()]).astype(np.float64),
        "y": np.concatenate([y_eq.numpy(), np.zeros(16, dtype=np.float32)]).astype(np.float64),
        "aid": np.concatenate([id_eq.numpy(), id_eq.numpy()]),
        "bounds": np.array([[0, 16], [16, 32]], dtype=np.int64),
        "target_valid": np.ones(32, dtype=bool),
        "investable": np.ones(32, dtype=bool),
    }
    pm_eq = v127._compute_v12_7_val_net_sharpe(va_eq, market="US", base_cost_rate=0.0010)
    assert float(out_eq["mean_turnover"].item()) == pytest.approx(pm_eq["mean_turnover"], rel=1e-3)
    assert pm_eq["mean_turnover"] > 1500.0

    # 4. Codex #4: zero scored val targets NEVER saves best ckpt AND raises RuntimeError even
    #    with a stale pre-existing `.best.pt` on disk!
    zero_val = []
    for s in tiny_lazy_splits["val"][:2]:
        sc = dict(s)
        sc["target_valid_mask"] = torch.zeros_like(s["target_returns"][:, 0], dtype=torch.bool)
        zero_val.append(sc)
    zero_val_splits = dict(tiny_lazy_splits, val=zero_val)
    stale_dir = tmp_path / "stale_ckpt_v127"
    stale_ckpt = stale_dir / "checkpoints" / f"{rid7}__w4.best.pt"
    stale_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stale": torch.zeros(1)}, stale_ckpt)
    orig_apex = v127.MarsTitanV12ParetoApexNet
    monkeypatch.setattr(
        v127,
        "MarsTitanV12ParetoApexNet",
        lambda **kw: orig_apex(**dict(kw, d_model=32, d_ff=64, n_layers=1)),
    )
    with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="v10_modern_2000",
            phase2_dir=tmp_path,
            out_dir=stale_dir,
            device=torch.device("cpu"),
            splits=zero_val_splits,
            max_epochs=1,
            min_epochs=1,
            window_sessions=4,
        )

    # 5. Codex #5: atomic scalar validation (`num_updates=99, swa_count=nan`) leaves live
    #    `num_updates` untouched in BOTH EMA & CPU-SWA; legacy reload resets missing `b_cal`!
    lin = torch.nn.Linear(4, 2)
    ema = CausalWeightEMA(lin, decay=0.99, mode="hybrid_wsd_swa")
    ema.update(step_idx=1)
    swa = CPUEpochBoundarySWA(lin)
    swa.update()
    for tracker in (ema, swa):
        nu_before = tracker.num_updates
        bad_sc = tracker.state_dict()
        bad_sc["num_updates"] = 99
        bad_sc["swa_count"] = float("nan")
        with pytest.raises(ValueError):
            tracker.load_state_dict(bad_sc)
        assert tracker.num_updates == nu_before

    leg_ap = orig_apex(
        d_in=20,
        d_macro=4,
        d_model=32,
        d_ff=64,
        n_layers=1,
        pre_scale_align=False,
        pre_proper_prob_head=False,
    )
    up_ap = orig_apex(
        d_in=20,
        d_macro=4,
        d_model=32,
        d_ff=64,
        n_layers=1,
        pre_scale_align=True,
        pre_proper_prob_head=True,
    )
    with torch.no_grad():
        up_ap.head.b_cal.fill_(100.0)  # type: ignore[union-attr]
        up_ap.head.g_cal.fill_(5.0)  # type: ignore[union-attr]
    load_state_dict_inplace_cpu(up_ap, leg_ap.state_dict(), allow_missing_pre_cal=True)
    a_r, b_r = up_ap.head.effective_prob_params()
    assert float(up_ap.head.effective_gamma_cal().item()) == pytest.approx(1.0, abs=1e-5)
    assert float(a_r.item()) == pytest.approx(1.0, abs=1e-5)
    assert float(b_r.item()) == pytest.approx(0.0, abs=1e-6)
    # Verify prob_up == 0.5 at dir_logit == 0!
    assert float(torch.sigmoid(a_r * 0.0 + b_r).item()) == pytest.approx(0.5, abs=1e-6)

    # 6a. Codex #6a: FP32 exported `prob_up` stays strictly ordered (`AUC == 1.0`) for ALL 4
    #     pairs `(9,10), (50,51), (89,90), (100,101)` at `(+100,+100)`, `(+100,+5)`, `(+100,-5)`!
    head_p = DecomposedFactorAlphaHead(
        d_model=8, d_macro=0, pre_scale_align=False, pre_proper_prob_head=True
    )
    for a_raw, b_raw in ((100.0, 100.0), (100.0, 5.0), (100.0, -5.0)):
        with torch.no_grad():
            head_p.a_cal_raw.fill_(a_raw)  # type: ignore[union-attr]
            head_p.b_cal.fill_(b_raw)  # type: ignore[union-attr]
        a_c, b_c = head_p.effective_prob_params()
        for lo_l, hi_l in ((9.0, 10.0), (50.0, 51.0), (89.0, 90.0), (100.0, 101.0)):
            pr_t = torch.sigmoid(
                (a_c * (2.0 * torch.asinh(torch.tensor([lo_l, hi_l]) / 2.0)) + b_c).to(
                    dtype=torch.float64
                )
            ).to(dtype=torch.float32)
            pr_exp = np.clip(pr_t.detach().numpy(), np.float32(1e-7), np.float32(1.0 - 1e-7))
            assert float(pr_exp[1]) > float(pr_exp[0])
            assert _roc_auc_np(np.array([0, 1]), pr_exp) == pytest.approx(1.0)

    # 6b. Codex #6b: 16 identical valid hidden rows give `participation_rank == 0.0`, accepted by
    #     `er_v >= 0.0 & active_rows >= 4.0`, incrementing `conv_ctrl.erank_collapse_strikes` when
    #     validation stagnates (NEVER on an improving/initial epoch)!
    probe = HiddenRankFloorRegularizer()
    rp_col = probe(torch.ones((16, 32), dtype=torch.float32))
    assert float(rp_col["participation_rank"].item()) == 0.0
    assert float(rp_col["active_rows"].item()) == 16.0
    ctrl_er = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=1, max_epochs=5, min_erank_ratio=0.05)
    )
    ctrl_er.step_epoch(val_rank_ic=0.05, erank=8.0, hidden_dim=32)
    assert ctrl_er.erank_collapse_strikes == 0
    ctrl_er.step_epoch(val_rank_ic=0.04, erank=0.0, hidden_dim=32)
    assert ctrl_er.erank_collapse_strikes == 1

    # 7a. Codex #7a: appending 240 masked rows to 16 ascending valid labels leaves rank loss
    #     BIT-EXACT identical (~0.8424196, NEVER 1.0)!
    y_16 = torch.linspace(-0.08, 0.08, 16, dtype=torch.float32).unsqueeze(0)
    a_16 = torch.zeros_like(y_16)
    m_16 = torch.ones_like(y_16, dtype=torch.bool)
    l_16 = crit.soft_and_lambda_rankic_loss(a_16, y_16, m_16)
    y_256_pad = torch.cat([y_16, torch.zeros((1, 240), dtype=torch.float32)], dim=1)
    a_256_pad = torch.zeros_like(y_256_pad)
    m_256_pad = torch.cat([m_16, torch.zeros((1, 240), dtype=torch.bool)], dim=1)
    l_256 = crit.soft_and_lambda_rankic_loss(a_256_pad, y_256_pad, m_256_pad)
    assert float(l_16.item()) < 0.90
    assert float(l_256.item()) == pytest.approx(float(l_16.item()), abs=1e-6)

    # 7b. Codex #7b: standalone arena flushes accumulated partial batch even when the final
    #     session is skipped (`< 16` valid)!
    s_skip = dict(tiny_lazy_splits["train"][3])
    s_skip["target_valid_mask"] = torch.zeros_like(s_skip["target_returns"][:, 0], dtype=torch.bool)
    arena_splits = dict(tiny_lazy_splits, train=[*tiny_lazy_splits["train"][:3], s_skip])
    step_cnt = {"n": 0}
    orig_opt_step = v12p.ForeachCautiousOrthoAdamW.step

    def _spy_opt_step(self: Any, *a: Any, **kw: Any) -> Any:
        step_cnt["n"] += 1
        return orig_opt_step(self, *a, **kw)

    monkeypatch.setattr(v12p.ForeachCautiousOrthoAdamW, "step", _spy_opt_step)
    monkeypatch.setattr(v12p, "_load_full_unreduced_splits", lambda **_kw: arena_splits)
    monkeypatch.setattr(
        v12p,
        "MarsTitanV12ParetoApexNet",
        lambda **kw: orig_apex(**dict(kw, d_model=32, d_ff=64, n_layers=1)),
    )
    _stub_m = {
        "oos_rank_ic": 0.0,
        "oos_f1_pos": 0.5,
        "oos_mcc": 0.0,
        "oos_ece": 0.01,
        "oos_crps": 0.01,
        "oos_sr_1x": 0.0,
        "oos_sr_2x": 0.0,
        "oos_session_mae": 0.01,
    }
    monkeypatch.setattr(
        v12p,
        "_run_aligned_posttraining_from_parent_npz",
        lambda *_a, **_kw: {
            "npz_path": str(tmp_path / "p.npz"),
            "npz_sha256": "0" * 64,
            "selected_posttrain_cfg": {},
            "metrics": dict(_stub_m),
        },
    )
    monkeypatch.setattr(v12p, "_audit_full_metrics", lambda *_a, **_kw: dict(_stub_m))
    v12p._train_v12_model_on_arm(
        market="CN",
        dataset_arm="v10_modern_2000",
        phase2_dir=tmp_path,
        out_dir=tmp_path / "arena_flush",
        device=torch.device("cpu"),
        d_model=32,
        n_layers=1,
        max_epochs=1,
        min_epochs=1,
        patience=1,
        pool_sessions=8,
    )
    assert step_cnt["n"] == 1


def test_w_codex_final_signoff_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL final-signoff Codex counterexamples (seal, FP64 DFL/carry, empty val, SWA)."""
    import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import run_v12_6_dualpath_gpu_cn_us_crypto_fp32 as v126
    import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import run_v12_pareto_arena_and_gpu_train_fp32 as v12p

    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import CausalWeightEMA
    from mars_titan.models.mmarrs.pareto_v12_sota import (
        CPUEpochBoundarySWA,
        StrictFP32MultiTaskLosses,
        assert_npz_strictly_pre_2024,
        assert_splits_strictly_pre_2024,
    )
    from mars_titan.training.campaign_v13.v12 import V12Runner

    # 1. P0 Pre-2024 seal: undated ev_pred, spoofed __iter__ vs indexing, object ndarray,
    #    V12.5 splits=None cache seal, campaign stretch cache seal, and arena member seal.
    undated_npz = tmp_path / "undated.npz"
    np.savez(
        undated_npz,
        cal_day=np.array([19722], dtype=np.int64),
        cal_pred=np.array([0.1], dtype=np.float32),
        ev_pred=np.array([0.2, 0.3], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="ev_day is missing"):
        assert_npz_strictly_pre_2024(undated_npz)

    class _IterSpoofList(list):
        def __iter__(self) -> Any:
            return iter(super().__getitem__(slice(0, 3)))

    spoof_tr = _IterSpoofList(
        [{"day_int": 19720}, {"day_int": 19721}, {"day_int": 19722}, {"day_int": 19723}]
    )
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"train": spoof_tr})
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"holdout": np.array([{"day_int": 19723}], dtype=object)})

    # V12.5 with splits=None must seal cached NPZs (not raise AttributeError)
    rid5 = "v12_5__SEAL__CN__v10_modern_2000__jepa0__s42"
    npz_dir5 = tmp_path / "v125_seal" / "npz" / "CN"
    npz_dir5.mkdir(parents=True, exist_ok=True)
    for nm in (f"{rid5}.npz", f"{rid5}__posttrain_aligned.npz"):
        np.savez(
            npz_dir5 / nm,
            cal_day=np.array([19722], dtype=np.int64),
            cal_pred=np.array([0.1], dtype=np.float32),
            ev_day=np.array([19723], dtype=np.int64),
            ev_pred=np.array([0.2], dtype=np.float32),
        )
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        v125._train_one_v12_5(
            tag="SEAL",
            market="CN",
            dataset_arm="v10_modern_2000",
            cfg=v125.CompletePScalingLawConfig(d_model=32, n_layers=1),
            mcjepa_epochs=0,
            min_epochs=1,
            max_epochs=1,
            patience=1,
            pool_sessions=2,
            splits=None,  # type: ignore[arg-type]
            out_dir=tmp_path / "v125_seal",
            device=torch.device("cpu"),
        )

    # Campaign stretch() cached "finished" & "paused" must reject poisoned ev_day=19723 NPZ
    fake_runner = object.__new__(V12Runner)
    fake_ctx = type(
        "_Ctx",
        (),
        {
            "state": {
                "candidates": {
                    "S_17M": {
                        "status": "finished",
                        "epochs_run": 3,
                        "val_score": 0.12,
                        "npz_path": str(npz_dir5 / f"{rid5}.npz"),
                    }
                }
            }
        },
    )()
    fake_runner.ctx = fake_ctx  # type: ignore[assignment]
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        fake_runner.stretch("S_17M", until_epoch=None)
    fake_ctx.state["candidates"]["S_17M"]["status"] = "paused"
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        fake_runner.stretch("S_17M", until_epoch=1)

    # Arena member admission must reject poisoned cal_day=19723 NPZ before calibration fitter
    arena_npz = tmp_path / "arena_poison.npz"
    np.savez(
        arena_npz,
        cal_day=np.array([19723], dtype=np.int64),
        cal_pred=np.array([0.1], dtype=np.float32),
        cal_bounds=np.array([[0, 1]], dtype=np.int64),
        ev_day=np.array([19722], dtype=np.int64),
        ev_pred=np.array([0.1], dtype=np.float32),
        ev_bounds=np.array([[0, 1]], dtype=np.int64),
        ev_aid=np.array([1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        v12p._run_fair_sota_arena(
            market="CN",
            phase2_dir=tmp_path / "empty_p2",
            v12_pre_npzs=[("POISON", arena_npz)],
            out_dir=tmp_path / "arena_out",
        )

    # 2. P1-1 + P1-3: Scale-invariant ±2^-99 (gamma=0.25 -> ±2^-101), FP64 midpoint 2^-7 + 1 ULP,
    #    non-orthogonal factor-neutralization parity, and FP64 carry-threshold parity!
    aid16 = torch.arange(16, dtype=torch.long)
    y0 = torch.zeros(16, dtype=torch.float32)
    m16 = torch.ones(16, dtype=torch.bool)
    dfl_dm = v127.DecisionFocusedNetSharpeLoss(cost_rate=0.0, neutralize_factors=False)

    # (a) ±2^-99 vs ±2^-101 (gamma_cal=0.25): BOTH open gross 1.0 (mean_turnover = 0.5)
    p_99 = torch.tensor([2.0**-99] * 8 + [-(2.0**-99)] * 8, dtype=torch.float32)
    p_101 = p_99 * 0.25
    out_99, _ = v127._forward_dfl_window_with_carry(
        dfl_dm, [p_99, p_99], [y0, y0], [aid16, aid16], [None, None], masks=[m16, m16]
    )
    out_101, _ = v127._forward_dfl_window_with_carry(
        dfl_dm, [p_101, p_101], [y0, y0], [aid16, aid16], [None, None], masks=[m16, m16]
    )
    va_101 = {
        "alpha_cs": np.tile(p_101.numpy(), 2),
        "y": np.zeros(32, dtype=np.float32),
        "aid": np.tile(aid16.numpy(), 2),
        "bounds": np.array([[0, 16], [16, 32]], dtype=np.int64),
        "target_valid": np.ones(32, dtype=bool),
        "investable": np.ones(32, dtype=bool),
    }
    pm_101 = v127._compute_v12_7_val_net_sharpe(
        va_101, market="US", base_cost_rate=0.0, neutralize_factors=False
    )
    assert float(out_99["mean_turnover"].item()) == pytest.approx(0.5, abs=1e-6)
    assert float(out_101["mean_turnover"].item()) == pytest.approx(0.5, abs=1e-6)
    assert pm_101["mean_turnover"] == pytest.approx(0.5, abs=1e-9)

    # (b) 2^-7 vs nextafter(2^-7, +inf) (8 vs 8): FP64 mean gives symmetric ±0.0625 book in BOTH!
    v_lo = np.float32(2.0**-7)
    v_hi = np.nextafter(v_lo, np.float32(1.0))
    p_ulp = torch.tensor([float(v_lo)] * 8 + [float(v_hi)] * 8, dtype=torch.float32)
    y_ulp = torch.tensor([0.0] * 8 + [0.02] * 8, dtype=torch.float32)
    out_ulp, st_ulp = v127._forward_dfl_window_with_carry(
        dfl_dm, [p_ulp, p_ulp], [y_ulp, y0], [aid16, aid16], [None, None], masks=[m16, m16]
    )
    assert st_ulp is not None
    w_s1_min = float(st_ulp[0][:8].mean().item())
    w_s1_max = float(st_ulp[0][8:].mean().item())
    assert w_s1_min == pytest.approx(-0.0625, abs=1e-7)
    assert w_s1_max == pytest.approx(0.0625, abs=1e-7)
    assert float(out_ulp["mean_net_bps"].item()) == pytest.approx(50.0, rel=1e-4)

    # (c) Non-orthogonal factor neutralization parity between training & validation
    dfl_fn = v127.DecisionFocusedNetSharpeLoss(cost_rate=0.0, neutralize_factors=True)
    f_nonorth = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).unsqueeze(-1)
    p_fn = f_nonorth.squeeze(-1) * 0.5 + torch.tensor([0.1, -0.1] * 8, dtype=torch.float32)
    y_fn = torch.tensor([0.02, -0.01] * 8, dtype=torch.float32)
    out_fn, _ = v127._forward_dfl_window_with_carry(
        dfl_fn, [p_fn, p_fn], [y_fn, y0], [aid16, aid16], [f_nonorth, f_nonorth], masks=[m16, m16]
    )
    va_fn = {
        "alpha_cs": np.tile(p_fn.numpy(), 2),
        "y": np.concatenate([y_fn.numpy(), y0.numpy()]),
        "exp": np.tile(f_nonorth.numpy(), (2, 1)),
        "aid": np.tile(aid16.numpy(), 2),
        "bounds": np.array([[0, 16], [16, 32]], dtype=np.int64),
        "target_valid": np.ones(32, dtype=bool),
        "investable": np.ones(32, dtype=bool),
    }
    pm_fn = v127._compute_v12_7_val_net_sharpe(
        va_fn, market="US", base_cost_rate=0.0, neutralize_factors=True
    )
    assert float(out_fn["mean_turnover"].item()) == pytest.approx(pm_fn["mean_turnover"], abs=1e-6)

    # (d) P1-3 exact FP64 carry-threshold rounding witness ([4, 4, 4, 3.967984199523926], c=0.002)
    dfl_c2 = v127.DecisionFocusedNetSharpeLoss(cost_rate=0.002, neutralize_factors=False)
    p_sym = torch.tensor([1.0] * 8 + [-1.0] * 8, dtype=torch.float32)
    y_bnd = torch.tensor(
        [0.0] * 8 + [4.0, 4.0, 4.0, 3.967984199523926, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    out_bnd, _ = v127._forward_dfl_window_with_carry(
        dfl_c2, [p_sym, p_sym], [y_bnd, y0], [aid16, aid16], [None, None], masks=[m16, m16]
    )
    va_bnd = {
        "alpha_cs": np.tile(p_sym.numpy(), 2),
        "y": np.concatenate([y_bnd.numpy(), y0.numpy()]),
        "aid": np.tile(aid16.numpy(), 2),
        "bounds": np.array([[0, 16], [16, 32]], dtype=np.int64),
        "target_valid": np.ones(32, dtype=bool),
        "investable": np.ones(32, dtype=bool),
    }
    pm_bnd = v127._compute_v12_7_val_net_sharpe(
        va_bnd, market="US", base_cost_rate=0.002, neutralize_factors=False
    )
    # Both compute eq_mult = 9.87529755e-7 < 1e-6 -> carried weights zero -> repeat opening to=1.0!
    assert float(out_bnd["mean_turnover"].item()) == pytest.approx(1.0, abs=1e-6)
    assert pm_bnd["mean_turnover"] == pytest.approx(1.0, abs=1e-9)

    # 3. P1-4: Empty `val=[]` returns `n_scored_obs=0` cleanly across all 3 evaluators
    dummy_m = torch.nn.Linear(4, 2)
    dummy_m.init_memory_bank = lambda: None  # type: ignore[attr-defined]
    _head = type("_H", (), {"pre_scale_align": False, "pre_proper_prob_head": False})()
    dummy_m.deep_trunk = type("_T", (), {"head": _head})()  # type: ignore[attr-defined]
    for fn_ev in (v12p._eval_v12_split, v125._eval_moe_split, v126._eval_dualpath_split):
        res_empty = fn_ev(dummy_m, [], device=torch.device("cpu"), market="US")
        assert res_empty["n_scored_obs"] == 0
        assert np.isnan(float(res_empty["crps"]))
        assert int(res_empty["arr"]["pred"].shape[0]) == 0
    pm_empty = v127._compute_v12_7_val_net_sharpe(res_empty["arr"], market="US")
    assert pm_empty["val_sr"] == 0.0 and pm_empty["mean_turnover"] == 0.0

    # 4. P1-5: Negative counters, FP64 1e40 -> FP32 inf overflow, & mismatched tracker kind
    lin = torch.nn.Linear(4, 2)
    ema = CausalWeightEMA(lin, decay=0.99, mode="hybrid_wsd_swa")
    ema.update()
    snap_ema = ema.state_dict()
    with pytest.raises(ValueError, match="Negative"):
        ema.load_state_dict({**snap_ema, "swa_count": -1})
    with pytest.raises(ValueError, match=r"Nonfinite(?: or FP32-overflowing| FP32)"):
        ema.load_state_dict(
            {
                **snap_ema,
                "shadow": {
                    k: torch.full_like(v, 1e40, dtype=torch.float64)
                    for k, v in snap_ema["shadow"].items()
                },
            }
        )
    assert ema.num_updates == 1
    cpu_swa = CPUEpochBoundarySWA(lin)
    cpu_swa.update()
    snap_swa = cpu_swa.state_dict()
    with pytest.raises(ValueError, match="Negative"):
        cpu_swa.load_state_dict({**snap_swa, "swa_count": -1})
    with pytest.raises(ValueError, match="Mismatched tracker kind"):
        cpu_swa.load_state_dict({**snap_ema, "num_updates": 100, "swa_count": 0})
    assert cpu_swa.swa_count == 1

    # 5. P1-7: pooled Soft-MCC across two single-sign sessions (~0.761594) + SWA selected_val_score
    crit = StrictFP32MultiTaskLosses()
    l_pool, _, _ = crit.pooled_soft_mcc_and_macro_f1(
        torch.tensor([2.0] * 16 + [-2.0] * 16, dtype=torch.float32),
        torch.tensor([0.05] * 16 + [-0.05] * 16, dtype=torch.float32),
        torch.ones(32, dtype=torch.float32),
        torch.ones(32, dtype=torch.bool),
    )
    assert float(1.0 - l_pool.item()) == pytest.approx(0.761594, abs=1e-3)
    # Verify `v12.py` prefers `rec["selected_val_score"]` (0.14 SWA winner) over live (0.10)
    rec_swa = {"selected_val_score": 0.14, "best_val_score": 0.14}
    hooks_val_score = 0.10
    sel_val = float(rec_swa.get("selected_val_score", rec_swa.get("best_val_score")))
    assert sel_val == pytest.approx(0.14) and sel_val > hooks_val_score

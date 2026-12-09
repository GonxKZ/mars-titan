"""Bare-metal V14 performance, strict IEEE FP32 parity, zero-sync, and triple-arch tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mars_titan.calibration.pareto_conformal_alignment_v12 import (
    GPAlphaDecayEnsembleStacker,
    ParetoConformalPostTrainingAligner,
    _FastParetoGridEvaluator,
    _PrecomputedCSPanel,
)
from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions
from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
    DecisionFocusedNetSharpeLoss,
    differentiable_asset_turnover,
    differentiable_factor_neutralize_fp32,
    differentiable_unit_l1_weights,
)
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import CrossSectionalJEPAPretrainer
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    MarsTitan3MemConfig,
    MarsTitanThreeMemoryV3,
    _TabMSkipBranch,
)
from mars_titan.models.mmarrs.model import MMARRSConfig, MMARRSTitan, _TabMTechnicalSkip
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
    CompletePScalingLawConfig,
    DeepSeekAuxFreeSparseMoELayer,
    FactoredCautiousAdamWFP32,
    MarsTitanScalableMoELoopNet,
    MCJEPAPretrainerV12,
)
from mars_titan.models.rivals_v13.data import CausalWindowBuilder, SessionFeatures
from mars_titan.training.campaign_v13 import kernel_gate as KG
from mars_titan.training.campaign_v13 import launcher as L
from mars_titan.training.campaign_v13 import worker as W
from mars_titan.training.campaign_v13.sessions import (
    PrefetchSessions,
    plan_sessions,
    worst_case_session,
)
from mars_titan.training.campaign_v13.telemetry import (
    RotatingJsonlGz,
    StepTelemetry,
    read_stream,
)


def _naive_tabm_forward(mod: torch.nn.Module, tech_x: torch.Tensor) -> torch.Tensor:
    xn = mod.in_norm(tech_x)
    x_k = xn.unsqueeze(-2) * mod.r_in.to(dtype=xn.dtype).view(
        *([1] * (xn.ndim - 1)), mod.n_members, -1
    )
    h_k = F.silu(mod.fc1(x_k)) * mod.s_mid.to(dtype=xn.dtype).view(
        *([1] * (xn.ndim - 1)), mod.n_members, -1
    )
    out = mod.fc2(h_k).mean(dim=-2)
    return mod.skip_scale.to(dtype=xn.dtype) * out


@pytest.mark.parametrize("shape", [(64, 128), (3, 32, 128)])
@pytest.mark.parametrize("cls", [_TabMTechnicalSkip, _TabMSkipBranch])
def test_tabm_factored_gemm_exact_fp32_fwd_and_bwd_parity(
    cls: type[torch.nn.Module], shape: tuple[int, ...]
) -> None:
    torch.manual_seed(17)
    mod_a = cls(in_dim=128, hidden_dim=64, n_members=8)
    mod_b = cls(in_dim=128, hidden_dim=64, n_members=8)
    mod_b.load_state_dict(mod_a.state_dict())

    x_a = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    w_up = torch.randn(*shape[:-1], 64, dtype=torch.float32)

    y_a = mod_a(x_a)
    y_b = _naive_tabm_forward(mod_b, x_b)
    torch.testing.assert_close(y_a, y_b, atol=1e-5, rtol=1e-5)

    (y_a * w_up).sum().backward()
    (y_b * w_up).sum().backward()
    assert x_a.grad is not None and x_b.grad is not None
    torch.testing.assert_close(x_a.grad, x_b.grad, atol=1e-5, rtol=1e-5)
    for (na, pa), (nb, pb) in zip(mod_a.named_parameters(), mod_b.named_parameters(), strict=True):
        assert na == nb and pa.grad is not None and pb.grad is not None
        torch.testing.assert_close(pa.grad, pb.grad, atol=1e-5, rtol=1e-5)


def test_gaussian_rank_active_cols_bit_exact_and_model_buffer_non_persistent() -> None:
    torch.manual_seed(23)
    x = torch.randn(96, 60, dtype=torch.float32)
    # 36 session-constant broadcast columns + ties + NaNs
    x[:, 24:] = torch.randn(1, 36, dtype=torch.float32).expand(96, 36)
    x[0:5, 3] = 1.25
    x[10, 7] = float("nan")
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[12, 2] = False
    active = torch.arange(24, dtype=torch.long)

    ref = gaussian_rank_features(x, mask=mask, clip_val=8.0)
    fast = gaussian_rank_features(x, mask=mask, clip_val=8.0, active_cols=active)
    assert torch.equal(ref, fast)

    # 3D [T, N, F] parity
    x3 = torch.stack([x, x * 0.5 + 0.1], dim=0)
    m3 = torch.stack([mask, mask], dim=0)
    assert torch.equal(
        gaussian_rank_features(x3, mask=m3, clip_val=8.0),
        gaussian_rank_features(x3, mask=m3, clip_val=8.0, active_cols=active),
    )

    # Non-persistent buffer on MMARRSTitan & MarsTitanThreeMemoryV3 must NOT alter state_dict keys
    m1 = MMARRSTitan(MMARRSConfig(hidden_dim=32, physics_dim=60, use_dual_level_rank_input=True))
    keys_before = set(m1.state_dict().keys())
    m1.set_physics_rank_cols(active)
    assert set(m1.state_dict().keys()) == keys_before

    m2 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(hidden_dim=32, physics_dim=60, use_dual_level_rank_input=True)
    )
    keys_before_2 = set(m2.state_dict().keys())
    m2.set_physics_rank_cols(active)
    assert set(m2.state_dict().keys()) == keys_before_2


def _naive_factored_cautious_step(
    params: list[torch.nn.Parameter],
    state: dict[int, dict[str, Any]],
    *,
    lr: float,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    wd: float = 1e-3,
) -> None:
    with torch.no_grad():
        for idx, p in enumerate(params):
            if p.grad is None:
                continue
            g = p.grad.float()
            if not torch.isfinite(g).all():
                continue
            st = state.setdefault(idx, {})
            if not st:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                if p.ndim >= 2 and min(p.shape) >= 32:
                    st["factored"] = True
                    st["v_row"] = torch.zeros(p.shape[:-1], device=p.device, dtype=torch.float32)
                    st["v_col"] = torch.zeros(
                        p.shape[:-2] + (p.shape[-1],), device=p.device, dtype=torch.float32
                    )
                else:
                    st["factored"] = False
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            st["step"] += 1
            step_i = int(st["step"])
            m = st["exp_avg"]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            c_mask = (m * g > 0.0).float()
            c_scale = c_mask.mean().clamp_min(1e-3)
            m_caut = m * (c_mask / c_scale)
            g2 = g.square()
            if st["factored"]:
                vr, vc = st["v_row"], st["v_col"]
                vr.mul_(b2).add_(g2.mean(dim=-1), alpha=1.0 - b2)
                vc.mul_(b2).add_(g2.mean(dim=-2), alpha=1.0 - b2)
                r_mean = vr.mean(dim=-1, keepdim=True).clamp_min(1e-12)
                v_hat = (vr.unsqueeze(-1) * vc.unsqueeze(-2)) / r_mean.unsqueeze(-1)
            else:
                v = st["exp_avg_sq"]
                v.mul_(b2).add_(g2, alpha=1.0 - b2)
                v_hat = v
            bc1 = 1.0 - b1**step_i
            bc2 = 1.0 - b2**step_i
            denom = (v_hat / bc2).sqrt().add_(eps)
            if wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.addcdiv_(m_caut, denom, value=-lr / bc1)


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_factored_cautious_adamw_exact_parity_and_nan_skip(device_str: str) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device_str)
    torch.manual_seed(31)
    p_fast = [
        torch.nn.Parameter(torch.randn(64, 48, device=dev)),
        torch.nn.Parameter(torch.randn(48, 32, device=dev)),
        torch.nn.Parameter(torch.randn(48, device=dev)),
    ]
    p_ref = [torch.nn.Parameter(p.detach().clone()) for p in p_fast]
    opt = FactoredCautiousAdamWFP32(p_fast, lr=2e-3, weight_decay=1e-2)
    ref_state: dict[int, dict[str, Any]] = {}

    for step_i in range(5):
        for pf, pr in zip(p_fast, p_ref, strict=True):
            g = torch.randn_like(pf) * 0.2
            if step_i == 3 and pf.ndim == 1:
                g[0] = float("nan")
            pf.grad = g.clone()
            pr.grad = g.clone()
        opt.step()
        _naive_factored_cautious_step(p_ref, ref_state, lr=2e-3, wd=1e-2)

    for pf, pr in zip(p_fast, p_ref, strict=True):
        torch.testing.assert_close(pf.detach(), pr.detach(), atol=1e-5, rtol=1e-5)


def test_dfl_forward_window_zero_sync_and_exact_masked_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(41)
    dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0018, neutralize_factors=True)
    w_len, n = 6, 64
    base_p = [torch.randn(n, dtype=torch.float32) for _ in range(w_len)]
    ys = [torch.randn(n, dtype=torch.float32) * 0.02 for _ in range(w_len)]
    aids = [torch.arange(t * 4, t * 4 + n, dtype=torch.int64) for t in range(w_len)]
    exps = [torch.randn(n, 4, dtype=torch.float32) for _ in range(w_len)]
    masks = [torch.rand(n) > 0.15 for _ in range(w_len)]

    # Reference boolean-indexed computation
    ref_p = [p.clone().requires_grad_(True) for p in base_p]
    ref_rets = []
    w_prev = None
    aid_prev = None
    for i in range(w_len):
        m = masks[i]
        a = differentiable_factor_neutralize_fp32(ref_p[i][m], exps[i][m])
        w = differentiable_unit_l1_weights(a)
        to = differentiable_asset_turnover(w, aids[i][m], w_prev, aid_prev)
        ref_rets.append((w * ys[i][m]).sum() - dfl.cost_rate * to)
        w_prev, aid_prev = w, aids[i][m]
    r_v = torch.stack(ref_rets)
    mu = r_v.mean()
    sd = torch.sqrt(r_v.var(unbiased=False) + (2e-3) ** 2)
    sharpe_r = 10.0 * torch.tanh((mu / sd) / 10.0)
    dn = torch.clamp(-r_v, min=0.0)
    dn_sd = torch.sqrt((dn * dn).mean() + (2e-3) ** 2)
    sortino_r = 10.0 * torch.tanh((mu / dn_sd) / 10.0)
    ref_loss = -sharpe_r - dfl.sortino_weight * sortino_r - dfl.return_weight * mu
    ref_loss.backward()

    # Zero-sync masked forward_window
    syncs: list[str] = []
    real_item = torch.Tensor.item
    real_nonzero = torch.Tensor.nonzero
    monkeypatch.setattr(
        torch.Tensor, "item", lambda self: (syncs.append("item"), real_item(self))[1]
    )
    monkeypatch.setattr(
        torch.Tensor,
        "nonzero",
        lambda self, *a, **kw: (syncs.append("nonzero"), real_nonzero(self, *a, **kw))[1],
    )
    fast_p = [p.clone().requires_grad_(True) for p in base_p]
    out = dfl.forward_window(fast_p, ys, aids, exps, masks)
    out["loss"].backward()
    assert syncs == []
    torch.testing.assert_close(out["loss"], ref_loss, atol=1e-5, rtol=1e-5)
    for fp, rp in zip(fast_p, ref_p, strict=True):
        assert fp.grad is not None and rp.grad is not None
        torch.testing.assert_close(fp.grad, rp.grad, atol=1e-5, rtol=1e-5)


def test_rivals_causal_window_zero_sync_exact_parity_and_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(19)

    class _Src:
        feature_dim = 64
        context_dim = 6
        cache_capacity = 96

        def __init__(self) -> None:
            self._rows = []
            for t in range(16):
                n = 40
                ids = np.arange(t * 2, t * 2 + n, dtype=np.int64)
                order = np.argsort(ids)
                self._rows.append(
                    SessionFeatures(
                        index=t,
                        day=18000 + t,
                        ids=ids,
                        sorted_ids=ids[order],
                        order=order,
                        x=rng.standard_normal((n, 64), dtype=np.float32),
                        ctx=rng.standard_normal((6,), dtype=np.float32),
                        y=rng.standard_normal((n,), dtype=np.float32) * 0.02,
                        valid=np.ones((n,), dtype=bool),
                        vol=np.full((n,), 0.02, dtype=np.float32),
                        adv=np.full((n,), 1e7, dtype=np.float32),
                        exp=rng.standard_normal((n, 4), dtype=np.float32),
                        nonfinite_y=0,
                    )
                )

        def get(self, idx: int) -> SessionFeatures:
            return self._rows[idx]

    src = _Src()
    builder = CausalWindowBuilder(src, lookback=8, device="cpu", max_device_cache_mb=1.0)
    ref_win = builder.window(12)

    syncs: list[str] = []
    real_nonzero = torch.Tensor.nonzero
    monkeypatch.setattr(
        torch.Tensor,
        "nonzero",
        lambda self, *a, **kw: (syncs.append("nonzero"), real_nonzero(self, *a, **kw))[1],
    )
    got = builder.window_tensors(12)
    assert syncs == []
    # window() returns [N, T, F+1]; window_tensors() returns [T, N, F+1]
    assert torch.equal(got["x"], torch.from_numpy(ref_win.x).transpose(0, 1))
    assert torch.equal(got["ctx"], torch.from_numpy(ref_win.ctx))


def test_jepa_and_sparse_moe_batched_dispatch_parity() -> None:
    torch.manual_seed(53)
    # 1. CrossSectionalJEPAPretrainer fused QKV/SwiGLU + foreach EMA
    jepa = CrossSectionalJEPAPretrainer(
        modality_dims=(12, 8, 6), hidden_dim=32, n_landmarks=8, n_heads=4
    )
    mods = [torch.randn(32, 12), torch.randn(32, 8), torch.randn(32, 6)]
    out = jepa(mods, generator=torch.Generator().manual_seed(7))
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()
    jepa.update_target_ema(momentum=0.9)

    # 2. DeepSeekAuxFreeSparseMoELayer batched dispatch vs naive loop parity
    layer = DeepSeekAuxFreeSparseMoELayer(
        d_model=32, d_ff_shared=48, d_ff_expert=48, n_shared=1, n_routed=6, top_k=2, res_scale=0.5
    )
    layer.eval()
    x = torch.randn(48, 32, dtype=torch.float32)
    got = layer(x, update_bias=False)

    # Naive reference routing
    logits = layer.router(x)
    probs = torch.sigmoid(logits)
    scores = probs + layer.expert_bias.unsqueeze(0)
    topk_idx = torch.topk(scores, k=2, dim=-1).indices
    topk_w = torch.gather(probs, dim=-1, index=topk_idx)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    h_ref = torch.zeros_like(x)
    for e_id, exp_mod in enumerate(layer.routed_experts):
        m = topk_idx == e_id
        if bool(m.any()):
            ti, si = torch.nonzero(m, as_tuple=True)
            h_ref.index_add_(0, ti, exp_mod(x[ti]) * topk_w[ti, si].unsqueeze(-1))
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import fused_residual_add_rmsnorm_fp32

    ref = fused_residual_add_rmsnorm_fp32(
        x, layer.shared_experts[0](x) + h_ref, layer.gamma, eps=1e-6
    )
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)

    # 3. MCJEPAPretrainerV12 bool-mask pretrain step + foreach EMA
    cfg = CompletePScalingLawConfig(
        d_model=32, d_ff_shared=48, d_ff_expert=48, n_layers=2, n_loops=2, n_routed_experts=4
    )
    net = MarsTitanScalableMoELoopNet(d_in=24, d_macro=6, cfg=cfg)
    pre = MCJEPAPretrainerV12(net, k_factors=4, mask_ratio=0.25)
    p_out = pre.forward_pretrain_step(torch.randn(32, 24), macro=torch.randn(32, 6))
    assert torch.isfinite(p_out["total_loss"])
    p_out["total_loss"].backward()
    pre.update_ema()


@pytest.mark.parametrize("market", ["US", "CN"])
def test_fast_pareto_grid_evaluator_exact_parity_with_granular_evaluator(market: str) -> None:
    rng = np.random.default_rng(71 if market == "US" else 72)
    n_days, n_assets = 45, 70
    n = n_days * n_assets
    y = rng.normal(0.0004, 0.035, n).astype(np.float32)  # large enough to trigger CN limit-locks
    pred = (0.15 * y + rng.normal(0.0, 0.02, n)).astype(np.float32)
    vol = rng.uniform(0.01, 0.04, n).astype(np.float32)
    adv = rng.uniform(1e6, 5e8, n).astype(np.float32)
    exp = rng.normal(0.0, 1.0, (n, 4)).astype(np.float32)
    aid = np.concatenate(
        [np.arange((d * 5) % 25, (d * 5) % 25 + n_assets, dtype=np.int64) for d in range(n_days)]
    )
    day = np.repeat(np.arange(18500, 18500 + n_days, dtype=np.int64), n_assets)
    bounds = np.array([[i * n_assets, (i + 1) * n_assets] for i in range(n_days)], dtype=np.int64)
    q = pred[:, None] + np.linspace(-0.08, 0.08, 9, dtype=np.float32)[None, :]
    arr = dict(pred=pred, y=y, q=q, vol=vol, adv=adv, exp=exp, aid=aid, day=day, bounds=bounds)

    panel = _PrecomputedCSPanel(arr)
    bounds_t = [(int(r[0]), int(r[1])) for r in bounds]
    fast = _FastParetoGridEvaluator(
        y=y.astype(np.float64),
        bounds=bounds_t,
        volatility=vol.astype(np.float64),
        liquidity=adv.astype(np.float64),
        aid_codes=panel.aid_codes,
        n_unique=panel.n_unique,
        unique_per_sess=panel.unique_per_sess,
        market=market,
    )
    for cfg_t in [(0.0, 1.0, 0.0, 0.0, 0.0, 0.0), (0.35, 0.65, 0.15, 0.15, 0.08, 1.0)]:
        mix_r, a0, pa, pv, db, gn = cfg_t
        u, _ = panel.transform_cs(
            mix_rank=mix_r, alpha0=a0, psi_adv=pa, psi_vol=pv, deadband=db, gamma_neut=gn
        )
        f_ic, f_sr1, f_sr2, f_dd = fast.score_cs_fused(
            panel, mix_rank=mix_r, alpha0=a0, psi_adv=pa, psi_vol=pv, deadband=db, gamma_neut=gn
        )
        rep = evaluate_granular_six_dimensions(
            y=y.astype(np.float64),
            pred=u,
            bounds=bounds_t,
            volatility=vol.astype(np.float64),
            liquidity=adv.astype(np.float64),
            exposures=exp.astype(np.float64),
            asset_ids=aid,
            market=market,  # type: ignore[arg-type]
            n_trials=1,
        )
        assert abs(f_ic - float(rep["dim2_ranking"]["rank_ic_mean"])) < 1e-12
        assert abs(f_sr1 - float(rep["dim6_economics"]["net_sharpe_1x"])) < 1e-12
        assert abs(f_sr2 - float(rep["dim6_economics"]["net_sharpe_2x"])) < 1e-12
        assert abs(f_dd - float(rep["dim6_economics"]["max_drawdown_1x"])) < 1e-12

    # End-to-end aligner & stacker run cleanly
    al = ParetoConformalPostTrainingAligner(market=market).fit(arr)
    out = al.transform(arr, use_online_pid=True)
    assert np.all(np.isfinite(out["pred"])) and np.all(np.isfinite(out["q"]))
    arr2 = {k: v.copy() for k, v in arr.items()}
    arr2["pred"] = (0.8 * pred + rng.normal(0.0, 0.01, n)).astype(np.float32)
    stk = GPAlphaDecayEnsembleStacker(market=market)
    cb, eb = stk.fit_and_blend({"A": arr, "B": arr2}, {"A": arr, "B": arr2})
    assert np.all(np.isfinite(cb["pred"])) and np.all(np.isfinite(eb["pred"]))


def test_campaign_v13_worst_case_probe_worker_host_budget_h100_and_phase_profiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. worst_case_session picks argmax(rows) across ALL splits (not eval[-1])
    def _mk_sess(n: int) -> dict[str, torch.Tensor]:
        return dict(
            asset_ids=torch.arange(n, dtype=torch.int64),
            target_returns=torch.zeros((n, 1), dtype=torch.float32),
            physics_v4=torch.zeros((n, 16), dtype=torch.float32),
        )

    splits = dict(
        train=[_mk_sess(50), _mk_sess(180), _mk_sess(70)],
        val=[_mk_sess(60)],
        cal=[_mk_sess(60)],
        eval=[_mk_sess(40)],
    )
    wc = worst_case_session(splits)
    assert int(wc["target_returns"].shape[0]) == 180

    # 2. plan_sessions respects cumulative host_list_max_gb / workers & sm_90 discrete GPU preload
    class _LazySeq:
        def __init__(self, rows_list: list[int]) -> None:
            self._rows = rows_list

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return _mk_sess(self._rows[idx])

        def n_rows(self) -> int:
            return sum(self._rows)

        def rows_per_session(self) -> list[int]:
            return list(self._rows)

    lazy = {
        "train": _LazySeq([100] * 10),
        "val": _LazySeq([100] * 10),
        "cal": _LazySeq([100] * 10),
        "eval": _LazySeq([100] * 10),
    }
    planned, plan = plan_sessions(
        lazy,
        device_type="cuda",
        hardware_target="sm_90",
        vram_budget_gb=24.0,
        host_list_max_gb=0.0001,
        workers=8,
    )
    assert plan["gpu_preload"] is True  # sm_90 discrete GPU enabled alongside sm_120
    assert plan["workers"] == 8
    assert plan["val"]["mode"] == "lazy_prefetch" and isinstance(planned["val"], PrefetchSessions)

    # 3. Dynamic V14 kernel shapes (N_median, N_p95, N_max) + MAX_ROWS=12288 + h100_80gb
    assert "h100_80gb" in W.HARDWARE_CHOICES
    assert KG.HARDWARE_PROFILE["h100_80gb"] == "H100_SM90"
    assert KG.MAX_ROWS == 12288 and KG.MAX_WIDTH == 4096
    assert L.DEFAULT_WORKERS["h100_80gb"] == 2 and L.DEFAULT_CCU_RATE["h100_80gb"] == 18.05
    data = tmp_path / "data"
    for kind, row_counts in (
        ("modern", [4000] * 15 + [5200] * 10),
        ("century", [1200] * 10 + [9854] * 2),
    ):
        folder = data / "store" / "US" / kind
        folder.mkdir(parents=True)
        cur = 0
        sess_rows = []
        for idx_s, rc in enumerate(row_counts):
            sess_rows.append([0, cur, cur + rc, 15000 + idx_s])
            cur += rc
        (folder / "manifest.json").write_text(
            json.dumps({"sessions": sess_rows, "dims": {"physics_dim": 2135}}), encoding="utf-8"
        )
    stats = W.market_shape_stats(data, "US", include_century=True)
    assert stats["n_max"] == 9854 and stats["physics_dim"] == 2135
    k1 = KG.decision_key("h100_80gb", torch.device("cpu"), physics_dim=2135, shape_signature="a")
    k2 = KG.decision_key("h100_80gb", torch.device("cpu"), physics_dim=719, shape_signature="a")
    assert KG.decision_mismatch(
        {"schema": KG.DECISION_SCHEMA, "campaign_id": "c1", "key": k1, "rows": []},
        campaign_id="c1",
        key=k2,
    )

    # 4. StepTelemetry + PhaseProfiler emits phase_profile with 0 extra host syncs
    writer = RotatingJsonlGz(tmp_path / "tel", "steps", max_records=100)
    tel = StepTelemetry(writer, every_n_steps=4)
    syncs: list[int] = []
    real_tolist = torch.Tensor.tolist
    monkeypatch.setattr(
        torch.Tensor, "tolist", lambda self: (syncs.append(tel.global_step), real_tolist(self))[1]
    )
    with tel:
        net = torch.nn.Linear(32, 16)
        tel.attach_model(net)
        opt = torch.optim.SGD(net.parameters(), lr=0.01)
        x = torch.randn(16, 32)
        for _ in range(8):
            tel.record_data_load(1.25)
            opt.zero_grad(set_to_none=True)
            net(x).square().mean().backward()
            opt.step()
    writer.close()
    assert sorted(set(syncs)) == [1, 4, 8] and len(syncs) == 3
    recs = read_stream(tmp_path / "tel", "steps")
    prof = recs[-1]["phase_profile"]
    assert prof["data_load_ms"] == pytest.approx(1.25, rel=1e-3)
    assert prof["fwd_ms"] is not None and prof["opt_ms"] is not None


def test_kernel_decision_per_arch_reuse_across_g4_h100_and_same_hw_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching G4 (sm_120) <-> H100 (sm_90) reuses cached decision_<sm>.json without re-measuring,
    while mutating decision.json on the same hardware invalidates and triggers re-measurement."""
    import sys
    import types

    def _mk_cfg(hw: str) -> W.WorkerConfig:
        return W.WorkerConfig(
            node="f3",
            hardware=hw,
            data_root=str(tmp_path / "data"),
            out_root=str(tmp_path / "out"),
            campaign_id="camp_arch",
            session_id=f"s_{hw}",
            session_start=0.0,
            relay_hours=1.0,
            knobs={"kernel_policy": "measured", "kernel_bench_iters": 1},
        )

    def _exclusive_probe(*, use_utilization: bool = False) -> dict[str, object]:
        return {
            "exclusive": True,
            "other_compute_processes": [],
            "utilization_gpu_pct": 0.0 if use_utilization else None,
        }

    fake_calls = {"n": 0}
    mod = types.ModuleType("v14_baremetal_fake_arch_mod")

    def _launch(x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        del use_triton
        fake_calls["n"] += 1
        return x + 1.0

    mod.fake_fn = _launch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    def _build(_dev: torch.device, n: int, d: int) -> dict[str, torch.Tensor]:
        del d
        return {"x": torch.ones((n, 4), dtype=torch.float32)}

    def _run(m: object, t: dict[str, torch.Tensor], use_triton: bool) -> list[torch.Tensor]:
        return [m.fake_fn(t["x"], use_triton=use_triton)]  # type: ignore[attr-defined]

    spec = KG.KernelSpec("fake_arch_k", mod.__name__, ("fake_fn",), r"^$", _build, _run)
    monitor = KG.KernelMonitor((spec,))
    cfg_g4 = _mk_cfg("rtx_pro_6000")
    cfg_h100 = _mk_cfg("h100_80gb")
    common: dict[str, object] = dict(
        runtime=(torch.device("cpu"), None, {"profile_matches_hardware": True}),
        monitor=monitor,
        on_gpu=True,
        contention=_exclusive_probe,
        min_repeat_ms=0.5,
        log=lambda _line: None,
    )
    d_g4 = W.ensure_kernel_decision(cfg_g4, [(32, 16)], **common)  # type: ignore[arg-type]
    assert d_g4 is not None and d_g4["hardware"] == "rtx_pro_6000"
    calls_after_g4 = fake_calls["n"]
    assert calls_after_g4 > 0

    # Relay moves to H100 -> measures H100 and keeps decision_sm_120.json intact
    d_h100 = W.ensure_kernel_decision(cfg_h100, [(32, 16)], **common)  # type: ignore[arg-type]
    assert d_h100 is not None and d_h100["hardware"] == "h100_80gb"
    calls_after_h100 = fake_calls["n"]
    assert calls_after_h100 > calls_after_g4

    # Relay returns to G4 -> reuses decision_sm_120.json with ZERO new kernel runs
    d_g4_again = W.ensure_kernel_decision(cfg_g4, [(32, 16)], **common)  # type: ignore[arg-type]
    assert d_g4_again is not None and d_g4_again["hardware"] == "rtx_pro_6000"
    assert fake_calls["n"] == calls_after_h100

    # Mutating decision.json on the same hardware triggers mismatch rebuild
    main_path = W.CampaignPaths.from_config(cfg_g4).kernels_dir / "decision.json"
    stale = json.loads(main_path.read_text(encoding="utf-8"))
    stale["key"]["kernel_code_sha256"] = "0" * 64
    main_path.write_text(json.dumps(stale), encoding="utf-8")
    d_g4_rebuilt = W.ensure_kernel_decision(cfg_g4, [(32, 16)], **common)  # type: ignore[arg-type]
    assert d_g4_rebuilt is not None
    assert d_g4_rebuilt["replaced"]["reason"].startswith("changed since it was measured")
    assert fake_calls["n"] > calls_after_h100


def test_dfl_masked_aid0_collision_mid_window_skip_and_variable_n_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DFL masked forward_window must match filtered-continue reference exactly even when:
    (a) masked-out padding rows carry aid == 0 alongside a real valid asset_id == 0,
    (b) leading and mid-window sessions have <8 valid assets, and
    (c) session lengths N_i vary across the window — all with 0 CUDA/host syncs."""
    torch.manual_seed(91)
    dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0020, neutralize_factors=True)

    # Variable lengths; i=0 has 4 valid (<8), i=1 valid, i=2 has 3 valid (<8),
    # i=3 valid, i=4 has 0 valid (<8), i=5 valid. Real asset_id == 0 is valid,
    # while masked-out padding rows ALSO carry aid == 0!
    ns = [24, 30, 18, 28, 35, 22]
    valid_counts = [4, 22, 3, 20, 0, 16]
    base_p: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    aids: list[torch.Tensor] = []
    exps: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for n, vc in zip(ns, valid_counts, strict=True):
        base_p.append(torch.randn(n, dtype=torch.float32))
        ys.append(torch.randn(n, dtype=torch.float32) * 0.02)
        m = torch.zeros(n, dtype=torch.bool)
        if vc > 0:
            m[:vc] = True
        aid = torch.zeros(n, dtype=torch.int64)  # padded rows have aid == 0
        if vc > 0:
            aid[:vc] = torch.arange(vc, dtype=torch.int64)  # real valid asset_id == 0!
        aids.append(aid)
        exps.append(torch.randn(n, 4, dtype=torch.float32))
        masks.append(m)

    # Reference: strict filtered loop with `continue` on <8 valid assets
    ref_p = [p.clone().requires_grad_(True) for p in base_p]
    ref_net: list[torch.Tensor] = []
    ref_to: list[torch.Tensor] = []
    w_prev, aid_prev = None, None
    for p, y, aid, exp, m in zip(ref_p, ys, aids, exps, masks, strict=True):
        if int(m.sum().item()) < 8:
            continue
        p_v, y_v, aid_v, exp_v = p[m], y[m], aid[m], exp[m]
        alpha = differentiable_factor_neutralize_fp32(p_v, exp_v)
        w_t = differentiable_unit_l1_weights(alpha)
        to_t = differentiable_asset_turnover(w_t, aid_v, w_prev, aid_prev)
        ref_net.append((w_t * y_v).sum() - dfl.cost_rate * to_t)
        ref_to.append(to_t)
        w_prev, aid_prev = w_t, aid_v
    r_ref = torch.stack(ref_net)
    mu_r = r_ref.mean()
    sd_r = torch.sqrt(r_ref.var(unbiased=False) + (2e-3) ** 2)
    sharpe_r = 10.0 * torch.tanh((mu_r / sd_r) / 10.0)
    dd_r = torch.sqrt(torch.clamp(-r_ref, min=0.0).pow(2).mean() + (2e-3) ** 2)
    sortino_r = 10.0 * torch.tanh((mu_r / dd_r) / 10.0)
    ref_loss = -sharpe_r - dfl.sortino_weight * sortino_r - dfl.return_weight * mu_r
    ref_mean_to = torch.stack(ref_to).mean()
    ref_loss.backward()

    # Zero-sync masked forward_window
    syncs: list[str] = []
    real_item = torch.Tensor.item
    real_nonzero = torch.Tensor.nonzero
    monkeypatch.setattr(
        torch.Tensor, "item", lambda self: (syncs.append("item"), real_item(self))[1]
    )
    monkeypatch.setattr(
        torch.Tensor,
        "nonzero",
        lambda self, *a, **kw: (syncs.append("nonzero"), real_nonzero(self, *a, **kw))[1],
    )
    fast_p = [p.clone().requires_grad_(True) for p in base_p]
    out = dfl.forward_window(fast_p, ys, aids, exps, masks)
    out["loss"].backward()
    assert syncs == []
    torch.testing.assert_close(out["loss"], ref_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["mean_turnover"], ref_mean_to.detach(), atol=1e-5, rtol=1e-5)
    for idx_s, (fp, rp, vc) in enumerate(zip(fast_p, ref_p, valid_counts, strict=True)):
        assert fp.grad is not None
        if vc < 8:
            assert rp.grad is None
            assert torch.all(fp.grad == 0.0), f"invalid session {idx_s} leaked non-zero grad"
        else:
            assert rp.grad is not None
            torch.testing.assert_close(fp.grad, rp.grad, atol=1e-5, rtol=1e-5)


def test_rivals_loss_nan_in_masked_out_quantiles_and_preds() -> None:
    """NaN/Inf in masked-out out['q'][~ok] or out['pred'][~ok] must never produce NaN loss/grad."""
    from mars_titan.models.rivals_v13.torch_rivals import WindowTorchRival

    rival = WindowTorchRival.__new__(WindowTorchRival)
    rival.huber_delta = 0.05
    rival.rank_weight = 0.25
    rival.pinball_weight = 0.20
    rival._taus = torch.tensor([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95], dtype=torch.float32)

    torch.manual_seed(17)
    n = 24
    ok = torch.ones(n, dtype=torch.bool)
    ok[0] = False
    ok[5] = False
    ok[11] = False

    p_clean = torch.randn(n, dtype=torch.float32)
    q_clean = torch.randn(n, 9, dtype=torch.float32)
    y = torch.randn(n, dtype=torch.float32) * 0.02

    # Reference on filtered valid rows only
    p_ref = p_clean[ok].clone().requires_grad_(True)
    q_ref = q_clean[ok].clone().requires_grad_(True)
    loss_ref = rival.loss(
        {"pred": p_ref, "q": q_ref},
        {"y": y[ok], "valid": torch.ones(int(ok.sum()), dtype=torch.bool)},
    )
    loss_ref.backward()

    # Adversarial batch with NaN and +/-Inf in masked-out rows
    p_adv_raw = p_clean.clone()
    p_adv_raw[~ok] = float("nan")
    q_adv_raw = q_clean.clone()
    q_adv_raw[0, :] = float("nan")
    q_adv_raw[5, :] = float("inf")
    q_adv_raw[11, :] = float("-inf")
    p_adv = p_adv_raw.detach().requires_grad_(True)
    q_adv = q_adv_raw.detach().requires_grad_(True)

    loss_adv = rival.loss({"pred": p_adv, "q": q_adv}, {"y": y, "valid": ok})
    assert torch.isfinite(loss_adv)
    torch.testing.assert_close(loss_adv, loss_ref, atol=1e-6, rtol=1e-6)
    loss_adv.backward()
    assert p_adv.grad is not None and q_adv.grad is not None
    assert torch.isfinite(p_adv.grad).all() and torch.isfinite(q_adv.grad).all()
    assert torch.all(p_adv.grad[~ok] == 0.0) and torch.all(q_adv.grad[~ok] == 0.0)
    torch.testing.assert_close(p_adv.grad[ok], p_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(q_adv.grad[ok], q_ref.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("use_cuda", [False, True])
def test_jepa_and_mcjepa_ema_nan_context_guard(
    use_cuda: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A NaN weight in context/online encoder must never poison target EMA weights (0 syncs)."""
    if use_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(61)

    jepa = CrossSectionalJEPAPretrainer(
        modality_dims=(8, 6), hidden_dim=16, n_landmarks=4, n_heads=2
    ).to(dev)
    p_ctx = next(jepa.context_encoder.parameters())
    p_tgt = next(jepa.target_encoder.parameters())
    before_el = p_tgt.detach().clone().view(-1)[0]
    with torch.no_grad():
        p_ctx.view(-1)[0] = float("nan")

    cfg = CompletePScalingLawConfig(
        d_model=16, d_ff_shared=24, d_ff_expert=24, n_layers=1, n_loops=1, n_routed_experts=2
    )
    mc = MCJEPAPretrainerV12(MarsTitanScalableMoELoopNet(d_in=12, d_macro=4, cfg=cfg)).to(dev)
    mc_src = next(mc.online_net.in_proj.parameters())
    mc_tgt = next(mc.target_in_proj.parameters())
    mc_before = mc_tgt.detach().clone().view(-1)[0]
    with torch.no_grad():
        mc_src.view(-1)[0] = float("nan")

    syncs: list[str] = []
    real_item = torch.Tensor.item
    monkeypatch.setattr(
        torch.Tensor, "item", lambda self: (syncs.append("item"), real_item(self))[1]
    )
    jepa.update_target_ema(momentum=0.9)
    mc.update_ema()
    assert syncs == []
    assert all(torch.isfinite(p).all() for p in jepa.target_encoder.parameters())
    assert torch.equal(p_tgt.detach().view(-1)[0], before_el)
    assert all(torch.isfinite(p).all() for p in mc.target_in_proj.parameters())
    assert torch.equal(mc_tgt.detach().view(-1)[0], mc_before)


def test_v12_famo_nan_guard_and_fast_ranks_nan_parity() -> None:
    """Verify V12 scripts guard FinanceFAMO.update_logits on finite mean_tl and
    `_fast_average_ranks_f32` matches `_average_ranks_np` bit-for-bit even with multiple NaNs."""
    from mars_titan.calibration.pareto_conformal_alignment_v12 import _fast_average_ranks_f32
    from mars_titan.models.baselines.master_cross_stock_sota import _average_ranks_np
    from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO

    # 1. FinanceFAMO stays finite when guarded on non-finite mean_tl
    famo = FinanceFAMO(n_tasks=3, device=torch.device("cpu"))
    good = torch.tensor([0.5, 0.4, 0.3], dtype=torch.float32)
    famo.update_logits(good)
    bad = torch.tensor([0.5, float("nan"), 0.3], dtype=torch.float32)
    if bool(torch.isfinite(bad).all()):
        famo.update_logits(bad)
    assert torch.isfinite(famo.xi).all()
    assert torch.isfinite(famo.combine_losses(good))

    # 2. All V12 scripts guard every `famo.update_logits(` call with `torch.isfinite`
    repo = Path(__file__).resolve().parents[2]
    for rel in (
        "scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py",
        "scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py",
        "scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py",
    ):
        lines = (repo / rel).read_text(encoding="utf-8").splitlines()
        sites = [i for i, ln in enumerate(lines) if "famo.update_logits(" in ln]
        assert sites, f"no famo.update_logits call found in {rel}"
        for i in sites:
            assert i > 0 and "torch.isfinite(" in lines[i - 1], f"unguarded FAMO in {rel}:{i + 1}"

    # 3. _fast_average_ranks_f32 (1-based, matching online_aggregator._average_ranks) matches
    # 0-based _average_ranks_np + 1.0 bit-for-bit even with multiple NaNs and ties
    arr = np.array([0.2, np.nan, -1.5, 0.2, np.nan, 3.0, np.nan, -1.5], dtype=np.float32)
    assert np.array_equal(
        _fast_average_ranks_f32(arr), (_average_ranks_np(arr) + 1.0).astype(np.float32)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for pinned H2D DMA test")
def test_lazy_pinned_h2d_early_break_and_exception_dma_drain() -> None:
    """Early break & exception mid-stream must drain async H2D DMA cleanly on CUDA."""
    import importlib.util
    import sys

    repo = Path(__file__).resolve().parents[2]
    dev = torch.device("cuda")

    def _load_mod(rel: str, name: str) -> Any:
        spec = importlib.util.spec_from_file_location(name, repo / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(name, None)
        return mod

    mod_v12 = _load_mod("scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py", "_v12_5_dma_test")
    mod_5fam = _load_mod("scripts/train_and_certify_5families_fp32.py", "_5fam_dma_test")

    sessions = [
        {
            "physics_v4": torch.full((128, 32), float(i), dtype=torch.float32),
            "target_returns": torch.full((128, 1), 0.01 * (i + 1), dtype=torch.float32),
            "asset_ids": torch.arange(128, dtype=torch.int64),
        }
        for i in range(6)
    ]

    # Repeated early breaks (closes generator while next slot H2D DMA is in-flight)
    for _ in range(5):
        gen1 = mod_v12._iter_v12_sessions_h2d(sessions, dev, min_valid=16)
        b0 = next(gen1)
        assert b0["physics_v4"].is_cuda and float(b0["physics_v4"][0, 0].item()) == 0.0
        gen1.close()

        gen2 = mod_5fam._iter_lazy_pinned_h2d(sessions, dev)
        c0 = next(gen2)
        assert c0["physics_v4"].is_cuda and float(c0["physics_v4"][0, 0].item()) == 0.0
        gen2.close()

    # Exception raised mid-iteration triggers finally DMA drain cleanly
    with pytest.raises(RuntimeError, match="stop"):
        for idx_b, b in enumerate(mod_v12._iter_v12_sessions_h2d(sessions, dev, min_valid=16)):
            assert float(b["physics_v4"][0, 0].item()) == float(idx_b)
            if idx_b == 1:
                raise RuntimeError("stop")
    torch.cuda.synchronize()

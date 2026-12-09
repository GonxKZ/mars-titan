"""Comprehensive CPU & zero-sync TDD suite for `dl_lifecycle_masterpiece_sota.py` (Wave-6C)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs import dl_lifecycle_masterpiece_sota as dlm
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.config import DEFAULT_QUANTILES
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
    CANONICAL_9_QUANTILES,
    AdaptiveConvergenceConfig,
    AdaptiveLearningConvergenceController,
    CausalPostTrainingCalibrator,
    CausalTestTimeShiftAdapter,
    CausalWeightEMA,
    CrossSectionalJEPAPretrainer,
    HiddenRankFloorRegularizer,
    JEPAConvergenceConfig,
    JEPAPretrainConvergenceController,
    MultiHorizonCausalTargetBuilder,
    MultiTaskUncertaintyBalancer,
    TurnoverAwareAlphaShaper,
    WSDLinearWDConfig,
    WSDLinearWDScheduler,
    compute_val_composite_score,
)

_MOD_PATH = Path(dlm.__file__).resolve()

_SYNC_OPS = frozenset(
    {
        "aten._local_scalar_dense.default",
        "aten.nonzero.default",
        "aten.nonzero_numpy.default",
        "aten.item.default",
    }
)


class _LiveHostSyncDetector(TorchDispatchMode):
    """Captures any runtime host-device synchronization aten op during execution."""

    def __init__(self) -> None:
        super().__init__()
        self.sync_ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        op_name = str(func)
        if op_name in _SYNC_OPS:
            self.sync_ops.append(op_name)
        return func(*args, **(kwargs or {}))


def _spearman_corr_1d(x: torch.Tensor, y: torch.Tensor) -> float:
    mask = torch.isfinite(x) & torch.isfinite(y)
    xv = x[mask].double()
    yv = y[mask].double()
    rx = torch.argsort(torch.argsort(xv, stable=True)).double()
    ry = torch.argsort(torch.argsort(yv, stable=True)).double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = torch.sqrt((rx * rx).sum() * (ry * ry).sum()).clamp_min(1e-12)
    return float(((rx * ry).sum() / den).item())


def _pearson_corr_1d(x: torch.Tensor, y: torch.Tensor) -> float:
    mask = torch.isfinite(x) & torch.isfinite(y)
    xv = x[mask].double()
    yv = y[mask].double()
    xv = xv - xv.mean()
    yv = yv - yv.mean()
    den = torch.sqrt((xv * xv).sum() * (yv * yv).sum()).clamp_min(1e-12)
    return float(((xv * yv).sum() / den).item())


def test_static_zero_host_syncs_and_zero_torch_tensor_allocations() -> None:
    audit = audit_zero_host_syncs(_MOD_PATH)
    assert audit["total_findings"] == 0, f"Host sync findings: {audit}"

    tree = ast.parse(_MOD_PATH.read_text(encoding="utf-8"))
    torch_tensor_calls: list[int] = []
    one_hot_calls: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                torch_tensor_calls.append(node.lineno)
            if node.func.attr == "one_hot":
                one_hot_calls.append(node.lineno)
    assert torch_tensor_calls == [], f"Forbidden torch.tensor() at lines {torch_tensor_calls}"
    assert one_hot_calls == [], f"Forbidden one_hot() at lines {one_hot_calls}"


def test_live_torch_dispatch_mode_zero_sync_all_six_components() -> None:
    torch.manual_seed(17)
    # Build inputs outside detector
    lin = nn.Linear(16, 4)
    opt = torch.optim.AdamW(
        [
            {"params": [lin.weight], "lr": 1e-3, "weight_decay": 1e-2},
            {"params": [lin.bias], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )
    sched = WSDLinearWDScheduler(opt, total_steps=20, warmup_frac=0.1, decay_frac=0.4)
    ema = CausalWeightEMA(lin, decay=0.95, mode="hybrid_wsd_swa", swa_start_step=12)

    balancer = MultiTaskUncertaintyBalancer()
    rank_reg = HiddenRankFloorRegularizer()
    jepa = CrossSectionalJEPAPretrainer(
        modality_dims=(8, 6, 4), hidden_dim=32, n_landmarks=8, n_heads=4
    )
    t_builder = MultiHorizonCausalTargetBuilder(horizons=(1, 5, 10, 21))
    calibrator = CausalPostTrainingCalibrator(temp_fit_steps=20)
    tta = CausalTestTimeShiftAdapter(num_features=12)
    shaper = TurnoverAwareAlphaShaper(inertia_gamma=0.3, learnable_gamma=True, max_asset_table=128)

    h_in = torch.randn(48, 32)
    mods = [torch.randn(32, 8), torch.randn(32, 6), torch.randn(32, 4)]
    mod_mask = torch.ones((32, 3), dtype=torch.bool)
    mod_mask[:8, 2] = False
    close = torch.exp(torch.cumsum(torch.randn(60, 24) * 0.01, dim=0) + 3.5)
    exposures = torch.randn(60, 24, 3)
    preds_mh = torch.randn(60, 24)

    cal_p = torch.randn(160)
    cal_y = 0.005 + 0.02 * cal_p + 0.01 * torch.randn(160)
    q_offsets = torch.linspace(-0.02, 0.02, 9)
    cal_q = cal_p.unsqueeze(-1) * 0.01 + q_offsets.unsqueeze(0)
    cal_ep = torch.rand(160) + 0.1
    cal_mc = torch.randn(160)
    cal_adv = torch.exp(torch.randn(160) + 10.0)
    bounds = [(0, 40), (40, 80), (80, 120), (120, 160)]

    x_tta = torch.randn(32, 12)
    alpha_t = torch.randn(32)
    asset_ids = torch.arange(32, dtype=torch.long)

    gen = torch.Generator().manual_seed(99)
    with _LiveHostSyncDetector() as det:
        # (A) Scheduler + EMA
        for s_i in range(4):
            sched.step()
            ema.update(step_idx=s_i)
        with ema.average_parameters():
            _ = lin(torch.randn(4, 16))

        # (B) Uncertainty balancer + VICReg rank floor
        b_out = balancer(
            {
                "ic": torch.full((), 0.25, requires_grad=True),
                "huber": torch.full((), 0.40, requires_grad=True),
                "crps": torch.full((), float("nan")),
                "churn": None,
            }
        )
        r_out = rank_reg(h_in)
        (b_out["total"] + r_out["total"]).backward()

        # (C) Cross-sectional JEPA pretrainer
        j_out = jepa(mods, modality_mask=mod_mask, generator=gen)
        j_out["total_loss"].backward()
        jepa.update_target_ema()

        # (D) Multi-horizon target builder + IC decay
        mh = t_builder.build_from_close(
            close,
            split_end_idx=45,
            vol_scale=True,
            cross_sectional_demean=True,
            exposures=exposures,
        )
        _ = t_builder.evaluate_ic_decay(preds_mh, mh["targets"])

        # (E) Post-training calibrator fit + transform + metrics
        calibrator.fit_on_cal(
            cal_p,
            cal_y,
            cal_q=cal_q,
            cal_epistemic_var=cal_ep,
            cal_multimodal_conf=cal_mc,
            cal_adv_or_size=cal_adv,
            cal_bounds=bounds,
        )
        tr = calibrator.transform(
            cal_p,
            q=cal_q,
            epistemic_var=cal_ep,
            multimodal_conf=cal_mc,
            adv_or_size=cal_adv,
            session_bounds=bounds,
        )
        _ = calibrator.compute_directional_calibration_metrics(tr["prob_up"], cal_y)

        # (F) Causal TTA + Turnover shaper
        _ = tta(x_tta)
        _ = tta(x_tta * 1.3 + 0.5)
        sh1 = shaper(alpha_t, asset_ids)
        sh2 = shaper(alpha_t + 0.2, asset_ids)
        (sh1["alpha_shaped"].sum() + sh2["alpha_shaped"].sum()).backward()

    assert det.sync_ops == [], f"Detected live host-device syncs: {det.sync_ops}"


@pytest.mark.parametrize("decay_shape", ["linear", "sqrt", "cosine"])
def test_wsd_linear_wd_scheduler_and_causal_weight_ema(
    decay_shape: str,
) -> None:
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(12, 16), nn.LayerNorm(16), nn.Linear(16, 1))
    decay_params = [model[0].weight]
    no_decay_params = [
        model[0].bias,
        model[1].weight,
        model[1].bias,
        model[2].weight,
        model[2].bias,
    ]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "lr": 1e-3, "weight_decay": 0.05},
            {"params": no_decay_params, "lr": 5e-4, "weight_decay": 0.0},
        ]
    )
    cfg = WSDLinearWDConfig(
        total_steps=100,
        warmup_frac=0.10,
        decay_frac=0.40,
        min_lr_ratio=0.05,
        decay_shape=decay_shape,  # type: ignore[arg-type]
        decay_wd_to_zero=True,
        min_wd_ratio=0.0,
    )
    sched = WSDLinearWDScheduler(opt, cfg)

    phases: list[str] = []
    lrs_decay: list[float] = []
    wds_decay: list[float] = []
    for step in range(100):
        info = sched.step()
        phases.append(str(info["phase"]))
        # wd == 0 group MUST stay strictly 0.0 at every single step!
        assert opt.param_groups[1]["weight_decay"] == 0.0
        if step >= sched.stable_end:
            lrs_decay.append(float(opt.param_groups[0]["lr"]))
            wds_decay.append(float(opt.param_groups[0]["weight_decay"]))

    assert phases[0] == "warmup"
    assert phases[sched.warmup_steps] == "stable"
    assert phases[-1] == "decay"
    # Monotone non-increasing during decay & exact endpoint arrival
    assert all(lrs_decay[i] >= lrs_decay[i + 1] - 1e-12 for i in range(len(lrs_decay) - 1))
    assert all(wds_decay[i] >= wds_decay[i + 1] - 1e-12 for i in range(len(wds_decay) - 1))
    assert lrs_decay[-1] == pytest.approx(1e-3 * 0.05, abs=1e-9)
    assert wds_decay[-1] == pytest.approx(0.0, abs=1e-9)

    # Checkpoint state_dict exact resume
    st = sched.state_dict()
    sched2 = WSDLinearWDScheduler(opt, cfg)
    sched2.load_state_dict(st)
    assert sched2.last_step == sched.last_step

    # CausalWeightEMA: hybrid_wsd_swa + NaN-safe update + bit-exact swap/restore
    ema = CausalWeightEMA(
        model, decay=0.9, mode="hybrid_wsd_swa", swa_start_step=3, use_warmup_decay=False
    )
    for s_i in range(5):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1)
        ema.update(step_idx=s_i)
    assert ema.swa_count == 2  # steps 3 and 4 used SWA averaging

    # Poison live weights with NaN -> shadow MUST remain 100% finite!
    snap_shadow = {k: v.clone() for k, v in ema.shadow.items()}
    with torch.no_grad():
        saved_w0 = model[0].weight.detach().clone()
        model[0].weight[0, 0] = float("nan")
    ema.update(step_idx=5)
    assert torch.isfinite(ema.shadow["0.weight"]).all()
    assert torch.equal(ema.shadow["0.weight"][0, 0], snap_shadow["0.weight"][0, 0])

    # Restore valid weight and verify average_parameters() bit-exact swap & restore
    with torch.no_grad():
        model[0].weight.copy_(saved_w0)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    with ema.average_parameters():
        for k, v in model.named_parameters():
            assert torch.allclose(v.detach(), ema.shadow[k], atol=1e-7)
    for k, v in model.named_parameters():
        assert torch.equal(v.detach(), before[k])


def test_multitask_uncertainty_balancer_and_hidden_rank_floor() -> None:
    torch.manual_seed(11)
    bal = MultiTaskUncertaintyBalancer(log_var_min=-3.0, log_var_max=3.0)
    with torch.no_grad():
        bal.log_vars.copy_(torch.tensor([10.0, -10.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]))

    l_ic = torch.tensor(2.0, requires_grad=True)
    l_hub = torch.tensor(1.5, requires_grad=True)
    l_crps = torch.tensor(0.8, requires_grad=True)
    l_nan = torch.tensor(float("nan"), requires_grad=True)
    l_inf = torch.tensor(float("inf"), requires_grad=True)
    l_masked = torch.tensor(5.0, requires_grad=True)

    out = bal(
        {
            "ic": l_ic,
            "huber": l_hub,
            "crps": l_crps,
            "churn": l_nan,
            "cm_align": l_inf,
            "mem_ortho": l_masked,
            "router_z": None,
        },
        active_mask={"mem_ortho": torch.tensor(False)},
    )
    assert torch.isfinite(out["total"])
    assert float(out["active_count"].item()) == 3.0
    # Verify exact bounded Kendall formula: 0.5 * exp(-s_i) * L_i + 0.5 * s_i
    s_ic, s_hub, s_crps = 3.0, -3.0, 0.5
    exp_tot = (
        (0.5 * torch.exp(torch.tensor(-s_ic)) * 2.0 + 0.5 * s_ic)
        + (0.5 * torch.exp(torch.tensor(-s_hub)) * 1.5 + 0.5 * s_hub)
        + (0.5 * torch.exp(torch.tensor(-s_crps)) * 0.8 + 0.5 * s_crps)
    )
    assert float(out["total"].item()) == pytest.approx(float(exp_tot.item()), abs=1e-5)

    out["total"].backward()
    assert l_ic.grad is not None and torch.isfinite(l_ic.grad) and float(l_ic.grad.item()) > 0.0
    assert l_hub.grad is not None and torch.isfinite(l_hub.grad) and float(l_hub.grad.item()) > 0.0
    assert l_crps.grad is not None and torch.isfinite(l_crps.grad)
    assert float(l_crps.grad.item()) > 0.0
    assert bal.log_vars.grad is not None and torch.isfinite(bal.log_vars.grad).all()
    assert float(l_masked.grad.item()) == 0.0

    # HiddenRankFloorRegularizer: collapsed rank-1 vs isotropic D=128 & N=6,000 O(N) check
    reg = HiddenRankFloorRegularizer(std_floor=1.0, w_var=1.0, w_cov=0.04)
    z_col = torch.randn(256, 1) * torch.ones(1, 128)
    z_iso = torch.randn(256, 128)
    r_col = reg(z_col)
    r_iso = reg(z_iso)
    assert float(r_col["participation_rank"].item()) < 2.0
    assert float(r_iso["participation_rank"].item()) > 50.0
    assert float(r_col["cov_loss"].item()) > float(r_iso["cov_loss"].item()) * 10.0

    # NaN rows & N=6,000 strict FP32 scaling check
    z_big = torch.randn(6000, 128, dtype=torch.float32)
    z_big[:20, 0] = float("nan")
    r_big = reg(z_big)
    assert torch.isfinite(r_big["total"])
    assert float(r_big["active_rows"].item()) == 5980.0
    assert float(r_big["participation_rank"].item()) > 100.0


def test_cross_sectional_jepa_pretrainer_missingness_grads_and_n6000() -> None:
    torch.manual_seed(23)
    mod_dims = (24, 19, 18, 8, 16)
    jepa = CrossSectionalJEPAPretrainer(
        modality_dims=mod_dims, hidden_dim=64, n_landmarks=8, n_heads=4
    )
    n_a = 48
    mods = [torch.randn(n_a, d, dtype=torch.float32) for d in mod_dims]
    gen = torch.Generator().manual_seed(101)

    # Full forward + backward -> 0 dead params in context_encoder & predictor; target frozen
    out = jepa(mods, generator=gen)
    assert torch.isfinite(out["total_loss"])
    assert out["z_ctx"].shape == (n_a, 64)
    out["total_loss"].backward()

    dead_params: list[str] = []
    for name, p in jepa.named_parameters():
        if name.startswith("target_encoder."):
            assert not p.requires_grad
            assert p.grad is None
            continue
        if (
            p.grad is None
            or not torch.isfinite(p.grad).all()
            or float(p.grad.abs().sum().item()) == 0.0
        ):
            dead_params.append(name)
    assert dead_params == [], f"Dead/non-finite JEPA parameters: {dead_params}"

    # Target EMA advances strictly toward context_encoder
    with torch.no_grad():
        for p in jepa.context_encoder.parameters():
            p.add_(0.25)
    t_before = [p.detach().clone() for p in jepa.target_encoder.parameters()]
    jepa.update_target_ema(momentum=0.9)
    moved = any(
        not torch.equal(p_now, p_old)
        for p_now, p_old in zip(jepa.target_encoder.parameters(), t_before, strict=True)
    )
    assert moved

    # 0% / 50% / 90% / 100% modality drop stress WITH NaN payloads in dropped slots -> 0 NaNs!
    for drop_pct in (0, 50, 90, 100):
        jepa.zero_grad(set_to_none=True)
        keep_prob = 1.0 - drop_pct / 100.0
        mm = (
            torch.rand((n_a, len(mod_dims)), generator=gen) < keep_prob
            if drop_pct < 100
            else torch.zeros((n_a, len(mod_dims)), dtype=torch.bool)
        )
        poisoned = [
            torch.where(
                mm[:, m_i].unsqueeze(-1), mods[m_i], torch.full_like(mods[m_i], float("nan"))
            )
            for m_i in range(len(mod_dims))
        ]
        res = jepa(poisoned, modality_mask=mm, generator=gen)
        assert torch.isfinite(res["total_loss"]), f"NaN loss at drop_pct={drop_pct}"
        assert torch.isfinite(res["z_ctx"]).all()
        assert torch.isfinite(res["z_pred"]).all()
        assert torch.isfinite(res["z_target"]).all()
        res["total_loss"].backward()
        for p in jepa.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN grad at drop_pct={drop_pct}"

    # Full-universe N=6,000 O(N) strict FP32 forward check
    with torch.no_grad():
        mods_6k = [torch.randn(6000, d, dtype=torch.float32) for d in mod_dims]
        z_6k = jepa.encode_context(mods_6k)
        assert z_6k.shape == (6000, 64)
        assert z_6k.dtype == torch.float32
        assert torch.isfinite(z_6k).all()


def test_multi_horizon_causal_target_builder_hard_embargo_and_ic_decay() -> None:
    torch.manual_seed(31)
    t_len, n_a = 120, 40
    split_end = 80
    log_r = torch.randn(t_len, n_a, dtype=torch.float32) * 0.015
    close = torch.exp(torch.cumsum(log_r, dim=0) + 4.0)
    exposures = torch.randn(t_len, n_a, 3, dtype=torch.float32)

    builder = MultiHorizonCausalTargetBuilder(horizons=(1, 5, 10, 21, 42, 63))
    out_a = builder.build_from_close(
        close,
        split_end_idx=split_end,
        vol_scale=True,
        cross_sectional_demean=True,
        exposures=exposures,
    )

    # Hard boundary embargo: for EVERY horizon h, sessions t >= split_end - h MUST be NaN / False!
    for h_i, h in enumerate(builder.horizons):
        cutoff = max(0, split_end - h)
        assert not out_a["valid_mask"][cutoff:, :, h_i].any()
        assert torch.isnan(out_a["targets"][cutoff:, :, h_i]).all()
        assert not out_a["horizon_session_mask"][cutoff:, h_i].any()
        if cutoff > 0:
            assert out_a["valid_mask"][:cutoff, :, h_i].all()

    # Exact 0.00e+00 causality under arbitrary future mutation (sessions >= split_end)!
    close_mut = close.clone()
    close_mut[split_end:] = float("nan")
    close_mut[split_end + 5 :] = 1e9
    exp_mut = exposures.clone()
    exp_mut[split_end:] = -999.0
    out_b = builder.build_from_close(
        close_mut,
        split_end_idx=split_end,
        vol_scale=True,
        cross_sectional_demean=True,
        exposures=exp_mut,
    )
    assert torch.equal(out_a["valid_mask"], out_b["valid_mask"])
    valid = out_a["valid_mask"]
    max_diff = float((out_a["targets"][valid] - out_b["targets"][valid]).abs().max().item())
    assert max_diff == 0.0

    # IC decay evaluator: verify exact match vs manual Spearman & monotone decay on 1-day alpha
    raw_mh = builder.build_from_close(close, split_end_idx=split_end, vol_scale=False)
    y_h1 = raw_mh["targets"][:, :, 0]
    pred_h1 = torch.where(
        torch.isfinite(y_h1), 0.7 * y_h1 + 0.3 * torch.randn_like(y_h1) * 0.015, 0.0
    )
    decay = builder.evaluate_ic_decay(pred_h1, raw_mh["targets"], eval_horizons=(1, 5, 10, 21))

    # Manual Spearman verification on h=1
    manual_ics = [
        _spearman_corr_1d(pred_h1[t], raw_mh["targets"][t, :, 0]) for t in range(split_end - 1)
    ]
    mean_man = sum(manual_ics) / len(manual_ics)
    assert float(decay["ic_h1"].item()) == pytest.approx(mean_man, abs=1e-5)
    assert float(decay["ic_h1"].item()) > float(decay["ic_h5"].item())
    assert float(decay["ic_h5"].item()) > float(decay["ic_h21"].item())


def test_causal_post_training_calibrator_mz_cqr_temp_and_size_neutral_abstention() -> None:
    torch.manual_seed(47)
    n_sess, n_a = 20, 120
    n_tot = n_sess * n_a
    bounds = [(s * n_a, (s + 1) * n_a) for s in range(n_sess)]

    def _make_split(seed: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        pred = torch.randn(n_tot, generator=g) * 0.01
        noise = torch.randn(n_tot, generator=g) * 0.015
        # True return has systematic bias + scale distortion (slope=2.4, intercept=+0.008)
        y = 0.008 + 2.4 * pred + noise
        # Severely under-dispersed quantile predictions WITH intentional crossing at q20/q30!
        q_grid = torch.tensor([-0.004, -0.003, -0.001, -0.002, 0.0, 0.001, 0.002, 0.003, 0.004])
        q = (pred.unsqueeze(-1) * 1.0) + q_grid.unsqueeze(0)
        # Heavy-tailed ADV / size proxy + mega-cap confounded multimodal confidence!
        log_adv = torch.randn(n_tot, generator=g) * 1.8 + 14.0
        adv = torch.expm1(log_adv.clamp_min(1.0))
        pure_sig = torch.randn(n_tot, generator=g)
        mm_conf = 0.95 * ((log_adv - log_adv.mean()) / log_adv.std()) + 0.30 * pure_sig
        epist = torch.abs(torch.randn(n_tot, generator=g)) * 0.5 + 0.1
        return dict(pred=pred, y=y, q=q, adv=adv, mm_conf=mm_conf, epist=epist)

    cal = _make_split(100)
    ev = _make_split(200)

    calibrator = CausalPostTrainingCalibrator(
        mz_shrinkage=1e-3,
        abstention_coverages=(0.70, 0.80, 0.90),
        temp_fit_steps=80,
    )
    calibrator.fit_on_cal(
        cal["pred"],
        cal["y"],
        cal_q=cal["q"],
        cal_epistemic_var=cal["epist"],
        cal_multimodal_conf=cal["mm_conf"],
        cal_adv_or_size=cal["adv"],
        cal_bounds=bounds,
    )

    # Zero eval lookahead: re-fitting on identical cal gives bit-exact identical buffers
    buf_snap = {k: v.clone() for k, v in calibrator.named_buffers()}
    ev_out = calibrator.transform(
        ev["pred"],
        q=ev["q"],
        epistemic_var=ev["epist"],
        multimodal_conf=ev["mm_conf"],
        adv_or_size=ev["adv"],
        session_bounds=bounds,
    )
    for k, v in calibrator.named_buffers():
        assert torch.equal(v, buf_snap[k])

    # 1. MZ shrinkage aligns eval slope -> ~1.0 & intercept -> ~0.0 with EXACT 0 RankIC change!
    ic_raw = _spearman_corr_1d(ev["pred"], ev["y"])
    ic_cal = _spearman_corr_1d(ev_out["alpha_cal"], ev["y"])
    assert abs(ic_cal - ic_raw) < 1e-6
    x_c = ev_out["alpha_cal"].double()
    y_c = ev["y"].double()
    dx = x_c - x_c.mean()
    dy = y_c - y_c.mean()
    mz_slope_eval = float(((dx * dy).sum() / (dx * dx).sum()).item())
    mz_int_eval = float((y_c.mean() - mz_slope_eval * x_c.mean()).item())
    assert 0.85 <= mz_slope_eval <= 1.15
    assert abs(mz_int_eval) < 0.003

    # 2. CQR on canonical DEFAULT_QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    assert CANONICAL_9_QUANTILES == DEFAULT_QUANTILES
    assert (
        calibrator.idx_q05,
        calibrator.idx_q10,
        calibrator.idx_q50,
        calibrator.idx_q90,
        calibrator.idx_q95,
    ) == (1, 2, 4, 6, 7)
    in_raw90 = (ev["y"] >= ev["q"][:, 1]) & (ev["y"] <= ev["q"][:, 7])
    raw_cov90 = float(in_raw90.float().mean().item())
    assert raw_cov90 < 0.45
    q_cal = ev_out["q_cal"]
    assert ((q_cal[:, 1:] - q_cal[:, :-1]) >= -1e-7).all(), "Quantile crossing detected!"
    cov80 = float(((ev["y"] >= q_cal[:, 2]) & (ev["y"] <= q_cal[:, 6])).float().mean().item())
    cov90 = float(((ev["y"] >= q_cal[:, 1]) & (ev["y"] <= q_cal[:, 7])).float().mean().item())
    cov98 = float(((ev["y"] >= q_cal[:, 0]) & (ev["y"] <= q_cal[:, 8])).float().mean().item())
    assert cov80 >= 0.77, f"CQR 80% (idx 2..6) coverage too low: {cov80:.4f}"
    assert cov90 >= 0.87, f"CQR 90% (idx 1..7) coverage too low: {cov90:.4f}"
    assert cov98 >= cov90 - 1e-6, f"Outer q01..q99 must cover >= q05..q95: {cov98:.4f}"

    # 3. Temperature-scaled directional calibration lowers NLL & ECE on overconfident raw scores
    raw_prob = torch.sigmoid(
        ((ev["pred"] - cal["pred"].mean()) / cal["pred"].std()) * 5.0
    )  # overconfident
    m_raw = calibrator.compute_directional_calibration_metrics(raw_prob, ev["y"])
    m_cal = calibrator.compute_directional_calibration_metrics(ev_out["prob_up"], ev["y"])
    assert float(m_cal["nll"].item()) < float(m_raw["nll"].item())
    assert float(m_cal["brier"].item()) < float(m_raw["brier"].item())
    assert float(m_cal["ece"].item()) < float(m_raw["ece"].item())

    # 4. Size-Neutralized Conformal Abstention cures #497 mega-cap confound:
    #    raw |corr(mm_conf, size_rank)| > 0.80, orthogonalized |corr| < 1e-5 per session!
    c_perp = ev_out["size_neutral_conf"]
    log_liq = torch.log1p(ev["adv"].clamp_min(0.0))
    for lo, hi in bounds:
        s_rank = torch.argsort(torch.argsort(log_liq[lo:hi], stable=True)).float()
        raw_r = abs(_pearson_corr_1d(ev["mm_conf"][lo:hi], s_rank))
        perp_r = abs(_pearson_corr_1d(c_perp[lo:hi], s_rank))
        assert raw_r > 0.80, f"Expected confounded raw confidence, got r={raw_r:.4f}"
        assert perp_r < 1e-5, f"Residual size confound leaked: r={perp_r:.2e}"

    # Also test batched 2D [S, N] path directly
    ev_2d = calibrator.transform(
        ev["pred"].view(n_sess, n_a),
        epistemic_var=ev["epist"].view(n_sess, n_a),
        multimodal_conf=ev["mm_conf"].view(n_sess, n_a),
        adv_or_size=ev["adv"].view(n_sess, n_a),
    )
    assert torch.allclose(ev_2d["size_neutral_conf"].reshape(-1), c_perp, atol=1e-5)

    # Empirical coverage matches target cutoffs (70%, 80%, 90%) on exchangeable eval
    for cov_pct in (70, 80, 90):
        emp = float(ev_out[f"keep_mask_cov{cov_pct}"].float().mean().item())
        assert abs(emp - cov_pct / 100.0) < 0.05, f"cov{cov_pct} drifted to {emp:.4f}"

    # 5. Adversarial NaN-safety: NaN in cal_q MUST NOT poison cqr buffers or eval q_cal, and
    #    NaN epistemic_var MUST fail-closed (abstain=True, keep=False, uncertainty=+inf)!
    cal_q_nan = cal["q"].clone()
    cal_q_nan[0, 4] = float("nan")
    cal_q_nan[17, 1] = float("inf")
    cal_ep_nan = cal["epist"].clone()
    cal_ep_nan[:15] = float("nan")

    cal_nan = CausalPostTrainingCalibrator(temp_fit_steps=20)
    with _LiveHostSyncDetector() as det_nan:
        cal_nan.fit_on_cal(
            cal["pred"],
            cal["y"],
            cal_q=cal_q_nan,
            cal_epistemic_var=cal_ep_nan,
            cal_multimodal_conf=cal["mm_conf"],
            cal_adv_or_size=cal["adv"],
            cal_bounds=bounds,
        )
        ep_ev_probe = torch.tensor([float("nan"), 0.12, 10.0], dtype=torch.float32)
        ev_nan = cal_nan.transform(
            ev["pred"][:3],
            q=ev["q"][:3],
            epistemic_var=ep_ev_probe,
        )
    assert det_nan.sync_ops == []
    assert torch.isfinite(cal_nan.cqr_med_shift)
    assert torch.isfinite(cal_nan.cqr_delta_80)
    assert torch.isfinite(cal_nan.cqr_delta_90)
    assert torch.isfinite(ev_nan["q_cal"]).all()
    assert torch.isinf(ev_nan["combined_uncertainty"][0])
    assert float(ev_nan["combined_uncertainty"][0].item()) > 0.0
    for cov_pct in (70, 80, 90):
        km = ev_nan[f"keep_mask_cov{cov_pct}"]
        assert bool(km[0].item()) is False, f"NaN epistemic_var must abstain at cov{cov_pct}!"
        assert bool(km[1].item()) is True
        assert bool(km[2].item()) is False


def test_causal_tta_shift_adapter_and_turnover_shaper_causality_oob_n6000() -> None:
    torch.manual_seed(61)
    # (F1) CausalTestTimeShiftAdapter: strict < t causality + 100-sigma shock / NaN safety
    tta_a = CausalTestTimeShiftAdapter(num_features=16, ema_alpha=0.1, clip_z=5.0)
    tta_b = CausalTestTimeShiftAdapter(num_features=16, ema_alpha=0.1, clip_z=5.0)
    seq = [torch.randn(64, 16) for _ in range(12)]
    seq_mut = [x.clone() for x in seq]
    seq_mut[7] = seq_mut[7] * 500.0 + 100.0
    seq_mut[8][0, :] = float("nan")

    outs_a = [tta_a(x)["x_norm"] for x in seq]
    outs_b = [tta_b(x)["x_norm"] for x in seq_mut]
    # All sessions t <= 6 MUST be bit-exact identical (0.00e+00 future leakage!)
    for t in range(7):
        assert float((outs_a[t] - outs_b[t]).abs().max().item()) == 0.0
    # Extreme shock & NaNs produce 0 NaNs and stay strictly within [-clip_z, +clip_z]
    for t in range(12):
        assert torch.isfinite(outs_b[t]).all()
        assert float(outs_b[t].abs().max().item()) <= 5.0 + 1e-6

    # (F2) TurnoverAwareAlphaShaper: OOB asset_id safety, churn reduction, learnable grad, N=6,000
    shaper = TurnoverAwareAlphaShaper(
        inertia_gamma=0.4, learnable_gamma=True, max_asset_table=32768
    )
    ids_t0 = torch.tensor([0, 1, 2, 3, -1, 99999], dtype=torch.long)
    a_t0 = torch.tensor([2.0, -1.0, 0.5, -0.5, 50.0, -50.0], dtype=torch.float32)
    out0 = shaper(a_t0, ids_t0)
    assert float(out0["surviving_frac"].item()) == 0.0
    # Verify OOB ids (-1, 99999) NEVER clobbered asset_id == 0!
    z0_expected = (a_t0[0] - a_t0.mean()) / a_t0.std()
    assert torch.allclose(shaper.prev_alpha_table[0], z0_expected, atol=1e-5)
    assert torch.allclose(out0["alpha_shaped"][0], a_t0[0], atol=1e-5)
    assert int(shaper.prev_step_table[0].item()) == 0
    assert int(shaper.prev_step_table[shaper.max_asset_table].item()) == -1

    # Multi-horizon scale consistency: preserve_input_scale=True keeps [N, 6] std ~0.010 across all!
    sh_mh = TurnoverAwareAlphaShaper(
        inertia_gamma=0.35, max_asset_table=256, preserve_input_scale=True
    )
    ids_mh = torch.arange(100, dtype=torch.long)
    a_mh0 = torch.randn(100, 6, dtype=torch.float32) * 0.010
    a_mh1 = torch.randn(100, 6, dtype=torch.float32) * 0.010
    _ = sh_mh(a_mh0, ids_mh)
    o_mh1 = sh_mh(a_mh1, ids_mh)["alpha_shaped"]
    assert float(o_mh1[:, 0].std().item()) == pytest.approx(
        float(a_mh1[:, 0].std().item()), rel=1e-4
    )
    assert float(o_mh1[:, 0].std().item()) < 0.05  # NEVER inflated 100x to 1.0!
    assert torch.equal(o_mh1[:, 1:], a_mh1[:, 1:])

    # preserve_input_scale=False emits unit-std z-scores
    sh_z = TurnoverAwareAlphaShaper(
        inertia_gamma=0.35, max_asset_table=256, preserve_input_scale=False
    )
    o_z = sh_z(a_mh0, ids_mh)["alpha_shaped"]
    assert float(o_z[:, 0].std().item()) == pytest.approx(1.0, abs=1e-4)

    # Next session: assets 0, 1, 2 survive; asset 42 is a fresh IPO; -5 is OOB
    ids_t1 = torch.tensor([0, 1, 2, 42, -5], dtype=torch.long)
    a_t1 = torch.tensor([-1.5, 1.8, -0.9, 0.7, 0.2], dtype=torch.float32)
    out1 = shaper(a_t1, ids_t1)
    assert float(out1["surviving_frac"].item()) == pytest.approx(3.0 / 5.0, abs=1e-6)
    assert float(out1["shaped_churn"].item()) < float(out1["raw_churn"].item())
    out1["alpha_shaped"].square().sum().backward()
    assert shaper.gamma_logit.grad is not None and torch.isfinite(shaper.gamma_logit.grad)
    assert float(shaper.gamma_logit.grad.abs().item()) > 0.0

    # Strict causality across multi-session replay
    sh_c1 = TurnoverAwareAlphaShaper(inertia_gamma=0.35, max_asset_table=256)
    sh_c2 = TurnoverAwareAlphaShaper(inertia_gamma=0.35, max_asset_table=256)
    ids_seq = [torch.arange(32, dtype=torch.long) for _ in range(6)]
    a_seq = [torch.randn(32) for _ in range(6)]
    a_seq_mut = [x.clone() for x in a_seq]
    a_seq_mut[4] = -a_seq_mut[4] * 10.0
    r1 = [sh_c1(a, i)["alpha_shaped"] for a, i in zip(a_seq, ids_seq, strict=True)]
    r2 = [sh_c2(a, i)["alpha_shaped"] for a, i in zip(a_seq_mut, ids_seq, strict=True)]
    for t in range(4):
        assert float((r1[t] - r2[t]).abs().max().item()) == 0.0

    # Full-universe N=6,000 O(N) strict FP32 scaling across asset_id up to 32,767
    sh_6k = TurnoverAwareAlphaShaper(inertia_gamma=0.3, max_asset_table=32768)
    ids_6k = torch.linspace(0, 32767, 6000).long()
    a1_6k = torch.randn(6000, 2, dtype=torch.float32)
    a2_6k = torch.randn(6000, 2, dtype=torch.float32)
    o1 = sh_6k(a1_6k, ids_6k)
    o2 = sh_6k(a2_6k, ids_6k)
    assert o1["alpha_shaped"].shape == (6000, 2)
    assert o2["alpha_shaped"].dtype == torch.float32
    assert torch.isfinite(o2["alpha_shaped"]).all()
    assert float(o2["shaped_churn"].item()) < float(o2["raw_churn"].item())


def test_adaptive_convergence_anti_underfitting_warmup_and_grokking() -> None:
    ctrl = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(
            min_epochs=4,
            max_epochs=20,
            patience=2,
            min_delta=5e-4,
            warmdown_epochs=2,
            grokking_grace_epochs=2,
            underfit_loss_rel_drop=0.05,
        )
    )
    # Warmup epochs 1..3: flat val MUST NOT trigger warmdown or stop
    losses = [2.00, 1.70, 1.40, 1.15, 0.90]
    for ep_i, tl in enumerate(losses[:3], start=1):
        out = ctrl.step_epoch(val_rank_ic=0.010, val_icir=0.10, val_crps=0.02, train_loss=tl)
        assert out["epochs_run"] == ep_i
        assert out["underfit_cleared"] is False
        assert out["in_warmdown"] is False
        assert out["should_stop"] is False

    # Grokking grace epochs 4..5: train_loss still descending steeply (>5%/ep) with 0 overfit gap
    for tl in losses[3:]:
        out = ctrl.step_epoch(
            val_rank_ic=0.010, val_icir=0.10, val_crps=0.02, train_rank_ic=0.012, train_loss=tl
        )
        assert out["underfit_cleared"] is False
        assert out["in_warmdown"] is False
        assert out["should_stop"] is False

    # Epoch 6: grokking breakthrough! val jumps cleanly -> resets patience, clears underfitting
    out6 = ctrl.step_epoch(
        val_rank_ic=0.075, val_icir=0.80, val_crps=0.01, train_rank_ic=0.080, train_loss=0.88
    )
    assert out6["is_best_epoch"] is True
    assert out6["best_val_epoch"] == 6
    assert out6["underfit_cleared"] is True
    assert out6["should_stop"] is False
    assert out6["val_score"] == pytest.approx(
        compute_val_composite_score(0.075, val_icir=0.80, val_crps=0.01), abs=1e-9
    )


def test_adaptive_convergence_plateau_wsd_warmdown_ema_and_zero_sync() -> None:
    torch.manual_seed(103)
    model = nn.Sequential(nn.Linear(12, 16), nn.LayerNorm(16), nn.Linear(16, 1))
    opt = torch.optim.AdamW(
        [
            {"params": [model[0].weight], "lr": 1e-3, "weight_decay": 0.04},
            {
                "params": [
                    model[0].bias,
                    model[1].weight,
                    model[1].bias,
                    model[2].weight,
                    model[2].bias,
                ],
                "lr": 5e-4,
                "weight_decay": 0.0,
            },
        ]
    )
    ema = CausalWeightEMA(model, decay=0.95, mode="hybrid_wsd_swa", swa_start_step=10**9)
    ctrl = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(
            min_epochs=3,
            max_epochs=15,
            patience=2,
            min_delta=5e-4,
            warmdown_epochs=3,
            grokking_grace_epochs=0,
        ),
        optimizer=opt,
    )

    # Improving epochs 1..2, then plateau epochs 3..4 -> triggers WSD warmdown at epoch 4
    val_ics = [0.020, 0.055, 0.054, 0.053, 0.052, 0.051, 0.050]
    wd_lrs: list[float] = []
    wd_wds: list[float] = []
    step_ctr = 0

    with _LiveHostSyncDetector() as det:
        for v_ic in val_ics:
            if ctrl.in_warmdown:
                for sub_s in range(2):
                    ctrl.step_warmdown_optimizer(
                        opt,
                        step_in_warmdown=(ctrl.warmdown_epochs_completed * 2) + sub_s,
                        total_warmdown_steps=3 * 2,
                    )
                    # wd == 0 group MUST remain strictly 0.0 across every warmdown step!
                    assert opt.param_groups[1]["weight_decay"] == 0.0
                    wd_lrs.append(float(opt.param_groups[0]["lr"]))
                    wd_wds.append(float(opt.param_groups[0]["weight_decay"]))
                    ema.update(step_idx=step_ctr)
                    step_ctr += 1
            else:
                ema.update(step_idx=step_ctr)
                step_ctr += 1

            out = ctrl.step_epoch(val_rank_ic=v_ic, val_icir=0.40, val_crps=0.015)
            if out["warmdown_just_started"]:
                ema.swa_start_step = step_ctr
            if out["should_stop"]:
                break

    assert det.sync_ops == [], f"Live host sync detected during adaptive stop: {det.sync_ops}"
    assert out["should_stop"] is True
    assert out["stop_reason"] == "converged_after_wsd_warmdown"
    assert out["restore_best_val_or_ema"] is True
    assert out["best_val_epoch"] == 2
    assert out["warmdown_started_epoch"] == 4
    assert out["epochs_run"] == 7
    assert out["underfit_cleared"] is True
    assert out["overfit_blocked"] is False
    assert ema.swa_count == 6
    assert len(wd_lrs) == 6
    assert all(wd_lrs[i] >= wd_lrs[i + 1] - 1e-12 for i in range(len(wd_lrs) - 1))
    assert all(wd_wds[i] >= wd_wds[i + 1] - 1e-12 for i in range(len(wd_wds) - 1))
    assert wd_lrs[-1] == pytest.approx(0.0, abs=1e-9)
    assert wd_wds[-1] == pytest.approx(0.0, abs=1e-9)


def test_adaptive_convergence_overfit_gap_erank_collapse_and_safety_cap() -> None:
    # (1) Train-val gap expansion velocity -> overfit_gap_guard_warmdown
    ctrl_ov = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(
            min_epochs=3,
            max_epochs=20,
            patience=10,
            warmdown_epochs=2,
            overfit_gap_patience=2,
            overfit_gap_tol=0.025,
            overfit_gap_vel_tol=0.004,
        )
    )
    seq_ov = [
        (0.030, 0.040),
        (0.050, 0.060),  # best val ep=2
        (0.045, 0.100),  # gap=0.055 (strike 1)
        (0.040, 0.145),  # gap=0.105 (strike 2 -> overfit guard triggers warmdown!)
        (0.039, 0.140),  # warmdown 1/2
        (0.038, 0.135),  # warmdown 2/2 -> stop
    ]
    out_ov: dict[str, object] = {}
    for v_ic, t_ic in seq_ov:
        out_ov = ctrl_ov.step_epoch(val_rank_ic=v_ic, train_rank_ic=t_ic)
        if out_ov["should_stop"]:
            break
    assert out_ov["should_stop"] is True
    assert out_ov["stop_reason"] == "overfit_gap_guard_warmdown"
    assert out_ov["overfit_blocked"] is True
    assert out_ov["restore_best_val_or_ema"] is True
    assert out_ov["best_val_epoch"] == 2
    assert out_ov["warmdown_started_epoch"] == 4
    assert float(out_ov["peak_train_val_gap"]) == pytest.approx(0.105, abs=1e-6)

    # (2) eRank collapse guard -> immediate erank_collapse_guard protecting pre-collapse weights
    #     strictly when stagnant/degrading past min_epochs (NEVER while actively improving!).
    ctrl_er = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(
            min_epochs=2,
            max_epochs=20,
            patience=10,
            min_erank_ratio=0.10,
            erank_patience=2,
        )
    )
    r1 = ctrl_er.step_epoch(val_rank_ic=0.04, erank=32.0, hidden_dim=64)
    assert r1["should_stop"] is False
    # Improving epoch (`0.04 -> 0.05`) resets collapse strikes even with low erank_ratio!
    r2 = ctrl_er.step_epoch(val_rank_ic=0.05, erank=4.0, hidden_dim=64)
    assert r2["should_stop"] is False
    assert ctrl_er.erank_collapse_strikes == 0
    # Two consecutive stagnant low-rank epochs past min_epochs -> erank_collapse_guard fires!
    r3 = ctrl_er.step_epoch(val_rank_ic=0.04, erank=3.0, hidden_dim=64)
    assert r3["should_stop"] is False
    assert ctrl_er.erank_collapse_strikes == 1
    r4 = ctrl_er.step_epoch(val_rank_ic=0.03, erank=2.5, hidden_dim=64)
    assert r4["should_stop"] is True
    assert r4["stop_reason"] == "erank_collapse_guard"
    assert r4["overfit_blocked"] is True
    assert r4["restore_best_val_or_ema"] is True
    assert r4["best_val_epoch"] == 2

    # (3) Continuously improving curve hits max_epochs_safety_cap + NaN safety
    ctrl_cap = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=5, patience=3, warmdown_epochs=2)
    )
    out_cap: dict[str, object] = {}
    for ep_i in range(1, 6):
        out_cap = ctrl_cap.step_epoch(
            val_rank_ic=0.01 * ep_i,
            val_crps=float("nan") if ep_i == 2 else 0.01,
        )
    assert out_cap["should_stop"] is True
    assert out_cap["stop_reason"] == "max_epochs_safety_cap"
    assert out_cap["best_val_epoch"] == 5
    assert out_cap["epochs_run"] == 5
    assert out_cap["overfit_blocked"] is False


def test_jepa_pretrain_convergence_dynamic_stop_and_rank_collapse_deferral() -> None:
    # (1) Healthy eRank: converges dynamically well before max_pretrain_epochs
    j_ctrl = JEPAPretrainConvergenceController(
        JEPAConvergenceConfig(
            min_pretrain_epochs=3,
            max_pretrain_epochs=15,
            patience=2,
            rel_tol=0.01,
            ema_alpha=0.5,
            min_erank=8.0,
        )
    )
    losses = [1.00, 0.70, 0.698, 0.697, 0.697, 0.697, 0.697, 0.697, 0.697, 0.697, 0.697, 0.697]
    out_j: dict[str, object] = {}
    for v_l in losses:
        out_j = j_ctrl.step_epoch(val_jepa_loss=v_l, participation_rank=16.0)
        if out_j["should_stop"]:
            break
    assert out_j["should_stop"] is True
    assert out_j["stop_reason"] == "jepa_converged"
    assert int(out_j["epochs_run"]) < 15
    assert int(out_j["epochs_run"]) >= 3
    assert out_j["erank_healthy"] is True

    # (2) Collapsed eRank (< min_erank): MUST defer stopping until eRank recovers!
    j_def = JEPAPretrainConvergenceController(
        JEPAConvergenceConfig(
            min_pretrain_epochs=2,
            max_pretrain_epochs=10,
            patience=2,
            rel_tol=0.01,
            ema_alpha=0.5,
            min_erank=10.0,
        )
    )
    seq_def = [
        (0.50, 3.0),
        (0.50, 3.0),
        (0.50, 3.5),  # stagnant >= 2 & ep >= 2, BUT eRank=3.5 < 10.0 -> MUST defer!
        (0.50, 4.0),  # still collapsed -> MUST defer!
        (0.50, 12.5),  # eRank recovered >= 10.0 -> NOW allowed to converge cleanly!
    ]
    res_def: list[dict[str, object]] = []
    for vl, er in seq_def:
        r = j_def.step_epoch(val_jepa_loss=vl, participation_rank=er)
        res_def.append(r)
        if r["should_stop"]:
            break
    assert res_def[2]["should_stop"] is False and res_def[2]["deferred_due_to_low_erank"] is True
    assert res_def[3]["should_stop"] is False and res_def[3]["deferred_due_to_low_erank"] is True
    assert res_def[-1]["should_stop"] is True
    assert res_def[-1]["stop_reason"] == "jepa_converged"
    assert int(res_def[-1]["low_erank_deferral_count"]) >= 2

    # (3) NaN safety + live zero-sync check paired with CrossSectionalJEPAPretrainer
    jepa = CrossSectionalJEPAPretrainer(
        modality_dims=(8, 6, 4), hidden_dim=32, n_landmarks=8, n_heads=4
    )
    mods = [torch.randn(32, 8), torch.randn(32, 6), torch.randn(32, 4)]
    gen = torch.Generator().manual_seed(55)
    with _LiveHostSyncDetector() as det:
        j_out = jepa(mods, generator=gen)
        j_out["total_loss"].backward()
        jepa.update_target_ema()
        nan_res = j_def.step_epoch(val_jepa_loss=float("nan"), participation_rank=float("nan"))
    assert det.sync_ops == []
    assert nan_res["erank_healthy"] is False

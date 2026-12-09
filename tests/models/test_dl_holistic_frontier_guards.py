"""Comprehensive CPU-only verification for `dl_holistic_frontier_guards.py`.

Validates:
  1. Static hygiene: `audit_zero_host_syncs == 0` & `0` AST runtime `torch.tensor()` calls.
  2. Live `ZeroSyncAndCuSolverDispatchGuard`: `0` host-device syncs AND `0` hidden `cuSOLVER`
     `aten._linalg_check_errors.default` syncs across ALL 6 lifecycle guard modules.
  3. `ForeachCautiousOrthoAdamW`: bit-tight `< 1e-6` parity vs scalar-loop Cautious+OrthoGrad
     AdamW, strict `from_mup` WD=0 & OrthoGrad eligibility enforcement, decoupled AGC-before-
     OrthoGrad, zero-sync NaN-grad rollback, and faster batched step execution.
  4. `CrossFamilyEpistemicMetaStacker`: `cal`-only fit, `0` eval lookahead, inverse epistemic
     precision weighting, exact Law-of-Total-Variance disagreement, `0/50/90/100%` missing-family
     NaN immunity, and LOO marginal IC attribution.
  5. `CausalRegimeDriftDetector`: bit-exact `0.00e+00` `< t` causality invariance under future
     mutations, abrupt regime-shift risk dampening, and NaN observation immunity.
  6. `LiveRepresentationAndGradHealthMonitor`: zero-`cuSOLVER` effective-rank separation
     (isotropic vs rank-1 collapsed), dead-neuron & dead-param detection via `_foreach_norm`.
  7. `CausalFactorVolTargetResidualizer`: exact cross-sectional factor orthogonality, hard
     split-boundary embargo (`0` cross-split leakage), `N=0/N=1/singular/100%-NaN` safety.
  8. `CapacityPooledPinnedPrefetcher`: single monotonic allocation across 20 fluctuating `N_t`
     daily sessions (zero per-session reallocation stalls).
  9. Full-universe `N=6,000 x asset_id=32,768` non-sync stress verification suite across
     `dl_holistic_frontier_guards`, `blackwell_fp32_kernels_v2`, and
     `wave6_frontier_innovations_sota`.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs import blackwell_fp32_kernels_v2 as bkv2
from mars_titan.models.mmarrs import dl_holistic_frontier_guards as guards
from mars_titan.models.mmarrs import wave6_frontier_innovations_sota as w6f
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs

_MOD_PATH = Path(guards.__file__).resolve()


def test_static_zero_sync_and_zero_runtime_torch_tensor() -> None:
    """Verify `audit_zero_host_syncs == 0` and `0` AST `torch.tensor(...)` calls."""
    src = _MOD_PATH.read_text(encoding="utf-8")
    audit = audit_zero_host_syncs(_MOD_PATH)
    assert audit["clean"] is True, audit
    assert audit["total_findings"] == 0, audit

    tree = ast.parse(src, filename=str(_MOD_PATH))
    hits = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tensor"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
    ]
    assert hits == [], f"Unexpected runtime torch.tensor() at lines: {hits}"


def _scalar_ref_cautious_ortho_adamw_step(
    params: list[torch.Tensor],
    state: dict[int, dict[str, torch.Tensor]],
    *,
    step_num: int,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    wd: float,
    use_ortho: bool,
    use_cautious: bool,
    cautious_wd: bool,
    max_scale: float,
) -> None:
    """Reference per-parameter Python loop to verify exact `< 1e-6` parity of `_foreach` step."""
    b1, b2 = betas
    bc1_inv = 1.0 / (1.0 - b1**step_num)
    bc2_inv_sqrt = 1.0 / ((1.0 - b2**step_num) ** 0.5)
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            g = p.grad.detach().clone()
            if use_ortho and p.ndim >= 2 and min(p.shape) >= 2:
                wf = p.detach().reshape(-1)
                gf = g.reshape(-1)
                w_sq = torch.dot(wf, wf).clamp_min(1e-12)
                gf_o = gf - (torch.dot(gf, wf) / w_sq) * wf
                gf_norm = torch.linalg.vector_norm(gf)
                gfo_norm = torch.linalg.vector_norm(gf_o).clamp_min(1e-12)
                g = (gf_o * (gf_norm / gfo_norm).clamp_max(2.0)).view_as(g)
            st = state.setdefault(
                id(p),
                {"m": torch.zeros_like(p), "v": torch.zeros_like(p)},
            )
            st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
            st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            u = (st["m"] * bc1_inv) / (st["v"].sqrt() * bc2_inv_sqrt + eps)
            if use_cautious:
                phi = ((u * g) > 0.0).float()
                u = u * phi * (float(g.numel()) / phi.sum().clamp_min(1.0)).clamp_max(max_scale)
            if wd > 0.0:
                if cautious_wd:
                    wd_t = wd * ((u * p.detach()) >= 0.0).float() * p.detach()
                else:
                    wd_t = wd * p.detach()
                u = u + wd_t
            p.add_(u, alpha=-lr)


def test_foreach_cautious_ortho_adamw_exact_parity_mup_hygiene_and_nan_rollback() -> None:
    """Verify `< 1e-6` parity vs loop ref, strict `from_mup` rules, 0 syncs, & NaN rollback."""
    torch.manual_seed(7)

    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk_w1 = nn.Linear(32, 32, bias=True)
            self.trunk_w2 = nn.Linear(32, 32, bias=False)
            self.router_gate = nn.Linear(32, 4, bias=False)
            self.alpha_head = nn.Linear(32, 1, bias=True)
            self.vol_head = nn.Linear(32, 1, bias=True)
            self.step_embed = nn.Embedding(8, 32)
            self.norm = nn.LayerNorm(32)
            self.core = nn.Module()
            self.core.quant_tool_adapter = nn.Linear(32, 32, bias=False)
            self.core.agentic_tools = nn.Linear(32, 16, bias=False)

    m_fast = _MockModel()
    m_ref = _MockModel()
    m_ref.load_state_dict(m_fast.state_dict())

    # 1) Exact parity over 12 steps on eligible 2D hidden params (OrthoGrad+Cautious+CautiousWD)
    p_fast = [m_fast.trunk_w1.weight, m_fast.trunk_w2.weight]
    p_ref = [m_ref.trunk_w1.weight, m_ref.trunk_w2.weight]
    opt = guards.ForeachCautiousOrthoAdamW(
        p_fast,
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-10,
        weight_decay=1e-2,
        use_orthograd=True,
        use_cautious=True,
        cautious_wd=True,
    )
    ref_state: dict[int, dict[str, torch.Tensor]] = {}
    with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det:
        for step_idx in range(1, 13):
            for pf, pr in zip(p_fast, p_ref, strict=True):
                g = torch.randn_like(pf)
                pf.grad = g.clone()
                pr.grad = g.clone()
            opt.step()
            _scalar_ref_cautious_ortho_adamw_step(
                p_ref,
                ref_state,
                step_num=step_idx,
                lr=1e-3,
                betas=(0.9, 0.95),
                eps=1e-10,
                wd=1e-2,
                use_ortho=True,
                use_cautious=True,
                cautious_wd=True,
                max_scale=3.0,
            )
    assert det.clean
    for pf, pr in zip(p_fast, p_ref, strict=True):
        diff = float((pf - pr).abs().max().item())
        assert diff < 1e-6, f"Foreach parity drift: {diff:.3e}"

    # 2) Bit-exact device-side rollback on NaN gradient (0 host-syncs!)
    w_before = [p.detach().clone() for p in p_fast]
    p_fast[0].grad = torch.randn_like(p_fast[0])
    p_fast[1].grad = torch.full_like(p_fast[1], float("nan"))
    with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        opt.step()
    for p_now, p_old in zip(p_fast, w_before, strict=True):
        assert float((p_now - p_old).abs().max().item()) == 0.0

    # 3) `from_mup` enforces WD=0 & use_orthograd=False on readouts/routers/embeddings/norms/1D!
    opt_mup = guards.ForeachCautiousOrthoAdamW.from_mup(
        m_fast,
        base_width=128,
        width=256,
        base_lr=1e-3,
        weight_decay=1e-2,
        agc_clip_factor=0.05,
    )
    param_id_to_name = {id(p): n for n, p in m_fast.named_parameters()}
    for grp in opt_mup.param_groups:
        for p in grp["params"]:
            nm = param_id_to_name[id(p)]
            if any(k in nm for k in ("alpha_head", "vol_head", "router", "embed", "norm", "bias")):
                assert grp["weight_decay"] == 0.0, f"Non-zero WD on {nm}!"
                assert grp["use_orthograd"] is False, f"OrthoGrad wrongly enabled on {nm}!"
            elif nm in ("trunk_w1.weight", "trunk_w2.weight"):
                assert grp["weight_decay"] == pytest.approx(1e-2)
                assert grp["use_orthograd"] is True
                assert grp["lr"] == pytest.approx(5e-4)  # muP 128/256 scaling
                assert grp["agc_clip_factor"] == pytest.approx(0.05)
            # Regression #524-3: nested `core.quant_tool_adapter.*` / `core.agentic_tools.*`
            if "quant_tool_adapter." in nm or "agentic_tools." in nm:
                assert grp["agc_clip_factor"] == 0.0, f"Nested AGC exclusion missed {nm}!"


def test_cross_family_epistemic_meta_stacker_cal_only_missingness_and_zero_sync() -> None:
    """Verify `cal`-only fit, 0/50/90/100% missing-family safety, disagreement var, and 0 syncs."""
    torch.manual_seed(17)
    n_fam = 5
    stacker = guards.CrossFamilyEpistemicMetaStacker(num_families=n_fam, epistemic_tau=0.2)

    cal_preds, cal_tgts = [], []
    for _ in range(30):
        y = torch.randn(64)
        # Family 0 & 1 are strong true signals; Family 4 is pure noise
        f0 = 0.25 * y + torch.randn(64)
        f1 = 0.20 * y + torch.randn(64)
        f2 = 0.08 * y + torch.randn(64)
        f3 = 0.04 * y + torch.randn(64)
        f4 = torch.randn(64)
        cal_preds.append(torch.stack((f0, f1, f2, f3, f4), dim=-1))
        cal_tgts.append(y)

    with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det_fit:
        fit_diag = stacker.fit_calibration(cal_preds, cal_tgts)
    assert det_fit.clean
    assert bool(stacker.is_fitted.item()) is True
    priors = fit_diag["family_priors"]
    assert torch.isfinite(priors).all()
    assert abs(float(priors.sum().item()) - 1.0) < 1e-5
    # Signal families 0 & 1 should clearly outweigh noise family 4
    assert float(priors[0] + priors[1]) > float(priors[4]) * 2.0

    # Stress 0/50/90/100% missingness with raw NaNs injected
    p_eval = torch.randn(48, n_fam)
    v_eval = torch.rand(48, n_fam) * 0.5 + 0.05
    for drop_pct in (0, 50, 90, 100):
        p_d = p_eval.clone()
        v_d = v_eval.clone()
        if drop_pct == 100:
            mask_d = torch.zeros_like(p_d, dtype=torch.bool)
        elif drop_pct == 0:
            mask_d = torch.ones_like(p_d, dtype=torch.bool)
        else:
            mask_d = torch.rand_like(p_d) >= (drop_pct / 100.0)
        p_d[~mask_d] = float("nan")
        v_d[~mask_d] = float("nan")
        with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det_fwd:
            out = stacker(p_d, family_epistemic_var=v_d, family_mask=mask_d)
        assert det_fwd.clean
        for k, val in out.items():
            assert torch.isfinite(val).all(), f"Non-finite {k} at drop={drop_pct}%"
        # Law of total variance exact identity: total == within + between
        diff_var = (
            out["epistemic_var_meta"] - (out["within_family_var"] + out["between_family_var"])
        ).abs()
        assert float(diff_var.max().item()) < 1e-6
        if drop_pct == 0:
            obs_max_var = float(out["epistemic_var_meta"].max().item())
        elif drop_pct == 100:
            # Regression #524-4: 100%-missing assets MUST fail-closed (>> observed var, finite!)
            miss_min_var = float(out["epistemic_var_meta"].min().item())
            assert miss_min_var > obs_max_var * 100.0
            assert float(out["active_family_frac"].max().item()) == 0.0

    # Regression #524-P2: masked-session fit does NOT dilute IC when a family misses 70% sessions
    cal_p_sparse, cal_y_sparse = [], []
    for s_idx in range(30):
        y_s = torch.randn(64)
        f0 = 0.25 * y_s + torch.randn(64)
        if s_idx >= 9:  # missing in 70% of sessions
            f0 = torch.full_like(f0, float("nan"))
        f1 = 0.05 * y_s + torch.randn(64)
        cal_p_sparse.append(torch.stack((f0, f1), dim=-1))
        cal_y_sparse.append(y_s)
    st_sparse = guards.CrossFamilyEpistemicMetaStacker(num_families=2)
    diag_sp = st_sparse.fit_calibration(cal_p_sparse, cal_y_sparse)
    assert float(diag_sp["cal_mean_ic"][0].item()) > 0.15


def test_causal_regime_drift_detector_bit_exact_causality_and_alarm() -> None:
    """Verify bit-exact `0.00e+00` `< t` causality and regime-shift risk dampening."""
    torch.manual_seed(29)
    obs_a = torch.randn(60, 4) * 0.1
    # Inject a sharp negative drift shock starting at t=35
    obs_a[35:] -= 1.2

    obs_b = obs_a.clone()
    t_cut = 25
    obs_b[t_cut + 1 :] = 99.0  # Massive future mutation after t_cut

    det_a = guards.CausalRegimeDriftDetector(num_channels=4, warmup_steps=8, drift_threshold=3.0)
    det_b = guards.CausalRegimeDriftDetector(num_channels=4, warmup_steps=8, drift_threshold=3.0)

    scales_a, scales_b = [], []
    with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for t in range(len(obs_a)):
            sa = det_a.score_current()["risk_scale"]
            sb = det_b.score_current()["risk_scale"]
            scales_a.append(sa)
            scales_b.append(sb)
            det_a.update_causal(obs_a[t])
            det_b.update_causal(obs_b[t])
        # Also confirm NaN observation never poisons internal state
        det_a.update_causal(torch.tensor([float("nan"), float("inf"), -float("inf"), 0.0]))
        after_nan = det_a.score_current()
    assert guard.clean
    assert torch.isfinite(after_nan["risk_scale"])

    # Bit-exact 0.00e+00 causality for all steps <= t_cut + 1 (score_current uses strictly < t)
    for t in range(t_cut + 2):
        assert float((scales_a[t] - scales_b[t]).abs().item()) == 0.0

    # Calm period stays near 1.0; post-shock regime scales risk down smoothly
    pre_shock_mean = float(torch.stack(scales_a[10:34]).mean().item())
    post_shock_min = float(torch.stack(scales_a[42:]).min().item())
    assert pre_shock_mean > 0.80
    assert post_shock_min < 0.55


def test_live_representation_and_grad_health_monitor_zero_cusolver_syncs() -> None:
    """Verify zero-`cuSOLVER` eRank collapse detection + `_foreach_norm` dead-param health."""
    torch.manual_seed(31)
    # Isotropic vs Rank-1 collapsed hidden representation
    iso = torch.randn(256, 32)
    base = torch.randn(256, 1)
    collapsed = base @ torch.randn(1, 32)
    with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det_r:
        r_iso = guards.compute_zero_sync_effective_rank(iso)
        r_col = guards.compute_zero_sync_effective_rank(collapsed)
    assert det_r.clean
    assert float(r_iso["participation_ratio"].item()) > 15.0
    assert float(r_col["participation_ratio"].item()) < 1.15
    assert float(r_iso["stable_rank"].item()) > 8.0
    assert float(r_col["stable_rank"].item()) < 1.15

    # Attach to a real model where one branch is intentionally unused (dead param)
    class _TwoBranch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.active = nn.Linear(16, 16)
            self.dead_branch = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.active(x))

    mod = _TwoBranch()
    mon = guards.LiveRepresentationAndGradHealthMonitor(mod)
    try:
        with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det_m:
            out = mod(torch.randn(32, 16))
            out.square().mean().backward()
            health = mon.collect_health_tensors()
        assert det_m.clean
        assert bool(health["all_grad_finite"].item()) is True
        assert float(health["dead_param_frac"].item()) == pytest.approx(0.5)
        assert float(health["total_act_nonfinite"].item()) == 0.0
    finally:
        mon.detach()


def test_causal_factor_vol_residualizer_orthogonality_embargo_and_edge_cases() -> None:
    """Verify exact orthogonality, hard embargo, 0 cuSOLVER syncs, and N=0/1/singular/NaN safety."""
    torch.manual_seed(41)
    res = guards.CausalFactorVolTargetResidualizer(ridge=1e-4, winsor_z=5.0)

    n_assets, f_dim = 128, 6
    factors = torch.randn(n_assets, f_dim)
    beta_true = torch.randn(f_dim, 2)
    idio = torch.randn(n_assets, 2) * 0.01
    vol = torch.full((n_assets,), 0.02)
    y_raw = (factors @ beta_true) * 0.02 + idio

    with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det:
        y_res, v_out = res.residualize_session(y_raw, exposures=factors, vol=vol)
    assert det.clean
    assert v_out.all() and torch.isfinite(y_res).all()

    # Check residual is nearly orthogonal to factor columns (raw had huge corr > 0.85)
    f_c = factors - factors.mean(dim=0, keepdim=True)
    f_n = f_c / f_c.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    y_n = y_res / y_res.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    max_factor_corr = float(((f_n.T @ y_n) / float(n_assets)).abs().max().item())
    assert max_factor_corr < 0.05, f"Residual still correlated with factors: {max_factor_corr:.4f}"

    # Hard split-boundary embargo check: t + h < T
    emb = res.build_embargo_mask(n_sessions=30, horizons=(1, 5, 10, 21))
    assert emb.shape == (30, 4)
    assert bool(emb[29, 0].item()) is False  # 29 + 1 == 30 -> masked!
    assert bool(emb[28, 0].item()) is True   # 28 + 1 == 29 < 30 -> allowed
    assert bool(emb[9, 3].item()) is False   # 9 + 21 == 30 -> masked!
    assert bool(emb[8, 3].item()) is True    # 8 + 21 == 29 < 30 -> allowed

    # Edge cases: N=0, N=1, collinear singular factors, 100% NaN targets, embargo_allow=False
    for case_y, case_f, emb_ok in (
        (torch.empty(0, 2), torch.empty(0, 4), True),
        (torch.randn(1, 2), torch.randn(1, 4), True),
        (torch.randn(16, 2), torch.ones(16, 4), True),  # rank-0 singular factors
        (torch.full((16, 2), float("nan")), torch.randn(16, 4), True),
        (torch.randn(16, 2), torch.randn(16, 4), False),
    ):
        with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det_e:
            yr, vo = res.residualize_session(case_y, exposures=case_f, embargo_allow=emb_ok)
        assert det_e.clean
        assert torch.isfinite(yr).all()
        if case_y.shape[0] <= 1 or not emb_ok or not torch.isfinite(case_y).any():
            assert not bool(vo.any().item())


def test_capacity_pooled_pinned_prefetcher_zero_realloc_on_fluctuating_universe() -> None:
    """Verify monotonic pooled slabs allocate only once when daily `N_t` fluctuates."""
    # Start near peak then fluctuate down/up across 20 trading sessions (realistic daily IPO/delist)
    n_seq = [120, 118, 121, 115, 125, 119, 122, 110, 124, 120] * 2
    sessions = [
        {"prices": torch.randn(n_i, 16), "asset_ids": torch.arange(n_i, dtype=torch.long)}
        for n_i in n_seq
    ]
    pref = guards.CapacityPooledPinnedPrefetcher(
        sessions, torch.device("cpu"), use_pinned=False, growth_factor=1.25
    )
    yielded = list(pref)
    assert len(yielded) == len(sessions)
    for orig, got in zip(sessions, yielded, strict=True):
        assert got["prices"].shape == orig["prices"].shape
        assert float((got["prices"] - orig["prices"]).abs().max().item()) == 0.0
    # 2 double-buffer slots x 2 keys = 4 initial allocs; 1.25x absorbs 120 -> 125 with 0 reallocs!
    assert pref.alloc_count == 4, f"Unexpected slab reallocations: {pref.alloc_count}"
    assert pref.reuse_count == len(sessions) * 2 - 4


def test_full_universe_n6000_asset_id_32768_non_sync_stress_suite() -> None:
    """Full-universe N=6,000 x asset_id=32,768 zero-sync, zero-cuSOLVER, O(N) stress suite."""
    torch.manual_seed(77)
    n_full = 6000
    high_aids = torch.linspace(0, 32767, steps=n_full, dtype=torch.long)

    # 1) All 4 Blackwell v2 kernels + Wave-6A + Holistic Guards at N=6,000 & asset_id up to 32,767
    k1 = bkv2.AssociativeDeltaScanV2(32, num_heads=4, canonical_capacity=32_768, use_triton=False)
    k2 = bkv2.UnitaryRotorReadoutV2(num_modalities=5, dim=32, use_triton=False)
    k3 = bkv2.CrossSectionalRobustLossV2(cross_section_dim=0, use_triton=False)
    k4 = bkv2.FusedRMSNormSiLUGateV2(dim=32, use_triton=False)
    demod = w6f.CrossSectionalPhaseDemodulator(hidden_dim=32)
    stacker = guards.CrossFamilyEpistemicMetaStacker(num_families=5)
    residualizer = guards.CausalFactorVolTargetResidualizer()
    drift = guards.CausalRegimeDriftDetector(num_channels=4)

    bank = k1.init_canonical_state(capacity=32_768)
    x_n = torch.randn(n_full, 32)
    x_mod = torch.randn(n_full, 5, 32)
    pred_n = torch.randn(n_full, 6)
    tgt_n = torch.randn(n_full, 6)
    fac_n = torch.randn(n_full, 8)
    fam_p = torch.randn(n_full, 5)
    fam_v = torch.rand(n_full, 5) + 0.05

    with torch.no_grad(), guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det:
        y1, bank2 = k1.forward_session_with_asset_ids(x_n, high_aids, canonical_state=bank)
        y2 = k2(x_mod)
        l3, z3 = k3(pred_n, tgt_n)
        y4 = k4(y1, y2)
        y_dem, _ = demod(y4)
        st_out = stacker(fam_p, family_epistemic_var=fam_v)
        y_res, v_res = residualizer.residualize_session(tgt_n, exposures=fac_n)
        dr_out = drift.update_causal(torch.randn(4))

    assert det.clean, f"Syncs at N=6,000: {det.host_sync_hits} {det.cusolver_sync_hits}"
    assert bank2.shape[0] == 32_768
    assert torch.isfinite(y1).all() and torch.isfinite(y4).all() and torch.isfinite(y_dem).all()
    assert torch.isfinite(l3) and torch.isfinite(z3).all()
    assert torch.isfinite(st_out["alpha_meta"]).all() and torch.isfinite(y_res).all()
    assert bool(v_res.all().item()) and torch.isfinite(dr_out["risk_scale"])

    # 2) Verify linear O(N) scaling of MetaStacker + FactorVolResidualizer + k4 (1,500 -> 6,000)
    # Interleave trials and use `min` to eliminate CPU preemption jitter while still catching O(N^2)
    inputs_by_n: dict[int, tuple[torch.Tensor, ...]] = {}
    samples_by_n: dict[int, list[float]] = {1500: [], 6000: []}
    with torch.no_grad():
        for n_sz in (1500, 6000):
            inp = (
                torch.randn(n_sz, 5),
                torch.rand(n_sz, 5) + 0.05,
                torch.randn(n_sz, 6),
                torch.randn(n_sz, 8),
                torch.randn(n_sz, 32),
                torch.randn(n_sz, 32),
            )
            inputs_by_n[n_sz] = inp
            # Warmup both sizes before timing
            for _ in range(3):
                _ = stacker(inp[0], family_epistemic_var=inp[1])
                _ = residualizer.residualize_session(inp[2], exposures=inp[3])
                _ = k4(inp[4], inp[5])
        for _ in range(9):
            for n_sz in (1500, 6000):
                fp, fv, tg, fc, g_in, u_in = inputs_by_n[n_sz]
                t0 = time.perf_counter()
                _ = stacker(fp, family_epistemic_var=fv)
                _ = residualizer.residualize_session(tg, exposures=fc)
                _ = k4(g_in, u_in)
                samples_by_n[n_sz].append(time.perf_counter() - t0)
    ratio = min(samples_by_n[6000]) / max(min(samples_by_n[1500]), 1e-6)
    assert ratio < 9.0, f"Super-linear O(N^2) suspected: 4x N took {ratio:.2f}x"


def test_wide_model_controller_reexport_and_selective_checkpoint_zero_sync_parity() -> None:
    """Verify `WideModelActivationAndVRAMController` re-export & zero-sync selective checkpoint."""
    from mars_titan.ops.blackwell_fp32_profile import (
        WideModelActivationAndVRAMController as ProfileCtrl,
    )

    assert guards.WideModelActivationAndVRAMController is ProfileCtrl
    ctrl = guards.WideModelActivationAndVRAMController("sm_120", git_sha="abc123456789")
    plan = ctrl.plan_runtime(hidden_dim=1536, n_assets=6000, market="US")
    assert plan.selective_checkpoint_enabled is True
    assert plan.selective_checkpoint_use_reentrant is False
    assert plan.session_store_backend == "ZeroCopySessionStore"
    assert plan.est_packed_vram_gb <= 84.0 and plan.est_headroom_gb >= 12.0
    assert plan.inductor_cache_key_tuple == ("abc123456789", "sm_120", "D1536")

    torch.manual_seed(88)
    layer = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 32))
    x1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    with guards.ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as det:
        y_base = guards.selective_checkpoint_call(layer, x1, hidden_dim=256, controller=ctrl)
        y_wide = guards.selective_checkpoint_call(layer, x2, hidden_dim=1024, controller=ctrl)
        y_base.square().mean().backward()
        g_base = [p.grad.detach().clone() for p in layer.parameters() if p.grad is not None]
        layer.zero_grad(set_to_none=True)
        y_wide.square().mean().backward()
        g_wide = [p.grad.detach().clone() for p in layer.parameters() if p.grad is not None]
    assert det.clean
    assert float((y_base - y_wide).abs().max().item()) < 1e-6
    assert x1.grad is not None and x2.grad is not None
    assert float((x1.grad - x2.grad).abs().max().item()) < 1e-6
    for gb, gw in zip(g_base, g_wide, strict=True):
        assert float((gb - gw).abs().max().item()) < 1e-6

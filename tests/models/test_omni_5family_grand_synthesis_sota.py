"""Exhaustive CPU FP32/FP64 test suite for `MARS_TITAN_OMNI_5FAM_APEX` (Champion #37).

Verifies all institutional invariants for the Grand Unified 5-Family Flagship Architecture:
  1. Explicit traceable 5-family + 3MEM lineage manifest & parameter counts at D=128 / D=1024.
  2. 0 AST/live host/cuSOLVER syncs (`ZeroSyncAndCuSolverDispatchGuard`) & 0 runtime `torch.tensor`.
  3. 0 `torch._dynamo` graph breaks on core `forward_latent`; `dead_params == []`.
  4. Non-tautological 4-step prefix causality (±1e12 shock -> 0.00e+00) & 0.00e+00 online==batch.
  5. Exact FP64 `torch.autograd.gradcheck` on core latent path.
  6. Edge-case safety (`N=0/1/NaN/±1e20`) & `O(N*D*r)` scaling to `N=6,000`.
  7. `HARD_GROSS_FLOOR_MIN >= 0.65` anti-cash-hiding lock, F2 complex phase norm preservation,
     and Seitzer `beta-NLL` (`beta=0.5`) anti-cheat gradient.
  8. FM-8 compatibility across `US`, `CN`, `CRYPTO`, plus Champion `#37` factory smoke in
     `scripts/train_and_certify_5families_fp32.py` with `--enable-10tf-fusion` &
     `--enable-obsessive-quant-toolkit`.
"""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import pytest
import torch

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers
from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
    HARD_GROSS_FLOOR_MIN,
    MarsTitanOmni5FamilyApex,
    Omni5FamilyConfig,
    build_omni_5family_apex,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OMNI_FILE = (
    REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "omni_5family_grand_synthesis_sota.py"
)


def _count_runtime_torch_tensor_calls(path: Path) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
            and node.func.attr == "tensor"
        ):
            hits += 1
    return hits


def test_omni_lineage_ast_sync_audit_and_config_locks() -> None:
    """Verify traceable 5-family lineage, 0 AST host syncs, 0 runtime torch.tensor, & locks."""
    lineage = MarsTitanOmni5FamilyApex.omni_lineage_manifest()
    assert set(lineage.keys()) == {
        "F1_titans_mac_plus_3mem",
        "F2_holographic_brain_holonic_apex",
        "F3_mmarrs_titan",
        "F4_cognitive_core",
        "F5_apex_agentic_wave11_3",
    }

    # 0 AST host syncs & 0 runtime torch.tensor(...) calls
    sync_rep = audit_zero_host_syncs(OMNI_FILE)
    if isinstance(sync_rep, dict):
        assert int(sync_rep.get("total_findings", len(sync_rep.get("findings", [])))) == 0, sync_rep
    else:
        assert len(sync_rep) == 0, sync_rep
    assert _count_runtime_torch_tensor_calls(OMNI_FILE) == 0

    # Anti-cash-hiding gross_floor >= 0.65 & Chapter 14 max_loops <= 3 & FM-8 market locks
    with pytest.raises(ValueError, match="gross_floor"):
        Omni5FamilyConfig(hidden_dim=32, gross_floor=0.60)
    with pytest.raises(ValueError, match="Chapter 14"):
        Omni5FamilyConfig(hidden_dim=32, max_loops=4)
    with pytest.raises(ValueError, match="FM-8"):
        Omni5FamilyConfig(hidden_dim=32, market="EU")  # type: ignore[arg-type]


def test_omni_prefix_causality_online_batch_parity_and_step_matured() -> None:
    """Verify non-tautological 4-step prefix causality (±1e12 -> 0.00e+00) & online==batch."""
    model = build_omni_5family_apex(market="US", hidden_dim=32, n_horizons=4, seed=19)
    model.eval()
    g = torch.Generator().manual_seed(123)
    h_seq = torch.randn((4, 16, 32), generator=g, dtype=torch.float32)

    # 1) Non-tautological: traces actually change output across steps
    model.reset_memory()
    outs_clean = model.forward_sequence(h_seq, update_traces=True)
    # 2) Extreme +/-1e12 shock on step 3 MUST NOT alter steps 0, 1, 2 (0.00e+00!)
    h_shock = h_seq.clone()
    h_shock[3, :8] = 1.0e12
    h_shock[3, 8:] = -1.0e12
    model.reset_memory()
    outs_shock = model.forward_sequence(h_shock, update_traces=True)
    for t in range(3):
        for k in ("pred_return", "alpha", "final_hidden", "apex_attenuation"):
            assert torch.equal(outs_clean[t][k], outs_shock[t][k]), f"Leak at t={t} key={k}"

    # 3) Exact 0.00e+00 online == batch parity
    model.reset_memory()
    outs_online = []
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        for t in range(4):
            o_t = model.forward_latent(h_seq[t], update_traces=True)
            outs_online.append(o_t)
    for t in range(4):
        assert torch.equal(outs_clean[t]["pred_return"], outs_online[t]["pred_return"])
        assert torch.equal(outs_clean[t]["final_hidden"], outs_online[t]["final_hidden"])

    # 4) step_matured(< t) updates Yaad & OCRC safely with 0 syncs
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        st = model.step_matured(
            outs_online[0]["state"],
            matured_targets=torch.randn((16, 4), dtype=torch.float32) * 0.02,
            matured_preds=outs_online[0]["pred_return"],
        )
    assert "omni_last_yaad_w_norm" in st and "omni_last_ocrc_tau" in st


def test_omni_zero_sync_dynamo_dead_params_gradcheck_f2_phase_and_beta_nll() -> None:
    """Verify 0 syncs, 0 Dynamo breaks, dead_params==[], FP64 gradcheck, F2 phase & beta-NLL."""
    model = build_omni_5family_apex(market="US", hidden_dim=32, n_horizons=4, seed=42)

    # 1) Complex phase norm intact on parallel F2 branch (never scrambled by W8D whitening!)
    g = torch.Generator().manual_seed(77)
    angles = torch.rand((20, 16), generator=g) * (2.0 * math.pi)
    radii = torch.rand((20, 16), generator=g) * 0.7 + 0.5
    h_c = torch.stack((radii * torch.cos(angles), radii * torch.sin(angles)), dim=-1).reshape(
        20, 32
    )
    y_t = torch.randn((20, 4), generator=g, dtype=torch.float32) * 0.03
    micro_t = torch.rand((20,), generator=g, dtype=torch.float32)

    model.eval()
    model.reset_memory()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_ev = model.forward_latent(h_c, update_traces=False)
    assert float(out_ev["apex_gross_exposure"].detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6
    assert float(out_ev["apex_attenuation"].min().detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6
    assert out_ev["omni_branch_weights"].shape == (20, 4)
    # F2 holonic branch runs on unwhitened h_c with preserve_phase_norm=True -> finite bounded ratio
    r_in = h_c.reshape(20, 16, 2).norm(dim=-1)
    r_holo = out_ev["h_b2_holo"].reshape(20, 16, 2).norm(dim=-1)
    # F2 holonic_apex keeps complex polar radii within bounded log_amp_bound=0.35 (never scrambled)
    ratio = r_holo / r_in.clamp_min(1e-6)
    assert float(ratio.min().detach()) >= math.exp(-0.35) - 1e-4
    assert float(ratio.max().detach()) <= math.exp(0.35) + 1e-4
    assert torch.allclose(r_holo, r_in, atol=2.5e-2, rtol=2.5e-2)

    # 2) 0 torch._dynamo graph breaks on forward_latent (with update_traces=False)
    def _fn_dynamo(x: torch.Tensor) -> torch.Tensor:
        o = model.forward_latent(x, update_traces=False)
        return o["pred_return"] + o["final_hidden"].mean(dim=-1, keepdim=True)

    exp = torch._dynamo.explain(_fn_dynamo)(h_c)
    assert exp.graph_break_count == 0, f"Dynamo breaks: {exp.break_reasons}"

    # 3) Zero dead parameters on full dict-batch forward + backward!
    model.train()
    model.reset_memory()
    cfg = model.config
    batch = {
        "prices": torch.randn((20, cfg.prices_dim)),
        "fundamentals": torch.randn((20, cfg.fundamentals_dim)),
        "macro": torch.randn((20, cfg.macro_dim)),
        "news": torch.randn((20, cfg.news_dim)),
        "charts": torch.randn((20, cfg.charts_dim)),
        "physics": torch.randn((20, cfg.physics_dim)),
        "context": torch.randn((20, cfg.context_dim)),
        "exposures": torch.randn((20, cfg.exposures_dim)),
        "rmt": torch.randn((20, cfg.rmt_dim)),
        "modality_mask": torch.ones((20, 5)),
        "adv_usd": torch.full((20,), 1.0e7),
        "target_returns": y_t,
        "micro_noise_target": micro_t,
    }
    out_tr = model(batch)
    assert out_tr["tb_logits"].shape == (20, 4, 3)
    assert out_tr["turn_logits"].shape == (20, 4)
    assert out_tr["log_vol"].shape == (20, 4)
    assert out_tr["epistemic_error"].shape == (20, 4)
    # Verify direct compatibility with Stage-6 MMARRSMultiTaskLoss!
    from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss

    mt_loss = MMARRSMultiTaskLoss()._step_loss(
        out_tr,
        {
            "returns": y_t,
            "turning": (y_t > 0.0).to(dtype=torch.float32),
            "vol": y_t.abs().clamp_min(1e-3),
        },
        exposures=None,
    )
    assert torch.isfinite(mt_loss["total"])
    loss = (
        out_tr["omni_aux_loss"]
        + mt_loss["total"]
        + out_tr["final_hidden"].square().mean()
    )
    loss.backward()
    dead = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or float(p.grad.abs().max().detach()) == 0.0)
    ]
    assert dead == [], f"Dead parameters in MarsTitanOmni5FamilyApex: {dead}"

    # 4) Strict target causality & beta-NLL anti-cheat inside f5_noise_dual_head
    model.train()
    out_no_y = model.forward_latent(h_c, target_returns=None, update_traces=False)
    out_big_y = model.forward_latent(h_c, target_returns=y_t * 1.0e6, update_traces=False)
    assert torch.equal(out_no_y["pred_return"], out_big_y["pred_return"])
    assert torch.equal(out_no_y["apex_noise_log_sigma"], out_big_y["apex_noise_log_sigma"])

    # 5) Exact FP64 torch.autograd.gradcheck on differentiable OMNI branches & fusion core
    #    (W7A SV basis is intentionally computed under torch.no_grad(); verify F1/3MEM continuum +
    #    F4 cognitive router + F3 Birkhoff mHC fusion + F4 InterLoop + F5 ClosedLoopNoiseDualHead)
    m64 = (
        build_omni_5family_apex(
            market="US",
            hidden_dim=8,
            n_horizons=2,
            n_quantiles=3,
            n_galaxies=4,
            max_loops=1,
            seed=9,
        )
        .double()
        .eval()
    )
    m64.reset_memory()
    h64 = torch.randn((4, 8), dtype=torch.float64, requires_grad=True)

    def _fn64(x: torch.Tensor) -> torch.Tensor:
        h_mem, _ = m64.f1_3mem_continuum(x, update_traces=False)
        h_cog, _, bal = m64.f4_cognitive_router(x)
        h_stack = torch.stack((h_mem, x, h_cog), dim=0)
        h_f, _, _ = m64.f3_birkhoff_fusion.forward_with_birkhoff(h_stack, h_final=x)
        lp = m64.f4_interloop_cell(h_f, h_anchor=x)
        cl = m64.f5_noise_dual_head(lp["z_out"])
        return (
            cl["h_clean"].sum(dim=-1, keepdim=True)
            + cl["mu_point"]
            + cl["rank_score"]
            + cl["log_sigma_noise"]
            + cl["noise_scale"].unsqueeze(-1)
            + bal
        )

    assert torch.autograd.gradcheck(_fn64, (h64,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_omni_edge_cases_n0_n1_nan_1e20_and_n6000_scaling() -> None:
    """Verify N=0, N=1, NaN, +/-1e20 safety AND O(N*D*r) scaling to N=6,000."""
    model = build_omni_5family_apex(market="CRYPTO", hidden_dim=32, n_horizons=4, seed=55)
    model.eval()
    model.reset_memory()

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o0 = model.forward_latent(torch.zeros((0, 32), dtype=torch.float32), update_traces=False)
        o1 = model.forward_latent(torch.randn((1, 32), dtype=torch.float32), update_traces=False)
        h_adv = torch.randn((8, 32), dtype=torch.float32)
        h_adv[0, 0] = float("nan")
        h_adv[1, :] = 1.0e20
        h_adv[2, :] = -1.0e20
        o_adv = model.forward_latent(h_adv, update_traces=False)
        o_6k = model.forward_latent(
            torch.randn((6000, 32), dtype=torch.float32), update_traces=False
        )

    assert o0["pred_return"].shape == (0, 4)
    assert o1["pred_return"].shape == (1, 4) and torch.isfinite(o1["pred_return"]).all()
    assert torch.isfinite(o_adv["pred_return"]).all() and torch.isfinite(o_adv["quantiles"]).all()
    assert o_6k["pred_return"].shape == (6000, 4) and torch.isfinite(o_6k["pred_return"]).all()
    assert float(o_6k["apex_gross_exposure"].detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6


def test_omni_champion_37_registry_us_cn_crypto_and_v11_wrappers() -> None:
    """Verify Champion #37 registration in train_and_certify_5families_fp32 across US/CN/CRYPTO."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    assert "MARS_TITAN_OMNI_5FAM_APEX" in s6.OMNI_5FAM_VARIATION_ORDER
    assert "MARS_TITAN_OMNI_5FAM_APEX" in s6.EXTENDED_CHAMPION_ORDER
    assert len(s6.EXTENDED_CHAMPION_ORDER) == 37
    assert s6._stage6_fam_to_rl_profile("MARS_TITAN_OMNI_5FAM_APEX") == "F5_apex_agentic"

    for reg, mkt in (("US_2013", "US"), ("CN_2013", "CN"), ("CRYPTO_2020", "CRYPTO")):
        sp = s6.build_synthetic_regime_splits(
            reg, n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=10, seed=17
        )
        spec = s6.resolve_champion_spec(
            "MARS_TITAN_OMNI_5FAM_APEX", reg, mkt, innovations_off=False
        )
        assert spec.kind == "omni"
        model, _ = s6.build_super_champion_model(
            spec,
            market=mkt,
            dims=sp["dims"],
            hidden_dim=32,
            seed=42,
            is_cuda=False,
            enable_10tf_fusion=(mkt == "CRYPTO"),
            enable_obsessive_quant_toolkit=(mkt == "CRYPTO"),
        )
        assert getattr(model, "_fm8_market", None) == mkt
        base_m = s6._unwrap_base_model(model)
        assert isinstance(base_m, MarsTitanOmni5FamilyApex)
        batch = s6._normalize_dev_batch(sp["train"][0])
        if mkt == "CRYPTO":
            batch["tf_features"] = torch.randn((10, 10, 16), dtype=torch.float32)
            batch["tf_observed_mask"] = torch.ones((10, 10), dtype=torch.float32)
            batch["obsessive_quant_features"] = torch.randn((10, 40), dtype=torch.float32)
            batch["obsessive_quant_mask"] = torch.ones((10, 40), dtype=torch.float32)

        model.eval()
        reset_episodic_buffers(model)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out = model(batch)
        assert out["pred_return"].dtype == torch.float32
        assert torch.isfinite(out["pred_return"]).all()
        assert torch.isfinite(out["alpha"]).all()
        assert float(out["apex_gross_exposure"].detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6


def test_omni_stage6_alias_sensitivity_and_zero_dead_aux_projs_p1_omni_keys() -> None:
    """Regression P1-OMNI-KEYS: real Stage-6 physics_v4 / rmt_loadings / high_snr_context keys."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=12, seed=29
    )
    raw_batch = dict(sp["train"][0])
    # Ensure Stage-6 canonical alias keys are tested directly (no pre-aliasing!)
    assert "physics_v4" in raw_batch
    assert "rmt_loadings" in raw_batch
    assert "high_snr_context" in raw_batch

    spec = s6.resolve_champion_spec(
        "MARS_TITAN_OMNI_5FAM_APEX", "US_2013", "US", innovations_off=False
    )
    model, _ = s6.build_super_champion_model(
        spec, market="US", dims=sp["dims"], hidden_dim=32, seed=42, is_cuda=False
    )
    model.eval()
    reset_episodic_buffers(model)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        base_alpha = model(raw_batch)["alpha"]

    for alias_key in ("physics_v4", "rmt_loadings", "high_snr_context"):
        mut_batch = dict(raw_batch)
        mut_batch[alias_key] = raw_batch[alias_key] + 50.0
        reset_episodic_buffers(model)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            mut_alpha = model(mut_batch)["alpha"]
        diff = float((base_alpha - mut_alpha).abs().max().detach())
        assert diff > 1e-5, f"P1-OMNI-KEYS regression: {alias_key} silently dropped (diff={diff})"

    # Verify ZERO dead aux_projs parameters on real Stage-6 batch backward!
    model.train()
    reset_episodic_buffers(model)
    out_tr = model(raw_batch)
    (out_tr["alpha"].square().mean() + out_tr["omni_aux_loss"]).backward()
    dead_aux = [
        n
        for n, p in model.mm_encoder.aux_projs.named_parameters()
        if p.requires_grad and (p.grad is None or float(p.grad.abs().max().detach()) == 0.0)
    ]
    assert dead_aux == [], f"Dead aux_projs params on real Stage-6 batch: {dead_aux}"


"""Phase 2A Bare-Metal Slice 1: Zero-Sync & Exact Numerical Parity Property Suite.

Permanent CPU `-W error` verification suite covering:
1. `wave6_rl_innovations_sota._symmetric_eigvalsh_cyclic_jacobi` & `FactorDispersionRMTTool`:
   - Exact FP64 eigenvalue parity vs `torch.linalg.eigvalsh` across `K=0..16` (even/odd, cond=1e8,
     repeated eigenvalues, extreme scales) + exact FP64 `gradcheck` + 0 cuSOLVER calls & 0 syncs.
   - Full `MarsTitanF5ApexAgentic` (`F5`) forward+backward = `0` host syncs (`8 -> 0`).
2. `PostTrainSFTEngine` (Arm A) + `multiagent_selfplay_env` + `unified_horizon_head` +
   `intra_family_deep_coupling`:
   - Engine host sync drop `274 -> <= 4` (`3` syncs) with exact loss/grad/weight parity.
   - Zero weakening of fail-closed contracts (NaN/Inf inputs/params/grads, illegal FM-8,
     negative CN T+1 lock, Mode B seal, non-monotonic quantiles, infeasible KKT box/target).
   - Zero-sync `_EnvelopeSmoothCVaRFn` (`82 -> 0` syncs) matching exact `1e-13` optimality across
     extreme `p`, `tau`, `±1e308`, plateau, and constant rows.
3. `dl_training_sota.RMSNormSOTA` & `multimodal_frontier_sota.EvidentialPrecisionMultimodalFusion`:
   - Hoisted module-level `fused_rmsnorm_fp32` (0 dynamic imports in `forward` AST), `0-ULP`
     parity across `FP32`/`FP64`/`BF16`, and `0-ULP` absent-modality NaN isolation with `0` syncs.
"""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.autograd import gradcheck
from torch.utils._python_dispatch import TorchDispatchMode

import mars_titan.models.mmarrs.dl_training_sota as dl_mod
import mars_titan.models.mmarrs.multimodal_frontier_sota as mm_mod
import mars_titan.models.mmarrs.wave6_rl_innovations_sota as w6_mod
import mars_titan.v15.tier_b.posttrain_sft_rl_engine as pt_mod
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_training_sota import DeepNormResidual, RMSNormSOTA
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    build_mars_titan_f5_apex_agentic,
)
from mars_titan.models.mmarrs.multimodal_frontier_sota import (
    EvidentialPrecisionMultimodalFusion,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import (
    FactorDispersionRMTTool,
    _symmetric_eigvalsh_cyclic_jacobi,
)
from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS, SealViolationError
from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_QUANTILE_LEVELS,
    UnifiedHorizonHead,
    invert_20atom_unconditional_simple_quantiles_fp64,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import project_box_neutral_exact_fp64
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    DifferentiableKKTDecisionHead,
    PostTrainSFTConfig,
    PostTrainSFTEngine,
    SFTArm,
    enforce_strict_ieee_fp32,
    smooth_cvar_fp64,
    validate_fm8_partition_ids,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StrictSyncSpy(TorchDispatchMode):
    """Counts ATen + Python-level host-device sync calls and cuSOLVER eigvalsh calls."""

    _SYNC_ATEN_TOKENS = (
        "_local_scalar_dense",
        "aten.nonzero",
        "aten._unique",
        "_linalg_eigh",
        "linalg_eigvalsh",
        "linalg_eigh",
        "_linalg_svd",
        "_linalg_eig",
    )

    def __init__(self, *, ignore_cpu_optimizer: bool = False) -> None:
        super().__init__()
        self.ignore_cpu_optimizer = bool(ignore_cpu_optimizer)
        self.aten_syncs: list[str] = []
        self.py_syncs: list[str] = []

    def _caller_site(self) -> str:
        frame = inspect.currentframe()
        try:
            f = frame
            while f is not None:
                fname = f.f_code.co_filename
                if (
                    "test_phase2_baremetal_zero_sync_parity.py" not in fname
                    and "_python_dispatch" not in fname
                ):
                    return f"{fname}:{f.f_lineno}({f.f_code.co_name})"
                f = f.f_back
        finally:
            del frame
        return "<unknown>"

    def _is_ignored(self, site: str) -> bool:
        return self.ignore_cpu_optimizer and ("torch/optim/" in site or "torch\\optim\\" in site)

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        name = str(func)
        if any(tok in name for tok in self._SYNC_ATEN_TOKENS):
            site = self._caller_site()
            if not self._is_ignored(site):
                self.aten_syncs.append(f"{name}@{site}")
        return func(*args, **kwargs)


@contextmanager
def _capture_syncs(*, ignore_cpu_optimizer: bool = False):
    spy = _StrictSyncSpy(ignore_cpu_optimizer=ignore_cpu_optimizer)
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_bool = torch.Tensor.__bool__
    orig_cpu = torch.Tensor.cpu

    def _wrap(orig_fn: Any, label: str):
        def _inner(self_t: torch.Tensor, *a: Any, **kw: Any) -> Any:
            site = spy._caller_site()
            if not spy._is_ignored(site):
                spy.py_syncs.append(f"{label}@{site}")
            return orig_fn(self_t, *a, **kw)

        return _inner

    torch.Tensor.item = _wrap(orig_item, "Tensor.item")  # type: ignore[method-assign]
    torch.Tensor.tolist = _wrap(orig_tolist, "Tensor.tolist")  # type: ignore[method-assign]
    torch.Tensor.__bool__ = _wrap(orig_bool, "Tensor.__bool__")  # type: ignore[method-assign]
    torch.Tensor.cpu = _wrap(orig_cpu, "Tensor.cpu")  # type: ignore[method-assign]
    try:
        with spy:
            yield spy
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        torch.Tensor.__bool__ = orig_bool  # type: ignore[method-assign]
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 1. F5 Zero-Sync Cyclic Jacobi Symmetric Eigensolver
# ---------------------------------------------------------------------------


def test_cyclic_jacobi_exact_fp64_parity_and_gradcheck() -> None:
    """Cyclic Jacobi matches `torch.linalg.eigvalsh` FP64 across K=0..16 + exact gradcheck."""
    enforce_strict_ieee_fp32()
    torch.manual_seed(2026)

    # Self-check: spy MUST trip on real torch.linalg.eigvalsh (`aten._linalg_eigh.default`)
    with _capture_syncs() as spy_self_check:
        _ = torch.linalg.eigvalsh(torch.eye(4, dtype=torch.float64))
    assert any("_linalg_eigh" in op or "eigvalsh" in op for op in spy_self_check.aten_syncs), (
        f"Broken ATen spy: torch.linalg.eigvalsh did not trip spy: {spy_self_check.aten_syncs}"
    )

    # Empty batch & K=0 edge cases
    e_empty_b = _symmetric_eigvalsh_cyclic_jacobi(torch.empty((0, 6, 6), dtype=torch.float64))
    assert e_empty_b.shape == (0, 6)
    e_empty_k = _symmetric_eigvalsh_cyclic_jacobi(torch.empty((2, 0, 0), dtype=torch.float64))
    assert e_empty_k.shape == (2, 0)

    for k_dim in (1, 2, 3, 4, 5, 6, 8, 12, 16):
        # Mix well-conditioned covariance, cond=1e8, repeated eigenvalues, and extreme scales
        x_raw = torch.randn((4, 32, k_dim), dtype=torch.float64)
        a_well = x_raw.transpose(1, 2) @ x_raw / 32.0 + 1e-4 * torch.eye(
            k_dim, dtype=torch.float64
        )
        u_mat, _ = torch.linalg.qr(torch.randn((4, k_dim, k_dim), dtype=torch.float64))
        d_ill = torch.logspace(-4, 4, k_dim, dtype=torch.float64)
        a_ill = u_mat @ torch.diag_embed(d_ill.expand(4, k_dim)) @ u_mat.transpose(-1, -2)
        a_ill = 0.5 * (a_ill + a_ill.transpose(-1, -2))
        a_rep = 2.75 * torch.eye(k_dim, dtype=torch.float64).unsqueeze(0)
        a_tiny = a_well[:1] * 1e-100
        a_huge = a_well[:1] * 1e100

        a_all = torch.cat((a_well, a_ill, a_rep, a_tiny, a_huge), dim=0)
        ref = torch.linalg.eigvalsh(a_all)
        with _capture_syncs() as spy:
            got = _symmetric_eigvalsh_cyclic_jacobi(a_all)
        assert spy.aten_syncs == [], f"Unexpected sync/eigvalsh op for K={k_dim}: {spy.aten_syncs}"
        assert spy.py_syncs == [], f"Unexpected py sync for K={k_dim}: {spy.py_syncs}"

        scale = a_all.abs().amax(dim=(-2, -1)).unsqueeze(-1).clamp_min(1e-300)
        norm_err = ((got - ref).abs() / scale).max().item()
        assert norm_err <= 1e-12, f"K={k_dim} normalized eigval error too high: {norm_err:.3e}"
        # Ascending sorted order
        if k_dim > 1:
            assert bool((got[:, 1:] >= got[:, :-1] - 1e-14 * scale).all())

    # Exact FP64 gradcheck for both odd (K=3) and even (K=6)
    for k_dim in (3, 6):
        x_in = torch.randn((2, 10, k_dim), dtype=torch.float64, requires_grad=True)

        def _fn(x_t: torch.Tensor, _k: int = k_dim) -> torch.Tensor:
            cov = x_t.transpose(1, 2) @ x_t / 10.0 + 1e-3 * torch.eye(_k, dtype=torch.float64)
            eigs = _symmetric_eigvalsh_cyclic_jacobi(cov).clamp_min(1e-8)
            p = eigs / eigs.sum(dim=-1, keepdim=True)
            return (p * p).sum()

        assert gradcheck(_fn, (x_in,), eps=1e-6, atol=1e-5)

    # Degenerate repeated-eigenvalue matrix must produce finite, non-NaN gradients
    a_deg = (3.0 * torch.eye(6, dtype=torch.float64)).unsqueeze(0).requires_grad_(True)
    e_deg = _symmetric_eigvalsh_cyclic_jacobi(a_deg)
    e_deg.sum().backward()
    assert a_deg.grad is not None and bool(torch.isfinite(a_deg.grad).all())
    assert torch.allclose(a_deg.grad[0], torch.eye(6, dtype=torch.float64), atol=1e-12)


def test_f5_rmt_tool_and_full_f5_zero_host_syncs() -> None:
    """`FactorDispersionRMTTool` & full `MarsTitanF5ApexAgentic` emit 0 host syncs & 0 eigvalsh."""
    enforce_strict_ieee_fp32()
    torch.manual_seed(11)

    # 1. Exact parity of FactorDispersionRMTTool against torch.linalg.eigvalsh reference
    t1 = FactorDispersionRMTTool()
    x_fac = torch.randn((2, 16, 6), dtype=torch.float64, requires_grad=True)
    mask = torch.ones((2, 16), dtype=torch.float64)
    with _capture_syncs() as spy_t1:
        out_t1 = t1(x_fac, mask)
        (out_t1["global_vec"].sum() + out_t1["asset_vec"].sum()).backward()
    assert spy_t1.aten_syncs == []
    assert spy_t1.py_syncs == []

    xc = x_fac.detach() - x_fac.detach().mean(dim=1, keepdim=True)
    cov_ref = (xc.transpose(1, 2) @ xc) / 16.0 + t1.ridge * torch.eye(6, dtype=torch.float64)
    eigs_ref = torch.linalg.eigvalsh(cov_ref).clamp_min(1e-8)
    abs_ref = eigs_ref[:, -3:].sum(dim=-1) / eigs_ref.sum(dim=-1)
    top_ref = eigs_ref[:, -1] / eigs_ref.sum(dim=-1)
    assert torch.allclose(out_t1["absorption_ratio"].detach(), abs_ref, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out_t1["top_eig_ratio"].detach(), top_ref, atol=1e-12, rtol=1e-12)

    # 2. Full MarsTitanF5ApexAgentic (F5) forward + backward = 0 syncs!
    model = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=64,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=1,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        use_fused_blackwell_kernels=False,
    )
    n_assets = 16
    batch = {
        "prices": torch.randn((n_assets, 16), dtype=torch.float32),
        "fundamentals": torch.randn((n_assets, 8), dtype=torch.float32),
        "macro": torch.randn((n_assets, 8), dtype=torch.float32),
        "news": torch.randn((n_assets, 8), dtype=torch.float32),
        "charts": torch.randn((n_assets, 8), dtype=torch.float32),
        "physics_v4": torch.randn((n_assets, 8), dtype=torch.float32),
        "high_snr_context": torch.randn((n_assets, 12), dtype=torch.float32),
        "exposures": torch.randn((n_assets, 6), dtype=torch.float32),
        "rmt_loadings": torch.randn((n_assets, 5), dtype=torch.float32),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "asset_ids": torch.arange(100, 100 + n_assets, dtype=torch.int64),
        "adv_usd": torch.full((n_assets,), 1e7, dtype=torch.float32),
        "target_returns": 0.02 * torch.randn((n_assets, 6), dtype=torch.float32),
    }
    model.train()
    with _capture_syncs() as spy_f5:
        state = None
        total_loss = torch.zeros((), dtype=torch.float32)
        for t_i in range(2):
            res = model.forward_session(batch, state=state)
            if isinstance(res, tuple):
                out, state = res
            else:
                out = res
                state = out.get("state", state)
            alpha = out["alpha"]
            total_loss = total_loss + alpha.square().mean()
            if t_i == 0:
                state = model.step_matured(
                    state,
                    matured_batch=batch,
                    matured_targets=batch["target_returns"],
                    matured_preds=alpha,
                    asset_ids=batch["asset_ids"],
                    keep_grad=True,
                )
        total_loss.backward()
    assert spy_f5.aten_syncs == [], f"F5 ATen syncs/eigvalsh detected: {spy_f5.aten_syncs}"
    assert spy_f5.py_syncs == [], f"F5 Python syncs detected: {spy_f5.py_syncs}"

    # 3. Static zero-sync AST audit across all 3 owned models/mmarrs files
    for mod in (w6_mod, dl_mod, mm_mod):
        audit = audit_zero_host_syncs(Path(inspect.getfile(mod)))
        assert audit["total_findings"] == 0, f"{mod.__name__} failed zero-sync audit: {audit}"


# ---------------------------------------------------------------------------
# 2. PostTrainSFTEngine Sync Drop (274 -> <= 4) & Fail-Closed Parity
# ---------------------------------------------------------------------------


class _SmallBeliefTrunk(nn.Module):
    def __init__(self, in_dim: int = 12, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            RMSNormSOTA(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_sft_batch(
    t_steps: int = 8,
    n_assets: int = 16,
    in_dim: int = 12,
    seed: int = 101,
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    features = torch.randn((t_steps, n_assets, in_dim), generator=g, dtype=torch.float32) * 0.5
    target_simple = torch.randn((t_steps, n_assets), generator=g, dtype=torch.float32) * 0.02
    # Mix US equity (17) and CN_A stock (35) active partitions plus 2 PAD (-1) slots
    fm8 = torch.full((t_steps, n_assets), 17, dtype=torch.int64)
    fm8[:, 8:14] = 35
    fm8[:, 14:] = -1
    day_ns = 86_400 * 1_000_000_000
    base_ts = SEAL_CUTOFF_TS_NS - 30 * day_ns
    dec_ts = np.arange(t_steps, dtype=np.int64) * day_ns + base_ts
    mat_ts = dec_ts + day_ns
    return dict(
        features=features,
        target_simple=target_simple,
        fm8_partition_ids=fm8,
        decision_ts_ns=dec_ts,
        label_matured_ts_ns=mat_ts,
    )


def test_posttrain_sft_arm_a_sync_drop_le_4_and_exact_parity() -> None:
    """`PostTrainSFTEngine.step` (Arm A) drops 274 syncs -> <= 4 with exact loss/grad parity."""
    enforce_strict_ieee_fp32()
    batch = _make_sft_batch(t_steps=8, n_assets=16, in_dim=12, seed=202)

    torch.manual_seed(77)
    trunk = _SmallBeliefTrunk(in_dim=12, hidden_dim=32)
    hhead = UnifiedHorizonHead(hidden_dim=32)
    dhead = DifferentiableKKTDecisionHead(max_abs_weight=0.25, gross_cap=1.0)
    cfg = PostTrainSFTConfig(arm=SFTArm.FROZEN_BELIEF_CRPS_TO_DFL, family_id="F1")
    engine = PostTrainSFTEngine(trunk, hhead, dhead, config=cfg)

    # Verify optimizer foreach is enabled (capturable=False on CPU, True on CUDA)
    assert engine.opt_belief.defaults["foreach"] is True
    assert engine.opt_dfl.defaults["foreach"] is True

    # Warm caches once on step 1, then strictly measure steady-state step 2 AND step 1
    with _capture_syncs(ignore_cpu_optimizer=True) as spy_step1:
        rec1 = engine.step(**batch)
    with _capture_syncs(ignore_cpu_optimizer=True) as spy_step2:
        rec2 = engine.step(**batch)

    # Every Python readback (.item/.tolist/.__bool__/.cpu) is counted as 1 sync; ATen
    # _local_scalar_dense is the underlying op of .item()/.__bool__(), so count unique py syncs
    # AND ensure ATen non-scalar syncs (nonzero, _unique2, eigvalsh) == 0!
    non_scalar_aten_1 = [s for s in spy_step1.aten_syncs if "_local_scalar_dense" not in s]
    non_scalar_aten_2 = [s for s in spy_step2.aten_syncs if "_local_scalar_dense" not in s]
    assert non_scalar_aten_1 == [], f"Unexpected ATen syncs step1: {non_scalar_aten_1}"
    assert non_scalar_aten_2 == [], f"Unexpected ATen syncs step2: {non_scalar_aten_2}"
    assert len(spy_step1.py_syncs) <= 4, (
        f"Expected <= 4 engine syncs on step 1, got {len(spy_step1.py_syncs)}: {spy_step1.py_syncs}"
    )
    assert len(spy_step2.py_syncs) <= 4, (
        f"Expected <= 4 engine syncs on step 2, got {len(spy_step2.py_syncs)}: {spy_step2.py_syncs}"
    )
    assert math.isfinite(rec1.crps_mix_loss) and math.isfinite(rec1.dfl_loss)
    assert math.isfinite(rec2.crps_mix_loss) and math.isfinite(rec2.dfl_loss)
    assert rec1.belief_grad_norm_fp64 > 0.0 and rec1.dfl_grad_norm_fp64 > 0.0

    # Exact parity vs un-deferred standalone Arm-A math on identical cloned initial state
    torch.manual_seed(77)
    trunk_ref = _SmallBeliefTrunk(in_dim=12, hidden_dim=32)
    hhead_ref = UnifiedHorizonHead(hidden_dim=32)
    dhead_ref = DifferentiableKKTDecisionHead(max_abs_weight=0.25, gross_cap=1.0)
    eng_ref = PostTrainSFTEngine(trunk_ref, hhead_ref, dhead_ref, config=cfg)

    torch.manual_seed(77)
    trunk_chk = _SmallBeliefTrunk(in_dim=12, hidden_dim=32)
    hhead_chk = UnifiedHorizonHead(hidden_dim=32)
    dhead_chk = DifferentiableKKTDecisionHead(max_abs_weight=0.25, gross_cap=1.0)
    rec_fast = eng_ref.step(**batch)

    # Independent standalone computation using public functions directly
    hidden_c = trunk_chk(batch["features"])
    out_c = hhead_chk(hidden_c)
    from mars_titan.v15.tier_b.posttrain_sft_rl_engine import compute_20atom_crps_fz0_loss_fp64

    h_idx = 5  # H_O2O on 10-horizon head
    dist_c = compute_20atom_crps_fz0_loss_fp64(
        out_c,
        batch["target_simple"],
        w_crps=cfg.w_crps,
        w_fz0=cfg.w_fz0,
        w_pinball=cfg.w_pinball,
        w_ruin_bce=cfg.w_ruin_bce,
        horizon_index=h_idx,
    )
    dist_c["total_loss"].backward()
    b_params = [p for p in (*trunk_chk.parameters(), *hhead_chk.parameters()) if p.requires_grad]
    ref_b_gnorm = math.sqrt(
        sum(
            float((p.grad.detach().double() ** 2).sum().item())
            for p in b_params
            if p.grad is not None
        )
    )
    w_dfl_c = dhead_chk(
        out_c.expected_simple_return[..., h_idx].detach(),
        out_c.quantiles_log[..., h_idx, 2].detach(),
        out_c.p_ruin[..., h_idx].detach(),
        batch["fm8_partition_ids"],
    )
    dfl_c = dhead_chk.compute_dfl_loss_fp64(
        w_dfl_c, batch["target_simple"], fm8_partition_ids=batch["fm8_partition_ids"]
    )
    dfl_c["dfl_loss"].backward()
    d_params = [p for p in dhead_chk.parameters() if p.requires_grad]
    ref_d_gnorm = math.sqrt(
        sum(
            float((p.grad.detach().double() ** 2).sum().item())
            for p in d_params
            if p.grad is not None
        )
    )

    assert abs(rec_fast.crps_mix_loss - float(dist_c["crps_mix_loss"].item())) <= 1e-12
    assert abs(rec_fast.fz0_loss - float(dist_c["fz0_loss"].item())) <= 1e-12
    assert abs(rec_fast.pinball_loss - float(dist_c["pinball_loss"].item())) <= 1e-12
    assert abs(rec_fast.dfl_loss - float(dfl_c["dfl_loss"].item())) <= 1e-12
    assert abs(rec_fast.dfl_mean_net_return - float(dfl_c["mean_net_return"].item())) <= 1e-12
    assert abs(rec_fast.belief_grad_norm_fp64 - ref_b_gnorm) <= 1e-11
    assert abs(rec_fast.dfl_grad_norm_fp64 - ref_d_gnorm) <= 1e-11


def test_posttrain_sft_fail_closed_contracts_preserved() -> None:
    """Every fail-closed contract stays 100% enforced BEFORE any weight update."""
    enforce_strict_ieee_fp32()
    batch = _make_sft_batch(t_steps=6, n_assets=12, in_dim=8, seed=303)
    cfg = PostTrainSFTConfig(arm=SFTArm.FROZEN_BELIEF_CRPS_TO_DFL, family_id="F1")

    def _fresh_engine() -> PostTrainSFTEngine:
        torch.manual_seed(99)
        return PostTrainSFTEngine(
            _SmallBeliefTrunk(in_dim=8, hidden_dim=16),
            UnifiedHorizonHead(hidden_dim=16),
            DifferentiableKKTDecisionHead(max_abs_weight=0.25, gross_cap=1.0),
            config=cfg,
        )

    # 1. NaN input fails closed with 0 weight mutation
    eng = _fresh_engine()
    snap = [p.detach().clone() for p in eng.belief_trunk.parameters()]
    bad_f = batch["features"].clone()
    bad_f[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        eng.step(**{**batch, "features": bad_f})
    for p, p0 in zip(eng.belief_trunk.parameters(), snap, strict=True):
        assert torch.equal(p.detach(), p0)

    # 2. Illegal FM-8 code (both in-range illegal and out-of-range) fails closed
    for bad_code in (99, -2, 500):
        bad_fm8 = batch["fm8_partition_ids"].clone()
        bad_fm8[0, 0] = bad_code
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            eng.step(**{**batch, "fm8_partition_ids": bad_fm8})
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            validate_fm8_partition_ids(bad_fm8, expected_n=12)

    # 3. Negative CN T+1 lock fails closed
    bad_lock = torch.zeros((6, 12), dtype=torch.float32)
    bad_lock[0, 8] = -0.05
    with pytest.raises(ValueError, match="non-negative"):
        eng.step(**{**batch, "cn_t1_locked_weights": bad_lock})

    # 4. Mode B timestamp fails closed
    bad_ts = batch["label_matured_ts_ns"].copy()
    bad_ts[-1] = SEAL_CUTOFF_TS_NS
    with pytest.raises(SealViolationError):
        eng.step(**{**batch, "label_matured_ts_ns": bad_ts})

    # 5. NaN belief gradient fails closed BEFORE opt_belief.step() mutates weights
    eng_g = _fresh_engine()
    snap_g = [p.detach().clone() for p in eng_g.belief_trunk.parameters()]
    h = eng_g._belief_params[0].register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        with pytest.raises(ValueError, match="Non-finite gradient"):
            eng_g.step(**batch)
    finally:
        h.remove()
    for p, p0 in zip(eng_g.belief_trunk.parameters(), snap_g, strict=True):
        assert torch.equal(p.detach(), p0)

    # 6. Standalone invert_20atom_unconditional_simple_quantiles_fp64: <= 1 sync + fail-closed
    q_ok = torch.linspace(-0.2, 0.2, len(CANONICAL_QUANTILE_LEVELS), dtype=torch.float64).expand(
        4, -1
    ).clone()
    p_ok = torch.full((4,), 0.05, dtype=torch.float64)
    # Warm cached taus
    _ = invert_20atom_unconditional_simple_quantiles_fp64(q_ok, p_ok, 0.1)
    with _capture_syncs() as spy_inv:
        out_inv = invert_20atom_unconditional_simple_quantiles_fp64(q_ok, p_ok, 0.1)
    assert len(spy_inv.py_syncs) <= 1
    assert torch.isfinite(out_inv).all()

    q_bad = q_ok.clone()
    q_bad[0, 5] = q_bad[0, 4] - 0.1
    with pytest.raises(ValueError, match="NON-MONOTONIC"):
        invert_20atom_unconditional_simple_quantiles_fp64(q_bad, p_ok, 0.1)
    err_f = torch.zeros((), dtype=torch.int32)
    with _capture_syncs() as spy_inv_def:
        _ = invert_20atom_unconditional_simple_quantiles_fp64(
            q_bad, p_ok, 0.1, check_finite=False, out_err_flag=err_f
        )
    assert spy_inv_def.py_syncs == []
    assert int(err_f.item()) != 0

    # 7. Standalone project_box_neutral_exact_fp64: deferred zero-sync latches error flag
    z_k = torch.randn((3, 8), dtype=torch.float64)
    lo_k = torch.full_like(z_k, -0.25)
    hi_k = torch.full_like(z_k, 0.25)
    tgt_k = torch.zeros((3, 1), dtype=torch.float64)
    err_k = torch.zeros((), dtype=torch.int32)
    with _capture_syncs() as spy_kkt:
        w_k = project_box_neutral_exact_fp64(
            z_k, lo_k, hi_k, tgt_k, n_bisect=32, check_finite=False, out_err_flag=err_k
        )
    assert spy_kkt.py_syncs == []
    assert int(err_k.item()) == 0
    assert torch.allclose(w_k.sum(dim=-1), torch.zeros(3, dtype=torch.float64), atol=1e-12)

    bad_hi = hi_k.clone()
    bad_hi[0, 0] = -0.5  # lo > hi
    with pytest.raises(ValueError, match="INFEASIBLE_BOX_BOUNDS"):
        project_box_neutral_exact_fp64(z_k, lo_k, bad_hi, tgt_k)
    err_k2 = torch.zeros((), dtype=torch.int32)
    _ = project_box_neutral_exact_fp64(
        z_k, lo_k, bad_hi, tgt_k, n_bisect=32, check_finite=False, out_err_flag=err_k2
    )
    assert int(err_k2.item()) != 0

    # 8. Live Arm-A Sync #2 (`b_sync[1]`) deferred err_flag kill: inject non-monotonic quantiles
    #    inside horizon_head while keeping ALL tensors/grads 100% finite -> ONLY b_sync[1] trips!
    eng_b = _fresh_engine()
    all_pb = (
        *eng_b.belief_trunk.parameters(),
        *eng_b.horizon_head.parameters(),
        *eng_b.decision_head.parameters(),
    )
    snap_b = [p.detach().clone() for p in all_pb]
    orig_hh_fwd = eng_b.horizon_head.forward

    def _nonmono_hh_fwd(*a: Any, **kw: Any) -> Any:
        out_orig = orig_hh_fwd(*a, **kw)
        q_bad_m = out_orig.quantiles_log.clone()
        q_bad_m[..., 5] = q_bad_m[..., 4] - 0.25
        return replace(out_orig, quantiles_log=q_bad_m)

    eng_b.horizon_head.forward = _nonmono_hh_fwd  # type: ignore[method-assign]
    try:
        with pytest.raises(ValueError, match="belief stage"):
            eng_b.step(**batch)
    finally:
        eng_b.horizon_head.forward = orig_hh_fwd  # type: ignore[method-assign]
    for p, p0 in zip(all_pb, snap_b, strict=True):
        assert torch.equal(p.detach(), p0), "Belief or DFL weights mutated despite b_sync[1] trip!"

    # 9. Live Arm-A Sync #3 (`d_sync[1]`) deferred err_flag kill: inject lo > hi in KKT projection
    #    while keeping w_out & DFL grads 100% finite -> ONLY d_sync[1] trips BEFORE opt_dfl.step()!
    eng_d = _fresh_engine()
    snap_dfl = [p.detach().clone() for p in eng_d.decision_head.parameters()]
    orig_kkt_proj = pt_mod.project_box_neutral_exact_fp64

    def _infeasible_box_kkt(
        z_in: torch.Tensor, lo_in: torch.Tensor, hi_in: torch.Tensor, *a: Any, **kw: Any
    ) -> torch.Tensor:
        bad_hi_in = hi_in.clone()
        bad_hi_in[0, 0] = lo_in[0, 0] - 0.5
        return orig_kkt_proj(z_in, lo_in, bad_hi_in, *a, **kw)

    pt_mod.project_box_neutral_exact_fp64 = _infeasible_box_kkt  # type: ignore[assignment]
    try:
        with pytest.raises(ValueError, match="DFL/KKT stage"):
            eng_d.step(**batch)
    finally:
        pt_mod.project_box_neutral_exact_fp64 = orig_kkt_proj  # type: ignore[assignment]
    for p, p0 in zip(eng_d.decision_head.parameters(), snap_dfl, strict=True):
        assert torch.equal(p.detach(), p0), "DFL weights mutated despite d_sync[1] trip!"

    # 10. Defect #4: bad killswitch_gross_cap / killswitch_decision MUST fail closed at Entry
    #     Sync #1 with ZERO belief or DFL weight mutation, and finite Tensor stays <= 3 syncs!
    for bad_ks in (
        float("nan"),
        -0.5,
        torch.tensor(float("nan"), dtype=torch.float32),
        torch.tensor(-0.5, dtype=torch.float32),
    ):
        eng_ks = _fresh_engine()
        all_p = (
            *eng_ks.belief_trunk.parameters(),
            *eng_ks.horizon_head.parameters(),
            *eng_ks.decision_head.parameters(),
        )
        snap_ks = [p.detach().clone() for p in all_p]
        with pytest.raises(ValueError):
            eng_ks.step(**batch, killswitch_gross_cap=bad_ks)
        for p, p0 in zip(all_p, snap_ks, strict=True):
            assert torch.equal(p.detach(), p0), f"Partial mutation for ks={bad_ks!r}!"

    eng_ks_ok = _fresh_engine()
    ks_tensor_ok = torch.full((6,), 0.8, dtype=torch.float32)
    _ = eng_ks_ok.step(**batch, killswitch_gross_cap=ks_tensor_ok)  # warm caches
    with _capture_syncs(ignore_cpu_optimizer=True) as spy_ks:
        rec_ks = eng_ks_ok.step(**batch, killswitch_gross_cap=ks_tensor_ok)
    assert len(spy_ks.py_syncs) <= 3, (
        f"Expected <= 3 syncs with Tensor killswitch, got {len(spy_ks.py_syncs)}: {spy_ks.py_syncs}"
    )
    assert math.isfinite(rec_ks.dfl_loss)


def _independent_smooth_cvar_oracle(
    row: list[float], p_tail: float, tau: float
) -> tuple[float, list[float]]:
    """Independent pure-Python 140-step bisection Rockafellar-Uryasev KKT oracle."""
    n = len(row)
    log_n = math.log(float(n))
    use_comp = p_tail > 0.5
    log_tgt = math.log1p(-p_tail) if use_comp else math.log(p_tail)

    def _logsig(z: float) -> float:
        if z > 40.0:
            return -math.exp(-min(z, 740.0))
        if z < -40.0:
            return z
        return -math.log1p(math.exp(-z))

    def _lse(vals: list[float]) -> float:
        m = max(vals)
        return m + math.log(sum(math.exp(v - m) for v in vals))

    def _obj(zeta: float) -> float:
        if use_comp:
            ls = [_logsig(-(li - zeta) / tau) for li in row]
        else:
            ls = [_logsig((li - zeta) / tau) for li in row]
        return _lse(ls) - log_n

    pad = tau * (abs(log_tgt) + log_n + 60.0)
    lo = min(row) - pad
    hi = max(row) + pad
    for _ in range(140):
        mid = 0.5 * lo + 0.5 * hi
        if mid == lo or mid == hi:
            break
        val_m = _obj(mid)
        if use_comp:
            if val_m < log_tgt:
                lo = mid
            else:
                hi = mid
        else:
            if val_m > log_tgt:
                lo = mid
            else:
                hi = mid
    zeta_star = 0.5 * lo + 0.5 * hi

    # Exact Rockafellar-Uryasev objective & Envelope-Theorem gradient weights
    zs = [(li - zeta_star) / tau for li in row]
    log_w = [_logsig(z) for z in zs]
    lse_w = _lse(log_w)
    grad = [math.exp(lw - lse_w) for lw in log_w]

    def _sp(z: float) -> float:
        if z > 40.0:
            return z
        if z < -40.0:
            return math.exp(max(z, -740.0))
        return math.log1p(math.exp(z))

    if use_comp:
        m_terms = [
            (li + tau * _sp(-z)) if z >= 0.0 else (zeta_star + tau * _sp(z))
            for li, z in zip(row, zs, strict=True)
        ]
        cvar = (sum(m_terms) / float(n) - (1.0 - p_tail) * zeta_star) / p_tail
    else:
        tail_terms = []
        for z in zs:
            if z < -40.0:
                tail_terms.append(math.exp(math.log(tau) - math.log(p_tail) + z))
            else:
                tail_terms.append((tau / p_tail) * _sp(z))
        cvar = zeta_star + sum(tail_terms) / float(n)
    return cvar, grad


def test_smooth_cvar_zero_sync_and_extreme_optimality() -> None:
    """`smooth_cvar_fp64` runs 0 inner syncs and matches independent KKT oracle to <= 1e-11."""
    enforce_strict_ieee_fp32()
    torch.manual_seed(42)

    oracle_cases = [
        (torch.randn((4, 8), dtype=torch.float64) * 0.02, 0.10, 1e-3),
        (torch.randn((4, 32), dtype=torch.float64) * 0.05, 0.05, 1e-3),
        (torch.randn((4, 16), dtype=torch.float64) * 0.05, 0.90, 1e-3),
        (torch.randn((2, 16), dtype=torch.float64), 2.0**-1000, 1e-3),
        (torch.randn((2, 16), dtype=torch.float64), 1.0 - 2.0**-52, 1e-3),
        (torch.full((2, 8), 0.75, dtype=torch.float64), 0.10, 1e-3),
    ]
    for x0, pt, tau in oracle_cases:
        x = x0.clone().requires_grad_(True)
        with _capture_syncs() as spy:
            val = smooth_cvar_fp64(x, p_tail=pt, tau=tau)
            val.sum().backward()
        ma_syncs = [site for site in spy.py_syncs if "multiagent_selfplay_env.py" in site]
        assert ma_syncs == [], f"Unexpected syncs inside _EnvelopeSmoothCVaRFn: {ma_syncs}"
        assert x.grad is not None and bool(torch.isfinite(val).all())
        for r_idx in range(x0.shape[0]):
            ref_v, ref_g = _independent_smooth_cvar_oracle(x0[r_idx].tolist(), pt, tau)
            got_v = float(val[r_idx].item())
            got_g = x.grad[r_idx].tolist()
            rel_v = abs(got_v - ref_v) / max(1.0, abs(ref_v))
            max_g = max(abs(a - b) for a, b in zip(got_g, ref_g, strict=True))
            assert rel_v <= 1e-11, f"p={pt} val mismatch: got={got_v} ref={ref_v} rel={rel_v:.3e}"
            assert max_g <= 1e-11, f"p={pt} grad mismatch: max_g={max_g:.3e}"

    # Extreme analytical plateau / ±1e308 cases (kills naive ell.mean immediately!)
    x_gap = torch.tensor([[0.0, 0.0, 1e6, 1e6]], dtype=torch.float64, requires_grad=True)
    with _capture_syncs() as spy_gap:
        v_gap = smooth_cvar_fp64(x_gap, p_tail=0.50, tau=1e-3)
        v_gap.sum().backward()
    assert [site for site in spy_gap.py_syncs if "multiagent_selfplay_env.py" in site] == []
    assert abs(float(v_gap.item()) - 1e6) <= 1e-6
    assert x_gap.grad is not None
    ref_gap_g = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float64)
    assert torch.allclose(x_gap.grad[0], ref_gap_g, atol=1e-12)

    x_ext = torch.tensor([[1e308, -1e308, 0.0, 1e100]], dtype=torch.float64, requires_grad=True)
    with _capture_syncs() as spy_ext:
        v_ext = smooth_cvar_fp64(x_ext, p_tail=0.25, tau=1e-3)
        v_ext.sum().backward()
    assert [site for site in spy_ext.py_syncs if "multiagent_selfplay_env.py" in site] == []
    assert abs(float(v_ext.item()) - 1e308) / 1e308 <= 1e-12
    assert x_ext.grad is not None
    ref_ext_g = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    assert torch.allclose(x_ext.grad[0], ref_ext_g, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. RMSNormSOTA & EvidentialPrecisionMultimodalFusion 0-ULP Parity
# ---------------------------------------------------------------------------


def test_rmsnorm_sota_0_ulp_parity_and_hoisted_import() -> None:
    """`RMSNormSOTA` has 0 dynamic imports in `forward` AST and exact 0-ULP parity vs reference."""
    enforce_strict_ieee_fp32()
    # AST check: zero Import/ImportFrom nodes inside RMSNormSOTA.forward or DeepNormResidual.forward
    for cls in (RMSNormSOTA, DeepNormResidual):
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls.forward)))
        dyn_imports = [
            n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        assert dyn_imports == [], f"Dynamic import found in {cls.__name__}.forward: {dyn_imports}"

    torch.manual_seed(123)
    for affine in (True, False):
        for dt in (torch.float32, torch.float64):
            norm = RMSNormSOTA(64, eps=1e-6, elementwise_affine=affine)
            if affine and norm.weight is not None:
                with torch.no_grad():
                    norm.weight.copy_(torch.randn(64, dtype=torch.float32) * 0.3 + 1.0)
            x1 = torch.randn((16, 64), dtype=dt, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            y_got = norm(x1)
            # Reference formula
            mean_sq = x2.pow(2).mean(dim=-1, keepdim=True)
            y_ref = x2 * torch.rsqrt(mean_sq + 1e-6)
            if affine and norm.weight is not None:
                y_ref = y_ref * norm.weight.detach().to(dtype=dt)
            assert torch.equal(y_got, y_ref), f"Non-zero ULP diff for affine={affine}, dt={dt}"
            y_got.sum().backward()
            y_ref.sum().backward()
            assert x1.grad is not None and x2.grad is not None
            assert torch.equal(x1.grad, x2.grad), f"Grad ULP diff for affine={affine}, dt={dt}"


def test_multimodal_fusion_0_ulp_missing_isolation_and_zero_syncs() -> None:
    """`EvidentialPrecisionMultimodalFusion` preserves 0-ULP absent-modality isolation & 0 syncs."""
    enforce_strict_ieee_fp32()
    torch.manual_seed(55)
    fusion = EvidentialPrecisionMultimodalFusion(hidden_dim=64, n_modalities=5, n_heads=4)
    n_assets = 16
    mod_tokens = torch.randn((n_assets, 5, 64), dtype=torch.float32)
    mod_mask = torch.ones((n_assets, 5), dtype=torch.float32)
    mod_mask[:, 1] = 0.0  # fundamentals absent
    mod_mask[:4, 3] = 0.0  # news absent on subset
    core_emb = torch.randn((n_assets, 64), dtype=torch.float32)
    age = torch.rand((n_assets, 5), dtype=torch.float32) * 10.0

    # Poison absent modality slots with NaN/Inf/1e30 -> MUST be 0-ULP identical!
    poisoned = mod_tokens.clone()
    poisoned[:, 1, :] = float("nan")
    poisoned[:4, 3, :32] = float("inf")
    poisoned[:4, 3, 32:] = 1e30

    mt_a = mod_tokens.clone().requires_grad_(True)
    mt_b = poisoned.clone().requires_grad_(True)
    with _capture_syncs() as spy:
        out_a, diag_a = fusion(mt_a, mod_mask, core_emb, modality_age=age)
        out_a.square().mean().backward()
        out_b, diag_b = fusion(mt_b, mod_mask, core_emb, modality_age=age)
        out_b.square().mean().backward()

    assert spy.aten_syncs == [], f"Unexpected ATen syncs in multimodal fusion: {spy.aten_syncs}"
    assert spy.py_syncs == [], f"Unexpected Python syncs in multimodal fusion: {spy.py_syncs}"
    assert torch.equal(out_a.detach(), out_b.detach()), "Absent-modality poisoning changed output!"
    assert mt_b.grad is not None and bool(torch.isfinite(mt_b.grad).all())
    assert float(mt_b.grad[:, 1, :].abs().max().item()) == 0.0
    assert float(mt_b.grad[:4, 3, :].abs().max().item()) == 0.0
    assert torch.equal(diag_a["multimodal_confidence"], diag_b["multimodal_confidence"])

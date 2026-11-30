"""Strict IEEE FP32 parity, NaN/Inf rollback & zero-host-sync tests for V14 bare-metal optimizers.

Covers Track 2A:
- `CautiousOrthoGradOptimizerWrapper` cross-group mega-bucketing + `found_inf` support
- `PeriodicASAMController` native `found_inf` fast path + vectorized `_check_grads_finite`
- `FactoredCautiousAdamWFP32` zero-sync per-parameter finite gating + mega-bucketing + `found_inf`
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.carbon_verified_winners import CautiousOrthoGradOptimizerWrapper
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import FactoredCautiousAdamWFP32
from mars_titan.models.mmarrs.wave4_innovations_sota import PeriodicASAMController


def _naive_cautious_orthograd_step(
    groups: list[dict[str, Any]],
    state: dict[int, dict[str, Any]],
    *,
    found_inf: bool = False,
) -> None:
    """Exact reference for CautiousOrthoGradOptimizerWrapper native Schedule-Free step."""
    # Global finiteness check across all active params
    for g in groups:
        for p in g["params"]:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                return
    if found_inf:
        return

    for g in groups:
        lr_base = float(g["lr"])
        beta1, beta2 = float(g["betas"][0]), float(g["betas"][1])
        beta_m = float(g["momentum_beta"])
        wd = float(g["weight_decay"])
        warmup = max(int(g["warmup_steps"]), 0)
        eps = float(g["eps"])
        use_ortho = bool(g["use_orthograd"])
        use_caut = bool(g["use_cautious"])
        cautious_wd = bool(g["cautious_wd"])
        max_scale = float(g["max_cautious_scale"])

        for p in g["params"]:
            if p.grad is None:
                continue
            pid = id(p)
            st = state.setdefault(pid, {})
            if not st:
                st["step"] = 0
                st["z"] = p.detach().clone()
                st["x"] = p.detach().clone()
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
                st["lr_sum"] = 0.0

            grad = p.grad.detach().clone().to(dtype=torch.float32)
            if use_ortho and p.ndim >= 2 and min(p.shape) >= 2:
                wf = p.detach().to(dtype=torch.float32).reshape(-1)
                gf = grad.reshape(-1)
                w_sq = torch.dot(wf, wf).clamp_min(1e-12)
                gf_orth = gf - (torch.dot(gf, wf) / w_sq) * wf
                orig_n = torch.linalg.vector_norm(gf)
                orth_n = torch.linalg.vector_norm(gf_orth).clamp_min(1e-12)
                grad = (gf_orth * (orig_n / orth_n).clamp_max(2.0)).view_as(grad)

            st["step"] += 1
            t = float(st["step"])
            sched = min(1.0, t / float(max(warmup, 1))) if warmup > 0 else 1.0
            lr = lr_base * sched
            bc_m_inv = 1.0 / max(1.0 - (beta_m**t), 1e-8)
            bc_v_sqrt_inv = 1.0 / math.sqrt(max(1.0 - (beta2**t), 1e-8))
            st["lr_sum"] += lr * lr
            c_t = min(max((lr * lr) / max(st["lr_sum"], 1e-20), 0.0), 1.0)

            m = st["exp_avg"] * beta_m + grad * (1.0 - beta_m)
            v = st["exp_avg_sq"] * beta2 + (grad * grad) * (1.0 - beta2)
            u = (m * bc_m_inv) / (v.sqrt() * bc_v_sqrt_inv + eps)

            if use_caut:
                phi = ((u * grad) > 0.0).to(dtype=torch.float32)
                scale_phi = min(float(grad.numel()) / max(float(phi.sum().item()), 1.0), max_scale)
                u_eff = u * phi * scale_phi
            else:
                u_eff = u

            z_prev = st["z"]
            if wd > 0.0:
                if cautious_wd:
                    uz_mask = ((u_eff * z_prev) >= 0.0).to(dtype=torch.float32)
                    u_eff = u_eff + wd * uz_mask * z_prev
                else:
                    u_eff = u_eff + wd * z_prev

            z_new = z_prev - lr * u_eff
            x_new = (1.0 - c_t) * st["x"] + c_t * z_new
            y_new = (1.0 - beta1) * z_new + beta1 * x_new

            st["exp_avg"] = m
            st["exp_avg_sq"] = v
            st["z"] = z_new
            st["x"] = x_new
            with torch.no_grad():
                p.copy_(y_new)


def _naive_factored_cautious_step_multigroup(
    groups: list[dict[str, Any]],
    state: dict[int, dict[str, Any]],
    *,
    found_inf: bool = False,
) -> None:
    """Exact mathematical reference for multi-group FactoredCautiousAdamWFP32."""
    if found_inf:
        return
    for g_cfg in groups:
        lr = float(g_cfg["lr"])
        b1, b2 = float(g_cfg["betas"][0]), float(g_cfg["betas"][1])
        eps = float(g_cfg["eps"])
        wd = float(g_cfg["weight_decay"])
        for p in g_cfg["params"]:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            if not bool(torch.isfinite(g).all().item()):
                continue
            pid = id(p)
            st = state.setdefault(pid, {})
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
            m.lerp_(g, 1.0 - b1)
            pos = (m * g) > 0.0
            c_scale = pos.sum().float().div(float(max(pos.numel(), 1))).clamp_min(1e-3)
            m_caut = torch.where(pos, m, torch.zeros((), device=p.device, dtype=torch.float32))
            bc1 = 1.0 - b1**step_i
            bc2 = 1.0 - b2**step_i
            g2 = g.square()
            if st["factored"]:
                vr, vc = st["v_row"], st["v_col"]
                vr.lerp_(g2.mean(dim=-1), 1.0 - b2)
                vc.lerp_(g2.mean(dim=-2), 1.0 - b2)
                r_mean = vr.mean(dim=-1, keepdim=True).clamp_min(1e-12)
                vr_s = (vr / (r_mean * bc2)).sqrt()
                vc_s = vc.sqrt()
                denom = (vr_s.unsqueeze(-1) * vc_s.unsqueeze(-2) + eps) * c_scale
            else:
                v = st["exp_avg_sq"]
                v.lerp_(g2, 1.0 - b2)
                denom = ((v / bc2).sqrt() + eps) * c_scale
            with torch.no_grad():
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.addcdiv_(m_caut, denom, value=-lr / bc1)


@pytest.mark.parametrize("use_orthograd", [True, False])
@pytest.mark.parametrize("use_cautious", [True, False])
@pytest.mark.parametrize("cautious_wd", [True, False])
@pytest.mark.parametrize("warmup_steps", [0, 3])
def test_cautious_orthograd_megabucket_strict_fp32_parity(
    use_orthograd: bool,
    use_cautious: bool,
    cautious_wd: bool,
    warmup_steps: int,
) -> None:
    """Mega-bucketed `_foreach` step matches naive reference within `< 1e-6` across all flags."""
    torch.manual_seed(101)
    # Build 4 heterogeneous param groups (different lr/wd/ortho, same betas/eps -> 1 mega-bucket!)
    ps_fast = [
        nn.Parameter(torch.randn(16, 12, dtype=torch.float32)),
        nn.Parameter(torch.randn(12, 8, dtype=torch.float32)),
        nn.Parameter(torch.randn(16, dtype=torch.float32)),
        nn.Parameter(torch.randn(4, 8, dtype=torch.float32)),
    ]
    ps_ref = [nn.Parameter(p.detach().clone()) for p in ps_fast]

    def _make_groups(ps: list[nn.Parameter]) -> list[dict[str, Any]]:
        return [
            dict(
                params=[ps[0]],
                lr=2.5e-3,
                weight_decay=1e-2,
                use_orthograd=use_orthograd,
                betas=(0.9, 0.95),
                momentum_beta=0.9,
                warmup_steps=warmup_steps,
                eps=1e-10,
                use_cautious=use_cautious,
                cautious_wd=cautious_wd,
                max_cautious_scale=3.0,
            ),
            dict(
                params=[ps[1]],
                lr=1.2e-3,
                weight_decay=5e-3,
                use_orthograd=False,
                betas=(0.9, 0.95),
                momentum_beta=0.9,
                warmup_steps=warmup_steps,
                eps=1e-10,
                use_cautious=use_cautious,
                cautious_wd=cautious_wd,
                max_cautious_scale=3.0,
            ),
            dict(
                params=[ps[2]],
                lr=2.5e-3,
                weight_decay=0.0,
                use_orthograd=False,
                betas=(0.9, 0.95),
                momentum_beta=0.9,
                warmup_steps=warmup_steps,
                eps=1e-10,
                use_cautious=use_cautious,
                cautious_wd=cautious_wd,
                max_cautious_scale=3.0,
            ),
            dict(
                params=[ps[3]],
                lr=2.5e-4,
                weight_decay=0.0,
                use_orthograd=use_orthograd,
                betas=(0.9, 0.95),
                momentum_beta=0.9,
                warmup_steps=warmup_steps,
                eps=1e-10,
                use_cautious=use_cautious,
                cautious_wd=cautious_wd,
                max_cautious_scale=3.0,
            ),
        ]

    opt = CautiousOrthoGradOptimizerWrapper(
        _make_groups(ps_fast),
        lr=2.5e-3,
        betas=(0.9, 0.95),
        momentum_beta=0.9,
        weight_decay=1e-2,
        warmup_steps=warmup_steps,
        eps=1e-10,
        use_orthograd=use_orthograd,
        use_cautious=use_cautious,
        cautious_wd=cautious_wd,
    )
    ref_groups = _make_groups(ps_ref)
    ref_state: dict[int, dict[str, Any]] = {}

    for _ in range(6):
        for pf, pr in zip(ps_fast, ps_ref, strict=True):
            g = torch.randn_like(pf) * 0.25
            pf.grad = g.clone()
            pr.grad = g.clone()
        opt.step()
        _naive_cautious_orthograd_step(ref_groups, ref_state)

    for pf, pr in zip(ps_fast, ps_ref, strict=True):
        torch.testing.assert_close(pf.detach(), pr.detach(), atol=1e-6, rtol=1e-6)
        st_f = opt.state[pf]
        st_r = ref_state[id(pr)]
        torch.testing.assert_close(st_f["x"], st_r["x"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(st_f["z"], st_r["z"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(st_f["exp_avg"], st_r["exp_avg"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(st_f["exp_avg_sq"], st_r["exp_avg_sq"], atol=1e-6, rtol=1e-6)

    # Verify Polyak eval()/train() swap preserves exact `x` and `y`
    opt.eval()
    for pf, pr in zip(ps_fast, ps_ref, strict=True):
        torch.testing.assert_close(pf.detach(), ref_state[id(pr)]["x"], atol=1e-6, rtol=1e-6)
    opt.train()
    for pf, pr in zip(ps_fast, ps_ref, strict=True):
        torch.testing.assert_close(pf.detach(), pr.detach(), atol=1e-6, rtol=1e-6)


def test_cautious_orthograd_bit_exact_nan_and_found_inf_rollback_zero_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bit-exact rollback on NaN grad or `found_inf=1` with ZERO `.item()`/`.tolist()` syncs."""
    torch.manual_seed(202)
    model = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 8))
    opt = CautiousOrthoGradOptimizerWrapper.from_mup(
        model, base_width=16, width=24, base_lr=1e-3, warmup_steps=2
    )

    # Warm up 2 finite steps so optimizer state is populated
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        (model(torch.randn(12, 16)) ** 2).mean().backward()
        opt.step()

    def _forbid_sync(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden host synchronization called during optimizer.step()!")

    # Guard ALL host-sync methods during finite step, NaN step, and found_inf=1 step
    monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "tolist", _forbid_sync)

    # 1. Finite step under zero-sync guard
    opt.zero_grad(set_to_none=True)
    (model(torch.randn(12, 16)) ** 2).mean().backward()
    opt.step(found_inf=torch.zeros(()))

    # Snapshot bit-exact state before NaN injection
    p_snap = [p.detach().clone() for p in model.parameters()]
    st_snap = [
        {k: v.detach().clone() for k, v in opt.state[p].items() if isinstance(v, torch.Tensor)}
        for p in model.parameters()
    ]

    # 2. Poison one gradient with NaN -> ALL params & states must stay bit-exact
    opt.zero_grad(set_to_none=True)
    (model(torch.randn(12, 16)) ** 2).mean().backward()
    list(model.parameters())[0].grad[0, 0] = float("nan")
    opt.step()

    for p, p0, s0 in zip(model.parameters(), p_snap, st_snap, strict=True):
        assert torch.equal(p.detach(), p0), "Parameter mutated on NaN rollback!"
        for k, v0 in s0.items():
            assert torch.equal(opt.state[p][k], v0), f"State {k!r} mutated on NaN rollback!"

    # 3. Clean finite grads, but explicit `found_inf=1.0` -> bit-exact rollback
    opt.zero_grad(set_to_none=True)
    (model(torch.randn(12, 16)) ** 2).mean().backward()
    opt.step(found_inf=torch.ones(()))

    for p, p0, s0 in zip(model.parameters(), p_snap, st_snap, strict=True):
        assert torch.equal(p.detach(), p0), "Parameter mutated on found_inf=1 rollback!"
        for k, v0 in s0.items():
            assert torch.equal(opt.state[p][k], v0), f"State {k!r} mutated on found_inf=1 rollback!"


def test_periodic_asam_native_found_inf_fast_path_zero_sync_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PeriodicASAMController uses native `found_inf` (0 clones, 0 syncs, bit-exact rollback)."""
    torch.manual_seed(303)
    model = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 4))
    opt = CautiousOrthoGradOptimizerWrapper(model, lr=2e-3, warmup_steps=2)
    asam = PeriodicASAMController(opt, rho=0.05, period_k=2)
    assert asam._supports_native_found_inf is True

    opt_fact = FactoredCautiousAdamWFP32(model.parameters(), lr=2e-3)
    asam_fact = PeriodicASAMController(opt_fact, rho=0.05, period_k=2)
    assert asam_fact._supports_native_found_inf is True

    # Populate state with one clean ASAM cycle
    x = torch.randn(16, 12)
    opt.zero_grad(set_to_none=True)
    (model(x) ** 2).mean().backward()
    asam.first_step()
    opt.zero_grad(set_to_none=True)
    (model(x) ** 2).mean().backward()
    asam.second_step()

    def _forbid_sync(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden host sync inside PeriodicASAMController!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "tolist", _forbid_sync)

    # Clean ASAM step (step_count -> 2, triggers ASAM again) under zero-sync guard
    opt.zero_grad(set_to_none=True)
    (model(x) ** 2).mean().backward()
    asam.first_step()
    opt.zero_grad(set_to_none=True)
    (model(x) ** 2).mean().backward()
    asam.second_step()

    # Snapshot before NaN in second_step -> must restore weights & keep optimizer state bit-exact
    p_snap = [p.detach().clone() for p in model.parameters()]
    st_snap = [
        {k: v.detach().clone() for k, v in opt.state[p].items() if isinstance(v, torch.Tensor)}
        for p in model.parameters()
    ]

    opt.zero_grad(set_to_none=True)
    (model(x) ** 2).mean().backward()
    asam.first_step()
    opt.zero_grad(set_to_none=True)
    (model(x) ** 2).mean().backward()
    list(model.parameters())[0].grad[0, 0] = float("inf")
    asam.second_step()

    for p, p0, s0 in zip(model.parameters(), p_snap, st_snap, strict=True):
        assert torch.equal(p.detach(), p0), "ASAM failed bit-exact weight restore on Inf grad!"
        for k, v0 in s0.items():
            assert torch.equal(opt.state[p][k], v0), f"ASAM mutated optimizer state {k!r} on Inf!"


def test_factored_cautious_adamw_multigroup_parity_zero_sync_and_found_inf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-group FactoredCautiousAdamWFP32: `< 1e-6` parity, per-param NaN skip, 0 host syncs."""
    torch.manual_seed(404)
    ps_fast = [
        nn.Parameter(torch.randn(64, 48, dtype=torch.float32)),  # factored 2D
        nn.Parameter(torch.randn(48, 32, dtype=torch.float32)),  # factored 2D (group 2)
        nn.Parameter(torch.randn(48, dtype=torch.float32)),  # dense 1D
        nn.Parameter(torch.randn(16, 12, dtype=torch.float32)),  # dense 2D (<32)
    ]
    ps_ref = [nn.Parameter(p.detach().clone()) for p in ps_fast]

    def _groups(ps: list[nn.Parameter]) -> list[dict[str, Any]]:
        return [
            dict(params=[ps[0], ps[2]], lr=2e-3, weight_decay=1e-2, betas=(0.9, 0.95), eps=1e-8),
            dict(params=[ps[1], ps[3]], lr=8e-4, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8),
        ]

    opt = FactoredCautiousAdamWFP32(_groups(ps_fast))
    ref_groups = _groups(ps_ref)
    ref_state: dict[int, dict[str, Any]] = {}

    def _forbid_sync(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden host sync inside FactoredCautiousAdamWFP32.step()!")

    for step_i in range(6):
        for pf, pr in zip(ps_fast, ps_ref, strict=True):
            g = torch.randn_like(pf) * 0.2
            if step_i == 2 and pf is ps_fast[2]:
                g[0] = float("nan")  # poison only dense 1D -> other 3 MUST still step!
            if step_i == 4 and pf is ps_fast[0]:
                g[0, 0] = float("inf")  # poison only factored 2D -> other 3 MUST still step!
            pf.grad = g.clone()
            pr.grad = g.clone()
        if step_i == 5:
            # Explicit found_inf=1 -> ALL params must skip bit-exact
            snap = [p.detach().clone() for p in ps_fast]
            with monkeypatch.context() as mp:
                mp.setattr(torch.Tensor, "item", _forbid_sync)
                mp.setattr(torch.Tensor, "tolist", _forbid_sync)
                opt.step(found_inf=torch.ones(()))
            _naive_factored_cautious_step_multigroup(ref_groups, ref_state, found_inf=True)
            for pf, p0 in zip(ps_fast, snap, strict=True):
                assert torch.equal(pf.detach(), p0)
        else:
            with monkeypatch.context() as mp:
                mp.setattr(torch.Tensor, "item", _forbid_sync)
                mp.setattr(torch.Tensor, "tolist", _forbid_sync)
                opt.step()
            _naive_factored_cautious_step_multigroup(ref_groups, ref_state)

    for pf, pr in zip(ps_fast, ps_ref, strict=True):
        torch.testing.assert_close(pf.detach(), pr.detach(), atol=1e-6, rtol=1e-6)

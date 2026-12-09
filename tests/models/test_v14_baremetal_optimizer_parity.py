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


def test_fused_opt_triton_static_zero_host_syncs_and_zero_torch_tensor() -> None:
    """`fused_opt_triton_fp32.py` must have 0 static host syncs and 0 `torch.tensor(...)` calls."""
    import ast
    from pathlib import Path

    from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs

    src_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "mars_titan"
        / "models"
        / "mmarrs"
        / "fused_opt_triton_fp32.py"
    )
    rep = audit_zero_host_syncs(src_path)
    assert rep["clean"] is True and rep["total_findings"] == 0, f"Host sync hits: {rep}"

    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    bad_calls = [
        int(node.lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "tensor"
    ]
    assert bad_calls == [], f"Forbidden torch.tensor() lines: {bad_calls}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton opt parity")
@pytest.mark.parametrize(
    ("use_ortho", "use_caut", "caut_wd"),
    [(True, True, True), (True, True, False), (False, True, True), (True, False, True)],
)
def test_cuda_triton_cog_multigroup_parity_dynamic_grads_and_overflow_rollback(
    monkeypatch: pytest.MonkeyPatch,
    use_ortho: bool,
    use_caut: bool,
    caut_wd: bool,
) -> None:
    """Fused multi-tensor Triton CautiousOrthoGrad: `< 1e-6` parity, dynamic ptr/LR, overflow."""
    import mars_titan.models.mmarrs.fused_opt_triton_fp32 as fot

    assert fot.HAS_FUSED_OPT_TRITON
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(701)

    shapes = [(64, 128), (128, 64), (64, 64), (32, 48), (64,), (32,)]
    ps_ref = [nn.Parameter(torch.randn(s, device="cuda", dtype=torch.float32)) for s in shapes]
    ps_tri = [nn.Parameter(p.detach().clone()) for p in ps_ref]

    def _mk_groups(ps: list[nn.Parameter]) -> list[dict[str, Any]]:
        return [
            dict(params=[ps[0], ps[1]], lr=1e-3, weight_decay=1e-2, use_orthograd=use_ortho),
            dict(params=[ps[2], ps[3]], lr=5e-4, weight_decay=0.0, use_orthograd=use_ortho),
            dict(params=[ps[4], ps[5]], lr=1e-3, weight_decay=0.0, use_orthograd=False),
        ]

    opt_ref = CautiousOrthoGradOptimizerWrapper(
        _mk_groups(ps_ref),
        use_orthograd=use_ortho,
        use_cautious=use_caut,
        cautious_wd=caut_wd,
        warmup_steps=4,
    )
    opt_tri = CautiousOrthoGradOptimizerWrapper(
        _mk_groups(ps_tri),
        use_orthograd=use_ortho,
        use_cautious=use_caut,
        cautious_wd=caut_wd,
        warmup_steps=4,
    )

    # 3 clean steps with fresh grad allocations (zero_grad(set_to_none=True)) + changing LR
    # and explicitly distinct per-group `polyak_lr` (WSD warmdown Polyak contract!).
    polyak_lrs = [1.5e-3, 7.5e-4, 2.0e-3]
    for step_i in range(3):
        for g_idx, (g_r, g_t) in enumerate(
            zip(opt_ref.param_groups, opt_tri.param_groups, strict=True)
        ):
            new_lr = float(g_r["lr"]) * (1.0 + 0.05 * step_i)
            g_r["lr"] = new_lr
            g_t["lr"] = new_lr
            g_r["polyak_lr"] = polyak_lrs[g_idx]
            g_t["polyak_lr"] = polyak_lrs[g_idx]
        for pr, pt in zip(ps_ref, ps_tri, strict=True):
            gr = torch.randn_like(pr) * 0.1
            pr.grad = gr.clone()
            pt.grad = gr.clone()  # distinct data_ptr every step!
        with monkeypatch.context() as mp:
            mp.setattr(fot, "HAS_FUSED_OPT_TRITON", False)
            opt_ref.step()
        opt_tri.step()

    torch.cuda.synchronize()
    for pr, pt in zip(ps_ref, ps_tri, strict=True):
        torch.testing.assert_close(pt.detach(), pr.detach(), atol=1e-6, rtol=1e-6)
        for k in ("exp_avg", "exp_avg_sq", "z", "x", "step", "lr_sum"):
            torch.testing.assert_close(
                opt_tri.state[pt][k], opt_ref.state[pr][k], atol=1e-6, rtol=1e-6
            )

    # Adversarial rollback: (a) 3e18 * 8192 elems (norm^2 > FLT_MAX), (b) NaN, (c) found_inf
    for mode in ("norm_overflow", "nan", "found_inf"):
        snap_p = [p.detach().clone() for p in ps_tri]
        snap_st = [{k: v.clone() for k, v in opt_tri.state[p].items()} for p in ps_tri]
        for idx, pt in enumerate(ps_tri):
            gr = torch.randn_like(pt) * 0.1
            if mode == "norm_overflow" and idx == 0:
                gr.fill_(3.0e18)  # each element^2=9e36 finite, sum=7.37e40 > FLT_MAX!
            elif mode == "nan" and idx == 5:
                gr[0] = float("nan")
            pt.grad = gr
        opt_tri.step(
            found_inf=torch.ones((), device="cuda", dtype=torch.float32)
            if mode == "found_inf"
            else None
        )
        torch.cuda.synchronize()
        for pt, p0, st0 in zip(ps_tri, snap_p, snap_st, strict=True):
            assert torch.equal(pt.detach(), p0), f"COG Triton mutated weight on {mode}"
            for k, v0 in st0.items():
                assert torch.equal(opt_tri.state[pt][k], v0), f"COG Triton mutated {k} on {mode}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton opt parity")
def test_cuda_triton_cog_multibucket_and_fcaw_large_factored_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-bucket `ext_global_ok` rollback in COG + >BLOCK_V (1536x1536) FCAW parity."""
    import mars_titan.models.mmarrs.fused_opt_triton_fp32 as fot

    assert fot.HAS_FUSED_OPT_TRITON
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(808)

    # 1. Multi-bucket COG (g0 use_cautious=True, g1 use_cautious=False): NaN in g1 rolls back g0!
    p0 = nn.Parameter(torch.randn(32, 32, device="cuda", dtype=torch.float32))
    p1 = nn.Parameter(torch.randn(32, device="cuda", dtype=torch.float32))
    opt_mb = CautiousOrthoGradOptimizerWrapper(
        [
            dict(params=[p0], lr=1e-3, weight_decay=1e-2, use_orthograd=True, use_cautious=True),
            dict(params=[p1], lr=1e-3, weight_decay=0.0, use_orthograd=False, use_cautious=False),
        ]
    )
    p0.grad = torch.randn_like(p0) * 0.05
    p1.grad = torch.randn_like(p1) * 0.05
    opt_mb.step()  # clean step
    p0_snap = p0.detach().clone()
    p1_snap = p1.detach().clone()
    p0.grad = torch.randn_like(p0) * 0.05
    p1.grad = torch.full_like(p1, float("nan"))
    opt_mb.step()  # cross-bucket poison must roll back BOTH buckets bit-exact
    torch.cuda.synchronize()
    assert torch.equal(p0.detach(), p0_snap)
    assert torch.equal(p1.detach(), p1_snap)

    # 1b. P1-2 CUDA Triton overflow-safe Polyak update (`x=+2e38, z=-2e38, c=0.25 -> x=+1e38`)
    # across BOTH `use_cautious=False` (Pass 2 kernel) and `use_cautious=True` (Pass 3 kernel)!
    for use_caut_ext in (False, True):
        p_ext = nn.Parameter(torch.full((16,), 2.0e38, device="cuda", dtype=torch.float32))
        opt_ext = CautiousOrthoGradOptimizerWrapper(
            [
                dict(
                    params=[p_ext],
                    lr=1.0,
                    weight_decay=0.0,
                    use_orthograd=False,
                    use_cautious=use_caut_ext,
                    warmup_steps=0,
                )
            ]
        )
        st_ext = opt_ext._ensure_param_state(p_ext)
        st_ext["x"].fill_(2.0e38)
        st_ext["z"].fill_(-2.0e38)
        st_ext["lr_sum"].fill_(3.0)  # next lr_sum = 3 + 1 = 4 -> c_t = 1/4 = 0.25
        p_ext.grad = torch.zeros_like(p_ext)
        opt_ext.step()
        torch.cuda.synchronize()
        assert torch.isfinite(st_ext["x"]).all(), f"Non-finite x on use_cautious={use_caut_ext}"
        assert torch.isfinite(p_ext.detach()).all(), f"Non-finite y on use_cautious={use_caut_ext}"
        torch.testing.assert_close(
            st_ext["x"],
            torch.full_like(st_ext["x"], 1.0e38),
            atol=1e32,
            rtol=1e-5,
        )

    # 1c. P1-1 CUDA Triton zero-sync accepted-step warmdown parity (rejected step stays at LR=1.0)
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
        AdaptiveConvergenceConfig,
        AdaptiveLearningConvergenceController,
    )

    p_wd_t = nn.Parameter(torch.randn(32, 32, device="cuda", dtype=torch.float32))
    p_wd_r = nn.Parameter(p_wd_t.detach().clone())
    opt_wd_t = CautiousOrthoGradOptimizerWrapper(
        [dict(params=[p_wd_t], lr=1e-2, weight_decay=1e-2, use_orthograd=True, use_cautious=True)]
    )
    opt_wd_r = CautiousOrthoGradOptimizerWrapper(
        [dict(params=[p_wd_r], lr=1e-2, weight_decay=1e-2, use_orthograd=True, use_cautious=True)]
    )
    ctrl_wd_t = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=1, max_epochs=5, warmdown_epochs=1, min_lr_ratio=0.0),
        optimizer=opt_wd_t,
    )
    ctrl_wd_r = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=1, max_epochs=5, warmdown_epochs=1, min_lr_ratio=0.0),
        optimizer=opt_wd_r,
    )
    wd_step_t = torch.zeros((), device="cuda", dtype=torch.int64)
    # Step 0 rejected (`found_inf=True`), Step 1 accepted -> MUST apply step 0 initial LR (1.0)!
    g_wd = torch.randn_like(p_wd_t) * 0.1
    ctrl_wd_t.step_warmdown_optimizer_zero_sync(
        opt_wd_t, step_in_warmdown_t=wd_step_t, total_warmdown_steps=2
    )
    p_wd_t.grad = g_wd.clone()
    opt_wd_t.step(found_inf=torch.ones((), device="cuda", dtype=torch.bool))
    # Rejected step did NOT advance `wd_step_t`! Now execute accepted step:
    ctrl_wd_t.step_warmdown_optimizer_zero_sync(
        opt_wd_t, step_in_warmdown_t=wd_step_t, total_warmdown_steps=2
    )
    p_wd_t.grad = g_wd.clone()
    opt_wd_t.step(found_inf=torch.zeros((), device="cuda", dtype=torch.bool))
    wd_step_t.add_(1)

    ctrl_wd_r.step_warmdown_optimizer(opt_wd_r, step_in_warmdown=0, total_warmdown_steps=2)
    p_wd_r.grad = g_wd.clone()
    with monkeypatch.context() as mp:
        mp.setattr(fot, "HAS_FUSED_OPT_TRITON", False)
        opt_wd_r.step()
    torch.cuda.synchronize()
    torch.testing.assert_close(p_wd_t.detach(), p_wd_r.detach(), atol=1e-6, rtol=1e-6)
    assert not torch.equal(p_wd_t.detach(), opt_wd_t.state[p_wd_t]["x"] * 0.0)

    # 2. FCAW large factored 2D (1536x1536 > BLOCK_V) + dense + per-param NaN/overflow isolation
    ps_ref = [
        nn.Parameter(torch.randn(1536, 1536, device="cuda", dtype=torch.float32)),  # > BLOCK_V!
        nn.Parameter(torch.randn(64, 48, device="cuda", dtype=torch.float32)),  # factored 2D
        nn.Parameter(torch.randn(128, device="cuda", dtype=torch.float32)),  # dense 1D
    ]
    ps_tri = [nn.Parameter(p.detach().clone()) for p in ps_ref]
    opt_ref = FactoredCautiousAdamWFP32(
        [
            {"params": ps_ref[:2], "lr": 1e-3, "weight_decay": 1e-2},
            {"params": ps_ref[2:], "lr": 5e-4, "weight_decay": 0.0},
        ]
    )
    opt_tri = FactoredCautiousAdamWFP32(
        [
            {"params": ps_tri[:2], "lr": 1e-3, "weight_decay": 1e-2},
            {"params": ps_tri[2:], "lr": 5e-4, "weight_decay": 0.0},
        ]
    )
    for step_i in range(3):
        for idx, (pr, pt) in enumerate(zip(ps_ref, ps_tri, strict=True)):
            gr = torch.randn_like(pr) * 0.05
            if step_i == 1 and idx == 1:
                gr.fill_(3.0e18)  # norm overflow only on param 1 -> params 0 & 2 MUST step!
            if step_i == 2 and idx == 2:
                gr[0] = float("nan")  # NaN only on param 2 -> params 0 & 1 MUST step!
            pr.grad = gr.clone()
            pt.grad = gr.clone()
        with monkeypatch.context() as mp:
            mp.setattr(fot, "HAS_FUSED_OPT_TRITON", False)
            opt_ref.step()
        opt_tri.step()

    torch.cuda.synchronize()
    for pr, pt in zip(ps_ref, ps_tri, strict=True):
        torch.testing.assert_close(pt.detach(), pr.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(opt_tri.state[pt]["step"], opt_ref.state[pr]["step"])
        torch.testing.assert_close(
            opt_tri.state[pt]["exp_avg"], opt_ref.state[pr]["exp_avg"], atol=1e-6, rtol=1e-6
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton launch audit")
def test_cuda_triton_optimizers_under_20_launches_and_zero_mallocs() -> None:
    """Verify multi-tensor Triton path hits `< 20` CUDA launches and `0` `cudaMalloc` per step."""
    from torch.profiler import ProfilerActivity, profile

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(909)

    shapes = [(128, 128)] * 20 + [(128,)] * 20
    for name, make_fn in [
        (
            "COG",
            lambda ps: CautiousOrthoGradOptimizerWrapper(
                [
                    {"params": ps[:20], "lr": 5e-4, "weight_decay": 1e-2, "use_orthograd": True},
                    {"params": ps[20:], "lr": 1e-3, "weight_decay": 0.0, "use_orthograd": False},
                ],
                use_orthograd=True,
                use_cautious=True,
                cautious_wd=True,
            ),
        ),
        (
            "FCAW",
            lambda ps: FactoredCautiousAdamWFP32(
                [
                    {"params": ps[:20], "lr": 5e-4, "weight_decay": 1e-2},
                    {"params": ps[20:], "lr": 1e-3, "weight_decay": 0.0},
                ]
            ),
        ),
    ]:
        ps = [nn.Parameter(torch.randn(s, device="cuda", dtype=torch.float32)) for s in shapes]
        opt = make_fn(ps)
        for _ in range(3):
            for p in ps:
                p.grad = torch.randn_like(p) * 0.05
            opt.step()
        torch.cuda.synchronize()
        for p in ps:
            p.grad = torch.randn_like(p) * 0.05
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            opt.step()
            torch.cuda.synchronize()
        ka = prof.key_averages()
        launches = sum(
            e.count for e in ka if "cudaLaunchKernel" in e.key or "cuLaunchKernel" in e.key
        )
        mallocs = sum(e.count for e in ka if "cudaMalloc" in e.key)
        assert launches <= 20, f"{name} exceeded 20 launches: {launches}"
        assert mallocs == 0, f"{name} performed {mallocs} per-step cudaMallocs"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for async DMA ring test")
def test_cuda_triton_async_backlog_zero_sync_no_dma_ring_corruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """16 zero-sync steps behind GPU GEMMs with changing grad ptrs + lr/wd must match < 1e-6."""
    import mars_titan.models.mmarrs.fused_opt_triton_fp32 as fot

    assert fot.HAS_FUSED_OPT_TRITON
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2026)

    shapes = [(128, 128)] * 16 + [(64, 64)] * 8 + [(128,)] * 16
    a_gemm = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
    b_gemm = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)

    def _forbid_sync(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden host sync during async backlog optimizer steps!")

    def _mk_opt(kind: str, ps: list[nn.Parameter]) -> Any:
        if kind == "COG":
            return CautiousOrthoGradOptimizerWrapper(
                [
                    {
                        "params": ps[:16],
                        "lr": 1e-3,
                        "weight_decay": 1e-2,
                        "use_orthograd": True,
                    },
                    {
                        "params": ps[16:24],
                        "lr": 5e-4,
                        "weight_decay": 5e-3,
                        "use_orthograd": True,
                    },
                    {
                        "params": ps[24:],
                        "lr": 2e-3,
                        "weight_decay": 0.0,
                        "use_orthograd": False,
                    },
                ],
                use_orthograd=True,
                use_cautious=True,
                cautious_wd=True,
                warmup_steps=4,
            )
        return FactoredCautiousAdamWFP32(
            [
                {"params": ps[:16], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": ps[16:24], "lr": 5e-4, "weight_decay": 5e-3},
                {"params": ps[24:], "lr": 2e-3, "weight_decay": 0.0},
            ]
        )

    for kind in ("COG", "FCAW"):
        ps_sync = [nn.Parameter(torch.randn(s, device="cuda", dtype=torch.float32)) for s in shapes]
        ps_async = [nn.Parameter(p.detach().clone()) for p in ps_sync]

        opt_sync = _mk_opt(kind, ps_sync)
        opt_async = _mk_opt(kind, ps_async)

        # Pre-generate 16 distinct gradient sets (simulating zero_grad(set_to_none=True) ptr churn)
        grad_steps = [[torch.randn_like(p) * 0.05 for p in ps_sync] for _ in range(16)]

        # 1. Step-synced ground truth (with CUDA sync after every single step)
        for k in range(16):
            opt_sync.zero_grad(set_to_none=True)
            for gi, grp in enumerate(opt_sync.param_groups):
                grp["lr"] = 1e-3 * (1.0 + 0.15 * k + 0.05 * gi)
                if gi < 2:
                    grp["weight_decay"] = 1e-2 * (1.0 + 0.1 * k)
            for p, g_t in zip(ps_sync, grad_steps[k], strict=True):
                p.grad = g_t.clone()
            opt_sync.step()
            torch.cuda.synchronize()

        # 2. Zero-sync async backlog: queue heavy GPU GEMMs before each of 16 steps without syncing!
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid_sync)
            mp.setattr(torch.Tensor, "tolist", _forbid_sync)
            mp.setattr(torch.cuda, "synchronize", _forbid_sync)
            for k in range(16):
                _ = torch.mm(a_gemm, b_gemm)
                _ = torch.mm(a_gemm, b_gemm)
                opt_async.zero_grad(set_to_none=True)
                for gi, grp in enumerate(opt_async.param_groups):
                    grp["lr"] = 1e-3 * (1.0 + 0.15 * k + 0.05 * gi)
                    if gi < 2:
                        grp["weight_decay"] = 1e-2 * (1.0 + 0.1 * k)
                for p, g_t in zip(ps_async, grad_steps[k], strict=True):
                    p.grad = g_t.clone()
                opt_async.step()
        torch.cuda.synchronize()

        max_diff = max(
            (pa - ps).abs().max().item() for pa, ps in zip(ps_async, ps_sync, strict=True)
        )
        assert max_diff < 1e-6, f"{kind} async backlog DMA corruption: max_diff={max_diff:.3e}"
        for pa, ps in zip(ps_async, ps_sync, strict=True):
            torch.testing.assert_close(
                opt_async.state[pa]["exp_avg"],
                opt_sync.state[ps]["exp_avg"],
                atol=1e-6,
                rtol=1e-6,
            )
            torch.testing.assert_close(opt_async.state[pa]["step"], opt_sync.state[ps]["step"])

        # 3. Exercise topology cache eviction (>8 active-grad subsets) under async GEMM load
        evict_batches: list[list[tuple[int, torch.Tensor]]] = []
        for evict_i in range(10):
            active_idx = [j for j in range(len(ps_async)) if (j % 10) != evict_i]
            evict_batches.append([(j, torch.randn_like(ps_sync[j]) * 0.03) for j in active_idx])
        for batch in evict_batches:
            opt_sync.zero_grad(set_to_none=True)
            for j, g_ev in batch:
                ps_sync[j].grad = g_ev.clone()
            opt_sync.step()
            torch.cuda.synchronize()
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid_sync)
            mp.setattr(torch.Tensor, "tolist", _forbid_sync)
            mp.setattr(torch.cuda, "synchronize", _forbid_sync)
            for batch in evict_batches:
                _ = torch.mm(a_gemm, b_gemm)
                opt_async.zero_grad(set_to_none=True)
                for j, g_ev in batch:
                    ps_async[j].grad = g_ev.clone()
                opt_async.step()
        torch.cuda.synchronize()
        evict_diff = max(
            (pa - ps).abs().max().item() for pa, ps in zip(ps_async, ps_sync, strict=True)
        )
        assert evict_diff < 1e-6, f"{kind} cache eviction DMA corruption: {evict_diff:.3e}"

    # 4. Verify 0-element parameter safely falls back without division-by-zero
    p_empty = nn.Parameter(torch.empty((0, 64), device="cuda", dtype=torch.float32))
    p_empty.grad = torch.empty_like(p_empty)
    FactoredCautiousAdamWFP32([p_empty]).step()
    CautiousOrthoGradOptimizerWrapper([p_empty]).step()
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for checkpoint resume")
def test_cuda_triton_cpu_checkpoint_load_state_dict_resume_parity_and_asam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU checkpoint `load_state_dict` onto CUDA must keep 0-D scalars on GPU + Triton path."""
    import io

    import mars_titan.models.mmarrs.fused_opt_triton_fp32 as fot
    from mars_titan.models.mmarrs.wave4_innovations_sota import PeriodicASAMController

    assert fot.HAS_FUSED_OPT_TRITON
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(31415)

    shapes = [(64, 64), (64, 48), (64,)]

    for kind in ("COG", "COG_FALLBACK", "FCAW"):
        ps_cont = [nn.Parameter(torch.randn(s, device="cuda", dtype=torch.float32)) for s in shapes]
        ps_res = [nn.Parameter(p.detach().clone()) for p in ps_cont]

        def _make(ps: list[nn.Parameter], *, k_mode: str = kind) -> Any:
            if k_mode in ("COG", "COG_FALLBACK"):
                return CautiousOrthoGradOptimizerWrapper(
                    [
                        {"params": ps[:2], "lr": 1e-3, "weight_decay": 1e-2, "use_orthograd": True},
                        {"params": ps[2:], "lr": 5e-4, "weight_decay": 0.0, "use_orthograd": False},
                    ],
                    use_orthograd=True,
                    use_cautious=True,
                    cautious_wd=True,
                    warmup_steps=4,
                )
            return FactoredCautiousAdamWFP32(
                [
                    {"params": ps[:2], "lr": 1e-3, "weight_decay": 1e-2},
                    {"params": ps[2:], "lr": 5e-4, "weight_decay": 0.0},
                ]
            )

        opt_cont = _make(ps_cont)
        opt_pre = _make(ps_res)

        # Warm up 3 steps before saving checkpoint to CPU (simulating run_stretch / relay resume)
        for _ in range(3):
            for pc, pr in zip(ps_cont, ps_res, strict=True):
                g = torch.randn_like(pc) * 0.05
                pc.grad = g.clone()
                pr.grad = g.clone()
            opt_cont.step()
            opt_pre.step()
        torch.cuda.synchronize()

        # Save model + optimizer state_dict and reload with map_location="cpu" (PyTorch leaves
        # 0-D scalar tensors on CPU unless load_state_dict re-homes them!)
        buf = io.BytesIO()
        torch.save({"params": [p.detach().cpu() for p in ps_res], "opt": opt_pre.state_dict()}, buf)
        buf.seek(0)
        ckpt = torch.load(buf, map_location="cpu", weights_only=False)

        ps_reloaded = [
            nn.Parameter(t.to(device="cuda", dtype=torch.float32)) for t in ckpt["params"]
        ]
        opt_resumed = _make(ps_reloaded)
        opt_resumed.load_state_dict(ckpt["opt"])

        # 1. Every state tensor (explicitly 0-D `step` & `lr_sum`) MUST be on CUDA!
        for p in ps_reloaded:
            st = opt_resumed.state[p]
            assert st["step"].is_cuda and st["step"].dtype == torch.float32
            if "lr_sum" in st:
                assert st["lr_sum"].is_cuda and st["lr_sum"].dtype == torch.float32

        # 2. Verify Triton path stays active after resume (and fallback path also never crashes)
        triton_calls = 0
        with monkeypatch.context() as mp:
            if kind == "COG":
                orig_cog = fot.fused_cautious_orthograd_step_triton

                def _spy_cog(*args: Any, _fn: Any = orig_cog, **kwargs: Any) -> None:
                    nonlocal triton_calls
                    triton_calls += 1
                    _fn(*args, **kwargs)

                mp.setattr(fot, "fused_cautious_orthograd_step_triton", _spy_cog)
            elif kind == "FCAW":
                orig_fcaw = fot.fused_factored_cautious_adamw_step_triton

                def _spy_fcaw(*args: Any, _fn: Any = orig_fcaw, **kwargs: Any) -> None:
                    nonlocal triton_calls
                    triton_calls += 1
                    _fn(*args, **kwargs)

                mp.setattr(fot, "fused_factored_cautious_adamw_step_triton", _spy_fcaw)
            else:
                mp.setattr(fot, "HAS_FUSED_OPT_TRITON", False)

            for k in range(5):
                for grp_c, grp_r in zip(
                    opt_cont.param_groups, opt_resumed.param_groups, strict=True
                ):
                    new_lr = float(grp_c["lr"]) * (1.0 + 0.05 * k)
                    grp_c["lr"] = new_lr
                    grp_r["lr"] = new_lr
                for pc, pr in zip(ps_cont, ps_reloaded, strict=True):
                    g = torch.randn_like(pc) * 0.05
                    pc.grad = g.clone()
                    pr.grad = g.clone()
                opt_cont.step()
                opt_resumed.step()

        torch.cuda.synchronize()
        if kind in ("COG", "FCAW"):
            assert triton_calls == 10, (
                f"{kind} dropped off Triton path after CPU ckpt resume: calls={triton_calls} != 10"
            )
        for pc, pr in zip(ps_cont, ps_reloaded, strict=True):
            torch.testing.assert_close(pr.detach(), pc.detach(), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(opt_resumed.state[pr]["step"], opt_cont.state[pc]["step"])

    # 3. Exact production PeriodicASAMController + CautiousOrthoGrad resume smoke (f1 crash repro)
    model = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 16)).to("cuda")
    opt_asam = CautiousOrthoGradOptimizerWrapper(model.parameters(), lr=1e-3, warmup_steps=2)
    ctrl = PeriodicASAMController(opt_asam, rho=0.05, period_k=2)
    x = torch.randn(16, 32, device="cuda", dtype=torch.float32)
    for _ in range(2):
        opt_asam.zero_grad(set_to_none=True)
        model(x).square().mean().backward()
        if ctrl.first_step():
            opt_asam.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
        ctrl.second_step()
    buf_a = io.BytesIO()
    torch.save(opt_asam.state_dict(), buf_a)
    buf_a.seek(0)
    opt_asam.load_state_dict(torch.load(buf_a, map_location="cpu", weights_only=False))
    # Also simulate raw manual CPU scalar assignment to test _ensure_param_state fallback defense!
    first_p = next(iter(model.parameters()))
    opt_asam.state[first_p]["step"] = opt_asam.state[first_p]["step"].cpu()
    opt_asam.state[first_p]["lr_sum"] = opt_asam.state[first_p]["lr_sum"].cpu()
    for _ in range(3):
        opt_asam.zero_grad(set_to_none=True)
        model(x).square().mean().backward()
        if ctrl.first_step():
            opt_asam.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
        ctrl.second_step()
    torch.cuda.synchronize()
    assert opt_asam.state[first_p]["step"].is_cuda
    assert float(opt_asam.state[first_p]["step"].item()) == 5.0

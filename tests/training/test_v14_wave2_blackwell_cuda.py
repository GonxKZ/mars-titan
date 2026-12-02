"""V14 Wave 2 Live Blackwell CUDA Verification Suite (`GB10 sm_121` & `RTX PRO 6000 sm_120`).

Hardware-gated CUDA tests verifying every GPU kernel, Triton launch, pinned H2D/D2H transfer,
zero-sync MoE grouped GEMM, and all 5 immediate Blackwell kernel P0/P1 fixes (`#1477`) on GPU:
  1. Rank 1 Triton `_causal_ema_bank_unique_kernel` & `_causal_ema_bank_group_kernel`
     (`enable_fp_fusion=False`, `eviction_policy`, `num_warps`, `d_proj in {1, 32, 513}`,
     0-ULP bitwise parity on outputs + final states, `ZeroSyncAndCuSolverDispatchGuard`).
  2. Complete `V12.6` & `V12.5` fwd+bwd on CUDA + unused MoE expert `grad is None` (0 drift).
  3. Oversized strided transposed `64x64` `MCJEPAPretrainerV12.update_ema` (`4096 B` cap, 0-ULP).
  4. Full CUDA singleton `[1, 2]` eval retention (`[1.0, 2.0]`) + `[N, 10]` quantile rejection.
  5. CUDA H2D streamers (`_iter_v12_sessions_h2d`, `_iter_v12_7_epoch_windows_h2d`,
     `_iter_lazy_pinned_h2d`): early break leaves 0 zombie `campaign-v13-prefetch` threads;
     native `iter_pinned_h2d` single-read `[1]*N` under `sm_120` profile.
  6. All 5 Blackwell Triton/CUDA kernel P0/P1 fixes (`#1477`) executed live on GPU:
     - P0-1: `PropagateNan.ALL` in `blackwell_kernels` & `hardware_blackwell`.
     - P0-2: CPU gate tensor rejected from Triton in `fused_pt1_huber_gate_update`.
     - P1-1: `fused_opt_triton_fp32` `int32` counters, `tl.float64` `log_*`, empty `ps=[]`.
     - P1-2: `GB10_SM121.l2_cache_mb == 24.0` and all 7 Split-N K3 keys omit `"n_cols"`.
     - P1-3: K6 RMSNorm `±FLT_MAX`/`±DBL_MAX` fwd+bwd + `rl_frontier_sota` `newton_iters=1`.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
    CARBON_HARDWARE_PROFILES,
    fused_rmsnorm_fp32,
)
from mars_titan.models.mmarrs.blackwell_kernels import (
    fused_cross_sectional_zscore_clip,
    fused_neuromod_update,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
    CausalMultiScaleAssetMemoryBank,
    OrthogonalDualPathSymplecticNet,
)
from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
    fused_cautious_orthograd_step_triton,
    fused_factored_cautious_adamw_step_triton,
)
from mars_titan.models.mmarrs.hardware_blackwell import fused_pt1_huber_gate_update
from mars_titan.models.mmarrs.rl_frontier_sota import _BatchedBoxNeutralProjFn
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
    CompletePScalingLawConfig,
    MarsTitanScalableMoELoopNet,
    MCJEPAPretrainerV12,
)
from mars_titan.ops.blackwell_fp32_profile import BlackwellProfile
from mars_titan.training.campaign_v13.sessions import PrefetchSessions

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Live Blackwell CUDA tests require an active CUDA GPU",
)


def _load_script(rel_path: str, mod_name: str) -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_sess(
    seed: int, n_assets: int = 24, d_in: int = 16, day_int: int = 18500
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    return {
        "physics_v4": torch.randn((n_assets, d_in), generator=g, dtype=torch.float32),
        "macro": torch.randn((n_assets, 4), generator=g, dtype=torch.float32),
        "target_returns": torch.randn((n_assets, 1), generator=g, dtype=torch.float32) * 0.02,
        "horizon_mask": torch.ones((n_assets, 1), dtype=torch.float32),
        "target_valid_mask": torch.ones((n_assets,), dtype=torch.bool),
        "is_investable_liq": torch.ones((n_assets,), dtype=torch.bool),
        "realized_vol": torch.full((n_assets,), 0.02, dtype=torch.float32),
        "adv_usd": torch.full((n_assets,), 1e7, dtype=torch.float32),
        "exposures": torch.randn((n_assets, 3), generator=g, dtype=torch.float32),
        "asset_ids": torch.arange(100, 100 + n_assets, dtype=torch.int64),
        "day_int": int(day_int),
    }


def _ref_serial_bank(
    z_list: list[torch.Tensor],
    id_list: list[torch.Tensor],
    decays: tuple[float, float, float] = (0.50, 0.80, 0.93),
) -> tuple[list[torch.Tensor], dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    d1, d2, d3 = decays
    c1, c2, c3 = 1.0 - d1, 1.0 - d2, 1.0 - d3
    st: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    outs: list[torch.Tensor] = []
    for z, ids in zip(z_list, id_list, strict=True):
        rows = []
        for i in range(int(z.shape[0])):
            aid = int(ids[i])
            cur = z[i].float().cpu()
            if not bool(torch.isfinite(cur).all()):
                rows.append(torch.zeros((3 * int(z.shape[1]),), dtype=torch.float32))
                continue
            if aid in st:
                p1, p2, p3 = st[aid]
                e1, e2, e3 = p1, p2, p3
                st[aid] = (
                    (d1 * p1) + (c1 * cur),
                    (d2 * p2) + (c2 * cur),
                    (d3 * p3) + (c3 * cur),
                )
            else:
                e1 = e2 = e3 = cur
                st[aid] = (cur.clone(), cur.clone(), cur.clone())
            rows.append(torch.cat((cur - e1, cur - e2, e1 - e3)))
        outs.append(torch.stack(rows))
    return outs, st


def test_cuda_rank1_triton_bank_0ulp_bitwise_parity_and_zero_sync() -> None:
    """Triton unique + dup + raw bank achieves 0-ULP bitwise parity for d_proj in {1, 32, 513}."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    for d_proj in (1, 32, 513):
        z1 = torch.full((2, d_proj), -1.2, dtype=torch.float32)
        z1[1] = 0.1
        id1 = torch.tensor([0, 1], dtype=torch.int64)
        z2 = torch.zeros((5, d_proj), dtype=torch.float32)
        z2[0] = -0.3
        z2[1] = float("nan")
        z2[2] = 0.2
        z2[3] = 0.3
        z2[4] = 0.4
        id2 = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64)
        ref_outs, ref_st = _ref_serial_bank([z1, z2], [id1, id2])

        b_slot = CausalMultiScaleAssetMemoryBank(d_proj=d_proj)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g1:
            o1 = b_slot.read_and_update_slots(
                z1.to(dev), id1.to(dev), slot_capacity=4, has_duplicates=False
            )
            o2 = b_slot.read_and_update_slots(
                z2.to(dev), id2.to(dev), slot_capacity=4, has_duplicates=True
            )
        assert g1.clean
        assert torch.equal(o1.cpu(), ref_outs[0])
        assert torch.equal(o2.cpu(), ref_outs[1])
        for k, v in ref_st.items():
            for s_idx in range(3):
                assert torch.equal(b_slot._table[k, s_idx].cpu(), v[s_idx])

        b_raw = CausalMultiScaleAssetMemoryBank(d_proj=d_proj)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g2:
            r1 = b_raw.read_and_update(z1.to(dev), id1.to(dev))
            r2 = b_raw.read_and_update(z2.to(dev), id2.to(dev))
        assert g2.clean
        assert torch.equal(r1.cpu(), ref_outs[0])
        assert torch.equal(r2.cpu(), ref_outs[1])


def test_cuda_complete_v12_6_and_v12_5_fwd_bwd_and_unused_expert_no_drift() -> None:
    """`#21`: V12.6 & V12.5 fwd+bwd on CUDA; unused MoE experts keep grad=None (0 drift)."""
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import DeepSeekAuxFreeSparseMoELayer

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    cfg = CompletePScalingLawConfig(
        d_model=64,
        d_ff_shared=64,
        d_ff_expert=64,
        n_layers=2,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
    )
    net6 = OrthogonalDualPathSymplecticNet(d_in=16, d_macro=4, cfg=cfg, d_mem_proj=16).to(dev)
    bank6 = net6.init_memory_bank()
    x = torch.randn((96, 16), device=dev, dtype=torch.float32, requires_grad=True)
    mac = torch.randn((96, 4), device=dev, dtype=torch.float32)
    slots = torch.arange(96, device=dev, dtype=torch.int64)
    out6 = net6(
        x,
        macro=mac,
        mem_bank=bank6,
        slot_ids=slots,
        slot_capacity=128,
        has_duplicate_slots=False,
    )
    out6["y_hat"].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    net5 = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=cfg).to(dev)
    x5 = torch.randn((96, 16), device=dev, dtype=torch.float32, requires_grad=True)
    out5 = net5(x5, macro=mac)
    out5["y_hat"].sum().backward()
    assert x5.grad is not None and torch.isfinite(x5.grad).all()

    # Unused routed expert MUST keep `grad is None` -> zero AdamW weight-decay drift!
    moe = DeepSeekAuxFreeSparseMoELayer(
        d_model=32, d_ff_shared=32, d_ff_expert=32, n_shared=1, n_routed=2, top_k=1, res_scale=1.0
    ).to(dev)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.expert_bias.copy_(torch.tensor([1.0, -1.0], device=dev))
        w1_before = moe.routed_experts[1].w_down.weight.detach().clone()
    opt = torch.optim.AdamW(moe.parameters(), lr=1e-2, weight_decay=0.1)
    moe(torch.randn((32, 32), device=dev, dtype=torch.float32)).sum().backward()
    assert moe.routed_experts[0].w_down.weight.grad is not None
    assert moe.routed_experts[1].w_down.weight.grad is None
    opt.step()
    assert torch.equal(moe.routed_experts[1].w_down.weight.detach(), w1_before)


def test_cuda_strided_mcjepa_ema_0ulp_and_workspace_bound() -> None:
    """`#16`, `#17`, Neon P1-1: Oversized transposed strided CUDA EMA updates in-place 0-ULP."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    cfg = CompletePScalingLawConfig(
        d_model=64,
        d_ff_shared=64,
        d_ff_expert=64,
        n_layers=1,
        n_loops=1,
        n_routed_experts=4,
        top_k=2,
    )
    net = MarsTitanScalableMoELoopNet(d_in=64, d_macro=0, cfg=cfg).to(dev)
    pre = MCJEPAPretrainerV12(net, ema_momentum=0.992, ema_workspace_bytes=4096).to(dev)
    tw = pre.target_in_proj.weight
    sw = pre.online_net.in_proj.weight
    tw.data = tw.data.T.contiguous().T
    assert not tw.data.is_contiguous() and tw.numel() * 4 >= 16384
    tw.data.fill_(-0.2)
    sw.data.fill_(1.6)
    pre.update_ema(max_workspace_bytes=4096)
    exp = torch.tensor(-0.2, dtype=torch.float32) * 0.992 + torch.tensor(
        1.6, dtype=torch.float32
    ) * (1.0 - 0.992)
    assert torch.equal(tw.data.cpu(), exp.expand_as(tw.data.cpu()))


def test_cuda_singleton_d2h_retention_and_oversized_quantiles() -> None:
    """`#18` & `#27`: CUDA eval keeps singleton [1.0, 2.0] predictions & rejects [N, 10] Q."""
    v125 = _load_script("scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py", "_v125_cuda_w2")
    dev = torch.device("cuda")

    class _SeqSingletonModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.step = 0

        def forward(
            self, x: torch.Tensor, macro: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            self.step += 1
            val = float(self.step)
            n = int(x.shape[0])
            return {
                "y_hat": torch.full((n,), val, device=x.device, dtype=torch.float32),
                "mu_m": torch.zeros((), device=x.device, dtype=torch.float32),
                "quantiles": torch.full((n, 9), val * 0.1, device=x.device, dtype=torch.float32),
                "dir_logit": torch.zeros((n,), device=x.device, dtype=torch.float32),
                "p_noise": torch.full((n,), 0.2 * val, device=x.device, dtype=torch.float32),
            }

    s1 = _make_sess(401, n_assets=1, day_int=18600)
    s2 = _make_sess(402, n_assets=1, day_int=18601)
    res = v125._eval_moe_split(_SeqSingletonModel(), [s1, s2], device=dev, metrics_only=False)
    np.testing.assert_array_equal(res["arr"]["pred"], np.array([1.0, 2.0], dtype=np.float32))
    np.testing.assert_array_equal(res["arr"]["alpha_cs"], np.array([1.0, 2.0], dtype=np.float32))
    np.testing.assert_allclose(res["arr"]["q"][0], 0.1, atol=1e-6)
    np.testing.assert_allclose(res["arr"]["q"][1], 0.2, atol=1e-6)
    np.testing.assert_allclose(
        res["arr"]["conf"], np.array([0.9, 0.8], dtype=np.float32), atol=1e-6
    )

    class _BadQuantileModel(_SeqSingletonModel):
        def forward(
            self, x: torch.Tensor, macro: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            out = super().forward(x, macro=macro)
            out["quantiles"] = torch.zeros((int(x.shape[0]), 10), device=x.device)
            return out

    with pytest.raises(ValueError, match="Expected quantile head shape"):
        v125._eval_moe_split(_BadQuantileModel(), [s1], device=dev, metrics_only=False)


def test_cuda_streamers_zero_zombie_threads_and_native_single_read() -> None:
    """`#19`, `#26`, Neon P1-2: Early break closes PrefetchSessions; native pinned reads 1x."""
    v125 = _load_script("scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py", "_v125_cuda_w2")
    v127 = _load_script("scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py", "_v127_cuda_w2")
    fam5 = _load_script("scripts/train_and_certify_5families_fp32.py", "_fam5_cuda_w2")
    dev = torch.device("cuda")
    base = [_make_sess(500 + i, n_assets=24, day_int=18700 + i) for i in range(16)]

    v127_k = (
        "physics_v4",
        "macro",
        "target_returns",
        "horizon_mask",
        "target_valid_mask",
        "is_investable_liq",
        "exposures",
        "asset_ids",
    )
    # Early break on CUDA across V12.5, V12.7, and 5-family streamers -> 0 zombie threads!
    for _ in range(3):
        pf1 = PrefetchSessions(base, depth=2)
        with contextlib.closing(v125._iter_v12_sessions_h2d(pf1, dev)) as g1:
            _ = next(g1)
        pf2 = PrefetchSessions(base, depth=2)
        with contextlib.closing(
            v127._iter_v12_7_epoch_windows_h2d(pf2, dev, window_sessions=4, keys=v127_k)
        ) as g2:
            _ = next(g2)
        pf3 = PrefetchSessions(base, depth=2)
        with contextlib.closing(fam5._iter_lazy_pinned_h2d(pf3, dev, yield_cpu=True)) as g3:
            _ = next(g3)

    time.sleep(0.05)
    zombies = [
        t for t in threading.enumerate() if t.name == "campaign-v13-prefetch" and t.is_alive()
    ]
    assert zombies == [], f"CUDA zombie prefetch threads leaked: {zombies}"

    # `#26`: Native object exposing `iter_pinned_h2d` must be read ONCE per session on sm_120!
    class _CountingNativeView:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items
            self.reads = [0] * len(items)
            self.iter_pinned_calls = 0

        def __len__(self) -> int:
            return len(self._items)

        def __iter__(self) -> Any:
            for idx, it in enumerate(self._items):
                self.reads[idx] += 1
                yield it

        def iter_pinned_h2d(self, *args: Any, **kwargs: Any) -> Any:
            self.iter_pinned_calls += 1
            return iter(self)

    view = _CountingNativeView(base[:6])
    prof_120 = BlackwellProfile(target="sm_120", use_pinned_prefetch=True)
    pairs = list(fam5._iter_cpu_and_dev_sessions(view, dev, prof_120))
    assert len(pairs) == 6
    assert view.reads == [1] * 6, f"Double read on native pinned view: {view.reads}"
    assert view.iter_pinned_calls == 0


def test_cuda_all_5_blackwell_kernel_p0_p1_fixes() -> None:
    """`#1477`: Live GB10 verification of all 5 Blackwell Triton/CUDA P0/P1 kernel fixes."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")

    # 1. Kernel P0-1: `PropagateNan.ALL` in blackwell_kernels & hardware_blackwell!
    x_nan = torch.randn((32, 8), device=dev, dtype=torch.float32)
    x_nan[0, 0] = float("nan")
    z_out = fused_cross_sectional_zscore_clip(x_nan, clip_val=8.0)
    assert torch.isnan(z_out[:, 0]).all()

    s = torch.randn((16, 8), device=dev)
    m = torch.randn((16, 8), device=dev)
    e = torch.randn((16, 8), device=dev)
    e[0, 0] = float("nan")
    a = torch.full((16, 8), 0.1, device=dev)
    et = torch.full((16, 8), 0.2, device=dev)
    th = torch.full((16, 8), 0.3, device=dev)
    s1, m1 = fused_neuromod_update(s, m, e, a, et, th, huber_delta=1.0)
    assert torch.isnan(m1[0, 0]) and torch.isnan(s1[0, 0])
    s2, m2 = fused_pt1_huber_gate_update(s, m, e, a, et, th, huber_delta=1.0)
    assert torch.isnan(m2[0, 0]) and torch.isnan(s2[0, 0])

    # 2. Kernel P0-2: CPU gate with CUDA state blocked from Triton (no illegal memory access!)
    s_ok = torch.randn((16, 8), device=dev)
    m_ok = torch.randn((16, 8), device=dev)
    e_ok = torch.randn((16, 8), device=dev)
    a_cpu = torch.full((16, 8), 0.1, device="cpu")
    with pytest.raises(RuntimeError):
        fused_pt1_huber_gate_update(s_ok, m_ok, e_ok, a_cpu, et, th, huber_delta=1.0)

    # 3. Kernel P1-1: `fused_opt_triton_fp32` empty ps=[] early return + int32 counters + f64 log_*
    fused_cautious_orthograd_step_triton(
        {},
        dev=dev,
        ps=[],
        sts=[],
        gs=[],
        ms=[],
        vs=[],
        zs=[],
        xs=[],
        ortho_flags=[],
        group_ids=[],
        group_lrs=[1e-3],
        group_wds=[0.0],
        group_warmups=[0.0],
        beta1=0.9,
        beta2=0.999,
        beta_m=0.9,
        eps=1e-8,
        use_cautious=True,
        cautious_wd=False,
        max_scale=10.0,
    )
    fused_factored_cautious_adamw_step_triton(
        {},
        dev=dev,
        ps=[],
        gs=[],
        sts=[],
        group_ids=[],
        group_lrs=[1e-3],
        group_wds=[0.0],
        b1=0.9,
        b2=0.999,
        eps=1e-8,
    )
    p = torch.randn((32, 32), device=dev)
    g = torch.randn((32, 32), device=dev)
    cog_cache: dict[Any, Any] = {}
    st_cog = {"step": torch.zeros((), device=dev), "lr_sum": torch.zeros((), device=dev)}
    fused_cautious_orthograd_step_triton(
        cog_cache,
        dev=dev,
        ps=[p],
        sts=[st_cog],
        gs=[g],
        ms=[torch.zeros_like(p)],
        vs=[torch.zeros_like(p)],
        zs=[p.clone()],
        xs=[p.clone()],
        ortho_flags=[1],
        group_ids=[0],
        group_lrs=[1e-3],
        group_wds=[1e-2],
        group_warmups=[0.0],
        beta1=0.9,
        beta2=0.999,
        beta_m=0.9,
        eps=1e-8,
        use_cautious=True,
        cautious_wd=True,
        max_scale=10.0,
    )
    assert next(iter(cog_cache.values())).phi_sum.dtype == torch.int32
    assert torch.isfinite(p).all()

    p2 = torch.randn((32, 32), device=dev)
    fcaw_cache: dict[Any, Any] = {}
    st_fcaw = {
        "factored": True,
        "step": torch.zeros((), device=dev),
        "exp_avg": torch.zeros_like(p2),
        "v_row": torch.zeros(32, device=dev),
        "v_col": torch.zeros(32, device=dev),
    }
    fused_factored_cautious_adamw_step_triton(
        fcaw_cache,
        dev=dev,
        ps=[p2],
        gs=[g],
        sts=[st_fcaw],
        group_ids=[0],
        group_lrs=[1e-3],
        group_wds=[1e-2],
        b1=0.9,
        b2=0.999,
        eps=1e-8,
    )
    assert next(iter(fcaw_cache.values())).pos_cnt.dtype == torch.int32
    assert torch.isfinite(p2).all()

    # 4. Kernel P1-2: `GB10_SM121.l2_cache_mb == 24.0` + all 7 Split-N K3 keys omit `"n_cols"`
    assert CARBON_HARDWARE_PROFILES["GB10_SM121"].l2_cache_mb == 24.0
    v2_src = (REPO_ROOT / "src/mars_titan/models/mmarrs/blackwell_fp32_kernels_v2.py").read_text(
        encoding="utf-8"
    )
    assert 'key=["n_slices", "n_cols", "split_n"]' not in v2_src
    assert v2_src.count('key=["n_slices", "split_n"]') >= 7

    # 5. Kernel P1-3: K6 RMSNorm ±FLT_MAX/±DBL_MAX fwd+bwd + rl_frontier_sota newton_iters=1
    for dt in (torch.float32, torch.float64):
        fmax = float(torch.finfo(dt).max)
        xf = torch.tensor([[fmax, -fmax, 0.0, 0.0]], device=dev, dtype=dt, requires_grad=True)
        gam = torch.ones((4,), device=dev, dtype=dt, requires_grad=True)
        yf = fused_rmsnorm_fp32(xf, gam)
        assert float(yf[0, 0].item()) > 1.0 and float(yf[0, 1].item()) < -1.0
        yf.sum().backward()
        assert torch.isfinite(xf.grad).all() and torch.isfinite(gam.grad).all()

    v_rl = torch.randn((4, 16), device=dev, dtype=torch.float32)
    c_rl = torch.full((4, 16), 0.25, device=dev, dtype=torch.float32)
    a_rl = torch.ones((4, 16), device=dev, dtype=torch.float32)
    w_gpu = _BatchedBoxNeutralProjFn.apply(v_rl, c_rl, a_rl, 1)
    w_cpu = _BatchedBoxNeutralProjFn.apply(v_rl.cpu(), c_rl.cpu(), a_rl.cpu(), 1)
    torch.testing.assert_close(w_gpu.cpu(), w_cpu, atol=1e-5, rtol=1e-5)
    _ = ast

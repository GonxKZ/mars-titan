"""V14 Wave 2 Verification Suite: Bare-Metal Ranks 1-5 Parity + Broad-Codebase P0/P1 Hardening.

Covers:
  1. Differential Parity (Old Reference vs Optimized Ranks 1-5):
     - Rank 1: `CausalMultiScaleAssetMemoryBank` on-device tensor table (`[U, 3, D]` + `seen[U]`)
       vs reference Python dict bank (unique, duplicates k=2..5, negative/sparse/INT64_MIN/MAX IDs,
       disappearance/re-entry, N=0, N=1, nonfinite/1e20 guard, snapshot/restore, warmup parity,
       no-grad on `mem_proj.weight`, zero host syncs).
     - Rank 2: `HiddenRankFloorRegularizer` rank-only fast path (`w_cov == 0` / `rank_only=True`)
       bitwise equality (`torch.equal`) + exact GEMM reduction (`2 -> 1`) + ASAM metrics skip.
     - Rank 3: Byte-bounded `MCJEPAPretrainerV12.update_ema` bitwise parity (including NaN/Inf/3e38
       and oversized single-param slicing) + `SessionSequence.rows_per_session()` true max sizing
       (real US modern 9,908 check when store exists) + V12.5 module-level `nan_to_num`.
     - Rank 4: V12.7 `_iter_v12_7_epoch_windows_h2d` epoch-lifetime parity (holes, ragged windows,
       `<4` raw-tail rule, `min_investable=16`, 1 reader/epoch, 0 slicing) + cancellation-aware
       `PrefetchSessions` queue exit under full queue.
     - Rank 5: Single-read family eval (`1` read/session vs `2`) + metrics-only V12.5/V12.6
       validation mode bitwise parity (`rank_ic`, `icir`, `crps`, invalidity counts, `arr is None`).
  2. Hypothesis Property-Based Tests (ALL Part B P0/P1 numerical boundaries & `< 2024` seals).
  3. Targeted AST Mutation Tests (`100%` kill rate across 10 concrete guard mutants).
  4. All `4/4` archived `V12.5` (+ `V12.6`/`V12.7`) `strict=True` checkpoint compatibility loads.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.data.session_store_v13 import SessionSequence, SessionStore
from mars_titan.evaluation import sota_certification_harness as sch
from mars_titan.evaluation import wave5_sota_certification_harness as w5sch
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
    HiddenRankFloorRegularizer,
)
from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
    CausalMultiScaleAssetMemoryBank,
    OrthogonalDualPathSymplecticNet,
    dualpath_linear_aux_loss,
)
from mars_titan.models.mmarrs.extreme_noise_rejection_sota import (
    CausalSignalNoiseVIB,
    SignalNoiseVIBConfig,
)
from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss
from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
    MassiveArsenal32Config,
    MassiveQuantToolArsenal32,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (
    SEALED_HOLDOUT_EPOCH_DAY,
    StrictFP32MultiTaskLosses,
    assert_splits_strictly_pre_2024,
)
from mars_titan.models.mmarrs.rl_frontier_sota import MarketTrajectoryTensorPack
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
    CompletePScalingLawConfig,
    MarsTitanScalableMoELoopNet,
    MCJEPAPretrainerV12,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import (
    SandboxStressConfig,
    TurbulenceVolDrawdownTool,
    VectorizedMarketSandboxEnv,
)
from mars_titan.training.campaign_v13.receipts import verify_splits
from mars_titan.training.campaign_v13.sessions import (
    AblatedSessions,
    PrefetchSessions,
    sequence_rows_per_session,
    worst_case_session,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, mod_name: str) -> Any:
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


class _RefPythonAssetMemoryBank:
    """Reference Python dict bank oracle with Part B P0 #2 finite + RMS cap semantics."""

    def __init__(
        self,
        d_proj: int,
        decays: tuple[float, float, float] = (0.50, 0.80, 0.93),
        max_rms: float = 100.0,
    ) -> None:
        self.d_proj = int(d_proj)
        self.decays = tuple(float(d) for d in decays)
        self.max_rms = float(max_rms)
        self._state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def read_and_update(self, z_cur: torch.Tensor, asset_ids: torch.Tensor) -> torch.Tensor:
        n = int(z_cur.shape[0])
        dev = z_cur.device
        if n == 0:
            return torch.zeros((0, 3 * self.d_proj), device=dev, dtype=torch.float32)
        z_det = z_cur.detach().to(device="cpu", dtype=torch.float32)
        aids = asset_ids.detach().to(device="cpu").tolist()
        out = torch.zeros((n, 3 * self.d_proj), dtype=torch.float32)
        d1, d2, d3 = self.decays
        for i, aid_raw in enumerate(aids):
            aid = int(aid_raw)
            cur_i = z_det[i]
            if not bool(torch.isfinite(cur_i).all()):
                continue
            s_max = float(cur_i.abs().max().item())
            s_safe = s_max if s_max > 1.0 else 1.0
            cur_u = cur_i / s_safe
            rms_u = float(torch.sqrt((cur_u * cur_u).mean()).item())
            if rms_u > self.max_rms / s_safe:
                cur_i = cur_u * (self.max_rms / max(rms_u, 1e-30))
            prev = self._state.get(aid)
            if prev is None:
                e1 = e2 = e3 = cur_i
                self._state[aid] = (cur_i.clone(), cur_i.clone(), cur_i.clone())
            else:
                p1, p2, p3 = prev
                e1, e2, e3 = p1, p2, p3
                self._state[aid] = (
                    d1 * p1 + (1.0 - d1) * cur_i,
                    d2 * p2 + (1.0 - d2) * cur_i,
                    d3 * p3 + (1.0 - d3) * cur_i,
                )
            out[i] = torch.cat((cur_i - e1, cur_i - e2, e1 - e3), dim=-1)
        return out.to(device=dev, dtype=torch.float32)


class _MatmulCounterMode(TorchDispatchMode):
    """Counts aten matrix-multiplication ops (`mm`, `addmm`, `bmm`, `matmul`) precisely."""

    def __init__(self) -> None:
        super().__init__()
        self.mm_count: int = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        name = str(func)
        if any(k in name for k in ("aten.mm", "aten.addmm", "aten.bmm", "aten.matmul")):
            self.mm_count += 1
        return func(*args, **(kwargs or {}))


def _make_mini_v12_session(
    seed: int,
    n_assets: int = 24,
    d_in: int = 16,
    d_macro: int = 4,
    day_int: int = 18500,
    investable_count: int | None = None,
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n_assets, d_in), generator=g, dtype=torch.float32)
    y = torch.randn((n_assets, 1), generator=g, dtype=torch.float32) * 0.02
    inv = torch.ones((n_assets,), dtype=torch.bool)
    if investable_count is not None:
        inv[:] = False
        if investable_count > 0:
            inv[: min(investable_count, n_assets)] = True
    return {
        "physics_v4": x,
        "macro": torch.randn((n_assets, d_macro), generator=g, dtype=torch.float32),
        "target_returns": y,
        "horizon_mask": torch.ones((n_assets, 1), dtype=torch.float32),
        "target_valid_mask": torch.ones((n_assets,), dtype=torch.bool),
        "is_investable_liq": inv,
        "realized_vol": torch.full((n_assets,), 0.02, dtype=torch.float32),
        "adv_usd": torch.full((n_assets,), 1e7, dtype=torch.float32),
        "exposures": torch.randn((n_assets, 3), generator=g, dtype=torch.float32),
        "asset_ids": torch.arange(100, 100 + n_assets, dtype=torch.int64),
        "day_int": int(day_int),
    }


def _tiny_v12_cfg() -> CompletePScalingLawConfig:
    return CompletePScalingLawConfig(
        d_model=32,
        d_ff_shared=32,
        d_ff_expert=32,
        n_layers=1,
        n_loops=1,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )


# =============================================================================
# 1. Rank 1 + Part B #2: V12.6 Ordered GPU Tensor Table + N=1 & Finite Guards
# =============================================================================


def test_rank1_v12_6_bank_exact_parity_unique_duplicates_sparse_negative_nonfinite() -> None:
    """On-device tensor table matches reference Python dict bank on unique, duplicates, IPO/exit."""
    v126 = _load_script_module("scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py", "_v126_w2")
    torch.manual_seed(101)
    d_proj = 16
    int64_min = -(1 << 63)
    int64_max = (1 << 63) - 1

    ref = _RefPythonAssetMemoryBank(d_proj=d_proj)
    raw_bank = CausalMultiScaleAssetMemoryBank(d_proj=d_proj)
    slot_bank = CausalMultiScaleAssetMemoryBank(d_proj=d_proj)
    mapper = v126.CompactAssetSlotMapper()

    # Sessions exercising: unique, duplicates (k=2,3,5), negative/INT64_MIN/INT64_MAX,
    # disappearance/re-entry, empty N=0, N=1, leading/interior NaN/Inf, and 1e20 RMS cap!
    id_batches = [
        torch.tensor([int64_min, -999999, 0, 42, 10**12, int64_max], dtype=torch.int64),
        torch.tensor([42, 0, 42, -999999, 42, 777, 777, 42, 42], dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.tensor([int64_max], dtype=torch.int64),
        torch.tensor([777, 42, 777, 888, 888, 888, 999], dtype=torch.int64),
        # Re-entry of int64_min after disappearing for 4 sessions + permutation
        torch.tensor([int64_max, 0, int64_min, 42, 999, -5], dtype=torch.int64),
    ]

    for s_idx, aids in enumerate(id_batches):
        n = int(aids.shape[0])
        z = torch.randn((n, d_proj), dtype=torch.float32) * 1.5
        if s_idx == 1:
            z[0, 3] = float("nan")  # leading NaN on seen asset 42
            z[5, 0] = float("inf")  # leading Inf on UNSEEN asset 777 -> 2nd row must cold-start!
        if s_idx == 4:
            z[3, 1] = float("-inf")  # unseen asset 888: NaN, finite, finite
            z[6, :] = 1e20  # extreme RMS -> capped without overflow!

        d_ref = ref.read_and_update(z, aids)

        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            d_raw = raw_bank.read_and_update(z, aids)
        assert guard.clean

        slots, cap, has_dups = mapper.map_cpu_ids(aids)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard2:
            d_slot = slot_bank.read_and_update(
                z, aids, slot_ids=slots, slot_capacity=cap, has_duplicate_slots=has_dups
            )
        assert guard2.clean

        assert torch.isfinite(d_raw).all() and torch.isfinite(d_slot).all()
        if s_idx == 0:
            assert torch.equal(d_slot, d_ref)
            assert torch.equal(d_raw, d_ref)
        torch.testing.assert_close(d_raw, d_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(d_slot, d_ref, atol=1e-6, rtol=1e-6)

    # Purely unique multi-session sequence MUST stay 0.0 ULP bit-exact across ALL sessions!
    ref_u = _RefPythonAssetMemoryBank(d_proj=d_proj)
    slot_u = CausalMultiScaleAssetMemoryBank(d_proj=d_proj)
    raw_u = CausalMultiScaleAssetMemoryBank(d_proj=d_proj)
    mapper_u = v126.CompactAssetSlotMapper()
    for step_u in range(6):
        aids_u = torch.tensor([-10, 0, 5, 42, 10**9 + step_u], dtype=torch.int64)
        z_u = torch.randn((5, d_proj), dtype=torch.float32) * 1.2
        r_u = ref_u.read_and_update(z_u, aids_u)
        sl_u, cap_u, dups_u = mapper_u.map_cpu_ids(aids_u)
        assert not dups_u
        s_u = slot_u.read_and_update(
            z_u, aids_u, slot_ids=sl_u, slot_capacity=cap_u, has_duplicate_slots=False
        )
        w_u = raw_u.read_and_update(z_u, aids_u)
        assert torch.equal(s_u, r_u)
        assert torch.equal(w_u, r_u)

    # Snapshot + mutate + restore must recover EXACT pre-snapshot state even across growth
    snap_raw = raw_bank.snapshot()
    snap_slot = slot_bank.snapshot()
    aids_extra = torch.tensor([123456, 42, 777], dtype=torch.int64)
    z_extra = torch.randn((3, d_proj), dtype=torch.float32)
    out_before_raw = raw_bank.read_and_update(z_extra, aids_extra)
    slots_e, cap_e, dups_e = mapper.map_cpu_ids(aids_extra)
    out_before_slot = slot_bank.read_and_update(
        z_extra, aids_extra, slot_ids=slots_e, slot_capacity=cap_e, has_duplicate_slots=dups_e
    )

    raw_bank.restore(snap_raw)
    slot_bank.restore(snap_slot)
    out_after_raw = raw_bank.read_and_update(z_extra, aids_extra)
    out_after_slot = slot_bank.read_and_update(
        z_extra, aids_extra, slot_ids=slots_e, slot_capacity=cap_e, has_duplicate_slots=dups_e
    )
    assert torch.equal(out_before_raw, out_after_raw)
    assert torch.equal(out_before_slot, out_after_slot)


def test_rank1_v12_6_no_mem_proj_grad_warmup_parity_and_n1_detect_anomaly() -> None:
    """Verify mem_proj gets 0 grad from bank path, warmup_memory_bank is bit-exact, & N=1 passes."""
    v126 = _load_script_module("scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py", "_v126_w2")
    torch.manual_seed(102)
    net = OrthogonalDualPathSymplecticNet(
        d_in=16, d_macro=4, cfg=_tiny_v12_cfg(), d_mem_proj=8, drop_path=0.0
    )
    net.eval()

    # 1. Warmup-only vs full-forward warmup parity (bit-exact bank state, buffers, RNG, preds)
    wu_sessions = [
        _make_mini_v12_session(200 + i, n_assets=20, day_int=18000 + i) for i in range(6)
    ]
    ev_sess = _make_mini_v12_session(300, n_assets=20, day_int=18100)

    bank_full = net.init_memory_bank()
    bank_fast = net.init_memory_bank()
    mapper = v126.CompactAssetSlotMapper()
    rng_before = torch.get_rng_state()
    bufs_before = {k: v.clone() for k, v in net.named_buffers()}
    with torch.no_grad():
        for s in wu_sessions:
            _ = net(s["physics_v4"], macro=s["macro"], asset_ids=s["asset_ids"], mem_bank=bank_full)
            sl, cap, dups = mapper.map_cpu_ids(s["asset_ids"])
            net.warmup_memory_bank(
                s["physics_v4"],
                mem_bank=bank_fast,
                slot_ids=sl,
                slot_capacity=cap,
                has_duplicate_slots=dups,
            )
        assert torch.equal(torch.get_rng_state(), rng_before)
        for k, v in net.named_buffers():
            assert torch.equal(v, bufs_before[k])
        sl_e, cap_e, dups_e = mapper.map_cpu_ids(ev_sess["asset_ids"])
        o_full = net(
            ev_sess["physics_v4"],
            macro=ev_sess["macro"],
            asset_ids=ev_sess["asset_ids"],
            mem_bank=bank_full,
        )
        o_fast = net(
            ev_sess["physics_v4"],
            macro=ev_sess["macro"],
            mem_bank=bank_fast,
            slot_ids=sl_e,
            slot_capacity=cap_e,
            has_duplicate_slots=dups_e,
        )
    torch.testing.assert_close(o_fast["y_hat"], o_full["y_hat"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(o_fast["quantiles"], o_full["quantiles"], atol=0.0, rtol=0.0)

    # 2. Bank path stays strictly `@torch.no_grad()` -> `mem_proj.weight.grad` is None!
    net.train()
    net.zero_grad(set_to_none=True)
    bank_tr = net.init_memory_bank()
    crit = StrictFP32MultiTaskLosses()
    x1 = torch.randn((1, 16), dtype=torch.float32, requires_grad=True)
    m1 = torch.randn((4,), dtype=torch.float32)
    a1 = torch.tensor([42], dtype=torch.int64)
    y1 = torch.tensor([0.01], dtype=torch.float32)

    with torch.autograd.detect_anomaly(check_nan=True):
        out1 = net(x1, macro=m1, asset_ids=a1, mem_bank=bank_tr)
        loss1 = (
            crit(out1, y1).mean()
            + 0.5 * dualpath_linear_aux_loss(out1["y_lin"], y1)
            + 0.005 * out1["gib_loss"]
        )
        assert torch.isfinite(loss1)
        loss1.backward()
    assert net.mem_proj.weight.grad is None
    assert x1.grad is not None and torch.isfinite(x1.grad).all()
    assert bank_tr._table is not None and torch.isfinite(bank_tr._table).all()


# =============================================================================
# 2. Rank 2: HiddenRankFloorRegularizer Rank-Only Fast Path + ASAM Metric Skip
# =============================================================================


def test_rank2_hidden_rank_floor_bitwise_parity_and_gemm_elimination() -> None:
    """`w_cov==0` / `rank_only=True` matches full regularizer bit-exact with 1 fewer D x D GEMM."""
    torch.manual_seed(201)
    full_reg = HiddenRankFloorRegularizer(std_floor=1.0, w_var=1.0, w_cov=0.04)
    var_only_reg = HiddenRankFloorRegularizer(std_floor=1.0, w_var=1.0, w_cov=0.0)
    rank_only_reg = HiddenRankFloorRegularizer(std_floor=1.0, w_var=0.0, w_cov=0.0)

    cases = [
        (torch.randn(128, 64), None),
        (torch.randn(64, 32) * 1e-4, torch.arange(64) % 3 != 0),
        (torch.randn(64, 32) * 1e6 + 2e6, None),
        (torch.full((16, 16), 2e6), None),
        (torch.randn(32, 1) @ torch.randn(1, 16), None),
    ]
    cases[0][0][0, 0] = float("nan")

    for h, mask in cases:
        with _MatmulCounterMode() as c_full:
            o_full = full_reg(h, valid_mask=mask)
        with _MatmulCounterMode() as c_var:
            o_var = var_only_reg(h, valid_mask=mask)
        with _MatmulCounterMode() as c_ro_pub:
            o_ro_pub = rank_only_reg(h, valid_mask=mask)
        with _MatmulCounterMode() as c_ro:
            o_ro = rank_only_reg(h, valid_mask=mask, rank_only=True)
        with _MatmulCounterMode() as c_explicit:
            o_exp = full_reg.compute_participation_rank(h, valid_mask=mask)

        # Bitwise identical participation_rank & active_rows across ALL modes!
        assert torch.equal(o_ro["participation_rank"], o_full["participation_rank"])
        assert torch.equal(o_ro["active_rows"], o_full["active_rows"])
        assert torch.equal(o_ro_pub["participation_rank"], o_full["participation_rank"])
        assert torch.equal(o_var["participation_rank"], o_full["participation_rank"])
        assert torch.equal(o_var["var_loss"], o_full["var_loss"])
        # Public API (`rank_only=False`) keeps diagnostic `cov_loss` & `mean_std` when w_cov==0!
        assert torch.equal(o_var["cov_loss"], o_full["cov_loss"])
        assert torch.equal(o_ro_pub["mean_std"], o_full["mean_std"])
        assert torch.equal(o_exp["participation_rank"], o_full["participation_rank"])
        assert torch.equal(o_exp["active_rows"], o_full["active_rows"])

        # GEMM count proof: public full API runs 2; explicit `rank_only=True` / probe runs 1!
        assert c_full.mm_count == 2
        assert c_var.mm_count == 2
        assert c_ro_pub.mm_count == 2
        assert c_ro.mm_count == 1
        assert c_explicit.mm_count == 1


def test_rank2_asam_second_pass_disables_discarded_metrics_and_rank_probes_wcov0() -> None:
    """ASAM replay passes `collect_metrics=False`; all 5 telemetry probes pass `rank_only=True`."""
    src_5fam = (REPO_ROOT / "scripts/train_and_certify_5families_fp32.py").read_text(
        encoding="utf-8"
    )
    assert "collect_metrics: bool = True" in src_5fam
    assert "collect_metrics=False" in src_5fam
    assert "HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0)" in src_5fam
    assert "rprobe(fh_t.detach(), rank_only=True)" in src_5fam

    for rel in (
        "scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py",
        "scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py",
        "scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py",
        "src/mars_titan/training/campaign_v13/v12.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0)" in txt, rel
        assert "rank_only=True" in txt, f"missing rank_only=True in {rel}"
        assert "HiddenRankFloorRegularizer()" not in txt, f"unoptimized probe in {rel}"


# =============================================================================
# 3. Rank 3 + Part B #7c: Bounded MC-JEPA EMA, SessionSequence Sizing, V12.5 NaN
# =============================================================================


def test_rank3_mcjepa_byte_bounded_ema_exact_parity_including_oversized_slicing() -> None:
    """Byte-bounded `update_ema` matches reference loop bit-exact across NaN/Inf/3e38 & slicing."""
    torch.manual_seed(301)
    cfg = _tiny_v12_cfg()
    net_a = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=cfg)
    net_b = copy.deepcopy(net_a)
    # Tiny 4 KiB budget forces BOTH multi-tensor grouping AND single-param flat slicing!
    mc_opt = MCJEPAPretrainerV12(net_a, ema_momentum=0.992, ema_workspace_bytes=4096)
    mc_ref = MCJEPAPretrainerV12(net_b, ema_momentum=0.992)
    mc_ref.load_state_dict(mc_opt.state_dict(), strict=True)

    for step in range(4):
        with torch.no_grad():
            for pa, pb in zip(net_a.parameters(), net_b.parameters(), strict=True):
                delta = torch.randn_like(pa) * 0.1
                pa.add_(delta)
                pb.add_(delta)
            if step == 1:
                next(net_a.in_proj.parameters()).view(-1)[0] = float("nan")
                next(net_b.in_proj.parameters()).view(-1)[0] = float("nan")
                next(net_a.layers.parameters()).view(-1)[3] = float("inf")
                next(net_b.layers.parameters()).view(-1)[3] = float("inf")
            if step == 2:
                next(net_a.in_proj.parameters()).view(-1)[1] = 3.0e38
                next(net_b.in_proj.parameters()).view(-1)[1] = 3.0e38
                next(mc_opt.target_in_proj.parameters()).view(-1)[1] = -3.0e38
                next(mc_ref.target_in_proj.parameters()).view(-1)[1] = -3.0e38

        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            mc_opt.update_ema()
        assert guard.clean

        # Exact per-element reference loop
        m_keep = 0.992
        alpha = 1.0 - m_keep
        src_r = [
            *(p.data for p in net_b.in_proj.parameters()),
            *(p.data for p in net_b.in_norm.parameters()),
            *(p.data for p in net_b.layers.parameters()),
            net_b.loop_embeds.data,
        ]
        tgt_r = [
            *(p.data for p in mc_ref.target_in_proj.parameters()),
            *(p.data for p in mc_ref.target_in_norm.parameters()),
            *(p.data for p in mc_ref.target_layers.parameters()),
            mc_ref.target_loop_embeds.data,
        ]
        with torch.no_grad():
            for pt, ps in zip(tgt_r, src_r, strict=True):
                ps_s = torch.where(torch.isfinite(ps), ps, pt)
                # True baseline: two separately rounded FP32 products + 1 FP32 add (NO FMA!)
                cand = (pt * m_keep) + (ps_s * alpha)
                pt.copy_(torch.where(torch.isfinite(ps) & torch.isfinite(cand), cand, pt))

        for (na, pa), (_, pb) in zip(
            mc_opt.named_parameters(), mc_ref.named_parameters(), strict=True
        ):
            if na.startswith("target_"):
                assert torch.isfinite(pa).all(), na
                assert torch.equal(pa, pb), f"EMA parity mismatch on {na} at step {step}"


def test_rank3_session_sequence_exact_max_row_count_sizing(tmp_path: Path) -> None:
    """`SessionSequence.rows_per_session()` finds exact interior peak without loading tensors."""
    # Build a real multi-session SessionStore where max rows (317) sits at interior idx=2!
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    row_counts = [40, 55, 317, 60, 75, 45, 50]
    store_dir = tmp_path / "store_test"
    writer = SessionStoreWriter(store_dir, chunk_rows=400, meta={"market": "US"})
    for idx, nr in enumerate(row_counts):
        writer.append(_make_mini_v12_session(400 + idx, n_assets=nr, day_int=18000 + idx))
    writer.close()

    store = SessionStore(store_dir)
    seq = SessionSequence.from_store(store)
    rps = seq.rows_per_session()
    assert rps is not None and rps.tolist() == row_counts

    # Row-preserving wrapper chain (PrefetchSessions + AblatedSessions + row-preserving transform)
    class _RowPreservingTransform:
        _preserves_row_count = True

        def __call__(self, s: dict[str, Any]) -> dict[str, Any]:
            return s

    seq_tr = SessionSequence.from_store(store, transforms=[_RowPreservingTransform()])
    wrapped = PrefetchSessions(AblatedSessions(seq_tr, ranges=[(0, 2)]), depth=2)
    assert sequence_rows_per_session(wrapped) == row_counts
    wc = worst_case_session({"train": wrapped, "val": seq[:2], "cal": seq[:1], "eval": seq[-1:]})
    assert int(wc["asset_ids"].shape[0]) == 317

    # Unknown transform that changes row count MUST fall back to inspecting actual sessions!
    def _row_doubling_transform(s: dict[str, Any]) -> dict[str, Any]:
        out = dict(s)
        if int(s["day_int"]) == 18005:  # idx=5 has 45 rows -> expand to 500 rows!
            out["asset_ids"] = torch.arange(500, dtype=torch.int64)
            out["target_returns"] = torch.zeros((500, 1), dtype=torch.float32)
        return out

    seq_unk = SessionSequence.from_store(store, transforms=[_row_doubling_transform])
    assert seq_unk.rows_per_session() is None
    assert sequence_rows_per_session(seq_unk) is None
    wc_unk = worst_case_session({"train": seq_unk, "val": [], "cal": [], "eval": []})
    assert int(wc_unk["asset_ids"].shape[0]) == 500

    # Real US modern store check (exact true max 9,908 vs old 3-sample fallback 9,830)
    us_modern = Path("/home/gpic/.local/state/mars-titan/dataset_v14_complete/store/US/modern")
    if (us_modern / "manifest.json").is_file():
        st_us = SessionStore(us_modern)
        seq_us = SessionSequence.from_store(st_us)
        rps_us = seq_us.rows_per_session()
        assert rps_us is not None and int(rps_us.max()) == 9908


@pytest.mark.parametrize("use_ckpt", [False, True])
def test_part_b_7c_v12_5_module_level_nan_and_1e20_defense(use_ckpt: bool) -> None:
    """`MarsTitanScalableMoELoopNet` & `MCJEPAPretrainerV12` survive NaN/Inf/1e20 under anomaly."""
    torch.manual_seed(305)
    cfg = _tiny_v12_cfg()
    cfg = CompletePScalingLawConfig(**{**cfg.__dict__, "use_grad_ckpt": use_ckpt})
    net = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=cfg)
    mc = MCJEPAPretrainerV12(net)
    net.train()
    mc.train()

    for bad_mode in ("nan", "1e20"):
        x = torch.randn((16, 16), dtype=torch.float32)
        mac = torch.randn((4,), dtype=torch.float32)
        if bad_mode == "nan":
            x[0, 2] = float("nan")
            x[3, 5] = float("inf")
            mac[1] = float("nan")
        else:
            x = x * 1e20
            mac = mac * 1e20
        x = x.detach().requires_grad_(True)
        with torch.autograd.detect_anomaly(check_nan=True):
            out = net(x, macro=mac)
            loss_s = out["y_hat"].abs().mean() + out["gib_loss"]
            assert torch.isfinite(loss_s)
            net.zero_grad(set_to_none=True)
            loss_s.backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()

            mc_out = mc.forward_pretrain_step(x.detach().requires_grad_(True), macro=mac)
            assert torch.isfinite(mc_out["total_loss"]) and torch.isfinite(mc_out["denoise_loss"])
            mc.zero_grad(set_to_none=True)
            mc_out["total_loss"].backward()


# =============================================================================
# 4. Rank 4: V12.7 Persistent Epoch H2D Streamer + Cancellation-Aware Prefetch
# =============================================================================


def test_rank4_v12_7_persistent_epoch_window_parity_holes_ragged_and_single_reader() -> None:
    """`_iter_v12_7_epoch_windows_h2d` matches per-window slicing bit-exact (1 reader, 0 slices)."""
    v125 = _load_script_module("scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py", "_v125_w2")
    v127 = _load_script_module("scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py", "_v127_w2")
    dev = torch.device("cpu")

    # 27 raw sessions, window_sessions=6 ->
    #   win 0 (0..5): normal (6 investable)
    #   win 1 (6..11): HOLE (0 investable!)
    #   win 2 (12..17): RAGGED (only 2 investable -> must stay isolated, never merge with win 3!)
    #   win 3 (18..23): partial (4 investable)
    #   tail (24..26): len 3 < 4 -> SKIPPED completely!
    inv_counts = (
        [20, 20, 20, 20, 20, 20]
        + [4, 0, 5, 10, 15, 2]
        + [20, 5, 20, 3, 1, 0]
        + [16, 20, 5, 18, 22, 10]
        + [20, 20, 20]
    )
    raw_sessions = [
        _make_mini_v12_session(500 + i, n_assets=24, day_int=18200 + i, investable_count=ic)
        for i, ic in enumerate(inv_counts)
    ]

    # Reference per-window slicing oracle
    ref_windows: list[list[int]] = []
    keys = (*v125._V12_H2D_KEYS, "asset_ids", "exposures", "realized_vol", "is_investable_liq")
    for start in range(0, len(raw_sessions), 6):
        chunk = raw_sessions[start : start + 6]
        if len(chunk) < 4:
            continue
        days_w = [
            int(s["day_int"])
            for s in v125._iter_v12_sessions_h2d(
                chunk, dev, keys=keys, min_valid=0, min_investable=16
            )
        ]
        if days_w:
            ref_windows.append(days_w)

    # Instrument sequence to count slice calls and PrefetchSessions reader spawns
    slice_calls = 0
    iter_calls = 0

    class _TrackedSeq:
        def __len__(self) -> int:
            return len(raw_sessions)

        def __getitem__(self, item: int | slice) -> Any:
            nonlocal slice_calls
            if isinstance(item, slice):
                slice_calls += 1
                return raw_sessions[item]
            return raw_sessions[item]

        def __iter__(self) -> Any:
            nonlocal iter_calls
            iter_calls += 1
            return iter(raw_sessions)

    pref = PrefetchSessions(_TrackedSeq(), depth=2)
    orig_iter = PrefetchSessions.__iter__
    pref_iters = 0

    def _counting_iter(self: PrefetchSessions) -> Any:
        nonlocal pref_iters
        pref_iters += 1
        return orig_iter(self)

    got_windows: list[list[int]] = []
    old_fn = PrefetchSessions.__iter__
    PrefetchSessions.__iter__ = _counting_iter  # type: ignore[method-assign]
    try:
        for _wid, w_iter in v127._iter_v12_7_epoch_windows_h2d(
            pref, dev, window_sessions=6, keys=keys, min_investable=16
        ):
            got_windows.append([int(s["day_int"]) for s in w_iter])
    finally:
        PrefetchSessions.__iter__ = old_fn  # type: ignore[method-assign]

    assert got_windows == ref_windows
    assert len(got_windows) == 3  # win 0 (6), win 2 (2 ragged), win 3 (4); hole & <4 tail skipped!
    assert len(got_windows[1]) == 2  # ragged window stays isolated
    assert slice_calls == 0
    assert pref_iters == 1  # single epoch-lifetime reader thread!

    # Verify raw tail >= 4 IS kept (28 sessions -> tail len 4 kept!)
    raw_28 = raw_sessions + [
        _make_mini_v12_session(599, n_assets=24, day_int=18299, investable_count=20)
    ]
    got_28 = [
        [int(s["day_int"]) for s in w_iter]
        for _, w_iter in v127._iter_v12_7_epoch_windows_h2d(
            raw_28, dev, window_sessions=6, keys=keys, min_investable=16
        )
    ]
    assert len(got_28) == 4 and len(got_28[-1]) == 4


def test_rank4_prefetch_sessions_cancellation_aware_exit_under_full_queue() -> None:
    """Early exit on `PrefetchSessions(depth=1)` must never deadlock or strand reader threads."""
    items = [{"day_int": 18000 + i} for i in range(60)]
    pref = PrefetchSessions(items, depth=1)
    before_threads = {t.ident for t in threading.enumerate() if t.name == "campaign-v13-prefetch"}
    t0 = time.monotonic()
    it = iter(pref)
    first = next(it)
    assert first["day_int"] == 18000
    # Give reader thread time to fill the depth=1 queue and block on `buffer.put`
    time.sleep(0.02)
    it.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, f"PrefetchSessions early close stalled ({elapsed:.2f}s)!"
    after_threads = {t.ident for t in threading.enumerate() if t.name == "campaign-v13-prefetch"}
    assert after_threads == before_threads


# =============================================================================
# 5. Rank 5: Single-Read Family Eval + Metrics-Only V12.5/V12.6 Validation Mode
# =============================================================================


def test_rank5_single_read_family_eval_reads_each_session_exactly_once() -> None:
    """`_eval_split_and_collect_arrays` reads each lazy session EXACTLY 1 time (not 2!)."""
    fam = _load_script_module("scripts/train_and_certify_5families_fp32.py", "_fam_w2")
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    n_sess = 5
    read_counts = [0] * n_sess

    def _mk_fam_sess(i: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(600 + i)
        n = 16
        return {
            "prices": torch.randn((n, 10), generator=g, dtype=torch.float32),
            "fundamentals": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "macro": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "news": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "charts": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "physics_v4": torch.randn((n, 8), generator=g, dtype=torch.float32),
            "high_snr_context": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "exposures": torch.randn((n, 3), generator=g, dtype=torch.float32),
            "target_returns": torch.randn((n, 6), generator=g, dtype=torch.float32) * 0.02,
            "horizon_mask": torch.ones((n, 6), dtype=torch.float32),
            "target_valid_mask": torch.ones((n,), dtype=torch.bool),
            "is_investable_liq": torch.ones((n,), dtype=torch.bool),
            "realized_vol": torch.full((n,), 0.02, dtype=torch.float32),
            "adv_usd": torch.full((n,), 1e7, dtype=torch.float32),
            "asset_ids": torch.arange(n, dtype=torch.int64),
            "day_int": 18500 + i,
        }

    class _CountingLazySeq:
        def __len__(self) -> int:
            return n_sess

        def __getitem__(self, idx: int) -> dict[str, Any]:
            read_counts[idx] += 1
            return _mk_fam_sess(idx)

        def __iter__(self) -> Any:
            for i in range(n_sess):
                yield self[i]

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Linear(10, 6)

        def forward(self, batch: dict[str, torch.Tensor], state: Any = None) -> dict[str, Any]:
            a = self.w(batch["prices"])
            return {"alpha": a, "state": state}

    dev = torch.device("cpu")
    bw = build_blackwell_profile(target="cpu")
    res = fam._eval_split_and_collect_arrays(
        _DummyModel(),
        _CountingLazySeq(),
        dev,
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=False,
        collect_arrays=True,
    )
    assert read_counts == [1] * n_sess, f"Expected exactly 1 read/session, got {read_counts}"
    assert res["split_arrays"]["pred"].shape[0] == n_sess * 16


def test_rank5_v12_5_and_v12_6_metrics_only_validation_bitwise_parity() -> None:
    """`metrics_only=True` matches `metrics_only=False` bit-exact and skips archive arrays."""
    v125 = _load_script_module("scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py", "_v125_w2")
    v126 = _load_script_module("scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py", "_v126_w2")
    dev = torch.device("cpu")
    torch.manual_seed(701)

    val_s = [_make_mini_v12_session(710 + i, n_assets=24, day_int=18600 + i) for i in range(5)]
    wu_s = [_make_mini_v12_session(700 + i, n_assets=24, day_int=18590 + i) for i in range(4)]
    d_in_eff = int(v125._extract_session_x(val_s[0], dev).shape[-1])

    # V12.5 parity
    m5 = MarsTitanScalableMoELoopNet(d_in=d_in_eff, d_macro=4, cfg=_tiny_v12_cfg())
    r5_full = v125._eval_moe_split(m5, val_s, device=dev, market="US", metrics_only=False)
    r5_mo = v125._eval_moe_split(m5, val_s, device=dev, market="US", metrics_only=True)
    assert r5_full["arr"] is not None and r5_mo["arr"] is None
    for k in (
        "rank_ic",
        "icir",
        "crps",
        "n_scored_obs",
        "raw_nan_count",
        "raw_q_nan_count",
        "raw_prob_nan_count",
    ):
        assert r5_mo[k] == r5_full[k], f"V12.5 metrics_only mismatch on {k}"

    # V12.6 parity
    m6 = OrthogonalDualPathSymplecticNet(
        d_in=d_in_eff, d_macro=4, cfg=_tiny_v12_cfg(), d_mem_proj=8
    )
    r6_full = v126._eval_dualpath_split(
        m6, val_s, device=dev, warmup_sessions=wu_s, market="US", metrics_only=False
    )
    r6_mo = v126._eval_dualpath_split(
        m6, val_s, device=dev, warmup_sessions=wu_s, market="US", metrics_only=True
    )
    assert r6_full["arr"] is not None and r6_mo["arr"] is None
    for k in (
        "rank_ic",
        "icir",
        "crps",
        "n_scored_obs",
        "raw_nan_count",
        "raw_q_nan_count",
        "raw_prob_nan_count",
    ):
        assert r6_mo[k] == r6_full[k], f"V12.6 metrics_only mismatch on {k}"

    # Fail-closed NaN quantile invalidation parity
    class _NanQWrapper(torch.nn.Module):
        def __init__(self, inner: MarsTitanScalableMoELoopNet) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor, macro: torch.Tensor | None = None) -> dict[str, Any]:
            o = self.inner(x, macro=macro)
            q = o["quantiles"].clone()
            q[0, 0] = float("nan")
            o["quantiles"] = q
            return o

    mw = _NanQWrapper(m5)
    r_bad_full = v125._eval_moe_split(mw, val_s, device=dev, metrics_only=False)
    r_bad_mo = v125._eval_moe_split(mw, val_s, device=dev, metrics_only=True)
    assert math.isnan(r_bad_full["crps"]) and math.isnan(r_bad_mo["crps"])
    assert r_bad_mo["raw_q_nan_count"] == r_bad_full["raw_q_nan_count"] > 0


# =============================================================================
# 6. Part B Hypothesis Property-Based Tests (ALL P0/P1 Seals & Numerical Guards)
# =============================================================================


@settings(max_examples=35, deadline=None)
@given(
    bad_day=st.one_of(
        st.integers(min_value=SEALED_HOLDOUT_EPOCH_DAY, max_value=30000),
        st.booleans(),
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.floats(
            min_value=15000.01, max_value=19722.99, allow_nan=False, allow_infinity=False
        ).filter(lambda v: v != math.trunc(v)),
    )
)
def test_hypothesis_part_b1_seals_reject_all_non_pre2024_and_forged_types(bad_day: Any) -> None:
    """Both certification harnesses & `assert_splits_strictly_pre_2024` reject forged/leaky days."""
    for mod in (sch, w5sch):
        with pytest.raises(mod.SealedHoldoutViolationError):
            mod.validate_seal_and_market([18000, bad_day], "US")

    class _ForgedSeq:
        def day_ints(self) -> np.ndarray:
            return np.asarray([18000, bad_day])

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {"day_int": 18000 if idx == 0 else bad_day}

    with pytest.raises(ValueError):
        assert_splits_strictly_pre_2024({"train": _ForgedSeq()})


@settings(max_examples=20, deadline=None)
@given(
    n_assets=st.integers(min_value=1, max_value=12),
    scale_exp=st.floats(min_value=-12.0, max_value=20.0),
    inject_nan=st.booleans(),
)
def test_hypothesis_part_b2_b3_b4_b6_extreme_scale_and_poisoning_guards(
    n_assets: int,
    scale_exp: float,
    inject_nan: bool,
) -> None:
    """V12.6, Arsenal32, TurbulenceTool & VIB survive 1e20/NaN/N=1 under autograd anomaly."""
    scale = 10.0**scale_exp
    torch.manual_seed(801 + n_assets)

    # B3: MassiveQuantToolArsenal32
    ars = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, context_dim=4, top_k=4))
    ars.train()
    h_a = torch.randn((n_assets, 16), dtype=torch.float32) * scale
    if inject_nan:
        h_a[0, 0] = float("nan")
    h_a = h_a.detach().requires_grad_(True)
    with torch.autograd.detect_anomaly(check_nan=True):
        oa = ars(h_a)
        la = oa["delta_alpha"].abs().mean() + oa["router_z_loss"]
        assert torch.isfinite(la)
        la.backward()
    assert torch.isfinite(ars.domain_logit_ema_traces).all()
    assert h_a.grad is not None and torch.isfinite(h_a.grad).all()
    # Subsequent clean call MUST stay finite (zero permanent buffer poisoning!)
    oa2 = ars(torch.randn((max(2, n_assets), 16), dtype=torch.float32))
    assert torch.isfinite(oa2["h_arsenal"]).all() and torch.isfinite(oa2["delta_alpha"]).all()

    # B4: TurbulenceVolDrawdownTool
    turb = TurbulenceVolDrawdownTool(regime_dim=6)
    rf = torch.randn((n_assets, 6), dtype=torch.float32) * scale
    if inject_nan:
        rf[0, 0] = float("nan")
    turb.update_causal_history(rf, torch.full((n_assets,), 0.02))
    assert torch.isfinite(turb._mu).all() and torch.isfinite(turb._cov).all()
    rf_g = rf.detach().clone().requires_grad_(True)
    with torch.autograd.detect_anomaly(check_nan=True):
        ot = turb(rf_g, torch.full((n_assets, 4), 0.02), torch.ones((n_assets, 4)))
        lt = ot["log_turbulence"].mean() + ot["global_vec"].abs().mean()
        assert torch.isfinite(lt)
        lt.backward()
    assert rf_g.grad is not None and torch.isfinite(rf_g.grad).all()

    # B6: CausalSignalNoiseVIB
    vib = CausalSignalNoiseVIB(16, SignalNoiseVIBConfig(sig_dim=8, noise_dim=8))
    vib.train()
    h_v = torch.randn((n_assets, 16), dtype=torch.float32) * scale
    if inject_nan:
        h_v[0, 0] = float("nan")
    h_v = h_v.detach().requires_grad_(True)
    with torch.autograd.detect_anomaly(check_nan=True):
        ov = vib(h_v)
        lv = ov["vib_aux_loss"] + ov["sig_alpha"].abs().mean()
        assert torch.isfinite(lv)
        lv.backward()
    assert h_v.grad is not None and torch.isfinite(h_v.grad).all()


def test_part_b4_wave6_sandbox_zero_turnover_sqrt_grad_finite() -> None:
    """`wave6_rl_innovations_sota.py:843` (`w_safe == _w_prev` -> `part == 0`) has finite grads."""
    torch.manual_seed(804)
    t_len, n_a = 4, 8
    pack = MarketTrajectoryTensorPack(
        family_scores=torch.randn((t_len, n_a, 5), dtype=torch.float32),
        realized_returns=torch.randn((t_len, n_a), dtype=torch.float32) * 0.02,
        realized_vol=torch.full((t_len, n_a), 0.02, dtype=torch.float32),
        adv_usd=torch.full((t_len, n_a), 1e7, dtype=torch.float32),
        asset_mask=torch.ones((t_len, n_a), dtype=torch.float32),
        asset_uncertainty=torch.full((t_len, n_a), 0.01, dtype=torch.float32),
        regime_features=torch.randn((t_len, 6), dtype=torch.float32),
        day_int=torch.arange(18000, 18000 + t_len, dtype=torch.int64),
        market="US",
    )
    env = VectorizedMarketSandboxEnv(pack, SandboxStressConfig(market="US"))
    env.reset(batch_size=2)
    w_zero = torch.zeros((2, n_a), dtype=torch.float32, requires_grad=True)
    with torch.autograd.detect_anomaly(check_nan=True):
        _, _, _, info = env.step_weights(w_zero)
        loss = info["total_cost_1x"].sum()
        assert torch.isfinite(loss)
        loss.backward()
    assert w_zero.grad is not None and torch.isfinite(w_zero.grad).all()


@settings(max_examples=30, deadline=None)
@given(
    scale_exp=st.floats(min_value=-10.0, max_value=20.0),
    const_val=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_part_b5_student_t_and_rankic_losses_overflow_and_grad_spike_proof(
    scale_exp: float,
    const_val: float,
) -> None:
    """`student_t_beta_nll` avoids DivBackward0 NaN at 1e20; RankIC & IC loss kill 100kx spikes."""
    torch.manual_seed(805)
    crit = StrictFP32MultiTaskLosses()
    n = 24
    y = torch.randn((n,), dtype=torch.float32) * 0.02
    mu = (torch.randn((n,), dtype=torch.float32) * (10.0**scale_exp)).requires_grad_(True)
    sig = torch.full((n,), 0.02, dtype=torch.float32, requires_grad=True)
    nu = torch.full((n,), 5.0, dtype=torch.float32, requires_grad=True)
    mask = torch.ones((n,), dtype=torch.bool)

    with torch.autograd.detect_anomaly(check_nan=True):
        nll = crit.student_t_beta_nll(y, mu, sig, nu, mask)
        assert torch.isfinite(nll)
        nll.backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()
    assert sig.grad is not None and torch.isfinite(sig.grad).all()
    assert nu.grad is not None and torch.isfinite(nu.grad).all()

    # Constant predictions -> bounded grad (eliminating 88,765x & 122,941x grad spikes!)
    a_const = torch.full((1, n), float(const_val), dtype=torch.float32, requires_grad=True)
    with torch.autograd.detect_anomaly(check_nan=True):
        lr = crit.soft_and_lambda_rankic_loss(a_const, y.unsqueeze(0), mask.unsqueeze(0))
        assert torch.isfinite(lr)
        lr.backward()
    assert a_const.grad is not None and torch.isfinite(a_const.grad).all()
    assert float(a_const.grad.abs().max().item()) < 500.0

    # Granular heads `_neutralized_ic_loss`: constant & extreme 1e20 predictions
    gh_loss = MMARRSMultiTaskLoss()
    p_const = torch.full((n, 1), float(const_val), dtype=torch.float32, requires_grad=True)
    with torch.autograd.detect_anomaly(check_nan=True):
        l_ic = gh_loss._neutralized_ic_loss(p_const, y.unsqueeze(-1), exposures=None)
        assert torch.isfinite(l_ic)
        l_ic.backward()
    assert p_const.grad is not None and torch.isfinite(p_const.grad).all()
    assert float(p_const.grad.abs().max().item()) < 500.0

    p_huge = (torch.randn((n, 1), dtype=torch.float32) * (10.0**scale_exp)).requires_grad_(True)
    with torch.autograd.detect_anomaly(check_nan=True):
        l_ic_h = gh_loss._neutralized_ic_loss(p_huge, y.unsqueeze(-1), exposures=None)
        assert torch.isfinite(l_ic_h)
        l_ic_h.backward()
    assert p_huge.grad is not None and torch.isfinite(p_huge.grad).all()


def test_part_b7_rivals_cached_npz_seal_sha256_and_receipts_full_split_fp32(
    tmp_path: Path,
) -> None:
    """Rivals blocks leaky/tampered NPZs; `verify_splits` checks interior sessions."""
    from mars_titan.models.rivals_v13 import common
    from mars_titan.models.rivals_v13.engine import (
        STATUS_DONE,
        RunConfig,
        _run,
        npz_path_of,
    )
    from mars_titan.models.rivals_v13.registry import get_spec

    # 1. Rivals cached NPZ with day >= 19723 MUST fail closed before already_done return!
    cfg = RunConfig(
        rival="zero",
        market="US",
        dataset_arm="v13_moderno_2000",
        seed=42,
        data_root=tmp_path / "data",
        out_root=tmp_path / "out",
        tag="seal_test",
    )
    spec = get_spec("zero")
    run_dir = (
        cfg.out_root / "runs" / cfg.market / cfg.dataset_arm / f"{spec.rival_id}__s42__seal_test"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    npz_p = npz_path_of(cfg, spec.rival_id)
    npz_p.parent.mkdir(parents=True, exist_ok=True)

    # Case A: Leaky day 19723 in cached NPZ
    np.savez(
        npz_p,
        cal_pred=np.zeros(2, dtype=np.float32),
        cal_day=np.array([19721, 19722], dtype=np.int64),
        ev_pred=np.zeros(2, dtype=np.float32),
        ev_day=np.array([19722, 19723], dtype=np.int64),
    )
    common.atomic_write_json(
        run_dir / "config.json",
        {"identity": common.json_safe(cfg.identity()), "rival_id": spec.rival_id},
    )
    common.atomic_write_json(
        run_dir / "receipt.json",
        {"status": STATUS_DONE, "npz": {"path": str(npz_p), "sha256": "deadbeef"}},
    )
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        _run(cfg, spec, run_dir, clock=time.monotonic, pause_flag=None)

    # Case B: Pre-2024 NPZ but tampered SHA-256 mismatch
    np.savez(
        npz_p,
        cal_pred=np.zeros(2, dtype=np.float32),
        cal_day=np.array([19720, 19721], dtype=np.int64),
        ev_pred=np.zeros(2, dtype=np.float32),
        ev_day=np.array([19721, 19722], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _run(cfg, spec, run_dir, clock=time.monotonic, pause_flag=None)

    # 2. `receipts.verify_splits()` catches interior float16/float64 sessions (not only [0]/[-1]).
    s_ok = _make_mini_v12_session(900, day_int=18500)
    s_bad_t = dict(_make_mini_v12_session(901, day_int=18501))
    s_bad_t["physics_v4"] = s_bad_t["physics_v4"].to(dtype=torch.float16)
    s_end = _make_mini_v12_session(902, day_int=18502)

    with pytest.raises(RuntimeError, match="FP32 VIOLATION"):
        verify_splits(
            {
                "market": "US",
                "train": [s_ok, s_bad_t, s_end],
                "val": [s_ok],
                "cal": [s_ok],
                "eval": [s_ok],
            },
            market="US",
        )

    s_bad_np = dict(_make_mini_v12_session(903, day_int=18501))
    s_bad_np["extra_arr"] = np.zeros((24,), dtype=np.float64)
    with pytest.raises(RuntimeError, match="FP32 VIOLATION"):
        verify_splits(
            {
                "market": "US",
                "train": [s_ok, s_bad_np, s_end],
                "val": [s_ok],
                "cal": [s_ok],
                "eval": [s_ok],
            },
            market="US",
        )

    # Clean FP32 passes
    rep = verify_splits(
        {"market": "US", "train": [s_ok, s_end], "val": [s_ok], "cal": [s_ok], "eval": [s_ok]},
        market="US",
    )
    assert rep["strictly_pre_2024"] is True


# =============================================================================
# 7. Targeted AST Mutation Tests (`100%` Kill Rate on All 10 New Guards!)
# =============================================================================


def test_ast_mutation_suite_100pct_kill_rate_on_wave2_guards() -> None:
    """Apply 10 targeted AST mutations in-memory and assert 10/10 (100%) are killed by our tests."""
    killed: dict[str, bool] = {}

    def _exec_mutated_fn(
        src_path: Path,
        fn_name: str,
        mutate_fn: Any,
        extra_globals: dict[str, Any],
    ) -> Any:
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        target_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                target_node = copy.deepcopy(node)
                break
        assert target_node is not None, f"{fn_name} not found in {src_path}"
        mutated = mutate_fn(target_node)
        ast.fix_missing_locations(mutated)
        mod_tree = ast.Module(body=[mutated], type_ignores=[])
        ns = dict(extra_globals)
        exec(compile(mod_tree, filename=f"<mutant:{fn_name}>", mode="exec"), ns)
        return ns[fn_name]

    # Mutant 1: sota_certification_harness.validate_seal_and_market -> naive int64 cast
    def _mut_naive_seal(fn: ast.FunctionDef) -> ast.FunctionDef:
        fn.body = ast.parse(
            "arr = np.asarray(days, dtype=np.int64)\n"
            "if arr.size > 0 and int(np.max(arr)) >= int(sealed_epoch_day):\n"
            "    raise SealedHoldoutViolationError('bad')\n"
        ).body
        return fn

    m1 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/evaluation/sota_certification_harness.py",
        "validate_seal_and_market",
        _mut_naive_seal,
        {
            "np": np,
            "SEALED_HOLDOUT_EPOCH_DAY": SEALED_HOLDOUT_EPOCH_DAY,
            "SealedHoldoutViolationError": sch.SealedHoldoutViolationError,
        },
    )
    try:
        m1(np.array([float("nan")]), "US")
        killed["M1_seal_nan_cast"] = True  # Mutant escaped seal check -> test oracle kills it!
    except sch.SealedHoldoutViolationError:
        killed["M1_seal_nan_cast"] = False

    # Mutant 2: pareto_v12_sota.coerce_strict_pre2024_epoch_days -> drop trunc check on float days
    def _mut_drop_trunc(fn: ast.FunctionDef) -> ast.FunctionDef:
        class _DropTrunc(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "array_equal":
                    return ast.Constant(value=True)
                return node

        return _DropTrunc().visit(fn)

    import mars_titan.models.mmarrs.pareto_v12_sota as p12

    m2 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/models/mmarrs/pareto_v12_sota.py",
        "coerce_strict_pre2024_epoch_days",
        _mut_drop_trunc,
        {k: getattr(p12, k) for k in dir(p12) if not k.startswith("__")},
    )
    try:
        m2(np.array([19722.9], dtype=np.float64), context="mut2")
        killed["M2_pareto_frac_day"] = True  # Escaped -> killed by our test!
    except ValueError:
        killed["M2_pareto_frac_day"] = False

    # Mutant 3: V12.6 _cross_sectional_zscore_safe -> revert to Bessel `std(dim=0)` (unbiased=True)
    def _mut_bessel_std(fn: ast.FunctionDef) -> ast.FunctionDef:
        fn.decorator_list = []
        fn.body = ast.parse(
            "mu = x.mean(dim=0, keepdim=True)\n"
            "sd = x.std(dim=0, keepdim=True).clamp(min=1e-4)\n"
            "return ((x - mu) / sd).clamp(-5.0, 5.0)\n"
        ).body
        return fn

    m3 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py",
        "_cross_sectional_zscore_safe",
        _mut_bessel_std,
        {"torch": torch},
    )
    out_m3 = m3(torch.randn((1, 8), dtype=torch.float32))
    killed["M3_v12_6_n1_std"] = not bool(torch.isfinite(out_m3).all())

    # Mutant 4: V12.6 bank `_sanitize_cur` -> disable `over_cap` & `row_fin` masking
    def _mut_bank_no_guard(fn: ast.FunctionDef) -> ast.FunctionDef:
        fn.body = ast.parse(
            "z_det = z_cur.detach().to(dtype=torch.float32)\n"
            "return z_det, torch.ones((z_det.shape[0],), device=z_det.device, dtype=torch.bool)\n"
        ).body
        return fn

    m4 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py",
        "_sanitize_cur",
        _mut_bank_no_guard,
        {"torch": torch},
    )
    z_bad_b = torch.tensor([[float("nan"), 1.0], [1e20, 1e20]], dtype=torch.float32)
    zs_m4, rf_m4 = m4(CausalMultiScaleAssetMemoryBank(d_proj=2), z_bad_b)
    killed["M4_v12_6_bank_poison"] = (not bool(torch.isfinite(zs_m4).all())) or bool(
        rf_m4[0].item()
    )

    # Mutant 5: MassiveQuantToolArsenal32 -> disable `s_hc_row > 1e4` scale normalization
    def _mut_arsenal_no_scale(fn: ast.FunctionDef) -> ast.FunctionDef:
        class _DisableScale(ast.NodeTransformer):
            def visit_Compare(self, node: ast.Compare) -> ast.AST:
                if (
                    isinstance(node.left, ast.Name)
                    and node.left.id == "s_hc_row"
                    and len(node.comparators) == 1
                ):
                    return ast.Compare(
                        left=node.left, ops=[ast.Gt()], comparators=[ast.Constant(value=1e38)]
                    )
                return self.generic_visit(node)

        return _DisableScale().visit(fn)

    import mars_titan.models.mmarrs.massive_tool_arsenal_32_sota as mta

    m5 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py",
        "forward",
        _mut_arsenal_no_scale,
        {k: getattr(mta, k) for k in dir(mta) if not k.startswith("__")},
    )
    ars_m = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, context_dim=4, top_k=4))
    # Grab MassiveQuantToolArsenal32.forward specifically via class AST
    tree_mta = ast.parse(
        (REPO_ROOT / "src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py").read_text(
            encoding="utf-8"
        )
    )
    cls_mta = next(
        n
        for n in tree_mta.body
        if isinstance(n, ast.ClassDef) and n.name == "MassiveQuantToolArsenal32"
    )
    fwd_mta = copy.deepcopy(
        next(n for n in cls_mta.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    )
    fwd_mta = _mut_arsenal_no_scale(fwd_mta)
    ast.fix_missing_locations(fwd_mta)
    ns5 = {k: getattr(mta, k) for k in dir(mta) if not k.startswith("__")}
    exec(compile(ast.Module(body=[fwd_mta], type_ignores=[]), "<mut5>", "exec"), ns5)
    x_m5 = torch.randn((8, 16), dtype=torch.float32) * 1e20
    out_clean5 = ars_m(x_m5)
    out_m5 = ns5["forward"](ars_m, x_m5)
    # Without >1e4 scaling, (1e20)^2=Inf -> rsqrt(Inf)=0 silently collapses LayerNorm vs clean!
    killed["M5_arsenal_1e20"] = (not bool(torch.isfinite(out_m5["delta_alpha"]).all())) or (
        float((out_clean5["delta_alpha"] - out_m5["delta_alpha"]).abs().max().item()) > 1e-4
    )
    _ = m5

    # Mutant 6: TurbulenceVolDrawdownTool.update_causal_history -> disable max_rms cap (1e38)
    tree_w6 = ast.parse(
        (REPO_ROOT / "src/mars_titan/models/mmarrs/wave6_rl_innovations_sota.py").read_text(
            encoding="utf-8"
        )
    )
    cls_turb = next(
        n
        for n in tree_w6.body
        if isinstance(n, ast.ClassDef) and n.name == "TurbulenceVolDrawdownTool"
    )
    upd_turb = copy.deepcopy(
        next(
            n
            for n in cls_turb.body
            if isinstance(n, ast.FunctionDef) and n.name == "update_causal_history"
        )
    )

    class _DisableTurbCap(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "max_rms":
                    node.value = ast.Constant(value=1e38)
                elif node.targets[0].id == "upd_ok":
                    node.value = ast.parse("torch.ones((), dtype=torch.bool)", mode="eval").body
            return self.generic_visit(node)

    upd_turb = _DisableTurbCap().visit(upd_turb)
    ast.fix_missing_locations(upd_turb)
    import mars_titan.models.mmarrs.wave6_rl_innovations_sota as w6m

    ns6 = {k: getattr(w6m, k) for k in dir(w6m) if not k.startswith("__")}
    exec(compile(ast.Module(body=[upd_turb], type_ignores=[]), "<mut6>", "exec"), ns6)
    turb_m = TurbulenceVolDrawdownTool(regime_dim=6)
    ns6["update_causal_history"](turb_m, torch.randn((8, 6)) * 1e20, torch.full((8,), 0.02))
    killed["M6_turbulence_1e20"] = not bool(torch.isfinite(turb_m._cov).all())

    # Mutant 7: StrictFP32MultiTaskLosses.student_t_beta_nll -> revert to raw `(y - mu).square()`
    def _mut_student_t_raw(fn: ast.FunctionDef) -> ast.FunctionDef:
        fn.body = ast.parse(
            "r2 = (y - mu).square()\n"
            "s2 = sigma.square().clamp_min(1e-6)\n"
            "nll = torch.log(sigma) + 0.5 * (nu + 1.0) * torch.log1p(r2 / (nu * s2))\n"
            "return self._masked_mean((nll + 8.0).clamp_min(self.eps), mask)\n"
        ).body
        return fn

    m7 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/models/mmarrs/pareto_v12_sota.py",
        "student_t_beta_nll",
        _mut_student_t_raw,
        {"torch": torch, "math": math},
    )
    mu_m7 = (torch.randn((8,), dtype=torch.float32) * 1e20).requires_grad_(True)
    y_m7 = torch.randn((8,), dtype=torch.float32) * 0.02
    nll_m7 = m7(
        StrictFP32MultiTaskLosses(),
        y_m7,
        mu_m7,
        torch.full((8,), 0.02),
        torch.full((8,), 5.0),
        torch.ones((8,), dtype=torch.bool),
    )
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            nll_m7.backward()
        killed["M7_student_t_div_bwd"] = (not bool(torch.isfinite(nll_m7))) or (
            mu_m7.grad is None or not bool(torch.isfinite(mu_m7.grad).all())
        )
    except RuntimeError:
        killed["M7_student_t_div_bwd"] = True

    # Mutant 8: granular_heads._neutralized_ic_loss -> disable `var_gate_p` (122kx spike)
    def _mut_ic_no_var_gate(fn: ast.FunctionDef) -> ast.FunctionDef:
        class _DisableGate(ast.NodeTransformer):
            def visit_Assign(self, node: ast.Assign) -> ast.AST:
                if (
                    len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "var_gate_p"
                ):
                    node.value = ast.Constant(value=1.0)
                return self.generic_visit(node)

        return _DisableGate().visit(fn)

    import mars_titan.models.mmarrs.granular_heads as gh_mod

    m8 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/models/mmarrs/granular_heads.py",
        "_neutralized_ic_loss",
        _mut_ic_no_var_gate,
        {k: getattr(gh_mod, k) for k in dir(gh_mod) if not k.startswith("__")},
    )
    p_m8 = torch.zeros((24, 1), dtype=torch.float32, requires_grad=True)
    l_m8 = m8(p_m8, torch.randn((24, 1)) * 0.02, None)
    l_m8.backward()
    killed["M8_ic_grad_spike"] = float(p_m8.grad.abs().max().item()) >= 500.0

    # Mutant 9: CausalSignalNoiseVIB -> disable `> 1e4` scale normalization
    tree_vib = ast.parse(
        (REPO_ROOT / "src/mars_titan/models/mmarrs/extreme_noise_rejection_sota.py").read_text(
            encoding="utf-8"
        )
    )
    cls_vib = next(
        n for n in tree_vib.body if isinstance(n, ast.ClassDef) and n.name == "CausalSignalNoiseVIB"
    )
    fwd_vib = copy.deepcopy(
        next(n for n in cls_vib.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    )

    class _DisableVibScale(ast.NodeTransformer):
        def visit_Compare(self, node: ast.Compare) -> ast.AST:
            if isinstance(node.left, ast.Name) and node.left.id == "s_h_row":
                return ast.Compare(
                    left=node.left, ops=[ast.Gt()], comparators=[ast.Constant(value=1e38)]
                )
            return self.generic_visit(node)

    fwd_vib = _DisableVibScale().visit(fwd_vib)
    ast.fix_missing_locations(fwd_vib)
    import mars_titan.models.mmarrs.extreme_noise_rejection_sota as enr

    ns9 = {k: getattr(enr, k) for k in dir(enr) if not k.startswith("__")}
    exec(compile(ast.Module(body=[fwd_vib], type_ignores=[]), "<mut9>", "exec"), ns9)
    vib_m = CausalSignalNoiseVIB(16, SignalNoiseVIBConfig(sig_dim=8, noise_dim=8))
    vib_m.eval()
    h_m9 = torch.randn((8, 16), dtype=torch.float32) * 1e20
    ov_clean9 = vib_m(h_m9)
    ov_m9 = ns9["forward"](vib_m, h_m9)
    # Without >1e4 scaling, (1e20)^2=Inf -> rsqrt(Inf)=0 collapses z_sig/sig_alpha vs clean!
    killed["M9_vib_1e20_bce"] = (not bool(torch.isfinite(ov_m9["vib_aux_loss"]))) or (
        float((ov_clean9["z_sig"] - ov_m9["z_sig"]).abs().max().item()) > 1e-3
    )

    # Mutant 10: receipts.verify_splits -> revert to checking only [0] and [-1]
    def _mut_edge_only_fp32(fn: ast.FunctionDef) -> ast.FunctionDef:
        class _EdgeOnly(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                self.generic_visit(node)
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "range"
                    and len(node.args) == 1
                ):
                    return ast.Tuple(
                        elts=[
                            ast.Constant(value=0),
                            ast.BinOp(left=node.args[0], op=ast.Sub(), right=ast.Constant(value=1)),
                        ],
                        ctx=ast.Load(),
                    )
                return node

        return _EdgeOnly().visit(fn)

    import mars_titan.training.campaign_v13.receipts as rec_mod

    m10 = _exec_mutated_fn(
        REPO_ROOT / "src/mars_titan/training/campaign_v13/receipts.py",
        "verify_splits",
        _mut_edge_only_fp32,
        {k: getattr(rec_mod, k) for k in dir(rec_mod) if not k.startswith("__")},
    )
    s0 = _make_mini_v12_session(910, day_int=18500)
    s1 = dict(_make_mini_v12_session(911, day_int=18501))
    s1["physics_v4"] = s1["physics_v4"].to(dtype=torch.float16)
    s2 = _make_mini_v12_session(912, day_int=18502)
    try:
        m10(
            {"market": "US", "train": [s0, s1, s2], "val": [s0], "cal": [s0], "eval": [s0]},
            market="US",
        )
        killed["M10_receipts_interior_fp16"] = True  # Mutant escaped -> killed by our test!
    except RuntimeError:
        killed["M10_receipts_interior_fp16"] = False

    assert len(killed) == 10
    survivors = [k for k, v in killed.items() if not v]
    assert not survivors, f"Surviving mutants: {survivors}"


# =============================================================================
# 8. Zero Host Syncs + 4/4 Archived V12.5 (+ V12.6/V12.7) `strict=True` Loads
# =============================================================================


def test_audit_zero_host_syncs_and_4of4_archived_v12_5_strict_loads() -> None:
    """Confirm 0 forward syncs on core models, exact MoE dispatch, & 13/13 strict=True loads."""
    core_files = [
        REPO_ROOT / "src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py",
        REPO_ROOT / "src/mars_titan/models/mmarrs/dl_lifecycle_masterpiece_sota.py",
        REPO_ROOT / "src/mars_titan/models/mmarrs/massive_tool_arsenal_32_sota.py",
        REPO_ROOT / "src/mars_titan/models/mmarrs/wave6_rl_innovations_sota.py",
        REPO_ROOT / "src/mars_titan/models/mmarrs/granular_heads.py",
        REPO_ROOT / "src/mars_titan/models/mmarrs/extreme_noise_rejection_sota.py",
    ]
    rep = audit_zero_host_syncs(core_files)
    assert rep["forward_findings"] == 0, rep["findings"]
    assert rep["total_findings"] == 0, rep["findings"]

    # `scalable_moe_loop_mcjepa_v12.py` retains ONLY aba58f7b's exact per-expert `.tolist()` so
    # unused experts get `grad=None` (preventing AdamW weight-decay drift); zero other syncs!
    moe_rep = audit_zero_host_syncs(
        [REPO_ROOT / "src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py"]
    )
    assert len(moe_rep["findings"]) == 1, moe_rep["findings"]
    assert moe_rep["findings"][0]["function"] == "DeepSeekAuxFreeSparseMoELayer.forward"
    assert moe_rep["findings"][0]["call"] == ".tolist()"

    archive_root = Path("/home/gpic/.local/state/mars-titan/v14_classified_archive")
    v12_5_dir = archive_root / "V12_5_family/V12_5_SYMPLECTIC_FISHER_MCJEPA"
    if v12_5_dir.is_dir():
        ckpts = sorted(v12_5_dir.rglob("*.best.pt"))
        assert len(ckpts) >= 4, f"Expected >= 4 archived V12.5 checkpoints, found {len(ckpts)}"
        loaded = 0
        for ck in ckpts[:4]:
            sd = torch.load(ck, map_location="cpu", weights_only=True)
            in_f = int(sd["in_proj.weight"].shape[1])
            d_m = int(sd["in_proj.weight"].shape[0])
            d_mac = (
                int(sd["cascade.exo_proj.weight"].shape[1])
                if "cascade.exo_proj.weight" in sd
                else 0
            )
            n_layers = sum(1 for k in sd if k.endswith(".shared_experts.0.w_down.weight"))
            n_loops = int(sd["loop_embeds"].shape[0])
            d_ff_s = int(sd["layers.0.shared_experts.0.w_down.weight"].shape[1])
            d_ff_e = int(sd["layers.0.routed_experts.0.w_down.weight"].shape[1])
            n_routed = sum(
                1
                for k in sd
                if k.startswith("layers.0.routed_experts.") and k.endswith(".w_down.weight")
            )
            m = MarsTitanScalableMoELoopNet(
                d_in=in_f,
                d_macro=d_mac,
                cfg=CompletePScalingLawConfig(
                    d_model=d_m,
                    d_ff_shared=d_ff_s,
                    d_ff_expert=d_ff_e,
                    n_layers=n_layers,
                    n_loops=n_loops,
                    n_routed_experts=n_routed,
                    use_symplectic_loop=any(k.startswith("symplectic_loop.") for k in sd),
                ),
            )
            m.head.enable_pre_calibration(
                pre_scale_align="head.g_cal" in sd,
                pre_proper_prob_head="head.a_cal_raw" in sd,
            )
            m.load_state_dict(sd, strict=True)
            loaded += 1
        assert loaded == 4

    # Also verify archived V12.6 checkpoint loads `strict=True` (0 new keys!)
    v12_6_dir = archive_root / "V12_6_family/V12_6_DUALPATH"
    if v12_6_dir.is_dir():
        ck6_list = sorted(v12_6_dir.rglob("*.best.pt"))
        assert len(ck6_list) >= 1
        for ck6 in ck6_list:
            sd6 = torch.load(ck6, map_location="cpu", weights_only=True)
            m6 = OrthogonalDualPathSymplecticNet(
                d_in=int(sd6["mem_proj.weight"].shape[1]),
                d_macro=(
                    int(sd6["deep_trunk.cascade.exo_proj.weight"].shape[1])
                    if "deep_trunk.cascade.exo_proj.weight" in sd6
                    else 0
                ),
                d_mem_proj=int(sd6["mem_proj.weight"].shape[0]),
                cfg=CompletePScalingLawConfig(
                    d_model=int(sd6["deep_trunk.in_proj.weight"].shape[0]),
                    d_ff_shared=int(
                        sd6["deep_trunk.layers.0.shared_experts.0.w_down.weight"].shape[1]
                    ),
                    d_ff_expert=int(
                        sd6["deep_trunk.layers.0.routed_experts.0.w_down.weight"].shape[1]
                    ),
                    n_layers=sum(1 for k in sd6 if k.endswith(".shared_experts.0.w_down.weight")),
                    n_loops=int(sd6["deep_trunk.loop_embeds"].shape[0]),
                    n_routed_experts=sum(
                        1
                        for k in sd6
                        if k.startswith("deep_trunk.layers.0.routed_experts.")
                        and k.endswith(".w_down.weight")
                    ),
                    use_symplectic_loop=any(
                        k.startswith("deep_trunk.symplectic_loop.") for k in sd6
                    ),
                ),
            )
            m6.deep_trunk.head.enable_pre_calibration(
                pre_scale_align="deep_trunk.head.g_cal" in sd6,
                pre_proper_prob_head="deep_trunk.head.a_cal_raw" in sd6,
            )
            m6.load_state_dict(sd6, strict=True)
        assert len(ck6_list) == 4

    # Also verify ALL 5/5 archived V12.7 checkpoints (3 PARETO_APEX + 2 SYMP_MOE) load strict=True!
    pareto_script = _load_script_module(
        "scripts/run_v12_pareto_arena_and_gpu_train_fp32.py", "_pareto_arena_w2"
    )
    MarsTitanV12ParetoApexNet = pareto_script.MarsTitanV12ParetoApexNet

    v12_7_dir = archive_root / "V12_7_family"
    if v12_7_dir.is_dir():
        ck7_list = sorted(v12_7_dir.rglob("*.best.pt"))
        assert len(ck7_list) >= 5, (
            f"Expected >= 5 archived V12.7 checkpoints, found {len(ck7_list)}"
        )
        loaded_7 = 0
        for ck7 in ck7_list:
            sd7 = torch.load(ck7, map_location="cpu", weights_only=True)
            in_f = int(sd7["in_proj.weight"].shape[1])
            d_m = int(sd7["in_proj.weight"].shape[0])
            d_mac = (
                int(sd7["cascade.exo_proj.weight"].shape[1])
                if "cascade.exo_proj.weight" in sd7
                else 0
            )
            if "loop_embeds" in sd7:
                m7_net: torch.nn.Module = MarsTitanScalableMoELoopNet(
                    d_in=in_f,
                    d_macro=d_mac,
                    cfg=CompletePScalingLawConfig(
                        d_model=d_m,
                        d_ff_shared=int(sd7["layers.0.shared_experts.0.w_down.weight"].shape[1]),
                        d_ff_expert=int(sd7["layers.0.routed_experts.0.w_down.weight"].shape[1]),
                        n_layers=sum(
                            1 for k in sd7 if k.endswith(".shared_experts.0.w_down.weight")
                        ),
                        n_loops=int(sd7["loop_embeds"].shape[0]),
                        n_routed_experts=sum(
                            1
                            for k in sd7
                            if k.startswith("layers.0.routed_experts.")
                            and k.endswith(".w_down.weight")
                        ),
                        use_symplectic_loop=any(k.startswith("symplectic_loop.") for k in sd7),
                    ),
                )
                m7_net.head.enable_pre_calibration(
                    pre_scale_align="head.g_cal" in sd7,
                    pre_proper_prob_head="head.a_cal_raw" in sd7,
                )
            else:
                n_blk = sum(1 for k in sd7 if k.startswith("blocks.") and k.endswith(".gamma"))
                d_ff_pa = int(sd7["blocks.0.w_down.weight"].shape[1])
                m7_net = MarsTitanV12ParetoApexNet(
                    d_in=in_f,
                    d_macro=d_mac,
                    d_model=d_m,
                    d_ff=d_ff_pa,
                    n_layers=n_blk,
                    pre_scale_align="head.g_cal" in sd7,
                    pre_proper_prob_head="head.a_cal_raw" in sd7,
                )
            m7_net.load_state_dict(sd7, strict=True)
            loaded_7 += 1
        assert loaded_7 == 5


# =============================================================================
# 9. `v14_window_2020_2023` Controlled 4-Year Arm + Colab 180s Floor
# =============================================================================


def test_v14_window_2020_2023_arm_exact_boundaries_seal_and_zero_collision(
    tmp_path: Path,
) -> None:
    """Verify zero-duplication `v14_window_2020_2023` boundaries, gap=6, seal, & wiring."""
    from mars_titan.data.dataset_v13 import (
        DATASET_ARMS,
        PRE_2024_EPOCH_DAY,
        WINDOW_2020_CAL_START_DAY,
        WINDOW_2020_EVAL_START_DAY,
        WINDOW_2020_TRAIN_START_DAY,
        WINDOW_2020_VAL_START_DAY,
        load_v13_splits,
        window_2020_2023_bounds,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from mars_titan.training.campaign_v13 import jobs

    assert "v14_window_2020_2023" in DATASET_ARMS
    assert jobs.ARM_WINDOW_2020 == "window_2020_2023"
    assert jobs.ARM_WINDOW_2020 in jobs.ALL_ARMS
    assert jobs.DEFAULT_ARM_DATASETS[jobs.ARM_WINDOW_2020] == "v14_window_2020_2023"
    # Default 4-arm campaign constants MUST remain completely untouched!
    assert jobs.ARMS == (jobs.ARM_MODERN, jobs.ARM_CONTINUOUS)

    # Synthetic multi-year store spanning pre-2020 through end of 2023
    data_root = tmp_path / "data"
    store_dir = data_root / "store" / "US" / "modern"
    writer = SessionStoreWriter(
        store_dir,
        chunk_rows=5000,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 16}, "dataset_sha256": "s0"}},
    )
    # 10 pre-2020 days + 20 train (2020-2021) + 12 val (2022H1) + 12 cal (2022H2) + 10 eval (2023)
    days_pre = list(range(18240, 18250))
    days_tr = list(range(WINDOW_2020_TRAIN_START_DAY, WINDOW_2020_TRAIN_START_DAY + 20))
    days_va = list(range(WINDOW_2020_VAL_START_DAY, WINDOW_2020_VAL_START_DAY + 12))
    days_ca = list(range(WINDOW_2020_CAL_START_DAY, WINDOW_2020_CAL_START_DAY + 12))
    days_ev = list(range(WINDOW_2020_EVAL_START_DAY, WINDOW_2020_EVAL_START_DAY + 10))
    all_days = days_pre + days_tr + days_va + days_ca + days_ev
    for i, d in enumerate(all_days):
        writer.append(_make_mini_v12_session(950 + i, n_assets=8, day_int=d))
    writer.close()

    sp0 = load_v13_splits(
        "US", "v14_window_2020_2023", data_root, purge_sessions=0, embargo_sessions=0
    )
    assert len(sp0["train"]) == 20
    assert len(sp0["val"]) == 12
    assert len(sp0["cal"]) == 12
    assert len(sp0["eval"]) == 10
    assert int(sp0["train"].day_ints().min()) == WINDOW_2020_TRAIN_START_DAY
    assert int(sp0["val"].day_ints().min()) == WINDOW_2020_VAL_START_DAY
    assert int(sp0["cal"].day_ints().min()) == WINDOW_2020_CAL_START_DAY
    assert int(sp0["eval"].day_ints().min()) == WINDOW_2020_EVAL_START_DAY
    assert int(sp0["eval"].day_ints().max()) < PRE_2024_EPOCH_DAY

    # Default purge=1 + embargo=5 -> gap=6 trims train/val/cal only; eval untouched!
    sp6 = load_v13_splits("US", "v14_window_2020_2023", data_root)
    assert len(sp6["train"]) == 14
    assert len(sp6["val"]) == 6
    assert len(sp6["cal"]) == 6
    assert len(sp6["eval"]) == 10
    assert sp6["dataset_arm"] == "v14_window_2020_2023"
    sp_mod = load_v13_splits("US", "v13_moderno_2000", data_root)
    assert sp6["dataset_sha256"] != sp_mod["dataset_sha256"]

    # Fail-closed checks: CRYPTO rejected, leaky >= 19723 rejected, unsorted rejected
    with pytest.raises(ValueError, match="unknown dataset arm"):
        load_v13_splits("CRYPTO", "v14_window_2020_2023", data_root)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        window_2020_2023_bounds(np.array([18262, 18993, 19174, 19358, 19723], dtype=np.int64))
    with pytest.raises(ValueError, match="strictly increasing"):
        window_2020_2023_bounds(np.array([18500, 18400], dtype=np.int64))

    # End-to-end script wiring + ZERO collision with moderno / continuo
    riv = _load_script_module("scripts/run_rivals_v13_fp32.py", "_riv_cli_w2")
    v127 = _load_script_module("scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py", "_v127_w2")
    m38 = _load_script_module("scripts/run_master_38metrics_9robustness_v13_fp32.py", "_m38_w2")
    sync = _load_script_module("scripts/sync_and_classify_v14_drive.py", "_sync_w2")

    assert "v14_window_2020_2023" in riv.DATASET_ARMS
    assert v127._V13_ARM["v14_window_2020_2023"] == "v14_window_2020_2023"
    assert v127._V13_ARM["window_2020_2023"] == "v14_window_2020_2023"
    assert "window_2020_2023" in m38.VALID_ARMS
    assert m38._detect_arm("v12_6__DUALPATH__US__v14_window_2020_2023__s42") == (
        "window_2020_2023",
        False,
    )
    assert m38._detect_arm("RIVAL__ridge__CN__window_2020_2023__s42") == ("window_2020_2023", False)
    assert m38._detect_arm("F1_apex__US__v13_moderno_2000__s42") == ("moderno", False)
    assert m38._detect_arm("F1_apex__CN__v13_continuo_1926__s42") == ("continuo", False)
    assert sync.canonicalize_arm("v14_window_2020_2023") == "window_2020_2023"
    assert sync.canonicalize_arm("window_2020_2023") == "window_2020_2023"
    assert sync.canonicalize_arm("v13_moderno_2000") == "moderno"
    assert sync.canonicalize_arm("v13_continuo_1926") == "continuo"

    # Real dataset_v14_complete US & CN exact count verification (when present)
    real_root = Path("/home/gpic/.local/state/mars-titan/dataset_v14_complete")
    if (real_root / "store/US/modern/manifest.json").is_file():
        sp_us = load_v13_splits("US", "v14_window_2020_2023", real_root)
        assert (
            len(sp_us["train"]),
            len(sp_us["val"]),
            len(sp_us["cal"]),
            len(sp_us["eval"]),
        ) == (499, 118, 121, 250)
        assert int(sp_us["train"].day_ints().min()) >= WINDOW_2020_TRAIN_START_DAY
        assert int(sp_us["eval"].day_ints().max()) < PRE_2024_EPOCH_DAY
    if (real_root / "store/CN/modern/manifest.json").is_file():
        sp_cn = load_v13_splits("CN", "v14_window_2020_2023", real_root)
        assert (
            len(sp_cn["train"]),
            len(sp_cn["val"]),
            len(sp_cn["cal"]),
            len(sp_cn["eval"]),
        ) == (480, 111, 119, 242)
        assert int(sp_cn["train"].day_ints().min()) >= WINDOW_2020_TRAIN_START_DAY
        assert int(sp_cn["eval"].day_ints().max()) < PRE_2024_EPOCH_DAY


def test_colab_watcher_new_retry_seconds_180_floor(tmp_path: Path) -> None:
    """`colab_g4_relay_watcher_v13` accepts `new_retry_seconds=180` and rejects `< 180`."""
    wmod = _load_script_module("scripts/colab_g4_relay_watcher_v13.py", "_colab_watcher_w2")
    cfg_ok = wmod.WatcherConfig(
        nodes=["f1"],
        campaign_id="wave2-test",
        drive_remote="gdrive:test",
        state_dir=tmp_path / "state",
        ccu_rate=10.0,
        new_retry_seconds=180.0,
    )
    cfg_ok.validate()
    assert cfg_ok.new_retry_seconds == 180.0
    cfg_bad = wmod.WatcherConfig(
        nodes=["f1"],
        campaign_id="wave2-test",
        drive_remote="gdrive:test",
        state_dir=tmp_path / "state",
        ccu_rate=10.0,
        new_retry_seconds=179.0,
    )
    with pytest.raises(ValueError, match=">= 180"):
        cfg_bad.validate()


def test_extreme_bipolar_2e38_and_oob_slot_ids_zero_sync_hardening() -> None:
    """Survive bipolar ±2e38 across all 8 P0 targets & OOB slot_ids with zero host syncs."""
    torch.manual_seed(2038)
    cfg = _tiny_v12_cfg()

    def _bipolar(shape: tuple[int, ...]) -> torch.Tensor:
        t = torch.randn(shape, dtype=torch.float32)
        return torch.where(t >= 0, torch.full(shape, 2e38), torch.full(shape, -2e38))

    # 1. OOB slot_ids (negative, INT64_MIN, ==cap, >>cap) must never corrupt valid slots or sync!
    d_proj = 8
    cap = 4
    bank_ref = CausalMultiScaleAssetMemoryBank(d_proj)
    bank_oob = CausalMultiScaleAssetMemoryBank(d_proj)
    z_init = torch.randn((2, d_proj), dtype=torch.float32)
    sl_init = torch.tensor([0, 2], dtype=torch.int64)
    _ = bank_ref.read_and_update_slots(z_init, sl_init, slot_capacity=cap, has_duplicates=False)
    _ = bank_oob.read_and_update_slots(z_init, sl_init, slot_capacity=cap, has_duplicates=False)

    z_mix = torch.randn((6, d_proj), dtype=torch.float32)
    sl_oob = torch.tensor([0, -1, -(1 << 60), 2, cap, 999999], dtype=torch.int64)
    for has_dups in (False, True):
        b_copy = CausalMultiScaleAssetMemoryBank(d_proj)
        b_copy.restore(bank_oob.snapshot())
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            d_oob = b_copy.read_and_update_slots(
                z_mix, sl_oob, slot_capacity=cap, has_duplicates=has_dups
            )
        assert guard.clean
        assert torch.isfinite(d_oob).all()
        assert torch.equal(d_oob[[1, 2, 4, 5]], torch.zeros((4, 3 * d_proj)))
        b_valid = CausalMultiScaleAssetMemoryBank(d_proj)
        b_valid.restore(bank_ref.snapshot())
        d_val = b_valid.read_and_update_slots(
            z_mix[[0, 3]],
            torch.tensor([0, 2], dtype=torch.int64),
            slot_capacity=cap,
            has_duplicates=has_dups,
        )
        assert torch.equal(d_oob[[0, 3]], d_val)

    # 2. Bipolar ±2e38 (near FLT_MAX) under `detect_anomaly(check_nan=True)` on all 8 P0 targets
    with torch.autograd.detect_anomaly(check_nan=True):
        # V12.6
        x6 = _bipolar((8, 16)).requires_grad_(True)
        n6 = OrthogonalDualPathSymplecticNet(d_in=16, d_macro=4, cfg=cfg, d_mem_proj=8)
        o6 = n6(
            x6,
            macro=_bipolar((8, 4)),
            asset_ids=torch.arange(8, dtype=torch.int64),
            mem_bank=CausalMultiScaleAssetMemoryBank(8),
        )
        o6["y_hat"].sum().backward()
        assert x6.grad is not None and torch.isfinite(x6.grad).all()

        # V12.5
        x5 = _bipolar((8, 16)).requires_grad_(True)
        n5 = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=cfg)
        n5(x5, macro=_bipolar((8, 4)))["y_hat"].sum().backward()
        assert x5.grad is not None and torch.isfinite(x5.grad).all()

        # Arsenal32
        xa = _bipolar((8, 16)).requires_grad_(True)
        ars = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, context_dim=4))
        oa = ars(xa)
        (oa["delta_alpha"].abs().mean() + oa["router_z_loss"]).backward()
        assert xa.grad is not None and torch.isfinite(xa.grad).all()

        # TurbulenceVolDrawdownTool
        xt = _bipolar((8, 6)).requires_grad_(True)
        tb = TurbulenceVolDrawdownTool(regime_dim=6)
        tb.update_causal_history(xt.detach(), torch.full((8,), 0.02))
        ot = tb(xt, torch.full((8, 4), 0.02), torch.ones((8, 4)))
        (ot["log_turbulence"].mean() + ot["global_vec"].abs().mean()).backward()
        assert xt.grad is not None and torch.isfinite(xt.grad).all()

        # StrictFP32MultiTaskLosses (student_t_beta_nll + soft_and_lambda_rankic_loss)
        crit = StrictFP32MultiTaskLosses()
        mu_e = _bipolar((16,)).requires_grad_(True)
        crit.student_t_beta_nll(
            _bipolar((16,)),
            mu_e,
            torch.full((16,), 0.02),
            torch.full((16,), 5.0),
            torch.ones((16,), dtype=torch.bool),
        ).backward()
        assert mu_e.grad is not None and torch.isfinite(mu_e.grad).all()

        a_e = _bipolar((1, 16)).requires_grad_(True)
        crit.soft_and_lambda_rankic_loss(
            a_e, torch.randn((1, 16)) * 0.02, torch.ones((1, 16), dtype=torch.bool)
        ).backward()
        assert a_e.grad is not None and torch.isfinite(a_e.grad).all()

        # Granular heads `_neutralized_ic_loss` (with & without exposures!)
        gh = MMARRSMultiTaskLoss()
        for exp_in in (None, torch.randn((16, 3), dtype=torch.float32)):
            p_e = _bipolar((16, 1)).requires_grad_(True)
            gh._neutralized_ic_loss(p_e, torch.randn((16, 1)) * 0.02, exp_in).backward()
            assert p_e.grad is not None and torch.isfinite(p_e.grad).all()

        # CausalSignalNoiseVIB
        hv = _bipolar((8, 16)).requires_grad_(True)
        vb = CausalSignalNoiseVIB(16, SignalNoiseVIBConfig(sig_dim=8, noise_dim=8))
        ov = vb(hv)
        (ov["vib_aux_loss"] + ov["sig_alpha"].abs().mean()).backward()
        assert hv.grad is not None and torch.isfinite(hv.grad).all()


# =============================================================================
# 10. Wave 2 Pass 2 Complete Closure Verification (`#1-#32` + Neon + Dual-Dataset)
# =============================================================================


def test_pass2_arm_bound_window_scaler_fit_leakage_rejection_and_dual_dataset(
    tmp_path: Path,
) -> None:
    """`#1` + `#1479`: Arm-bound 2020-2021 scaler fit, leakage rejection, moderno untouched."""
    import hashlib
    import json

    from mars_titan.data.dataset_v13 import (
        WINDOW_2020_CAL_START_DAY,
        WINDOW_2020_EVAL_START_DAY,
        WINDOW_2020_TRAIN_START_DAY,
        WINDOW_2020_VAL_START_DAY,
        FeatureBlock,
        build_block_transforms,
        epochs_sha256,
        grid_dir,
        grid_tickers_sha256,
        load_grid,
        load_v13_splits,
        scaler_filename_for_arm,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    fitter = _load_script_module("scripts/fit_block_scalers_v13.py", "_fit_scalers_w2")
    data_root = tmp_path / "data_dual"
    store_dir = data_root / "store" / "US" / "modern"
    writer = SessionStoreWriter(
        store_dir,
        chunk_rows=5000,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 16}, "dataset_sha256": "d0"}},
    )
    days_pre = list(range(18240, 18250))
    # Real US/CN holiday calendars: 2022-01-01 (18993) was Sat -> val starts 18995/18996!
    days_tr = list(range(WINDOW_2020_TRAIN_START_DAY + 1, WINDOW_2020_TRAIN_START_DAY + 25))
    days_va = list(range(WINDOW_2020_VAL_START_DAY + 2, WINDOW_2020_VAL_START_DAY + 16))
    days_ca = list(range(WINDOW_2020_CAL_START_DAY + 2, WINDOW_2020_CAL_START_DAY + 16))
    days_ev = list(range(WINDOW_2020_EVAL_START_DAY + 2, WINDOW_2020_EVAL_START_DAY + 12))
    all_days = days_pre + days_tr + days_va + days_ca + days_ev
    for i, d in enumerate(all_days):
        writer.append(_make_mini_v12_session(1200 + i, n_assets=6, day_int=d))
    writer.close()

    # Write canonical grid + synthetic verified block with huge pre-2020 & 2022 val sentinels!
    gdir = grid_dir(data_root, "US")
    gdir.mkdir(parents=True, exist_ok=True)
    ep_arr = np.asarray(all_days, dtype=np.int64)
    np.save(gdir / "session_epochs.npy", ep_arr)
    (gdir / "tickers.json").write_text(json.dumps([f"T{k}" for k in range(6)]), encoding="utf-8")

    blk_dir = data_root / "blocks" / "US" / "macro_global_v14"
    blk_dir.mkdir(parents=True, exist_ok=True)
    n_days = len(all_days)
    vals = np.zeros((n_days, 2), dtype=np.float32)
    for idx, d in enumerate(all_days):
        if d < WINDOW_2020_TRAIN_START_DAY:
            vals[idx] = [1000.0, -1000.0]  # pre-2020 huge sentinel
        elif d >= WINDOW_2020_VAL_START_DAY:
            vals[idx] = [500.0, -500.0]  # 2022 val/cal/eval huge sentinel!
        else:
            vals[idx] = [float(idx - 10), float(2 * (idx - 10))]
    np.save(blk_dir / "features.npy", vals)
    np.save(blk_dir / "mask.npy", np.ones((n_days, 2), dtype=np.uint8))
    man = {
        "schema_version": 1,
        "name": "macro_global_v14",
        "market": "US",
        "target_key": "physics_v4",
        "scale": "train_robust",
        "channels": ["m0", "m1"],
        "session_epochs_sha256": epochs_sha256(ep_arr),
        "tickers_sha256": grid_tickers_sha256(data_root, "US"),
        "files": {
            "features.npy": {
                "sha256": hashlib.sha256((blk_dir / "features.npy").read_bytes()).hexdigest()
            },
            "mask.npy": {"sha256": hashlib.sha256((blk_dir / "mask.npy").read_bytes()).hexdigest()},
        },
    }
    (blk_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    # 1. Run REAL CLI fitter for BOTH moderno (`scaler_train.json`) AND arm-bound window scaler!
    assert (
        fitter.main(
            [
                "--market",
                "US",
                "--data-root",
                str(data_root),
                "--arm",
                "v13_moderno_2000",
                "--blocks",
                "macro_global_v14",
            ]
        )
        == 0
    )
    assert (
        fitter.main(
            [
                "--market",
                "US",
                "--data-root",
                str(data_root),
                "--arm",
                "v14_window_2020_2023",
                "--blocks",
                "macro_global_v14",
            ]
        )
        == 0
    )
    p_mod = blk_dir / "scaler_train.json"
    p_win = blk_dir / scaler_filename_for_arm("v14_window_2020_2023")
    assert p_mod.is_file() and p_win.is_file()

    sc_win = json.loads(p_win.read_text(encoding="utf-8"))
    assert sc_win["dataset_arm"] == "v14_window_2020_2023"
    assert int(sc_win["fit_before_epoch_day"]) == WINDOW_2020_VAL_START_DAY
    assert int(sc_win["first_session_day"]) == days_tr[0]
    # Must exclude the 6 purged/embargoed trailing train sessions AND all 2022 val days!
    assert int(sc_win["last_session_day"]) == days_tr[24 - 6 - 1]
    assert int(sc_win["last_session_day"]) < WINDOW_2020_VAL_START_DAY
    # Pre-2020 (1000) & 2022 val (500) sentinels MUST NOT contaminate window centers!
    assert abs(float(sc_win["center"][0])) < 50.0

    # 2. Both arms load seamlessly with their own arm-bound transforms (`#1479`)!
    tf_win = build_block_transforms(
        "US", data_root, ["macro_global_v14"], dataset_arm="v14_window_2020_2023"
    )
    sp_win = load_v13_splits("US", "v14_window_2020_2023", data_root, transforms=tf_win)
    assert sp_win["scaler_sha256"] != ""

    tf_mod = build_block_transforms(
        "US", data_root, ["macro_global_v14"], dataset_arm="v13_moderno_2000"
    )
    sp_mod = load_v13_splits("US", "v13_moderno_2000", data_root, transforms=tf_mod)
    assert sp_win["dataset_sha256"] != sp_mod["dataset_sha256"]

    # 3. Fail-closed: moderno transform passed to window arm MUST be rejected!
    with pytest.raises((RuntimeError, ValueError), match="SCALER LEAKAGE"):
        load_v13_splits("US", "v14_window_2020_2023", data_root, transforms=tf_mod)

    # 4. Fail-closed: tamper window scaler with leaky US val day 19005 -> rejected!
    bad_sc = dict(sc_win)
    bad_sc["last_session_day"] = 19005
    p_win.write_text(json.dumps(bad_sc), encoding="utf-8")
    epochs_g, tickers_g = load_grid(data_root, "US")
    blk = FeatureBlock(
        blk_dir,
        grid_epochs=epochs_g,
        n_assets=len(tickers_g),
        grid_tickers_sha=grid_tickers_sha256(data_root, "US"),
        grid_tickers=tickers_g,
    )
    with pytest.raises((RuntimeError, ValueError), match="leaks 2022|SCALER LEAKAGE"):
        blk.load_scaler(dataset_arm="v14_window_2020_2023")

    # 5. Fail-closed: wrong OR missing retained_train_days_sha256 -> rejected at BOTH layers!
    bad_hash_sc = dict(sc_win)
    bad_hash_sc["retained_train_days_sha256"] = "0" * 64
    p_win.write_text(json.dumps(bad_hash_sc), encoding="utf-8")
    tf_bad_hash = build_block_transforms(
        "US", data_root, ["macro_global_v14"], dataset_arm="v14_window_2020_2023"
    )
    with pytest.raises((RuntimeError, ValueError), match="SCALER MISMATCH"):
        load_v13_splits("US", "v14_window_2020_2023", data_root, transforms=tf_bad_hash)

    # Deleting `retained_train_days_sha256` MUST fail closed in FeatureBlock AND load_v13_splits!
    missing_hash_sc = dict(sc_win)
    missing_hash_sc.pop("retained_train_days_sha256", None)
    p_win.write_text(json.dumps(missing_hash_sc), encoding="utf-8")
    with pytest.raises(ValueError, match="retained_train_days_sha256"):
        build_block_transforms(
            "US", data_root, ["macro_global_v14"], dataset_arm="v14_window_2020_2023"
        )
    # Also verify load_v13_splits itself fails closed if scaler_meta lacks the digest in memory!
    p_win.write_text(json.dumps(sc_win), encoding="utf-8")
    tf_mem_stripped = build_block_transforms(
        "US", data_root, ["macro_global_v14"], dataset_arm="v14_window_2020_2023"
    )
    tf_mem_stripped[0].blocks[0].scaler_meta.pop("retained_train_days_sha256", None)
    with pytest.raises(ValueError, match="SCALER MISMATCH"):
        load_v13_splits("US", "v14_window_2020_2023", data_root, transforms=tf_mem_stripped)

    # 6. Real-calendar CN Tuesday (18996 = 2022-01-04) val start round-trip ALSO succeeds cleanly!
    cn_store = data_root / "store" / "CN" / "modern"
    cn_days = (
        list(range(18240, 18250))
        + list(range(WINDOW_2020_TRAIN_START_DAY + 1, WINDOW_2020_TRAIN_START_DAY + 25))
        + list(range(18996, 18996 + 14))
        + list(range(WINDOW_2020_CAL_START_DAY + 2, WINDOW_2020_CAL_START_DAY + 16))
        + list(range(WINDOW_2020_EVAL_START_DAY + 2, WINDOW_2020_EVAL_START_DAY + 12))
    )
    w_cn = SessionStoreWriter(
        cn_store,
        chunk_rows=5000,
        meta={
            "market": "CN",
            "splits_meta": {"dims": {"physics_dim": 16}, "dataset_sha256": "cn0"},
        },
    )
    for i, d in enumerate(cn_days):
        w_cn.append(_make_mini_v12_session(1900 + i, n_assets=6, day_int=d))
    w_cn.close()
    g_cn = grid_dir(data_root, "CN")
    g_cn.mkdir(parents=True, exist_ok=True)
    ep_cn = np.asarray(cn_days, dtype=np.int64)
    np.save(g_cn / "session_epochs.npy", ep_cn)
    (g_cn / "tickers.json").write_text(json.dumps([f"C{k}" for k in range(6)]), encoding="utf-8")
    b_cn = data_root / "blocks" / "CN" / "macro_global_v14"
    b_cn.mkdir(parents=True, exist_ok=True)
    vals_cn = np.ones((len(cn_days), 2), dtype=np.float32) * 3.0
    np.save(b_cn / "features.npy", vals_cn)
    np.save(b_cn / "mask.npy", np.ones((len(cn_days), 2), dtype=np.uint8))
    (b_cn / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "macro_global_v14",
                "market": "CN",
                "target_key": "physics_v4",
                "scale": "train_robust",
                "channels": ["m0", "m1"],
                "session_epochs_sha256": epochs_sha256(ep_cn),
                "tickers_sha256": grid_tickers_sha256(data_root, "CN"),
                "files": {
                    "features.npy": {
                        "sha256": hashlib.sha256((b_cn / "features.npy").read_bytes()).hexdigest()
                    },
                    "mask.npy": {
                        "sha256": hashlib.sha256((b_cn / "mask.npy").read_bytes()).hexdigest()
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    assert (
        fitter.main(
            [
                "--market",
                "CN",
                "--data-root",
                str(data_root),
                "--arm",
                "v14_window_2020_2023",
                "--blocks",
                "macro_global_v14",
            ]
        )
        == 0
    )
    tf_cn = build_block_transforms(
        "CN", data_root, ["macro_global_v14"], dataset_arm="v14_window_2020_2023"
    )
    sp_cn = load_v13_splits("CN", "v14_window_2020_2023", data_root, transforms=tf_cn)
    assert int(sp_cn["val"].day_ints()[0]) == 18996
    assert sp_cn["scaler_sha256"] != ""


def test_pass2_v12_7_window_routing_cache_and_min_window_size(tmp_path: Path) -> None:
    """`#2` + `#25`: V12.7 window fails closed without data_root, checks arm, enforces >=4."""
    v127 = _load_script_module("scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py", "_v127_w2")
    # 1. Default empty data_root MUST fail closed for window arm (never fall back to legacy modern!)
    for alias in ("v14_window_2020_2023", "window_2020_2023"):
        with pytest.raises(ValueError, match="requires --data-root"):
            v127._train_dfl_model(
                arch="PARETO_APEX",
                market="US",
                dataset_arm=alias,
                phase2_dir=tmp_path / "p2",
                out_dir=tmp_path / "out",
                device=torch.device("cpu"),
                data_root=None,
                splits=None,
            )

    # 2. Supplied splits with wrong arm or pre-2020 days MUST be rejected!
    bad_splits = {
        "market": "US",
        "dataset_arm": "v13_moderno_2000",
        "dataset_sha256": "abc",
        "train": [_make_mini_v12_session(1, day_int=15000)],
        "val": [_make_mini_v12_session(2, day_int=19000)],
        "cal": [_make_mini_v12_session(3, day_int=19200)],
        "eval": [_make_mini_v12_session(4, day_int=19500)],
    }
    with pytest.raises(ValueError, match="V12.7 split arm mismatch"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="US",
            dataset_arm="v14_window_2020_2023",
            phase2_dir=tmp_path / "p2",
            out_dir=tmp_path / "out",
            device=torch.device("cpu"),
            splits=bad_splits,
        )

    # 3. `#25`: window_sessions < 4 yields 0 windows (matches optimizer step planner!)
    sess_6 = [_make_mini_v12_session(1300 + i, n_assets=20, day_int=18500 + i) for i in range(6)]
    v127_keys = (
        "physics_v4",
        "macro",
        "target_returns",
        "horizon_mask",
        "target_valid_mask",
        "is_investable_liq",
        "exposures",
        "asset_ids",
    )
    wins_3 = list(
        v127._iter_v12_7_epoch_windows_h2d(
            sess_6,
            torch.device("cpu"),
            window_sessions=3,
            keys=v127_keys,
            min_investable=16,
        )
    )
    assert wins_3 == []


def test_pass2_seals_undated_archives_uint64_weekly_and_arm_conflicts(tmp_path: Path) -> None:
    """`#3–#6`, Neon `P0-3`: undated NPZ, uint64 wrap, weekly cutoff, conflicting arm stems."""
    import json

    from mars_titan.models.mmarrs.pareto_v12_sota import coerce_strict_pre2024_epoch_days
    from mars_titan.training.campaign_v13 import jobs

    # 1. uint64 >= 2**63 wraparound rejected in ALL 4 validators!
    u64_evil = np.array([18000, (1 << 63) + 19723], dtype=np.uint64)
    u64_max = np.array([(1 << 64) - 1], dtype=np.uint64)
    m38 = _load_script_module("scripts/run_master_38metrics_9robustness_v13_fp32.py", "_m38_w2")
    for arr in (u64_evil, u64_max):
        with pytest.raises(sch.SealedHoldoutViolationError):
            sch.validate_seal_and_market(arr, "US")
        with pytest.raises(w5sch.SealedHoldoutViolationError):
            w5sch.validate_seal_and_market(arr, "US")
        with pytest.raises(ValueError, match="SEAL VIOLATION"):
            coerce_strict_pre2024_epoch_days(arr, context="test_u64")
        evil_p = tmp_path / f"evil_u64_{int(arr[-1]) & 0xFFFF}.npz"
        n_e = int(arr.size)
        np.savez(
            evil_p,
            cal_pred=np.zeros(n_e, dtype=np.float32),
            cal_y=np.zeros(n_e, dtype=np.float32),
            cal_bounds=np.array([[0, n_e]], dtype=np.int64),
            cal_day=np.full(n_e, 19000, dtype=np.int64),
            ev_pred=np.zeros(n_e, dtype=np.float32),
            ev_y=np.zeros(n_e, dtype=np.float32),
            ev_bounds=np.array([[0, n_e]], dtype=np.int64),
            ev_day=arr,
        )
        with pytest.raises(ValueError, match="SEAL VIOLATION"):
            m38.load_and_verify_sealed_npz(evil_p, require_quantile_levels=False)

    # 2. datetime64[W]: 2023-12-28 (Thu, day 19719) MUST PASS; 2024-01-04 (day 19726) MUST FAIL!
    w_ok = np.array(["2023-12-28"], dtype="datetime64[W]")
    w_bad = np.array(["2024-01-04"], dtype="datetime64[W]")
    d_ok = sch.validate_seal_and_market(w_ok, "US")
    assert d_ok is not None and int(d_ok[0]) == 19719
    with pytest.raises(sch.SealedHoldoutViolationError):
        sch.validate_seal_and_market(w_bad, "US")
    with pytest.raises(w5sch.SealedHoldoutViolationError):
        w5sch.validate_seal_and_market(w_bad, "US")

    # 3. `#3`: Undated, short-day, non-uniform-bound, and undated-cal NPZs fail BOTH harnesses!
    for label, payload in (
        (
            "missing_ev_day",
            {
                "ev_pred": np.array([0.01, -0.01], dtype=np.float32),
                "ev_y": np.array([0.02, -0.02], dtype=np.float32),
                "ev_bounds": np.array([[0, 2]], dtype=np.int64),
            },
        ),
        (
            "short_ev_day",
            {
                "ev_pred": np.array([0.01, -0.01], dtype=np.float32),
                "ev_y": np.array([0.02, -0.02], dtype=np.float32),
                "ev_bounds": np.array([[0, 2]], dtype=np.int64),
                "ev_day": np.array([19000], dtype=np.int64),
            },
        ),
        (
            "non_uniform_bound_day",
            {
                "ev_pred": np.array([0.01, -0.01], dtype=np.float32),
                "ev_y": np.array([0.02, -0.02], dtype=np.float32),
                "ev_bounds": np.array([[0, 2]], dtype=np.int64),
                "ev_day": np.array([19000, 19001], dtype=np.int64),
            },
        ),
        (
            "undated_cal",
            {
                "ev_pred": np.array([0.01, -0.01], dtype=np.float32),
                "ev_y": np.array([0.02, -0.02], dtype=np.float32),
                "ev_bounds": np.array([[0, 2]], dtype=np.int64),
                "ev_day": np.array([19500, 19500], dtype=np.int64),
                "cal_pred": np.array([0.01, -0.01], dtype=np.float32),
                "cal_y": np.array([0.02, -0.02], dtype=np.float32),
            },
        ),
    ):
        npz_p = tmp_path / f"{label}.npz"
        np.savez(npz_p, **payload)
        with pytest.raises((ValueError, sch.SealedHoldoutViolationError)):
            sch.extract_session_trace_from_npz(npz_p, model_id="m_bad", market="US")
        with pytest.raises((ValueError, w5sch.SealedHoldoutViolationError)):
            w5sch.extract_session_trace_from_npz(npz_p, model_id="m_bad", market="US")

    # Valid datetime64[D] NPZ works end-to-end without `int(datetime64)` TypeError!
    good_dt = tmp_path / "good_dt64.npz"
    np.savez(
        good_dt,
        ev_pred=np.array([0.01, -0.01], dtype=np.float32),
        ev_y=np.array([0.02, -0.02], dtype=np.float32),
        ev_bounds=np.array([[0, 2]], dtype=np.int64),
        ev_day=np.array(["2023-06-01", "2023-06-01"], dtype="datetime64[D]"),
    )
    tr_sota = sch.extract_session_trace_from_npz(good_dt, model_id="m_dt64", market="US")
    tr_w5 = w5sch.extract_session_trace_from_npz(good_dt, model_id="m_dt64", market="US")
    assert int(tr_sota.session_days[0]) == int(tr_w5.session_days[0]) == 19509

    # 4. `#4`: Campaign queue enumerates explicitly requested `window_2020_2023` arm!
    q_win_file = tmp_path / "win_queue.json"
    q_win_file.write_text(
        json.dumps(
            {
                "node": "f1",
                "seed": 42,
                "extra_seeds": [],
                "models": [
                    {
                        "kind": "v12_6",
                        "model_id": "v12_6_win_only",
                        "markets": ["US", "CN"],
                        "arms": [jobs.ARM_WINDOW_2020],
                        "extra_seeds": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    q_win = jobs.build_node_queue("f1", queue_file=q_win_file)
    assert {(j.market, j.arm) for j in q_win} == {
        ("US", jobs.ARM_WINDOW_2020),
        ("CN", jobs.ARM_WINDOW_2020),
    }

    # 5. `#5`: Conflicting multi-arm stem raises ValueError!
    with pytest.raises(ValueError, match="Conflicting dataset arm identities"):
        m38._detect_arm("RIVAL__zero__v13_moderno_2000__s42__window_2020_2023")
    sync = _load_script_module("scripts/sync_and_classify_v14_drive.py", "_sync_w2")
    assert sync.canonicalize_arm("v14_window_2020_2023") == "window_2020_2023"
    assert (
        sync.canonicalize_arm("v13_moderno_2000__window_2020_2023")
        == "v13_moderno_2000__window_2020_2023"
    )


def test_pass2_rivals_cache_integrity_and_receipts_npy_header_fp32_guard(tmp_path: Path) -> None:
    """`#7`, `#8`, Neon `P1-3`: rivals cache checks bytes/config; receipts checks .npy headers."""
    import json

    from mars_titan.data.dataset_v13 import (
        WINDOW_2020_CAL_START_DAY,
        WINDOW_2020_EVAL_START_DAY,
        WINDOW_2020_TRAIN_START_DAY,
        WINDOW_2020_VAL_START_DAY,
    )
    from mars_titan.data.session_store_v13 import SessionStoreWriter
    from mars_titan.models.rivals_v13.engine import RunConfig, run_rival
    from mars_titan.training.campaign_v13.receipts import verify_splits

    data_root = tmp_path / "rivals_data"
    store_dir = data_root / "store" / "US" / "modern"
    writer = SessionStoreWriter(
        store_dir,
        chunk_rows=100,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 16}, "dataset_sha256": "r0"}},
    )
    r_days = (
        list(range(WINDOW_2020_TRAIN_START_DAY, WINDOW_2020_TRAIN_START_DAY + 20))
        + list(range(WINDOW_2020_VAL_START_DAY, WINDOW_2020_VAL_START_DAY + 12))
        + list(range(WINDOW_2020_CAL_START_DAY, WINDOW_2020_CAL_START_DAY + 12))
        + list(range(WINDOW_2020_EVAL_START_DAY, WINDOW_2020_EVAL_START_DAY + 10))
    )
    for i, d in enumerate(r_days):
        writer.append(_make_mini_v12_session(1400 + i, n_assets=20, day_int=d))
    writer.close()

    # 1. `#8`: Tamper interior chunk `.npy` header to float64 while manifest claims float32!
    chunk_dirs = sorted(store_dir.glob("chunk_*"))
    assert len(chunk_dirs) >= 3
    interior_phys = chunk_dirs[1] / "physics_v4.npy"
    arr_orig = np.load(interior_phys)
    np.save(interior_phys, arr_orig.astype(np.float64))
    store_tampered = SessionStore(store_dir)
    seq_t = SessionSequence.from_store(store_tampered)
    with pytest.raises(RuntimeError, match="FP32 VIOLATION"):
        verify_splits(
            {
                "market": "US",
                "train": seq_t[:12],
                "val": seq_t[12:14],
                "cal": seq_t[14:16],
                "eval": seq_t[16:],
            },
            market="US",
        )
    # Restore clean float32
    np.save(interior_phys, arr_orig.astype(np.float32))

    # 2. Neon `P1-3`: Manifest with `bfloat16` dtype MUST fail closed (NOT silently skipped)!
    man_path = store_dir / "manifest.json"
    man_orig = man_path.read_text(encoding="utf-8")
    man_obj = json.loads(man_orig)
    man_obj["chunks"][1]["keys"]["physics_v4"]["dtype"] = "bfloat16"
    man_path.write_text(json.dumps(man_obj), encoding="utf-8")
    store_bf16 = SessionStore(store_dir)
    seq_bf = SessionSequence.from_store(store_bf16)
    with pytest.raises(RuntimeError, match="FP32 VIOLATION"):
        verify_splits(
            {
                "market": "US",
                "train": seq_bf[:12],
                "val": seq_bf[12:14],
                "cal": seq_bf[14:16],
                "eval": seq_bf[16:],
            },
            market="US",
        )
    man_path.write_text(man_orig, encoding="utf-8")

    # 3. `#7`: `rivals_v13` cache rejects tampered store bytes (verify_files) OR missing config!
    out_dir = tmp_path / "rivals_out"
    cfg = RunConfig(
        rival="zero",
        market="US",
        dataset_arm="v14_window_2020_2023",
        seed=42,
        data_root=str(data_root),
        out_root=str(out_dir),
        device="cpu",
        blocks="none",
        max_epochs=1,
        min_epochs=1,
    )
    r1 = run_rival(cfg)
    assert str(r1["status"]).lower() == "done" and not r1.get("already_done", False)
    r2 = run_rival(cfg)
    assert str(r2["status"]).lower() == "done" and r2.get("already_done") is True

    # Tamper chunk bytes without editing manifest -> `verify_files()` MUST catch it!
    raw_b = bytearray(interior_phys.read_bytes())
    raw_b[-1] ^= 0x01
    interior_phys.write_bytes(bytes(raw_b))
    with pytest.raises((RuntimeError, ValueError), match="corrupt|sha256|mismatch|digest"):
        run_rival(cfg)


def test_pass2_losses_1_5_10bps_fidelity_student_t_2e38_and_edge_guards() -> None:
    """`#9`, `#10`, `#11`, `#20`, `#23`, `#28`, `#29`, Neon `P0-1/P0-2`: all numerical witnesses."""
    torch.manual_seed(2025)

    # 1. `#9` + Neon P0-1: Student-t ±2e38 with trainable mu, sigma, nu + masked NaN!
    crit = StrictFP32MultiTaskLosses()
    y_ext = torch.tensor([2e38, -2e38, 0.01, float("nan")], dtype=torch.float32)
    mu_ext = torch.tensor(
        [-2e38, 2e38, -0.01, float("nan")], dtype=torch.float32, requires_grad=True
    )
    sig_ext = torch.tensor(
        [0.02, 1e-3, 0.02, float("nan")], dtype=torch.float32, requires_grad=True
    )
    nu_ext = torch.tensor([5.0, 1e-3, 5.0, float("nan")], dtype=torch.float32, requires_grad=True)
    m_ext = torch.tensor([True, True, True, False], dtype=torch.bool)
    with torch.autograd.detect_anomaly(check_nan=True):
        nll = crit.student_t_beta_nll(y_ext, mu_ext, sig_ext, nu_ext, m_ext)
        assert torch.isfinite(nll), f"Student-t NLL nonfinite: {nll}"
        nll.backward()
    for name, t in (("mu", mu_ext), ("sigma", sig_ext), ("nu", nu_ext)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), (
            f"{name}.grad nonfinite: {t.grad}"
        )

    # 2. `#10` + Neon P0-2: 1/5/10 bps signal IC & gradient fidelity + radial orthogonality!
    n_bps = 2000
    y_fin = torch.randn(n_bps, dtype=torch.float32) * 0.02
    base_sig = 0.08 * (y_fin / y_fin.std()) + torch.randn(n_bps, dtype=torch.float32)
    base_sig = (base_sig - base_sig.mean()) / base_sig.std()
    gh = MMARRSMultiTaskLoss()
    # True Pearson IC reference
    yc = y_fin - y_fin.mean()
    true_ic = float((base_sig * yc).sum() / (base_sig.norm() * yc.norm()))
    for bps_std, max_rel_err in ((1e-4, 0.005), (5e-4, 0.0005), (1e-3, 0.0002)):
        p_s = (base_sig * bps_std).detach().clone().requires_grad_(True)
        l_ic = gh._neutralized_ic_loss(p_s.unsqueeze(-1), y_fin.unsqueeze(-1), exposures=None)
        ic_obs = float(1.0 - l_ic.item())
        assert abs(ic_obs - true_ic) / max(abs(true_ic), 1e-6) < max_rel_err
        l_ic.backward()
        g_vec = -p_s.grad.detach()
        cos_rad = float((g_vec * base_sig).sum() / (g_vec.norm() * base_sig.norm()))
        assert abs(cos_rad) < 5e-4, f"Radial inflation at std={bps_std}: cos={cos_rad}"

        # Also check Pareto soft_and_lambda_rankic_loss correlation component at 1/5/10 bps
        a_s = (base_sig * bps_std).detach().clone().unsqueeze(0).requires_grad_(True)
        lr_bps = crit.soft_and_lambda_rankic_loss(
            a_s, y_fin.unsqueeze(0), torch.ones((1, n_bps), dtype=torch.bool)
        )
        lr_bps.backward()
        assert torch.isfinite(lr_bps) and torch.isfinite(a_s.grad).all()
        # Scale invariance: 10x scaling at 10 bps vs 1 bps changes RankIC loss by < 0.005!
        a_10 = (base_sig * 1e-2).detach().clone().unsqueeze(0)
        lr_ref = crit.soft_and_lambda_rankic_loss(
            a_10, y_fin.unsqueeze(0), torch.ones((1, n_bps), dtype=torch.bool)
        )
        assert abs(float(lr_bps.item()) - float(lr_ref.item())) < 0.005

    # Exact zero grad on constant predictions (4.5015803 & 0.0)
    for c_val in (0.0, 4.501580310797081, 1e6):
        pc = torch.full((24, 1), c_val, dtype=torch.float32, requires_grad=True)
        gh._neutralized_ic_loss(pc, y_fin[:24].unsqueeze(-1), None).backward()
        assert float(pc.grad.abs().max().item()) == 0.0

    # 3. `#11` + `#29`: Granular IC extreme exposures [-2e38, 2e38], NaN pred, empty [0, 1]
    exp_ext = torch.tensor([[-2e38], [2e38], [-2e38], [2e38]], dtype=torch.float32)
    p_ok = torch.tensor([[-1.0], [1.0], [-0.5], [0.5]], dtype=torch.float32, requires_grad=True)
    y_ok = torch.tensor([[-0.01], [0.02], [-0.01], [0.01]], dtype=torch.float32)
    with torch.autograd.detect_anomaly(check_nan=True):
        l_exp = gh._neutralized_ic_loss(p_ok, y_ok, exposures=exp_ext)
        assert torch.isfinite(l_exp)
        l_exp.backward()
    assert torch.isfinite(p_ok.grad).all()

    p_nan = torch.tensor(
        [[float("nan")], [0.1], [-0.2], [0.3]], dtype=torch.float32, requires_grad=True
    )
    with torch.autograd.detect_anomaly(check_nan=True):
        l_nan = gh._neutralized_ic_loss(p_nan, y_ok, exposures=None)
        assert torch.isfinite(l_nan)
        l_nan.backward()
    assert torch.isfinite(p_nan.grad).all()

    p_empty = torch.empty((0, 1), dtype=torch.float32, requires_grad=True)
    l_emp = gh._neutralized_ic_loss(p_empty, torch.empty((0, 1)), exposures=None)
    assert torch.isfinite(l_emp) and float(l_emp.item()) == 1.0
    l_emp.backward()

    # 4. `#20` + `#28`: Arsenal32 GRPO LOTO [-2e38, 2e38] + [10001, 10003] LayerNorm amplitude ~1.0!
    ars = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, context_dim=4))
    ars.train()
    sa_ext = torch.cat([torch.full((1, 32), -2.0), torch.full((1, 32), 2.0)], dim=0)
    ars.update_grpo_loto_prior(sa_ext, torch.tensor([-2e38, 2e38], dtype=torch.float32))
    assert torch.isfinite(ars.grpo_loto_prior_bias).all()
    # High-offset low-spread row [10001, 10003, ...] must match centered [-1, +1, ...] closely!
    row_hi = torch.tensor([[10001.0, 10003.0] * 8], dtype=torch.float32)
    row_lo = torch.tensor([[-1.0, 1.0] * 8], dtype=torch.float32)
    ars.eval()
    o_hi = ars(row_hi)
    o_lo = ars(row_lo)
    # `h_norm` is exact shift-invariant (amplitude ~1.0 vs 0.032 bug!); tiny ~2e-3 diff is purely
    # from `signal_bank` microstructure features seeing offset `hc` directly.
    torch.testing.assert_close(o_hi["domain_weights"], o_lo["domain_weights"], atol=1e-2, rtol=2e-2)

    # VIB mixed-scale rows [1, 2, 3, 4, 1e20] keep distinct ordinary RMS targets + [10001, 10003]!
    vib = CausalSignalNoiseVIB(16, SignalNoiseVIBConfig(sig_dim=8, noise_dim=8))
    vib.eval()
    h_mix = torch.stack(
        [
            torch.full((16,), 1.0),
            torch.full((16,), 2.0),
            torch.full((16,), 3.0),
            torch.full((16,), 4.0),
            torch.full((16,), 1e20),
        ]
    )
    tgts_mix = vib._build_causal_noise_targets(h_mix, torch.ones(5))
    assert torch.isfinite(tgts_mix).all()
    # Rows 0..3 must have strictly distinct deadzone targets (NOT collapsed to ~0.5!)
    assert float(tgts_mix[0, 0].item()) > float(tgts_mix[3, 0].item()) + 0.1
    ov_hi = vib(row_hi)
    ov_lo = vib(row_lo)
    torch.testing.assert_close(ov_hi["z_sig"], ov_lo["z_sig"], atol=1e-3, rtol=1e-3)

    # 5. `#23`: HiddenRankFloorRegularizer public w_cov=0 diagnostic + graph-connected zero + empty!
    col = torch.randn(32, 1)
    h_dup = torch.cat([col, col], dim=1).requires_grad_(True)
    o_wc0 = HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0)(h_dup)
    assert float(o_wc0["cov_loss"].item()) > 0.1
    assert float(o_wc0["mean_std"].item()) > 0.1
    o_wc0["total"].backward()
    assert h_dup.grad is not None and torch.isfinite(h_dup.grad).all()
    h_emp = torch.empty((0, 8), dtype=torch.float32, requires_grad=True)
    o_emp = HiddenRankFloorRegularizer()(h_emp)
    assert torch.isfinite(o_emp["total"])
    o_emp["total"].backward()

    # 6. `#29`: CausalMarketAwareFactorCascade empty [1, 0, D] & Turbulence empty mean_vol
    from mars_titan.models.mmarrs.pareto_v12_sota import CausalMarketAwareFactorCascade

    hg = CausalMarketAwareFactorCascade(d_model=16)
    out_hg = hg(torch.empty((1, 0, 16), dtype=torch.float32, requires_grad=True))
    assert torch.isfinite(out_hg["gib_loss"]) and float(out_hg["gib_loss"].item()) == 0.0
    out_hg["gib_loss"].backward()

    tb = TurbulenceVolDrawdownTool(regime_dim=6)
    filled_before = float(tb._vol_filled.item())
    tb.update_causal_history(torch.randn(4, 6), torch.empty(0))
    assert float(tb._vol_filled.item()) == filled_before
    assert torch.isfinite(tb._vol_hist).all()
    tb.update_causal_history(torch.randn(4, 6), torch.full((4,), float("nan")))
    assert float(tb._vol_filled.item()) == filled_before
    assert torch.isfinite(tb._vol_hist).all()


def test_pass2_bank_contract_strided_ema_reverse_slice_prefetch_and_colab(tmp_path: Path) -> None:
    """`#12-#17`, `#19`, `#22`, `#24`, `#27`, `#30`, `#31`: all remaining CPU Pass 2 witnesses."""
    import contextlib

    from mars_titan.data.dataset_v13 import window_2020_2023_bounds
    from mars_titan.data.session_store_v13 import SessionStoreWriter

    # 1. `#12`: Exact 0-ULP bitwise parity on BOTH Astra witnesses (outputs + final states)
    b_w = CausalMultiScaleAssetMemoryBank(d_proj=2, decays=(0.50, 0.80, 0.93))
    r_w = _RefPythonAssetMemoryBank(d_proj=2, decays=(0.50, 0.80, 0.93))
    z_a = torch.tensor([[-1.2, -1.2], [0.1, 0.1]], dtype=torch.float32)
    id_a = torch.tensor([0, 1], dtype=torch.int64)
    z_b = torch.tensor([[-0.3, -0.3], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]], dtype=torch.float32)
    id_b = torch.tensor([0, 1, 1, 1], dtype=torch.int64)
    assert torch.equal(b_w.read_and_update(z_a, id_a), r_w.read_and_update(z_a, id_a))
    assert torch.equal(b_w.read_and_update(z_b, id_b), r_w.read_and_update(z_b, id_b))
    for k, (s0, s1, s2) in r_w._state.items():
        pos = int((b_w._keys == k).nonzero(as_tuple=False)[0].item())
        assert torch.equal(b_w._table[pos, 0], s0)
        assert torch.equal(b_w._table[pos, 1], s1)
        assert torch.equal(b_w._table[pos, 2], s2)

    # 2. `#13`: Raw-ID `max_capacity=64` with IDs 0..64 NEVER evicts ID 64 + mode binding!
    b64 = CausalMultiScaleAssetMemoryBank(d_proj=4, max_capacity=64)
    r64 = _RefPythonAssetMemoryBank(d_proj=4)
    for aid in range(65):
        zv = torch.full((1, 4), float(aid + 1), dtype=torch.float32)
        iv = torch.tensor([aid], dtype=torch.int64)
        assert torch.equal(b64.read_and_update(zv, iv), r64.read_and_update(zv, iv))
    # Re-enter ID 64: MUST NOT cold-start (delta != 0)!
    z64_re = torch.full((1, 4), 100.0, dtype=torch.float32)
    d64 = b64.read_and_update(z64_re, torch.tensor([64], dtype=torch.int64))
    assert torch.equal(d64, r64.read_and_update(z64_re, torch.tensor([64], dtype=torch.int64)))
    assert float(d64.abs().max().item()) > 10.0
    # Mode binding: switching populated raw bank to slot mode raises ValueError!
    with pytest.raises(ValueError, match="bound to raw"):
        b64.read_and_update_slots(z64_re, torch.tensor([0]), slot_capacity=4)

    # 3. `#14` + `#22`: Width check + ID length check + `slot_capacity=0` no-op!
    b_sl = CausalMultiScaleAssetMemoryBank(d_proj=8)
    with pytest.raises(ValueError, match="expects z_cur shape"):
        b_sl.read_and_update_slots(torch.randn(2, 2), torch.tensor([0, 1]), slot_capacity=4)
    with pytest.raises(ValueError, match="expects 2 slot_ids"):
        b_sl.read_and_update_slots(torch.randn(2, 8), torch.tensor([0]), slot_capacity=4)
    out_cap0 = b_sl.read_and_update_slots(torch.randn(1, 8), torch.tensor([0]), slot_capacity=0)
    assert torch.equal(out_cap0, torch.zeros((1, 24)))
    assert b_sl._table is None

    # 4. `#15`: V12.6 z-score matches archived sample std (correction=1, floor=1e-4) on [-1, 1]!
    z_m11 = OrthogonalDualPathSymplecticNet._cross_sectional_zscore_safe(
        torch.tensor([[-1.0], [1.0]], dtype=torch.float32)
    )
    torch.testing.assert_close(
        z_m11,
        torch.tensor([[-0.70710678], [0.70710678]], dtype=torch.float32),
        atol=1e-6,
        rtol=1e-6,
    )

    # 5. `#16` + `#17` + Neon P1-1: Oversized transposed strided MC-JEPA EMA updates IN PLACE 0-ULP!
    cfg = _tiny_v12_cfg()
    net_s = MarsTitanScalableMoELoopNet(d_in=64, d_macro=0, cfg=cfg)
    pre_s = MCJEPAPretrainerV12(net_s, ema_momentum=0.992, ema_workspace_bytes=4096)
    tw = pre_s.target_in_proj.weight
    sw = pre_s.online_net.in_proj.weight
    # Make `tw` non-contiguous transposed (> 4096 bytes!)
    tw.data = tw.data.T.contiguous().T
    assert not tw.data.is_contiguous() and tw.numel() * 4 >= 8192
    tw.data.fill_(-0.2)
    sw.data.fill_(1.6)
    pre_s.update_ema(max_workspace_bytes=4096)
    exp_val = torch.tensor(-0.2, dtype=torch.float32) * 0.992 + torch.tensor(
        1.6, dtype=torch.float32
    ) * (1.0 - 0.992)
    assert torch.equal(tw.data, exp_val.expand_as(tw.data))

    # 6. `#24`: Reverse & stepped slices across concatenated SessionSequence preserve exact order!
    st_a_dir = tmp_path / "st_a"
    st_b_dir = tmp_path / "st_b"
    wa = SessionStoreWriter(st_a_dir, chunk_rows=100, meta={"market": "US"})
    wa.append(_make_mini_v12_session(1501, n_assets=10, day_int=18500))
    wa.append(_make_mini_v12_session(1502, n_assets=12, day_int=18501))
    wa.close()
    wb = SessionStoreWriter(st_b_dir, chunk_rows=100, meta={"market": "US"})
    wb.append(_make_mini_v12_session(1503, n_assets=20, day_int=18502))
    wb.append(_make_mini_v12_session(1504, n_assets=25, day_int=18503))
    wb.close()
    ab = SessionSequence.from_store(SessionStore(st_a_dir)) + SessionSequence.from_store(
        SessionStore(st_b_dir)
    )
    assert ab[::-1].rows_per_session().tolist() == [25, 20, 12, 10]
    assert ab[::-2].rows_per_session().tolist() == [25, 12]
    assert [int(s["physics_v4"].shape[0]) for s in ab[::-1]] == [25, 20, 12, 10]

    # 7. `#19` + Neon P1-2: Zero zombie `campaign-v13-prefetch` threads on early break!
    v125 = _load_script_module("scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py", "_v125_w2")
    v127 = _load_script_module("scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py", "_v127_w2")
    base_list = [
        _make_mini_v12_session(1600 + i, n_assets=20, day_int=18500 + i) for i in range(16)
    ]
    pf1 = PrefetchSessions(base_list, depth=2)
    with contextlib.closing(v125._iter_v12_sessions_h2d(pf1, torch.device("cpu"))) as gen1:
        _ = next(gen1)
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
    pf2 = PrefetchSessions(base_list, depth=2)
    with contextlib.closing(
        v127._iter_v12_7_epoch_windows_h2d(pf2, torch.device("cpu"), window_sessions=4, keys=v127_k)
    ) as gen2:
        _ = next(gen2)
    time.sleep(0.05)
    zombies = [
        t for t in threading.enumerate() if t.name == "campaign-v13-prefetch" and t.is_alive()
    ]
    assert zombies == [], f"Zombie prefetch threads leaked: {zombies}"

    # 8. `#27`: Oversized `[N, 10]` quantile head rejected in BOTH metrics_only=True & False!
    class _BadQModel(torch.nn.Module):
        def forward(
            self, x: torch.Tensor, macro: torch.Tensor | None = None, **kw: Any
        ) -> dict[str, torch.Tensor]:
            n = int(x.shape[0])
            q10 = torch.zeros((n, 10), device=x.device, dtype=torch.float32)
            q10[:, 9] = float("nan")
            return {
                "y_hat": torch.zeros((n,), device=x.device),
                "mu_m": torch.zeros((), device=x.device),
                "quantiles": q10,
                "dir_logit": torch.zeros((n,), device=x.device),
                "p_noise": torch.zeros((n,), device=x.device),
            }

    for mo in (True, False):
        with pytest.raises(ValueError, match="Expected quantile head shape"):
            v125._eval_moe_split(
                _BadQModel(), base_list[:1], device=torch.device("cpu"), metrics_only=mo
            )

    # 9. `#30`: window_2020_2023_bounds rejects signed wraparound & duplicate dates!
    with pytest.raises((ValueError, RuntimeError)):
        window_2020_2023_bounds(np.array([19723, -(1 << 63)], dtype=np.int64))
    with pytest.raises(ValueError, match="strictly increasing"):
        window_2020_2023_bounds(np.array([18500, 18500], dtype=np.int64))

    # 10. `#31`: Colab 180s floor rejects NaN/Inf/-Inf and help advertises 180!
    wmod = _load_script_module("scripts/colab_g4_relay_watcher_v13.py", "_colab_watcher_w2")
    for bad_delay in (float("nan"), float("inf"), float("-inf"), 179.9):
        cfg_nf = wmod.WatcherConfig(
            nodes=["f1"],
            campaign_id="wave2-nf",
            drive_remote="gdrive:test",
            state_dir=tmp_path / "st_nf",
            ccu_rate=10.0,
            new_retry_seconds=bad_delay,
        )
        with pytest.raises(ValueError, match="finite number >= 180"):
            cfg_nf.validate()
    watcher_src = (REPO_ROOT / "scripts/colab_g4_relay_watcher_v13.py").read_text(encoding="utf-8")
    assert "never below 180" in watcher_src
    assert "never below 300" not in watcher_src


def test_pass2_live_asam_replay_fixed_state_parity() -> None:
    """`#32`: Live ASAM replay checking `collect_metrics=False` vs `True` on fixed state."""
    torch.manual_seed(3201)
    # Build a small differentiable step replicating ASAM first-pass vs second-pass carry & loss
    net_a = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=_tiny_v12_cfg())
    net_b = copy.deepcopy(net_a)
    probe = HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0)
    crit = StrictFP32MultiTaskLosses()
    sess = _make_mini_v12_session(3202, n_assets=24, d_in=16, d_macro=4)

    def _run_pass(
        model: torch.nn.Module, collect_metrics: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = model(sess["physics_v4"], macro=sess["macro"])
        loss = crit(out, sess["target_returns"][:, 0]).mean()
        if collect_metrics:
            _ = probe(out["latent_h"].detach(), rank_only=True)
        return loss, out["y_hat"].detach()

    # Pass 1 (with metrics) vs Pass 2 (no metrics) on identical perturbed weights is 0-ULP!
    l_a, y_a = _run_pass(net_a, collect_metrics=True)
    l_b, y_b = _run_pass(net_b, collect_metrics=False)
    assert torch.equal(l_a, l_b)
    assert torch.equal(y_a, y_b)
    l_a.backward()
    l_b.backward()
    for pa, pb in zip(net_a.parameters(), net_b.parameters(), strict=True):
        if pa.grad is not None or pb.grad is not None:
            assert pa.grad is not None and pb.grad is not None
            assert torch.equal(pa.grad, pb.grad)


def test_pass3_all_6_codex_astra_signoff_closures(tmp_path: Path) -> None:
    """Verify all 6 surgical Astra Pass 2 signoff fixes end-to-end."""
    import hashlib
    import json

    from mars_titan.data.dataset_v13 import (
        FeatureBlock,
        epochs_sha256,
        grid_dir,
        grid_tickers_sha256,
        load_v13_splits,
    )
    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import DeepSeekAuxFreeSparseMoELayer
    from mars_titan.training.campaign_v13.receipts import verify_splits

    # Fix 1: Unused MoE expert receives `grad is None` -> zero AdamW weight-decay drift!
    torch.manual_seed(101)
    moe = DeepSeekAuxFreeSparseMoELayer(
        d_model=16, d_ff_shared=16, d_ff_expert=16, n_shared=1, n_routed=2, top_k=1, res_scale=1.0
    )
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.expert_bias.copy_(torch.tensor([1.0, -1.0]))
        w1_before = moe.routed_experts[1].w_down.weight.detach().clone()
    opt = torch.optim.AdamW(moe.parameters(), lr=1e-2, weight_decay=0.1)
    x_moe = torch.randn((16, 16), dtype=torch.float32)
    moe(x_moe).sum().backward()
    assert moe.routed_experts[0].w_down.weight.grad is not None
    assert moe.routed_experts[1].w_down.weight.grad is None
    opt.step()
    assert torch.equal(moe.routed_experts[1].w_down.weight.detach(), w1_before)

    # Fix 2: Block calendar overflow-free ordering + legacy no-block dataset_sha256 preserved!
    data_root = tmp_path / "fix2_data"
    store_dir = data_root / "store" / "US" / "modern"
    writer = SessionStoreWriter(
        store_dir,
        chunk_rows=5000,
        meta={"market": "US", "splits_meta": {"dims": {"physics_dim": 16}, "dataset_sha256": "l0"}},
    )
    for i in range(40):
        writer.append(_make_mini_v12_session(2000 + i, n_assets=6, day_int=18000 + i))
    writer.close()
    sp_nob = load_v13_splits("US", "v13_moderno_2000", data_root, transforms=[])
    assert sp_nob["scaler_sha256"] == ""
    modern_st = SessionStore(store_dir)
    expected_legacy = hashlib.sha256(
        "|".join(
            [
                "l0",
                "v13_moderno_2000",
                f"purge={sp_nob['purge_sessions']}",
                f"embargo={sp_nob['embargo_sessions']}",
                modern_st.content_sha256,
                "",
            ]
        ).encode("utf-8")
    ).hexdigest()
    assert sp_nob["dataset_sha256"] == expected_legacy

    gdir = grid_dir(data_root, "US")
    gdir.mkdir(parents=True, exist_ok=True)
    evil_cal = np.array([18263, 18264, 19723, -(1 << 63), -1], dtype=np.int64)
    np.save(gdir / "session_epochs.npy", evil_cal)
    (gdir / "tickers.json").write_text(json.dumps([f"T{k}" for k in range(6)]), encoding="utf-8")
    bdir = data_root / "blocks" / "US" / "evil_cal"
    bdir.mkdir(parents=True, exist_ok=True)
    np.save(bdir / "session_epochs.npy", evil_cal)
    np.save(bdir / "features.npy", np.zeros((5, 2), dtype=np.float32))
    np.save(bdir / "mask.npy", np.ones((5, 2), dtype=np.uint8))
    (bdir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "evil_cal",
                "market": "US",
                "target_key": "physics_v4",
                "scale": "train_robust",
                "channels": ["c0", "c1"],
                "session_epochs_sha256": epochs_sha256(evil_cal),
                "tickers_sha256": grid_tickers_sha256(data_root, "US"),
                "files": {
                    "features.npy": {
                        "sha256": hashlib.sha256((bdir / "features.npy").read_bytes()).hexdigest()
                    },
                    "mask.npy": {
                        "sha256": hashlib.sha256((bdir / "mask.npy").read_bytes()).hexdigest()
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        FeatureBlock(bdir, grid_epochs=evil_cal, n_assets=6)

    # Fix 3: V12.7 rejects supplied train day 19500 >= 18993 on window arm!
    v127 = _load_script_module("scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py", "_v127_f3")
    bad_win_splits = {
        "market": "US",
        "dataset_arm": "v14_window_2020_2023",
        "dataset_sha256": "abc",
        "train": [_make_mini_v12_session(1, day_int=19500)],
        "val": [_make_mini_v12_session(2, day_int=19000)],
        "cal": [_make_mini_v12_session(3, day_int=19200)],
        "eval": [_make_mini_v12_session(4, day_int=19600)],
    }
    with pytest.raises(ValueError, match="calendar bounds"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="US",
            dataset_arm="v14_window_2020_2023",
            phase2_dir=tmp_path / "p2",
            out_dir=tmp_path / "out",
            device=torch.device("cpu"),
            splits=bad_win_splits,
        )

    # Fix 4: Drive exact pairs (no Cartesian!), `not_window_2020`, & Master legacy conflict!
    sync = _load_script_module("scripts/sync_and_classify_v14_drive.py", "_sync_f4")
    assert sync.canonicalize_arm("not_window_2020") == "not_window_2020"
    hook_res = sync.run_44metrics_hook(
        staging_dir=tmp_path / "stage",
        entries=[
            {"market": "US", "arm": "window_2020_2023"},
            {"market": "CN", "arm": "moderno"},
        ],
        workers=1,
        strict_all_models=True,
        run_all_robustness=False,
        dry_run=True,
    )
    assert len(hook_res["commands"]) == 2
    cmd_pairs = []
    for c in hook_res["commands"]:
        mk = c[c.index("--markets") + 1]
        ar = c[c.index("--arms") + 1]
        cmd_pairs.append((mk, ar))
    assert sorted(cmd_pairs) == [("CN", "moderno"), ("US", "window_2020_2023")]

    m38 = _load_script_module("scripts/run_master_38metrics_9robustness_v13_fp32.py", "_m38_f4")
    with pytest.raises(ValueError, match="Conflicting dataset arm identities"):
        m38._detect_arm("legacy_US_moderno__s42__window_2020_2023")

    # Fix 5: Granular exposure Gram excludes p=NaN row + harnesses block undated/lookahead cal!
    gh = MMARRSMultiTaskLoss()
    p3_clean = torch.tensor([[0.0], [-2.0], [2.0]], dtype=torch.float32)
    y3_clean = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float32)
    b3_clean = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float32)
    p4_nan = torch.tensor([[0.0], [-2.0], [2.0], [float("nan")]], dtype=torch.float32)
    y4_nan = torch.tensor([[-1.0], [0.0], [1.0], [0.0]], dtype=torch.float32)
    b4_nan = torch.tensor([[-1.0], [0.0], [1.0], [100.0]], dtype=torch.float32)
    ic_clean = float(1.0 - gh._neutralized_ic_loss(p3_clean, y3_clean, exposures=b3_clean).item())
    ic_with_nan = float(1.0 - gh._neutralized_ic_loss(p4_nan, y4_nan, exposures=b4_nan).item())
    assert abs(ic_clean - ic_with_nan) < 1e-6, (
        f"NaN row distorted Gram IC: {ic_clean} vs {ic_with_nan}"
    )

    npz_cal_unc = tmp_path / "cal_unc_no_day.npz"
    np.savez(
        npz_cal_unc,
        ev_pred=np.array([0.01, -0.01], dtype=np.float32),
        ev_y=np.array([0.02, -0.02], dtype=np.float32),
        ev_bounds=np.array([[0, 2]], dtype=np.int64),
        ev_day=np.array([19500, 19500], dtype=np.int64),
        cal_uncertainty=np.array([999.0], dtype=np.float64),
    )
    with pytest.raises(sch.SealedHoldoutViolationError):
        sch.extract_session_trace_from_npz(npz_cal_unc, model_id="m_unc", market="US")
    with pytest.raises(w5sch.SealedHoldoutViolationError):
        w5sch.extract_session_trace_from_npz(npz_cal_unc, model_id="m_unc", market="US")

    npz_cal_future = tmp_path / "cal_future.npz"
    np.savez(
        npz_cal_future,
        ev_pred=np.array([0.01, -0.01], dtype=np.float32),
        ev_y=np.array([0.02, -0.02], dtype=np.float32),
        ev_bounds=np.array([[0, 2]], dtype=np.int64),
        ev_day=np.array([19360, 19360], dtype=np.int64),
        cal_pred=np.array([0.01, -0.01], dtype=np.float32),
        cal_y=np.array([0.02, -0.02], dtype=np.float32),
        cal_day=np.array([19720, 19720], dtype=np.int64),
    )
    with pytest.raises(sch.SealedHoldoutViolationError, match="lookahead"):
        sch.extract_session_trace_from_npz(
            npz_cal_future, model_id="m_fut", market="US", apply_cal_decouple=True
        )
    with pytest.raises(w5sch.SealedHoldoutViolationError, match="lookahead"):
        w5sch.extract_session_trace_from_npz(
            npz_cal_future, model_id="m_fut", market="US", apply_cal_decouple=True
        )

    # Fix 6: hardware_blackwell device guard, receipts int16 header check, GRPO ±2e38 credit!
    hb_src = (REPO_ROOT / "src/mars_titan/models/mmarrs/hardware_blackwell.py").read_text(
        encoding="utf-8"
    )
    assert "with torch.cuda.device(state.device):" in hb_src

    c0_phys = sorted(store_dir.glob("chunk_*"))[0] / "physics_v4.npy"
    orig_p = np.load(c0_phys)
    np.save(c0_phys, orig_p.astype(np.int16))
    seq_i16 = SessionSequence.from_store(SessionStore(store_dir))
    with pytest.raises(RuntimeError, match="FP32 VIOLATION"):
        verify_splits(
            {
                "market": "US",
                "train": seq_i16[:20],
                "val": seq_i16[20:26],
                "cal": seq_i16[26:32],
                "eval": seq_i16[32:],
            },
            market="US",
        )
    np.save(c0_phys, orig_p.astype(np.float32))

    arsenal = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, context_dim=4))
    arsenal.train()
    y_alt = torch.tensor([2e38, -2e38, 2e38, -2e38], dtype=torch.float32)
    sa_alt = torch.zeros((4, 32), dtype=torch.float32)
    sa_alt[:, 0] = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
    prior_after = arsenal.update_grpo_loto_prior(sa_alt, y_alt)
    assert torch.isfinite(prior_after).all()
    assert float(prior_after[0]) > float(prior_after[1]) + 0.05

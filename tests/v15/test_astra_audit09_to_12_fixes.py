"""Permanent Red-Green verification suite for GPT-6.3 Astra Turn-1 AUDIT-09..12, H3, P0-3 & P0-6.

Covers (strictly CPU-only, IEEE-754 FP32 / FP64, zero Mode B):
- AUDIT-09: HolographicBrain3L regime_vec FiLM NaN gradient isolation on invalid FM-8 / absent rows.
- AUDIT-10: HRRModernHopfieldMemory._SO2UnitPairFP64Fn exact tangent backward (x=2^-90, y=2^-120).
- AUDIT-11: ET-BLoM _FM8IsolatedLandmarkCrossAttn legal int64 PIDs >= 2^62-1 (up to 2^63-1)
            AND static CUDA >128 distinct partition group capacity (zero fallback collapse).
- AUDIT-12: HRRModernHopfieldMemory._encode_key extreme finite FP32 magnitude (3e38) survival.
- H3:       Static AST verification of producer-stream `wait_stream(current_stream)` before
            every private CUDA stream launch in `lean_track_a_gpu_engine.py`.
- P0-3:     `lean_track_a_gpu_engine.sft_loss_canonical` permanent `curr_ids`/`prev_ids` turnover
            and `H1` as-of weight mask under `use_bugfix_metrics_v2=True` (+ `0-ULP` default OFF).
- P0-6:     `lean_track_a_gpu_engine.run_eager_trajectory` deferred branchless `w_prev`/`prev_ids`
            commit strictly after `found_inf` check (rejected step leaves `w_prev` & `prev_ids`
            bit-for-bit untouched even when forward `w_next` is finite!).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from mars_titan.models.mmarrs import hypergraph_hrr as H
from mars_titan.v15.tier_b import v15_expert_tied_block_loop as E

_LEAN_ENGINE_PATH = Path(
    "/mnt/c/Users/GonzaloGarcíaLama/.gemini/antigravity-cli/brain/"
    "56dc1768-b09b-4d04-8b7a-8f8d9be16d50/scratch/lean_track_a_gpu_engine.py"
)


def _load_lean_engine() -> Any:
    if not _LEAN_ENGINE_PATH.exists():
        pytest.skip("Coordinator scratch lean_track_a_gpu_engine.py unavailable")
    scratch_dir = str(_LEAN_ENGINE_PATH.parent)
    if scratch_dir not in sys.path:
        sys.path.insert(0, scratch_dir)
    spec = importlib.util.spec_from_file_location("_lean_track_a_audit_mod", _LEAN_ENGINE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_audit09_pad_fm8_and_absent_regime_cannot_poison_film_or_readback() -> None:
    """AUDIT-09 (T09): Invalid FM-8 or all-absent rows with NaN regime_vec produce finite grads."""
    torch.manual_seed(7)
    mod = H.HolographicBrain3L(4, regime_dim=1)

    def _identity(x: torch.Tensor, **_kw: object) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return x, {"incidence_entropy": x.new_zeros(())}

    # Case A: invalid FM-8 partition (-1) with NaN regime_vec
    with patch.object(mod.hypergraph_l2, "forward", side_effect=_identity):
        x = torch.randn(2, 5, 4, requires_grad=True)
        mask = torch.ones(2, 5, dtype=torch.bool)
        reg = torch.tensor([[0.25], [math.nan]], dtype=torch.float32)
        pids = torch.tensor([1, -1], dtype=torch.int64)
        y, _ = mod(x, mask, regime_vec=reg, fm8_partition_ids=pids)
        assert torch.isfinite(y).all()
        assert torch.equal(y[1], torch.zeros_like(y[1]))
        y.sum().backward()

    for name, p in mod.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {name}"
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert torch.equal(x.grad[1], torch.zeros_like(x.grad[1]))

    # Case B: fm8_partition_ids=None, row 1 has all modalities absent + NaN regime_vec
    mod.zero_grad(set_to_none=True)
    with patch.object(mod.hypergraph_l2, "forward", side_effect=_identity):
        x2 = torch.randn(2, 5, 4, requires_grad=True)
        mask2 = torch.tensor([[True] * 5, [False] * 5], dtype=torch.bool)
        reg2 = torch.tensor([[0.25], [math.nan]], dtype=torch.float32)
        y2, _ = mod(x2, mask2, regime_vec=reg2, fm8_partition_ids=None)
        assert torch.isfinite(y2).all()
        y2.sum().backward()

    assert mod.readback.weight.grad is not None
    assert torch.isfinite(mod.readback.weight.grad).all()
    for p in mod.thalamus_film.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Positive control: valid row output matches identical clean run at 0-ULP despite NaN pad row
    mod.eval()
    with torch.no_grad(), patch.object(mod.hypergraph_l2, "forward", side_effect=_identity):
        x_clean = torch.randn(2, 5, 4)
        m_clean = torch.ones(2, 5, dtype=torch.bool)
        y_ref, _ = mod(
            x_clean,
            m_clean,
            regime_vec=torch.tensor([[0.25], [0.0]]),
            fm8_partition_ids=torch.tensor([1, -1]),
        )
        y_nan, _ = mod(
            x_clean,
            m_clean,
            regime_vec=torch.tensor([[0.25], [math.nan]]),
            fm8_partition_ids=torch.tensor([1, -1]),
        )
    assert torch.equal(y_ref[0], y_nan[0])


def test_audit10_so2_unit_pair_tangent_backward_no_cancellation_and_no_clamp_loss() -> None:
    """AUDIT-10 (T10): Exact FP32-representable derivative 2^30 preserved at x=2^-90, y=2^-120."""
    b = torch.tensor([[2.0**-90, 2.0**-120]], dtype=torch.float32, requires_grad=True)
    u_re, _ = H.HRRModernHopfieldMemory._so2_unit_pairs(b)
    u_re.sum().backward()
    assert b.grad is not None
    expected = torch.tensor([[2.0**30, -(2.0**60)]], dtype=torch.float32)
    torch.testing.assert_close(b.grad, expected, rtol=0.0, atol=0.0)

    b2 = torch.tensor([[2.0**-120, 2.0**-90]], dtype=torch.float32, requires_grad=True)
    _, u_im2 = H.HRRModernHopfieldMemory._so2_unit_pairs(b2)
    u_im2.sum().backward()
    assert b2.grad is not None
    expected2 = torch.tensor([[-(2.0**60), 2.0**30]], dtype=torch.float32)
    torch.testing.assert_close(b2.grad, expected2, rtol=0.0, atol=0.0)

    b0 = torch.tensor([[0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    ur0, ui0 = H.HRRModernHopfieldMemory._so2_unit_pairs(b0)
    (ur0 + ui0).sum().backward()
    assert b0.grad is not None and torch.equal(b0.grad, torch.zeros_like(b0))

    b64 = torch.tensor([[1e308, 1e308]], dtype=torch.float64, requires_grad=True)
    ur64, ui64 = H.HRRModernHopfieldMemory._so2_unit_pairs(b64)
    (ur64 - ui64).sum().backward()
    assert b64.grad is not None and torch.isfinite(b64.grad).all()
    assert float(b64.grad.abs().max().item()) > 0.0


def test_audit11_etblom_all_legal_int64_pids_and_gt128_cuda_groups() -> None:
    """AUDIT-11 (T11): Legal int64 PIDs >= 2^62-1 and >128 CUDA partitions never collapse."""
    torch.manual_seed(11)
    hidden_dim = 8
    mod = E._FM8IsolatedLandmarkCrossAttn(hidden_dim, n_heads=2, n_landmarks=2)
    pb = mod._proj()
    with torch.no_grad():
        pb.q_proj.weight.zero_()
        pb.k_proj.weight.zero_()
        pb.v_proj.weight.copy_(torch.eye(hidden_dim))
        pb.out_proj.weight.copy_(torch.eye(hidden_dim))

    # Part A: extreme legal int64 PIDs including 0, 2^62-1, 2^62, 2^63-1 plus invalid -1 PAD
    raw_pids = torch.tensor(
        [0, 0, (1 << 62) - 1, (1 << 62) - 1, 1 << 62, 1 << 62, (1 << 63) - 1, (1 << 63) - 1, -1],
        dtype=torch.int64,
    )
    fm8_safe, vm = E._sanitize_fm8(raw_pids, raw_pids.numel(), torch.device("cpu"))
    assert fm8_safe is not None
    x = torch.arange(1, 10, dtype=torch.float32)[:, None].expand(-1, hidden_dim).contiguous()
    out, _ = mod(x, fm8_safe=fm8_safe, valid_mask=vm)
    expected = torch.tensor([1.5, 1.5, 3.5, 3.5, 5.5, 5.5, 7.5, 7.5, 0.0])[:, None].expand(
        -1, hidden_dim
    )
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)

    # Part B: 130 legal groups on x.is_cuda=True static-slot branch (no fallback drop!)
    groups = 130
    p = torch.arange(groups, dtype=torch.int64).repeat_interleave(2)
    x_big = (p + 1).float()[:, None].expand(-1, hidden_dim).contiguous()
    valid_big = torch.ones_like(p, dtype=torch.bool)
    with patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)):
        out_big, _ = mod(x_big, fm8_safe=p, valid_mask=valid_big)
    torch.testing.assert_close(out_big, x_big, rtol=1e-6, atol=1e-6)


def test_audit12_encode_key_survives_extreme_finite_fp32_magnitudes() -> None:
    """AUDIT-12 (T12): Extreme finite FP32 query/regime/sector (3e38) keep exact unit direction."""
    torch.manual_seed(7)
    mem = H.HRRModernHopfieldMemory(4)
    q = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    r = torch.tensor([[1.0, -1.0, 1.0, -1.0]], dtype=torch.float32)
    s = torch.tensor([[2.0, 0.0, -2.0, 0.0]], dtype=torch.float32)

    ref_q = mem._encode_key(q)
    got_q = mem._encode_key(q * 3e38)
    assert torch.isfinite(got_q).all()
    assert float(got_q.abs().max().item()) > 0.1
    torch.testing.assert_close(got_q, ref_q, rtol=1e-6, atol=1e-6)

    ref_all = mem._encode_key(q, regime_key=r, sector_key=s)
    got_all = mem._encode_key(q * 3e38, regime_key=r * 3e38, sector_key=s * 1.5e38)
    assert torch.isfinite(got_all).all()
    torch.testing.assert_close(got_all, ref_all, rtol=1e-6, atol=1e-6)


def test_h3_lean_track_a_private_streams_wait_on_current_stream() -> None:
    """H3: Every private CUDA stream in lean_track_a_gpu_engine.py waits on producer stream."""
    if not _LEAN_ENGINE_PATH.exists():
        pytest.skip("Coordinator scratch path unavailable in this environment")
    src = _LEAN_ENGINE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    target_fns = {"capture_lanes", "run_eager_trajectory", "__init__"}
    found_waits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in target_fns:
            seg = ast.get_source_segment(src, node) or ""
            if "torch.cuda.Stream(" in seg:
                assert ".wait_stream(torch.cuda.current_stream(" in seg, (
                    f"{node.name} creates a private CUDA stream without wait_stream(current_stream)"
                )
                found_waits.append(node.name)

    assert set(found_waits) == target_fns


def _make_synthetic_session(
    mod: Any, *, day_int: int, asset_ids: list[int], y_vals: list[float]
) -> dict[str, Any]:
    n_a = len(asset_ids)
    return {
        "day_int": day_int,
        "market": "US",
        "asset_ids": torch.tensor(asset_ids, dtype=torch.long),
        "prices": torch.linspace(1.0, 2.0, n_a * 6).reshape(n_a, 6),
        "fundamentals": torch.zeros((n_a, 8), dtype=torch.float32),
        "macro": torch.zeros((n_a, 8), dtype=torch.float32),
        "news": torch.zeros((n_a, 8), dtype=torch.float32),
        "charts": torch.zeros((n_a, 8), dtype=torch.float32),
        "physics_v4": torch.zeros((n_a, 8), dtype=torch.float32),
        "high_snr_context": torch.zeros((n_a, 14), dtype=torch.float32),
        "exposures": torch.zeros((n_a, 8), dtype=torch.float32),
        "rmt_loadings": torch.zeros((n_a, 8), dtype=torch.float32),
        "modality_mask": torch.ones((n_a, 5), dtype=torch.float32),
        "adv_usd": torch.full((n_a,), 1e7, dtype=torch.float32),
        "realized_vol": torch.full((n_a,), 0.02, dtype=torch.float32),
        "fm8_partition_id": torch.full((n_a,), 17, dtype=torch.long),
        "target_returns": torch.tensor(y_vals, dtype=torch.float32).unsqueeze(-1),
        "target_valid_mask": torch.ones((n_a,), dtype=torch.bool),
    }


def test_p0_3_lean_track_a_dfl_permanent_asset_id_turnover_and_0ulp_default() -> None:
    """P0-3 + H1: Universe swap registers full turnover=2.0 under v2; default OFF stays 0-ULP."""
    lt = _load_lean_engine()
    s0 = _make_synthetic_session(
        lt,
        day_int=16000,
        asset_ids=[101, 102, 103, 104, 105, 106],
        y_vals=[0.01, -0.01, 0.02, -0.02, 0.015, -0.015],
    )
    s1 = _make_synthetic_session(
        lt,
        day_int=16001,
        asset_ids=[201, 202, 203, 204, 205, 206],
        y_vals=[0.01, -0.01, 0.02, -0.02, 0.015, -0.015],
    )
    panel = lt.SingleMarketGPUPanel([s0, s1], market="US", device=torch.device("cpu"))
    bufs = lt.LaneStaticBuffers.allocate_from_panel(panel, init_idx=1)

    alpha = torch.tensor([[0.02], [0.02], [0.02], [-0.02], [-0.02], [-0.02]], dtype=torch.float32)
    vol = torch.full((6,), 0.02, dtype=torch.float32)
    q_sorted = alpha + vol.unsqueeze(-1) * bufs.z_levels.unsqueeze(0)

    # First evaluate v2 weights (n_a=6 allows gross=1.0 under |w_i| <= 0.20 KKT cap)
    _, _, _, _, w0 = lt.sft_loss_canonical(
        alpha, q_sorted, vol, bufs, cost_bps_2x=20.0, use_bugfix_metrics_v2=True
    )
    assert float(w0.abs().sum().item()) == pytest.approx(1.0, rel=1e-6, abs=1e-6)
    bufs.w_prev.copy_(w0)

    # Same IDs vs swapped IDs under v2: exact turnover diff = 2.0 -> loss diff = 0.5
    same_ids = torch.tensor([201, 202, 203, 204, 205, 206], dtype=torch.long)
    swap_ids = torch.tensor([101, 102, 103, 104, 105, 106], dtype=torch.long)
    bufs.prev_ids.copy_(same_ids)
    _, _, _, l_dfl_on_same, _ = lt.sft_loss_canonical(
        alpha, q_sorted, vol, bufs, cost_bps_2x=20.0, use_bugfix_metrics_v2=True
    )
    _, _, _, l_dfl_off_same, _ = lt.sft_loss_canonical(
        alpha, q_sorted, vol, bufs, cost_bps_2x=20.0, use_bugfix_metrics_v2=False
    )
    bufs.prev_ids.copy_(swap_ids)
    _, _, _, l_dfl_on_swap, w_on_full = lt.sft_loss_canonical(
        alpha, q_sorted, vol, bufs, cost_bps_2x=20.0, use_bugfix_metrics_v2=True
    )
    _, _, _, l_dfl_off_swap, _ = lt.sft_loss_canonical(
        alpha, q_sorted, vol, bufs, cost_bps_2x=20.0, use_bugfix_metrics_v2=False
    )
    # Toggle OFF ignores prev_ids completely (0-ULP legacy positional parity)
    assert torch.equal(l_dfl_off_same, l_dfl_off_swap)
    # Toggle ON: permanent asset_ids swap => turnover diff = 2.0 => loss diff = 0.4 + 0.05*2 = 0.5
    diff_dfl = float((l_dfl_on_swap - l_dfl_on_same).item())
    assert diff_dfl == pytest.approx(0.5, rel=1e-6, abs=1e-6)

    # H1 causal guard: flipping future label validity `bufs.vm[0]` must NOT change ex-ante weights!
    bufs.vm[0] = False
    _, _, _, _, w_on_masked_y = lt.sft_loss_canonical(
        alpha, q_sorted, vol, bufs, cost_bps_2x=20.0, use_bugfix_metrics_v2=True
    )
    assert torch.equal(w_on_full, w_on_masked_y)


def test_p0_6_lean_track_a_rejected_step_preserves_w_prev_and_prev_ids() -> None:
    """P0-6: Rejected step (`found_inf=1` in backward) NEVER mutates `w_prev` or `prev_ids`."""
    lt = _load_lean_engine()

    class _TinyLinearModel(nn.Module):
        def __init__(self, *, poison_step: int | None = None) -> None:
            super().__init__()
            self.w = nn.Linear(6, 1)
            nn.init.constant_(self.w.weight, 0.05)
            nn.init.zeros_(self.w.bias)
            self.poison_step = poison_step
            self.calls = 0

        def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            alpha = self.w(batch["prices"])
            if self.poison_step is not None and self.calls == self.poison_step:
                alpha.register_hook(lambda g: torch.full_like(g, float("nan")))
            self.calls += 1
            return {"alpha": alpha, "vol": batch["realized_vol"]}

    s0 = _make_synthetic_session(
        lt, day_int=16000, asset_ids=[101, 102, 103, 104], y_vals=[0.01, -0.01, 0.02, -0.02]
    )
    s1 = _make_synthetic_session(
        lt, day_int=16001, asset_ids=[901, 902, 903, 904], y_vals=[0.03, -0.02, 0.01, -0.04]
    )
    s2 = _make_synthetic_session(
        lt, day_int=16002, asset_ids=[101, 102, 103, 104], y_vals=[-0.01, 0.02, -0.01, 0.01]
    )

    # Trajectory A: [s0, s1(poisoned bwd -> rejected), s2]
    panel_a = lt.SingleMarketGPUPanel([s0, s1, s2], market="US", device=torch.device("cpu"))
    m_a = _TinyLinearModel(poison_step=1)
    _, meta_a, losses_a = lt.run_eager_trajectory(
        "F1", m_a, panel_a, cost_bps_2x=20.0, use_bugfix_metrics_v2=True
    )

    # Trajectory B (clean reference): [s0, s2] skipping poisoned s1 entirely!
    panel_b = lt.SingleMarketGPUPanel([s0, s2], market="US", device=torch.device("cpu"))
    m_b = _TinyLinearModel(poison_step=None)
    _, meta_b, losses_b = lt.run_eager_trajectory(
        "F1", m_b, panel_b, cost_bps_2x=20.0, use_bugfix_metrics_v2=True
    )

    assert meta_a["rejected_steps_total"] == 1
    assert meta_b["rejected_steps_total"] == 0
    # Rejected s1 left params, opt, w_prev and prev_ids untouched -> s2 is 0-ULP identical!
    assert torch.equal(losses_a[2], losses_b[1])
    assert torch.equal(m_a.w.weight.detach(), m_b.w.weight.detach())
    assert torch.equal(m_a.w.bias.detach(), m_b.w.bias.detach())

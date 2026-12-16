"""MARS-TITAN V15 — ET-BLoM: Expert-Tied Block-Looped Market Reasoning (`F3` / `F5`).

Financial-first adaptation of multi-layer expert-tied block looping for breaking the quantitative
financial data wall (`DS1`/`DS2` multi-epoch repetition without memorization), strictly tailored
to MARS-TITAN V15 invariants:

1. **Multi-Layer Whole-Block Looping (`M` layers x `P` passes, default `M=2, P=2`):**
   Loops an entire hierarchical market-reasoning block `[L_0 -> ... -> L_{M-1}]` across passes
   so pass 0 extracts primary cross-asset liquidity/sector structure and pass 1 critiques and
   refines second-order residual contagion and tail divergences bottom-up.
2. **Selective Expert-Tied Sharing (Zero Routed-Expert Parameter Bloat):**
   - **SHARED across passes (`identical data_ptr()`, `+0 B` routed VRAM):** the heavy 3D
     contiguous routed market-knowledge expert banks (`routed_w1/b1/w2/b2`) per layer `l`,
     enforcing structural self-regularization across multi-epoch training on scarce financial
     history.
   - **INDEPENDENT per `(layer l, pass p)` (`~+1%..+5%` lightweight control params):**
     per-pass cross-asset landmark attention (`FM-8` isolated `0-ULP`), per-pass decoupled
     `CKS-MoE` / `LOOM` routers with per-pass Aux-Loss-Free bias buffers, per-pass `RMSNorm`
     scales (`pre_attn_norm`, `pre_moe_norm`, `km_post_norm`), and per-pass dense mix gates.
3. **Contractive `KM-FPR` Pass Damping (`fused_km_rmsnorm_transition_cuda`, `PTX .ftz.f32=0`):**
   Every pass transition applies Krasnoselskii-Mann contractive damping (`alpha_km in (0.15, 0.85)`)
   fused with overflow-proof IEEE `FP64` `RMSNorm` in 1 single Triton launch so pass 1 never
   amplifies financial market noise.
4. **Dedicated Unlooped Cross-Factor Synthesis Tail (YOCO-Style Financial Refinement):**
   One lightweight unlooped synthesis layer after the final pass distills the refined state +
   final-pass cross-asset factor summary into a true Single-Zero residual delta (`0.000e+00`
   step-0 perturbation, 100% live non-zero step-1 gradient, zero `0x0` saddle deadlock!).
5. **100% Toggleable Variant (`enabled=False` => exact `0.000e+00` legacy parity):**
   Activated cleanly via `--v15-expert-tied-loop` / `--no-v15-expert-tied-loop`.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
    fused_km_rmsnorm_transition_cuda,
)

_FM8_NUM_BUCKETS: int = 128


def _sanitize_fm8(
    fm8_partition_id: Tensor | None,
    n_assets: int,
    device: torch.device,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor | None, Tensor]:
    vm = (
        valid_mask.reshape(n_assets).to(device=device, dtype=torch.bool)
        if (valid_mask is not None and int(valid_mask.numel()) == n_assets)
        else torch.ones((n_assets,), device=device, dtype=torch.bool)
    )
    if fm8_partition_id is None or int(fm8_partition_id.numel()) != n_assets:
        return None, vm
    pid = fm8_partition_id.reshape(n_assets).to(device=device, dtype=torch.int64)
    # Only negative IDs (canonical -1 PAD) are invalid; never silently drop valid pid >= 128!
    pid_ok = pid >= 0
    return torch.where(pid_ok, pid, torch.zeros_like(pid)), (vm & pid_ok)


_BROADCAST_CHUNK_ROWS: int = 512


class _IndexedLandmarkBroadcastFn(torch.autograd.Function):
    """Chunked exact-FP64 landmark broadcast avoiding `[N, R, H, d_h]` temp/autograd thrash."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_q: Tensor,
        f_lat_b: Tensor,
        eff_slot: Tensor,
        scale: float,
    ) -> Tensor:
        n_a, h_cnt, d_h = x_q.shape
        n_r = int(f_lat_b.shape[1])
        out_raw = torch.empty((n_a, h_cnt, d_h), device=x_q.device, dtype=torch.float64)
        attn_2 = torch.empty((n_a, h_cnt, n_r), device=x_q.device, dtype=torch.float64)
        in_bounds = torch.empty((n_a, h_cnt, n_r), device=x_q.device, dtype=torch.bool)
        with torch.no_grad():
            for lo in range(0, n_a, _BROADCAST_CHUNK_ROWS):
                hi = min(lo + _BROADCAST_CHUNK_ROWS, n_a)
                slot_c = eff_slot[lo:hi]
                f_c = f_lat_b.index_select(0, slot_c)  # [c, R, H, d_h] transient only
                xq_c = x_q[lo:hi]
                raw_l2 = torch.einsum("chd,crhd->chr", xq_c, f_c) * scale
                in_b = (raw_l2 > -30.0) & (raw_l2 < 30.0)
                a2 = torch.softmax(raw_l2.clamp(-30.0, 30.0), dim=-1)
                out_raw[lo:hi] = torch.einsum("chr,crhd->chd", a2, f_c)
                attn_2[lo:hi] = a2
                in_bounds[lo:hi] = in_b
        ctx.scale = float(scale)
        ctx.save_for_backward(x_q, f_lat_b, eff_slot, attn_2, in_bounds)
        return out_raw

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: Tensor,
    ) -> tuple[Tensor, Tensor, None, None]:
        x_q, f_lat_b, eff_slot, attn_2, in_bounds = ctx.saved_tensors
        scale = float(ctx.scale)
        n_a = int(x_q.shape[0])
        grad_xq = torch.empty_like(x_q)
        grad_f_lat = torch.zeros_like(f_lat_b)
        g_all = grad_out.to(dtype=torch.float64)
        for lo in range(0, n_a, _BROADCAST_CHUNK_ROWS):
            hi = min(lo + _BROADCAST_CHUNK_ROWS, n_a)
            slot_c = eff_slot[lo:hi]
            f_c = f_lat_b.index_select(0, slot_c)
            xq_c = x_q[lo:hi]
            a_c = attn_2[lo:hi]
            ib_c = in_bounds[lo:hi]
            g_c = g_all[lo:hi]
            grad_a = torch.einsum("chd,crhd->chr", g_c, f_c)
            dot = (grad_a * a_c).sum(dim=-1, keepdim=True)
            grad_l2 = torch.where(ib_c, a_c * (grad_a - dot), torch.zeros_like(a_c))
            grad_l2_s = grad_l2 * scale
            grad_xq[lo:hi] = torch.einsum("chr,crhd->chd", grad_l2_s, f_c)
            grad_f_c = torch.einsum("chr,chd->crhd", a_c, g_c) + torch.einsum(
                "chr,chd->crhd", grad_l2_s, xq_c
            )
            grad_f_lat.index_add_(0, slot_c, grad_f_c)
        return grad_xq, grad_f_lat, None, None


class _SharedAttnProjBank(nn.Module):
    """Shared heavy Q/K/V/Out projections per layer `l` across passes (slashes extra-pass bloat)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.orthogonal_(self.out_proj.weight, gain=0.2)


class _FM8IsolatedLandmarkCrossAttn(nn.Module):
    """Per-pass O(N * R) cross-asset factor attention isolated per FM-8 partition (`0-ULP`)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_landmarks: int = 8,
        n_heads: int = 4,
        shared_proj_bank: _SharedAttnProjBank | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_landmarks = max(2, int(n_landmarks))
        self.n_heads = max(1, int(n_heads))
        while self.hidden_dim % self.n_heads != 0 and self.n_heads > 1:
            self.n_heads -= 1
        self.head_dim = self.hidden_dim // self.n_heads
        self.landmarks = nn.Parameter(
            torch.randn(self.n_landmarks, self.hidden_dim, dtype=torch.float32)
            * (1.0 / math.sqrt(self.hidden_dim))
        )
        # Standalone creates local projections; inside ET-BLoM passes share layer `l`'s proj bank!
        self._own_proj: _SharedAttnProjBank | None = (
            _SharedAttnProjBank(self.hidden_dim) if shared_proj_bank is None else None
        )
        # Store non-owning reference outside _modules when shared to avoid duplicate parameters!
        self._shared_proj_ref: list[_SharedAttnProjBank] = (
            [shared_proj_bank] if shared_proj_bank is not None else []
        )

    def _proj(self) -> _SharedAttnProjBank:
        if self._shared_proj_ref:
            return self._shared_proj_ref[0]
        if self._own_proj is None:
            raise RuntimeError("Invariant violation: _own_proj is None without shared_proj_bank")
        return self._own_proj

    def _run_bucket_fp64(self, x_sub: Tensor) -> tuple[Tensor, Tensor]:
        n_s = int(x_sub.shape[0])
        h_cnt, d_h = self.n_heads, self.head_dim
        scale = 1.0 / math.sqrt(float(d_h))
        pb = self._proj()

        # Step 1: Compress cross-section x_sub [N_s, D] -> R landmarks [R, D] in pure FP64
        l_q = pb.q_proj(self.landmarks).view(self.n_landmarks, h_cnt, d_h).to(torch.float64)
        x_k = pb.k_proj(x_sub).view(n_s, h_cnt, d_h).to(torch.float64)
        x_v = pb.v_proj(x_sub).view(n_s, h_cnt, d_h).to(torch.float64)

        logits_1 = torch.einsum("rhd,nhd->hrn", l_q, x_k) * scale
        attn_1 = torch.softmax(logits_1.clamp(-30.0, 30.0), dim=-1)
        f_lat = torch.einsum("hrn,nhd->rhd", attn_1, x_v)  # [R, H, d_h]

        # Step 2: Broadcast refined cross-asset factor summary back to each asset [N_s, D]
        x_q = pb.q_proj(x_sub).view(n_s, h_cnt, d_h).to(torch.float64)
        logits_2 = torch.einsum("nhd,rhd->hnr", x_q, f_lat) * scale
        attn_2 = torch.softmax(logits_2.clamp(-30.0, 30.0), dim=-1)
        out = torch.einsum("hnr,rhd->nhd", attn_2, f_lat).reshape(n_s, self.hidden_dim)
        f_summary = f_lat.reshape(self.n_landmarks, self.hidden_dim).mean(dim=0)
        return pb.out_proj(out.to(dtype=x_sub.dtype)), f_summary.to(dtype=x_sub.dtype)

    def forward(
        self,
        x: Tensor,
        *,
        fm8_safe: Tensor | None,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        n_a = int(x.shape[0])
        if n_a < 2:
            return torch.zeros_like(x), torch.zeros(
                (n_a, self.hidden_dim), device=x.device, dtype=x.dtype
            )
        # Sanitize invalid/PAD rows BEFORE projections so NaN/Inf in PAD rows NEVER poison valid
        # outputs (`0.0 * NaN = NaN`) in either single-market or FM-8 segmented paths (incl. direct
        # calls where `fm8_safe < 0` with `valid_mask=True`, `#385`).
        eff_vm = valid_mask if fm8_safe is None else (valid_mask & (fm8_safe >= 0))
        x_clean = torch.where(eff_vm.unsqueeze(-1), x, torch.zeros_like(x))
        h_cnt, d_h = self.n_heads, self.head_dim
        scale = 1.0 / math.sqrt(float(d_h))
        pb = self._proj()

        if fm8_safe is None:
            # Zero-sync masked cross-asset landmark attention (CUDAGraph-safe!)
            vm_3d = valid_mask.view(1, 1, n_a)
            has_any = valid_mask.to(dtype=torch.int64).sum() >= 2
            l_q = pb.q_proj(self.landmarks).view(self.n_landmarks, h_cnt, d_h).to(torch.float64)
            x_k = pb.k_proj(x_clean).view(n_a, h_cnt, d_h).to(torch.float64)
            x_v = pb.v_proj(x_clean).view(n_a, h_cnt, d_h).to(torch.float64)
            logits_1 = torch.einsum("rhd,nhd->hrn", l_q, x_k) * scale
            logits_1 = torch.where(
                vm_3d, logits_1.clamp(-30.0, 30.0), torch.full_like(logits_1, -1e9)
            )
            attn_1 = torch.where(
                has_any, torch.softmax(logits_1, dim=-1), torch.zeros_like(logits_1)
            )
            f_lat = torch.einsum("hrn,nhd->rhd", attn_1, x_v)
            x_q = pb.q_proj(x_clean).view(n_a, h_cnt, d_h).to(torch.float64)
            logits_2 = (torch.einsum("nhd,rhd->hnr", x_q, f_lat) * scale).clamp(-30.0, 30.0)
            attn_2 = torch.softmax(logits_2, dim=-1)
            out_raw = torch.einsum("hnr,rhd->nhd", attn_2, f_lat).reshape(n_a, self.hidden_dim)
            out_proj = pb.out_proj(out_raw.to(dtype=x.dtype))
            eff_row = valid_mask & has_any
            out_full = torch.where(eff_row.unsqueeze(-1), out_proj, torch.zeros_like(out_proj))
            f_sum = f_lat.reshape(self.n_landmarks, self.hidden_dim).mean(dim=0).to(dtype=x.dtype)
            sum_full = torch.where(
                eff_row.unsqueeze(-1), f_sum.unsqueeze(0).expand(n_a, -1), torch.zeros_like(x)
            )
            return out_full, sum_full

        # Strict per-FM-8 partition execution via zero-sync `sort` + `searchsorted` offsets across
        # ALL partitions (eliminates `k_cap=12` silent zeroing AND `[N, R, H, d_h]` temp thrash!).
        # AUDIT-11: sign-bit flip maps every legal int64 PID [0, 2^63-1] order-preservingly into
        # [-2^63, -1] with collision-free sentinel 0; CUDA uses static n_a slots (0 syncs, 0 drop).
        pid_key = fm8_safe ^ (-(1 << 63))
        pid_clean = torch.where(valid_mask & (fm8_safe >= 0), pid_key, torch.zeros_like(fm8_safe))
        sorted_pid, order = torch.sort(pid_clean, stable=True)
        is_valid_s = sorted_pid < 0
        is_new = torch.ones_like(sorted_pid, dtype=torch.bool)
        if n_a > 1:
            is_new[1:] = sorted_pid[1:] != sorted_pid[:-1]
        new_valid = is_new & is_valid_s
        group_sorted = new_valid.to(dtype=torch.int64).cumsum(dim=0) - 1
        # CPU uses exact group count; CUDA uses static n_a upper bound (0 host syncs, 0 group drop)
        n_slots = n_a if x.is_cuda else int(new_valid.sum().item())
        if n_slots <= 0:
            return torch.zeros_like(x), torch.zeros(
                (n_a, self.hidden_dim), device=x.device, dtype=x.dtype
            )
        slot_in_bounds = is_valid_s & (group_sorted < n_slots)
        slot_sorted = torch.where(
            slot_in_bounds, group_sorted, torch.full_like(group_sorted, n_slots)
        )
        boundaries = torch.arange(n_slots + 1, device=x.device, dtype=torch.int64)
        offsets = torch.searchsorted(slot_sorted, boundaries)
        cohort_cnt = offsets[1:] - offsets[:-1]
        active_slot = torch.cat(
            [cohort_cnt >= 2, torch.zeros((1,), device=x.device, dtype=torch.bool)], dim=0
        )
        slot_id = torch.empty_like(slot_sorted)
        slot_id.scatter_(0, order, slot_sorted)
        row_active = valid_mask & active_slot.index_select(0, slot_id)
        eff_slot = torch.where(row_active, slot_id, torch.full_like(slot_id, n_slots))

        l_q = pb.q_proj(self.landmarks).view(self.n_landmarks, h_cnt, d_h).to(torch.float64)
        x_k = pb.k_proj(x_clean).view(n_a, h_cnt, d_h).to(torch.float64)
        x_v = pb.v_proj(x_clean).view(n_a, h_cnt, d_h).to(torch.float64)

        logits_1 = (torch.einsum("rhd,nhd->nhr", l_q, x_k) * scale).clamp(-30.0, 30.0)
        exp_l1 = torch.exp(logits_1 - 30.0)
        ra_3d = row_active.view(n_a, 1, 1)
        exp_m = torch.where(ra_3d, exp_l1, torch.zeros_like(exp_l1))
        denom_g = torch.zeros(
            (n_slots + 1, h_cnt, self.n_landmarks), device=x.device, dtype=torch.float64
        ).index_add(0, eff_slot, exp_m)
        denom_safe = torch.where(
            active_slot.view(n_slots + 1, 1, 1), denom_g, torch.ones_like(denom_g)
        ).clamp_min(1e-300)
        w_1 = torch.where(
            ra_3d, exp_m / denom_safe.index_select(0, eff_slot), torch.zeros_like(exp_m)
        )
        xv_m = torch.where(ra_3d, x_v, torch.zeros_like(x_v))

        # Per-slot `[n_slots+1, R, H, d_h]` landmark reduction (zero `[N, R, H, d_h]` allocation!)
        f_lat_b = torch.stack(
            [
                torch.zeros(
                    (n_slots + 1, h_cnt, d_h), device=x.device, dtype=torch.float64
                ).index_add(0, eff_slot, w_1[:, :, r_i : r_i + 1] * xv_m)
                for r_i in range(self.n_landmarks)
            ],
            dim=1,
        )
        f_sum_b = f_lat_b.reshape(n_slots + 1, self.n_landmarks, self.hidden_dim).mean(dim=1)
        sum_full64 = f_sum_b.index_select(0, eff_slot)

        x_q = pb.q_proj(x_clean).view(n_a, h_cnt, d_h).to(torch.float64)
        out_raw = _IndexedLandmarkBroadcastFn.apply(x_q, f_lat_b, eff_slot, scale).reshape(
            n_a, self.hidden_dim
        )
        out_proj = pb.out_proj(out_raw.to(dtype=x.dtype))
        out_full = torch.where(row_active.unsqueeze(-1), out_proj, torch.zeros_like(out_proj))
        sum_full = torch.where(
            row_active.unsqueeze(-1), sum_full64.to(dtype=x.dtype), torch.zeros_like(x)
        )
        return out_full, sum_full


class _SharedRoutedExpertBank(nn.Module):
    """Heavy 3D contiguous routed expert bank SHARED across all passes of layer `l`."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_routed_experts: int = 6,
        expert_mult: float = 1.5,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_routed = max(2, int(n_routed_experts))
        self.d_ff = max(16, int(round(self.hidden_dim * float(expert_mult))))
        self.top_k = max(1, min(int(top_k), self.n_routed))

        s_scale = 1.0 / math.sqrt(float(self.hidden_dim))
        f_scale = 1.0 / math.sqrt(float(self.d_ff))
        self.routed_w1 = nn.Parameter(
            torch.randn(self.n_routed, self.hidden_dim, self.d_ff, dtype=torch.float32) * s_scale
        )
        self.routed_b1 = nn.Parameter(torch.zeros(self.n_routed, self.d_ff, dtype=torch.float32))
        self.routed_w2 = nn.Parameter(
            torch.randn(self.n_routed, self.d_ff, self.hidden_dim, dtype=torch.float32) * f_scale
        )
        self.routed_b2 = nn.Parameter(
            torch.zeros(self.n_routed, self.hidden_dim, dtype=torch.float32)
        )

    def forward(
        self,
        h_norm: Tensor,
        router_logits: Tensor,
        balance_bias: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Evaluate all routed experts in 2 fused 3D Blackwell einsums with decoupled top-k bias."""
        aff = torch.sigmoid(router_logits.to(dtype=torch.float64))
        b_det = balance_bias.detach().to(dtype=torch.float64)
        if b_det.ndim == 1:
            b_det = b_det.unsqueeze(0)
        sel_score = aff.detach() + b_det
        _, top_idx = torch.topk(sel_score, k=self.top_k, dim=-1)
        top_mask = torch.zeros_like(aff)
        top_mask.scatter_(1, top_idx, 1.0)
        masked_aff = aff * top_mask
        probs = (masked_aff / masked_aff.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(
            dtype=h_norm.dtype
        )

        # Single fused 2D SGEMM for layer-1 across all experts + contiguous bmm for layer-2!
        n_a = int(h_norm.shape[0])
        w1_2d = self.routed_w1.permute(1, 0, 2).reshape(self.hidden_dim, self.n_routed * self.d_ff)
        e_hid = F.silu(
            torch.matmul(h_norm, w1_2d).view(n_a, self.n_routed, self.d_ff)
            + self.routed_b1.unsqueeze(0)
        )
        e_out = torch.bmm(e_hid.transpose(0, 1), self.routed_w2).transpose(
            0, 1
        ) + self.routed_b2.unsqueeze(0)
        routed = (e_out * probs.unsqueeze(-1)).sum(dim=1)
        return routed, probs


class _CheckpointBiasStore:
    """Per-`_CheckpointFrame` weak-keyed bias snapshot store (0-ULP multi-step BPTT & eval-safe).

    Survives arbitrary N-step checkpointed BPTT, out-of-order backward, multi-call blocks within
    one checkpoint frame, `retain_graph=True`, and intervening `eval()` / `no_grad()` calls,
    auto-evicts when PyTorch's `_CheckpointFrame` is GC'd, and stays empty across `deepcopy`/pickle.
    """

    def __init__(self) -> None:
        self._frames: weakref.WeakKeyDictionary[Any, tuple[list[Tensor], dict[int, int]]] = (
            weakref.WeakKeyDictionary()
        )

    def record(self, frame: Any, bias: Tensor) -> None:
        entry = self._frames.get(frame)
        if entry is None:
            entry = ([], {})
            self._frames[frame] = entry
        entry[0].append(bias.detach().clone())

    def read(self, frame: Any, gid: int) -> Tensor | None:
        entry = self._frames.get(frame)
        if entry is None:
            return None
        snaps, cursors = entry
        idx = cursors.get(gid, 0)
        if idx >= len(snaps):
            return None
        cursors[gid] = idx + 1
        return snaps[idx]

    def __deepcopy__(self, memo: dict[int, Any]) -> _CheckpointBiasStore:
        return _CheckpointBiasStore()

    def __getstate__(self) -> dict[str, Any]:
        return {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._frames = weakref.WeakKeyDictionary()


def _get_active_checkpoint_frame() -> Any | None:
    """Return active PyTorch non-reentrant `_CheckpointFrame` (if inside one), else `None`."""
    hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
    if hooks is None or not getattr(hooks[0], "_checkpoint_internal", False):
        return None
    queue: list[Any] = [hooks[0]]
    seen: set[int] = set()
    while queue:
        fn = queue.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        wrapped = getattr(fn, "__wrapped__", None)
        if wrapped is not None:
            queue.append(wrapped)
        closure = getattr(fn, "__closure__", None)
        if not closure:
            continue
        for cell in closure:
            try:
                obj = cell.cell_contents
            except ValueError:
                continue
            if isinstance(obj, weakref.ReferenceType):
                obj = obj()
            if obj is not None and hasattr(obj, "weak_holders") and hasattr(obj, "recomputed"):
                return obj
            if callable(obj) and getattr(obj, "__closure__", None):
                queue.append(obj)
    return None


class _PerPassControlUnit(nn.Module):
    """Lightweight per-`(layer, pass)` decoupled control unit (attn + router + norms + gates)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_routed_experts: int = 6,
        n_landmarks: int = 8,
        n_heads: int = 4,
        pass_idx: int = 0,
        shared_proj_bank: _SharedAttnProjBank | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.pass_idx = int(pass_idx)
        self.pre_attn_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.pre_moe_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.km_post_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.attn = _FM8IsolatedLandmarkCrossAttn(
            self.hidden_dim,
            n_landmarks=n_landmarks,
            n_heads=n_heads,
            shared_proj_bank=shared_proj_bank,
        )
        self.router = nn.Linear(self.hidden_dim, int(n_routed_experts), bias=True)
        # Per-FM-8 isolated Aux-Loss-Free bias table `[128, n_routed]` (zero cross-market bleed!)
        self.register_buffer(
            "balance_bias",
            torch.zeros((_FM8_NUM_BUCKETS, int(n_routed_experts)), dtype=torch.float32),
        )
        # Non-persistent per-checkpoint-frame snapshot store (exact N-step BPTT & eval-safe!)
        self._ckpt_bias_store = _CheckpointBiasStore()
        # Contractive Krasnoselskii-Mann pass damping logit -> alpha_km in (0.15, 0.85)
        self.km_alpha_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        # Per-pass residual mix scale (no dead parameters — anchor gates live on organ!)
        init_mix = 1.0 if pass_idx == 0 else 0.25
        self.routed_mix_gate = nn.Parameter(torch.tensor(init_mix, dtype=torch.float32))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        bb_key = prefix + "balance_bias"
        if bb_key in state_dict and isinstance(state_dict[bb_key], Tensor):
            bb_val = state_dict[bb_key]
            if bb_val.ndim == 1 and tuple(bb_val.shape) == (int(self.balance_bias.shape[-1]),):
                state_dict[bb_key] = bb_val.unsqueeze(0).expand(_FM8_NUM_BUCKETS, -1).contiguous()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def _rms_norm_fp64(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
        x64 = x.to(dtype=torch.float64)
        amax = x64.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        xs = x64 / amax
        rms_s = torch.sqrt((xs * xs).mean(dim=-1, keepdim=True) + eps / (amax * amax))
        y64 = (x64 / (rms_s * amax)) * weight.to(dtype=torch.float64).unsqueeze(0)
        return y64.to(dtype=x.dtype)

    def effective_km_alpha(self) -> Tensor:
        return 0.15 + 0.70 * torch.sigmoid(self.km_alpha_logit)


def resolve_etblom_intermediate_layers(backbone_layers: int) -> int:
    """Resolve looped intermediate-half depth `L // 2` from ANY auto-sized `backbone_layers`.

    Exact intermediate-half rule (ETBLOM-02):
    - `L <= 1`: returns `0` (exact `0-ULP` identity passthrough, zero invalid indexing).
    - `L >= 2`: returns `L // 2` (`L=2..3 -> 1`, `L=4..5 -> 2`, `L=6..7 -> 3`, ...).
    """
    n_l = int(backbone_layers)
    if n_l <= 1:
        return 0
    return n_l // 2


@dataclass(frozen=True)
class ExpertTiedBlockLoopConfig:
    """Configuration for `ET-BLoM` (Expert-Tied Block-Looped Market Reasoning)."""

    hidden_dim: int = 128
    n_horizons: int = 6
    block_layers: int = 2
    n_passes: int = 2
    n_routed_experts: int = 6
    expert_mult: float = 1.5
    top_k: int = 2
    n_landmarks: int = 8
    n_heads: int = 4
    w_router_z_loss: float = 1e-3
    w_pass_stability: float = 1e-2
    enabled: bool = True


class ExpertTiedBlockLoopOrgan(nn.Module):
    """`ET-BLoM`: Expert-Tied Block-Looped Market Reasoning Organ (100% toggleable variant).

    Loops an `M`-layer block (`block_layers=2` default) `P` times (`n_passes=2` default):
    - **Shared across passes (`identical data_ptr()`, `+0 B` routed VRAM):** `routed_banks[l]`
      (heavy 3D routed market-knowledge experts -> structural self-regularization against the
      financial data wall on multi-epoch `DS1`/`DS2` training!).
    - **Separate per `(layer l, pass p)`:** `control_units[p][l]` (FM-8-isolated cross-asset
      attention, `CKS-MoE` router + Aux-Loss-Free bias, `RMSNorm` scales, `KM-FPR` damping).
    - **Unlooped Cross-Factor Synthesis Tail (YOCO-style):** 1 lightweight non-looped refinement
      layer reading `[h_pass_final, final_factor_summary]` with native Single-Zero `W_out=0`
      paired with a non-zero orthogonal `alpha_refinement_head` -> **exact `0.000e+00` step-0
      identity AND 100% live non-zero step-1 gradients into every pass and expert bank!**
    """

    def __init__(self, config: ExpertTiedBlockLoopConfig) -> None:
        super().__init__()
        if int(config.block_layers) < 0 or int(config.n_passes) < 1:
            raise ValueError("block_layers must be >= 0 and n_passes must be >= 1")
        self.config = config
        d = int(config.hidden_dim)
        m_layers = int(config.block_layers)
        n_passes = int(config.n_passes)
        self._identity_bypass: bool = (not bool(config.enabled)) or (m_layers == 0)

        if self._identity_bypass:
            # Exact 0-ULP toggle-off / L<=1 identity: ZERO extra allocations & ZERO RNG draws!
            self.attn_proj_banks = nn.ModuleList()
            self.routed_banks = nn.ModuleList()
            self.control_units = nn.ModuleList()
            self.pass_input_anchor_gates: nn.Parameter | None = None
            self._single_zero_ids: frozenset[int] = frozenset()
            return

        # Shared heavy Q/K/V/Out projections per layer `l` across passes (slashes extra-pass bloat!)
        self.attn_proj_banks = nn.ModuleList([_SharedAttnProjBank(d) for _ in range(m_layers)])
        # Heavy routed expert banks: ONE bank per layer l, SHARED across ALL passes p = 0..P-1!
        self.routed_banks = nn.ModuleList(
            [
                _SharedRoutedExpertBank(
                    d,
                    n_routed_experts=int(config.n_routed_experts),
                    expert_mult=float(config.expert_mult),
                    top_k=int(config.top_k),
                )
                for _ in range(m_layers)
            ]
        )
        # Ultra-lightweight per-(pass p, layer l) control units: landmarks + router + norms + gates
        self.control_units = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _PerPassControlUnit(
                            d,
                            n_routed_experts=int(config.n_routed_experts),
                            n_landmarks=int(config.n_landmarks),
                            n_heads=int(config.n_heads),
                            pass_idx=p_idx,
                            shared_proj_bank=self.attn_proj_banks[l_idx],  # type: ignore[arg-type]
                        )
                        for l_idx in range(m_layers)
                    ]
                )
                for p_idx in range(n_passes)
            ]
        )

        # Organ-level input anchor gates ONLY for extra passes `1..P-1` (0 dead DDP params!)
        self.pass_input_anchor_gates = (
            nn.Parameter(torch.full((n_passes - 1,), 0.15, dtype=torch.float32))
            if n_passes > 1
            else None
        )
        # Adaptive Multi-Pass Softmax Readout (+4*P bytes): direct gradient highway to EVERY pass!
        self.pass_agg_logits = nn.Parameter(
            torch.linspace(0.0, 0.5, steps=n_passes, dtype=torch.float32)
        )

        # Dedicated UNLOOPED Cross-Factor Synthesis Tail (YOCO-style financial refinement)
        syn_hid = max(32, d)
        self.synthesis_norm = nn.Parameter(torch.ones(2 * d, dtype=torch.float32))
        self.synthesis_in = nn.Linear(2 * d, syn_hid, bias=True)
        self.synthesis_out = nn.Linear(syn_hid, d, bias=False)
        # True Single-Zero on synthesis_out -> exact 0.000e+00 step-0 delta!
        nn.init.zeros_(self.synthesis_out.weight)

        # Non-zero orthogonal alpha refinement head (ZERO 0x0 saddle deadlock!)
        self.alpha_refinement_head = nn.Linear(d, int(config.n_horizons), bias=False)
        nn.init.orthogonal_(self.alpha_refinement_head.weight, gain=0.1)

        # Precompute Single-Zero param IDs ONCE at __init__ (0 `.item()` host syncs!)
        self._single_zero_ids = frozenset({id(self.synthesis_out.weight)})

    def single_zero_param_ids(self) -> set[int]:
        """Return precomputed Single-Zero param IDs with ZERO host syncs."""
        return set(self._single_zero_ids)

    def routed_expert_data_ptrs_by_pass(self) -> list[list[int]]:
        """Return `routed_w1.data_ptr()` matrix `[pass][layer]` proving exact weight tying."""
        if self._identity_bypass:
            return []
        return [
            [int(bank.routed_w1.data_ptr()) for bank in self.routed_banks]
            for _ in range(len(self.control_units))
        ]

    def parameter_efficiency_summary(self) -> dict[str, Any]:
        """Report exact parameter breakdown (`total_params == sum(p.numel())` identically)."""
        if self._identity_bypass:
            return {
                "enabled": False,
                "block_layers": int(self.config.block_layers),
                "n_passes": int(self.config.n_passes),
                "shared_routed_expert_params": 0,
                "shared_attn_proj_params": 0,
                "extra_pass_control_params": 0,
                "total_params": 0,
                "depth_upcycled_equiv_params": 0,
                "vram_weight_savings_pct": 0.0,
                "extra_pass_overhead_pct": 0.0,
            }
        routed_p = int(sum(p.numel() for p in self.routed_banks.parameters()))
        attn_proj_p = int(sum(p.numel() for p in self.attn_proj_banks.parameters()))
        shared_heavy_p = routed_p + attn_proj_p
        pass0_ctrl_p = int(sum(p.numel() for p in self.control_units[0].parameters()))
        anchor_p = (
            int(self.pass_input_anchor_gates.numel())
            if self.pass_input_anchor_gates is not None
            else 0
        )
        extra_pass_ctrl_p = (
            int(sum(p.numel() for pass_l in self.control_units[1:] for p in pass_l.parameters()))
            + anchor_p
        )
        tail_p = (
            int(sum(p.numel() for p in self.synthesis_in.parameters()))
            + int(sum(p.numel() for p in self.synthesis_out.parameters()))
            + int(sum(p.numel() for p in self.alpha_refinement_head.parameters()))
            + int(self.synthesis_norm.numel())
            + int(self.pass_agg_logits.numel())
        )
        base_unlooped = shared_heavy_p + pass0_ctrl_p + tail_p
        upcycled_equiv = base_unlooped + (len(self.control_units) - 1) * (
            shared_heavy_p + pass0_ctrl_p
        )
        total_etblom = base_unlooped + extra_pass_ctrl_p
        return {
            "enabled": True,
            "block_layers": int(self.config.block_layers),
            "n_passes": int(self.config.n_passes),
            "shared_routed_expert_params": routed_p,
            "shared_attn_proj_params": attn_proj_p,
            "extra_pass_control_params": extra_pass_ctrl_p,
            "total_params": total_etblom,
            "depth_upcycled_equiv_params": upcycled_equiv,
            "vram_weight_savings_pct": round(
                100.0 * (1.0 - float(total_etblom) / float(max(upcycled_equiv, 1))), 2
            ),
            "extra_pass_overhead_pct": round(
                100.0 * float(extra_pass_ctrl_p) / float(max(base_unlooped, 1)), 2
            ),
        }

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_id: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Run `M`-layer Expert-Tied Block Loop across `P` passes + Unlooped Synthesis Tail."""
        if self._identity_bypass or h.ndim != 2 or int(h.shape[0]) == 0:
            return h, {}
        n_a = int(h.shape[0])
        fm8_safe, vm_clean = _sanitize_fm8(fm8_partition_id, n_a, h.device, valid_mask)
        # Sanitize invalid/-1 PAD rows ONCE at entry so backward NEVER sees `0.0 * NaN = NaN`!
        vm_col_b = vm_clean.unsqueeze(-1)
        h_clean = torch.where(vm_col_b, h, torch.zeros_like(h))
        z = h_clean
        pass_states: list[Tensor] = []
        pass_factors: list[Tensor] = []
        last_factor_summary = torch.zeros_like(h_clean)
        router_z_acc = torch.zeros((), device=h.device, dtype=torch.float64)
        n_r_calls = 0

        for p_idx, pass_units in enumerate(self.control_units):
            for l_idx, ctrl in enumerate(pass_units):
                bank = self.routed_banks[l_idx]
                if not isinstance(ctrl, _PerPassControlUnit):
                    raise TypeError(f"Expected _PerPassControlUnit, got {type(ctrl).__name__}")
                if not isinstance(bank, _SharedRoutedExpertBank):
                    raise TypeError(f"Expected _SharedRoutedExpertBank, got {type(bank).__name__}")

                # Re-anchor original cross-sectional features on extra passes (0 dead DDP params!)
                if p_idx > 0 and l_idx == 0 and self.pass_input_anchor_gates is not None:
                    z = z + self.pass_input_anchor_gates[p_idx - 1] * h_clean

                # 1. Per-pass decoupled RMSNorm + FM-8-isolated Cross-Asset Landmark Attention
                z_n1 = ctrl._rms_norm_fp64(z, ctrl.pre_attn_weight)
                attn_out, f_sum = ctrl.attn(z_n1, fm8_safe=fm8_safe, valid_mask=vm_clean)
                last_factor_summary = f_sum
                z_mid = z + attn_out

                # 2. Per-pass decoupled RMSNorm + Router -> SHARED Routed Expert Bank!
                z_n2 = ctrl._rms_norm_fp64(z_mid, ctrl.pre_moe_weight)
                r_logits = ctrl.router(z_n2)
                vm_f64 = vm_clean.unsqueeze(-1)
                denom_rz = (
                    vm_clean.to(dtype=torch.float64).sum() * float(r_logits.shape[-1])
                ).clamp_min(1.0)
                rz_masked = torch.where(
                    vm_f64,
                    r_logits.to(dtype=torch.float64).square(),
                    torch.zeros_like(r_logits, dtype=torch.float64),
                )
                router_z_acc = router_z_acc + rz_masked.sum() / denom_rz
                n_r_calls += 1
                _cap = torch.cuda.is_current_stream_capturing() if h.is_cuda else False
                _gid = int(torch._C._current_graph_task_id())
                _recomputing = _gid >= 0
                _ckpt_frame = _get_active_checkpoint_frame()
                if _recomputing and _ckpt_frame is not None:
                    _snap = ctrl._ckpt_bias_store.read(_ckpt_frame, _gid)
                    eff_bias_tbl = _snap if _snap is not None else ctrl.balance_bias
                else:
                    eff_bias_tbl = ctrl.balance_bias
                    if not _recomputing and _ckpt_frame is not None:
                        ctrl._ckpt_bias_store.record(_ckpt_frame, ctrl.balance_bias)
                if fm8_safe is None:
                    row_bias = eff_bias_tbl[0:1].expand(n_a, -1)
                else:
                    in_tbl = vm_clean & (fm8_safe < _FM8_NUM_BUCKETS)
                    pid_tbl = fm8_safe.clamp(0, _FM8_NUM_BUCKETS - 1)
                    row_bias = torch.where(
                        in_tbl.unsqueeze(-1),
                        eff_bias_tbl.index_select(0, pid_tbl),
                        torch.zeros(
                            (n_a, bank.n_routed), device=h.device, dtype=eff_bias_tbl.dtype
                        ),
                    )
                routed_out, probs = bank(z_n2, r_logits, row_bias)
                # Per-FM-8 isolated Aux-Loss-Free balance bias update in train() ONLY over finite
                # valid non-PAD rows (skipped during CUDA Graph capture & checkpoint recompute!).
                if self.training and torch.is_grad_enabled() and not _cap and not _recomputing:
                    with torch.no_grad():
                        probs_d = probs.detach().to(dtype=torch.float32)
                        row_fin = vm_clean & torch.isfinite(probs_d).all(dim=-1)
                        probs_safe = torch.where(
                            row_fin.unsqueeze(-1), probs_d, torch.zeros_like(probs_d)
                        )
                        tgt = 1.0 / float(bank.n_routed)
                        if fm8_safe is None:
                            v_cnt = row_fin.to(dtype=torch.float32).sum()
                            loads = probs_safe.sum(dim=0) / v_cnt.clamp_min(1.0)
                            diff = tgt - loads
                            step_b = (
                                0.02
                                * torch.sign(diff)
                                * torch.clamp(diff.abs() * bank.n_routed, 0.2, 2.0)
                            )
                            has_v = v_cnt > 0.0
                            cand = ctrl.balance_bias[0] + step_b
                            cand = (cand - cand.mean()).clamp(-4.0, 4.0)
                            safe_ok = has_v & torch.isfinite(cand).all()
                            ctrl.balance_bias[0].copy_(
                                torch.where(safe_ok, cand, ctrl.balance_bias[0])
                            )
                        else:
                            row_ok = row_fin & (fm8_safe < _FM8_NUM_BUCKETS)
                            pid_tbl = fm8_safe.clamp(0, _FM8_NUM_BUCKETS - 1)
                            cnt_b = torch.zeros(
                                (_FM8_NUM_BUCKETS,), device=h.device, dtype=torch.float32
                            )
                            cnt_b.index_add_(0, pid_tbl, row_ok.to(dtype=torch.float32))
                            use_b = torch.zeros(
                                (_FM8_NUM_BUCKETS, bank.n_routed),
                                device=h.device,
                                dtype=torch.float32,
                            )
                            probs_tbl = torch.where(
                                row_ok.unsqueeze(-1), probs_safe, torch.zeros_like(probs_safe)
                            )
                            use_b.index_add_(0, pid_tbl, probs_tbl)
                            loads_b = use_b / cnt_b.clamp_min(1.0).unsqueeze(-1)
                            diff_b = tgt - loads_b
                            step_b = (
                                0.02
                                * torch.sign(diff_b)
                                * torch.clamp(diff_b.abs() * bank.n_routed, 0.2, 2.0)
                            )
                            cand_b = ctrl.balance_bias + step_b
                            cand_b = (cand_b - cand_b.mean(dim=-1, keepdim=True)).clamp(-4.0, 4.0)
                            has_v_b = (cnt_b > 0.0) & torch.isfinite(cand_b).all(dim=-1)
                            ctrl.balance_bias.copy_(
                                torch.where(has_v_b.unsqueeze(-1), cand_b, ctrl.balance_bias)
                            )
                z_cand = z_mid + ctrl.routed_mix_gate * routed_out

                # 3. Fused pure-IEEE FP64 Krasnoselskii-Mann Contractive Pass Transition + RMSNorm
                alpha_km = ctrl.effective_km_alpha()
                z = fused_km_rmsnorm_transition_cuda(z, z_cand, ctrl.km_post_weight, alpha_km)
            pass_states.append(z)
            pass_factors.append(last_factor_summary)

        # 4. Adaptive Multi-Pass Softmax Aggregation (direct gradient highway to ALL passes!)
        p_w = torch.softmax(self.pass_agg_logits.to(dtype=torch.float64), dim=0)
        z_agg = torch.zeros_like(z, dtype=torch.float64)
        f_agg = torch.zeros_like(last_factor_summary, dtype=torch.float64)
        for p_idx in range(len(pass_states)):
            w_p = p_w[p_idx]
            z_agg = z_agg + w_p * pass_states[p_idx].to(dtype=torch.float64)
            f_agg = f_agg + w_p * pass_factors[p_idx].to(dtype=torch.float64)

        # 5. Dedicated Unlooped Cross-Factor Synthesis Tail (Single-Zero `synthesis_out`!)
        syn_cat = torch.cat([z_agg.to(dtype=h.dtype), f_agg.to(dtype=h.dtype)], dim=-1)
        syn_n = _PerPassControlUnit._rms_norm_fp64(syn_cat, self.synthesis_norm)
        delta_h = self.synthesis_out(F.silu(self.synthesis_in(syn_n)))
        delta_h = torch.where(vm_col_b, delta_h, torch.zeros_like(delta_h))
        h_out = h + delta_h

        aux: dict[str, Tensor] = {}
        if float(self.config.w_router_z_loss) > 0.0 and n_r_calls > 0:
            aux["etblom_router_z"] = (
                float(self.config.w_router_z_loss) * (router_z_acc / float(n_r_calls)).float()
            )
        # Per-row Banach/KM Contraction Margin (0-ULP FM-8 isolated, exact q=0.85 => q^2=0.7225!)
        if float(self.config.w_pass_stability) > 0.0 and len(pass_states) >= 2:
            v_rows = vm_clean.to(dtype=torch.float64).sum().clamp_min(1.0)
            row_drifts: list[Tensor] = []
            for p_idx in range(1, len(pass_states)):
                sq = (
                    pass_states[p_idx].to(dtype=torch.float64)
                    - pass_states[p_idx - 1].to(dtype=torch.float64)
                ).pow(2)
                row_d = torch.where(vm_col_b, sq, torch.zeros_like(sq)).mean(dim=-1)
                row_drifts.append(row_d)
            if len(row_drifts) >= 2:
                pen = torch.zeros((), device=h.device, dtype=torch.float64)
                for s_i in range(1, len(row_drifts)):
                    r_pen = F.relu(row_drifts[s_i] - 0.7225 * row_drifts[s_i - 1].detach())
                    r_pen = torch.where(vm_clean, r_pen, torch.zeros_like(r_pen))
                    pen = pen + r_pen.sum() / v_rows
                fp_reg = pen / float(len(row_drifts) - 1)
            else:
                fp_reg = 0.1 * (
                    torch.where(vm_clean, row_drifts[0], torch.zeros_like(row_drifts[0])).sum()
                    / v_rows
                )
            aux["etblom_fp_contraction"] = float(self.config.w_pass_stability) * fp_reg.float()

        return h_out, aux

    def refine_alpha(self, alpha: Tensor, h_base: Tensor, h_enriched: Tensor) -> Tensor:
        """Apply non-zero orthogonal alpha projection to Single-Zero ET-BLoM delta."""
        if self._identity_bypass or alpha.ndim != 2 or h_enriched.shape != h_base.shape:
            return alpha
        diff = h_enriched - h_base
        diff_clean = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
        delta_a = self.alpha_refinement_head(diff_clean)
        n_h = int(alpha.shape[1])
        if int(delta_a.shape[1]) != n_h:
            delta_a = delta_a[:, :n_h]
        return alpha + delta_a


__all__ = [
    "ExpertTiedBlockLoopConfig",
    "ExpertTiedBlockLoopOrgan",
    "resolve_etblom_intermediate_layers",
]

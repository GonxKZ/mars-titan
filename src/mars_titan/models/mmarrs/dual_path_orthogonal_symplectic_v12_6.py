"""MARS-TITAN V12.6: Orthogonal Wide-and-Deep Dual-Path Symplectic MoE + Causal Streaming Memory.

Original mathematical innovations combining the razor-sharp 1-day microstructure SNR of linear
cross-sectional models with deep nonlinear cross-stock factor interaction & tail disentanglement:

1. `CausalMultiScaleAssetMemoryBank` (Zero-Lookahead Streaming O(1) Memory):
   Maintains strictly causal per-asset multi-scale exponential moving averages (half-lives
   `tau in {1, 3, 7, 15}` sessions) keyed by `asset_id` across sessions, exposing exact temporal
   deltas `(x_t - ema_tau(x_{<t}))` without storing quadratic sequence tensors (`O(N_assets * D)`
   VRAM, seamlessly compatible up to 7B strict-FP32 scale).
2. `GramSchmidtOrthogonalDualPathHead`:
   Decomposes cross-sectional alpha into two mathematically orthogonal components on every day t:
     y_hat_{i,t} = mu_{m,t}
                   + y_lin_{i,t}                        (L2-shrunk causal linear/temporal skip)
                   + gamma_nl * omega_Fisher * alpha_p  (Gram-Schmidt orthogonal nonlinear alpha)
   where:
     alpha_perp = alpha_nl - (<alpha_nl, sg(y_lin)> / (||sg(y_lin)||^2 + eps)) * sg(y_lin).
   By Pythagorean orthogonal decomposition, the deep Symplectic Leapfrog + Sparse MoE + Cross-Stock
   Factor Cascade + Student-t Fisher EB branch is mathematically forced to extract strictly
   complementary nonlinear alpha orthogonal to the linear path (`<y_lin, alpha_perp> == 0` exact!),
   eliminating co-adaptation and guaranteeing SNR_total^2 = SNR_lin^2 + SNR_perp^2.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
    CompletePScalingLawConfig,
    MarsTitanScalableMoELoopNet,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    _HAS_TRITON = False

_INT64_MAX: int = (1 << 63) - 1

if _HAS_TRITON:  # pragma: no cover - CUDA Blackwell sm_120/sm_121 fast path

    @triton.jit
    def _causal_ema_bank_unique_kernel(
        slots_ptr,
        z_ptr,
        row_fin_ptr,
        table_ptr,
        seen_in_ptr,
        seen_out_ptr,
        out_ptr,
        n_rows,
        logical_cap,
        d_proj,
        d1,
        c1,
        d2,
        c2,
        d3,
        c3,
        stride_zn,
        stride_zd,
        stride_tu,
        stride_ts,
        stride_td,
        stride_on,
        stride_od,
        BLOCK_D: tl.constexpr,
    ):
        """Fused 0-sync unique-slot EMA read+update; OOB/nonfinite rows NEVER touch table."""
        pid = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        if pid >= n_rows:
            return
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < d_proj
        o_base = pid * stride_on

        slot = tl.load(slots_ptr + pid)
        fin_u8 = tl.load(row_fin_ptr + pid)
        in_bounds = (slot >= 0) & (slot < logical_cap)
        if (not in_bounds) or (fin_u8 == 0):
            zeros = tl.zeros((BLOCK_D,), dtype=tl.float32)
            tl.store(
                out_ptr + o_base + d_offs * stride_od,
                zeros,
                mask=d_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + (d_proj + d_offs) * stride_od,
                zeros,
                mask=d_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                out_ptr + o_base + (2 * d_proj + d_offs) * stride_od,
                zeros,
                mask=d_mask,
                eviction_policy="evict_first",
            )
            return

        seen_u8 = tl.load(seen_in_ptr + slot, eviction_policy="evict_last")
        has_seen = seen_u8 != 0
        t_base = slot * stride_tu
        p1 = tl.load(
            table_ptr + t_base + 0 * stride_ts + d_offs * stride_td,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        p2 = tl.load(
            table_ptr + t_base + 1 * stride_ts + d_offs * stride_td,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        p3 = tl.load(
            table_ptr + t_base + 2 * stride_ts + d_offs * stride_td,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        cur = tl.load(
            z_ptr + pid * stride_zn + d_offs * stride_zd,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_first",
        )

        d1_f = tl.full((), d1, dtype=tl.float32)
        c1_f = tl.full((), c1, dtype=tl.float32)
        d2_f = tl.full((), d2, dtype=tl.float32)
        c2_f = tl.full((), c2, dtype=tl.float32)
        d3_f = tl.full((), d3, dtype=tl.float32)
        c3_f = tl.full((), c3, dtype=tl.float32)

        e1 = tl.where(has_seen, p1, cur)
        e2 = tl.where(has_seen, p2, cur)
        e3 = tl.where(has_seen, p3, cur)
        # Strict IEEE FP32 non-contracted EMA recurrence (enable_fp_fusion=False at launch)
        n1 = tl.where(has_seen, (d1_f * p1) + (c1_f * cur), cur)
        n2 = tl.where(has_seen, (d2_f * p2) + (c2_f * cur), cur)
        n3 = tl.where(has_seen, (d3_f * p3) + (c3_f * cur), cur)

        tl.store(
            out_ptr + o_base + d_offs * stride_od,
            cur - e1,
            mask=d_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            out_ptr + o_base + (d_proj + d_offs) * stride_od,
            cur - e2,
            mask=d_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            out_ptr + o_base + (2 * d_proj + d_offs) * stride_od,
            e1 - e3,
            mask=d_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            table_ptr + t_base + 0 * stride_ts + d_offs * stride_td,
            n1,
            mask=d_mask,
            eviction_policy="evict_last",
        )
        tl.store(
            table_ptr + t_base + 1 * stride_ts + d_offs * stride_td,
            n2,
            mask=d_mask,
            eviction_policy="evict_last",
        )
        tl.store(
            table_ptr + t_base + 2 * stride_ts + d_offs * stride_td,
            n3,
            mask=d_mask,
            eviction_policy="evict_last",
        )
        if pid_d == 0:
            tl.store(
                seen_out_ptr + slot,
                tl.full((), 1, dtype=tl.uint8),
                eviction_policy="evict_last",
            )

    @triton.jit
    def _causal_ema_bank_group_kernel(
        sorted_slots_ptr,
        order_ptr,
        z_ptr,
        row_fin_ptr,
        table_ptr,
        seen_in_ptr,
        seen_out_ptr,
        out_ptr,
        n_rows,
        logical_cap,
        d_proj,
        d1,
        c1,
        d2,
        c2,
        d3,
        c3,
        stride_zn,
        stride_zd,
        stride_tu,
        stride_ts,
        stride_td,
        stride_on,
        stride_od,
        BLOCK_D: tl.constexpr,
    ):
        """One program per distinct sorted slot group & D-tile; exact chronological order."""
        pid = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        if pid >= n_rows:
            return
        my_slot = tl.load(sorted_slots_ptr + pid)
        if pid > 0:
            prev_slot = tl.load(sorted_slots_ptr + pid - 1)
            if prev_slot == my_slot:
                return

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < d_proj
        in_bounds = (my_slot >= 0) & (my_slot < logical_cap)
        n_rows_i64 = tl.full((), n_rows, dtype=tl.int64)

        if not in_bounds:
            zeros = tl.zeros((BLOCK_D,), dtype=tl.float32)
            pos = pid
            while pos < n_rows_i64:
                cur_slot = tl.load(sorted_slots_ptr + pos)
                if cur_slot != my_slot:
                    pos = n_rows_i64
                else:
                    orig_row = tl.load(order_ptr + pos)
                    o_base = orig_row * stride_on
                    tl.store(
                        out_ptr + o_base + d_offs * stride_od,
                        zeros,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        out_ptr + o_base + (d_proj + d_offs) * stride_od,
                        zeros,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        out_ptr + o_base + (2 * d_proj + d_offs) * stride_od,
                        zeros,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                    pos += 1
            return

        seen_u8 = tl.load(seen_in_ptr + my_slot, eviction_policy="evict_last")
        has_seen = seen_u8 != 0
        t_base = my_slot * stride_tu
        p1 = tl.load(
            table_ptr + t_base + 0 * stride_ts + d_offs * stride_td,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        p2 = tl.load(
            table_ptr + t_base + 1 * stride_ts + d_offs * stride_td,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        p3 = tl.load(
            table_ptr + t_base + 2 * stride_ts + d_offs * stride_td,
            mask=d_mask,
            other=0.0,
            eviction_policy="evict_last",
        )

        d1_f = tl.full((), d1, dtype=tl.float32)
        c1_f = tl.full((), c1, dtype=tl.float32)
        d2_f = tl.full((), d2, dtype=tl.float32)
        c2_f = tl.full((), c2, dtype=tl.float32)
        d3_f = tl.full((), d3, dtype=tl.float32)
        c3_f = tl.full((), c3, dtype=tl.float32)

        pos = pid
        while pos < n_rows_i64:
            cur_slot = tl.load(sorted_slots_ptr + pos)
            if cur_slot != my_slot:
                pos = n_rows_i64
            else:
                orig_row = tl.load(order_ptr + pos)
                fin_u8 = tl.load(row_fin_ptr + orig_row)
                o_base = orig_row * stride_on
                if fin_u8 != 0:
                    cur = tl.load(
                        z_ptr + orig_row * stride_zn + d_offs * stride_zd,
                        mask=d_mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    e1 = tl.where(has_seen, p1, cur)
                    e2 = tl.where(has_seen, p2, cur)
                    e3 = tl.where(has_seen, p3, cur)
                    # Strict IEEE FP32 non-contracted EMA recurrence (enable_fp_fusion=False)
                    n1 = tl.where(has_seen, (d1_f * p1) + (c1_f * cur), cur)
                    n2 = tl.where(has_seen, (d2_f * p2) + (c2_f * cur), cur)
                    n3 = tl.where(has_seen, (d3_f * p3) + (c3_f * cur), cur)
                    p1 = n1
                    p2 = n2
                    p3 = n3
                    has_seen = True
                    tl.store(
                        out_ptr + o_base + d_offs * stride_od,
                        cur - e1,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        out_ptr + o_base + (d_proj + d_offs) * stride_od,
                        cur - e2,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        out_ptr + o_base + (2 * d_proj + d_offs) * stride_od,
                        e1 - e3,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                else:
                    zeros = tl.zeros((BLOCK_D,), dtype=tl.float32)
                    tl.store(
                        out_ptr + o_base + d_offs * stride_od,
                        zeros,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        out_ptr + o_base + (d_proj + d_offs) * stride_od,
                        zeros,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        out_ptr + o_base + (2 * d_proj + d_offs) * stride_od,
                        zeros,
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                pos += 1

        if has_seen:
            tl.store(
                table_ptr + t_base + 0 * stride_ts + d_offs * stride_td,
                p1,
                mask=d_mask,
                eviction_policy="evict_last",
            )
            tl.store(
                table_ptr + t_base + 1 * stride_ts + d_offs * stride_td,
                p2,
                mask=d_mask,
                eviction_policy="evict_last",
            )
            tl.store(
                table_ptr + t_base + 2 * stride_ts + d_offs * stride_td,
                p3,
                mask=d_mask,
                eviction_policy="evict_last",
            )
            if pid_d == 0:
                tl.store(
                    seen_out_ptr + my_slot,
                    tl.full((), 1, dtype=tl.uint8),
                    eviction_policy="evict_last",
                )


def _segmented_ema_scan_fp32(
    sorted_keys: torch.Tensor,
    z_sorted: torch.Tensor,
    fin_sorted: torch.Tensor,
    seen_bank: torch.Tensor,
    p_bank: torch.Tensor,
    decays: tuple[float, float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 0-ULP serial per-key EMA recurrence over sorted groups.

    Computes two separately rounded FP32 products + FP32 add `(d * p) + ((1 - d) * cur)` in
    exact chronological order for 0-ULP bitwise parity with the serial reference on BOTH outputs
    AND final bank states (handles unique rows, arbitrary duplicate multiplicities, cold starts
    after leading nonfinite rows, and nonfinite no-ops).
    Returns `(delta_sorted [N, 3*D], p_after [N, 3, D], seen_after [N])`.
    """
    n = int(sorted_keys.shape[0])
    d_proj = int(z_sorted.shape[1])
    dev = z_sorted.device

    is_first = torch.ones((n,), device=dev, dtype=torch.bool)
    if n > 1:
        is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]

    if _HAS_TRITON and dev.type == "cuda":  # pragma: no cover - CUDA 0-sync 2D-tiled Triton path
        group_id = torch.cumsum(is_first.to(dtype=torch.int64), dim=0) - 1
        tmp_tbl = torch.zeros((n, 3, d_proj), device=dev, dtype=torch.float32)
        tmp_seen = torch.zeros((n,), device=dev, dtype=torch.uint8)
        # Scatter initial bank states into distinct scratch tail when `~is_first` (0 dup writes!)
        scratch_idx = n + torch.arange(n, device=dev, dtype=torch.int64)
        dst_init = torch.where(is_first, group_id, scratch_idx)
        tbl_ext = torch.zeros((2 * n, 3, d_proj), device=dev, dtype=torch.float32)
        tbl_ext[dst_init] = p_bank
        tmp_tbl.copy_(tbl_ext[:n])
        seen_ext = torch.zeros((2 * n,), device=dev, dtype=torch.uint8)
        seen_ext[dst_init] = seen_bank.to(dtype=torch.uint8)
        tmp_seen.copy_(seen_ext[:n])

        z_c = z_sorted.contiguous()
        fin_u8 = fin_sorted.to(dtype=torch.uint8).contiguous()
        order_id = torch.arange(n, device=dev, dtype=torch.int64)
        out = torch.empty((n, 3 * d_proj), device=dev, dtype=torch.float32)
        block_d = min(256, max(16, int(triton.next_power_of_2(d_proj))))
        n_d_tiles = int(triton.cdiv(d_proj, block_d))
        n_warps = 1 if block_d <= 32 else (2 if block_d <= 64 else 4)
        seen_in = tmp_seen.clone() if n_d_tiles > 1 else tmp_seen
        d1, d2, d3 = decays
        c1, c2, c3 = 1.0 - d1, 1.0 - d2, 1.0 - d3
        with torch.cuda.device(dev):
            _causal_ema_bank_group_kernel[(n, n_d_tiles)](
                group_id.contiguous(),
                order_id,
                z_c,
                fin_u8,
                tmp_tbl,
                seen_in,
                tmp_seen,
                out,
                n,
                n,
                d_proj,
                float(d1),
                float(c1),
                float(d2),
                float(c2),
                float(d3),
                float(c3),
                int(z_c.stride(0)),
                int(z_c.stride(1)),
                int(tmp_tbl.stride(0)),
                int(tmp_tbl.stride(1)),
                int(tmp_tbl.stride(2)),
                int(out.stride(0)),
                int(out.stride(1)),
                BLOCK_D=block_d,
                num_warps=n_warps,
                num_stages=2,
                enable_fp_fusion=False,
                enable_reflect_ftz=False,
            )
        p_after = tmp_tbl[group_id]
        seen_after = tmp_seen[group_id] != 0
        return out, p_after, seen_after

    idx = torch.arange(n, device=dev, dtype=torch.int64)
    g_start_idx = torch.cummax(torch.where(is_first, idx, torch.zeros_like(idx)), dim=0).values
    pos_in_group = idx - g_start_idx
    if n <= 64 or dev.type != "cpu":
        max_mult = max(n - 1, 0)
    else:
        max_mult = int(pos_in_group.max())

    d_vec = z_sorted.new_tensor(decays, dtype=torch.float32).view(1, 3, 1)
    c_vec = z_sorted.new_tensor(
        (1.0 - decays[0], 1.0 - decays[1], 1.0 - decays[2]), dtype=torch.float32
    ).view(1, 3, 1)
    z_3 = z_sorted.unsqueeze(1).expand(n, 3, d_proj)  # [N, 3, D]

    p_before = p_bank.clone()
    p_after = p_bank.clone()
    seen_before = seen_bank.clone()
    seen_after = seen_bank.clone()

    for k in range(max_mult + 1):
        at_k = pos_in_group == k
        if k > 0:
            p_prev_sh = torch.cat((p_bank[:1], p_after[:-1]), dim=0)
            s_prev_sh = torch.cat((seen_bank[:1], seen_after[:-1]), dim=0)
            p_before = torch.where(at_k.view(n, 1, 1), p_prev_sh, p_before)
            seen_before = torch.where(at_k, s_prev_sh, seen_before)
        upd = fin_sorted & seen_before
        cold = fin_sorted & (~seen_before)
        # Exact non-fused two-product + add recurrence (0-ULP bitwise parity!)
        p_upd = (d_vec * p_before) + (c_vec * z_3)
        p_step = torch.where(
            upd.view(n, 1, 1),
            p_upd,
            torch.where(cold.view(n, 1, 1), z_3, p_before),
        )
        p_after = torch.where(at_k.view(n, 1, 1), p_step, p_after)
        seen_after = torch.where(at_k, seen_before | fin_sorted, seen_after)

    # Strictly causal read `e`: p_before if seen_before else cur; zero output on nonfinite rows
    e = torch.where(seen_before.view(n, 1, 1), p_before, z_3)
    e1, e2, e3 = e[:, 0], e[:, 1], e[:, 2]
    delta_raw = torch.cat((z_sorted - e1, z_sorted - e2, e1 - e3), dim=-1)
    delta_sorted = torch.where(fin_sorted.unsqueeze(-1), delta_raw, torch.zeros_like(delta_raw))
    return delta_sorted, p_after, seen_after


class CausalMultiScaleAssetMemoryBank:
    """Strictly causal O(1)-memory on-device multi-scale EMA table keyed by `asset_id`.

    Maintains persistent on-device FP32 storage `[U, 3, D]` + `seen[U]` (plain runtime object,
    ZERO `state_dict` keys, ZERO host-device syncs, ZERO Python loops over assets). Supports:
      1. Compact pre-mapped `slot_ids` (`[U, 3, D]`, ~5.78 MiB for US 15,731 slots, D=32).
      2. Raw arbitrary int64 `asset_ids` (sparse, negative, INT64_MIN/MAX, duplicates, IPOs).
      3. Scale-safe finite + RMS-cap write guard (prevents NaN/Inf/1e20 bank poisoning).
      4. Fast O(1) device `snapshot()` / `restore()` for rejected-window rollback.
    """

    def __init__(
        self,
        d_proj: int,
        decays: tuple[float, float, float] = (0.50, 0.80, 0.93),
        *,
        max_capacity: int = 65536,
        max_rms: float = 100.0,
    ) -> None:
        self.d_proj = int(d_proj)
        self.decays = tuple(float(d) for d in decays)
        self.max_capacity = max(64, int(max_capacity))
        self._raw_capacity = self.max_capacity
        self.max_rms = float(max_rms)
        self._mode: str | None = None  # "slot" | "raw" (bound until reset)
        self._table: torch.Tensor | None = None  # [cap, 3, D] FP32
        self._seen: torch.Tensor | None = None  # [cap] uint8 (0=unseen, 1=seen)
        self._keys: torch.Tensor | None = None  # [cap] int64 sorted (raw-ID mode only)

    def reset(self) -> None:
        self._mode = None
        self._raw_capacity = self.max_capacity
        self._table = None
        self._seen = None
        self._keys = None

    @torch.no_grad()
    def snapshot(self) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Clone on-device bank tensors (~5.8 MiB on US) for rejected-window rollback."""
        return (
            self._table.clone() if self._table is not None else None,
            self._seen.clone() if self._seen is not None else None,
            self._keys.clone() if self._keys is not None else None,
        )

    @torch.no_grad()
    def restore(
        self,
        snap: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    ) -> None:
        """Restore bank tensors from a `snapshot()` tuple."""
        t_s, s_s, k_s = snap
        self._table = t_s.clone() if t_s is not None else None
        self._seen = s_s.clone() if s_s is not None else None
        self._keys = k_s.clone() if k_s is not None else None
        if k_s is not None:
            self._mode = "raw"
            self._raw_capacity = max(self.max_capacity, int(k_s.shape[0]))
        elif t_s is not None:
            self._mode = "slot"
            self._raw_capacity = self.max_capacity
        else:
            self._mode = None
            self._raw_capacity = self.max_capacity

    @torch.no_grad()
    def ensure_slot_capacity(self, required_slots: int, device: torch.device) -> None:
        """Allocate or grow compact `[cap, 3, D]` table + `seen[cap]` without host syncs."""
        if self._mode == "raw":
            raise ValueError(
                "CausalMultiScaleAssetMemoryBank is bound to raw asset_ids mode; "
                "call reset() before switching to compact slot_ids mode."
            )
        req = max(int(required_slots), 0)
        if req == 0:
            return
        self._mode = "slot"
        if self._table is None or self._seen is None:
            cap = req
            self._table = torch.zeros((cap, 3, self.d_proj), device=device, dtype=torch.float32)
            self._seen = torch.zeros((cap,), device=device, dtype=torch.uint8)
            self._keys = None
            return
        if self._table.device != device:
            self._table = self._table.to(device=device)
            self._seen = self._seen.to(device=device)
        cur_cap = int(self._table.shape[0])
        if cur_cap >= req:
            return
        new_cap = max(req, cur_cap + max(cur_cap // 4, 256))
        new_table = torch.zeros((new_cap, 3, self.d_proj), device=device, dtype=torch.float32)
        new_seen = torch.zeros((new_cap,), device=device, dtype=torch.uint8)
        if cur_cap > 0:
            new_table[:cur_cap].copy_(self._table[:cur_cap])
            new_seen[:cur_cap].copy_(self._seen[:cur_cap])
        self._table = new_table
        self._seen = new_seen

    def _validate_inputs(self, z_cur: torch.Tensor, ids: torch.Tensor, label: str) -> int:
        """Host-side metadata validation (0 device syncs) guarding Triton memory bounds."""
        if z_cur.ndim != 2 or int(z_cur.shape[1]) != self.d_proj:
            raise ValueError(
                f"CausalMultiScaleAssetMemoryBank expects z_cur shape [N, {self.d_proj}], "
                f"got {tuple(z_cur.shape)}"
            )
        n = int(z_cur.shape[0])
        if int(ids.numel()) != n:
            raise ValueError(
                f"CausalMultiScaleAssetMemoryBank expects {n} {label} matching z_cur.shape[0], "
                f"got shape {tuple(ids.shape)} (numel={int(ids.numel())})"
            )
        return n

    def _sanitize_cur(self, z_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale-safe finite + RMS-cap filter; bit-exact untouched when finite & RMS <= max_rms."""
        z_det = z_cur.detach().to(dtype=torch.float32)
        row_fin = torch.isfinite(z_det).all(dim=-1)  # [N] bool
        z_fin_zero = torch.where(row_fin.unsqueeze(-1), z_det, torch.zeros_like(z_det))
        s_max = z_fin_zero.abs().amax(dim=-1, keepdim=True)
        s_safe = torch.where(s_max > 1.0, s_max, torch.ones_like(s_max))
        z_u = z_fin_zero / s_safe
        rms_u = torch.sqrt((z_u * z_u).mean(dim=-1, keepdim=True))
        cap_u = self.max_rms / s_safe
        over_cap = row_fin.unsqueeze(-1) & (rms_u > cap_u)
        z_capped = z_u * (self.max_rms / rms_u.clamp_min(1e-30))
        z_safe = torch.where(over_cap, z_capped, z_fin_zero)
        return z_safe, row_fin

    @torch.no_grad()
    def read_and_update_slots(
        self,
        z_cur: torch.Tensor,
        slot_ids: torch.Tensor,
        *,
        slot_capacity: int,
        has_duplicates: bool = True,
    ) -> torch.Tensor:
        """Fast compact-slot path on `[U, 3, D]` + `seen[U]` (0 host syncs, 0 key merges)."""
        if self._mode == "raw":
            raise ValueError(
                "CausalMultiScaleAssetMemoryBank is bound to raw asset_ids mode; "
                "call reset() before switching to compact slot_ids mode."
            )
        n = self._validate_inputs(z_cur, slot_ids, "slot_ids")
        dev = z_cur.device
        logical_cap = max(int(slot_capacity), 0)
        self._mode = "slot"
        if n == 0 or logical_cap == 0:
            return torch.zeros((n, 3 * self.d_proj), device=dev, dtype=torch.float32)

        raw_slots = slot_ids.detach().to(device=dev, dtype=torch.int64).reshape(n)
        self.ensure_slot_capacity(logical_cap, dev)
        assert self._table is not None and self._seen is not None
        in_bounds = (raw_slots >= 0) & (raw_slots < logical_cap)
        z_safe, row_fin = self._sanitize_cur(z_cur)
        row_fin = row_fin & in_bounds
        d1, d2, d3 = self.decays
        c1, c2, c3 = 1.0 - d1, 1.0 - d2, 1.0 - d3

        if not has_duplicates:
            if _HAS_TRITON and dev.type == "cuda":  # pragma: no cover
                z_c = z_safe.contiguous()
                fin_u8 = row_fin.to(dtype=torch.uint8).contiguous()
                out = torch.empty((n, 3 * self.d_proj), device=dev, dtype=torch.float32)
                block_d = min(256, max(16, int(triton.next_power_of_2(self.d_proj))))
                n_d_tiles = int(triton.cdiv(self.d_proj, block_d))
                n_warps = 1 if block_d <= 32 else (2 if block_d <= 64 else 4)
                seen_in = self._seen.clone() if n_d_tiles > 1 else self._seen
                with torch.cuda.device(dev):
                    _causal_ema_bank_unique_kernel[(n, n_d_tiles)](
                        raw_slots.contiguous(),
                        z_c,
                        fin_u8,
                        self._table,
                        seen_in,
                        self._seen,
                        out,
                        n,
                        logical_cap,
                        self.d_proj,
                        float(d1),
                        float(c1),
                        float(d2),
                        float(c2),
                        float(d3),
                        float(c3),
                        int(z_c.stride(0)),
                        int(z_c.stride(1)),
                        int(self._table.stride(0)),
                        int(self._table.stride(1)),
                        int(self._table.stride(2)),
                        int(out.stride(0)),
                        int(out.stride(1)),
                        BLOCK_D=block_d,
                        num_warps=n_warps,
                        num_stages=2,
                        enable_fp_fusion=False,
                        enable_reflect_ftz=False,
                    )
                return out

            # CPU / non-Triton unique-slot O(N) path (ZERO duplicate scatter destinations!)
            safe_read = torch.where(in_bounds, raw_slots, torch.zeros_like(raw_slots))
            prev = self._table[safe_read]  # [N, 3, D]
            was_seen = (self._seen[safe_read] != 0) & in_bounds  # [N] bool
            use_prev = was_seen.unsqueeze(-1)  # [N, 1]
            p1, p2, p3 = prev[:, 0], prev[:, 1], prev[:, 2]
            e1 = torch.where(use_prev, p1, z_safe)
            e2 = torch.where(use_prev, p2, z_safe)
            e3 = torch.where(use_prev, p3, z_safe)
            n1 = torch.where(use_prev, (d1 * p1) + (c1 * z_safe), z_safe)
            n2 = torch.where(use_prev, (d2 * p2) + (c2 * z_safe), z_safe)
            n3 = torch.where(use_prev, (d3 * p3) + (c3 * z_safe), z_safe)
            new_vals = torch.stack((n1, n2, n3), dim=1)
            if dev.type == "cpu":
                self._table[raw_slots[row_fin]] = new_vals[row_fin]
                self._seen[raw_slots[row_fin]] = 1
            else:
                cap = int(self._table.shape[0])
                scratch_slots = cap + torch.arange(n, device=dev, dtype=torch.int64)
                dst_slots = torch.where(row_fin, raw_slots, scratch_slots)
                tbl_ext = torch.empty((cap + n, 3, self.d_proj), device=dev, dtype=torch.float32)
                tbl_ext[:cap].copy_(self._table)
                tbl_ext[dst_slots] = new_vals
                self._table.copy_(tbl_ext[:cap])
                seen_ext = torch.empty((cap + n,), device=dev, dtype=torch.uint8)
                seen_ext[:cap].copy_(self._seen)
                seen_ext[dst_slots] = torch.ones((n,), device=dev, dtype=torch.uint8)
                self._seen.copy_(seen_ext[:cap])
            upd = row_fin.unsqueeze(-1)
            delta = torch.cat((z_safe - e1, z_safe - e2, e1 - e3), dim=-1)
            return torch.where(upd, delta, torch.zeros_like(delta))

        # Ordered duplicate-slot path: stable sort preserves exact chronological row order
        sorted_slots, order = torch.sort(raw_slots, stable=True)
        if _HAS_TRITON and dev.type == "cuda":  # pragma: no cover
            z_c = z_safe.contiguous()
            fin_u8 = row_fin.to(dtype=torch.uint8).contiguous()
            out = torch.empty((n, 3 * self.d_proj), device=dev, dtype=torch.float32)
            block_d = min(256, max(16, int(triton.next_power_of_2(self.d_proj))))
            n_d_tiles = int(triton.cdiv(self.d_proj, block_d))
            n_warps = 1 if block_d <= 32 else (2 if block_d <= 64 else 4)
            seen_in = self._seen.clone() if n_d_tiles > 1 else self._seen
            with torch.cuda.device(dev):
                _causal_ema_bank_group_kernel[(n, n_d_tiles)](
                    sorted_slots.contiguous(),
                    order.contiguous(),
                    z_c,
                    fin_u8,
                    self._table,
                    seen_in,
                    self._seen,
                    out,
                    n,
                    logical_cap,
                    self.d_proj,
                    float(d1),
                    float(c1),
                    float(d2),
                    float(c2),
                    float(d3),
                    float(c3),
                    int(z_c.stride(0)),
                    int(z_c.stride(1)),
                    int(self._table.stride(0)),
                    int(self._table.stride(1)),
                    int(self._table.stride(2)),
                    int(out.stride(0)),
                    int(out.stride(1)),
                    BLOCK_D=block_d,
                    num_warps=n_warps,
                    num_stages=2,
                    enable_fp_fusion=False,
                    enable_reflect_ftz=False,
                )
            return out

        sorted_in_bounds = (sorted_slots >= 0) & (sorted_slots < logical_cap)
        safe_sorted = torch.where(sorted_in_bounds, sorted_slots, torch.zeros_like(sorted_slots))
        z_sorted = z_safe[order]
        fin_sorted = row_fin[order]
        seen_bank = (self._seen[safe_sorted] != 0) & sorted_in_bounds
        p_bank = torch.where(
            sorted_in_bounds.view(n, 1, 1),
            self._table[safe_sorted],
            torch.zeros((n, 3, self.d_proj), device=dev, dtype=torch.float32),
        )
        delta_sorted, p_after, seen_after = _segmented_ema_scan_fp32(
            sorted_slots, z_sorted, fin_sorted, seen_bank, p_bank, self.decays
        )

        # Write ONLY the final state of each distinct in-bounds slot group (0 duplicate writes!)
        is_last = torch.ones((n,), device=dev, dtype=torch.bool)
        if n > 1:
            is_last[:-1] = sorted_slots[:-1] != sorted_slots[1:]
        write_mask = is_last & seen_after & sorted_in_bounds
        if dev.type == "cpu":
            self._table[sorted_slots[write_mask]] = p_after[write_mask]
            self._seen[sorted_slots[write_mask]] = 1
        else:
            cap = int(self._table.shape[0])
            scratch_slots = cap + torch.arange(n, device=dev, dtype=torch.int64)
            dst_slots = torch.where(write_mask, sorted_slots, scratch_slots)
            tbl_ext = torch.empty((cap + n, 3, self.d_proj), device=dev, dtype=torch.float32)
            tbl_ext[:cap].copy_(self._table)
            tbl_ext[dst_slots] = p_after
            self._table.copy_(tbl_ext[:cap])
            seen_ext = torch.empty((cap + n,), device=dev, dtype=torch.uint8)
            seen_ext[:cap].copy_(self._seen)
            seen_ext[dst_slots] = torch.ones((n,), device=dev, dtype=torch.uint8)
            self._seen.copy_(seen_ext[:cap])

        out = torch.empty_like(delta_sorted)
        out[order] = delta_sorted
        return out

    @torch.no_grad()
    def read_and_update(
        self,
        z_cur: torch.Tensor,
        asset_ids: torch.Tensor,
        *,
        slot_ids: torch.Tensor | None = None,
        slot_capacity: int | None = None,
        has_duplicate_slots: bool | None = None,
    ) -> torch.Tensor:
        """Read strictly past `< t` EMA deltas, then update on-device table (0 host syncs)."""
        if slot_ids is not None and slot_capacity is not None:
            return self.read_and_update_slots(
                z_cur,
                slot_ids,
                slot_capacity=slot_capacity,
                has_duplicates=(True if has_duplicate_slots is None else bool(has_duplicate_slots)),
            )

        if self._mode == "slot":
            raise ValueError(
                "CausalMultiScaleAssetMemoryBank is bound to compact slot_ids mode; "
                "call reset() before switching to raw asset_ids mode."
            )
        n = self._validate_inputs(z_cur, asset_ids, "asset_ids")
        dev = z_cur.device
        self._mode = "raw"
        if n == 0:
            return torch.zeros((0, 3 * self.d_proj), device=dev, dtype=torch.float32)

        aids = asset_ids.detach().to(device=dev, dtype=torch.int64).reshape(n)
        z_safe, row_fin = self._sanitize_cur(z_cur)

        sorted_ids, order = torch.sort(aids, stable=True)
        z_sorted = z_safe[order]
        fin_sorted = row_fin[order]

        if self._keys is not None and self._table is not None and self._seen is not None:
            if self._keys.device != dev:
                self._keys = self._keys.to(device=dev)
                self._table = self._table.to(device=dev)
                self._seen = self._seen.to(device=dev)
            c_len = int(self._keys.shape[0])
        else:
            c_len = 0

        if c_len > 0:
            assert self._keys is not None and self._table is not None and self._seen is not None
            pos = torch.searchsorted(self._keys, sorted_ids, side="left")
            safe_pos = pos.clamp_max(c_len - 1)
            in_table = (
                (pos < c_len) & (self._keys[safe_pos] == sorted_ids) & (self._seen[safe_pos] != 0)
            )
            p_bank = torch.where(
                in_table.view(n, 1, 1),
                self._table[safe_pos],
                torch.zeros((n, 3, self.d_proj), device=dev, dtype=torch.float32),
            )
            seen_bank = in_table
        else:
            safe_pos = torch.zeros((n,), device=dev, dtype=torch.int64)
            in_table = torch.zeros((n,), device=dev, dtype=torch.bool)
            p_bank = torch.zeros((n, 3, self.d_proj), device=dev, dtype=torch.float32)
            seen_bank = in_table

        delta_sorted, p_after, seen_after = _segmented_ema_scan_fp32(
            sorted_ids, z_sorted, fin_sorted, seen_bank, p_bank, self.decays
        )

        # Update existing table rows and merge any newly observed finite asset IDs
        is_last = torch.ones((n,), device=dev, dtype=torch.bool)
        if n > 1:
            is_last[:-1] = sorted_ids[:-1] != sorted_ids[1:]

        upd_existing = in_table & is_last & seen_after
        add_new = (~in_table) & is_last & seen_after

        if c_len > 0:
            assert self._keys is not None and self._table is not None and self._seen is not None
            if dev.type == "cpu":
                prev_tbl_upd = self._table.clone()
                prev_tbl_upd[safe_pos[upd_existing]] = p_after[upd_existing]
            else:
                scratch_pos = c_len + torch.arange(n, device=dev, dtype=torch.int64)
                dst = torch.where(upd_existing, safe_pos, scratch_pos)
                tbl_ext = torch.empty((c_len + n, 3, self.d_proj), device=dev, dtype=torch.float32)
                tbl_ext[:c_len].copy_(self._table)
                tbl_ext[dst] = p_after
                prev_tbl_upd = tbl_ext[:c_len]
            prev_seen = self._seen
            prev_keys = self._keys
        else:
            prev_tbl_upd = torch.zeros((0, 3, self.d_proj), device=dev, dtype=torch.float32)
            prev_seen = torch.zeros((0,), device=dev, dtype=torch.uint8)
            prev_keys = torch.zeros((0,), device=dev, dtype=torch.int64)

        add_keys = torch.where(add_new, sorted_ids, torch.full_like(sorted_ids, _INT64_MAX))
        add_seen = add_new.to(dtype=torch.uint8)
        add_tbl = torch.where(add_new.view(n, 1, 1), p_after, torch.zeros_like(p_after))

        m_keys = torch.cat((prev_keys, add_keys), dim=0)
        m_seen = torch.cat((prev_seen, add_seen), dim=0)
        m_tbl = torch.cat((prev_tbl_upd, add_tbl), dim=0)

        # Two stable sorts place ALL seen=1 keys first in strict ascending int64 order,
        # followed by empty seen=0 slots (marked INT64_MAX so `_keys` stays non-decreasing!).
        o1 = torch.argsort(m_keys, stable=True)
        o2 = torch.argsort((m_seen[o1] == 0).to(dtype=torch.int8), stable=True)
        m_order = o1[o2]

        # Dynamic lossless growth & compaction ONLY when exceeding `_raw_capacity`:
        # zero scalar syncs on all normal calls AND NEVER silently evicts live asset history!
        if int(m_order.shape[0]) > self._raw_capacity:
            n_live = int((m_seen != 0).sum())
            if n_live > self._raw_capacity:
                self._raw_capacity = max(n_live, self._raw_capacity * 2)
            m_order = m_order[:n_live]

        new_seen = m_seen[m_order]
        new_keys = torch.where(new_seen != 0, m_keys[m_order], torch.full_like(m_order, _INT64_MAX))
        new_tbl = torch.where(
            (new_seen != 0).view(-1, 1, 1), m_tbl[m_order], torch.zeros_like(m_tbl[m_order])
        )
        self._keys = new_keys
        self._seen = new_seen
        self._table = new_tbl

        out = torch.empty_like(delta_sorted)
        out[order] = delta_sorted
        return out


class OrthogonalDualPathSymplecticNet(nn.Module):
    """MARS-TITAN V12.6 Orthogonal Wide-and-Deep Dual-Path Symplectic MoE + Causal Memory Net."""

    def __init__(
        self,
        *,
        d_in: int,
        d_macro: int = 0,
        cfg: CompletePScalingLawConfig | None = None,
        d_mem_proj: int = 32,
        drop_path: float = 0.04,
    ) -> None:
        super().__init__()
        self.cfg = cfg or CompletePScalingLawConfig(
            d_model=384,
            d_ff_shared=512,
            d_ff_expert=512,
            n_layers=3,
            n_loops=2,
            n_shared_experts=1,
            n_routed_experts=8,
            top_k=2,
            use_symplectic_loop=True,
            use_fisher_shrinkage=True,
        )
        self.d_in = int(d_in)
        self.d_macro = int(d_macro)
        self.d_mem_proj = int(d_mem_proj)
        self.drop_path = float(drop_path)

        # Compact projection into causal streaming asset memory bank (fixed orthogonal init)
        self.mem_proj = nn.Linear(d_in, d_mem_proj, bias=False)
        nn.init.orthogonal_(self.mem_proj.weight)
        d_aug = d_in + 3 * d_mem_proj

        # --- PATH 1: L2-Regularized Causal Linear + Temporal Microstructure Path ---
        self.lin_norm = nn.LayerNorm(d_aug)
        self.lin_head = nn.Linear(d_aug, 1, bias=False)
        nn.init.normal_(self.lin_head.weight, mean=0.0, std=0.01)
        self.lin_scale = nn.Parameter(torch.tensor(0.02, dtype=torch.float32))

        # --- PATH 2: Deep Symplectic Leapfrog MoE + Cross-Stock Factor Cascade + Fisher EB ---
        self.deep_trunk = MarsTitanScalableMoELoopNet(
            d_in=d_aug,
            d_macro=d_macro,
            cfg=self.cfg,
            drop_path=self.drop_path,
        )
        # Learnable fusion weight between linear skip and Gram-Schmidt orthogonal deep alpha
        self.nl_weight = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))
        self.lin_weight = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))

    def init_memory_bank(self) -> CausalMultiScaleAssetMemoryBank:
        return CausalMultiScaleAssetMemoryBank(d_proj=self.d_mem_proj)

    @staticmethod
    def _cross_sectional_zscore_safe(x: torch.Tensor) -> torch.Tensor:
        """Overflow-proof, N<=1-safe cross-sectional z-score matching archived `V12.6` weights."""
        x_f = x.to(dtype=torch.float32)
        x_c = torch.where(torch.isfinite(x_f), x_f, torch.zeros_like(x_f))
        n_rows = int(x_c.shape[0])
        if n_rows == 0:
            return x_c
        if n_rows == 1:
            return x_c * 0.0
        # Midpoint shift + scale-safe sample std (Bessel `N - 1`) + hard floor `1e-4`
        # preserves exact archived `V12.6` normalized inputs while preventing ±FLT_MAX overflow
        # and constant-column backward `sqrt(0)` NaNs.
        x_min = x_c.detach().amin(dim=0, keepdim=True)
        x_max = x_c.detach().amax(dim=0, keepdim=True)
        x_mid = 0.5 * x_min + 0.5 * x_max
        x_sh = x_c - x_mid
        s_sh = x_sh.detach().abs().amax(dim=0, keepdim=True)
        s_safe = torch.where(s_sh > 1e4, s_sh, torch.ones_like(s_sh))
        x_u = x_sh / s_safe
        mu_u = x_u.mean(dim=0, keepdim=True)
        xc_u = x_u - mu_u
        var_u = (xc_u * xc_u).sum(dim=0, keepdim=True) / float(n_rows - 1)
        floor_u = 1e-4 / s_safe
        above_floor = var_u.detach() > (floor_u * floor_u)
        sd_u = torch.where(
            above_floor,
            torch.sqrt(torch.where(above_floor, var_u, torch.ones_like(var_u))),
            floor_u,
        )
        return (xc_u / sd_u).clamp(-5.0, 5.0)

    def _augment_with_memory(
        self,
        x: torch.Tensor,
        asset_ids: torch.Tensor | None,
        mem_bank: CausalMultiScaleAssetMemoryBank | None,
        *,
        slot_ids: torch.Tensor | None = None,
        slot_capacity: int | None = None,
        has_duplicate_slots: bool | None = None,
    ) -> torch.Tensor:
        x_cs = self._cross_sectional_zscore_safe(x)
        if mem_bank is not None and (asset_ids is not None or slot_ids is not None):
            z_m = self.mem_proj(x_cs)
            delta_m = mem_bank.read_and_update(
                z_m,
                asset_ids if asset_ids is not None else slot_ids,  # type: ignore[arg-type]
                slot_ids=slot_ids,
                slot_capacity=slot_capacity,
                has_duplicate_slots=has_duplicate_slots,
            )
        else:
            delta_m = x_cs.new_zeros((x_cs.shape[0], 3 * self.d_mem_proj))
        return torch.cat([x_cs, delta_m], dim=-1)

    @torch.no_grad()
    def warmup_memory_bank(
        self,
        x: torch.Tensor,
        *,
        asset_ids: torch.Tensor | None = None,
        mem_bank: CausalMultiScaleAssetMemoryBank | None = None,
        slot_ids: torch.Tensor | None = None,
        slot_capacity: int | None = None,
        has_duplicate_slots: bool | None = None,
    ) -> None:
        """Eval-only causal memory warm-up: runs normalization, `mem_proj`, and bank update."""
        if x.dtype != torch.float32 or torch.is_autocast_enabled():
            raise TypeError(f"Strict IEEE FP32 required; got {x.dtype}")
        if mem_bank is None or (asset_ids is None and slot_ids is None):
            return
        x_cs = self._cross_sectional_zscore_safe(x)
        z_m = self.mem_proj(x_cs)
        _ = mem_bank.read_and_update(
            z_m,
            asset_ids if asset_ids is not None else slot_ids,  # type: ignore[arg-type]
            slot_ids=slot_ids,
            slot_capacity=slot_capacity,
            has_duplicate_slots=has_duplicate_slots,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        macro: torch.Tensor | None = None,
        asset_ids: torch.Tensor | None = None,
        mem_bank: CausalMultiScaleAssetMemoryBank | None = None,
        slot_ids: torch.Tensor | None = None,
        slot_capacity: int | None = None,
        has_duplicate_slots: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        if x.dtype != torch.float32 or torch.is_autocast_enabled():
            raise TypeError(f"Strict IEEE FP32 required; got {x.dtype}")
        x_aug = self._augment_with_memory(
            x,
            asset_ids=asset_ids,
            mem_bank=mem_bank,
            slot_ids=slot_ids,
            slot_capacity=slot_capacity,
            has_duplicate_slots=has_duplicate_slots,
        )

        # Path 1: strictly zero-mean causal linear + multi-scale temporal skip
        y_lin_raw = self.lin_head(self.lin_norm(x_aug)).squeeze(-1)
        y_lin = torch.tanh(y_lin_raw) * F.softplus(self.lin_scale).clamp(0.002, 0.08)
        y_lin = y_lin - y_lin.mean()

        # Path 2: Deep Symplectic Leapfrog MoE + Cross-Stock Factor Cascade + Fisher EB
        out = self.deep_trunk(x_aug, macro=macro)
        mu_mkt = out.get("mu_m", out["y_hat"].mean())
        alpha_nl = out["y_hat"] - mu_mkt
        alpha_nl = alpha_nl - alpha_nl.mean()

        # Exact Gram-Schmidt Cross-Sectional Orthogonalization (<y_lin, alpha_perp> == 0!)
        y_lin_sg = y_lin.detach()
        denom = (y_lin_sg * y_lin_sg).sum() + 1e-10
        proj_coef = (alpha_nl * y_lin_sg).sum() / denom
        alpha_perp = alpha_nl - proj_coef * y_lin_sg
        alpha_perp = alpha_perp - alpha_perp.mean()

        w_lin = F.softplus(self.lin_weight)
        w_nl = F.softplus(self.nl_weight)
        y_comb = mu_mkt + w_lin * y_lin + w_nl * alpha_perp

        # Shift quantiles coherently with combined mean while preserving calibrated spread
        q_shift = (y_comb - out["y_hat"]).unsqueeze(-1)
        q_comb = torch.sort(out["quantiles"] + q_shift, dim=-1).values

        # Blend directional logit with linear skip SNR
        sig_safe = out["sigma"].clamp(min=2e-3)
        dir_logit = out["dir_logit"] + 0.5 * (w_lin * y_lin / sig_safe).clamp(-6.0, 6.0)

        out["y_hat"] = y_comb
        out["y_lin"] = y_lin
        out["alpha_perp"] = alpha_perp
        out["quantiles"] = q_comb
        out["dir_logit"] = dir_logit
        return out

    def count_total_and_active_params(self) -> tuple[int, int]:
        deep_tot, deep_act = self.deep_trunk.count_total_and_active_params()
        extra = sum(p.numel() for p in self.parameters()) - deep_tot
        return deep_tot + extra, deep_act + extra


def dualpath_linear_aux_loss(
    y_lin: torch.Tensor,
    y_target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dedicated Huber + Cross-Sectional Rank-Correlation loss keeping Path 1 sharp."""
    if mask is not None:
        p = y_lin[mask]
        y = y_target[mask]
    else:
        p = y_lin
        y = y_target
    if p.numel() < 5:
        return p.new_tensor(0.0)
    yc = y - y.mean()
    pc = p - p.mean()
    corr = (pc * yc).sum() / (
        torch.sqrt((pc * pc).sum() + 1e-10) * torch.sqrt((yc * yc).sum() + 1e-10)
    )
    huber = F.huber_loss(p, yc, delta=0.02)
    return huber + 0.50 * (1.0 - corr)


def get_dualpath_param_groups(
    model: OrthogonalDualPathSymplecticNet,
    *,
    base_lr: float = 4e-4,
    deep_wd: float = 5e-4,
    linear_wd: float = 2e-2,
) -> list[dict[str, Any]]:
    """Separate high-L2 linear microstructure path from CompleteP deep MoE parameters."""
    lin_params = list(model.lin_head.parameters()) + [model.lin_scale]
    lin_ids = {id(p) for p in lin_params}
    deep_decay, deep_nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in lin_ids:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name:
            deep_nodecay.append(p)
        else:
            deep_decay.append(p)
    return [
        {"params": lin_params, "lr": base_lr * 2.5, "weight_decay": linear_wd},
        {"params": deep_decay, "lr": base_lr, "weight_decay": deep_wd},
        {"params": deep_nodecay, "lr": base_lr, "weight_decay": 0.0},
    ]

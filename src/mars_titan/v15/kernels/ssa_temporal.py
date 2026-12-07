"""Clean-room V15 Tier A Temporal Selective Sparse Attention (``T-SSA`` / ``v15_k10``).

Implements the dual-clock multi-horizon temporal sparse attention architecture (§18.3.1):
- Strict IEEE FP32 neural tensors + FP64 QK/V reductions & online log-sum-exp + FP64 Knuth
  ``TwoSum`` (with exact Shewchuk ``math.fsum`` cancellation fallback; ``max_abs_err <= 1e-6``).
- Three parallel causal branches fused with an anti-blindness floor (``g_cmp >= 0.10``):
  - Branch A: Unconditional compressed block summary / radix-4 pyramid (strictly causal).
  - Branch B: Top-down ``O(T log T)`` radix-4 tree routing (boundary ancestors expanded
    without reading their contaminated aggregate summaries!) + GQA-shared Top-K fine block
    attention with causal surprise modulation & aux-loss-free load-balance bias.
  - Branch C: Exact causal sliding-window attention (SWA).
- Auto-dense switch for short sequences (``T <= dense_threshold``, default ``1024``) with
  optional ``force_sparse=True`` override for ablation/testing.
- Strict causal availability invariant ``block_end_avail_ts_ns <= decision_ts_ns`` across
  ALL branches (zero partial-block leakage!).
- Single-Zero additive residual (``W_out = 0`` init) AND ``enabled=False => 0.000e+00``
  literal off-switch parity.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from mars_titan.v15.kernels.exact_numerics import compensated_add_torch, softcap_fp64_torch


@dataclass
class TemporalSSATrace:
    """Diagnostic & fixed-graph trace emitted when ``return_trace=True``."""

    mode: str  # "disabled", "dense", or "sparse"
    selected_blocks: torch.Tensor | None  # [B, G, T, K_sel] int64 (-1 = masked)
    selected_block_scores: torch.Tensor | None  # [B, G, T, K_sel] float32
    branch_gates: torch.Tensor | None  # [B, T, 3] float32 (g_cmp, g_slc, g_swa)
    block_usage_counts: torch.Tensor | None  # [N_leaves] float64 (non-anchor usage)
    n_leaves: int = 0
    tree_levels: int = 0
    branch_a_max_nodes_per_query: int = 0
    branch_a_total_scored_nodes: int = 0


def _radix4_causal_frontier_gids(
    hi_leaves: int,
    level_offsets: tuple[int, ...],
    *,
    block_size: int = 64,
) -> list[int]:
    """Prefix-invariant disjoint radix-4 multi-scale frontier covering leaves ``[0, hi_leaves)``.

    Depends **EXCLUSIVELY** on ``(hi_leaves, block_size)`` (derived solely from causal completed
    leaves with ``leaf_end_avail_ts_ns <= decision_ts_ns``) and never on total length ``T``.

    Node count guarantee (per query, for EVERY ``block_size >= 1`` and EVERY ``T``):
    - Sub-64-token fine levels (``block_size * 4**lv < 64``) retain ``16..19`` nodes.
    - Canonical ``>= 64``-token levels retain ``<= 128`` leaves at ``lv == 0`` (when
      ``block_size >= 64``) and ``48..51`` nodes per coarsening step above, strictly bounded by
      the sealed §18.3.1 cap ``128 + 64 * ceil(log_4(max(1, T / 4096)))`` across ALL
      ``block_size >= 1`` (including ``block_size = 2`` at ``T = 16,384`` & ``T = 65,536``)!
    """
    if hi_leaves <= 0:
        return []
    segments: list[tuple[int, int, int]] = []
    rem = int(hi_leaves)
    lv = 0
    n_lv = len(level_offsets)
    blk = max(1, int(block_size))
    while rem > 0:
        span_tokens = blk * (4**lv)
        if span_tokens < 64:
            keep_w = 16
            limit = 32
        elif lv == 0:
            keep_w = 48
            limit = 128
        else:
            keep_w = 48
            limit = 64
        if rem <= limit or lv + 1 >= n_lv:
            segments.append((lv, 0, rem))
            break
        parent_rem = (rem - keep_w) // 4
        cut = parent_rem * 4
        segments.append((lv, cut, rem))
        rem = parent_rem
        lv += 1
    gids: list[int] = []
    for seg_lv, s0, s1 in reversed(segments):
        off = level_offsets[seg_lv]
        gids.extend(range(off + s0, off + s1))
    return gids


def _compute_hi_leaves_nlogn(
    leaf_end_b: torch.Tensor,
    leaf_val_b: torch.Tensor,
    dec_b: torch.Tensor,
) -> torch.Tensor:
    """Compute ``hi[t] = max{j + 1 : leaf_val[j] and leaf_end[j] <= dec_b[t]}`` in ``O(T log N)``.

    Uses sorting + prefix-max over valid leaf end timestamps followed by vectorized
    ``torch.searchsorted`` — eliminating ``O(T^2 / block_size)`` query-by-leaf comparison while
    remaining exact even for non-monotonic availability timestamps.
    """
    valid_idx = torch.nonzero(leaf_val_b, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return torch.zeros_like(dec_b, dtype=torch.int64)
    v_ends = leaf_end_b[valid_idx]
    order = torch.argsort(v_ends, stable=True)
    sorted_ends = v_ends[order]
    sorted_jp1 = valid_idx[order] + 1
    pref_max_jp1 = torch.cummax(sorted_jp1, dim=0).values
    pos = torch.searchsorted(sorted_ends, dec_b, right=True) - 1
    has_any = pos >= 0
    safe_pos = torch.clamp(pos, min=0)
    return torch.where(has_any, pref_max_jp1[safe_pos], torch.zeros_like(dec_b, dtype=torch.int64))


def _compute_hi_leaves_joint_nlogn(
    leaf_end_b: torch.Tensor,
    leaf_max_pos_b: torch.Tensor,
    leaf_val_b: torch.Tensor,
    dec_b: torch.Tensor,
) -> torch.Tensor:
    """Exact joint frontier ``hi[q] = max({0} U {j+1 : val[j] & end[j]<=dec[q] & max_pos[j]<=q})``.

    Runs in ``O((T + N_leaves) log N_leaves)`` with ZERO dependence on any future leaf
    ``leaf_max_pos[j] > q`` (Pass 8B #5):
    - Fast path: when valid ``leaf_end`` and ``leaf_max_pos`` are both non-decreasing, the
      joint prefix equals ``min(hi_ts, hi_pos)`` via vectorized ``searchsorted``.
    - General path (non-monotonic availability timestamps): sweeps ``q = 0..T-1`` inserting
      only leaves with ``leaf_max_pos[j] <= q`` into a coordinate-compressed Fenwick max tree
      keyed by ``leaf_end[j]``.
    """
    seq_len = int(dec_b.shape[0])
    device = dec_b.device
    valid_idx = torch.nonzero(leaf_val_b, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return torch.zeros(seq_len, dtype=torch.int64, device=device)

    v_ends = leaf_end_b[valid_idx]
    v_mps = leaf_max_pos_b[valid_idx]
    is_mono_end = valid_idx.numel() <= 1 or bool((v_ends[1:] >= v_ends[:-1]).all().item())
    is_mono_mp = valid_idx.numel() <= 1 or bool((v_mps[1:] >= v_mps[:-1]).all().item())
    if is_mono_end and is_mono_mp:
        q_pos_all = torch.arange(seq_len, dtype=torch.int64, device=device)
        hi_ts = _compute_hi_leaves_nlogn(leaf_end_b, leaf_val_b, dec_b)
        hi_pos = _compute_hi_leaves_nlogn(leaf_max_pos_b, leaf_val_b, q_pos_all)
        return torch.minimum(hi_ts, hi_pos)

    # Exact O((T + N_leaves) log N_leaves) Fenwick max tree over valid leaves with max_pos <= q.
    triples = sorted(
        zip(
            v_mps.tolist(),
            v_ends.tolist(),
            (valid_idx + 1).tolist(),
            strict=True,
        ),
        key=lambda row: row[0],
    )
    uniq_ends = sorted({row[1] for row in triples})
    u_len = len(uniq_ends)
    bit = [0] * (u_len + 1)
    dec_list = dec_b.tolist()
    hi_out = [0] * seq_len
    n_v = len(triples)
    p = 0
    for q in range(seq_len):
        while p < n_v and triples[p][0] <= q:
            r = bisect.bisect_right(uniq_ends, triples[p][1])
            val = triples[p][2]
            idx = r
            while idx <= u_len:
                if val > bit[idx]:
                    bit[idx] = val
                idx += idx & -idx
            p += 1
        r_q = bisect.bisect_right(uniq_ends, dec_list[q])
        best = 0
        idx = r_q
        while idx > 0:
            if bit[idx] > best:
                best = bit[idx]
            idx -= idx & -idx
        hi_out[q] = best
    return torch.tensor(hi_out, dtype=torch.int64, device=device)


def _build_session_leaf_layout(
    seq_len: int,
    block_size: int,
    session_ids: torch.Tensor,
    token_valid: torch.Tensor,
    final_block_complete: bool,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition **valid** tokens strictly within session boundaries into blocks ``<= block_size``.

    Ignores ``token_valid=False`` pad rows completely so appending trailing/same-session or
    cross-session invalid pad rows NEVER inflates leaf fullness, NEVER manufactures an
    unpublished close, and produces literal ``0.000e+00`` drift (Pass 6B-1 OPEN P0 & P0-9).

    Returns:
        ``(n_leaves, leaf_tok_idx [B, N_l, blk], leaf_complete [B, N_l], leaf_exists [B, N_l],
        leaf_next_sess_tok [B, N_l], leaf_last_tok [B, N_l])`` where unused slots carry ``-1``.
    """
    bsz = int(session_ids.shape[0])
    device = session_ids.device
    all_leaves: list[list[tuple[list[int], bool, int]]] = []
    max_leaves = 1
    max_leaf_len = 1
    for b in range(bsz):
        s_list = session_ids[b].tolist()
        v_list = token_valid[b].tolist()
        leaves_b: list[list[int]] = []
        cur: list[int] = []
        prev_s: int | None = None
        for t_idx, (s_val, is_val) in enumerate(zip(s_list, v_list, strict=True)):
            if not is_val:
                continue
            if cur and (s_val != prev_s or len(cur) == block_size):
                leaves_b.append(cur)
                if len(cur) > max_leaf_len:
                    max_leaf_len = len(cur)
                cur = []
            cur.append(t_idx)
            prev_s = s_val
        if cur:
            leaves_b.append(cur)
            if len(cur) > max_leaf_len:
                max_leaf_len = len(cur)
        n_lb = len(leaves_b)
        typed_b: list[tuple[list[int], bool, int]] = []
        for j, toks in enumerate(leaves_b):
            # Strict valid-token fullness: only block_size VALID tokens fill a leaf!
            is_full = len(toks) == block_size
            has_next_leaf = j < n_lb - 1
            # Leaf is complete if full (of valid tokens), followed by another valid leaf,
            # OR final_block_complete=True.
            is_comp = is_full or has_next_leaf or bool(final_block_complete)
            # P0-9: A short leaf closed ONLY because a subsequent valid session starts (when
            # final_block_complete=False) is NOT complete until that next valid token arrives!
            next_sess_tok = (
                leaves_b[j + 1][0]
                if ((not is_full) and has_next_leaf and (not final_block_complete))
                else -1
            )
            typed_b.append((toks, is_comp, next_sess_tok))
        all_leaves.append(typed_b)
        if n_lb > max_leaves:
            max_leaves = n_lb

    tok_arr = np.full((bsz, max_leaves, max_leaf_len), -1, dtype=np.int64)
    comp_arr = np.zeros((bsz, max_leaves), dtype=np.bool_)
    exists_arr = np.zeros((bsz, max_leaves), dtype=np.bool_)
    next_arr = np.full((bsz, max_leaves), -1, dtype=np.int64)
    last_arr = np.full((bsz, max_leaves), -1, dtype=np.int64)
    for b, typed_b in enumerate(all_leaves):
        for j, (toks, is_comp, next_tok) in enumerate(typed_b):
            exists_arr[b, j] = True
            comp_arr[b, j] = is_comp
            next_arr[b, j] = next_tok
            last_arr[b, j] = toks[-1]
            tok_arr[b, j, : len(toks)] = toks

    leaf_tok_idx = torch.from_numpy(tok_arr).to(device=device)
    leaf_complete = torch.from_numpy(comp_arr).to(device=device)
    leaf_exists = torch.from_numpy(exists_arr).to(device=device)
    leaf_next_sess_tok = torch.from_numpy(next_arr).to(device=device)
    leaf_last_tok = torch.from_numpy(last_arr).to(device=device)
    return max_leaves, leaf_tok_idx, leaf_complete, leaf_exists, leaf_next_sess_tok, leaf_last_tok


def sealed_branch_a_node_budget(seq_len: int) -> int:
    """Sealed §18.3.1 per-query Branch A node budget ``128 + 64 * ceil(log_4(T / 4096))``."""
    if seq_len <= 4096:
        return 128
    ratio = float(seq_len) / 4096.0
    return 128 + 64 * int(math.ceil(math.log(ratio, 4.0)))


_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _as_checked_signed_int64_tensor(
    t: torch.Tensor, name: str, device: torch.device
) -> torch.Tensor:
    """Validate strictly signed integer torch tensor before casting to ``int64`` (no uint wrap!)."""
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype not in _SIGNED_INT_TORCH_DTYPES:
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting uint*/bool/float), got {t.dtype}"
        )
    return t.to(device=device, dtype=torch.int64)


def _assert_ieee_float_tensor(x: torch.Tensor, name: str = "x") -> torch.Tensor:
    """Validate strictly IEEE-754 FP32/FP64 tensor (rejects low-precision/int/bool per #1934)."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} violates strict IEEE FP32/FP64 policy: got dtype={x.dtype}")
    return x


def _assert_no_mixed_precision_context(device: torch.device | None = None) -> None:
    """Fail closed under any active mixed-precision context (V15 #1934 strict FP32/FP64)."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "Active mixed-precision casting context is forbidden by V15 #1934 FP32/FP64 policy."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                f"Active mixed-precision casting context on {device.type!r} is forbidden by "
                "V15 #1934 FP32/FP64 policy."
            )


def _assert_strict_fp32_parameters(module: nn.Module) -> None:
    """Verify every module parameter strictly holds ``torch.float32`` (V15 #1934 policy)."""
    for pname, param in module.named_parameters():
        if param.dtype != torch.float32:
            raise TypeError(
                f"Module parameter {pname!r} violates strict IEEE FP32 policy: "
                f"got dtype={param.dtype}"
            )


class _StrictFP32BackwardGuardFn(torch.autograd.Function):
    """Identity forward (``0.000e+00``); enforces ``#1934`` strict FP32 in ``.backward()``."""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, caller: str) -> torch.Tensor:
        ctx.caller = caller  # type: ignore[attr-defined]
        return x

    @staticmethod
    def backward(ctx: object, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        caller = getattr(ctx, "caller", "SSA")
        if grad_out is not None:
            if not isinstance(grad_out, torch.Tensor):
                raise TypeError(
                    f"{caller}.backward violates strict IEEE FP32/FP64 policy (#1934): "
                    f"grad_out must be torch.Tensor or None, got {type(grad_out).__name__}"
                )
            _assert_ieee_float_tensor(grad_out, f"{caller}.backward.grad_out")
            _assert_no_mixed_precision_context(grad_out.device)
        else:
            _assert_no_mixed_precision_context(None)
        from mars_titan.v15.families.dataset_era_adapter import _assert_no_autocast_active

        _assert_no_autocast_active(f"{caller}.backward", tensors=(grad_out,))
        return grad_out, None


def _attach_strict_fp32_backward_guard(
    x: torch.Tensor, caller: str = "TemporalSSA"
) -> torch.Tensor:
    """Attach ``#1934`` strict IEEE FP32/FP64 backward guard (``S1-P1-02``)."""
    if (
        isinstance(x, torch.Tensor)
        and x.is_floating_point()
        and x.requires_grad
        and torch.is_grad_enabled()
    ):
        out = _StrictFP32BackwardGuardFn.apply(x, caller)
        if not isinstance(out, torch.Tensor):
            raise RuntimeError(
                f"_StrictFP32BackwardGuardFn.apply returned unexpected type {type(out).__name__}"
            )
        return out
    return x


def _is_cuda_stream_capturing(device: torch.device) -> bool:
    return bool(
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )


def _ensure_strict_fp32_tensor(x: torch.Tensor, name: str = "x") -> torch.Tensor:
    _assert_ieee_float_tensor(x, name)
    if x.dtype != torch.float32:
        return x.to(torch.float32)
    return x


def _apply_seq_chunked(module: nn.Module, x: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Apply a point-wise module along ``dim=1`` in fixed-size chunks for BLAS prefix invariance.

    Prevents multi-threaded BLAS ``M``-partition shifts (e.g., ``8192 -> 8193`` moving thread
    boundaries at row ``2048``) from introducing 1-ULP FP32 drift on unchanged prefix rows.
    """
    seq_len = int(x.shape[1])
    if seq_len <= chunk:
        return module(x)
    return torch.cat([module(x[:, i : i + chunk, :]) for i in range(0, seq_len, chunk)], dim=1)


def _apply_pointwise_fp64(module: nn.Module, x64: torch.Tensor) -> torch.Tensor:
    """Evaluate an ``nn.Linear`` or ``nn.Sequential(Linear, SiLU, Linear)`` strictly in FP64."""
    if isinstance(module, nn.Linear):
        w64 = module.weight.to(torch.float64)
        b64 = module.bias.to(torch.float64) if module.bias is not None else None
        return torch.nn.functional.linear(x64, w64, b64)
    if isinstance(module, nn.Sequential):
        h = x64
        for sub in module:
            if isinstance(sub, nn.Linear):
                w64 = sub.weight.to(torch.float64)
                b64 = sub.bias.to(torch.float64) if sub.bias is not None else None
                h = torch.nn.functional.linear(h, w64, b64)
            elif isinstance(sub, nn.SiLU):
                h = torch.nn.functional.silu(h)
            else:
                h = sub(h)
        return h
    return module(x64)


def _apply_seq_chunked_fp64(module: nn.Module, x: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """FP64 fixed-chunk projection along ``dim=1`` (BLAS prefix-invariant & FLT_MAX-safe).

    Pass 11B P0-4 & P1-1: prevents FP32 overflow on finite ``FLT_MAX`` future tokens (which
    otherwise creates ``±inf`` -> ``0.0 * inf = NaN`` backward poison!) and preserves
    representable FP32 outputs under large intermediate scales (e.g. ``W_v=4, W_out=0.25``).
    """
    x64 = x if x.dtype == torch.float64 else x.to(torch.float64)
    seq_len = int(x64.shape[1])
    if seq_len <= chunk:
        return _apply_pointwise_fp64(module, x64)
    return torch.cat(
        [_apply_pointwise_fp64(module, x64[:, i : i + chunk, :]) for i in range(0, seq_len, chunk)],
        dim=1,
    )


def tiled_fp32_fp64_softmax_twosum_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    softcap: float = 30.0,
    route_bias: torch.Tensor | None = None,
    block_n: int = 64,
    return_fp64: bool = False,
) -> torch.Tensor:
    """Tiled FP64 QK + softcap/online softmax + Knuth ``TwoSum`` accumulation (FLT_MAX-safe!).

    Computes QK dots, softcap, online log-sum-exp, and compensated ``P @ V`` numerator in FP64
    (accepting FP32 or pre-promoted FP64 ``v`` to preserve representable outputs when ``W_v``
    overflows FP32!) with exact per-key ``TwoSum`` fallback on catastrophic intra-tile cancellation.

    Shapes:
        q: ``[..., Q, D_h]`` (FP32)
        k: ``[..., K, D_h]`` (FP32)
        v: ``[..., K, D_h]`` (FP32 or FP64)
        valid_mask: ``[..., Q, K]`` (bool)
        route_bias: optional ``[..., Q, K]`` (FP32/FP64)

    Returns:
        ``[..., Q, D_h]`` FP32 tensor. All-masked rows return exact ``0.0`` with zero NaNs
        in both forward and backward passes.
    """
    _assert_ieee_float_tensor(q, "q")
    _assert_ieee_float_tensor(k, "k")
    _assert_ieee_float_tensor(v, "v")
    if route_bias is not None:
        _assert_ieee_float_tensor(route_bias, "route_bias")
    _assert_no_mixed_precision_context(q.device)
    q_is_f64 = q.dtype == torch.float64
    k_is_f64 = k.dtype == torch.float64
    v_is_f64 = v.dtype == torch.float64
    k_len = k.shape[-2]
    d_h = q.shape[-1]
    out_shape = q.shape
    if k_len == 0:
        return torch.zeros(
            out_shape, dtype=(torch.float64 if return_fp64 else torch.float32), device=q.device
        )

    # Pad single-query M=1 to M=2 so OpenBLAS uses the identical GEMM microkernel as M>=2,
    # guaranteeing bit-exact 0.000e+00 prefix invariance when bucket cardinality grows 1 -> 2!
    pad_q1 = q.shape[-2] == 1
    if pad_q1:
        q = torch.cat([q, torch.zeros_like(q)], dim=-2)
        valid_mask = torch.cat([valid_mask, torch.zeros_like(valid_mask, dtype=torch.bool)], dim=-2)
        if route_bias is not None:
            route_bias = torch.cat([route_bias, torch.zeros_like(route_bias)], dim=-2)
        out_shape = q.shape

    scale = 1.0 / math.sqrt(float(d_h))
    lead_q = q.shape[:-1]
    m_i = torch.full((*lead_q, 1), float("-inf"), dtype=torch.float64, device=q.device)
    l_i = torch.zeros((*lead_q, 1), dtype=torch.float64, device=q.device)
    o_hi64 = torch.zeros(out_shape, dtype=torch.float64, device=q.device)
    o_lo64 = torch.zeros(out_shape, dtype=torch.float64, device=q.device)
    # Pass 10B P0-2: Per-query active-only term-magnitude tracker (ZERO masked-key leakage!).
    pv_abs_max_seen = torch.zeros((*lead_q, 1), dtype=torch.float64, device=q.device)
    q64 = q if q_is_f64 else q.to(torch.float64)

    for start in range(0, k_len, block_n):
        end = min(start + block_n, k_len)
        k_blk64 = k[..., start:end, :] if k_is_f64 else k[..., start:end, :].to(torch.float64)
        v_blk64 = v[..., start:end, :] if v_is_f64 else v[..., start:end, :].to(torch.float64)
        mask_blk = valid_mask[..., start:end]

        s_raw64 = torch.matmul(q64, k_blk64.transpose(-1, -2)) * scale
        s_fp64 = softcap_fp64_torch(s_raw64, cap=softcap)
        if route_bias is not None:
            s_fp64 = s_fp64 + route_bias[..., start:end].to(torch.float64)

        neg_inf = torch.full_like(s_fp64, float("-inf"))
        s_masked = torch.where(mask_blk, s_fp64, neg_inf)

        m_blk = torch.amax(s_masked, dim=-1, keepdim=True)
        if start == 0:
            m_new = m_blk
            row_active = torch.isfinite(m_new)
            safe_m_new = torch.where(row_active, m_new, torch.zeros_like(m_new))
            elem_active = mask_blk & row_active
            p_exp_in = torch.where(elem_active, s_fp64 - safe_m_new, torch.zeros_like(s_fp64))
            p_blk_64 = torch.where(elem_active, torch.exp(p_exp_in), torch.zeros_like(s_fp64))
            l_new = torch.sum(p_blk_64, dim=-1, keepdim=True)
        else:
            m_new = torch.maximum(m_i, m_blk)
            row_active = torch.isfinite(m_new)
            safe_m_new = torch.where(row_active, m_new, torch.zeros_like(m_new))
            prev_active = torch.isfinite(m_i)
            alpha_exp_in = torch.where(prev_active, m_i - safe_m_new, torch.zeros_like(m_i))
            alpha = torch.where(prev_active, torch.exp(alpha_exp_in), torch.zeros_like(m_i))
            elem_active = mask_blk & row_active
            p_exp_in = torch.where(elem_active, s_fp64 - safe_m_new, torch.zeros_like(s_fp64))
            p_blk_64 = torch.where(elem_active, torch.exp(p_exp_in), torch.zeros_like(s_fp64))
            l_new = l_i * alpha + torch.sum(p_blk_64, dim=-1, keepdim=True)

        # Pass 10B P0-2: Clean non-finite masked keys BEFORE matmul so every finite-active query
        # executes the EXACT same arithmetic regardless of masked future keys (ZERO 0*inf NaN &
        # ZERO masked-key drift!). Track pv_abs_max_seen strictly per query over key_active!
        key_active = elem_active & (p_blk_64 > 0.0)
        v_fin_mask = torch.isfinite(v_blk64)
        v_blk_clean = torch.where(v_fin_mask, v_blk64, torch.zeros_like(v_blk64))
        pv_blk64 = torch.matmul(p_blk_64, v_blk_clean)
        key_has_nonfin = ~v_fin_mask.all(dim=-1)
        q_has_nonfin = (key_active & key_has_nonfin.unsqueeze(-2)).any(dim=-1, keepdim=True)
        if bool(q_has_nonfin.any().item()):
            p_pos = key_active.unsqueeze(-1)
            v_exp = v_blk64.unsqueeze(-3)
            v_safe = torch.where(p_pos, v_exp, torch.zeros_like(v_exp))
            pv_nonfin = torch.sum(p_blk_64.unsqueeze(-1) * v_safe, dim=-2)
            pv_blk64 = torch.where(q_has_nonfin, pv_nonfin, pv_blk64)

        v_key_max = torch.amax(v_blk_clean.abs(), dim=-1)  # [..., K_blk]
        q_tile_pv_max = torch.amax(
            torch.where(key_active, p_blk_64 * v_key_max.unsqueeze(-2), torch.zeros_like(p_blk_64)),
            dim=-1,
            keepdim=True,
        )

        # Pass 8B #16: FP64 Knuth TwoSum inter-tile accumulation (skip redundant tile-0 TwoSum!).
        if start == 0:
            o_hi64 = pv_blk64
            pv_abs_max_seen = q_tile_pv_max
        else:
            alpha_pos = alpha > 0.0
            o_hi_s = torch.where(alpha_pos, o_hi64 * alpha, torch.zeros_like(o_hi64))
            o_lo_s = torch.where(alpha_pos, o_lo64 * alpha, torch.zeros_like(o_lo64))
            o_hi_new, o_lo_new = compensated_add_torch(o_hi_s, o_lo_s, pv_blk64)
            o_lo64 = torch.where(torch.isfinite(o_hi_new), o_lo_new, torch.zeros_like(o_lo_new))
            o_hi64 = o_hi_new
            pv_prev_s = torch.where(
                alpha_pos, pv_abs_max_seen * alpha, torch.zeros_like(pv_abs_max_seen)
            )
            pv_abs_max_seen = torch.maximum(pv_prev_s, q_tile_pv_max)

        m_i = m_new
        l_i = l_new

    valid_row = (l_i > 0.0) & torch.isfinite(m_i)
    safe_l = torch.where(valid_row, l_i, torch.ones_like(l_i))
    o_sum = o_hi64 if k_len <= block_n else (o_hi64 + o_lo64)
    # Pass 10B P0-2 & P2-5: Per-query exact Shewchuk math.fsum fallback strictly on active keys
    # whenever active opposite-sign terms cancel by >= 1e4x (handles arbitrary 3+ tier sweeps
    # like [2^110, 2^55, 1, -2^110, -2^55] with ZERO dependence on masked future keys!).
    cancel_hit = (
        valid_row
        & (pv_abs_max_seen > 0.0)
        & torch.isfinite(o_sum)
        & (o_sum.abs() <= pv_abs_max_seen * 1e-4)
    )
    hit_rows = cancel_hit.any(dim=-1)
    if k_len > 1 and bool(hit_rows.any().item()):
        from fractions import Fraction

        k64_all = k.to(torch.float64)
        v64_all = v if v_is_f64 else v.to(torch.float64)
        o_exact = o_sum.detach().clone()
        hit_coords = torch.nonzero(hit_rows, as_tuple=False).tolist()
        for coord in hit_coords:
            lead_idx = tuple(coord[:-1])
            q_idx = int(coord[-1])
            m_q = float(m_i[lead_idx][q_idx, 0].item())
            m_row = valid_mask[lead_idx][q_idx]
            act_k = torch.nonzero(m_row, as_tuple=False).squeeze(-1)
            if act_k.numel() == 0:
                continue
            q_vec = q64[lead_idx][q_idx : q_idx + 1, :]
            k_sel = k64_all[lead_idx][act_k, :]
            s_vec = softcap_fp64_torch(
                torch.matmul(q_vec, k_sel.transpose(-1, -2)).squeeze(0) * scale, cap=softcap
            )
            if route_bias is not None:
                s_vec = s_vec + route_bias[lead_idx][q_idx, act_k].to(torch.float64)
            p_vec = torch.exp(s_vec - m_q)
            pos_sel = p_vec > 0.0
            if not bool(pos_sel.any().item()):
                continue
            p_pos_v = p_vec[pos_sel]
            v_pos_m = v64_all[lead_idx][act_k[pos_sel], :]
            terms = (p_pos_v.unsqueeze(-1) * v_pos_m).detach().cpu()
            for d_i in range(d_h):
                if not bool(cancel_hit[lead_idx][q_idx, d_i].item()):
                    continue
                col_vals = terms[:, d_i].tolist()
                if not all(math.isfinite(tv) for tv in col_vals):
                    continue
                try:
                    val_f = math.fsum(col_vals)
                except OverflowError:
                    val_f = float(sum((Fraction(tv) for tv in col_vals), Fraction(0)))
                o_exact[lead_idx][q_idx, d_i] = val_f
        o_sum = o_sum + (o_exact - o_sum.detach()) if o_sum.requires_grad else o_exact

    o_64 = torch.where(valid_row, o_sum / safe_l, torch.zeros_like(o_hi64))
    out_t = o_64 if return_fp64 else o_64.to(torch.float32)
    return out_t[..., :1, :] if pad_q1 else out_t


def tiled_fp32_fp64_softmax_twosum_gathered_attn(
    q: torch.Tensor,
    k_g: torch.Tensor,
    v_g: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    softcap: float = 30.0,
    route_bias: torch.Tensor | None = None,
    block_n: int = 64,
    return_fp64: bool = False,
) -> torch.Tensor:
    """Tiled FP64 QK + online-softmax + Knuth ``TwoSum`` gathered attention (FLT_MAX-safe)."""
    _assert_ieee_float_tensor(q, "q")
    _assert_ieee_float_tensor(k_g, "k_g")
    _assert_ieee_float_tensor(v_g, "v_g")
    if route_bias is not None:
        _assert_ieee_float_tensor(route_bias, "route_bias")
    _assert_no_mixed_precision_context(q.device)
    q_is_f64 = q.dtype == torch.float64
    k_is_f64 = k_g.dtype == torch.float64
    v_is_f64 = v_g.dtype == torch.float64
    k_len = k_g.shape[-2]
    d_h = q.shape[-1]
    out_shape = q.shape
    if k_len == 0:
        return torch.zeros(
            out_shape, dtype=(torch.float64 if return_fp64 else torch.float32), device=q.device
        )

    scale = 1.0 / math.sqrt(float(d_h))
    lead_q = q.shape[:-1]
    m_i = torch.full((*lead_q, 1), float("-inf"), dtype=torch.float64, device=q.device)
    l_i = torch.zeros((*lead_q, 1), dtype=torch.float64, device=q.device)
    o_hi64 = torch.zeros(out_shape, dtype=torch.float64, device=q.device)
    o_lo64 = torch.zeros(out_shape, dtype=torch.float64, device=q.device)
    # Pass 10B P0-2: Per-query active-only term-magnitude tracker (ZERO masked-key leakage!).
    pv_abs_max_seen = torch.zeros((*lead_q, 1), dtype=torch.float64, device=q.device)
    q_uns64 = (q if q_is_f64 else q.to(torch.float64)).unsqueeze(-2)  # [..., Q, 1, D_h]

    for start in range(0, k_len, block_n):
        end = min(start + block_n, k_len)
        k_blk64 = (
            k_g[..., start:end, :] if k_is_f64 else k_g[..., start:end, :].to(torch.float64)
        )  # [..., Q, b, D_h]
        v_blk64 = v_g[..., start:end, :] if v_is_f64 else v_g[..., start:end, :].to(torch.float64)
        mask_blk = valid_mask[..., start:end]  # [..., Q, b]

        s_raw64 = torch.matmul(q_uns64, k_blk64.transpose(-1, -2)).squeeze(-2) * scale
        s_fp64 = softcap_fp64_torch(s_raw64, cap=softcap)
        if route_bias is not None:
            s_fp64 = s_fp64 + route_bias[..., start:end].to(torch.float64)

        neg_inf = torch.full_like(s_fp64, float("-inf"))
        s_masked = torch.where(mask_blk, s_fp64, neg_inf)

        m_blk = torch.amax(s_masked, dim=-1, keepdim=True)
        if start == 0:
            m_new = m_blk
            row_active = torch.isfinite(m_new)
            safe_m_new = torch.where(row_active, m_new, torch.zeros_like(m_new))
            elem_active = mask_blk & row_active
            p_exp_in = torch.where(elem_active, s_fp64 - safe_m_new, torch.zeros_like(s_fp64))
            p_blk_64 = torch.where(elem_active, torch.exp(p_exp_in), torch.zeros_like(s_fp64))
            l_new = torch.sum(p_blk_64, dim=-1, keepdim=True)
        else:
            m_new = torch.maximum(m_i, m_blk)
            row_active = torch.isfinite(m_new)
            safe_m_new = torch.where(row_active, m_new, torch.zeros_like(m_new))
            prev_active = torch.isfinite(m_i)
            alpha_exp_in = torch.where(prev_active, m_i - safe_m_new, torch.zeros_like(m_i))
            alpha = torch.where(prev_active, torch.exp(alpha_exp_in), torch.zeros_like(m_i))
            elem_active = mask_blk & row_active
            p_exp_in = torch.where(elem_active, s_fp64 - safe_m_new, torch.zeros_like(s_fp64))
            p_blk_64 = torch.where(elem_active, torch.exp(p_exp_in), torch.zeros_like(s_fp64))
            l_new = l_i * alpha + torch.sum(p_blk_64, dim=-1, keepdim=True)

        key_active = elem_active & (p_blk_64 > 0.0)
        v_fin_mask = torch.isfinite(v_blk64)
        v_blk_clean = torch.where(v_fin_mask, v_blk64, torch.zeros_like(v_blk64))
        pv_blk64 = torch.matmul(p_blk_64.unsqueeze(-2), v_blk_clean).squeeze(-2)
        key_has_nonfin = ~v_fin_mask.all(dim=-1)
        q_has_nonfin = (key_active & key_has_nonfin).any(dim=-1, keepdim=True)
        if bool(q_has_nonfin.any().item()):
            p_pos = key_active.unsqueeze(-1)
            v_safe = torch.where(p_pos, v_blk64, torch.zeros_like(v_blk64))
            pv_nonfin = torch.sum(p_blk_64.unsqueeze(-1) * v_safe, dim=-2)
            pv_blk64 = torch.where(q_has_nonfin, pv_nonfin, pv_blk64)

        v_key_max = torch.amax(v_blk_clean.abs(), dim=-1)  # [..., Q, b]
        q_tile_pv_max = torch.amax(
            torch.where(key_active, p_blk_64 * v_key_max, torch.zeros_like(p_blk_64)),
            dim=-1,
            keepdim=True,
        )

        if start == 0:
            o_hi64 = pv_blk64
            pv_abs_max_seen = q_tile_pv_max
        else:
            alpha_pos = alpha > 0.0
            o_hi_s = torch.where(alpha_pos, o_hi64 * alpha, torch.zeros_like(o_hi64))
            o_lo_s = torch.where(alpha_pos, o_lo64 * alpha, torch.zeros_like(o_lo64))
            o_hi_new, o_lo_new = compensated_add_torch(o_hi_s, o_lo_s, pv_blk64)
            o_lo64 = torch.where(torch.isfinite(o_hi_new), o_lo_new, torch.zeros_like(o_lo_new))
            o_hi64 = o_hi_new
            pv_prev_s = torch.where(
                alpha_pos, pv_abs_max_seen * alpha, torch.zeros_like(pv_abs_max_seen)
            )
            pv_abs_max_seen = torch.maximum(pv_prev_s, q_tile_pv_max)

        m_i = m_new
        l_i = l_new

    valid_row = (l_i > 0.0) & torch.isfinite(m_i)
    safe_l = torch.where(valid_row, l_i, torch.ones_like(l_i))
    o_sum = o_hi64 if k_len <= block_n else (o_hi64 + o_lo64)
    cancel_hit = (
        valid_row
        & (pv_abs_max_seen > 0.0)
        & torch.isfinite(o_sum)
        & (o_sum.abs() <= pv_abs_max_seen * 1e-4)
    )
    hit_rows = cancel_hit.any(dim=-1)
    if k_len > 1 and bool(hit_rows.any().item()):
        from fractions import Fraction

        k64_all = k_g.to(torch.float64)
        v64_all = v_g if v_is_f64 else v_g.to(torch.float64)
        o_exact = o_sum.detach().clone()
        hit_coords = torch.nonzero(hit_rows, as_tuple=False).tolist()
        for coord in hit_coords:
            row_idx = tuple(coord)
            m_q = float(m_i[row_idx][0].item())
            m_row = valid_mask[row_idx]
            act_k = torch.nonzero(m_row, as_tuple=False).squeeze(-1)
            if act_k.numel() == 0:
                continue
            q_vec = q_uns64[row_idx]  # [1, D_h]
            k_sel = k64_all[row_idx][act_k, :]
            s_vec = softcap_fp64_torch(
                torch.matmul(q_vec, k_sel.transpose(-1, -2)).squeeze(0) * scale, cap=softcap
            )
            if route_bias is not None:
                s_vec = s_vec + route_bias[row_idx][act_k].to(torch.float64)
            p_vec = torch.exp(s_vec - m_q)
            pos_sel = p_vec > 0.0
            if not bool(pos_sel.any().item()):
                continue
            p_pos_v = p_vec[pos_sel]
            v_pos_m = v64_all[row_idx][act_k[pos_sel], :]
            terms = (p_pos_v.unsqueeze(-1) * v_pos_m).detach().cpu()
            for d_i in range(d_h):
                if not bool(cancel_hit[row_idx][d_i].item()):
                    continue
                col_vals = terms[:, d_i].tolist()
                if not all(math.isfinite(tv) for tv in col_vals):
                    continue
                try:
                    val_f = math.fsum(col_vals)
                except OverflowError:
                    val_f = float(sum((Fraction(tv) for tv in col_vals), Fraction(0)))
                o_exact[row_idx][d_i] = val_f
        o_sum = o_sum + (o_exact - o_sum.detach()) if o_sum.requires_grad else o_exact

    o_64 = torch.where(valid_row, o_sum / safe_l, torch.zeros_like(o_hi64))
    return o_64 if return_fp64 else o_64.to(torch.float32)


def dense_masked_attention_fp64_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    softcap: float = 30.0,
    route_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact dense masked FP64 attention reference for differential parity verification."""
    _assert_ieee_float_tensor(q, "q")
    _assert_ieee_float_tensor(k, "k")
    _assert_ieee_float_tensor(v, "v")
    if route_bias is not None:
        _assert_ieee_float_tensor(route_bias, "route_bias")
    _assert_no_mixed_precision_context(q.device)
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    if k64.shape[-2] == 0:
        return torch.zeros_like(q64)
    scale = 1.0 / math.sqrt(float(q64.shape[-1]))
    s = torch.matmul(q64, k64.transpose(-1, -2)) * scale
    s = softcap * torch.tanh(s / softcap)
    if route_bias is not None:
        s = s + route_bias.to(torch.float64)
    s_masked = torch.where(valid_mask, s, torch.full_like(s, float("-inf")))
    m = torch.amax(s_masked, dim=-1, keepdim=True)
    active = torch.isfinite(m)
    safe_m = torch.where(active, m, torch.zeros_like(m))
    elem = valid_mask & active
    exps = torch.where(elem, torch.exp(torch.where(elem, s - safe_m, torch.zeros_like(s))), 0.0)
    denom = torch.sum(exps, dim=-1, keepdim=True)
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    weights = torch.where((denom > 0.0) & active, exps / safe_denom, torch.zeros_like(exps))
    if bool(torch.isfinite(v64).all().item()):
        return torch.matmul(weights, v64)
    w_pos = (elem & (weights > 0.0)).unsqueeze(-1)
    v_exp = v64.unsqueeze(-3)
    v_safe = torch.where(w_pos, v_exp, torch.zeros_like(v_exp))
    return torch.sum(weights.unsqueeze(-1) * v_safe, dim=-2)


def gathered_attention_fp64_reference(
    q: torch.Tensor,
    k_g: torch.Tensor,
    v_g: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    softcap: float = 30.0,
    route_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact pre-gathered masked FP64 attention reference."""
    _assert_ieee_float_tensor(q, "q")
    _assert_ieee_float_tensor(k_g, "k_g")
    _assert_ieee_float_tensor(v_g, "v_g")
    if route_bias is not None:
        _assert_ieee_float_tensor(route_bias, "route_bias")
    _assert_no_mixed_precision_context(q.device)
    q64 = q.to(torch.float64)
    k64 = k_g.to(torch.float64)
    v64 = v_g.to(torch.float64)
    if k64.shape[-2] == 0:
        return torch.zeros_like(q64)
    scale = 1.0 / math.sqrt(float(q64.shape[-1]))
    s = torch.matmul(q64.unsqueeze(-2), k64.transpose(-1, -2)).squeeze(-2) * scale
    s = softcap * torch.tanh(s / softcap)
    if route_bias is not None:
        s = s + route_bias.to(torch.float64)
    s_masked = torch.where(valid_mask, s, torch.full_like(s, float("-inf")))
    m = torch.amax(s_masked, dim=-1, keepdim=True)
    active = torch.isfinite(m)
    safe_m = torch.where(active, m, torch.zeros_like(m))
    elem = valid_mask & active
    exps = torch.where(elem, torch.exp(torch.where(elem, s - safe_m, torch.zeros_like(s))), 0.0)
    denom = torch.sum(exps, dim=-1, keepdim=True)
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    weights = torch.where((denom > 0.0) & active, exps / safe_denom, torch.zeros_like(exps))
    if bool(torch.isfinite(v64).all().item()):
        return torch.matmul(weights.unsqueeze(-2), v64).squeeze(-2)
    w_pos = (elem & (weights > 0.0)).unsqueeze(-1)
    v_safe = torch.where(w_pos, v64, torch.zeros_like(v64))
    return torch.sum(weights.unsqueeze(-1) * v_safe, dim=-2)


def _deterministic_tiered_topk(
    tiers: torch.Tensor,
    scores: torch.Tensor,
    indices: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Structural Top-K breaking ties by ``(tier DESC, score DESC, idx ASC)`` (Pass 9B #17).

    Eliminates finite magic priorities (``1e30``/``2e30``) so reserved anchors and boundary
    ancestors can NEVER be displaced by large finite scores like ``2**104``. Entries with
    ``tier < 0`` map to ``-1`` padding indices.
    """
    m = scores.shape[-1]
    k_eff = min(k, m)
    safe_idx = torch.where(indices >= 0, indices, torch.full_like(indices, (1 << 62) - 1))
    order_idx = torch.argsort(safe_idx, dim=-1, stable=True)
    t_1 = torch.gather(tiers, -1, order_idx)
    s_1 = torch.gather(scores, -1, order_idx)
    i_1 = torch.gather(indices, -1, order_idx)

    s_clean = torch.where(t_1 >= 0, s_1, torch.full_like(s_1, float("-inf")))
    order_sc = torch.argsort(s_clean, dim=-1, descending=True, stable=True)
    t_2 = torch.gather(t_1, -1, order_sc)
    s_2 = torch.gather(s_clean, -1, order_sc)
    i_2 = torch.gather(i_1, -1, order_sc)

    order_tr = torch.argsort(t_2, dim=-1, descending=True, stable=True)
    top_pos = order_tr[..., :k_eff]
    top_tiers = torch.gather(t_2, -1, top_pos)
    top_scores = torch.gather(s_2, -1, top_pos)
    top_indices = torch.gather(i_2, -1, top_pos)
    top_indices = torch.where(top_tiers >= 0, top_indices, torch.full_like(top_indices, -1))
    return top_scores, top_indices


def _deterministic_topk_score_desc_idx_asc(
    scores: torch.Tensor,
    indices: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Top-K breaking ties strictly by ``(score DESC, idx ASC)``.

    Args:
        scores: ``[..., M]`` float32/float64 scores (``-inf`` for masked entries).
        indices: ``[..., M]`` int64 block/node indices (``-1`` for padding).
        k: number of entries to keep (``<= M``).
    """
    m = scores.shape[-1]
    k_eff = min(k, m)
    # Place -1 padding indices at the very end when sorting ascending by index.
    safe_idx = torch.where(indices >= 0, indices, torch.full_like(indices, (1 << 62) - 1))
    order_idx = torch.argsort(safe_idx, dim=-1, stable=True)
    scores_by_idx = torch.gather(scores, -1, order_idx)
    idx_by_idx = torch.gather(indices, -1, order_idx)

    order_score = torch.argsort(scores_by_idx, dim=-1, descending=True, stable=True)
    top_pos = order_score[..., :k_eff]
    top_scores = torch.gather(scores_by_idx, -1, top_pos)
    top_indices = torch.gather(idx_by_idx, -1, top_pos)
    # Any -inf entry becomes -1 padding index.
    top_indices = torch.where(
        torch.isfinite(top_scores), top_indices, torch.full_like(top_indices, -1)
    )
    return top_scores, top_indices


class TemporalSSA(nn.Module):
    """Clean-room PyTorch Dual-Clock Temporal Selective Sparse Attention (``T-SSA``).

    Args:
        d_model: Hidden dimension (must be divisible by ``n_heads``).
        n_heads: Number of query attention heads.
        n_kv_heads: Number of GQA key/value head groups (``n_heads % n_kv_heads == 0``).
        block_size: Leaf block size ``l'`` (default ``64``).
        top_k_blocks: Number of fine leaf blocks selected per query/GQA group (default ``8``).
        window_size: Local causal SWA window length ``w`` (default ``256``).
        beam_width: Top-down radix-4 tree beam width per level (default ``16``).
        dense_threshold: Auto-dense switch threshold ``T <= dense_threshold`` (default ``1024``).
        softcap: FP64 logit softcap ``30 * tanh(s / 30)`` (default ``30.0``).
        g_cmp_floor: Unconditional minimum gate on Branch A compressed pyramid (default ``0.10``).
        alpha_route: Differentiable log-routing injection weight (default ``0.25``).
        tau_route: Routing sigmoid temperature in ``[0.5, 4.0]`` (default ``1.0``).
        use_init_anchor: Reserve 1 slot in Branch B for causal block 0 anchor (default ``True``).
        regime_dim: Optional regime context feature dimension for branch gating.
        enabled: Off-switch; when ``False``, ``forward`` returns ``x`` with ``0.000e+00`` drift.
        max_balance_blocks: Buffer size for aux-loss-free load-balance bias ``b_bal``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        *,
        block_size: int = 64,
        top_k_blocks: int = 8,
        window_size: int = 256,
        beam_width: int = 16,
        dense_threshold: int = 1024,
        softcap: float = 30.0,
        g_cmp_floor: float = 0.10,
        alpha_route: float = 0.25,
        tau_route: float = 1.0,
        use_init_anchor: bool = True,
        regime_dim: int = 0,
        enabled: bool = True,
        max_balance_blocks: int = 2048,
        use_fused_triton: bool | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or n_kv_heads <= 0:
            raise ValueError("d_model, n_heads, n_kv_heads must be positive")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}")
        if block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {block_size}")
        if top_k_blocks < 1:
            raise ValueError(f"top_k_blocks must be >= 1, got {top_k_blocks}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if not (0.0 <= g_cmp_floor <= 1.0):
            raise ValueError(f"g_cmp_floor must be in [0, 1], got {g_cmp_floor}")
        if not (0.5 <= tau_route <= 4.0):
            raise ValueError(f"tau_route must be in [0.5, 4.0], got {tau_route}")

        if use_fused_triton is not None and type(use_fused_triton) is not bool:
            raise TypeError(
                "use_fused_triton must be strict bool or None, "
                f"got {type(use_fused_triton).__name__}"
            )
        self.d_model = int(d_model)
        self.use_fused_triton = use_fused_triton
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.group_size = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.block_size = int(block_size)
        self.top_k_blocks = int(top_k_blocks)
        self.window_size = int(window_size)
        self.beam_width = int(beam_width)
        self.dense_threshold = int(dense_threshold)
        self.softcap = float(softcap)
        self.g_cmp_floor = float(g_cmp_floor)
        self.alpha_route = float(alpha_route)
        self.tau_route = float(tau_route)
        self.use_init_anchor = bool(use_init_anchor)
        self.regime_dim = int(regime_dim)
        self.enabled = bool(enabled)

        # Fine Q, K, V projections (non-zero Xavier init).
        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_k = nn.Linear(self.d_model, self.kv_dim, bias=False)
        self.w_v = nn.Linear(self.d_model, self.kv_dim, bias=False)

        # Independent compressed-branch K, V projections (NSA arXiv:2502.11089) + intra-block MLP.
        self.w_k_cmp = nn.Linear(self.d_model, self.kv_dim, bias=False)
        self.w_v_cmp = nn.Linear(self.d_model, self.kv_dim, bias=False)
        self.cmp_pos_logits = nn.Parameter(torch.zeros(self.block_size, dtype=torch.float32))

        # Causal surprise scaling parameter: gamma_surp = 2 * sigmoid(theta_surp) in (0, 2).
        self.theta_surp = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # Branch fusion gate MLP (3 gates: cmp, slc, swa).
        gate_in_dim = self.d_model + self.regime_dim
        gate_hidden = max(16, self.d_model // 4)
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden, bias=True),
            nn.SiLU(),
            nn.Linear(gate_hidden, 3, bias=True),
        )

        # Single-Zero output projection: exact zero init -> 0.000e+00 drift at step 0,
        # live dL/dW_out != 0 at step 0, and 100% active internal grads at step 1 (0 FM-5!).
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False)

        # Aux-Loss-Free load-balance bias buffer (NON-differentiable, selection score only!).
        self.register_buffer(
            "aux_balance_bias",
            torch.zeros(max_balance_blocks, dtype=torch.float32),
            persistent=True,
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for lin in (self.w_q, self.w_k, self.w_v, self.w_k_cmp, self.w_v_cmp):
            nn.init.xavier_uniform_(lin.weight)
        for mod in self.gate_mlp:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.zeros_(self.w_out.weight)

    @torch.no_grad()
    def update_aux_balance_bias(
        self,
        block_usage_counts: torch.Tensor,
        *,
        eta: float = 1e-3,
        b_max: float = 2.0,
    ) -> None:
        """Post-step Auxiliary-Loss-Free load-balance bias update (DeepSeek-V3 style).

        Never enters softmax logits or values; strictly biases non-anchor block ranking.
        """
        n_b = min(int(block_usage_counts.numel()), int(self.aux_balance_bias.numel()))
        if n_b <= 1:
            return
        usage = block_usage_counts[:n_b].to(
            device=self.aux_balance_bias.device, dtype=torch.float32
        )
        # Exclude block 0 if init_anchor is enabled.
        start = 1 if self.use_init_anchor else 0
        if n_b <= start:
            return
        u_slice = usage[start:n_b]
        u_mean = torch.mean(u_slice)
        delta = float(eta) * torch.sign(u_mean - u_slice)
        self.aux_balance_bias[start:n_b] = torch.clamp(
            self.aux_balance_bias[start:n_b] + delta, min=-float(b_max), max=float(b_max)
        )

    def _expand_kv_heads(self, kv: torch.Tensor) -> torch.Tensor:
        """Expand ``[B, G, ..., D_h]`` to ``[B, H, ..., D_h]`` by repeating across GQA groups."""
        if self.group_size == 1:
            return kv
        return kv.repeat_interleave(self.group_size, dim=1)

    def _build_radix4_pyramid(
        self,
        x: torch.Tensor,
        ts_avail_ns: torch.Tensor,
        token_valid: torch.Tensor,
        surprise_psi: torch.Tensor | None,
        surprise_matured_ts_ns: torch.Tensor | None,
        *,
        final_block_complete: bool = False,
        session_ids: torch.Tensor | None = None,
        session_close_avail_ts_ns: torch.Tensor | None = None,
        block_size_override: int | None = None,
    ) -> dict[str, Any]:
        """Build leaf block summaries & bottom-up radix-4 tree with strict availability bounds.

        Enforces:
        - ``final_block_complete=True`` strictly requires ``session_ids`` (P2-6).
        - Session-aware leaf boundaries when ``session_ids`` is given (P0-9 / P2-6): appending
          a new session NEVER regroups tokens into a previously completed short leaf, and when
          ``final_block_complete=False``, short leaves closed by a subsequent session take
          ``leaf_end = max(max_constituent_ts, next_session_first_avail_ts)`` (never backdated!).
        - Exact valid-child tracking in internal radix-4 nodes (2B-P1-1): a wholly invalid
          existing leaf (``[ERA_ABSENT]``) NEVER poisons its radix-4 parent's ``max_end_ts``
          and NEVER suppresses its valid siblings, while incomplete structural tail padding
          beyond ``n_cur`` remains blocked at ``1 << 62``.
        """
        if final_block_complete and session_ids is None:
            raise ValueError(
                "final_block_complete=True requires explicit session_ids so extending a "
                "completed short final leaf with a subsequent session cannot regroup tokens."
            )
        bsz, seq_len, _ = x.shape
        blk = self.block_size if block_size_override is None else int(block_size_override)
        device = x.device
        pos_inf_i64 = 1 << 62
        neg_inf_i64 = -(1 << 62)

        # Mask invalid tokens to zero BEFORE compression projections.
        # Pass 11B P0-4 & P1-1: Project BOTH k_cmp_tok and v_cmp_tok uniformly in FP64 with
        # fixed chunking (BLAS prefix-invariant, ZERO future FLT_MAX -> inf backward poison,
        # and ZERO active-value overflow in Branch A!).
        x_masked = torch.where(token_valid.unsqueeze(-1), x, torch.zeros_like(x))
        k_cmp_tok = _apply_seq_chunked_fp64(self.w_k_cmp, x_masked).view(
            bsz, seq_len, self.n_kv_heads, self.head_dim
        )
        v_cmp_tok = _apply_seq_chunked_fp64(self.w_v_cmp, x_masked).view(
            bsz, seq_len, self.n_kv_heads, self.head_dim
        )

        leaf_tok_idx: torch.Tensor | None = None
        leaf_next_sess_tok: torch.Tensor | None = None
        leaf_last_tok: torch.Tensor | None = None
        leaf_complete: torch.Tensor | None = None
        if session_ids is not None:
            (
                n_leaves,
                leaf_tok_idx,
                leaf_complete,
                leaf_exists,
                leaf_next_sess_tok,
                leaf_last_tok,
            ) = _build_session_leaf_layout(
                seq_len, blk, session_ids, token_valid, final_block_complete
            )
            leaf_width = int(leaf_tok_idx.shape[-1])
            slot_has_tok = leaf_tok_idx >= 0  # [B, N_leaves, leaf_width]
            safe_tok = torch.where(slot_has_tok, leaf_tok_idx, torch.zeros_like(leaf_tok_idx))
            flat_tok = safe_tok.view(bsz, -1)  # [B, N_leaves * leaf_width]

            idx_kv = flat_tok.view(bsz, n_leaves * leaf_width, 1, 1).expand(
                -1, -1, self.n_kv_heads, self.head_dim
            )
            k_blks = torch.gather(k_cmp_tok, 1, idx_kv).view(
                bsz, n_leaves, leaf_width, self.n_kv_heads, self.head_dim
            )
            v_blks = torch.gather(v_cmp_tok, 1, idx_kv).view(
                bsz, n_leaves, leaf_width, self.n_kv_heads, self.head_dim
            )
            k_blks = torch.where(
                slot_has_tok.unsqueeze(-1).unsqueeze(-1), k_blks, torch.zeros_like(k_blks)
            )
            v_blks = torch.where(
                slot_has_tok.unsqueeze(-1).unsqueeze(-1), v_blks, torch.zeros_like(v_blks)
            )

            ts_g = torch.gather(ts_avail_ns, 1, flat_tok).view(bsz, n_leaves, leaf_width)
            val_g = torch.gather(token_valid, 1, flat_tok).view(bsz, n_leaves, leaf_width)
            val_blks = slot_has_tok & val_g

            # Completed leaves take (min, max) over REAL VALID tokens (ignoring
            # token_valid=False pad rows so trailing pads produce 0.000e+00 drift — P0-9).
            ts_start_blks = torch.where(val_blks, ts_g, torch.full_like(ts_g, pos_inf_i64))
            ts_end_blks = torch.where(val_blks, ts_g, torch.full_like(ts_g, neg_inf_i64))

            if surprise_psi is not None:
                surp_g = torch.gather(surprise_psi, 1, flat_tok).view(bsz, n_leaves, leaf_width)
                surp_blks: torch.Tensor | None = torch.where(
                    val_blks, surp_g, torch.zeros_like(surp_g)
                )
            else:
                surp_blks = None
            if surprise_matured_ts_ns is not None:
                smat_g = torch.gather(surprise_matured_ts_ns, 1, flat_tok).view(
                    bsz, n_leaves, leaf_width
                )
                smat_blks: torch.Tensor | None = torch.where(
                    val_blks, smat_g, torch.full_like(smat_g, neg_inf_i64)
                )
            else:
                smat_blks = None
        else:
            leaf_width = blk
            n_leaves = (seq_len + blk - 1) // blk
            pad_len = n_leaves * blk - seq_len
            if pad_len > 0:
                zero_k = torch.zeros(
                    (bsz, pad_len, self.n_kv_heads, self.head_dim),
                    dtype=torch.float64,
                    device=device,
                )
                zero_v = torch.zeros(
                    (bsz, pad_len, self.n_kv_heads, self.head_dim),
                    dtype=torch.float64,
                    device=device,
                )
                k_cmp_tok = torch.cat([k_cmp_tok, zero_k], dim=1)
                v_cmp_tok = torch.cat([v_cmp_tok, zero_v], dim=1)
                pad_ts_hi = torch.full(
                    (bsz, pad_len), pos_inf_i64, dtype=torch.int64, device=device
                )
                pad_ts_lo = torch.full(
                    (bsz, pad_len), neg_inf_i64, dtype=torch.int64, device=device
                )
                ts_raw_pad = torch.cat([ts_avail_ns, pad_ts_hi], dim=1)
                val_pad = torch.cat(
                    [token_valid, torch.zeros((bsz, pad_len), dtype=torch.bool, device=device)],
                    dim=1,
                )
                surp_pad = (
                    torch.cat(
                        [
                            surprise_psi,
                            torch.zeros((bsz, pad_len), dtype=torch.float32, device=device),
                        ],
                        dim=1,
                    )
                    if surprise_psi is not None
                    else None
                )
                smat_pad = (
                    torch.cat([surprise_matured_ts_ns, pad_ts_lo], dim=1)
                    if surprise_matured_ts_ns is not None
                    else None
                )
            else:
                ts_raw_pad = ts_avail_ns
                val_pad = token_valid
                surp_pad = surprise_psi
                smat_pad = surprise_matured_ts_ns

            k_blks = k_cmp_tok.view(bsz, n_leaves, blk, self.n_kv_heads, self.head_dim)
            v_blks = v_cmp_tok.view(bsz, n_leaves, blk, self.n_kv_heads, self.head_dim)
            val_blks = val_pad.view(bsz, n_leaves, blk)
            ts_raw_blks = ts_raw_pad.view(bsz, n_leaves, blk)
            ts_start_blks = torch.where(
                val_blks, ts_raw_blks, torch.full_like(ts_raw_blks, pos_inf_i64)
            )
            ts_end_blks = torch.where(
                val_blks, ts_raw_blks, torch.full_like(ts_raw_blks, neg_inf_i64)
            )
            surp_blks = (
                torch.where(
                    val_blks,
                    surp_pad.view(bsz, n_leaves, blk),
                    torch.zeros_like(val_blks, dtype=torch.float32),
                )
                if surp_pad is not None
                else None
            )
            smat_blks = (
                torch.where(
                    val_blks,
                    smat_pad.view(bsz, n_leaves, blk),
                    torch.full_like(ts_raw_blks, neg_inf_i64),
                )
                if smat_pad is not None
                else None
            )

        # Position-weighted masked pooling over valid tokens inside each leaf block (FP64 norm).
        pos_w = torch.softmax(self.cmp_pos_logits.to(torch.float64), dim=0)[:leaf_width]
        w_eff = torch.where(
            val_blks,
            pos_w.view(1, 1, leaf_width).expand(bsz, n_leaves, leaf_width),
            torch.zeros_like(val_blks, dtype=torch.float64),
        )
        w_sum = torch.sum(w_eff, dim=-1, keepdim=True)
        leaf_valid = w_sum.squeeze(-1) > 0.0  # [B, N_leaves]
        safe_w_sum = torch.where(w_sum > 0.0, w_sum, torch.ones_like(w_sum))
        w_norm64 = w_eff / safe_w_sum  # [B, N_leaves, leaf_width] FP64

        k_leaf = torch.einsum("bnl,bnlgd->bgnd", w_norm64, k_blks)  # [B, G, N_leaves, D_h] FP64
        v_leaf = torch.einsum("bnl,bnlgd->bgnd", w_norm64, v_blks)  # [B, G, N_leaves, D_h] FP64

        inf_ts = torch.full((bsz, n_leaves), pos_inf_i64, dtype=torch.int64, device=device)
        leaf_start_ts = torch.where(leaf_valid, torch.amin(ts_start_blks, dim=-1), inf_ts)
        constituent_end = torch.amax(ts_end_blks, dim=-1)
        if leaf_tok_idx is not None:
            # P0-9: Explicit valid session_close_avail_ts_ns closes a short session leaf
            # UNCONDITIONALLY using the last VALID (token_valid=True) token in the leaf!
            leaf_is_short = val_blks.sum(dim=-1) < blk
            valid_tok_idx = torch.where(val_blks, leaf_tok_idx, torch.full_like(leaf_tok_idx, -1))
            pos_for_min = torch.where(
                val_blks, leaf_tok_idx, torch.full_like(leaf_tok_idx, pos_inf_i64)
            )
            leaf_min_pos = torch.where(leaf_valid, torch.amin(pos_for_min, dim=-1), inf_ts)
            last_valid_tok = torch.amax(valid_tok_idx, dim=-1)  # [B, N_leaves]
            exp_ok = torch.zeros((bsz, n_leaves), dtype=torch.bool, device=device)
            exp_ts = inf_ts
            if session_close_avail_ts_ns is not None:
                has_short_last = leaf_valid & leaf_is_short & (last_valid_tok >= 0)
                safe_last = torch.where(
                    has_short_last, last_valid_tok, torch.zeros_like(last_valid_tok)
                )
                exp_raw = torch.gather(session_close_avail_ts_ns, 1, safe_last)
                exp_ok = has_short_last & (exp_raw > neg_inf_i64) & (exp_raw < pos_inf_i64)
                exp_ts = torch.where(exp_ok, exp_raw, inf_ts)
            if leaf_complete is None:
                raise RuntimeError("Internal invariant violation: leaf_complete is None")
            leaf_closed = leaf_valid & (leaf_complete | exp_ok)
            leaf_end_ts = torch.where(leaf_closed, constituent_end, inf_ts)
            leaf_max_pos = torch.where(leaf_closed, last_valid_tok, inf_ts)
            # 1) Explicit valid close clock takes precedence unconditionally (prefix-invariant!).
            leaf_end_ts = torch.where(exp_ok, torch.maximum(constituent_end, exp_ts), leaf_end_ts)
            # 2) Otherwise, short leaf closed by successor session uses max(constituents, next_ts)
            # AND causal completion position max(last_valid_tok, next_sess_tok)!
            if leaf_next_sess_tok is not None:
                has_next_no_exp = leaf_closed & (~exp_ok) & (leaf_next_sess_tok >= 0)
                safe_next = torch.where(
                    has_next_no_exp, leaf_next_sess_tok, torch.zeros_like(leaf_next_sess_tok)
                )
                next_raw = torch.gather(ts_avail_ns, 1, safe_next)
                next_ok = (next_raw > neg_inf_i64) & (next_raw < pos_inf_i64)
                next_close = torch.where(next_ok, next_raw, inf_ts)
                leaf_end_ts = torch.where(
                    has_next_no_exp, torch.maximum(leaf_end_ts, next_close), leaf_end_ts
                )
                leaf_max_pos = torch.where(
                    has_next_no_exp, torch.maximum(leaf_max_pos, leaf_next_sess_tok), leaf_max_pos
                )
        else:
            # Strict valid-token fullness & positional prefix bounds on session_ids=None path:
            leaf_is_full = val_blks.sum(dim=-1) == blk
            slot_pos = (
                torch.arange(n_leaves * blk, dtype=torch.int64, device=device)
                .view(1, n_leaves, blk)
                .expand(bsz, -1, -1)
            )
            pos_for_min = torch.where(val_blks, slot_pos, torch.full_like(slot_pos, pos_inf_i64))
            pos_for_max = torch.where(val_blks, slot_pos, torch.full_like(slot_pos, neg_inf_i64))
            leaf_min_pos = torch.where(leaf_valid, torch.amin(pos_for_min, dim=-1), inf_ts)
            constituent_max_pos = torch.amax(pos_for_max, dim=-1)
            if n_leaves > 1:
                rev_valid = torch.flip(leaf_valid, dims=[1])
                suf_any = torch.flip(
                    torch.cummax(rev_valid.to(torch.int64), dim=1).values > 0, dims=[1]
                )
                has_later_valid = torch.cat(
                    [suf_any[:, 1:], torch.zeros((bsz, 1), dtype=torch.bool, device=device)], dim=1
                )
                rev_start = torch.flip(leaf_start_ts, dims=[1])
                suf_min = torch.flip(torch.cummin(rev_start, dim=1).values, dims=[1])
                next_valid_start = torch.cat(
                    [
                        suf_min[:, 1:],
                        torch.full((bsz, 1), pos_inf_i64, dtype=torch.int64, device=device),
                    ],
                    dim=1,
                )
                rev_mp = torch.flip(leaf_min_pos, dims=[1])
                suf_mp = torch.flip(torch.cummin(rev_mp, dim=1).values, dims=[1])
                next_valid_min_pos = torch.cat(
                    [
                        suf_mp[:, 1:],
                        torch.full((bsz, 1), pos_inf_i64, dtype=torch.int64, device=device),
                    ],
                    dim=1,
                )
            else:
                has_later_valid = torch.zeros((bsz, n_leaves), dtype=torch.bool, device=device)
                next_valid_start = inf_ts
                next_valid_min_pos = inf_ts
            # Pass 9B P0-5: NEVER use suffix-dependent `has_later_valid` for structural leaf/parent
            # existence! In fixed-stride layout, every leaf slot j has deterministic positional
            # upper bound (j + 1) * blk - 1, so empty slots [26..31] ALWAYS keep parent 3 boundary
            # at q=25 regardless of whether a valid token is appended at pos 32!
            leaf_exists = torch.ones((bsz, n_leaves), dtype=torch.bool, device=device)
            leaf_closed = leaf_valid & (leaf_is_full | has_later_valid)
            short_closed_ts = torch.maximum(constituent_end, next_valid_start)
            leaf_end_ts = torch.where(
                leaf_is_full,
                constituent_end,
                torch.where(leaf_closed, short_closed_ts, inf_ts),
            )
            slot_max_pos = (
                ((torch.arange(n_leaves, dtype=torch.int64, device=device) + 1) * blk - 1)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            short_closed_pos = torch.maximum(constituent_max_pos, next_valid_min_pos)
            leaf_max_pos = torch.where(
                leaf_valid,
                torch.where(
                    leaf_is_full,
                    constituent_max_pos,
                    torch.where(leaf_closed, short_closed_pos, inf_ts),
                ),
                slot_max_pos,
            )
        leaf_valid_count = leaf_valid.to(torch.int64)

        # Block-level causal surprise score (max of valid tokens in block).
        # Pass 7B #6: INT64_MIN / sentinel maturity on ANY valid token means UNKNOWN maturity
        # -> map to pos_inf_i64 (NEVER matured / excluded from routing!), NEVER promote to leaf_end!
        if surp_blks is not None:
            surp_masked = torch.where(val_blks, surp_blks, torch.zeros_like(surp_blks))
            leaf_surp = torch.amax(surp_masked, dim=-1)  # [B, N_leaves]
            if smat_blks is not None:
                smat_valid_clock = (smat_blks > neg_inf_i64) & (smat_blks < pos_inf_i64)
                smat_eff = torch.where(
                    val_blks,
                    torch.where(
                        smat_valid_clock, smat_blks, torch.full_like(smat_blks, pos_inf_i64)
                    ),
                    torch.full_like(smat_blks, neg_inf_i64),
                )
                leaf_surp_matured_ts = torch.where(
                    leaf_closed,
                    torch.maximum(torch.amax(smat_eff, dim=-1), leaf_end_ts),
                    inf_ts,
                )
            else:
                leaf_surp_matured_ts = leaf_end_ts
        else:
            leaf_surp = torch.zeros((bsz, n_leaves), dtype=torch.float32, device=device)
            leaf_surp_matured_ts = leaf_end_ts

        # Build radix-4 pyramid bottom-up tracking valid_count, existence, AND positional bounds.
        levels_k: list[torch.Tensor] = [k_leaf]
        levels_v: list[torch.Tensor] = [v_leaf]
        levels_start: list[torch.Tensor] = [leaf_start_ts]
        levels_end: list[torch.Tensor] = [leaf_end_ts]
        levels_min_pos: list[torch.Tensor] = [leaf_min_pos]
        levels_max_pos: list[torch.Tensor] = [leaf_max_pos]
        levels_valid: list[torch.Tensor] = [leaf_valid]
        levels_valid_count: list[torch.Tensor] = [leaf_valid_count]

        cur_k, cur_v = k_leaf, v_leaf
        cur_start, cur_end, cur_valid = leaf_start_ts, leaf_end_ts, leaf_valid
        cur_min_p, cur_max_p = leaf_min_pos, leaf_max_pos
        cur_exists, cur_vc = leaf_exists, leaf_valid_count
        while cur_k.shape[2] > 4:
            n_cur = cur_k.shape[2]
            n_par = (n_cur + 3) // 4
            pad_c = n_par * 4 - n_cur
            if pad_c > 0:
                z_k = torch.zeros(
                    (bsz, self.n_kv_heads, pad_c, self.head_dim),
                    dtype=torch.float64,
                    device=device,
                )
                z_v = torch.zeros(
                    (bsz, self.n_kv_heads, pad_c, self.head_dim),
                    dtype=torch.float64,
                    device=device,
                )
                cur_k_p = torch.cat([cur_k, z_k], dim=2)
                cur_v_p = torch.cat([cur_v, z_v], dim=2)
                max_ts = torch.full((bsz, pad_c), pos_inf_i64, dtype=torch.int64, device=device)
                cur_start_p = torch.cat([cur_start, max_ts], dim=1)
                cur_end_p = torch.cat([cur_end, max_ts], dim=1)
                cur_min_p_p = torch.cat([cur_min_p, max_ts], dim=1)
                cur_max_p_p = torch.cat([cur_max_p, max_ts], dim=1)
                cur_valid_p = torch.cat(
                    [cur_valid, torch.zeros((bsz, pad_c), dtype=torch.bool, device=device)],
                    dim=1,
                )
                cur_exists_p = torch.cat(
                    [cur_exists, torch.zeros((bsz, pad_c), dtype=torch.bool, device=device)],
                    dim=1,
                )
                cur_vc_p = torch.cat(
                    [cur_vc, torch.zeros((bsz, pad_c), dtype=torch.int64, device=device)],
                    dim=1,
                )
            else:
                cur_k_p, cur_v_p = cur_k, cur_v
                cur_start_p, cur_end_p, cur_valid_p = cur_start, cur_end, cur_valid
                cur_min_p_p, cur_max_p_p = cur_min_p, cur_max_p
                cur_exists_p, cur_vc_p = cur_exists, cur_vc

            k_grp = cur_k_p.view(bsz, self.n_kv_heads, n_par, 4, self.head_dim)
            v_grp = cur_v_p.view(bsz, self.n_kv_heads, n_par, 4, self.head_dim)
            val_grp = cur_valid_p.view(bsz, n_par, 4)
            ex_grp = cur_exists_p.view(bsz, n_par, 4)
            vc_grp = cur_vc_p.view(bsz, n_par, 4)
            start_grp = cur_start_p.view(bsz, n_par, 4)
            end_grp = cur_end_p.view(bsz, n_par, 4)
            min_p_grp = cur_min_p_p.view(bsz, n_par, 4)
            max_p_grp = cur_max_p_p.view(bsz, n_par, 4)

            par_vc = torch.sum(vc_grp, dim=-1)  # [B, n_par]
            par_valid = par_vc > 0
            par_exists = torch.all(ex_grp, dim=-1)  # False only if structurally padded tail!
            has_struct_pad = ~par_exists

            cnt64 = torch.sum(val_grp.to(torch.float64), dim=-1, keepdim=True)  # [B, n_par, 1]
            safe_cnt64 = torch.where(cnt64 > 0.0, cnt64, torch.ones_like(cnt64))
            w_grp64 = val_grp.to(torch.float64) / safe_cnt64  # [B, n_par, 4]

            par_k = torch.einsum("bpc,bgpcd->bgpd", w_grp64, k_grp)
            par_v = torch.einsum("bpc,bgpcd->bgpd", w_grp64, v_grp)

            # Pass 7B #4: ALWAYS aggregate min start/min_pos across ALL valid children (even
            # partial children with ex_grp=False!) so ancestors NEVER drop boundary expansion!
            pos_inf_g = torch.full_like(end_grp, pos_inf_i64)
            neg_inf_g = torch.full_like(end_grp, neg_inf_i64)
            eff_start_grp = torch.where(val_grp, start_grp, pos_inf_g)
            eff_min_p_grp = torch.where(val_grp, min_p_grp, pos_inf_g)
            eff_end_grp = torch.where(
                ex_grp,
                torch.where(val_grp, end_grp, neg_inf_g),
                pos_inf_g,
            )
            # Pass 9B P0-5: Preserve structural slot upper-bound max_pos even for empty fixed-stride
            # leaves so appending a future token NEVER flips an ancestor from boundary to causal!
            eff_max_p_grp = torch.where(ex_grp, max_p_grp, pos_inf_g)
            par_inf = torch.full((bsz, n_par), pos_inf_i64, dtype=torch.int64, device=device)
            par_start = torch.where(par_valid, torch.amin(eff_start_grp, dim=-1), par_inf)
            par_min_p = torch.where(par_valid, torch.amin(eff_min_p_grp, dim=-1), par_inf)
            par_end = torch.where(
                par_valid & (~has_struct_pad), torch.amax(eff_end_grp, dim=-1), par_inf
            )
            par_max_p = torch.where(
                par_valid & (~has_struct_pad), torch.amax(eff_max_p_grp, dim=-1), par_inf
            )

            levels_k.append(par_k)
            levels_v.append(par_v)
            levels_start.append(par_start)
            levels_end.append(par_end)
            levels_min_pos.append(par_min_p)
            levels_max_pos.append(par_max_p)
            levels_valid.append(par_valid)
            levels_valid_count.append(par_vc)

            cur_k, cur_v = par_k, par_v
            cur_start, cur_end, cur_valid = par_start, par_end, par_valid
            cur_min_p, cur_max_p = par_min_p, par_max_p
            cur_exists, cur_vc = par_exists, par_vc

        return {
            "n_leaves": n_leaves,
            "leaf_width": blk,
            "leaf_tok_idx": leaf_tok_idx,
            "levels_k": levels_k,
            "levels_v": levels_v,
            "levels_start": levels_start,
            "levels_end": levels_end,
            "levels_min_pos": levels_min_pos,
            "levels_max_pos": levels_max_pos,
            "levels_valid": levels_valid,
            "levels_valid_count": levels_valid_count,
            "leaf_surp": leaf_surp,
            "leaf_surp_matured_ts": leaf_surp_matured_ts,
        }

    def _top_down_select_leaves(
        self,
        q_grp: torch.Tensor,
        decision_ts_ns: torch.Tensor,
        pyramid: dict[str, Any],
        *,
        q_start: int = 0,
        q_avail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-down ``O(T log T)`` radix-4 tree selection with strict boundary-ancestor handling.

        Any internal node with ``node_start <= decision_ts < node_end`` is NEVER scored using
        its aggregate summary vector (which depends on future children); instead it is expanded
        unconditionally to its children so zero future information can ever enter routing!
        """
        bsz, n_g, seq_len, d_h = q_grp.shape
        device = q_grp.device
        levels_k: list[torch.Tensor] = pyramid["levels_k"]
        levels_start: list[torch.Tensor] = pyramid["levels_start"]
        levels_end: list[torch.Tensor] = pyramid["levels_end"]
        levels_min_pos: list[torch.Tensor] = pyramid["levels_min_pos"]
        levels_max_pos: list[torch.Tensor] = pyramid["levels_max_pos"]
        levels_valid: list[torch.Tensor] = pyramid["levels_valid"]
        leaf_surp: torch.Tensor = pyramid["leaf_surp"]
        leaf_surp_matured_ts: torch.Tensor = pyramid["leaf_surp_matured_ts"]
        n_leaves: int = pyramid["n_leaves"]
        n_levels = len(levels_k)
        scale = 1.0 / math.sqrt(float(d_h))

        # Start from all nodes at top level L-1.
        n_top = levels_k[-1].shape[2]
        cand = (
            torch.arange(n_top, dtype=torch.int64, device=device)
            .view(1, 1, 1, n_top)
            .expand(bsz, n_g, seq_len, n_top)
            .clone()
        )
        d_ts = decision_ts_ns.view(bsz, 1, seq_len, 1)  # [B, 1, T, 1]
        q_pos = torch.arange(seq_len, dtype=torch.int64, device=device).view(1, 1, seq_len, 1)

        # Descend strictly top-down from L-1 to 1.
        for lvl in range(n_levels - 1, 0, -1):
            n_nodes_lvl = levels_k[lvl].shape[2]
            m_cand = cand.shape[-1]
            in_bounds = (cand >= 0) & (cand < n_nodes_lvl)
            safe_cand = torch.where(in_bounds, cand, torch.zeros_like(cand))

            # Gather availability & positional bounds for candidate nodes.
            flat_idx = safe_cand.view(bsz, -1)  # [B, G*T*M]
            n_start = torch.gather(levels_start[lvl], 1, flat_idx).view(bsz, n_g, seq_len, m_cand)
            n_end = torch.gather(levels_end[lvl], 1, flat_idx).view(bsz, n_g, seq_len, m_cand)
            n_min_p = torch.gather(levels_min_pos[lvl], 1, flat_idx).view(bsz, n_g, seq_len, m_cand)
            n_max_p = torch.gather(levels_max_pos[lvl], 1, flat_idx).view(bsz, n_g, seq_len, m_cand)
            n_val = torch.gather(levels_valid[lvl], 1, flat_idx).view(bsz, n_g, seq_len, m_cand)

            is_causal = in_bounds & n_val & (n_end <= d_ts) & (n_max_p <= q_pos)
            # Boundary ancestor: contains valid prefix-eligible descendants (never read summary!).
            is_boundary = in_bounds & n_val & (~is_causal) & (n_start <= d_ts) & (n_min_p <= q_pos)

            # Gather K_node ONLY for strictly causal nodes (mask out boundary & future BEFORE dot!).
            k_lvl = levels_k[lvl]  # [B, G, N_nodes, D_h]
            idx_kv = safe_cand.view(bsz, n_g, -1, 1).expand(-1, -1, -1, d_h)
            k_cand = torch.gather(k_lvl, 2, idx_kv).view(bsz, n_g, seq_len, m_cand, d_h)
            k_cand_safe = torch.where(is_causal.unsqueeze(-1), k_cand, torch.zeros_like(k_cand))

            # Pass 9B #20: Compute routing dots in FP64 so Q=K=2^64 never overflows FP32 to inf!
            raw_scores = (
                torch.einsum(
                    "bgtd,bgtmd->bgtm", q_grp.to(torch.float64), k_cand_safe.to(torch.float64)
                )
                * scale
            )
            # Pass 9B #17: Structural tiering (2=anchor ancestor, 1=boundary, 0=causal, -1=masked)
            # eliminates finite 1e30/2e30 constants that huge scores like 2^104 could beat!
            tier = torch.full(cand.shape, -1, dtype=torch.int64, device=device)
            tier = torch.where(is_causal, torch.zeros_like(tier), tier)
            tier = torch.where(is_boundary, torch.ones_like(tier), tier)
            if self.use_init_anchor:
                is_anchor_anc = (cand == 0) & (is_causal | is_boundary)
                tier = torch.where(is_anchor_anc, torch.full_like(tier, 2), tier)

            extra_slots = 3 if self.use_init_anchor else 2
            k_keep = min(m_cand, self.beam_width + extra_slots)
            _, kept = _deterministic_tiered_topk(tier, raw_scores, cand, k_keep)

            # Expand each kept parent u -> 4 children [4u, 4u+1, 4u+2, 4u+3].
            n_child_lvl = levels_k[lvl - 1].shape[2]
            offsets = torch.arange(4, dtype=torch.int64, device=device).view(1, 1, 1, 1, 4)
            children = kept.unsqueeze(-1) * 4 + offsets  # [B, G, T, k_keep, 4]
            children = torch.where(
                (kept.unsqueeze(-1) >= 0) & (children < n_child_lvl),
                children,
                torch.full_like(children, -1),
            )
            cand = children.view(bsz, n_g, seq_len, k_keep * 4)

        # Level 0 (Leaves): evaluate strictly causal & prefix-valid leaves ONLY.
        m_leaf = cand.shape[-1]
        in_bounds = (cand >= 0) & (cand < n_leaves)
        safe_leaf = torch.where(in_bounds, cand, torch.zeros_like(cand))
        flat_leaf = safe_leaf.view(bsz, -1)

        l_end = torch.gather(levels_end[0], 1, flat_leaf).view(bsz, n_g, seq_len, m_leaf)
        l_min_p = torch.gather(levels_min_pos[0], 1, flat_leaf).view(bsz, n_g, seq_len, m_leaf)
        l_max_p = torch.gather(levels_max_pos[0], 1, flat_leaf).view(bsz, n_g, seq_len, m_leaf)
        l_val = torch.gather(levels_valid[0], 1, flat_leaf).view(bsz, n_g, seq_len, m_leaf)
        leaf_causal = in_bounds & l_val & (l_end <= d_ts) & (l_max_p <= q_pos)
        # Pass 9B #21: Exclude leaves completely covered by Branch C local window [q-w+1, q]
        # from the non-anchor Branch B retrieval pool (preserving anchor leaf 0 when enabled!).
        win_start = q_pos - (self.window_size - 1)
        not_subsumed_by_swa = l_min_p < win_start
        is_anchor = (
            leaf_causal & (cand == 0) if self.use_init_anchor else torch.zeros_like(leaf_causal)
        )
        leaf_eligible = is_anchor | (leaf_causal & not_subsumed_by_swa)

        # Gather leaf K_cmp strictly for eligible causal leaves.
        k_leaf_lvl = levels_k[0]  # [B, G, N_leaves, D_h]
        idx_lkv = safe_leaf.view(bsz, n_g, -1, 1).expand(-1, -1, -1, d_h)
        k_leaf_cand = torch.gather(k_leaf_lvl, 2, idx_lkv).view(bsz, n_g, seq_len, m_leaf, d_h)
        k_leaf_safe = torch.where(
            leaf_eligible.unsqueeze(-1), k_leaf_cand, torch.zeros_like(k_leaf_cand)
        )

        # Differentiable leaf routing score evaluated in FP64 (Pass 9B #20: zero FP32 overflow!).
        route_dot = (
            torch.einsum("bgtd,bgtmd->bgtm", q_grp.to(torch.float64), k_leaf_safe.to(torch.float64))
            * scale
        )

        # Strictly causal surprise term (matured_ts <= decision_ts).
        l_surp = torch.gather(leaf_surp, 1, flat_leaf).view(bsz, n_g, seq_len, m_leaf)
        l_smat = torch.gather(leaf_surp_matured_ts, 1, flat_leaf).view(bsz, n_g, seq_len, m_leaf)
        surp_ok = leaf_eligible & (l_smat <= d_ts)
        gamma_surp = (2.0 * torch.sigmoid(self.theta_surp)).to(torch.float64).view(1, 1, 1, 1)
        diff_leaf_score = route_dot + gamma_surp * torch.where(
            surp_ok, l_surp.to(torch.float64), torch.zeros_like(route_dot)
        )

        # Non-differentiable Aux-Loss-Free bias enters ranking score ONLY (never softmax logits!).
        b_buf = self.aux_balance_bias
        max_b = b_buf.numel()
        safe_b_idx = torch.clamp(safe_leaf, max=max_b - 1)
        bal_bias = torch.where(
            safe_leaf < max_b,
            b_buf[safe_b_idx].to(torch.float64),
            torch.zeros_like(diff_leaf_score),
        ).detach()

        rank_score = diff_leaf_score.detach() + bal_bias
        leaf_tier = torch.full(cand.shape, -1, dtype=torch.int64, device=device)
        leaf_tier = torch.where(leaf_eligible, torch.zeros_like(leaf_tier), leaf_tier)
        if self.use_init_anchor:
            leaf_tier = torch.where(is_anchor, torch.ones_like(leaf_tier), leaf_tier)

        k_sel = min(self.top_k_blocks, n_leaves, m_leaf)
        _, sel_blocks = _deterministic_tiered_topk(leaf_tier, rank_score, cand, k_sel)

        # Re-gather differentiable leaf score for selected blocks to inject into Branch B logits.
        sel_valid = sel_blocks >= 0
        safe_sel = torch.where(sel_valid, sel_blocks, torch.zeros_like(sel_blocks))
        idx_skv = safe_sel.view(bsz, n_g, -1, 1).expand(-1, -1, -1, d_h)
        k_sel = torch.gather(k_leaf_lvl, 2, idx_skv).view(bsz, n_g, seq_len, k_sel, d_h)
        k_sel_safe = torch.where(sel_valid.unsqueeze(-1), k_sel, torch.zeros_like(k_sel))
        sel_dot = (
            torch.einsum("bgtd,bgtkd->bgtk", q_grp.to(torch.float64), k_sel_safe.to(torch.float64))
            * scale
        )

        flat_sel = safe_sel.view(bsz, -1)
        s_surp = torch.gather(leaf_surp, 1, flat_sel).view(bsz, n_g, seq_len, sel_blocks.shape[-1])
        s_smat = torch.gather(leaf_surp_matured_ts, 1, flat_sel).view(
            bsz, n_g, seq_len, sel_blocks.shape[-1]
        )
        s_surp_ok = sel_valid & (s_smat <= d_ts)
        sel_diff_score = sel_dot + gamma_surp * torch.where(
            s_surp_ok, s_surp.to(torch.float64), torch.zeros_like(sel_dot)
        )
        sel_diff_score = torch.where(sel_valid, sel_diff_score, torch.zeros_like(sel_diff_score))

        # Track non-anchor usage counts strictly for AVAILABLE sparse queries (t >= q_start)!
        with torch.no_grad():
            sel_sparse = sel_blocks[:, :, q_start:, :]
            val_sparse = sel_valid[:, :, q_start:, :]
            if q_avail is not None:
                val_sparse = val_sparse & q_avail[:, None, q_start:, None]
            flat_used = sel_sparse[val_sparse]
            if self.use_init_anchor:
                flat_used = flat_used[flat_used != 0]
            usage = torch.zeros(n_leaves, dtype=torch.float64, device=device)
            if flat_used.numel() > 0:
                usage.scatter_add_(
                    0, flat_used, torch.ones(flat_used.numel(), dtype=torch.float64, device=device)
                )

        return sel_blocks, sel_diff_score, usage

    def _branch_a_pyramid_attention(
        self,
        q_h: torch.Tensor,
        decision_ts_ns: torch.Tensor,
        pyramid: dict[str, Any],
        *,
        q_start: int = 0,
    ) -> tuple[torch.Tensor, int, int]:
        """Branch A: prefix-invariant ``O(T log T)`` bounded causal compressed pyramid attention.

        For every sparse query ``(b, t >= q_start)``, computes ``hi(b, t)`` in
        ``O((T + N_l) log N_l)`` via ``_compute_hi_leaves_joint_nlogn`` and constructs the exact
        disjoint radix-4 frontier covering ``[0, hi(b, t))`` strictly within the sealed §18.3.1
        node budget for EVERY ``block_size >= 1`` and EVERY session density (using
        ``eff_blk_span = 1`` for session-partitioned pyramids and a single ``O(T * D)``
        output scatter — P1-6).

        Returns:
            ``(o_cmp_h [B, H, T, D_h], max_nodes_per_query, total_scored_nodes)``.
        """
        bsz, _, seq_len, _ = q_h.shape
        device = q_h.device
        levels_k: list[torch.Tensor] = pyramid["levels_k"]
        levels_v: list[torch.Tensor] = pyramid["levels_v"]
        levels_end: list[torch.Tensor] = pyramid["levels_end"]
        levels_valid: list[torch.Tensor] = pyramid["levels_valid"]
        # P1-6: Session-partitioned leaves can contain as few as 1 token each regardless of
        # block_size, so use worst-case span=1 for prefix-invariant sealed budget enforcement!
        eff_blk_span = (
            1
            if pyramid["leaf_tok_idx"] is not None
            else int(pyramid.get("leaf_width", self.block_size))
        )

        level_offsets_list: list[int] = []
        cur_off = 0
        for lv_k in levels_k:
            level_offsets_list.append(cur_off)
            cur_off += int(lv_k.shape[2])
        level_offsets = tuple(level_offsets_list)

        flat_k = torch.cat(levels_k, dim=2)  # [B, G, N_all, D_h]
        flat_v = torch.cat(levels_v, dim=2)  # [B, G, N_all, D_h]
        flat_end = torch.cat(levels_end, dim=1)  # [B, N_all]
        flat_max_pos = torch.cat(pyramid["levels_max_pos"], dim=1)  # [B, N_all]
        flat_val = torch.cat(levels_valid, dim=1)  # [B, N_all]

        leaf_end = levels_end[0]  # [B, N_leaves]
        leaf_max_pos = pyramid["levels_max_pos"][0]  # [B, N_leaves]
        leaf_val = levels_valid[0]  # [B, N_leaves]

        frontier_cache: dict[int, torch.Tensor] = {}
        max_nodes_per_query = 0
        total_scored_nodes = 0
        o_batches: list[torch.Tensor] = []

        for b in range(bsz):
            l_end_b = leaf_end[b]  # [N_leaves]
            l_max_p_b = leaf_max_pos[b]  # [N_leaves]
            l_val_b = leaf_val[b]  # [N_leaves]
            dec_b = decision_ts_ns[b]  # [T]

            # Pass 8B #5: Exact joint O((T+N_l) log N_l) causal & prefix leaf frontier!
            hi_b = _compute_hi_leaves_joint_nlogn(l_end_b, l_max_p_b, l_val_b, dec_b)
            hi_buckets: dict[int, list[int]] = {}
            for q_idx, hi_val in enumerate(hi_b.tolist()):
                if q_idx >= q_start and hi_val > 0:
                    hi_buckets.setdefault(int(hi_val), []).append(q_idx)

            # P1-6: Accumulate active slices in O(T * D) and perform ONE single index_copy!
            q_parts: list[torch.Tensor] = []
            o_parts: list[torch.Tensor] = []
            for hi_val in sorted(hi_buckets.keys()):
                q_list = hi_buckets[hi_val]
                gids_t = frontier_cache.get(hi_val)
                if gids_t is None:
                    gids = _radix4_causal_frontier_gids(
                        hi_val, level_offsets, block_size=eff_blk_span
                    )
                    gids_t = torch.tensor(gids, dtype=torch.int64, device=device)
                    frontier_cache[hi_val] = gids_t
                n_f = int(gids_t.numel())
                if n_f == 0:
                    continue
                if n_f > max_nodes_per_query:
                    max_nodes_per_query = n_f
                total_scored_nodes += len(q_list) * n_f

                q_idx_t = torch.tensor(q_list, dtype=torch.int64, device=device)
                q_sub = q_h[b : b + 1, :, q_idx_t, :]  # [1, H, n_q, D_h]
                k_sub = self._expand_kv_heads(flat_k[b : b + 1, :, gids_t, :])
                v_sub = self._expand_kv_heads(flat_v[b : b + 1, :, gids_t, :])

                dec_sub = dec_b[q_idx_t].view(1, -1, 1)  # [1, n_q, 1]
                q_pos_sub = q_idx_t.view(1, -1, 1)  # [1, n_q, 1]
                f_val = flat_val[b : b + 1, gids_t].unsqueeze(1)  # [1, 1, n_f]
                f_end = flat_end[b : b + 1, gids_t].unsqueeze(1)  # [1, 1, n_f]
                f_max_p = flat_max_pos[b : b + 1, gids_t].unsqueeze(1)  # [1, 1, n_f]
                m_sub = (
                    (f_val & (f_end <= dec_sub) & (f_max_p <= q_pos_sub))
                    .unsqueeze(1)
                    .expand(1, self.n_heads, len(q_list), n_f)
                )
                o_sub = tiled_fp32_fp64_softmax_twosum_attn(
                    q_sub, k_sub, v_sub, m_sub, softcap=self.softcap, block_n=64, return_fp64=True
                )
                q_parts.append(q_idx_t)
                o_parts.append(o_sub.squeeze(0))

            o_b = torch.zeros(
                (self.n_heads, seq_len, self.head_dim), dtype=torch.float64, device=device
            )
            if q_parts:
                all_q = torch.cat(q_parts, dim=0)
                all_o = torch.cat(o_parts, dim=1)
                o_b = o_b.index_copy(1, all_q, all_o)

            o_batches.append(o_b)

        return torch.stack(o_batches, dim=0), max_nodes_per_query, total_scored_nodes

    def _branch_b_selected_block_attention(
        self,
        q_h: torch.Tensor,
        k_g: torch.Tensor,
        v_g: torch.Tensor,
        ts_avail_ns: torch.Tensor,
        decision_ts_ns: torch.Tensor,
        token_valid: torch.Tensor,
        sel_blocks: torch.Tensor,
        sel_diff_score: torch.Tensor,
        leaf_tok_idx: torch.Tensor | None = None,
        leaf_width_override: int | None = None,
    ) -> torch.Tensor:
        """Branch B: GQA-shared Top-K fine block attention with differentiable route bias."""
        bsz, n_g, seq_len, k_sel = sel_blocks.shape
        device = q_h.device
        default_lw = self.block_size if leaf_width_override is None else int(leaf_width_override)
        leaf_width = default_lw if leaf_tok_idx is None else int(leaf_tok_idx.shape[-1])
        k_tokens = k_sel * leaf_width

        # Expand block indices -> fine token indices [B, G, T, K_sel * leaf_width].
        if leaf_tok_idx is None:
            tok_offsets = torch.arange(leaf_width, dtype=torch.int64, device=device).view(
                1, 1, 1, 1, leaf_width
            )
            tok_idx = sel_blocks.unsqueeze(-1) * leaf_width + tok_offsets
            tok_in_bounds = (sel_blocks.unsqueeze(-1) >= 0) & (tok_idx < seq_len)
        else:
            sel_valid = sel_blocks >= 0
            safe_blk = torch.where(sel_valid, sel_blocks, torch.zeros_like(sel_blocks))
            flat_blk = safe_blk.view(bsz, -1, 1).expand(-1, -1, leaf_width)
            tok_idx = torch.gather(leaf_tok_idx, 1, flat_blk).view(
                bsz, n_g, seq_len, k_sel, leaf_width
            )
            tok_in_bounds = sel_valid.unsqueeze(-1) & (tok_idx >= 0) & (tok_idx < seq_len)

        safe_tok = torch.where(tok_in_bounds, tok_idx, torch.zeros_like(tok_idx)).view(
            bsz, n_g, seq_len, k_tokens
        )
        tok_in_bounds_flat = tok_in_bounds.view(bsz, n_g, seq_len, k_tokens)

        # Gather per-token availability, validity, AND strict positional prefix (safe_tok <= q_pos).
        flat_tok = safe_tok.view(bsz, -1)
        tok_ts = torch.gather(ts_avail_ns, 1, flat_tok).view(bsz, n_g, seq_len, k_tokens)
        tok_val = torch.gather(token_valid, 1, flat_tok).view(bsz, n_g, seq_len, k_tokens)
        q_pos = torch.arange(seq_len, dtype=torch.int64, device=device).view(1, 1, seq_len, 1)
        tok_mask = (
            tok_in_bounds_flat
            & tok_val
            & (safe_tok <= q_pos)
            & (tok_ts <= decision_ts_ns.view(bsz, 1, seq_len, 1))
        )

        # Differentiable log-sigmoid routing bias expanded per token in each selected block.
        route_prob = torch.sigmoid(sel_diff_score / self.tau_route) + 1e-4
        route_bias_blk = self.alpha_route * torch.log(route_prob)  # [B, G, T, K_sel]
        route_bias_tok = (
            route_bias_blk.unsqueeze(-1)
            .expand(bsz, n_g, seq_len, k_sel, leaf_width)
            .reshape(bsz, n_g, seq_len, k_tokens)
        )

        # Gather fine K, V once per GQA group and chunk across query dimension for low RAM.
        o_out = torch.zeros_like(q_h)
        q_chunk = 256
        for q0 in range(0, seq_len, q_chunk):
            q1 = min(q0 + q_chunk, seq_len)
            t_c = q1 - q0
            idx_c = (
                safe_tok[:, :, q0:q1, :]
                .reshape(bsz, n_g, t_c * k_tokens, 1)
                .expand(-1, -1, -1, self.head_dim)
            )
            k_c = torch.gather(k_g, 2, idx_c).view(bsz, n_g, t_c, k_tokens, self.head_dim)
            v_c = torch.gather(v_g, 2, idx_c).view(bsz, n_g, t_c, k_tokens, self.head_dim)

            k_h = self._expand_kv_heads(k_c)
            v_h = self._expand_kv_heads(v_c)
            m_h = self._expand_kv_heads(tok_mask[:, :, q0:q1, :])
            rb_h = self._expand_kv_heads(route_bias_tok[:, :, q0:q1, :])

            o_out[:, :, q0:q1, :] = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q_h[:, :, q0:q1, :],
                k_h,
                v_h,
                m_h,
                softcap=self.softcap,
                route_bias=rb_h,
                block_n=leaf_width,
                return_fp64=True,
            )
        return o_out

    def _can_use_fused_k1(
        self,
        q_h: torch.Tensor,
        k_g: torch.Tensor,
        v_g: torch.Tensor,
        ts_avail: torch.Tensor,
        dec_ts: torch.Tensor,
        t_valid: torch.Tensor,
        *,
        clocks_default_monotone: bool,
        use_fused_override: bool | None = None,
        window_size: int | None = None,
    ) -> bool:
        """Return True iff certified ``K1-TSSA`` (``fused_causal_tssa_fp32``) is exact & safe."""
        mode = self.use_fused_triton if use_fused_override is None else use_fused_override
        if mode is False:
            return False
        dev = q_h.device
        if dev.type != "cuda" and mode is not True:
            return False
        if self.head_dim <= 0 or self.head_dim > 256 or int(q_h.shape[-2]) == 0:
            return False
        capturing = _is_cuda_stream_capturing(dev)
        if not clocks_default_monotone:
            if capturing:
                return False
            n_p = int(q_h.shape[-2])
            if window_size is None:
                pos = torch.arange(n_p, dtype=torch.int64, device=dev)
                causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
                eff_key = causal.unsqueeze(0) & t_valid.unsqueeze(1)
                if bool((eff_key & (ts_avail.unsqueeze(1) > dec_ts.unsqueeze(2))).any().item()):
                    return False
            else:
                # Conservative monotone check: running max of active ts_avail[<=i] <= dec_ts[i]
                neg_inf = torch.full_like(ts_avail, -(1 << 62))
                ts_eff = torch.where(t_valid, ts_avail, neg_inf)
                run_max = torch.cummax(ts_eff, dim=-1).values
                if bool((run_max > dec_ts).any().item()):
                    return False
        if not capturing:
            # Keep extreme FP32-overflow inputs (e.g. FLT_MAX stress tests) on the exact FP64 path.
            max_abs = torch.stack(
                [q_h.detach().abs().amax(), k_g.detach().abs().amax(), v_g.detach().abs().amax()]
            ).amax()
            if not bool(torch.isfinite(max_abs).item()) or float(max_abs.item()) > 1e18:
                return False
        return True

    def _branch_c_swa_attention(
        self,
        q_h: torch.Tensor,
        k_g: torch.Tensor,
        v_g: torch.Tensor,
        ts_avail_ns: torch.Tensor,
        decision_ts_ns: torch.Tensor,
        token_valid: torch.Tensor,
        *,
        clocks_default_monotone: bool = False,
        use_fused_override: bool | None = None,
    ) -> torch.Tensor:
        """Branch C: exact causal sliding-window attention (``w = window_size``)."""
        bsz, _, seq_len, _ = q_h.shape
        device = q_h.device
        win = min(self.window_size, seq_len)
        if self._can_use_fused_k1(
            q_h,
            k_g,
            v_g,
            ts_avail_ns,
            decision_ts_ns,
            token_valid,
            clocks_default_monotone=clocks_default_monotone,
            use_fused_override=use_fused_override,
            window_size=win,
        ):
            from mars_titan.v15.kernels.triton_v15_ssa_kernels import fused_causal_tssa_fp32

            capturing = _is_cuda_stream_capturing(device)
            o_f32 = fused_causal_tssa_fp32(
                q_h.to(torch.float32),
                k_g.to(torch.float32),
                v_g.to(torch.float32),
                valid_mask=token_valid,
                temperature=1.0,
                softcap=self.softcap,
                window_size=win,
                check_finite=not capturing,
                assume_finite_inputs=capturing,
            )
            if isinstance(o_f32, tuple):
                o_f32 = o_f32[0]
            return o_f32.to(torch.float64)
        o_out = torch.zeros_like(q_h)

        # Chunk along Q to keep peak memory O(q_chunk * win * D).
        q_chunk = 256
        offsets = torch.arange(-(win - 1), 1, dtype=torch.int64, device=device)  # [win]
        for q0 in range(0, seq_len, q_chunk):
            q1 = min(q0 + q_chunk, seq_len)
            t_c = q1 - q0
            q_pos = torch.arange(q0, q1, dtype=torch.int64, device=device).unsqueeze(1)  # [t_c, 1]
            s_idx = q_pos + offsets.unsqueeze(0)  # [t_c, win]
            in_b = (s_idx >= 0) & (s_idx <= q_pos)
            safe_s = torch.where(in_b, s_idx, torch.zeros_like(s_idx))  # [t_c, win]

            flat_s = safe_s.reshape(-1)  # [t_c * win]
            k_c = k_g[:, :, flat_s, :].view(bsz, self.n_kv_heads, t_c, win, self.head_dim)
            v_c = v_g[:, :, flat_s, :].view(bsz, self.n_kv_heads, t_c, win, self.head_dim)

            ts_c = ts_avail_ns[:, flat_s].view(bsz, t_c, win)
            val_c = token_valid[:, flat_s].view(bsz, t_c, win)
            d_ts_c = decision_ts_ns[:, q0:q1].unsqueeze(-1)
            mask_c = in_b.unsqueeze(0) & val_c & (ts_c <= d_ts_c)  # [B, t_c, win]

            k_h = self._expand_kv_heads(k_c)
            v_h = self._expand_kv_heads(v_c)
            m_h = mask_c.unsqueeze(1).expand(bsz, self.n_heads, t_c, win)

            o_out[:, :, q0:q1, :] = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q_h[:, :, q0:q1, :],
                k_h,
                v_h,
                m_h,
                softcap=self.softcap,
                block_n=64,
                return_fp64=True,
            )
        return o_out

    def _compute_causal_dense_prefix(
        self,
        q_h: torch.Tensor,
        k_g: torch.Tensor,
        v_g: torch.Tensor,
        ts_avail: torch.Tensor,
        dec_ts: torch.Tensor,
        t_valid: torch.Tensor,
        *,
        clocks_default_monotone: bool = False,
        use_fused_override: bool | None = None,
    ) -> torch.Tensor:
        """Exact causal dense attention over prefix ``0..n_p-1`` reading ONLY ``0..n_p-1``."""
        bsz, _, n_p, _ = q_h.shape
        device = q_h.device
        if self._can_use_fused_k1(
            q_h,
            k_g,
            v_g,
            ts_avail,
            dec_ts,
            t_valid,
            clocks_default_monotone=clocks_default_monotone,
            use_fused_override=use_fused_override,
            window_size=None,
        ):
            from mars_titan.v15.kernels.triton_v15_ssa_kernels import fused_causal_tssa_fp32

            capturing = _is_cuda_stream_capturing(device)
            o_f32 = fused_causal_tssa_fp32(
                q_h.to(torch.float32),
                k_g.to(torch.float32),
                v_g.to(torch.float32),
                valid_mask=t_valid,
                temperature=1.0,
                softcap=self.softcap,
                window_size=None,
                check_finite=not capturing,
                assume_finite_inputs=capturing,
            )
            if isinstance(o_f32, tuple):
                o_f32 = o_f32[0]
            return o_f32.to(torch.float64).transpose(1, 2).contiguous().view(bsz, n_p, self.d_model)
        k_h = self._expand_kv_heads(k_g)
        v_h = self._expand_kv_heads(v_g)
        pos = torch.arange(n_p, dtype=torch.int64, device=device)
        causal_pos = pos.unsqueeze(0) <= pos.unsqueeze(1)  # [n_p, n_p]
        dense_mask = (
            causal_pos.unsqueeze(0)
            & t_valid.unsqueeze(1)
            & (ts_avail.unsqueeze(1) <= dec_ts.unsqueeze(2))
        )
        dense_mask_h = dense_mask.unsqueeze(1).expand(bsz, self.n_heads, n_p, n_p)
        o_h = tiled_fp32_fp64_softmax_twosum_attn(
            q_h, k_h, v_h, dense_mask_h, softcap=self.softcap, block_n=64, return_fp64=True
        )
        return o_h.transpose(1, 2).contiguous().view(bsz, n_p, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        ts_avail_ns: torch.Tensor | None = None,
        decision_ts_ns: torch.Tensor | None = None,
        token_valid: torch.Tensor | None = None,
        session_ids: torch.Tensor | None = None,
        session_close_avail_ts_ns: torch.Tensor | None = None,
        surprise_psi: torch.Tensor | None = None,
        surprise_matured_ts_ns: torch.Tensor | None = None,
        regime_ctx: torch.Tensor | None = None,
        enabled: bool | None = None,
        force_sparse: bool = False,
        force_dense: bool = False,
        final_block_complete: bool = False,
        return_trace: bool = False,
        use_fused_triton: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, TemporalSSATrace]:
        """Forward pass for ``T-SSA`` with per-query prefix-causal auto-dense (3B-P1-3 + P0-9).

        - For ``T <= dense_threshold`` (default ``1024``, §18.1 L1313) when ``force_sparse=False``,
          ALL queries execute exact causal dense attention (``mode="dense"``).
        - For ``T > dense_threshold`` when ``force_sparse=False``, prefix queries
          ``t < dense_threshold`` execute the EXACT SAME causal dense attention over keys
          ``0..dense_threshold-1`` (fixed ``O(dense_threshold^2)`` cost) while suffix queries
          ``t >= dense_threshold`` execute 3-branch sparse T-SSA (``mode="sparse"``),
          guaranteeing **literal ``0.000e+00`` prefix invariance across ``1024 -> 1025`` AND
          ``8192 -> 8193``**!
        - ``final_block_complete=True`` strictly requires ``session_ids`` (P2-6).
        """
        if force_sparse and force_dense:
            raise ValueError("Cannot specify both force_sparse=True and force_dense=True")
        if final_block_complete and session_ids is None:
            raise ValueError(
                "final_block_complete=True requires explicit session_ids so extending a "
                "completed short final leaf with a subsequent session cannot regroup tokens."
            )
        # Pass 12B P1-1 (#1934): Enforce strict IEEE FP32/FP64 dtypes, FP32 params, and
        # zero mixed-precision context BEFORE the enabled=False short-circuit!
        _assert_ieee_float_tensor(x, "x")
        _assert_no_mixed_precision_context(x.device)
        if surprise_psi is not None:
            _assert_ieee_float_tensor(surprise_psi, "surprise_psi")
        if regime_ctx is not None:
            _assert_ieee_float_tensor(regime_ctx, "regime_ctx")
        _assert_strict_fp32_parameters(self)

        is_enabled = self.enabled if enabled is None else bool(enabled)
        if not is_enabled:
            x_g = _attach_strict_fp32_backward_guard(x, "TemporalSSA.forward")
            if return_trace:
                return x_g, TemporalSSATrace("disabled", None, None, None, None)
            return x_g

        squeezed = x.ndim == 2
        if squeezed:
            h_in = x.unsqueeze(0)
        elif x.ndim == 3:
            h_in = x
        else:
            raise ValueError(
                f"Expected 2D [T, D] or 3D [B, T, D] input, got shape {tuple(x.shape)}"
            )

        h_in = _ensure_strict_fp32_tensor(h_in)
        bsz, seq_len, dim = h_in.shape
        if dim != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {dim}")
        device = h_in.device

        if ts_avail_ns is None:
            ts_avail = (
                torch.arange(seq_len, dtype=torch.int64, device=device).unsqueeze(0).expand(bsz, -1)
            )
        else:
            ts_raw = _as_checked_signed_int64_tensor(ts_avail_ns, "ts_avail_ns", device)
            ts_avail = ts_raw.unsqueeze(0) if squeezed and ts_raw.ndim == 1 else ts_raw

        if decision_ts_ns is None:
            dec_ts = ts_avail
        else:
            dec_raw = _as_checked_signed_int64_tensor(decision_ts_ns, "decision_ts_ns", device)
            dec_ts = dec_raw.unsqueeze(0) if squeezed and dec_raw.ndim == 1 else dec_raw

        if token_valid is None:
            t_valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        else:
            t_valid = (
                token_valid.unsqueeze(0) if squeezed and token_valid.ndim == 1 else token_valid
            )
            t_valid = t_valid.to(device=device, dtype=torch.bool)

        sess_t: torch.Tensor | None = None
        if session_ids is not None:
            sess_raw = _as_checked_signed_int64_tensor(session_ids, "session_ids", device)
            sess_t = sess_raw.unsqueeze(0) if squeezed and sess_raw.ndim == 1 else sess_raw
            if sess_t.ndim == 1 and bsz > 1:
                sess_t = sess_t.unsqueeze(0).expand(bsz, -1)
            if sess_t.shape != (bsz, seq_len):
                raise ValueError(f"session_ids shape {tuple(sess_t.shape)} != ({bsz}, {seq_len})")

        sess_close_t: torch.Tensor | None = None
        if session_close_avail_ts_ns is not None:
            sc_raw = _as_checked_signed_int64_tensor(
                session_close_avail_ts_ns, "session_close_avail_ts_ns", device
            )
            sess_close_t = sc_raw.unsqueeze(0) if squeezed and sc_raw.ndim == 1 else sc_raw
            if sess_close_t.ndim == 1 and bsz > 1:
                sess_close_t = sess_close_t.unsqueeze(0).expand(bsz, -1)
            if sess_close_t.shape != (bsz, seq_len):
                raise ValueError(
                    f"session_close_avail_ts_ns shape {tuple(sess_close_t.shape)} != "
                    f"({bsz}, {seq_len})"
                )

        surp = None
        if surprise_psi is not None:
            surp = (
                surprise_psi.unsqueeze(0) if squeezed and surprise_psi.ndim == 1 else surprise_psi
            )
            surp = surp.to(device=device, dtype=torch.float32)

        smat = None
        if surprise_matured_ts_ns is not None:
            sm_raw = _as_checked_signed_int64_tensor(
                surprise_matured_ts_ns, "surprise_matured_ts_ns", device
            )
            smat = sm_raw.unsqueeze(0) if squeezed and sm_raw.ndim == 1 else sm_raw

        reg = None
        if regime_ctx is not None:
            reg = regime_ctx.unsqueeze(0) if squeezed and regime_ctx.ndim == 2 else regime_ctx
            reg = reg.to(device=device, dtype=torch.float32)

        # Strict query-row availability gate (P0-9): unavailable OR sentinel INT64_MIN/NaT rows
        # MUST NOT leak into Q projections, K/V, branch gates, or residual output!
        ts_clock_ok = (ts_avail > -(1 << 62)) & (ts_avail < (1 << 62))
        dec_clock_ok = (dec_ts > -(1 << 62)) & (dec_ts < (1 << 62))
        t_valid = t_valid & ts_clock_ok
        q_avail = ts_clock_ok & dec_clock_ok & (ts_avail <= dec_ts)  # [B, T]
        row_q_valid = t_valid & q_avail
        h_kv_clean = torch.where(t_valid.unsqueeze(-1), h_in, torch.zeros_like(h_in))
        h_q_clean = torch.where(row_q_valid.unsqueeze(-1), h_in, torch.zeros_like(h_in))
        h_res = torch.where(q_avail.unsqueeze(-1), h_in, torch.zeros_like(h_in))

        # Pass 11B P0-4 & P1-1: Project Q, K, V uniformly in FP64 with fixed chunking so finite
        # FLT_MAX future tokens NEVER overflow w_q/w_k to +-inf (preventing 0.0 * inf = NaN in
        # backward!) and representable FP32 outputs under W_v*W_out scaling never saturate!
        q_h = (
            _apply_seq_chunked_fp64(self.w_q, h_q_clean)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k_g = (
            _apply_seq_chunked_fp64(self.w_k, h_kv_clean)
            .view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v_g = (
            _apply_seq_chunked_fp64(self.w_v, h_kv_clean)
            .view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        # 3B-P1-3 + P0-9: Sealed auto-dense for T <= dense_threshold AND prefix-causal dense
        # for t < dense_threshold when T > dense_threshold (exact 0.000e+00 on 1024 -> 1025)!
        use_full_dense = bool(force_dense) or (
            (not force_sparse) and (seq_len <= self.dense_threshold)
        )
        clocks_default_monotone = (ts_avail_ns is None) and (decision_ts_ns is None)
        if use_full_dense:
            o_cat64 = self._compute_causal_dense_prefix(
                q_h,
                k_g,
                v_g,
                ts_avail,
                dec_ts,
                t_valid,
                clocks_default_monotone=clocks_default_monotone,
                use_fused_override=use_fused_triton,
            )
            delta64 = _apply_seq_chunked_fp64(self.w_out, o_cat64)
            h_out64 = h_res.to(torch.float64) + torch.where(
                q_avail.unsqueeze(-1), delta64, torch.zeros_like(delta64)
            )
            h_out = h_out64.to(torch.float32)
            out_final = _attach_strict_fp32_backward_guard(
                h_out.squeeze(0) if squeezed else h_out, "TemporalSSA.forward"
            )
            if return_trace:
                return out_final, TemporalSSATrace("dense", None, None, None, None)
            return out_final

        n_dense_prefix = 0 if force_sparse else min(seq_len, self.dense_threshold)

        # 3-branch sparse T-SSA path (for queries t >= n_dense_prefix).
        # FIX-11 (#2695 P2-2): When training with force_sparse=True on short windows
        # 2 <= T < block_size (no session_ids), use eff_blk = max(1, T // 2) so at least one
        # strictly causal complete leaf closes before later queries, waking w_k_cmp & w_v_cmp
        # while leaving T >= block_size, .eval(), and session_ids paths 0.000e+00 untouched!
        short_blk_override = (
            max(1, seq_len // 2)
            if (
                self.training and force_sparse and sess_t is None and 2 <= seq_len < self.block_size
            )
            else None
        )
        pyramid = self._build_radix4_pyramid(
            h_kv_clean,
            ts_avail,
            t_valid,
            surp,
            smat,
            final_block_complete=final_block_complete,
            session_ids=sess_t,
            session_close_avail_ts_ns=sess_close_t,
            block_size_override=short_blk_override,
        )
        q_grp = q_h.view(bsz, self.n_kv_heads, self.group_size, seq_len, self.head_dim).mean(dim=2)

        o_cmp_h, ba_max_nodes, ba_total_scored = self._branch_a_pyramid_attention(
            q_h, dec_ts, pyramid, q_start=n_dense_prefix
        )
        sel_blocks, sel_diff_score, usage = self._top_down_select_leaves(
            q_grp, dec_ts, pyramid, q_start=n_dense_prefix, q_avail=row_q_valid
        )
        o_slc_h = self._branch_b_selected_block_attention(
            q_h,
            k_g,
            v_g,
            ts_avail,
            dec_ts,
            t_valid,
            sel_blocks,
            sel_diff_score,
            leaf_tok_idx=pyramid["leaf_tok_idx"],
            leaf_width_override=short_blk_override,
        )
        o_swa_h = self._branch_c_swa_attention(
            q_h,
            k_g,
            v_g,
            ts_avail,
            dec_ts,
            t_valid,
            clocks_default_monotone=clocks_default_monotone,
            use_fused_override=use_fused_triton,
        )

        o_cmp = o_cmp_h.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        o_slc = o_slc_h.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        o_swa = o_swa_h.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

        if self.regime_dim > 0:
            if reg is None:
                reg = torch.zeros(
                    (bsz, seq_len, self.regime_dim), dtype=torch.float32, device=device
                )
            reg_clean = torch.where(row_q_valid.unsqueeze(-1), reg, torch.zeros_like(reg))
            gate_in = torch.cat([h_q_clean, reg_clean], dim=-1)
        else:
            gate_in = h_q_clean

        raw_g64 = torch.sigmoid(_apply_seq_chunked_fp64(self.gate_mlp, gate_in))  # [B, T, 3] FP64
        g_cmp64 = self.g_cmp_floor + (1.0 - self.g_cmp_floor) * raw_g64[..., 0:1]
        g_slc64 = raw_g64[..., 1:2]
        g_swa64 = raw_g64[..., 2:3]
        gates = torch.cat([g_cmp64, g_slc64, g_swa64], dim=-1).to(torch.float32)

        o_fused64 = g_cmp64 * o_cmp + g_slc64 * o_slc + g_swa64 * o_swa
        if n_dense_prefix > 0:
            o_dense_prefix = self._compute_causal_dense_prefix(
                q_h[:, :, :n_dense_prefix, :],
                k_g[:, :, :n_dense_prefix, :],
                v_g[:, :, :n_dense_prefix, :],
                ts_avail[:, :n_dense_prefix],
                dec_ts[:, :n_dense_prefix],
                t_valid[:, :n_dense_prefix],
                clocks_default_monotone=clocks_default_monotone,
                use_fused_override=use_fused_triton,
            )
            o_combined64 = torch.cat([o_dense_prefix, o_fused64[:, n_dense_prefix:, :]], dim=1)
        else:
            o_combined64 = o_fused64

        delta64 = _apply_seq_chunked_fp64(self.w_out, o_combined64)
        h_out64 = h_res.to(torch.float64) + torch.where(
            q_avail.unsqueeze(-1),
            delta64,
            torch.zeros_like(delta64),
        )
        h_out = h_out64.to(torch.float32)
        out_final = _attach_strict_fp32_backward_guard(
            h_out.squeeze(0) if squeezed else h_out, "TemporalSSA.forward"
        )
        if return_trace:
            sel_b_trace = sel_blocks.detach()
            if n_dense_prefix > 0:
                sel_b_trace = sel_b_trace.clone()
                sel_b_trace[:, :, :n_dense_prefix, :] = -1
            trace = TemporalSSATrace(
                mode="sparse",
                selected_blocks=sel_b_trace,
                selected_block_scores=sel_diff_score.detach(),
                branch_gates=gates.detach(),
                block_usage_counts=usage.detach(),
                n_leaves=pyramid["n_leaves"],
                tree_levels=len(pyramid["levels_k"]),
                branch_a_max_nodes_per_query=ba_max_nodes,
                branch_a_total_scored_nodes=ba_total_scored,
            )
            return out_final, trace
        return out_final


@torch.no_grad()
def temporal_ssa_fp64_reference(
    module: TemporalSSA,
    x: torch.Tensor,
    *,
    ts_avail_ns: torch.Tensor | None = None,
    decision_ts_ns: torch.Tensor | None = None,
    token_valid: torch.Tensor | None = None,
    session_ids: torch.Tensor | None = None,
    session_close_avail_ts_ns: torch.Tensor | None = None,
    surprise_psi: torch.Tensor | None = None,
    surprise_matured_ts_ns: torch.Tensor | None = None,
    regime_ctx: torch.Tensor | None = None,
    force_sparse: bool = False,
    force_dense: bool = False,
    final_block_complete: bool = False,
    fixed_trace: TemporalSSATrace | None = None,
) -> torch.Tensor:
    """Exact pure-IEEE-FP64 dense-masked reference for ``TemporalSSA`` parity auditing.

    Evaluates all linear projections, compression summaries, softcap, softmax, gating, and
    ``W_out`` strictly in ``torch.float64`` on the exact same (fixed) selection graph.
    """
    if force_sparse and force_dense:
        raise ValueError("Cannot specify both force_sparse=True and force_dense=True")
    if final_block_complete and session_ids is None:
        raise ValueError(
            "final_block_complete=True requires explicit session_ids so extending a "
            "completed short final leaf with a subsequent session cannot regroup tokens."
        )
    _assert_ieee_float_tensor(x, "x")
    _assert_no_mixed_precision_context(x.device)
    if surprise_psi is not None:
        _assert_ieee_float_tensor(surprise_psi, "surprise_psi")
    if regime_ctx is not None:
        _assert_ieee_float_tensor(regime_ctx, "regime_ctx")
    _assert_strict_fp32_parameters(module)
    if not module.enabled:
        return x.to(torch.float64).clone()

    squeezed = x.ndim == 2
    h_in = (x.unsqueeze(0) if squeezed else x).to(torch.float64)
    bsz, seq_len, _ = h_in.shape
    device = h_in.device
    pos_inf_i64 = 1 << 62
    neg_inf_i64 = -(1 << 62)

    if ts_avail_ns is None:
        ts_avail = (
            torch.arange(seq_len, dtype=torch.int64, device=device).unsqueeze(0).expand(bsz, -1)
        )
    else:
        ts_raw = _as_checked_signed_int64_tensor(ts_avail_ns, "ts_avail_ns", device)
        ts_avail = ts_raw.unsqueeze(0) if squeezed and ts_raw.ndim == 1 else ts_raw
    if decision_ts_ns is None:
        dec_ts = ts_avail
    else:
        dec_raw = _as_checked_signed_int64_tensor(decision_ts_ns, "decision_ts_ns", device)
        dec_ts = dec_raw.unsqueeze(0) if squeezed and dec_raw.ndim == 1 else dec_raw
    if token_valid is None:
        t_valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
    else:
        t_valid = (
            token_valid.unsqueeze(0) if squeezed and token_valid.ndim == 1 else token_valid
        ).to(device=device, dtype=torch.bool)

    sess_t: torch.Tensor | None = None
    if session_ids is not None:
        sess_raw = _as_checked_signed_int64_tensor(session_ids, "session_ids", device)
        sess_t = sess_raw.unsqueeze(0) if squeezed and sess_raw.ndim == 1 else sess_raw
        if sess_t.ndim == 1 and bsz > 1:
            sess_t = sess_t.unsqueeze(0).expand(bsz, -1)

    sess_close_t: torch.Tensor | None = None
    if session_close_avail_ts_ns is not None:
        sc_raw = _as_checked_signed_int64_tensor(
            session_close_avail_ts_ns, "session_close_avail_ts_ns", device
        )
        sess_close_t = sc_raw.unsqueeze(0) if squeezed and sc_raw.ndim == 1 else sc_raw
        if sess_close_t.ndim == 1 and bsz > 1:
            sess_close_t = sess_close_t.unsqueeze(0).expand(bsz, -1)

    def _lin64(lin: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
        w64 = lin.weight.to(torch.float64)
        b64 = lin.bias.to(torch.float64) if lin.bias is not None else None
        return torch.nn.functional.linear(inp, w64, b64)

    def _expand64(kv: torch.Tensor) -> torch.Tensor:
        if module.group_size == 1:
            return kv
        return kv.repeat_interleave(module.group_size, dim=1)

    def _dense_prefix64(
        q_p: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        ts_p: torch.Tensor,
        dec_p: torch.Tensor,
        val_p: torch.Tensor,
    ) -> torch.Tensor:
        p_len = int(q_p.shape[2])
        k_h_p = _expand64(k_p)
        v_h_p = _expand64(v_p)
        pos_p = torch.arange(p_len, dtype=torch.int64, device=device)
        m_p = (
            (
                (pos_p.unsqueeze(0) <= pos_p.unsqueeze(1)).unsqueeze(0)
                & val_p.unsqueeze(1)
                & (ts_p.unsqueeze(1) <= dec_p.unsqueeze(2))
            )
            .unsqueeze(1)
            .expand(bsz, module.n_heads, p_len, p_len)
        )
        o_h_p = dense_masked_attention_fp64_reference(
            q_p, k_h_p, v_h_p, m_p, softcap=module.softcap
        )
        return o_h_p.transpose(1, 2).contiguous().view(bsz, p_len, module.d_model)

    ts_clock_ok = (ts_avail > neg_inf_i64) & (ts_avail < pos_inf_i64)
    dec_clock_ok = (dec_ts > neg_inf_i64) & (dec_ts < pos_inf_i64)
    t_valid = t_valid & ts_clock_ok
    q_avail = ts_clock_ok & dec_clock_ok & (ts_avail <= dec_ts)
    row_q_valid = t_valid & q_avail
    h_kv_clean = torch.where(t_valid.unsqueeze(-1), h_in, torch.zeros_like(h_in))
    h_q_clean = torch.where(row_q_valid.unsqueeze(-1), h_in, torch.zeros_like(h_in))
    h_res = torch.where(q_avail.unsqueeze(-1), h_in, torch.zeros_like(h_in))

    q_h = (
        _lin64(module.w_q, h_q_clean)
        .view(bsz, seq_len, module.n_heads, module.head_dim)
        .transpose(1, 2)
    )
    k_g = (
        _lin64(module.w_k, h_kv_clean)
        .view(bsz, seq_len, module.n_kv_heads, module.head_dim)
        .transpose(1, 2)
    )
    v_g = (
        _lin64(module.w_v, h_kv_clean)
        .view(bsz, seq_len, module.n_kv_heads, module.head_dim)
        .transpose(1, 2)
    )

    use_full_dense = bool(force_dense) or (
        (not force_sparse) and (seq_len <= module.dense_threshold)
    )
    if use_full_dense:
        o_cat = _dense_prefix64(q_h, k_g, v_g, ts_avail, dec_ts, t_valid)
        out = h_res + torch.where(
            q_avail.unsqueeze(-1), _lin64(module.w_out, o_cat), torch.zeros_like(h_in)
        )
        return out.squeeze(0) if squeezed else out

    n_dense_prefix = 0 if force_sparse else min(seq_len, module.dense_threshold)

    # Obtain fixed sparse graph if not passed.
    if fixed_trace is None:
        _, fixed_trace = module.forward(
            x,
            ts_avail_ns=ts_avail_ns,
            decision_ts_ns=decision_ts_ns,
            token_valid=token_valid,
            session_ids=session_ids,
            session_close_avail_ts_ns=session_close_avail_ts_ns,
            surprise_psi=surprise_psi,
            surprise_matured_ts_ns=surprise_matured_ts_ns,
            regime_ctx=regime_ctx,
            force_sparse=force_sparse,
            force_dense=force_dense,
            final_block_complete=final_block_complete,
            return_trace=True,
        )

    # Branch A in pure FP64 (mirroring session layout, P0-9 close clock, 2B-P1-1, & P1-6).
    blk = module.block_size
    k_cmp_tok = _lin64(module.w_k_cmp, h_kv_clean).view(
        bsz, seq_len, module.n_kv_heads, module.head_dim
    )
    v_cmp_tok = _lin64(module.w_v_cmp, h_kv_clean).view(
        bsz, seq_len, module.n_kv_heads, module.head_dim
    )
    leaf_tok_idx: torch.Tensor | None = None
    leaf_complete64: torch.Tensor | None = None
    leaf_next_sess_tok: torch.Tensor | None = None
    leaf_last_tok: torch.Tensor | None = None
    if sess_t is not None:
        (
            n_leaves,
            leaf_tok_idx,
            leaf_complete64,
            leaf_exists,
            leaf_next_sess_tok,
            leaf_last_tok,
        ) = _build_session_leaf_layout(seq_len, blk, sess_t, t_valid, final_block_complete)
        leaf_width = int(leaf_tok_idx.shape[-1])
        slot_has_tok = leaf_tok_idx >= 0
        safe_tok_l = torch.where(slot_has_tok, leaf_tok_idx, torch.zeros_like(leaf_tok_idx))
        flat_tok_l = safe_tok_l.view(bsz, -1)
        idx_kv = flat_tok_l.view(bsz, n_leaves * leaf_width, 1, 1).expand(
            -1, -1, module.n_kv_heads, module.head_dim
        )
        k_blks = torch.gather(k_cmp_tok, 1, idx_kv).view(
            bsz, n_leaves, leaf_width, module.n_kv_heads, module.head_dim
        )
        v_blks = torch.gather(v_cmp_tok, 1, idx_kv).view(
            bsz, n_leaves, leaf_width, module.n_kv_heads, module.head_dim
        )
        k_blks = torch.where(
            slot_has_tok.unsqueeze(-1).unsqueeze(-1), k_blks, torch.zeros_like(k_blks)
        )
        v_blks = torch.where(
            slot_has_tok.unsqueeze(-1).unsqueeze(-1), v_blks, torch.zeros_like(v_blks)
        )
        ts_g = torch.gather(ts_avail, 1, flat_tok_l).view(bsz, n_leaves, leaf_width)
        val_g = torch.gather(t_valid, 1, flat_tok_l).view(bsz, n_leaves, leaf_width)
        val_blks = slot_has_tok & val_g
        ts_start_blks = torch.where(val_blks, ts_g, torch.full_like(ts_g, pos_inf_i64))
        ts_end_blks = torch.where(val_blks, ts_g, torch.full_like(ts_g, neg_inf_i64))
        pad_len = 0
    else:
        leaf_width = blk
        n_leaves = (seq_len + blk - 1) // blk
        pad_len = n_leaves * blk - seq_len
        if pad_len > 0:
            z_kv = torch.zeros(
                (bsz, pad_len, module.n_kv_heads, module.head_dim),
                dtype=torch.float64,
                device=device,
            )
            k_cmp_tok = torch.cat([k_cmp_tok, z_kv], dim=1)
            v_cmp_tok = torch.cat([v_cmp_tok, z_kv], dim=1)
            ts_raw_pad = torch.cat(
                [
                    ts_avail,
                    torch.full((bsz, pad_len), pos_inf_i64, dtype=torch.int64, device=device),
                ],
                dim=1,
            )
            val_pad = torch.cat(
                [t_valid, torch.zeros((bsz, pad_len), dtype=torch.bool, device=device)], dim=1
            )
        else:
            ts_raw_pad = ts_avail
            val_pad = t_valid
        k_blks = k_cmp_tok.view(bsz, n_leaves, blk, module.n_kv_heads, module.head_dim)
        v_blks = v_cmp_tok.view(bsz, n_leaves, blk, module.n_kv_heads, module.head_dim)
        val_blks = val_pad.view(bsz, n_leaves, blk)
        ts_raw_blks = ts_raw_pad.view(bsz, n_leaves, blk)
        ts_start_blks = torch.where(
            val_blks, ts_raw_blks, torch.full_like(ts_raw_blks, pos_inf_i64)
        )
        ts_end_blks = torch.where(val_blks, ts_raw_blks, torch.full_like(ts_raw_blks, neg_inf_i64))

    pos_w = torch.softmax(module.cmp_pos_logits.to(torch.float64), dim=0)[:leaf_width]
    w_eff = torch.where(
        val_blks,
        pos_w.view(1, 1, leaf_width).expand(bsz, n_leaves, leaf_width),
        torch.zeros_like(val_blks, dtype=torch.float64),
    )
    w_sum = torch.sum(w_eff, dim=-1, keepdim=True)
    leaf_valid = w_sum.squeeze(-1) > 0.0
    w_norm = w_eff / torch.where(w_sum > 0.0, w_sum, torch.ones_like(w_sum))
    k_leaf = torch.einsum("bnl,bnlgd->bgnd", w_norm, k_blks)
    v_leaf = torch.einsum("bnl,bnlgd->bgnd", w_norm, v_blks)
    inf_ts = torch.full((bsz, n_leaves), pos_inf_i64, dtype=torch.int64, device=device)
    leaf_start64 = torch.where(leaf_valid, torch.amin(ts_start_blks, dim=-1), inf_ts)
    constituent_end = torch.amax(ts_end_blks, dim=-1)
    if leaf_tok_idx is not None:
        leaf_is_short = val_blks.sum(dim=-1) < blk
        valid_tok_idx = torch.where(val_blks, leaf_tok_idx, torch.full_like(leaf_tok_idx, -1))
        last_valid_tok = torch.amax(valid_tok_idx, dim=-1)
        exp_ok = torch.zeros((bsz, n_leaves), dtype=torch.bool, device=device)
        exp_ts = inf_ts
        if sess_close_t is not None:
            has_short_last = leaf_valid & leaf_is_short & (last_valid_tok >= 0)
            safe_last = torch.where(
                has_short_last, last_valid_tok, torch.zeros_like(last_valid_tok)
            )
            exp_raw = torch.gather(sess_close_t, 1, safe_last)
            exp_ok = has_short_last & (exp_raw > neg_inf_i64) & (exp_raw < pos_inf_i64)
            exp_ts = torch.where(exp_ok, exp_raw, inf_ts)
        if leaf_complete64 is None:
            raise RuntimeError("Internal invariant violation: leaf_complete64 is None")
        leaf_closed = leaf_valid & (leaf_complete64 | exp_ok)
        leaf_end = torch.where(leaf_closed, constituent_end, inf_ts)
        leaf_max_pos64 = torch.where(leaf_closed, last_valid_tok, inf_ts)
        leaf_end = torch.where(exp_ok, torch.maximum(constituent_end, exp_ts), leaf_end)
        if leaf_next_sess_tok is not None:
            has_next_no_exp = leaf_closed & (~exp_ok) & (leaf_next_sess_tok >= 0)
            safe_next = torch.where(
                has_next_no_exp, leaf_next_sess_tok, torch.zeros_like(leaf_next_sess_tok)
            )
            next_raw = torch.gather(ts_avail, 1, safe_next)
            next_ok = (next_raw > neg_inf_i64) & (next_raw < pos_inf_i64)
            next_close = torch.where(next_ok, next_raw, inf_ts)
            leaf_end = torch.where(has_next_no_exp, torch.maximum(leaf_end, next_close), leaf_end)
            leaf_max_pos64 = torch.where(
                has_next_no_exp, torch.maximum(leaf_max_pos64, leaf_next_sess_tok), leaf_max_pos64
            )
    else:
        leaf_is_full64 = val_blks.sum(dim=-1) == blk
        slot_pos64 = (
            torch.arange(n_leaves * blk, dtype=torch.int64, device=device)
            .view(1, n_leaves, blk)
            .expand(bsz, -1, -1)
        )
        pos_min64 = torch.where(val_blks, slot_pos64, torch.full_like(slot_pos64, pos_inf_i64))
        pos_max64 = torch.where(val_blks, slot_pos64, torch.full_like(slot_pos64, neg_inf_i64))
        leaf_min_pos64 = torch.where(leaf_valid, torch.amin(pos_min64, dim=-1), inf_ts)
        constituent_max_pos64 = torch.amax(pos_max64, dim=-1)
        if n_leaves > 1:
            rev_valid64 = torch.flip(leaf_valid, dims=[1])
            suf_any64 = torch.flip(
                torch.cummax(rev_valid64.to(torch.int64), dim=1).values > 0, dims=[1]
            )
            has_later_valid64 = torch.cat(
                [suf_any64[:, 1:], torch.zeros((bsz, 1), dtype=torch.bool, device=device)], dim=1
            )
            rev_start64 = torch.flip(leaf_start64, dims=[1])
            suf_min64 = torch.flip(torch.cummin(rev_start64, dim=1).values, dims=[1])
            next_valid_start64 = torch.cat(
                [
                    suf_min64[:, 1:],
                    torch.full((bsz, 1), pos_inf_i64, dtype=torch.int64, device=device),
                ],
                dim=1,
            )
            rev_mp64 = torch.flip(leaf_min_pos64, dims=[1])
            suf_mp64 = torch.flip(torch.cummin(rev_mp64, dim=1).values, dims=[1])
            next_valid_mp64 = torch.cat(
                [
                    suf_mp64[:, 1:],
                    torch.full((bsz, 1), pos_inf_i64, dtype=torch.int64, device=device),
                ],
                dim=1,
            )
        else:
            has_later_valid64 = torch.zeros((bsz, n_leaves), dtype=torch.bool, device=device)
            next_valid_start64 = inf_ts
            next_valid_mp64 = inf_ts
        leaf_exists = torch.ones((bsz, n_leaves), dtype=torch.bool, device=device)
        leaf_closed = leaf_valid & (leaf_is_full64 | has_later_valid64)
        short_closed64 = torch.maximum(constituent_end, next_valid_start64)
        leaf_end = torch.where(
            leaf_is_full64,
            constituent_end,
            torch.where(leaf_closed, short_closed64, inf_ts),
        )
        slot_max_pos64 = (
            ((torch.arange(n_leaves, dtype=torch.int64, device=device) + 1) * blk - 1)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        short_closed_mp64 = torch.maximum(constituent_max_pos64, next_valid_mp64)
        leaf_max_pos64 = torch.where(
            leaf_valid,
            torch.where(
                leaf_is_full64,
                constituent_max_pos64,
                torch.where(leaf_closed, short_closed_mp64, inf_ts),
            ),
            slot_max_pos64,
        )

    levels_k64: list[torch.Tensor] = [k_leaf]
    levels_v64: list[torch.Tensor] = [v_leaf]
    levels_end64: list[torch.Tensor] = [leaf_end]
    levels_mp64: list[torch.Tensor] = [leaf_max_pos64]
    levels_val64: list[torch.Tensor] = [leaf_valid]
    ck, cv, ce, cmp_, cva = k_leaf, v_leaf, leaf_end, leaf_max_pos64, leaf_valid
    cex, cvc = leaf_exists, leaf_valid.to(torch.int64)
    while ck.shape[2] > 4:
        nc = ck.shape[2]
        np_ = (nc + 3) // 4
        pc = np_ * 4 - nc
        if pc > 0:
            zk = torch.zeros(
                (bsz, module.n_kv_heads, pc, module.head_dim),
                dtype=torch.float64,
                device=device,
            )
            ck = torch.cat([ck, zk], dim=2)
            cv = torch.cat([cv, zk], dim=2)
            pad_inf = torch.full((bsz, pc), pos_inf_i64, dtype=torch.int64, device=device)
            ce = torch.cat([ce, pad_inf], dim=1)
            cmp_ = torch.cat([cmp_, pad_inf], dim=1)
            cva = torch.cat([cva, torch.zeros((bsz, pc), dtype=torch.bool, device=device)], dim=1)
            cex = torch.cat([cex, torch.zeros((bsz, pc), dtype=torch.bool, device=device)], dim=1)
            cvc = torch.cat([cvc, torch.zeros((bsz, pc), dtype=torch.int64, device=device)], dim=1)
        vg = cva.view(bsz, np_, 4)
        exg = cex.view(bsz, np_, 4)
        vcg = cvc.view(bsz, np_, 4)
        eg = ce.view(bsz, np_, 4)
        mpg = cmp_.view(bsz, np_, 4)
        pvc = torch.sum(vcg, dim=-1)
        pv = pvc > 0
        pex = torch.all(exg, dim=-1)
        cnt = torch.sum(vg.to(torch.float64), dim=-1, keepdim=True)
        wg = vg.to(torch.float64) / torch.where(cnt > 0.0, cnt, torch.ones_like(cnt))
        ck = torch.einsum(
            "bpc,bgpcd->bgpd", wg, ck.view(bsz, module.n_kv_heads, np_, 4, module.head_dim)
        )
        cv = torch.einsum(
            "bpc,bgpcd->bgpd", wg, cv.view(bsz, module.n_kv_heads, np_, 4, module.head_dim)
        )
        eff_eg = torch.where(
            exg,
            torch.where(vg, eg, torch.full_like(eg, neg_inf_i64)),
            torch.full_like(eg, pos_inf_i64),
        )
        eff_mpg = torch.where(
            exg,
            mpg,
            torch.full_like(mpg, pos_inf_i64),
        )
        par_inf = torch.full((bsz, np_), pos_inf_i64, dtype=torch.int64, device=device)
        ce = torch.where(pv & pex, torch.amax(eff_eg, dim=-1), par_inf)
        cmp_ = torch.where(pv & pex, torch.amax(eff_mpg, dim=-1), par_inf)
        cva, cex, cvc = pv, pex, pvc
        levels_k64.append(ck)
        levels_v64.append(cv)
        levels_end64.append(ce)
        levels_mp64.append(cmp_)
        levels_val64.append(cva)

    lv_offs: list[int] = []
    cur_off = 0
    for lk in levels_k64:
        lv_offs.append(cur_off)
        cur_off += int(lk.shape[2])
    lv_offs_t = tuple(lv_offs)
    flat_k64 = torch.cat(levels_k64, dim=2)
    flat_v64 = torch.cat(levels_v64, dim=2)
    flat_e64 = torch.cat(levels_end64, dim=1)
    flat_mp64 = torch.cat(levels_mp64, dim=1)
    flat_va64 = torch.cat(levels_val64, dim=1)
    q_pos64 = torch.arange(seq_len, dtype=torch.int64, device=device)

    eff_blk_span = 1 if leaf_tok_idx is not None else blk
    o_cmp_h = torch.zeros(
        (bsz, module.n_heads, seq_len, module.head_dim), dtype=torch.float64, device=device
    )
    for b in range(bsz):
        hi_b = _compute_hi_leaves_joint_nlogn(
            leaf_end[b], leaf_max_pos64[b], leaf_valid[b], dec_ts[b]
        )
        hi_buckets: dict[int, list[int]] = {}
        for q_idx, hi_val in enumerate(hi_b.tolist()):
            if q_idx >= n_dense_prefix and hi_val > 0:
                hi_buckets.setdefault(int(hi_val), []).append(q_idx)
        for hi_val, q_list in hi_buckets.items():
            gids = _radix4_causal_frontier_gids(hi_val, lv_offs_t, block_size=eff_blk_span)
            if not gids:
                continue
            gids_t = torch.tensor(gids, dtype=torch.int64, device=device)
            q_idx_t = torch.tensor(q_list, dtype=torch.int64, device=device)
            q_sub = q_h[b : b + 1, :, q_idx_t, :]
            k_sub = _expand64(flat_k64[b : b + 1, :, gids_t, :])
            v_sub = _expand64(flat_v64[b : b + 1, :, gids_t, :])
            dec_sub = dec_ts[b, q_idx_t].view(1, -1, 1)
            q_pos_sub = q_idx_t.view(1, -1, 1)
            m_sub = (
                (
                    flat_va64[b : b + 1, gids_t].unsqueeze(1)
                    & (flat_e64[b : b + 1, gids_t].unsqueeze(1) <= dec_sub)
                    & (flat_mp64[b : b + 1, gids_t].unsqueeze(1) <= q_pos_sub)
                )
                .unsqueeze(1)
                .expand(1, module.n_heads, len(q_list), len(gids))
            )
            o_cmp_h[b : b + 1, :, q_idx_t, :] = dense_masked_attention_fp64_reference(
                q_sub, k_sub, v_sub, m_sub, softcap=module.softcap
            )

    # Branch B in pure FP64 on the exact fixed selected blocks.
    if fixed_trace.selected_blocks is None:
        raise ValueError("fixed_trace.selected_blocks must not be None in sparse FP64 reference")
    sel_blocks = fixed_trace.selected_blocks
    n_g = module.n_kv_heads
    k_sel = sel_blocks.shape[-1]
    k_tokens = k_sel * leaf_width
    sel_valid = sel_blocks >= 0
    safe_sel = torch.where(sel_valid, sel_blocks, torch.zeros_like(sel_blocks))
    q_grp = q_h.view(bsz, n_g, module.group_size, seq_len, module.head_dim).mean(dim=2)
    idx_skv = safe_sel.view(bsz, n_g, -1, 1).expand(-1, -1, -1, module.head_dim)
    k_sel64 = torch.gather(k_leaf, 2, idx_skv).view(bsz, n_g, seq_len, k_sel, module.head_dim)
    k_sel64 = torch.where(sel_valid.unsqueeze(-1), k_sel64, torch.zeros_like(k_sel64))
    sel_dot64 = torch.einsum("bgtd,bgtkd->bgtk", q_grp, k_sel64) / math.sqrt(float(module.head_dim))

    if surprise_psi is not None:
        s_in = (
            surprise_psi.unsqueeze(0) if squeezed and surprise_psi.ndim == 1 else surprise_psi
        ).to(device=device, dtype=torch.float64)
        if leaf_tok_idx is not None:
            slot_has_tok = leaf_tok_idx >= 0
            safe_tok_l = torch.where(slot_has_tok, leaf_tok_idx, torch.zeros_like(leaf_tok_idx))
            s_blks = torch.where(
                slot_has_tok,
                torch.gather(s_in, 1, safe_tok_l.view(bsz, -1)).view(bsz, n_leaves, leaf_width),
                torch.zeros((bsz, n_leaves, leaf_width), dtype=torch.float64, device=device),
            )
        else:
            if pad_len > 0:
                s_in = torch.cat(
                    [s_in, torch.zeros((bsz, pad_len), dtype=torch.float64, device=device)], dim=1
                )
            s_blks = s_in.view(bsz, n_leaves, blk)
        leaf_surp64 = torch.amax(torch.where(val_blks, s_blks, torch.zeros_like(s_blks)), dim=-1)
        if surprise_matured_ts_ns is not None:
            sm_raw = _as_checked_signed_int64_tensor(
                surprise_matured_ts_ns, "surprise_matured_ts_ns", device
            )
            sm_in = sm_raw.unsqueeze(0) if squeezed and sm_raw.ndim == 1 else sm_raw
            if leaf_tok_idx is not None:
                slot_has_tok = leaf_tok_idx >= 0
                safe_tok_l = torch.where(slot_has_tok, leaf_tok_idx, torch.zeros_like(leaf_tok_idx))
                sm_g = torch.gather(sm_in, 1, safe_tok_l.view(bsz, -1)).view(
                    bsz, n_leaves, leaf_width
                )
                sm_blks = torch.where(val_blks, sm_g, torch.full_like(sm_g, neg_inf_i64))
            else:
                if pad_len > 0:
                    sm_pad = torch.full(
                        (bsz, pad_len), neg_inf_i64, dtype=torch.int64, device=device
                    )
                    sm_in = torch.cat([sm_in, sm_pad], dim=1)
                sm_blks = torch.where(
                    val_blks,
                    sm_in.view(bsz, n_leaves, blk),
                    torch.full_like(val_blks, neg_inf_i64, dtype=torch.int64),
                )
            sm_valid_clock = (sm_blks > neg_inf_i64) & (sm_blks < pos_inf_i64)
            sm_eff = torch.where(
                val_blks,
                torch.where(sm_valid_clock, sm_blks, torch.full_like(sm_blks, pos_inf_i64)),
                torch.full_like(sm_blks, neg_inf_i64),
            )
            leaf_smat = torch.where(
                leaf_closed,
                torch.maximum(torch.amax(sm_eff, dim=-1), leaf_end),
                inf_ts,
            )
        else:
            leaf_smat = leaf_end
        flat_sel = safe_sel.view(bsz, -1)
        s_surp = torch.gather(leaf_surp64, 1, flat_sel).view(bsz, n_g, seq_len, k_sel)
        s_smat = torch.gather(leaf_smat, 1, flat_sel).view(bsz, n_g, seq_len, k_sel)
        gamma64 = 2.0 * torch.sigmoid(module.theta_surp.to(torch.float64)).view(1, 1, 1, 1)
        sel_score64 = sel_dot64 + gamma64 * torch.where(
            sel_valid & (s_smat <= dec_ts.view(bsz, 1, seq_len, 1)),
            s_surp,
            torch.zeros_like(s_surp),
        )
    else:
        sel_score64 = sel_dot64

    sel_score64 = torch.where(sel_valid, sel_score64, torch.zeros_like(sel_score64))
    route_bias_blk = module.alpha_route * torch.log(
        torch.sigmoid(sel_score64 / module.tau_route) + 1e-4
    )
    route_bias_tok = (
        route_bias_blk.unsqueeze(-1)
        .expand(bsz, n_g, seq_len, k_sel, leaf_width)
        .reshape(bsz, n_g, seq_len, k_tokens)
    )

    if leaf_tok_idx is None:
        tok_offsets = torch.arange(leaf_width, dtype=torch.int64, device=device).view(
            1, 1, 1, 1, leaf_width
        )
        tok_idx = sel_blocks.unsqueeze(-1) * leaf_width + tok_offsets
        tok_in_b = (sel_blocks.unsqueeze(-1) >= 0) & (tok_idx < seq_len)
    else:
        flat_blk = safe_sel.view(bsz, -1, 1).expand(-1, -1, leaf_width)
        tok_idx = torch.gather(leaf_tok_idx, 1, flat_blk).view(bsz, n_g, seq_len, k_sel, leaf_width)
        tok_in_b = sel_valid.unsqueeze(-1) & (tok_idx >= 0) & (tok_idx < seq_len)
    safe_tok = torch.where(tok_in_b, tok_idx, torch.zeros_like(tok_idx)).view(
        bsz, n_g, seq_len, k_tokens
    )
    flat_tok = safe_tok.view(bsz, -1)
    tok_ts = torch.gather(ts_avail, 1, flat_tok).view(bsz, n_g, seq_len, k_tokens)
    tok_val = torch.gather(t_valid, 1, flat_tok).view(bsz, n_g, seq_len, k_tokens)
    tok_mask = (
        tok_in_b.view(bsz, n_g, seq_len, k_tokens)
        & tok_val
        & (safe_tok <= q_pos64.view(1, 1, seq_len, 1))
        & (tok_ts <= dec_ts.view(bsz, 1, seq_len, 1))
    )

    idx_f = safe_tok.view(bsz, n_g, seq_len * k_tokens, 1).expand(-1, -1, -1, module.head_dim)
    k_sel_f = torch.gather(k_g, 2, idx_f).view(bsz, n_g, seq_len, k_tokens, module.head_dim)
    v_sel_f = torch.gather(v_g, 2, idx_f).view(bsz, n_g, seq_len, k_tokens, module.head_dim)
    o_slc_h = gathered_attention_fp64_reference(
        q_h,
        _expand64(k_sel_f),
        _expand64(v_sel_f),
        _expand64(tok_mask),
        softcap=module.softcap,
        route_bias=_expand64(route_bias_tok),
    )

    # Branch C (SWA) in pure FP64.
    win = min(module.window_size, seq_len)
    q_pos = torch.arange(seq_len, dtype=torch.int64, device=device).unsqueeze(1)
    s_idx = q_pos + torch.arange(-(win - 1), 1, dtype=torch.int64, device=device).unsqueeze(0)
    in_b = (s_idx >= 0) & (s_idx <= q_pos)
    safe_s = torch.where(in_b, s_idx, torch.zeros_like(s_idx)).reshape(-1)
    k_w = k_g[:, :, safe_s, :].view(bsz, n_g, seq_len, win, module.head_dim)
    v_w = v_g[:, :, safe_s, :].view(bsz, n_g, seq_len, win, module.head_dim)
    ts_w = ts_avail[:, safe_s].view(bsz, seq_len, win)
    val_w = t_valid[:, safe_s].view(bsz, seq_len, win)
    mask_w = (
        (in_b.unsqueeze(0) & val_w & (ts_w <= dec_ts.unsqueeze(-1)))
        .unsqueeze(1)
        .expand(bsz, module.n_heads, seq_len, win)
    )
    o_swa_h = gathered_attention_fp64_reference(
        q_h, _expand64(k_w), _expand64(v_w), mask_w, softcap=module.softcap
    )

    o_cmp = o_cmp_h.transpose(1, 2).contiguous().view(bsz, seq_len, module.d_model)
    o_slc = o_slc_h.transpose(1, 2).contiguous().view(bsz, seq_len, module.d_model)
    o_swa = o_swa_h.transpose(1, 2).contiguous().view(bsz, seq_len, module.d_model)

    if module.regime_dim > 0:
        if regime_ctx is None:
            reg64 = torch.zeros(
                (bsz, seq_len, module.regime_dim), dtype=torch.float64, device=device
            )
        else:
            reg64 = (
                regime_ctx.unsqueeze(0) if squeezed and regime_ctx.ndim == 2 else regime_ctx
            ).to(device=device, dtype=torch.float64)
        reg64_clean = torch.where(row_q_valid.unsqueeze(-1), reg64, torch.zeros_like(reg64))
        g_in = torch.cat([h_q_clean, reg64_clean], dim=-1)
    else:
        g_in = h_q_clean

    g_hid = torch.nn.functional.silu(_lin64(module.gate_mlp[0], g_in))  # type: ignore[arg-type]
    raw_g = torch.sigmoid(_lin64(module.gate_mlp[2], g_hid))  # type: ignore[arg-type]
    g_cmp = module.g_cmp_floor + (1.0 - module.g_cmp_floor) * raw_g[..., 0:1]
    g_slc = raw_g[..., 1:2]
    g_swa = raw_g[..., 2:3]

    o_fused = g_cmp * o_cmp + g_slc * o_slc + g_swa * o_swa
    if n_dense_prefix > 0:
        o_dense_prefix = _dense_prefix64(
            q_h[:, :, :n_dense_prefix, :],
            k_g[:, :, :n_dense_prefix, :],
            v_g[:, :, :n_dense_prefix, :],
            ts_avail[:, :n_dense_prefix],
            dec_ts[:, :n_dense_prefix],
            t_valid[:, :n_dense_prefix],
        )
        o_combined = torch.cat([o_dense_prefix, o_fused[:, n_dense_prefix:, :]], dim=1)
    else:
        o_combined = o_fused
    out = h_res + torch.where(
        q_avail.unsqueeze(-1), _lin64(module.w_out, o_combined), torch.zeros_like(h_in)
    )
    return out.squeeze(0) if squeezed else out

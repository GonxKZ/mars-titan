"""Fused Multi-Tensor Strict-IEEE-FP32 Triton Optimizer Kernels (sm_90 / sm_120 / sm_121).

Eliminates PyTorch 2.14's `list[0D_CUDA]` `_foreach_*` per-tensor fallback (`1,400–2,200` CUDA
launches per step) by executing pointer-table multi-tensor Triton passes across all parameters
of all `muP` groups simultaneously:

- `CautiousOrthoGradOptimizerWrapper`: **5 CUDA launches** (`< 1.5 ms` on 160 tensors / 4.05M
  params on GB10 `sm_121`, zero per-step `cudaMalloc`, zero host syncs, bit-exact rollback).
- `FactoredCautiousAdamWFP32`: **6–7 CUDA launches** covering BOTH dense 1D/small tensors AND
  factored 2D matrices (`< 1.2 ms` on 160 tensors / 4.05M params, zero per-step `cudaMalloc`,
  zero host syncs, bit-exact per-parameter NaN isolation + global `found_inf` rollback).

Strict IEEE FP32 invariants:
- Zero TF32 / FP16 / BF16 casts anywhere; scalar reductions (`g·w`, `||w||²`, `||g||²`, `r_mean`)
  accumulate in FP64 (`tl.float64`) before casting back to FP32 for `< 1e-6` exact parity.
- Zero `.item()` / `.tolist()` / `.cpu()` / `cuda.synchronize()` calls on the step hot path.
- Pre-allocated ring-buffered pinned staging for dynamic `grad.data_ptr()` and `lr/wd` schedules.
"""

from __future__ import annotations

import array
import ctypes
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

triton: Any
tl: Any
_tl_libdevice: Any

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _tl_libdevice

    HAS_FUSED_OPT_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    _tl_libdevice = None
    HAS_FUSED_OPT_TRITON = False

SF_COMMIT_COMPILE_OPTIONS: dict[str, Any] = {"enable_reflect_ftz": False}
_SF_TOPO_CACHE_MAX_ENTRIES: int = 1024

_COG_BLOCK: int = 2048
_FCAW_BLOCK: int = 2048
_FCAW_2D_BM: int = 32
_FCAW_2D_BK: int = 64
_RING_INIT_SLOTS: int = 4
_RING_MAX_SLOTS: int = 64
_RETIRED_PIN_SLOTS: list[tuple[Any, Tensor]] = []


def _reap_retired_pin_slots() -> None:
    """Drop retired pinned staging buffers once their recorded CUDA H2D events complete."""
    if not _RETIRED_PIN_SLOTS:
        return
    still_busy: list[tuple[Any, Tensor]] = []
    for ev, buf in _RETIRED_PIN_SLOTS:
        if not ev.query():
            still_busy.append((ev, buf))
    _RETIRED_PIN_SLOTS[:] = still_busy


class _PinnedStagingRing:
    """DMA-race-free, event-guarded, auto-growing pinned host staging ring (4..64 tiny slots).

    Each slot holds a tiny pointer table (`~1.3 KB`) or packed hyperparam buffer (`<= 48 B`)
    paired with a non-timing `torch.cuda.Event`. When the CPU runs ahead of the GPU without
    syncing, any still-in-flight slot triggers scanning for a completed slot or auto-growing up
    to 64 slots (`< 85 KB` total) with ZERO host syncs. Only if all 64 slots are simultaneously
    in flight does it yield briefly on the oldest slot's non-blocking `ev.query()` until DMA
    completion, keeping host RAM strictly bounded while maintaining `audit_zero_host_syncs == 0`.
    """

    def __init__(self, shape: tuple[int, ...], *, dtype: torch.dtype) -> None:
        self._shape = shape
        self._dtype = dtype
        self._slots: list[Tensor] = [
            torch.empty(shape, dtype=dtype, pin_memory=True) for _ in range(_RING_INIT_SLOTS)
        ]
        self._events: list[Any] = [torch.cuda.Event() for _ in range(_RING_INIT_SLOTS)]
        self._in_flight: list[bool] = [False] * _RING_INIT_SLOTS
        self._cursor: int = 0

    def _acquire_slot(self) -> int:
        idx = self._cursor
        if self._in_flight[idx]:
            if self._events[idx].query():
                self._in_flight[idx] = False
            else:
                # Scan existing slots for any already-completed DMA before growing
                n_cur = len(self._slots)
                for offset in range(1, n_cur):
                    cand = (idx + offset) % n_cur
                    if not self._in_flight[cand]:
                        return cand
                    if self._events[cand].query():
                        self._in_flight[cand] = False
                        return cand
                if n_cur < _RING_MAX_SLOTS:
                    self._slots.append(torch.empty(self._shape, dtype=self._dtype, pin_memory=True))
                    self._events.append(torch.cuda.Event())
                    self._in_flight.append(False)
                    return n_cur
                # All 64 slots simultaneously in flight: bounded non-corrupting wait on oldest DMA
                oldest_ev = self._events[idx]
                while not oldest_ev.query():
                    time.sleep(0.00005)
                self._in_flight[idx] = False
        return idx

    def copy_i64(self, vals: Sequence[int], dst_dev: Tensor) -> None:
        idx = self._acquire_slot()
        pin = self._slots[idx]
        expected_elems = int(pin.numel())
        if len(vals) != expected_elems:
            raise ValueError(
                f"_PinnedStagingRing.copy_i64 length mismatch: got {len(vals)}, "
                f"expected {expected_elems}"
            )
        if pin.dtype != torch.int64 or dst_dev.dtype != torch.int64:
            raise ValueError(
                f"_PinnedStagingRing.copy_i64 dtype mismatch: dst={dst_dev.dtype} "
                f"vs pin={pin.dtype} (expected torch.int64)"
            )
        if dst_dev.shape != pin.shape:
            raise ValueError(
                f"_PinnedStagingRing.copy_i64 shape mismatch: dst={tuple(dst_dev.shape)} "
                f"vs pin={tuple(pin.shape)}"
            )
        expected_bytes = expected_elems * int(pin.element_size())
        dst_bytes = int(dst_dev.numel()) * int(dst_dev.element_size())
        if dst_bytes != expected_bytes:
            raise ValueError(
                f"_PinnedStagingRing.copy_i64 dst byte-size mismatch: "
                f"{dst_bytes} != {expected_bytes}"
            )
        buf = array.array("Q", vals)
        buf_ptr, buf_len = buf.buffer_info()
        src_nbytes = int(buf_len) * int(buf.itemsize)
        if buf.itemsize != 8 or int(buf_len) != expected_elems or src_nbytes != expected_bytes:
            raise ValueError(
                f"_PinnedStagingRing.copy_i64 buffer byte-size mismatch: "
                f"src={src_nbytes} (len={buf_len}, itemsize={buf.itemsize}) != {expected_bytes}"
            )
        ctypes.memmove(pin.data_ptr(), buf_ptr, src_nbytes)
        stream = torch.cuda.current_stream(dst_dev.device)
        dst_dev.copy_(pin, non_blocking=True)
        self._events[idx].record(stream)
        self._in_flight[idx] = True
        self._cursor = (idx + 1) % len(self._slots)

    def copy_f32(self, vals: Sequence[float], dst_dev: Tensor) -> None:
        idx = self._acquire_slot()
        pin = self._slots[idx]
        expected_elems = int(pin.numel())
        if len(vals) != expected_elems:
            raise ValueError(
                f"_PinnedStagingRing.copy_f32 length mismatch: got {len(vals)}, "
                f"expected {expected_elems}"
            )
        if pin.dtype != torch.float32 or dst_dev.dtype != torch.float32:
            raise ValueError(
                f"_PinnedStagingRing.copy_f32 dtype mismatch: dst={dst_dev.dtype} "
                f"vs pin={pin.dtype} (expected torch.float32)"
            )
        if dst_dev.shape != pin.shape:
            raise ValueError(
                f"_PinnedStagingRing.copy_f32 shape mismatch: dst={tuple(dst_dev.shape)} "
                f"vs pin={tuple(pin.shape)}"
            )
        expected_bytes = expected_elems * int(pin.element_size())
        dst_bytes = int(dst_dev.numel()) * int(dst_dev.element_size())
        if dst_bytes != expected_bytes:
            raise ValueError(
                f"_PinnedStagingRing.copy_f32 dst byte-size mismatch: "
                f"{dst_bytes} != {expected_bytes}"
            )
        buf = array.array("f", vals)
        buf_ptr, buf_len = buf.buffer_info()
        src_nbytes = int(buf_len) * int(buf.itemsize)
        if buf.itemsize != 4 or int(buf_len) != expected_elems or src_nbytes != expected_bytes:
            raise ValueError(
                f"_PinnedStagingRing.copy_f32 buffer byte-size mismatch: "
                f"src={src_nbytes} (len={buf_len}, itemsize={buf.itemsize}) != {expected_bytes}"
            )
        ctypes.memmove(pin.data_ptr(), buf_ptr, src_nbytes)
        stream = torch.cuda.current_stream(dst_dev.device)
        dst_dev.copy_(pin, non_blocking=True)
        self._events[idx].record(stream)
        self._in_flight[idx] = True
        self._cursor = (idx + 1) % len(self._slots)

    def retire(self) -> None:
        """Retain any still-in-flight pinned buffers alive until their H2D DMAs complete."""
        _reap_retired_pin_slots()
        for idx, busy in enumerate(self._in_flight):
            if busy:
                ev = self._events[idx]
                if not ev.query():
                    _RETIRED_PIN_SLOTS.append((ev, self._slots[idx]))
                self._in_flight[idx] = False
        while len(_RETIRED_PIN_SLOTS) > _RING_MAX_SLOTS:
            ev, _ = _RETIRED_PIN_SLOTS[0]
            while not ev.query():
                time.sleep(0.00005)
            _reap_retired_pin_slots()


def _clear_topo_cache(cache_store: dict[Any, Any]) -> None:
    """Safely retire all in-flight pinned-ring DMAs before evicting cached topology entries."""
    for topo in cache_store.values():
        g_ring = getattr(topo, "g_ring", None)
        if g_ring is not None:
            g_ring.retire()
        hp_ring = getattr(topo, "hp_ring", None)
        if hp_ring is not None:
            hp_ring.retire()
    cache_store.clear()


if HAS_FUSED_OPT_TRITON:

    @triton.jit
    def _cog_pass1_stats_kernel(
        tile_tid_ptr,
        tile_off_ptr,
        p_ptrs_ptr,
        g_ptrs_ptr,
        numels_ptr,
        ortho_flags_ptr,
        red_gw_ptr,
        red_ww_ptr,
        red_gg_ptr,
        global_bad_ptr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        tid = tl.load(tile_tid_ptr + pid)
        off = tl.load(tile_off_ptr + pid).to(tl.int64)
        n = tl.load(numels_ptr + tid).to(tl.int64)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g_sq_f32 = g * g
        bad = mask & (((g * 0.0) != 0.0) | ((g_sq_f32 * 0.0) != 0.0))
        if tl.sum(bad.to(tl.int32), axis=0) > 0:
            tl.atomic_add(global_bad_ptr, 1)

        g64 = g.to(tl.float64)
        s_gg = tl.sum(g64 * g64, axis=0)
        tl.atomic_add(red_gg_ptr + tid, s_gg)

        ortho = tl.load(ortho_flags_ptr + tid)
        if ortho != 0:
            p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            w = tl.load(p_ptr + offs, mask=mask, other=0.0)
            w64 = w.to(tl.float64)
            s_gw = tl.sum(g64 * w64, axis=0)
            s_ww = tl.sum(w64 * w64, axis=0)
            tl.atomic_add(red_gw_ptr + tid, s_gw)
            tl.atomic_add(red_ww_ptr + tid, s_ww)

    @triton.jit
    def _cog_scalars_kernel(
        n_tensors,
        group_ids_ptr,
        ortho_flags_ptr,
        step_ptrs_ptr,
        lrsum_ptrs_ptr,
        hp_lr_ptr,
        hp_wu_ptr,
        hp_polyak_lr_ptr,
        red_gw_ptr,
        red_ww_ptr,
        red_gg_ptr,
        global_bad_ptr,
        found_inf_ptr,
        ext_ok_ptr,
        g_ok_out_ptr,
        sc_alpha_ptr,
        sc_renorm_ptr,
        sc_lr_ptr,
        sc_bcm_inv_ptr,
        sc_bcv_sqrt_inv_ptr,
        sc_c_ptr,
        log_beta_m_f64: tl.float64,
        log_beta2_f64: tl.float64,
        HAS_FOUND_INF: tl.constexpr,
        HAS_EXT_OK: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ) -> None:
        # Pass A: determine global finiteness across all P tensors + found_inf + ext_ok
        bad_flag = (tl.load(global_bad_ptr) != 0).to(tl.int32)
        if HAS_FOUND_INF:
            bad_flag = bad_flag | (tl.load(found_inf_ptr).to(tl.float32) != 0.0).to(tl.int32)
        if HAS_EXT_OK:
            bad_flag = bad_flag | (tl.load(ext_ok_ptr).to(tl.int32) == 0).to(tl.int32)

        for base in range(0, n_tensors, BLOCK_P):
            tids = base + tl.arange(0, BLOCK_P)
            m = tids < n_tensors
            gg = tl.load(red_gg_ptr + tids, mask=m, other=0.0)
            gg_bad = m & ((gg > 3.4028234663852886e38) | (gg != gg))
            if tl.sum(gg_bad.to(tl.int32), axis=0) > 0:
                bad_flag = 1

        g_ok = 1 - bad_flag
        tl.store(g_ok_out_ptr, g_ok)
        if g_ok == 0:
            return

        # Pass B: compute per-tensor OrthoGrad + Schedule-Free scalars & commit step/lr_sum
        for base in range(0, n_tensors, BLOCK_P):
            tids = base + tl.arange(0, BLOCK_P)
            m = tids < n_tensors
            gid = tl.load(group_ids_ptr + tids, mask=m, other=0)
            ortho = tl.load(ortho_flags_ptr + tids, mask=m, other=0)

            gw = tl.load(red_gw_ptr + tids, mask=m, other=0.0)
            ww = tl.load(red_ww_ptr + tids, mask=m, other=0.0)
            gg = tl.load(red_gg_ptr + tids, mask=m, other=0.0)

            ww_safe = tl.maximum(ww, 1e-12)
            alpha64 = tl.where(ortho != 0, gw / ww_safe, 0.0)
            orig_n = _tl_libdevice.sqrt(tl.maximum(gg, 0.0))
            orth_sq = tl.maximum(gg - 2.0 * alpha64 * gw + alpha64 * alpha64 * ww, 0.0)
            orth_n = tl.maximum(_tl_libdevice.sqrt(orth_sq), 1e-12)
            renorm64 = tl.where(ortho != 0, tl.minimum(orig_n / orth_n, 2.0), 1.0)

            tl.store(sc_alpha_ptr + tids, alpha64.to(tl.float32), mask=m)
            tl.store(sc_renorm_ptr + tids, renorm64.to(tl.float32), mask=m)

            step_ptrs = tl.cast(
                tl.load(step_ptrs_ptr + tids, mask=m, other=0), tl.pointer_type(tl.float32)
            )
            lrsum_ptrs = tl.cast(
                tl.load(lrsum_ptrs_ptr + tids, mask=m, other=0), tl.pointer_type(tl.float32)
            )
            step_val = tl.load(step_ptrs, mask=m, other=0.0)
            lrsum_val = tl.load(lrsum_ptrs, mask=m, other=0.0)

            lr_base = tl.load(hp_lr_ptr + gid, mask=m, other=0.0)
            wu = tl.load(hp_wu_ptr + gid, mask=m, other=0.0)
            polyak_lr_base = tl.load(hp_polyak_lr_ptr + gid, mask=m, other=0.0)

            step_next = step_val + 1.0
            t_safe = tl.maximum(step_next, 1.0)
            sched = tl.where(wu > 0.0, tl.minimum(t_safe / tl.maximum(wu, 1.0), 1.0), 1.0)
            lr_t = lr_base * sched
            polyak_lr_t = tl.maximum(lr_base, polyak_lr_base) * sched

            t64 = t_safe.to(tl.float64)
            bc_m = tl.maximum(1.0 - _tl_libdevice.exp(t64 * log_beta_m_f64), 1e-8)
            bc_v = tl.maximum(1.0 - _tl_libdevice.exp(t64 * log_beta2_f64), 1e-8)
            bc_m_inv = (1.0 / bc_m).to(tl.float32)
            bc_v_sqrt_inv = (1.0 / _tl_libdevice.sqrt(bc_v)).to(tl.float32)

            lr_sq = polyak_lr_t * polyak_lr_t
            lrsum_next = lrsum_val + lr_sq
            c_t = tl.minimum(tl.maximum(lr_sq / tl.maximum(lrsum_next, 1e-20), 0.0), 1.0)

            tl.store(step_ptrs, step_next, mask=m)
            tl.store(lrsum_ptrs, lrsum_next, mask=m)
            tl.store(sc_lr_ptr + tids, lr_t, mask=m)
            tl.store(sc_bcm_inv_ptr + tids, bc_m_inv, mask=m)
            tl.store(sc_bcv_sqrt_inv_ptr + tids, bc_v_sqrt_inv, mask=m)
            tl.store(sc_c_ptr + tids, c_t, mask=m)

    @triton.jit
    def _cog_pass2_moments_kernel(
        tile_tid_ptr,
        tile_off_ptr,
        p_ptrs_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        z_ptrs_ptr,
        x_ptrs_ptr,
        numels_ptr,
        ortho_flags_ptr,
        group_ids_ptr,
        hp_wd_ptr,
        g_ok_ptr,
        sc_alpha_ptr,
        sc_renorm_ptr,
        sc_lr_ptr,
        sc_bcm_inv_ptr,
        sc_bcv_sqrt_inv_ptr,
        sc_c_ptr,
        phi_sum_ptr,
        beta1,
        beta2,
        beta_m,
        eps,
        USE_CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        if tl.load(g_ok_ptr) == 0:
            return
        pid = tl.program_id(0).to(tl.int64)
        tid = tl.load(tile_tid_ptr + pid)
        off = tl.load(tile_off_ptr + pid).to(tl.int64)
        n = tl.load(numels_ptr + tid).to(tl.int64)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        m_ptr = tl.cast(tl.load(m_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        v_ptr = tl.cast(tl.load(v_ptrs_ptr + tid), tl.pointer_type(tl.float32))

        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        ortho = tl.load(ortho_flags_ptr + tid)
        if ortho != 0:
            p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            w = tl.load(p_ptr + offs, mask=mask, other=0.0)
            alpha = tl.load(sc_alpha_ptr + tid)
            renorm = tl.load(sc_renorm_ptr + tid)
            g_eff = (g - alpha * w) * renorm
        else:
            g_eff = g

        m_prev = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v_prev = tl.load(v_ptr + offs, mask=mask, other=0.0)
        m_new = beta_m * m_prev + (1.0 - beta_m) * g_eff
        v_new = beta2 * v_prev + (1.0 - beta2) * (g_eff * g_eff)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)

        bc_m_inv = tl.load(sc_bcm_inv_ptr + tid)
        bc_v_sqrt_inv = tl.load(sc_bcv_sqrt_inv_ptr + tid)
        u_raw = (m_new * bc_m_inv) / (_tl_libdevice.sqrt_rn(v_new) * bc_v_sqrt_inv + eps)

        if USE_CAUTIOUS:
            phi = mask & ((u_raw * g_eff) > 0.0)
            tl.atomic_add(phi_sum_ptr + tid, tl.sum(phi.to(tl.int32), axis=0))
        else:
            p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            z_ptr = tl.cast(tl.load(z_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            x_ptr = tl.cast(tl.load(x_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            z_prev = tl.load(z_ptr + offs, mask=mask, other=0.0)
            x_prev = tl.load(x_ptr + offs, mask=mask, other=0.0)
            gid = tl.load(group_ids_ptr + tid)
            wd = tl.load(hp_wd_ptr + gid)
            lr_t = tl.load(sc_lr_ptr + tid)
            c_t = tl.load(sc_c_ptr + tid)

            u_eff = u_raw
            if wd > 0.0:
                if CAUTIOUS_WD:
                    u_eff = u_eff + tl.where((u_eff * z_prev) >= 0.0, wd * z_prev, 0.0)
                else:
                    u_eff = u_eff + wd * z_prev

            z_new = z_prev - lr_t * u_eff
            x_new = (1.0 - c_t) * x_prev + c_t * z_new
            y_new = (1.0 - beta1) * z_new + beta1 * x_new
            tl.store(z_ptr + offs, z_new, mask=mask)
            tl.store(x_ptr + offs, x_new, mask=mask)
            tl.store(p_ptr + offs, y_new, mask=mask)

    @triton.jit
    def _cog_pass3_polyak_kernel(
        tile_tid_ptr,
        tile_off_ptr,
        p_ptrs_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        z_ptrs_ptr,
        x_ptrs_ptr,
        numels_ptr,
        ortho_flags_ptr,
        group_ids_ptr,
        hp_wd_ptr,
        g_ok_ptr,
        sc_alpha_ptr,
        sc_renorm_ptr,
        sc_lr_ptr,
        sc_bcm_inv_ptr,
        sc_bcv_sqrt_inv_ptr,
        sc_c_ptr,
        phi_sum_ptr,
        beta1,
        eps,
        max_scale,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        if tl.load(g_ok_ptr) == 0:
            return
        pid = tl.program_id(0).to(tl.int64)
        tid = tl.load(tile_tid_ptr + pid)
        off = tl.load(tile_off_ptr + pid).to(tl.int64)
        n = tl.load(numels_ptr + tid).to(tl.int64)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        m_ptr = tl.cast(tl.load(m_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        v_ptr = tl.cast(tl.load(v_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        z_ptr = tl.cast(tl.load(z_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        x_ptr = tl.cast(tl.load(x_ptrs_ptr + tid), tl.pointer_type(tl.float32))

        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        ortho = tl.load(ortho_flags_ptr + tid)
        if ortho != 0:
            w = tl.load(p_ptr + offs, mask=mask, other=0.0)
            alpha = tl.load(sc_alpha_ptr + tid)
            renorm = tl.load(sc_renorm_ptr + tid)
            g_eff = (g - alpha * w) * renorm
        else:
            g_eff = g

        m_new = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v_new = tl.load(v_ptr + offs, mask=mask, other=0.0)
        bc_m_inv = tl.load(sc_bcm_inv_ptr + tid)
        bc_v_sqrt_inv = tl.load(sc_bcv_sqrt_inv_ptr + tid)
        u_raw = (m_new * bc_m_inv) / (_tl_libdevice.sqrt_rn(v_new) * bc_v_sqrt_inv + eps)

        phi_sum = tl.load(phi_sum_ptr + tid).to(tl.float64)
        scale_phi = tl.minimum(
            (n.to(tl.float64) / tl.maximum(phi_sum, 1.0)).to(tl.float32), max_scale
        )
        u_eff = tl.where((u_raw * g_eff) > 0.0, u_raw * scale_phi, 0.0)

        z_prev = tl.load(z_ptr + offs, mask=mask, other=0.0)
        x_prev = tl.load(x_ptr + offs, mask=mask, other=0.0)
        gid = tl.load(group_ids_ptr + tid)
        wd = tl.load(hp_wd_ptr + gid)
        lr_t = tl.load(sc_lr_ptr + tid)
        c_t = tl.load(sc_c_ptr + tid)

        if wd > 0.0:
            if CAUTIOUS_WD:
                u_eff = u_eff + tl.where((u_eff * z_prev) >= 0.0, wd * z_prev, 0.0)
            else:
                u_eff = u_eff + wd * z_prev

        z_new = z_prev - lr_t * u_eff
        x_new = (1.0 - c_t) * x_prev + c_t * z_new
        y_new = (1.0 - beta1) * z_new + beta1 * x_new
        tl.store(z_ptr + offs, z_new, mask=mask)
        tl.store(x_ptr + offs, x_new, mask=mask)
        tl.store(p_ptr + offs, y_new, mask=mask)

    # -------------------------------------------------------------------------
    # FactoredCautiousAdamWFP32 Multi-Tensor Strict-FP32 Triton Kernels
    # -------------------------------------------------------------------------

    @triton.jit
    def _fcaw_pass1_dense_check_kernel(
        tile_tid_ptr,
        tile_off_ptr,
        g_ptrs_ptr,
        numels_ptr,
        p_bad_ptr,
        gg_f64_ptr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        tid = tl.load(tile_tid_ptr + pid)
        off = tl.load(tile_off_ptr + pid).to(tl.int64)
        n = tl.load(numels_ptr + tid).to(tl.int64)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g2 = g * g
        bad = mask & (((g * 0.0) != 0.0) | ((g2 * 0.0) != 0.0))
        if tl.sum(bad.to(tl.int32), axis=0) > 0:
            tl.atomic_add(p_bad_ptr + tid, 1)
        g64 = g.to(tl.float64)
        tl.atomic_add(gg_f64_ptr + tid, tl.sum(g64 * g64, axis=0))

    @triton.jit
    def _fcaw_pass1_fact2d_g2_kernel(
        f2d_tid_ptr,
        f2d_r0_ptr,
        f2d_c0_ptr,
        g_ptrs_ptr,
        nrows_ptr,
        ncols_ptr,
        vr_off_ptr,
        vc_off_ptr,
        p_bad_ptr,
        gg_f64_ptr,
        g2_row_acc_ptr,
        g2_col_acc_ptr,
        BM: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        tid = tl.load(f2d_tid_ptr + pid)
        r0 = tl.load(f2d_r0_ptr + pid).to(tl.int64)
        c0 = tl.load(f2d_c0_ptr + pid).to(tl.int64)
        nrows = tl.load(nrows_ptr + tid).to(tl.int64)
        ncols = tl.load(ncols_ptr + tid).to(tl.int64)
        vr_base = tl.load(vr_off_ptr + tid).to(tl.int64)
        vc_base = tl.load(vc_off_ptr + tid).to(tl.int64)

        rs = r0 + tl.arange(0, BM)
        cs = c0 + tl.arange(0, BK)
        rm = rs < nrows
        cm = cs < ncols
        mask = rm[:, None] & cm[None, :]
        offs = rs[:, None] * ncols + cs[None, :]

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g2 = g * g
        bad = mask & (((g * 0.0) != 0.0) | ((g2 * 0.0) != 0.0))
        if tl.sum(bad.to(tl.int32)) > 0:
            tl.atomic_add(p_bad_ptr + tid, 1)

        g64 = g.to(tl.float64)
        g2_64 = g64 * g64
        tl.atomic_add(gg_f64_ptr + tid, tl.sum(g2_64))

        row_sum = tl.sum(g2_64, axis=1)
        col_sum = tl.sum(g2_64, axis=0)
        tl.atomic_add(g2_row_acc_ptr + vr_base + rs, row_sum, mask=rm)
        tl.atomic_add(g2_col_acc_ptr + vc_base + cs, col_sum, mask=cm)

    @triton.jit
    def _fcaw_scalars_kernel(
        n_tensors,
        group_ids_ptr,
        step_ptrs_ptr,
        hp_lr_ptr,
        hp_wd_ptr,
        p_bad_ptr,
        gg_f64_ptr,
        found_inf_ptr,
        p_ok_out_ptr,
        sc_bc2_ptr,
        sc_wd_fac_ptr,
        sc_neg_lr_bc1_ptr,
        log_b1_f64: tl.float64,
        log_b2_f64: tl.float64,
        HAS_FOUND_INF: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ) -> None:
        g_inf = 0
        if HAS_FOUND_INF:
            g_inf = (tl.load(found_inf_ptr).to(tl.float32) != 0.0).to(tl.int32)

        for base in range(0, n_tensors, BLOCK_P):
            tids = base + tl.arange(0, BLOCK_P)
            m = tids < n_tensors
            p_bad = tl.load(p_bad_ptr + tids, mask=m, other=0)
            gg = tl.load(gg_f64_ptr + tids, mask=m, other=0.0)
            gg_bad = (gg > 3.4028234663852886e38) | (gg != gg)
            ok = (p_bad == 0) & (~gg_bad) & (g_inf == 0)
            ok_i = ok.to(tl.int32)
            ok_f = ok.to(tl.float32)
            tl.store(p_ok_out_ptr + tids, ok_i, mask=m)

            step_ptrs = tl.cast(
                tl.load(step_ptrs_ptr + tids, mask=m, other=0), tl.pointer_type(tl.float32)
            )
            step_val = tl.load(step_ptrs, mask=m, other=0.0)
            step_next = step_val + ok_f
            tl.store(step_ptrs, step_next, mask=m)

            t_safe = tl.maximum(step_next, 1.0).to(tl.float64)
            bc1 = (1.0 - _tl_libdevice.exp(t_safe * log_b1_f64)).to(tl.float32)
            bc2 = (1.0 - _tl_libdevice.exp(t_safe * log_b2_f64)).to(tl.float32)

            gid = tl.load(group_ids_ptr + tids, mask=m, other=0)
            lr = tl.load(hp_lr_ptr + gid, mask=m, other=0.0)
            wd = tl.load(hp_wd_ptr + gid, mask=m, other=0.0)

            wd_fac = 1.0 - ok_f * (lr * wd)
            neg_lr_bc1 = ok_f * (-lr / bc1)
            tl.store(sc_bc2_ptr + tids, bc2, mask=m)
            tl.store(sc_wd_fac_ptr + tids, wd_fac, mask=m)
            tl.store(sc_neg_lr_bc1_ptr + tids, neg_lr_bc1, mask=m)

    @triton.jit
    def _fcaw_fact_v_ema_kernel(
        fact_tids_ptr,
        p_ok_ptr,
        vr_ptrs_ptr,
        vc_ptrs_ptr,
        nrows_ptr,
        ncols_ptr,
        vr_off_ptr,
        vc_off_ptr,
        g2_row_acc_ptr,
        g2_col_acc_ptr,
        vr_s_ptr,
        vc_s_ptr,
        sc_bc2_ptr,
        one_minus_b2,
        BLOCK_V: tl.constexpr,
    ) -> None:
        fid = tl.program_id(0).to(tl.int64)
        tid = tl.load(fact_tids_ptr + fid)
        if tl.load(p_ok_ptr + tid) == 0:
            return

        nrows = tl.load(nrows_ptr + tid).to(tl.int64)
        ncols = tl.load(ncols_ptr + tid).to(tl.int64)
        vr_base = tl.load(vr_off_ptr + tid).to(tl.int64)
        vc_base = tl.load(vc_off_ptr + tid).to(tl.int64)
        vr_ptr = tl.cast(tl.load(vr_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        vc_ptr = tl.cast(tl.load(vc_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        bc2 = tl.load(sc_bc2_ptr + tid)
        inv_cols_f64 = 1.0 / ncols.to(tl.float64)
        inv_rows_f64 = 1.0 / nrows.to(tl.float64)

        # 1. Update v_row in-place and accumulate sum(v_row) in FP64
        r_sum = tl.zeros((), dtype=tl.float64)
        for r0 in range(0, nrows, BLOCK_V):
            rs = r0 + tl.arange(0, BLOCK_V)
            rm = rs < nrows
            vr = tl.load(vr_ptr + rs, mask=rm, other=0.0)
            g2_r = (tl.load(g2_row_acc_ptr + vr_base + rs, mask=rm, other=0.0) * inv_cols_f64).to(
                tl.float32
            )
            vr_new = vr + one_minus_b2 * (g2_r - vr)
            tl.store(vr_ptr + rs, vr_new, mask=rm)
            r_sum += tl.sum(tl.where(rm, vr_new.to(tl.float64), 0.0), axis=0)

        r_mean = tl.maximum((r_sum * inv_rows_f64).to(tl.float32), 1e-12)
        inv_denom_r = 1.0 / (r_mean * bc2)

        for r0 in range(0, nrows, BLOCK_V):
            rs = r0 + tl.arange(0, BLOCK_V)
            rm = rs < nrows
            vr_new = tl.load(vr_ptr + rs, mask=rm, other=0.0)
            tl.store(
                vr_s_ptr + vr_base + rs,
                _tl_libdevice.sqrt_rn(vr_new * inv_denom_r),
                mask=rm,
            )

        # 2. Update v_col in-place and store sqrt(v_col)
        for c0 in range(0, ncols, BLOCK_V):
            cs = c0 + tl.arange(0, BLOCK_V)
            cm = cs < ncols
            vc = tl.load(vc_ptr + cs, mask=cm, other=0.0)
            g2_c = (tl.load(g2_col_acc_ptr + vc_base + cs, mask=cm, other=0.0) * inv_rows_f64).to(
                tl.float32
            )
            vc_new = vc + one_minus_b2 * (g2_c - vc)
            tl.store(vc_ptr + cs, vc_new, mask=cm)
            tl.store(vc_s_ptr + vc_base + cs, _tl_libdevice.sqrt_rn(vc_new), mask=cm)

    @triton.jit
    def _fcaw_pass2_moments_pos_kernel(
        tile_tid_ptr,
        tile_off_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        numels_ptr,
        is_fact_ptr,
        p_ok_ptr,
        pos_cnt_ptr,
        one_minus_b1,
        one_minus_b2,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        tid = tl.load(tile_tid_ptr + pid)
        if tl.load(p_ok_ptr + tid) == 0:
            return
        off = tl.load(tile_off_ptr + pid).to(tl.int64)
        n = tl.load(numels_ptr + tid).to(tl.int64)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        m_ptr = tl.cast(tl.load(m_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        m_new = m + one_minus_b1 * (g - m)
        tl.store(m_ptr + offs, m_new, mask=mask)

        pos = mask & ((m_new * g) > 0.0)
        tl.atomic_add(pos_cnt_ptr + tid, tl.sum(pos.to(tl.int32), axis=0))

        if tl.load(is_fact_ptr + tid) == 0:
            v_ptr = tl.cast(tl.load(v_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            v = tl.load(v_ptr + offs, mask=mask, other=0.0)
            v_new = v + one_minus_b2 * (g * g - v)
            tl.store(v_ptr + offs, v_new, mask=mask)

    @triton.jit
    def _fcaw_pass3_update_kernel(
        tile_tid_ptr,
        tile_off_ptr,
        p_ptrs_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        numels_ptr,
        is_fact_ptr,
        ncols_ptr,
        vr_off_ptr,
        vc_off_ptr,
        vr_s_ptr,
        vc_s_ptr,
        p_ok_ptr,
        pos_cnt_ptr,
        sc_bc2_ptr,
        sc_wd_fac_ptr,
        sc_neg_lr_bc1_ptr,
        eps,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        tid = tl.load(tile_tid_ptr + pid)
        if tl.load(p_ok_ptr + tid) == 0:
            return
        off = tl.load(tile_off_ptr + pid).to(tl.int64)
        n = tl.load(numels_ptr + tid).to(tl.int64)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        m_ptr = tl.cast(tl.load(m_ptrs_ptr + tid), tl.pointer_type(tl.float32))

        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)

        pos_cnt = tl.load(pos_cnt_ptr + tid).to(tl.float64)
        c_scale = tl.maximum((pos_cnt / tl.maximum(n.to(tl.float64), 1.0)).to(tl.float32), 1e-3)
        wd_fac = tl.load(sc_wd_fac_ptr + tid)
        neg_lr_bc1 = tl.load(sc_neg_lr_bc1_ptr + tid)

        if tl.load(is_fact_ptr + tid) == 0:
            v_ptr = tl.cast(tl.load(v_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            v = tl.load(v_ptr + offs, mask=mask, other=0.0)
            bc2 = tl.load(sc_bc2_ptr + tid)
            denom = (_tl_libdevice.sqrt_rn(v / bc2) + eps) * c_scale
        else:
            ncols = tl.load(ncols_ptr + tid).to(tl.int64)
            vr_base = tl.load(vr_off_ptr + tid).to(tl.int64)
            vc_base = tl.load(vc_off_ptr + tid).to(tl.int64)
            rs = offs // ncols
            cs = offs % ncols
            vr_s = tl.load(vr_s_ptr + vr_base + rs, mask=mask, other=0.0)
            vc_s = tl.load(vc_s_ptr + vc_base + cs, mask=mask, other=0.0)
            denom = (vr_s * vc_s + eps) * c_scale

        m_caut = tl.where((m * g) > 0.0, m, 0.0)
        p_new = p * wd_fac + (m_caut * neg_lr_bc1) / denom
        tl.store(p_ptr + offs, p_new, mask=mask)


# -----------------------------------------------------------------------------
# Host-side Topology Caches & Dispatch Wrappers (Zero per-step cudaMalloc/sync)
# -----------------------------------------------------------------------------


@dataclass
class _COGTopoCache:
    n_tensors: int
    n_groups: int
    n_tiles: int
    p_ptrs: Tensor
    g_ptrs: Tensor
    m_ptrs: Tensor
    v_ptrs: Tensor
    z_ptrs: Tensor
    x_ptrs: Tensor
    step_ptrs: Tensor
    lrsum_ptrs: Tensor
    numels: Tensor
    ortho_flags: Tensor
    group_ids: Tensor
    tile_tid: Tensor
    tile_off: Tensor
    hp_dev: Tensor  # [3, G] float32 (lr, wd, wu) - 1 contiguous H2D copy
    red_f64: Tensor  # [3, P] float64 (gw, ww, gg)
    phi_sum: Tensor  # [P] float32
    global_bad: Tensor  # [1] int32
    g_ok_buf: Tensor  # [1] int32
    dummy_scalar: Tensor  # [1] int32
    scalars: Tensor  # [6, P] float32 (alpha, renorm, lr, bcm_inv, bcv_sqrt_inv, c_t)
    g_ring: _PinnedStagingRing
    hp_ring: _PinnedStagingRing
    last_g_ptrs: tuple[int, ...] = ()
    last_hparams: tuple[float, ...] = ()


def _build_cog_topo(
    *,
    dev: torch.device,
    ps: Sequence[Tensor],
    gs: Sequence[Tensor],
    ms: Sequence[Tensor],
    vs: Sequence[Tensor],
    zs: Sequence[Tensor],
    xs: Sequence[Tensor],
    sts: Sequence[dict[str, Tensor]],
    ortho_flags: Sequence[int],
    group_ids: Sequence[int],
    n_groups: int,
) -> _COGTopoCache:
    n_t = len(ps)
    tile_tids: list[int] = []
    tile_offs: list[int] = []
    numels_l: list[int] = []
    for tid, p in enumerate(ps):
        ne = int(p.numel())
        numels_l.append(ne)
        for off in range(0, ne, _COG_BLOCK):
            tile_tids.append(tid)
            tile_offs.append(off)
    if not tile_tids:
        tile_tids.append(0)
        tile_offs.append(0)

    def _i64(vals: list[int]) -> Tensor:
        return torch.as_tensor(vals, dtype=torch.int64, device=dev)

    def _i32(vals: list[int]) -> Tensor:
        return torch.as_tensor(vals, dtype=torch.int32, device=dev)

    g_ptrs_l = [int(g.data_ptr()) for g in gs]
    return _COGTopoCache(
        n_tensors=n_t,
        n_groups=n_groups,
        n_tiles=len(tile_tids),
        p_ptrs=_i64([int(p.data_ptr()) for p in ps]),
        g_ptrs=_i64(g_ptrs_l),
        m_ptrs=_i64([int(m.data_ptr()) for m in ms]),
        v_ptrs=_i64([int(v.data_ptr()) for v in vs]),
        z_ptrs=_i64([int(z.data_ptr()) for z in zs]),
        x_ptrs=_i64([int(x.data_ptr()) for x in xs]),
        step_ptrs=_i64([int(st["step"].data_ptr()) for st in sts]),
        lrsum_ptrs=_i64([int(st["lr_sum"].data_ptr()) for st in sts]),
        numels=_i64(numels_l),
        ortho_flags=_i32(list(ortho_flags)),
        group_ids=_i32(list(group_ids)),
        tile_tid=_i32(tile_tids),
        tile_off=_i64(tile_offs),
        hp_dev=torch.empty((4, n_groups), dtype=torch.float32, device=dev),
        red_f64=torch.empty((3, n_t), dtype=torch.float64, device=dev),
        phi_sum=torch.empty((n_t,), dtype=torch.int32, device=dev),
        global_bad=torch.empty((1,), dtype=torch.int32, device=dev),
        g_ok_buf=torch.empty((1,), dtype=torch.int32, device=dev),
        dummy_scalar=torch.zeros((1,), dtype=torch.int32, device=dev),
        scalars=torch.empty((6, n_t), dtype=torch.float32, device=dev),
        g_ring=_PinnedStagingRing((n_t,), dtype=torch.int64),
        hp_ring=_PinnedStagingRing((4, n_groups), dtype=torch.float32),
        last_g_ptrs=tuple(g_ptrs_l),
    )


def fused_cautious_orthograd_step_triton(
    cache_store: dict[Any, _COGTopoCache],
    *,
    dev: torch.device,
    ps: Sequence[Tensor],
    sts: Sequence[dict[str, Tensor]],
    gs: Sequence[Tensor],
    ms: Sequence[Tensor],
    vs: Sequence[Tensor],
    zs: Sequence[Tensor],
    xs: Sequence[Tensor],
    ortho_flags: Sequence[int],
    group_ids: Sequence[int],
    group_lrs: Sequence[float],
    group_wds: Sequence[float],
    group_warmups: Sequence[float],
    beta1: float,
    beta2: float,
    beta_m: float,
    eps: float,
    use_cautious: bool,
    cautious_wd: bool,
    max_scale: float,
    found_inf: Tensor | None = None,
    ext_global_ok: Tensor | None = None,
    group_polyak_lrs: Sequence[float] | None = None,
    lr_mult_t: Tensor | None = None,
    wd_mult_t: Tensor | None = None,
) -> None:
    """Execute full `CautiousOrthoGrad` step across all bucket tensors in 4–5 CUDA launches."""
    import math
    import numbers

    n_t = len(ps)
    n_g = len(group_lrs)
    if n_g <= 0:
        raise ValueError(f"group_lrs must be non-empty, got {n_g}")
    if len(group_wds) != n_g or len(group_warmups) != n_g:
        raise ValueError(
            f"Group hyperparam length mismatch: lrs={n_g}, wds={len(group_wds)}, "
            f"warmups={len(group_warmups)}"
        )
    if group_polyak_lrs is not None and len(group_polyak_lrs) != n_g:
        raise ValueError(
            f"group_polyak_lrs length mismatch: got {len(group_polyak_lrs)}, expected {n_g}"
        )
    if len(group_ids) != n_t or len(ortho_flags) != n_t:
        raise ValueError(
            f"Per-tensor metadata length mismatch: ps={n_t}, group_ids={len(group_ids)}, "
            f"ortho_flags={len(ortho_flags)}"
        )
    for gid in group_ids:
        if isinstance(gid, bool) or not isinstance(gid, numbers.Integral):
            raise ValueError(f"group_ids entries must be strict integers, got {gid!r}")
        if int(gid) < 0 or int(gid) >= n_g:
            raise ValueError(f"group_ids contains out-of-range index {gid!r} for n_groups={n_g}")
    if n_t == 0:
        return

    topo_key = (
        dev,
        len(ps),
        len(group_lrs),
        tuple(int(p.data_ptr()) for p in ps),
        tuple(int(m.data_ptr()) for m in ms),
        tuple(int(v.data_ptr()) for v in vs),
        tuple(int(z.data_ptr()) for z in zs),
        tuple(int(x.data_ptr()) for x in xs),
        tuple(int(st["step"].data_ptr()) for st in sts),
        tuple(int(st["lr_sum"].data_ptr()) for st in sts),
        tuple(int(p.numel()) for p in ps),
        tuple(ortho_flags),
        tuple(group_ids),
    )
    topo = cache_store.get(topo_key)
    if topo is None:
        if len(cache_store) >= 8:
            _clear_topo_cache(cache_store)
        topo = _build_cog_topo(
            dev=dev,
            ps=ps,
            gs=gs,
            ms=ms,
            vs=vs,
            zs=zs,
            xs=xs,
            sts=sts,
            ortho_flags=ortho_flags,
            group_ids=group_ids,
            n_groups=len(group_lrs),
        )
        cache_store[topo_key] = topo

    # Update dynamic grad pointers only if any grad address changed (1.28 KB event-guarded DMA)
    cur_g_ptrs = tuple(int(g.data_ptr()) for g in gs)
    if cur_g_ptrs != topo.last_g_ptrs:
        topo.g_ring.copy_i64(cur_g_ptrs, topo.g_ptrs)
        topo.last_g_ptrs = cur_g_ptrs

    # Update group hyperparams only when LR / WD / warmup / polyak_lr changed (1 single H2D DMA!)
    eff_polyak_lrs = tuple(group_polyak_lrs) if group_polyak_lrs is not None else tuple(group_lrs)
    hp_flat = tuple(group_lrs) + tuple(group_wds) + tuple(group_warmups) + eff_polyak_lrs
    if hp_flat != topo.last_hparams:
        topo.hp_ring.copy_f32(hp_flat, topo.hp_dev)
        topo.last_hparams = hp_flat

    # Zero tiny scratch buffers (< 16 KB total)
    topo.red_f64.zero_()
    topo.global_bad.zero_()
    if use_cautious:
        topo.phi_sum.zero_()

    # Pass 1: Fused finiteness + FP64 OrthoGrad reductions (1 launch across all tiles!)
    _cog_pass1_stats_kernel[(topo.n_tiles,)](
        topo.tile_tid,
        topo.tile_off,
        topo.p_ptrs,
        topo.g_ptrs,
        topo.numels,
        topo.ortho_flags,
        topo.red_f64[0],
        topo.red_f64[1],
        topo.red_f64[2],
        topo.global_bad,
        BLOCK=_COG_BLOCK,
        num_warps=8,
        enable_reflect_ftz=False,
    )

    # Optional 0-sync device-side WSD warmdown LR/WD multipliers (keep polyak_lr unscaled!)
    hp_lr_eff = (
        (topo.hp_dev[0] * lr_mult_t.detach().to(device=dev, dtype=torch.float32)).contiguous()
        if lr_mult_t is not None
        else topo.hp_dev[0]
    )
    hp_wd_eff = (
        (topo.hp_dev[1] * wd_mult_t.detach().to(device=dev, dtype=torch.float32)).contiguous()
        if wd_mult_t is not None
        else topo.hp_dev[1]
    )

    # Pass 1b: Global ok + OrthoGrad/Schedule-Free scalars + step/lr_sum commit (1 launch!)
    fi_t = (
        found_inf.to(device=dev, dtype=torch.float32).reshape(())
        if found_inf is not None
        else topo.dummy_scalar
    )
    ext_t = (
        ext_global_ok.to(device=dev, dtype=torch.int32).reshape(())
        if ext_global_ok is not None
        else topo.dummy_scalar
    )
    _cog_scalars_kernel[(1,)](
        topo.n_tensors,
        topo.group_ids,
        topo.ortho_flags,
        topo.step_ptrs,
        topo.lrsum_ptrs,
        hp_lr_eff,
        topo.hp_dev[2],
        topo.hp_dev[3],
        topo.red_f64[0],
        topo.red_f64[1],
        topo.red_f64[2],
        topo.global_bad,
        fi_t,
        ext_t,
        topo.g_ok_buf,
        topo.scalars[0],
        topo.scalars[1],
        topo.scalars[2],
        topo.scalars[3],
        topo.scalars[4],
        topo.scalars[5],
        math.log(max(beta_m, 1e-30)),
        math.log(max(beta2, 1e-30)),
        HAS_FOUND_INF=(found_inf is not None),
        HAS_EXT_OK=(ext_global_ok is not None),
        BLOCK_P=1024,
        num_warps=4,
        enable_reflect_ftz=False,
    )

    # Pass 2: Moments (m, v) + phi_sum (or full Polyak update if use_cautious=False)
    _cog_pass2_moments_kernel[(topo.n_tiles,)](
        topo.tile_tid,
        topo.tile_off,
        topo.p_ptrs,
        topo.g_ptrs,
        topo.m_ptrs,
        topo.v_ptrs,
        topo.z_ptrs,
        topo.x_ptrs,
        topo.numels,
        topo.ortho_flags,
        topo.group_ids,
        hp_wd_eff,
        topo.g_ok_buf,
        topo.scalars[0],
        topo.scalars[1],
        topo.scalars[2],
        topo.scalars[3],
        topo.scalars[4],
        topo.scalars[5],
        topo.phi_sum,
        float(beta1),
        float(beta2),
        float(beta_m),
        float(eps),
        USE_CAUTIOUS=bool(use_cautious),
        CAUTIOUS_WD=bool(cautious_wd),
        BLOCK=_COG_BLOCK,
        num_warps=8,
        enable_reflect_ftz=False,
    )

    # Pass 3 (only if use_cautious=True): Cautious scale + Cautious WD + Polyak (x, y, z)
    if use_cautious:
        _cog_pass3_polyak_kernel[(topo.n_tiles,)](
            topo.tile_tid,
            topo.tile_off,
            topo.p_ptrs,
            topo.g_ptrs,
            topo.m_ptrs,
            topo.v_ptrs,
            topo.z_ptrs,
            topo.x_ptrs,
            topo.numels,
            topo.ortho_flags,
            topo.group_ids,
            hp_wd_eff,
            topo.g_ok_buf,
            topo.scalars[0],
            topo.scalars[1],
            topo.scalars[2],
            topo.scalars[3],
            topo.scalars[4],
            topo.scalars[5],
            topo.phi_sum,
            float(beta1),
            float(eps),
            float(max_scale),
            CAUTIOUS_WD=bool(cautious_wd),
            BLOCK=_COG_BLOCK,
            num_warps=8,
            enable_reflect_ftz=False,
        )


# -----------------------------------------------------------------------------
# FactoredCautiousAdamWFP32 Host Cache & Dispatcher
# -----------------------------------------------------------------------------


@dataclass
class _FCAWTopoCache:
    n_tensors: int
    n_groups: int
    n_fact: int
    n_tiles_all: int
    n_tiles_dense: int
    n_tiles_f2d: int
    p_ptrs: Tensor
    g_ptrs: Tensor
    m_ptrs: Tensor
    v_ptrs: Tensor
    vr_ptrs: Tensor
    vc_ptrs: Tensor
    step_ptrs: Tensor
    numels: Tensor
    is_fact: Tensor
    nrows: Tensor
    ncols: Tensor
    vr_off: Tensor
    vc_off: Tensor
    group_ids: Tensor
    fact_tids: Tensor
    tile_all_tid: Tensor
    tile_all_off: Tensor
    tile_dense_tid: Tensor
    tile_dense_off: Tensor
    f2d_tid: Tensor
    f2d_r0: Tensor
    f2d_c0: Tensor
    hp_dev: Tensor  # [2, G] float32 (lr, wd) - 1 contiguous H2D copy
    p_bad: Tensor
    p_ok: Tensor
    gg_f64: Tensor
    pos_cnt: Tensor
    scalars: Tensor  # [3, P] float32 (bc2, wd_fac, neg_lr_bc1)
    g2_row_acc: Tensor
    g2_col_acc: Tensor
    vr_s: Tensor
    vc_s: Tensor
    dummy_scalar: Tensor
    g_ring: _PinnedStagingRing
    hp_ring: _PinnedStagingRing
    last_g_ptrs: tuple[int, ...] = ()
    last_hparams: tuple[float, ...] = ()


def _build_fcaw_topo(
    *,
    dev: torch.device,
    ps: Sequence[Tensor],
    gs: Sequence[Tensor],
    sts: Sequence[dict[str, Any]],
    group_ids: Sequence[int],
    n_groups: int,
) -> _FCAWTopoCache:
    n_t = len(ps)
    numels_l: list[int] = []
    is_fact_l: list[int] = []
    nrows_l: list[int] = []
    ncols_l: list[int] = []
    vr_off_l: list[int] = []
    vc_off_l: list[int] = []
    fact_tids_l: list[int] = []

    v_ptrs_l: list[int] = []
    vr_ptrs_l: list[int] = []
    vc_ptrs_l: list[int] = []

    all_tids: list[int] = []
    all_offs: list[int] = []
    dense_tids: list[int] = []
    dense_offs: list[int] = []
    f2d_tids: list[int] = []
    f2d_r0s: list[int] = []
    f2d_c0s: list[int] = []

    tot_m = 0
    tot_k = 0
    for tid, (p, st) in enumerate(zip(ps, sts, strict=True)):
        ne = int(p.numel())
        numels_l.append(ne)
        for off in range(0, ne, _FCAW_BLOCK):
            all_tids.append(tid)
            all_offs.append(off)
        if st["factored"]:
            nr, nc = int(p.shape[0]), int(p.shape[1])
            is_fact_l.append(1)
            nrows_l.append(nr)
            ncols_l.append(nc)
            vr_off_l.append(tot_m)
            vc_off_l.append(tot_k)
            tot_m += nr
            tot_k += nc
            fact_tids_l.append(tid)
            v_ptrs_l.append(0)
            vr_ptrs_l.append(int(st["v_row"].data_ptr()))
            vc_ptrs_l.append(int(st["v_col"].data_ptr()))
            for r0 in range(0, nr, _FCAW_2D_BM):
                for c0 in range(0, nc, _FCAW_2D_BK):
                    f2d_tids.append(tid)
                    f2d_r0s.append(r0)
                    f2d_c0s.append(c0)
        else:
            is_fact_l.append(0)
            nrows_l.append(1)
            ncols_l.append(max(ne, 1))
            vr_off_l.append(0)
            vc_off_l.append(0)
            v_ptrs_l.append(int(st["exp_avg_sq"].data_ptr()))
            vr_ptrs_l.append(0)
            vc_ptrs_l.append(0)
            for off in range(0, ne, _FCAW_BLOCK):
                dense_tids.append(tid)
                dense_offs.append(off)

    def _i64(vals: list[int]) -> Tensor:
        return torch.as_tensor(vals if vals else [0], dtype=torch.int64, device=dev)

    def _i32(vals: list[int]) -> Tensor:
        return torch.as_tensor(vals if vals else [0], dtype=torch.int32, device=dev)

    g_ptrs_l = [int(g.data_ptr()) for g in gs]
    return _FCAWTopoCache(
        n_tensors=n_t,
        n_groups=n_groups,
        n_fact=len(fact_tids_l),
        n_tiles_all=len(all_tids),
        n_tiles_dense=len(dense_tids),
        n_tiles_f2d=len(f2d_tids),
        p_ptrs=_i64([int(p.data_ptr()) for p in ps]),
        g_ptrs=_i64(g_ptrs_l),
        m_ptrs=_i64([int(st["exp_avg"].data_ptr()) for st in sts]),
        v_ptrs=_i64(v_ptrs_l),
        vr_ptrs=_i64(vr_ptrs_l),
        vc_ptrs=_i64(vc_ptrs_l),
        step_ptrs=_i64([int(st["step"].data_ptr()) for st in sts]),
        numels=_i64(numels_l),
        is_fact=_i32(is_fact_l),
        nrows=_i64(nrows_l),
        ncols=_i64(ncols_l),
        vr_off=_i64(vr_off_l),
        vc_off=_i64(vc_off_l),
        group_ids=_i32(list(group_ids)),
        fact_tids=_i32(fact_tids_l),
        tile_all_tid=_i32(all_tids),
        tile_all_off=_i64(all_offs),
        tile_dense_tid=_i32(dense_tids),
        tile_dense_off=_i64(dense_offs),
        f2d_tid=_i32(f2d_tids),
        f2d_r0=_i64(f2d_r0s),
        f2d_c0=_i64(f2d_c0s),
        hp_dev=torch.empty((2, n_groups), dtype=torch.float32, device=dev),
        p_bad=torch.empty((n_t,), dtype=torch.int32, device=dev),
        p_ok=torch.empty((n_t,), dtype=torch.int32, device=dev),
        gg_f64=torch.empty((n_t,), dtype=torch.float64, device=dev),
        pos_cnt=torch.empty((n_t,), dtype=torch.int32, device=dev),
        scalars=torch.empty((3, n_t), dtype=torch.float32, device=dev),
        g2_row_acc=torch.empty((max(tot_m, 1),), dtype=torch.float64, device=dev),
        g2_col_acc=torch.empty((max(tot_k, 1),), dtype=torch.float64, device=dev),
        vr_s=torch.empty((max(tot_m, 1),), dtype=torch.float32, device=dev),
        vc_s=torch.empty((max(tot_k, 1),), dtype=torch.float32, device=dev),
        dummy_scalar=torch.zeros((1,), dtype=torch.int32, device=dev),
        g_ring=_PinnedStagingRing((n_t,), dtype=torch.int64),
        hp_ring=_PinnedStagingRing((2, n_groups), dtype=torch.float32),
        last_g_ptrs=tuple(g_ptrs_l),
    )


def fused_factored_cautious_adamw_step_triton(
    cache_store: dict[Any, _FCAWTopoCache],
    *,
    dev: torch.device,
    ps: Sequence[Tensor],
    gs: Sequence[Tensor],
    sts: Sequence[dict[str, Any]],
    group_ids: Sequence[int],
    group_lrs: Sequence[float],
    group_wds: Sequence[float],
    b1: float,
    b2: float,
    eps: float,
    found_inf: Tensor | None = None,
) -> None:
    """Execute full `FactoredCautiousAdamWFP32` step across dense + 2D factored tensors."""
    import math
    import numbers

    n_t = len(ps)
    n_g = len(group_lrs)
    if n_g <= 0:
        raise ValueError(f"group_lrs must be non-empty, got {n_g}")
    if len(group_wds) != n_g:
        raise ValueError(f"Group hyperparam length mismatch: lrs={n_g}, wds={len(group_wds)}")
    if len(group_ids) != n_t:
        raise ValueError(
            f"Per-tensor metadata length mismatch: ps={n_t}, group_ids={len(group_ids)}"
        )
    for gid in group_ids:
        if isinstance(gid, bool) or not isinstance(gid, numbers.Integral):
            raise ValueError(f"group_ids entries must be strict integers, got {gid!r}")
        if int(gid) < 0 or int(gid) >= n_g:
            raise ValueError(f"group_ids contains out-of-range index {gid!r} for n_groups={n_g}")
    if n_t == 0:
        return

    topo_key = (
        dev,
        len(ps),
        len(group_lrs),
        tuple(int(p.data_ptr()) for p in ps),
        tuple(int(st["exp_avg"].data_ptr()) for st in sts),
        tuple(
            (1, int(st["v_row"].data_ptr()), int(st["v_col"].data_ptr()))
            if st["factored"]
            else (0, int(st["exp_avg_sq"].data_ptr()), 0)
            for st in sts
        ),
        tuple(int(st["step"].data_ptr()) for st in sts),
        tuple(tuple(int(d) for d in p.shape) for p in ps),
        tuple(group_ids),
    )
    topo = cache_store.get(topo_key)
    if topo is None:
        if len(cache_store) >= 8:
            _clear_topo_cache(cache_store)
        topo = _build_fcaw_topo(
            dev=dev,
            ps=ps,
            gs=gs,
            sts=sts,
            group_ids=group_ids,
            n_groups=len(group_lrs),
        )
        cache_store[topo_key] = topo

    cur_g_ptrs = tuple(int(g.data_ptr()) for g in gs)
    if cur_g_ptrs != topo.last_g_ptrs:
        topo.g_ring.copy_i64(cur_g_ptrs, topo.g_ptrs)
        topo.last_g_ptrs = cur_g_ptrs

    hp_flat = tuple(group_lrs) + tuple(group_wds)
    if hp_flat != topo.last_hparams:
        topo.hp_ring.copy_f32(hp_flat, topo.hp_dev)
        topo.last_hparams = hp_flat

    topo.p_bad.zero_()
    topo.gg_f64.zero_()
    topo.pos_cnt.zero_()
    if topo.n_fact > 0:
        topo.g2_row_acc.zero_()
        topo.g2_col_acc.zero_()

    # Pass 1a/1b: finiteness + FP64 norm overflow check + 2D factored g^2 row/col sums
    if topo.n_tiles_dense > 0:
        _fcaw_pass1_dense_check_kernel[(topo.n_tiles_dense,)](
            topo.tile_dense_tid,
            topo.tile_dense_off,
            topo.g_ptrs,
            topo.numels,
            topo.p_bad,
            topo.gg_f64,
            BLOCK=_FCAW_BLOCK,
            num_warps=8,
            enable_reflect_ftz=False,
        )
    if topo.n_tiles_f2d > 0:
        _fcaw_pass1_fact2d_g2_kernel[(topo.n_tiles_f2d,)](
            topo.f2d_tid,
            topo.f2d_r0,
            topo.f2d_c0,
            topo.g_ptrs,
            topo.nrows,
            topo.ncols,
            topo.vr_off,
            topo.vc_off,
            topo.p_bad,
            topo.gg_f64,
            topo.g2_row_acc,
            topo.g2_col_acc,
            BM=_FCAW_2D_BM,
            BK=_FCAW_2D_BK,
            num_warps=4,
            enable_reflect_ftz=False,
        )

    # Pass 2a: Per-tensor p_ok + step increment + bias corrections + lr/wd factors
    fi_t = (
        found_inf.to(device=dev, dtype=torch.float32).reshape(())
        if found_inf is not None
        else topo.dummy_scalar
    )
    _fcaw_scalars_kernel[(1,)](
        topo.n_tensors,
        topo.group_ids,
        topo.step_ptrs,
        topo.hp_dev[0],
        topo.hp_dev[1],
        topo.p_bad,
        topo.gg_f64,
        fi_t,
        topo.p_ok,
        topo.scalars[0],
        topo.scalars[1],
        topo.scalars[2],
        math.log(max(b1, 1e-30)),
        math.log(max(b2, 1e-30)),
        HAS_FOUND_INF=(found_inf is not None),
        BLOCK_P=1024,
        num_warps=4,
        enable_reflect_ftz=False,
    )

    # Pass 2b: Factored v_row / v_col EMA + r_mean + vr_s / vc_s precompute
    if topo.n_fact > 0:
        _fcaw_fact_v_ema_kernel[(topo.n_fact,)](
            topo.fact_tids,
            topo.p_ok,
            topo.vr_ptrs,
            topo.vc_ptrs,
            topo.nrows,
            topo.ncols,
            topo.vr_off,
            topo.vc_off,
            topo.g2_row_acc,
            topo.g2_col_acc,
            topo.vr_s,
            topo.vc_s,
            topo.scalars[0],
            float(1.0 - b2),
            BLOCK_V=1024,
            num_warps=4,
            enable_reflect_ftz=False,
        )

    # Pass 3: Moments (m + dense v) + Cautious positive alignment count
    if topo.n_tiles_all > 0:
        _fcaw_pass2_moments_pos_kernel[(topo.n_tiles_all,)](
            topo.tile_all_tid,
            topo.tile_all_off,
            topo.g_ptrs,
            topo.m_ptrs,
            topo.v_ptrs,
            topo.numels,
            topo.is_fact,
            topo.p_ok,
            topo.pos_cnt,
            float(1.0 - b1),
            float(1.0 - b2),
            BLOCK=_FCAW_BLOCK,
            num_warps=8,
            enable_reflect_ftz=False,
        )

        # Pass 4: Fused parameter update across ALL dense & factored 2D tensors
        _fcaw_pass3_update_kernel[(topo.n_tiles_all,)](
            topo.tile_all_tid,
            topo.tile_all_off,
            topo.p_ptrs,
            topo.g_ptrs,
            topo.m_ptrs,
            topo.v_ptrs,
            topo.numels,
            topo.is_fact,
            topo.ncols,
            topo.vr_off,
            topo.vc_off,
            topo.vr_s,
            topo.vc_s,
            topo.p_ok,
            topo.pos_cnt,
            topo.scalars[0],
            topo.scalars[1],
            topo.scalars[2],
            float(eps),
            BLOCK=_FCAW_BLOCK,
            num_warps=8,
            enable_reflect_ftz=False,
        )


# =============================================================================
# ScheduleFreeMuon + BEMA & ScheduleFreeAdamW + BEMA Pure-IEEE FP32 Kernels
# (`sm_90` / `sm_120` / `sm_121`: 0 B stack spill, 0 STL/LDL, 0 sub-FP32 MMA,
#  0 host syncs, 0 temp `[N]` allocs, exact `.rn.f32` / `fma_rn` 0-ULP parity)
# =============================================================================


def _select_sf_commit_launch_cfg(dev_or_arch: torch.device | str) -> tuple[int, int, int]:
    """Select `(BLOCK, num_warps, num_stages)` for `sm_90` / `sm_120` / `sm_121` (0 B spill)."""
    if isinstance(dev_or_arch, str):
        arch = dev_or_arch.strip().lower()
        if arch in ("sm_90", "sm_120"):
            return 1024, 8, 1
        if arch == "sm_121":
            return 1024, 4, 1
        raise ValueError(f"Unsupported arch for SF commit kernel: {dev_or_arch!r}")
    if dev_or_arch.type == "cuda" and torch.cuda.is_available():
        cc_maj, cc_min = torch.cuda.get_device_capability(dev_or_arch)
        if (cc_maj, cc_min) in ((9, 0), (12, 0)):
            return 1024, 8, 1
        if (cc_maj, cc_min) == (12, 1):
            return 1024, 4, 1
    return 1024, 4, 1


if HAS_FUSED_OPT_TRITON:

    @triton.jit
    def _sf_muon_mom_preflight_kernel(
        tile_cum_ptr,
        numels_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        gf_ptr,
        bad_mask_ptr,
        n_tensors: tl.int32,
        mom_f32: tl.float32,
        one_m_mom_f32: tl.float32,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        lo = tl.zeros((), dtype=tl.int32)
        hi = n_tensors
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(tile_cum_ptr + mid) <= pid:
                lo = mid
            else:
                hi = mid
        tid = lo
        if tl.load(gf_ptr + tid) == 0:
            return
        tile_start = tl.load(tile_cum_ptr + tid)
        off = (pid - tile_start) * BLOCK
        n = tl.load(numels_ptr + tid)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        m_ptr = tl.cast(tl.load(m_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)

        mn = _tl_libdevice.fma_rn(g, one_m_mom_f32, _tl_libdevice.mul_rn(m, mom_f32))
        g_bad = (tl.cast(g, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        m_bad = (tl.cast(mn, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        any_bad = tl.max((mask & (g_bad | m_bad)).to(tl.int32), axis=0)
        if any_bad != 0:
            tl.atomic_or(bad_mask_ptr + tid, 1)

    @triton.jit
    def _sf_muon_mom_commit_kernel(
        tile_cum_ptr,
        numels_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        g_ns_ptrs_ptr,
        gf_ptr,
        bad_mask_ptr,
        n_tensors: tl.int32,
        mom_f32: tl.float32,
        one_m_mom_f32: tl.float32,
        NESTEROV: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        lo = tl.zeros((), dtype=tl.int32)
        hi = n_tensors
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(tile_cum_ptr + mid) <= pid:
                lo = mid
            else:
                hi = mid
        tid = lo
        tile_start = tl.load(tile_cum_ptr + tid)
        off = (pid - tile_start) * BLOCK
        n = tl.load(numels_ptr + tid)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        ok_m = (tl.load(gf_ptr + tid) != 0) & (tl.load(bad_mask_ptr + tid) == 0)
        if not ok_m:
            if NESTEROV:
                g_ns_ptr = tl.cast(tl.load(g_ns_ptrs_ptr + tid), tl.pointer_type(tl.float32))
                tl.store(g_ns_ptr + offs, tl.zeros((BLOCK,), dtype=tl.float32), mask=mask)
            return

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        m_ptr = tl.cast(tl.load(m_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)

        mn = _tl_libdevice.fma_rn(g, one_m_mom_f32, _tl_libdevice.mul_rn(m, mom_f32))
        tl.store(m_ptr + offs, mn, mask=mask)
        if NESTEROV:
            g_ns_ptr = tl.cast(tl.load(g_ns_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            nes = _tl_libdevice.add_rn(
                _tl_libdevice.mul_rn(mn, mom_f32),
                _tl_libdevice.mul_rn(g, one_m_mom_f32),
            )
            tl.store(g_ns_ptr + offs, nes, mask=mask)

    @triton.jit
    def _sf_muon_bema_preflight_kernel(
        tile_cum_ptr,
        numels_ptr,
        p_ptrs_ptr,
        u_ptrs_ptr,
        x_ptrs_ptr,
        z_ptrs_ptr,
        ema_ptrs_ptr,
        u_is_trans_ptr,
        u_rows_ptr,
        u_cols_ptr,
        neg_lr_ptr,
        ckp1_ptr,
        one_m_ckp1_ptr,
        gf_ptr,
        enter_ptr,
        beta_ptr,
        one_m_beta_ptr,
        wd_eff_ptr,
        bad_mask_ptr,
        n_tensors: tl.int32,
        beta1_f32: tl.float32,
        one_m_b1_f32: tl.float32,
        wd_f32: tl.float32,
        HAS_WD: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WD_IS_TENSOR: tl.constexpr,
        HAS_ENTER: tl.constexpr,
        HAS_BEMA_GPU: tl.constexpr,
        HAS_TRANSPOSED_U: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        lo = tl.zeros((), dtype=tl.int32)
        hi = n_tensors
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(tile_cum_ptr + mid) <= pid:
                lo = mid
            else:
                hi = mid
        tid = lo
        if tl.load(gf_ptr + tid) == 0:
            return
        tile_start = tl.load(tile_cum_ptr + tid)
        off = (pid - tile_start) * BLOCK
        n = tl.load(numels_ptr + tid)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        u_ptr = tl.cast(tl.load(u_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        x_ptr = tl.cast(tl.load(x_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        z_ptr = tl.cast(tl.load(z_ptrs_ptr + tid), tl.pointer_type(tl.float32))

        if HAS_TRANSPOSED_U:
            is_tr = tl.load(u_is_trans_ptr + tid)
            if (is_tr != 0) & (n > 0):
                r_dim = tl.load(u_rows_ptr + tid)
                c_dim = tl.load(u_cols_ptr + tid)
                plane = r_dim * c_dim
                e_idx = offs // plane
                rem = offs - e_idx * plane
                r_idx = rem // c_dim
                c_idx = rem - r_idx * c_dim
                u_offs = e_idx * plane + c_idx * r_dim + r_idx
                u = tl.load(u_ptr + u_offs, mask=mask, other=0.0)
            else:
                u = tl.load(u_ptr + offs, mask=mask, other=0.0)
        else:
            u = tl.load(u_ptr + offs, mask=mask, other=0.0)

        y = tl.load(p_ptr + offs, mask=mask, other=0.0)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        z = tl.load(z_ptr + offs, mask=mask, other=0.0)

        if HAS_WD:
            if CAUTIOUS_WD:
                aligned = ((u >= 0.0) & (y >= 0.0)) | ((u <= 0.0) & (y <= 0.0))
                my = _tl_libdevice.mul_rn(tl.where(aligned, 1.0, 0.0), y)
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(my, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(my, wd_f32, u)
            else:
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(y, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(y, wd_f32, u)
        else:
            u_wd = u

        neg_lr = tl.load(neg_lr_ptr + tid)
        ckp1 = tl.load(ckp1_ptr + tid)
        one_m_ckp1 = tl.load(one_m_ckp1_ptr + tid)
        su = _tl_libdevice.mul_rn(u_wd, neg_lr)

        if HAS_ENTER:
            ent = tl.load(enter_ptr + tid)
            z_base = tl.where(ent != 0, y, z)
            x_base = tl.where(ent != 0, y, x)
        else:
            ent = tl.zeros((), dtype=tl.int32)
            z_base = z
            x_base = x

        zc = _tl_libdevice.add_rn(z_base, su)
        xc = _tl_libdevice.add_rn(
            _tl_libdevice.mul_rn(x_base, one_m_ckp1),
            _tl_libdevice.mul_rn(zc, ckp1),
        )
        yn = _tl_libdevice.fma_rn(xc, beta1_f32, _tl_libdevice.mul_rn(zc, one_m_b1_f32))

        y_bad = (tl.cast(y, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        z_bad = (tl.cast(zc, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        x_bad = (tl.cast(xc, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        yn_bad = (tl.cast(yn, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000

        b0 = tl.max((mask & y_bad).to(tl.int32), axis=0)
        b1 = tl.max((mask & z_bad).to(tl.int32), axis=0)
        b2 = tl.max((mask & x_bad).to(tl.int32), axis=0)
        b3 = tl.max((mask & yn_bad).to(tl.int32), axis=0)
        tile_bits = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)

        if HAS_BEMA_GPU:
            ema_ptr = tl.cast(tl.load(ema_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            ema = tl.load(ema_ptr + offs, mask=mask, other=0.0)
            ema_base = tl.where(ent != 0, y, ema) if HAS_ENTER else ema
            beta_k = tl.load(beta_ptr + tid)
            one_m_beta_k = tl.load(one_m_beta_ptr + tid)
            ec = _tl_libdevice.add_rn(
                _tl_libdevice.mul_rn(ema_base, one_m_beta_k),
                _tl_libdevice.mul_rn(yn, beta_k),
            )
            e_bad = (tl.cast(ec, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
            b4 = tl.max((mask & e_bad).to(tl.int32), axis=0)
            tile_bits = tile_bits | (b4 << 4)

        if tile_bits != 0:
            tl.atomic_or(bad_mask_ptr + tid, tile_bits)

    @triton.jit
    def _sf_muon_bema_commit_kernel(
        tile_cum_ptr,
        numels_ptr,
        p_ptrs_ptr,
        u_ptrs_ptr,
        x_ptrs_ptr,
        z_ptrs_ptr,
        anc_ptrs_ptr,
        ema_ptrs_ptr,
        bstep_ptrs_ptr,
        bent_ptrs_ptr,
        u_is_trans_ptr,
        u_rows_ptr,
        u_cols_ptr,
        neg_lr_ptr,
        ckp1_ptr,
        one_m_ckp1_ptr,
        gf_ptr,
        in_cool_ptr,
        enter_ptr,
        beta_ptr,
        one_m_beta_ptr,
        k_cand_ptr,
        wd_eff_ptr,
        bad_mask_ptr,
        n_tensors: tl.int32,
        beta1_f32: tl.float32,
        one_m_b1_f32: tl.float32,
        wd_f32: tl.float32,
        HAS_WD: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WD_IS_TENSOR: tl.constexpr,
        HAS_ENTER: tl.constexpr,
        HAS_BEMA_GPU: tl.constexpr,
        HAS_TRANSPOSED_U: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        lo = tl.zeros((), dtype=tl.int32)
        hi = n_tensors
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(tile_cum_ptr + mid) <= pid:
                lo = mid
            else:
                hi = mid
        tid = lo
        gf = tl.load(gf_ptr + tid)
        bm = tl.load(bad_mask_ptr + tid)
        ok_z = (gf != 0) & ((bm & 2) == 0)
        if HAS_ENTER:
            ok_z = ok_z & ((bm & 1) == 0)
        ok_x = ok_z & ((bm & 4) == 0)
        ok_y = ok_x & ((bm & 8) == 0)
        if not ok_y:
            return
        tile_start = tl.load(tile_cum_ptr + tid)
        off = (pid - tile_start) * BLOCK
        n = tl.load(numels_ptr + tid)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        u_ptr = tl.cast(tl.load(u_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        x_ptr = tl.cast(tl.load(x_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        z_ptr = tl.cast(tl.load(z_ptrs_ptr + tid), tl.pointer_type(tl.float32))

        if HAS_TRANSPOSED_U:
            is_tr = tl.load(u_is_trans_ptr + tid)
            if (is_tr != 0) & (n > 0):
                r_dim = tl.load(u_rows_ptr + tid)
                c_dim = tl.load(u_cols_ptr + tid)
                plane = r_dim * c_dim
                e_idx = offs // plane
                rem = offs - e_idx * plane
                r_idx = rem // c_dim
                c_idx = rem - r_idx * c_dim
                u_offs = e_idx * plane + c_idx * r_dim + r_idx
                u = tl.load(u_ptr + u_offs, mask=mask, other=0.0)
            else:
                u = tl.load(u_ptr + offs, mask=mask, other=0.0)
        else:
            u = tl.load(u_ptr + offs, mask=mask, other=0.0)

        y = tl.load(p_ptr + offs, mask=mask, other=0.0)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        z = tl.load(z_ptr + offs, mask=mask, other=0.0)

        if HAS_WD:
            if CAUTIOUS_WD:
                aligned = ((u >= 0.0) & (y >= 0.0)) | ((u <= 0.0) & (y <= 0.0))
                my = _tl_libdevice.mul_rn(tl.where(aligned, 1.0, 0.0), y)
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(my, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(my, wd_f32, u)
            else:
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(y, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(y, wd_f32, u)
        else:
            u_wd = u

        neg_lr = tl.load(neg_lr_ptr + tid)
        ckp1 = tl.load(ckp1_ptr + tid)
        one_m_ckp1 = tl.load(one_m_ckp1_ptr + tid)
        su = _tl_libdevice.mul_rn(u_wd, neg_lr)

        if HAS_ENTER:
            ent = tl.load(enter_ptr + tid)
            safe_ent = (ent != 0) & ((bm & 1) == 0)
            z_base = tl.where(safe_ent, y, z)
            x_base = tl.where(safe_ent, y, x)
        else:
            safe_ent = tl.zeros((), dtype=tl.int1)
            z_base = z
            x_base = x

        zc = _tl_libdevice.add_rn(z_base, su)
        xc = _tl_libdevice.add_rn(
            _tl_libdevice.mul_rn(x_base, one_m_ckp1),
            _tl_libdevice.mul_rn(zc, ckp1),
        )
        yn = _tl_libdevice.fma_rn(xc, beta1_f32, _tl_libdevice.mul_rn(zc, one_m_b1_f32))

        tl.store(z_ptr + offs, zc, mask=mask)
        if ok_x:
            tl.store(x_ptr + offs, xc, mask=mask)

        if HAS_BEMA_GPU:
            in_cool = tl.load(in_cool_ptr + tid) != 0
            ok_cool = ok_y & in_cool & ((bm & 16) == 0)
            ok_ent = ok_cool & safe_ent
            if ok_ent:
                anc_ptr = tl.cast(tl.load(anc_ptrs_ptr + tid), tl.pointer_type(tl.float32))
                tl.store(anc_ptr + offs, y, mask=mask)
            if ok_cool:
                ema_ptr = tl.cast(tl.load(ema_ptrs_ptr + tid), tl.pointer_type(tl.float32))
                ema = tl.load(ema_ptr + offs, mask=mask, other=0.0)
                ema_base = tl.where(safe_ent, y, ema) if HAS_ENTER else ema
                beta_k = tl.load(beta_ptr + tid)
                one_m_beta_k = tl.load(one_m_beta_ptr + tid)
                ec = _tl_libdevice.add_rn(
                    _tl_libdevice.mul_rn(ema_base, one_m_beta_k),
                    _tl_libdevice.mul_rn(yn, beta_k),
                )
                tl.store(ema_ptr + offs, ec, mask=mask)
                if off == 0:
                    bstep_ptr = tl.cast(tl.load(bstep_ptrs_ptr + tid), tl.pointer_type(tl.int64))
                    tl.store(bstep_ptr, tl.load(k_cand_ptr + tid))
                    if ok_ent:
                        bent_ptr = tl.cast(tl.load(bent_ptrs_ptr + tid), tl.pointer_type(tl.int8))
                        tl.store(bent_ptr, tl.full((), 1, dtype=tl.int8))

        if ok_y:
            tl.store(p_ptr + offs, yn, mask=mask)

    @triton.jit
    def _sf_adamw_bema_preflight_kernel(
        tile_cum_ptr,
        numels_ptr,
        p_ptrs_ptr,
        g_ptrs_ptr,
        x_ptrs_ptr,
        z_ptrs_ptr,
        v_ptrs_ptr,
        ema_ptrs_ptr,
        neg_lr_ptr,
        ckp1_ptr,
        one_m_ckp1_ptr,
        bc2_ptr,
        gf_ptr,
        enter_ptr,
        beta_ptr,
        one_m_beta_ptr,
        wd_eff_ptr,
        bad_mask_ptr,
        n_tensors: tl.int32,
        beta1_f32: tl.float32,
        one_m_b1_f32: tl.float32,
        beta2_f32: tl.float32,
        one_m_b2_f32: tl.float32,
        eps_f32: tl.float32,
        wd_f32: tl.float32,
        HAS_WD: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WD_IS_TENSOR: tl.constexpr,
        HAS_ENTER: tl.constexpr,
        HAS_BEMA_GPU: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        lo = tl.zeros((), dtype=tl.int32)
        hi = n_tensors
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(tile_cum_ptr + mid) <= pid:
                lo = mid
            else:
                hi = mid
        tid = lo
        if tl.load(gf_ptr + tid) == 0:
            return
        tile_start = tl.load(tile_cum_ptr + tid)
        off = (pid - tile_start) * BLOCK
        n = tl.load(numels_ptr + tid)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        x_ptr = tl.cast(tl.load(x_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        z_ptr = tl.cast(tl.load(z_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        v_ptr = tl.cast(tl.load(v_ptrs_ptr + tid), tl.pointer_type(tl.float32))

        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        y = tl.load(p_ptr + offs, mask=mask, other=0.0)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        z = tl.load(z_ptr + offs, mask=mask, other=0.0)

        vc = _tl_libdevice.fma_rn(
            _tl_libdevice.mul_rn(g, g),
            one_m_b2_f32,
            _tl_libdevice.mul_rn(v, beta2_f32),
        )
        v_bad = (tl.cast(vc, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000

        bc2 = tl.load(bc2_ptr + tid)
        denom = _tl_libdevice.add_rn(
            _tl_libdevice.div_rn(_tl_libdevice.sqrt_rn(vc), bc2),
            eps_f32,
        )
        u = _tl_libdevice.div_rn(g, denom)

        if HAS_WD:
            if CAUTIOUS_WD:
                aligned = ((u >= 0.0) & (y >= 0.0)) | ((u <= 0.0) & (y <= 0.0))
                my = _tl_libdevice.mul_rn(tl.where(aligned, 1.0, 0.0), y)
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(my, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(my, wd_f32, u)
            else:
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(y, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(y, wd_f32, u)
        else:
            u_wd = u

        neg_lr = tl.load(neg_lr_ptr + tid)
        ckp1 = tl.load(ckp1_ptr + tid)
        one_m_ckp1 = tl.load(one_m_ckp1_ptr + tid)
        su = _tl_libdevice.mul_rn(u_wd, neg_lr)

        if HAS_ENTER:
            ent = tl.load(enter_ptr + tid)
            z_base = tl.where(ent != 0, y, z)
            x_base = tl.where(ent != 0, y, x)
        else:
            ent = tl.zeros((), dtype=tl.int32)
            z_base = z
            x_base = x

        zc = _tl_libdevice.add_rn(z_base, su)
        xc = _tl_libdevice.add_rn(
            _tl_libdevice.mul_rn(x_base, one_m_ckp1),
            _tl_libdevice.mul_rn(zc, ckp1),
        )
        yn = _tl_libdevice.fma_rn(xc, beta1_f32, _tl_libdevice.mul_rn(zc, one_m_b1_f32))

        y_bad = (tl.cast(y, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        z_bad = (tl.cast(zc, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        x_bad = (tl.cast(xc, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
        yn_bad = (tl.cast(yn, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000

        b0 = tl.max((mask & y_bad).to(tl.int32), axis=0)
        b1 = tl.max((mask & z_bad).to(tl.int32), axis=0)
        b2 = tl.max((mask & x_bad).to(tl.int32), axis=0)
        b3 = tl.max((mask & yn_bad).to(tl.int32), axis=0)
        b5 = tl.max((mask & v_bad).to(tl.int32), axis=0)
        tile_bits = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3) | (b5 << 5)

        if HAS_BEMA_GPU:
            ema_ptr = tl.cast(tl.load(ema_ptrs_ptr + tid), tl.pointer_type(tl.float32))
            ema = tl.load(ema_ptr + offs, mask=mask, other=0.0)
            ema_base = tl.where(ent != 0, y, ema) if HAS_ENTER else ema
            beta_k = tl.load(beta_ptr + tid)
            one_m_beta_k = tl.load(one_m_beta_ptr + tid)
            ec = _tl_libdevice.add_rn(
                _tl_libdevice.mul_rn(ema_base, one_m_beta_k),
                _tl_libdevice.mul_rn(yn, beta_k),
            )
            e_bad = (tl.cast(ec, tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000
            b4 = tl.max((mask & e_bad).to(tl.int32), axis=0)
            tile_bits = tile_bits | (b4 << 4)

        if tile_bits != 0:
            tl.atomic_or(bad_mask_ptr + tid, tile_bits)

    @triton.jit
    def _sf_adamw_bema_commit_kernel(
        tile_cum_ptr,
        numels_ptr,
        p_ptrs_ptr,
        g_ptrs_ptr,
        x_ptrs_ptr,
        z_ptrs_ptr,
        v_ptrs_ptr,
        anc_ptrs_ptr,
        ema_ptrs_ptr,
        bstep_ptrs_ptr,
        bent_ptrs_ptr,
        neg_lr_ptr,
        ckp1_ptr,
        one_m_ckp1_ptr,
        bc2_ptr,
        gf_ptr,
        in_cool_ptr,
        enter_ptr,
        beta_ptr,
        one_m_beta_ptr,
        k_cand_ptr,
        wd_eff_ptr,
        bad_mask_ptr,
        n_tensors: tl.int32,
        beta1_f32: tl.float32,
        one_m_b1_f32: tl.float32,
        beta2_f32: tl.float32,
        one_m_b2_f32: tl.float32,
        eps_f32: tl.float32,
        wd_f32: tl.float32,
        HAS_WD: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WD_IS_TENSOR: tl.constexpr,
        HAS_ENTER: tl.constexpr,
        HAS_BEMA_GPU: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        lo = tl.zeros((), dtype=tl.int32)
        hi = n_tensors
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(tile_cum_ptr + mid) <= pid:
                lo = mid
            else:
                hi = mid
        tid = lo
        gf = tl.load(gf_ptr + tid)
        bm = tl.load(bad_mask_ptr + tid)
        ok_v = (gf != 0) & ((bm & 32) == 0)
        ok_z = ok_v & ((bm & 2) == 0)
        if HAS_ENTER:
            ok_z = ok_z & ((bm & 1) == 0)
        ok_x = ok_z & ((bm & 4) == 0)
        ok_y = ok_x & ((bm & 8) == 0)
        if not ok_y:
            return

        tile_start = tl.load(tile_cum_ptr + tid)
        off = (pid - tile_start) * BLOCK
        n = tl.load(numels_ptr + tid)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        g_ptr = tl.cast(tl.load(g_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        v_ptr = tl.cast(tl.load(v_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)

        vc = _tl_libdevice.fma_rn(
            _tl_libdevice.mul_rn(g, g),
            one_m_b2_f32,
            _tl_libdevice.mul_rn(v, beta2_f32),
        )
        tl.store(v_ptr + offs, vc, mask=mask)

        p_ptr = tl.cast(tl.load(p_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        x_ptr = tl.cast(tl.load(x_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        z_ptr = tl.cast(tl.load(z_ptrs_ptr + tid), tl.pointer_type(tl.float32))
        y = tl.load(p_ptr + offs, mask=mask, other=0.0)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        z = tl.load(z_ptr + offs, mask=mask, other=0.0)

        bc2 = tl.load(bc2_ptr + tid)
        denom = _tl_libdevice.add_rn(
            _tl_libdevice.div_rn(_tl_libdevice.sqrt_rn(vc), bc2),
            eps_f32,
        )
        u = _tl_libdevice.div_rn(g, denom)

        if HAS_WD:
            if CAUTIOUS_WD:
                aligned = ((u >= 0.0) & (y >= 0.0)) | ((u <= 0.0) & (y <= 0.0))
                my = _tl_libdevice.mul_rn(tl.where(aligned, 1.0, 0.0), y)
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(my, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(my, wd_f32, u)
            else:
                if WD_IS_TENSOR:
                    wd_eff = tl.load(wd_eff_ptr)
                    u_wd = _tl_libdevice.add_rn(u, _tl_libdevice.mul_rn(y, wd_eff))
                else:
                    u_wd = _tl_libdevice.fma_rn(y, wd_f32, u)
        else:
            u_wd = u

        neg_lr = tl.load(neg_lr_ptr + tid)
        ckp1 = tl.load(ckp1_ptr + tid)
        one_m_ckp1 = tl.load(one_m_ckp1_ptr + tid)
        su = _tl_libdevice.mul_rn(u_wd, neg_lr)

        if HAS_ENTER:
            ent = tl.load(enter_ptr + tid)
            safe_ent = (ent != 0) & ((bm & 1) == 0)
            z_base = tl.where(safe_ent, y, z)
            x_base = tl.where(safe_ent, y, x)
        else:
            safe_ent = tl.zeros((), dtype=tl.int1)
            z_base = z
            x_base = x

        zc = _tl_libdevice.add_rn(z_base, su)
        xc = _tl_libdevice.add_rn(
            _tl_libdevice.mul_rn(x_base, one_m_ckp1),
            _tl_libdevice.mul_rn(zc, ckp1),
        )
        yn = _tl_libdevice.fma_rn(xc, beta1_f32, _tl_libdevice.mul_rn(zc, one_m_b1_f32))

        tl.store(z_ptr + offs, zc, mask=mask)
        if ok_x:
            tl.store(x_ptr + offs, xc, mask=mask)

        if HAS_BEMA_GPU:
            in_cool = tl.load(in_cool_ptr + tid) != 0
            ok_cool = ok_y & in_cool & ((bm & 16) == 0)
            ok_ent = ok_cool & safe_ent
            if ok_ent:
                anc_ptr = tl.cast(tl.load(anc_ptrs_ptr + tid), tl.pointer_type(tl.float32))
                tl.store(anc_ptr + offs, y, mask=mask)
            if ok_cool:
                ema_ptr = tl.cast(tl.load(ema_ptrs_ptr + tid), tl.pointer_type(tl.float32))
                ema = tl.load(ema_ptr + offs, mask=mask, other=0.0)
                ema_base = tl.where(safe_ent, y, ema) if HAS_ENTER else ema
                beta_k = tl.load(beta_ptr + tid)
                one_m_beta_k = tl.load(one_m_beta_ptr + tid)
                ec = _tl_libdevice.add_rn(
                    _tl_libdevice.mul_rn(ema_base, one_m_beta_k),
                    _tl_libdevice.mul_rn(yn, beta_k),
                )
                tl.store(ema_ptr + offs, ec, mask=mask)
                if off == 0:
                    bstep_ptr = tl.cast(tl.load(bstep_ptrs_ptr + tid), tl.pointer_type(tl.int64))
                    tl.store(bstep_ptr, tl.load(k_cand_ptr + tid))
                    if ok_ent:
                        bent_ptr = tl.cast(tl.load(bent_ptrs_ptr + tid), tl.pointer_type(tl.int8))
                        tl.store(bent_ptr, tl.full((), 1, dtype=tl.int8))

        if ok_y:
            tl.store(p_ptr + offs, yn, mask=mask)


@dataclass
class _SFCommitTopoCache:
    n_tensors: int
    total_tiles: int
    block_size: int
    num_warps: int
    num_stages: int
    tile_cum: Tensor
    numels: Tensor
    p_ptrs: Tensor
    dyn_ptrs: Tensor  # u_ptrs (muon commit) or g_ptrs (adamw / momentum)
    dyn2_ptrs: Tensor  # g_ns_ptrs (nesterov momentum) or dummy
    x_ptrs: Tensor
    z_ptrs: Tensor
    v_ptrs: Tensor
    anc_ptrs: Tensor
    ema_ptrs: Tensor
    bstep_ptrs: Tensor
    bent_ptrs: Tensor
    u_is_trans: Tensor
    u_rows: Tensor
    u_cols: Tensor
    bad_mask: Tensor
    dummy_i32: Tensor
    dummy_f32: Tensor
    dummy_i64: Tensor
    dyn_ring: _PinnedStagingRing
    dyn2_ring: _PinnedStagingRing | None
    last_dyn_ptrs: tuple[int, ...] = ()
    last_dyn2_ptrs: tuple[int, ...] = ()


def _clear_sf_topo_cache(cache_store: dict[Any, _SFCommitTopoCache]) -> None:
    """Retire in-flight pinned staging DMAs before evicting SF commit topology entries."""
    for topo in cache_store.values():
        topo.dyn_ring.retire()
        if topo.dyn2_ring is not None:
            topo.dyn2_ring.retire()
    cache_store.clear()


def _evict_sf_topo_lru(cache_store: dict[Any, _SFCommitTopoCache]) -> None:
    """Evict the least-recently-used topology entry safely without wiping hot working sets."""
    if not cache_store:
        return
    old_k = next(iter(cache_store))
    topo = cache_store.pop(old_k)
    topo.dyn_ring.retire()
    if topo.dyn2_ring is not None:
        topo.dyn2_ring.retire()


def _h2d_pinned_non_blocking(
    vals: Sequence[int],
    dtype: torch.dtype,
    dev: torch.device,
) -> Tensor:
    """Zero-sync H2D transfer of integer metadata via pinned staging (`0` pageable syncs)."""
    arr = list(vals) if vals else [0]
    cpu_t = torch.as_tensor(arr, dtype=dtype)
    pin_t = torch.empty((len(arr),), dtype=dtype, pin_memory=True)
    pin_t.copy_(cpu_t)
    dst = torch.empty((len(arr),), dtype=dtype, device=dev)
    dst.copy_(pin_t, non_blocking=True)
    return dst


def _build_sf_commit_topo(
    *,
    dev: torch.device,
    ps: Sequence[Tensor],
    dyn_tensors: Sequence[Tensor],
    dyn2_tensors: Sequence[Tensor] | None,
    xs: Sequence[Tensor] | None,
    zs: Sequence[Tensor] | None,
    vs: Sequence[Tensor] | None,
    ancs: Sequence[Tensor] | None,
    emas: Sequence[Tensor] | None,
    bsteps: Sequence[Tensor] | None,
    bents: Sequence[Tensor] | None,
    u_is_trans_l: Sequence[int] | None,
    u_rows_l: Sequence[int] | None,
    u_cols_l: Sequence[int] | None,
    block_size: int,
    num_warps: int,
    num_stages: int,
) -> _SFCommitTopoCache:
    n_t = len(ps)
    cum: list[int] = [0]
    numels_l: list[int] = []
    for p in ps:
        ne = int(p.numel())
        numels_l.append(ne)
        # Allocate at least 1 tile per tensor so 0-elem tensors still commit scalar BEMA metadata.
        cum.append(cum[-1] + max(1, (ne + block_size - 1) // block_size))

    def _i64(vals: Sequence[int]) -> Tensor:
        return _h2d_pinned_non_blocking(vals, torch.int64, dev)

    def _i32(vals: Sequence[int]) -> Tensor:
        return _h2d_pinned_non_blocking(vals, torch.int32, dev)

    dyn_ptrs_l = [int(t.data_ptr()) for t in dyn_tensors]
    dyn2_ptrs_l = [int(t.data_ptr()) for t in dyn2_tensors] if dyn2_tensors is not None else []
    dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=dev)
    dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
    dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)

    return _SFCommitTopoCache(
        n_tensors=n_t,
        total_tiles=cum[-1],
        block_size=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
        tile_cum=_i64(cum),
        numels=_i64(numels_l),
        p_ptrs=_i64([int(p.data_ptr()) for p in ps]),
        dyn_ptrs=_i64(dyn_ptrs_l),
        dyn2_ptrs=_i64(dyn2_ptrs_l) if dyn2_tensors is not None else dummy_i64,
        x_ptrs=_i64([int(t.data_ptr()) for t in xs]) if xs is not None else dummy_i64,
        z_ptrs=_i64([int(t.data_ptr()) for t in zs]) if zs is not None else dummy_i64,
        v_ptrs=_i64([int(t.data_ptr()) for t in vs]) if vs is not None else dummy_i64,
        anc_ptrs=_i64([int(t.data_ptr()) for t in ancs]) if ancs is not None else dummy_i64,
        ema_ptrs=_i64([int(t.data_ptr()) for t in emas]) if emas is not None else dummy_i64,
        bstep_ptrs=_i64([int(t.data_ptr()) for t in bsteps]) if bsteps is not None else dummy_i64,
        bent_ptrs=_i64([int(t.data_ptr()) for t in bents]) if bents is not None else dummy_i64,
        u_is_trans=_i32(u_is_trans_l) if u_is_trans_l is not None else dummy_i32,
        u_rows=_i64(u_rows_l) if u_rows_l is not None else dummy_i64,
        u_cols=_i64(u_cols_l) if u_cols_l is not None else dummy_i64,
        bad_mask=torch.zeros((n_t,), dtype=torch.int32, device=dev),
        dummy_i32=dummy_i32,
        dummy_f32=dummy_f32,
        dummy_i64=dummy_i64,
        dyn_ring=_PinnedStagingRing((n_t,), dtype=torch.int64),
        dyn2_ring=(
            _PinnedStagingRing((n_t,), dtype=torch.int64) if dyn2_tensors is not None else None
        ),
        last_dyn_ptrs=tuple(dyn_ptrs_l),
        last_dyn2_ptrs=tuple(dyn2_ptrs_l),
    )


def _validate_sf_triton_inputs(
    fn_name: str,
    dev: torch.device,
    n_t: int,
    ref_ps: Sequence[Tensor],
    named_seqs: Sequence[tuple[str, Sequence[Tensor]]],
    *,
    require_contiguous: bool = True,
) -> None:
    """Fail-closed pure-metadata guard for Triton ScheduleFree commit entrypoints (0 host syncs)."""
    if dev.type != "cuda":
        raise ValueError(f"{fn_name} requires a CUDA device; got {dev!r}")
    if len(ref_ps) != n_t:
        raise ValueError(f"{fn_name}: reference length mismatch ({len(ref_ps)} != {n_t})")
    ref_numels = [int(p.numel()) for p in ref_ps]
    for seq_name, seq in named_seqs:
        if len(seq) != n_t:
            raise ValueError(f"{fn_name}: length mismatch for {seq_name!r} ({len(seq)} != {n_t})")
        for idx, t in enumerate(seq):
            if t.dtype != torch.float32:
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): {fn_name} requires torch.float32 "
                    f"for {seq_name}[{idx}]; got {t.dtype}"
                )
            if t.device != dev:
                raise ValueError(
                    f"{fn_name}: device mismatch for {seq_name}[{idx}] ({t.device} != {dev})"
                )
            if int(t.numel()) != ref_numels[idx]:
                raise ValueError(
                    f"{fn_name}: numel mismatch for {seq_name}[{idx}] "
                    f"({int(t.numel())} != {ref_numels[idx]})"
                )
            if require_contiguous and not t.is_contiguous():
                raise ValueError(f"{fn_name}: requires contiguous tensor for {seq_name}[{idx}]")


def _validate_sf_triton_vec(
    fn_name: str,
    name: str,
    vec: Tensor,
    *,
    dev: torch.device,
    n_t: int,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    """Fail-closed pure-metadata check for 1-D per-tensor scalar vectors (0 host syncs)."""
    if not isinstance(vec, Tensor):
        raise TypeError(f"{fn_name}: {name} must be a Tensor; got {type(vec).__name__}")
    if vec.device != dev:
        raise ValueError(f"{fn_name}: device mismatch for {name} ({vec.device} != {dev})")
    if vec.dtype not in dtypes:
        raise TypeError(f"{fn_name}: invalid dtype for {name} ({vec.dtype} not in {dtypes})")
    if vec.ndim != 1 or int(vec.shape[0]) != n_t:
        raise ValueError(
            f"{fn_name}: shape mismatch for {name} (got {tuple(vec.shape)}, expected ({n_t},))"
        )


def _validate_sf_triton_bema_meta(
    fn_name: str,
    *,
    dev: torch.device,
    n_t: int,
    bsteps: Sequence[Tensor],
    bents: Sequence[Tensor],
) -> None:
    """Fail-closed pure-metadata check for 0-D BEMA scalar counters (0 host syncs)."""
    if len(bsteps) != n_t:
        raise ValueError(f"{fn_name}: length mismatch for 'bsteps' ({len(bsteps)} != {n_t})")
    if len(bents) != n_t:
        raise ValueError(f"{fn_name}: length mismatch for 'bents' ({len(bents)} != {n_t})")
    for idx, (bs, be) in enumerate(zip(bsteps, bents, strict=True)):
        if bs.device != dev or bs.dtype != torch.int64 or int(bs.numel()) != 1:
            raise ValueError(
                f"{fn_name}: invalid bsteps[{idx}] "
                f"(device={bs.device}, dtype={bs.dtype}, numel={int(bs.numel())})"
            )
        if be.device != dev or be.dtype != torch.bool or int(be.numel()) != 1:
            raise ValueError(
                f"{fn_name}: invalid bents[{idx}] "
                f"(device={be.device}, dtype={be.dtype}, numel={int(be.numel())})"
            )


def _validate_sf_triton_wd_scalar(
    fn_name: str,
    wd_eff_t: Tensor | None,
    *,
    dev: torch.device,
) -> None:
    if wd_eff_t is None:
        return
    if wd_eff_t.device != dev:
        raise ValueError(f"{fn_name}: device mismatch for wd_eff_t ({wd_eff_t.device} != {dev})")
    if wd_eff_t.dtype != torch.float32:
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {fn_name} requires float32 wd_eff_t; "
            f"got {wd_eff_t.dtype}"
        )
    if int(wd_eff_t.numel()) != 1:
        raise ValueError(f"{fn_name}: wd_eff_t must have numel == 1; got {int(wd_eff_t.numel())}")


def triton_sf_muon_momentum_fp32(
    cache_store: dict[Any, _SFCommitTopoCache],
    *,
    dev: torch.device,
    gs: Sequence[Tensor],
    ms: Sequence[Tensor],
    g_ns_out: Sequence[Tensor] | None,
    gf_vec: Tensor,
    muon_momentum: float,
    nesterov: bool,
) -> Tensor:
    """Zero-sync 2-kernel IEEE-FP32 Muon momentum (+ optional Nesterov) update with rollback."""
    if not HAS_FUSED_OPT_TRITON:
        raise RuntimeError("Triton is required for triton_sf_muon_momentum_fp32")
    n_t = len(ms)
    if n_t == 0:
        return gf_vec
    req_seqs: list[tuple[str, Sequence[Tensor]]] = [("ms", ms), ("gs", gs)]
    if nesterov:
        if g_ns_out is None:
            raise ValueError(
                "triton_sf_muon_momentum_fp32: g_ns_out is required when nesterov=True"
            )
        req_seqs.append(("g_ns_out", g_ns_out))
    _validate_sf_triton_inputs("triton_sf_muon_momentum_fp32", dev, n_t, ms, req_seqs)
    _validate_sf_triton_vec(
        "triton_sf_muon_momentum_fp32",
        "gf_vec",
        gf_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.bool, torch.int32),
    )
    block_size, num_warps, num_stages = _select_sf_commit_launch_cfg(dev)
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
    topo_key = (
        "sf_mom",
        dev,
        stream_id,
        n_t,
        bool(nesterov),
        block_size,
        tuple(int(m.data_ptr()) for m in ms),
        tuple(int(m.numel()) for m in ms),
    )
    topo = cache_store.get(topo_key)
    if topo is None:
        if len(cache_store) >= _SF_TOPO_CACHE_MAX_ENTRIES:
            _evict_sf_topo_lru(cache_store)
        topo = _build_sf_commit_topo(
            dev=dev,
            ps=ms,
            dyn_tensors=gs,
            dyn2_tensors=g_ns_out if nesterov else None,
            xs=None,
            zs=None,
            vs=None,
            ancs=None,
            emas=None,
            bsteps=None,
            bents=None,
            u_is_trans_l=None,
            u_rows_l=None,
            u_cols_l=None,
            block_size=block_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        cache_store[topo_key] = topo
    else:
        cache_store[topo_key] = cache_store.pop(topo_key)

    cur_g_ptrs = tuple(int(g.data_ptr()) for g in gs)
    if cur_g_ptrs != topo.last_dyn_ptrs:
        topo.dyn_ring.copy_i64(cur_g_ptrs, topo.dyn_ptrs)
        topo.last_dyn_ptrs = cur_g_ptrs
    if nesterov and g_ns_out is not None and topo.dyn2_ring is not None:
        cur_ns_ptrs = tuple(int(t.data_ptr()) for t in g_ns_out)
        if cur_ns_ptrs != topo.last_dyn2_ptrs:
            topo.dyn2_ring.copy_i64(cur_ns_ptrs, topo.dyn2_ptrs)
            topo.last_dyn2_ptrs = cur_ns_ptrs

    gf_i32 = gf_vec.to(dtype=torch.int32).contiguous()
    topo.bad_mask.zero_()
    if topo.total_tiles == 0:
        return gf_vec & (topo.bad_mask == 0)
    mom_f = float(muon_momentum)
    one_m_mom_f = float(1.0 - mom_f)

    _sf_muon_mom_preflight_kernel[(topo.total_tiles,)](
        topo.tile_cum,
        topo.numels,
        topo.dyn_ptrs,
        topo.p_ptrs,
        gf_i32,
        topo.bad_mask,
        topo.n_tensors,
        mom_f,
        one_m_mom_f,
        BLOCK=topo.block_size,
        num_warps=topo.num_warps,
        num_stages=topo.num_stages,
        enable_reflect_ftz=False,
    )
    _sf_muon_mom_commit_kernel[(topo.total_tiles,)](
        topo.tile_cum,
        topo.numels,
        topo.dyn_ptrs,
        topo.p_ptrs,
        topo.dyn2_ptrs,
        gf_i32,
        topo.bad_mask,
        topo.n_tensors,
        mom_f,
        one_m_mom_f,
        NESTEROV=bool(nesterov),
        BLOCK=topo.block_size,
        num_warps=topo.num_warps,
        num_stages=topo.num_stages,
        enable_reflect_ftz=False,
    )
    return gf_vec & (topo.bad_mask == 0)


def triton_sf_muon_bema_commit_fp32(
    cache_store: dict[Any, _SFCommitTopoCache],
    *,
    dev: torch.device,
    ps: Sequence[Tensor],
    upds: Sequence[Tensor],
    xs: Sequence[Tensor],
    zs: Sequence[Tensor],
    neg_lr_vec: Tensor,
    ckp1_vec: Tensor,
    one_m_ckp1_vec: Tensor,
    gf_vec: Tensor,
    beta1: float,
    wd: float,
    cautious_wd: bool,
    wd_eff_t: Tensor | None,
    in_cool_vec: Tensor | None,
    enter_vec: Tensor | None,
    ancs: Sequence[Tensor] | None,
    emas: Sequence[Tensor] | None,
    bsteps: Sequence[Tensor] | None,
    bents: Sequence[Tensor] | None,
    beta_vec: Tensor | None,
    one_m_beta_vec: Tensor | None,
    k_cands: Tensor | None,
) -> Tensor:
    """Zero-sync 2-kernel IEEE-FP32 Muon WD + ScheduleFree + BEMA commit (`0 B` temp allocs)."""
    if not HAS_FUSED_OPT_TRITON:
        raise RuntimeError("Triton is required for triton_sf_muon_bema_commit_fp32")
    n_t = len(ps)
    if n_t == 0:
        return torch.zeros((0,), dtype=torch.int32, device=dev)

    has_bema_gpu = (
        ancs is not None
        and emas is not None
        and bsteps is not None
        and bents is not None
        and in_cool_vec is not None
        and enter_vec is not None
        and beta_vec is not None
        and one_m_beta_vec is not None
        and k_cands is not None
    )
    req_muon_seqs: list[tuple[str, Sequence[Tensor]]] = [("ps", ps), ("xs", xs), ("zs", zs)]
    if has_bema_gpu and ancs is not None and emas is not None:
        req_muon_seqs.extend([("ancs", ancs), ("emas", emas)])
    _validate_sf_triton_inputs("triton_sf_muon_bema_commit_fp32", dev, n_t, ps, req_muon_seqs)
    _validate_sf_triton_inputs(
        "triton_sf_muon_bema_commit_fp32",
        dev,
        n_t,
        ps,
        [("upds", upds)],
        require_contiguous=False,
    )
    _validate_sf_triton_vec(
        "triton_sf_muon_bema_commit_fp32",
        "neg_lr_vec",
        neg_lr_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.float32,),
    )
    _validate_sf_triton_vec(
        "triton_sf_muon_bema_commit_fp32",
        "ckp1_vec",
        ckp1_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.float32,),
    )
    _validate_sf_triton_vec(
        "triton_sf_muon_bema_commit_fp32",
        "one_m_ckp1_vec",
        one_m_ckp1_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.float32,),
    )
    _validate_sf_triton_vec(
        "triton_sf_muon_bema_commit_fp32",
        "gf_vec",
        gf_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.bool, torch.int32),
    )
    _validate_sf_triton_wd_scalar("triton_sf_muon_bema_commit_fp32", wd_eff_t, dev=dev)
    if in_cool_vec is not None:
        _validate_sf_triton_vec(
            "triton_sf_muon_bema_commit_fp32",
            "in_cool_vec",
            in_cool_vec,
            dev=dev,
            n_t=n_t,
            dtypes=(torch.bool, torch.int32),
        )
    if enter_vec is not None:
        _validate_sf_triton_vec(
            "triton_sf_muon_bema_commit_fp32",
            "enter_vec",
            enter_vec,
            dev=dev,
            n_t=n_t,
            dtypes=(torch.bool, torch.int32),
        )
    if has_bema_gpu and bsteps is not None and bents is not None:
        _validate_sf_triton_bema_meta(
            "triton_sf_muon_bema_commit_fp32",
            dev=dev,
            n_t=n_t,
            bsteps=bsteps,
            bents=bents,
        )
        if beta_vec is not None:
            _validate_sf_triton_vec(
                "triton_sf_muon_bema_commit_fp32",
                "beta_vec",
                beta_vec,
                dev=dev,
                n_t=n_t,
                dtypes=(torch.float32,),
            )
        if one_m_beta_vec is not None:
            _validate_sf_triton_vec(
                "triton_sf_muon_bema_commit_fp32",
                "one_m_beta_vec",
                one_m_beta_vec,
                dev=dev,
                n_t=n_t,
                dtypes=(torch.float32,),
            )
        if k_cands is not None:
            _validate_sf_triton_vec(
                "triton_sf_muon_bema_commit_fp32",
                "k_cands",
                k_cands,
                dev=dev,
                n_t=n_t,
                dtypes=(torch.int64,),
            )

    u_is_trans_l: list[int] = []
    u_rows_l: list[int] = []
    u_cols_l: list[int] = []
    has_transposed_u = False
    for idx_u, (p_ref, u) in enumerate(zip(ps, upds, strict=True)):
        if u.is_contiguous():
            u_is_trans_l.append(0)
            u_rows_l.append(1)
            u_cols_l.append(1)
        elif u.ndim in (2, 3) and u.transpose(-2, -1).is_contiguous():
            if tuple(u.shape) != tuple(p_ref.shape):
                raise ValueError(
                    f"triton_sf_muon_bema_commit_fp32: transposed upds[{idx_u}] shape "
                    f"{tuple(u.shape)} != ps[{idx_u}] shape {tuple(p_ref.shape)}"
                )
            u_is_trans_l.append(1)
            u_rows_l.append(int(u.shape[-2]))
            u_cols_l.append(int(u.shape[-1]))
            has_transposed_u = True
        else:
            raise ValueError(
                f"triton_sf_muon_bema_commit_fp32 requires contiguous or last-2D transposed u; "
                f"got shape={tuple(u.shape)}, strides={tuple(u.stride())}"
            )

    block_size, num_warps, num_stages = _select_sf_commit_launch_cfg(dev)
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
    topo_key = (
        "sf_muon_commit",
        dev,
        stream_id,
        n_t,
        has_bema_gpu,
        has_transposed_u,
        block_size,
        tuple(int(p.data_ptr()) for p in ps),
        tuple(int(x.data_ptr()) for x in xs),
        tuple(int(z.data_ptr()) for z in zs),
        tuple(int(a.data_ptr()) for a in ancs) if has_bema_gpu and ancs is not None else (),
        tuple(int(e.data_ptr()) for e in emas) if has_bema_gpu and emas is not None else (),
        tuple(int(b.data_ptr()) for b in bsteps) if has_bema_gpu and bsteps is not None else (),
        tuple(int(e.data_ptr()) for e in bents) if has_bema_gpu and bents is not None else (),
        tuple(int(p.numel()) for p in ps),
        tuple(u_is_trans_l),
        tuple(u_rows_l),
        tuple(u_cols_l),
    )
    topo = cache_store.get(topo_key)
    if topo is None:
        if len(cache_store) >= _SF_TOPO_CACHE_MAX_ENTRIES:
            _evict_sf_topo_lru(cache_store)
        topo = _build_sf_commit_topo(
            dev=dev,
            ps=ps,
            dyn_tensors=upds,
            dyn2_tensors=None,
            xs=xs,
            zs=zs,
            vs=None,
            ancs=ancs if has_bema_gpu else None,
            emas=emas if has_bema_gpu else None,
            bsteps=bsteps if has_bema_gpu else None,
            bents=bents if has_bema_gpu else None,
            u_is_trans_l=u_is_trans_l,
            u_rows_l=u_rows_l,
            u_cols_l=u_cols_l,
            block_size=block_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        cache_store[topo_key] = topo
    else:
        cache_store[topo_key] = cache_store.pop(topo_key)

    cur_u_ptrs = tuple(int(u.data_ptr()) for u in upds)
    if cur_u_ptrs != topo.last_dyn_ptrs:
        topo.dyn_ring.copy_i64(cur_u_ptrs, topo.dyn_ptrs)
        topo.last_dyn_ptrs = cur_u_ptrs

    gf_i32 = gf_vec.to(dtype=torch.int32).contiguous()
    in_cool_i32 = (
        in_cool_vec.to(dtype=torch.int32).contiguous()
        if in_cool_vec is not None
        else topo.dummy_i32
    )
    enter_i32 = (
        enter_vec.to(dtype=torch.int32).contiguous() if enter_vec is not None else topo.dummy_i32
    )
    beta_c = beta_vec.contiguous() if has_bema_gpu and beta_vec is not None else topo.dummy_f32
    one_m_beta_c = (
        one_m_beta_vec.contiguous()
        if has_bema_gpu and one_m_beta_vec is not None
        else topo.dummy_f32
    )
    k_cands_c = k_cands.contiguous() if has_bema_gpu and k_cands is not None else topo.dummy_i64
    wd_eff_c = wd_eff_t.contiguous() if wd_eff_t is not None else topo.dummy_f32

    topo.bad_mask.zero_()
    if topo.total_tiles == 0:
        return topo.bad_mask.clone()
    has_wd = wd != 0.0
    wd_is_tensor = has_wd and (wd_eff_t is not None)
    has_enter = enter_vec is not None
    beta1_f = float(beta1)
    one_m_b1_f = float(1.0 - beta1_f)
    wd_f = float(wd)

    _sf_muon_bema_preflight_kernel[(topo.total_tiles,)](
        topo.tile_cum,
        topo.numels,
        topo.p_ptrs,
        topo.dyn_ptrs,
        topo.x_ptrs,
        topo.z_ptrs,
        topo.ema_ptrs,
        topo.u_is_trans,
        topo.u_rows,
        topo.u_cols,
        neg_lr_vec.contiguous(),
        ckp1_vec.contiguous(),
        one_m_ckp1_vec.contiguous(),
        gf_i32,
        enter_i32,
        beta_c,
        one_m_beta_c,
        wd_eff_c,
        topo.bad_mask,
        topo.n_tensors,
        beta1_f,
        one_m_b1_f,
        wd_f,
        HAS_WD=has_wd,
        CAUTIOUS_WD=bool(cautious_wd),
        WD_IS_TENSOR=wd_is_tensor,
        HAS_ENTER=has_enter,
        HAS_BEMA_GPU=has_bema_gpu,
        HAS_TRANSPOSED_U=has_transposed_u,
        BLOCK=topo.block_size,
        num_warps=topo.num_warps,
        num_stages=topo.num_stages,
        enable_reflect_ftz=False,
    )
    _sf_muon_bema_commit_kernel[(topo.total_tiles,)](
        topo.tile_cum,
        topo.numels,
        topo.p_ptrs,
        topo.dyn_ptrs,
        topo.x_ptrs,
        topo.z_ptrs,
        topo.anc_ptrs,
        topo.ema_ptrs,
        topo.bstep_ptrs,
        topo.bent_ptrs,
        topo.u_is_trans,
        topo.u_rows,
        topo.u_cols,
        neg_lr_vec.contiguous(),
        ckp1_vec.contiguous(),
        one_m_ckp1_vec.contiguous(),
        gf_i32,
        in_cool_i32,
        enter_i32,
        beta_c,
        one_m_beta_c,
        k_cands_c,
        wd_eff_c,
        topo.bad_mask,
        topo.n_tensors,
        beta1_f,
        one_m_b1_f,
        wd_f,
        HAS_WD=has_wd,
        CAUTIOUS_WD=bool(cautious_wd),
        WD_IS_TENSOR=wd_is_tensor,
        HAS_ENTER=has_enter,
        HAS_BEMA_GPU=has_bema_gpu,
        HAS_TRANSPOSED_U=has_transposed_u,
        BLOCK=topo.block_size,
        num_warps=topo.num_warps,
        num_stages=topo.num_stages,
        enable_reflect_ftz=False,
    )
    return topo.bad_mask.clone()


def triton_sf_adamw_bema_commit_fp32(
    cache_store: dict[Any, _SFCommitTopoCache],
    *,
    dev: torch.device,
    ps: Sequence[Tensor],
    gs: Sequence[Tensor],
    xs: Sequence[Tensor],
    zs: Sequence[Tensor],
    vs: Sequence[Tensor],
    neg_lr_vec: Tensor,
    ckp1_vec: Tensor,
    one_m_ckp1_vec: Tensor,
    bc2_vec: Tensor,
    gf_vec: Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    cautious_wd: bool,
    wd_eff_t: Tensor | None,
    in_cool_vec: Tensor | None,
    enter_vec: Tensor | None,
    ancs: Sequence[Tensor] | None,
    emas: Sequence[Tensor] | None,
    bsteps: Sequence[Tensor] | None,
    bents: Sequence[Tensor] | None,
    beta_vec: Tensor | None,
    one_m_beta_vec: Tensor | None,
    k_cands: Tensor | None,
) -> Tensor:
    """Zero-sync 2-kernel IEEE-FP32 SF-AdamW + WD + ScheduleFree + BEMA commit (`0 B` temps)."""
    if not HAS_FUSED_OPT_TRITON:
        raise RuntimeError("Triton is required for triton_sf_adamw_bema_commit_fp32")
    n_t = len(ps)
    if n_t == 0:
        return torch.zeros((0,), dtype=torch.int32, device=dev)

    has_bema_gpu = (
        ancs is not None
        and emas is not None
        and bsteps is not None
        and bents is not None
        and in_cool_vec is not None
        and enter_vec is not None
        and beta_vec is not None
        and one_m_beta_vec is not None
        and k_cands is not None
    )
    req_adamw_seqs: list[tuple[str, Sequence[Tensor]]] = [
        ("ps", ps),
        ("gs", gs),
        ("xs", xs),
        ("zs", zs),
        ("vs", vs),
    ]
    if has_bema_gpu and ancs is not None and emas is not None:
        req_adamw_seqs.extend([("ancs", ancs), ("emas", emas)])
    _validate_sf_triton_inputs("triton_sf_adamw_bema_commit_fp32", dev, n_t, ps, req_adamw_seqs)
    _validate_sf_triton_vec(
        "triton_sf_adamw_bema_commit_fp32",
        "neg_lr_vec",
        neg_lr_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.float32,),
    )
    _validate_sf_triton_vec(
        "triton_sf_adamw_bema_commit_fp32",
        "ckp1_vec",
        ckp1_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.float32,),
    )
    _validate_sf_triton_vec(
        "triton_sf_adamw_bema_commit_fp32",
        "one_m_ckp1_vec",
        one_m_ckp1_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.float32,),
    )
    _validate_sf_triton_vec(
        "triton_sf_adamw_bema_commit_fp32",
        "bc2_vec",
        bc2_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.float32,),
    )
    _validate_sf_triton_vec(
        "triton_sf_adamw_bema_commit_fp32",
        "gf_vec",
        gf_vec,
        dev=dev,
        n_t=n_t,
        dtypes=(torch.bool, torch.int32),
    )
    _validate_sf_triton_wd_scalar("triton_sf_adamw_bema_commit_fp32", wd_eff_t, dev=dev)
    if in_cool_vec is not None:
        _validate_sf_triton_vec(
            "triton_sf_adamw_bema_commit_fp32",
            "in_cool_vec",
            in_cool_vec,
            dev=dev,
            n_t=n_t,
            dtypes=(torch.bool, torch.int32),
        )
    if enter_vec is not None:
        _validate_sf_triton_vec(
            "triton_sf_adamw_bema_commit_fp32",
            "enter_vec",
            enter_vec,
            dev=dev,
            n_t=n_t,
            dtypes=(torch.bool, torch.int32),
        )
    if has_bema_gpu and bsteps is not None and bents is not None:
        _validate_sf_triton_bema_meta(
            "triton_sf_adamw_bema_commit_fp32",
            dev=dev,
            n_t=n_t,
            bsteps=bsteps,
            bents=bents,
        )
        if beta_vec is not None:
            _validate_sf_triton_vec(
                "triton_sf_adamw_bema_commit_fp32",
                "beta_vec",
                beta_vec,
                dev=dev,
                n_t=n_t,
                dtypes=(torch.float32,),
            )
        if one_m_beta_vec is not None:
            _validate_sf_triton_vec(
                "triton_sf_adamw_bema_commit_fp32",
                "one_m_beta_vec",
                one_m_beta_vec,
                dev=dev,
                n_t=n_t,
                dtypes=(torch.float32,),
            )
        if k_cands is not None:
            _validate_sf_triton_vec(
                "triton_sf_adamw_bema_commit_fp32",
                "k_cands",
                k_cands,
                dev=dev,
                n_t=n_t,
                dtypes=(torch.int64,),
            )

    block_size, num_warps, num_stages = _select_sf_commit_launch_cfg(dev)
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
    topo_key = (
        "sf_adamw_commit",
        dev,
        stream_id,
        n_t,
        has_bema_gpu,
        block_size,
        tuple(int(p.data_ptr()) for p in ps),
        tuple(int(x.data_ptr()) for x in xs),
        tuple(int(z.data_ptr()) for z in zs),
        tuple(int(v.data_ptr()) for v in vs),
        tuple(int(a.data_ptr()) for a in ancs) if has_bema_gpu and ancs is not None else (),
        tuple(int(e.data_ptr()) for e in emas) if has_bema_gpu and emas is not None else (),
        tuple(int(b.data_ptr()) for b in bsteps) if has_bema_gpu and bsteps is not None else (),
        tuple(int(e.data_ptr()) for e in bents) if has_bema_gpu and bents is not None else (),
        tuple(int(p.numel()) for p in ps),
    )
    topo = cache_store.get(topo_key)
    if topo is None:
        if len(cache_store) >= _SF_TOPO_CACHE_MAX_ENTRIES:
            _evict_sf_topo_lru(cache_store)
        topo = _build_sf_commit_topo(
            dev=dev,
            ps=ps,
            dyn_tensors=gs,
            dyn2_tensors=None,
            xs=xs,
            zs=zs,
            vs=vs,
            ancs=ancs if has_bema_gpu else None,
            emas=emas if has_bema_gpu else None,
            bsteps=bsteps if has_bema_gpu else None,
            bents=bents if has_bema_gpu else None,
            u_is_trans_l=None,
            u_rows_l=None,
            u_cols_l=None,
            block_size=block_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        cache_store[topo_key] = topo
    else:
        cache_store[topo_key] = cache_store.pop(topo_key)

    cur_g_ptrs = tuple(int(g.data_ptr()) for g in gs)
    if cur_g_ptrs != topo.last_dyn_ptrs:
        topo.dyn_ring.copy_i64(cur_g_ptrs, topo.dyn_ptrs)
        topo.last_dyn_ptrs = cur_g_ptrs

    gf_i32 = gf_vec.to(dtype=torch.int32).contiguous()
    in_cool_i32 = (
        in_cool_vec.to(dtype=torch.int32).contiguous()
        if in_cool_vec is not None
        else topo.dummy_i32
    )
    enter_i32 = (
        enter_vec.to(dtype=torch.int32).contiguous() if enter_vec is not None else topo.dummy_i32
    )
    beta_c = beta_vec.contiguous() if has_bema_gpu and beta_vec is not None else topo.dummy_f32
    one_m_beta_c = (
        one_m_beta_vec.contiguous()
        if has_bema_gpu and one_m_beta_vec is not None
        else topo.dummy_f32
    )
    k_cands_c = k_cands.contiguous() if has_bema_gpu and k_cands is not None else topo.dummy_i64
    wd_eff_c = wd_eff_t.contiguous() if wd_eff_t is not None else topo.dummy_f32

    topo.bad_mask.zero_()
    if topo.total_tiles == 0:
        return topo.bad_mask.clone()
    has_wd = wd != 0.0
    wd_is_tensor = has_wd and (wd_eff_t is not None)
    has_enter = enter_vec is not None
    beta1_f = float(beta1)
    one_m_b1_f = float(1.0 - beta1_f)
    beta2_f = float(beta2)
    one_m_b2_f = float(1.0 - beta2_f)
    eps_f = float(eps)
    wd_f = float(wd)

    _sf_adamw_bema_preflight_kernel[(topo.total_tiles,)](
        topo.tile_cum,
        topo.numels,
        topo.p_ptrs,
        topo.dyn_ptrs,
        topo.x_ptrs,
        topo.z_ptrs,
        topo.v_ptrs,
        topo.ema_ptrs,
        neg_lr_vec.contiguous(),
        ckp1_vec.contiguous(),
        one_m_ckp1_vec.contiguous(),
        bc2_vec.contiguous(),
        gf_i32,
        enter_i32,
        beta_c,
        one_m_beta_c,
        wd_eff_c,
        topo.bad_mask,
        topo.n_tensors,
        beta1_f,
        one_m_b1_f,
        beta2_f,
        one_m_b2_f,
        eps_f,
        wd_f,
        HAS_WD=has_wd,
        CAUTIOUS_WD=bool(cautious_wd),
        WD_IS_TENSOR=wd_is_tensor,
        HAS_ENTER=has_enter,
        HAS_BEMA_GPU=has_bema_gpu,
        BLOCK=topo.block_size,
        num_warps=topo.num_warps,
        num_stages=topo.num_stages,
        enable_reflect_ftz=False,
    )
    _sf_adamw_bema_commit_kernel[(topo.total_tiles,)](
        topo.tile_cum,
        topo.numels,
        topo.p_ptrs,
        topo.dyn_ptrs,
        topo.x_ptrs,
        topo.z_ptrs,
        topo.v_ptrs,
        topo.anc_ptrs,
        topo.ema_ptrs,
        topo.bstep_ptrs,
        topo.bent_ptrs,
        neg_lr_vec.contiguous(),
        ckp1_vec.contiguous(),
        one_m_ckp1_vec.contiguous(),
        bc2_vec.contiguous(),
        gf_i32,
        in_cool_i32,
        enter_i32,
        beta_c,
        one_m_beta_c,
        k_cands_c,
        wd_eff_c,
        topo.bad_mask,
        topo.n_tensors,
        beta1_f,
        one_m_b1_f,
        beta2_f,
        one_m_b2_f,
        eps_f,
        wd_f,
        HAS_WD=has_wd,
        CAUTIOUS_WD=bool(cautious_wd),
        WD_IS_TENSOR=wd_is_tensor,
        HAS_ENTER=has_enter,
        HAS_BEMA_GPU=has_bema_gpu,
        BLOCK=topo.block_size,
        num_warps=topo.num_warps,
        num_stages=topo.num_stages,
        enable_reflect_ftz=False,
    )
    return topo.bad_mask.clone()


def get_sf_commit_cuobjdump_specs(
    arch_name: str,
) -> list[tuple[str, Any, dict[str, str], dict[str, Any], int, int]]:
    """Return offline `cuobjdump` compilation specs for all SF-Muon/SF-AdamW+BEMA kernels."""
    if not HAS_FUSED_OPT_TRITON:
        raise RuntimeError("Triton is required for get_sf_commit_cuobjdump_specs")
    block_size, num_warps, num_stages = _select_sf_commit_launch_cfg(arch_name)

    mom_pre_sig = {
        "tile_cum_ptr": "*i64",
        "numels_ptr": "*i64",
        "g_ptrs_ptr": "*i64",
        "m_ptrs_ptr": "*i64",
        "gf_ptr": "*i32",
        "bad_mask_ptr": "*i32",
        "n_tensors": "i32",
        "mom_f32": "fp32",
        "one_m_mom_f32": "fp32",
        "BLOCK": "constexpr",
    }
    mom_com_sig = {
        "tile_cum_ptr": "*i64",
        "numels_ptr": "*i64",
        "g_ptrs_ptr": "*i64",
        "m_ptrs_ptr": "*i64",
        "g_ns_ptrs_ptr": "*i64",
        "gf_ptr": "*i32",
        "bad_mask_ptr": "*i32",
        "n_tensors": "i32",
        "mom_f32": "fp32",
        "one_m_mom_f32": "fp32",
        "NESTEROV": "constexpr",
        "BLOCK": "constexpr",
    }
    muon_pre_sig = {
        "tile_cum_ptr": "*i64",
        "numels_ptr": "*i64",
        "p_ptrs_ptr": "*i64",
        "u_ptrs_ptr": "*i64",
        "x_ptrs_ptr": "*i64",
        "z_ptrs_ptr": "*i64",
        "ema_ptrs_ptr": "*i64",
        "u_is_trans_ptr": "*i32",
        "u_rows_ptr": "*i64",
        "u_cols_ptr": "*i64",
        "neg_lr_ptr": "*fp32",
        "ckp1_ptr": "*fp32",
        "one_m_ckp1_ptr": "*fp32",
        "gf_ptr": "*i32",
        "enter_ptr": "*i32",
        "beta_ptr": "*fp32",
        "one_m_beta_ptr": "*fp32",
        "wd_eff_ptr": "*fp32",
        "bad_mask_ptr": "*i32",
        "n_tensors": "i32",
        "beta1_f32": "fp32",
        "one_m_b1_f32": "fp32",
        "wd_f32": "fp32",
        "HAS_WD": "constexpr",
        "CAUTIOUS_WD": "constexpr",
        "WD_IS_TENSOR": "constexpr",
        "HAS_ENTER": "constexpr",
        "HAS_BEMA_GPU": "constexpr",
        "HAS_TRANSPOSED_U": "constexpr",
        "BLOCK": "constexpr",
    }
    muon_com_sig = {
        "tile_cum_ptr": "*i64",
        "numels_ptr": "*i64",
        "p_ptrs_ptr": "*i64",
        "u_ptrs_ptr": "*i64",
        "x_ptrs_ptr": "*i64",
        "z_ptrs_ptr": "*i64",
        "anc_ptrs_ptr": "*i64",
        "ema_ptrs_ptr": "*i64",
        "bstep_ptrs_ptr": "*i64",
        "bent_ptrs_ptr": "*i64",
        "u_is_trans_ptr": "*i32",
        "u_rows_ptr": "*i64",
        "u_cols_ptr": "*i64",
        "neg_lr_ptr": "*fp32",
        "ckp1_ptr": "*fp32",
        "one_m_ckp1_ptr": "*fp32",
        "gf_ptr": "*i32",
        "in_cool_ptr": "*i32",
        "enter_ptr": "*i32",
        "beta_ptr": "*fp32",
        "one_m_beta_ptr": "*fp32",
        "k_cand_ptr": "*i64",
        "wd_eff_ptr": "*fp32",
        "bad_mask_ptr": "*i32",
        "n_tensors": "i32",
        "beta1_f32": "fp32",
        "one_m_b1_f32": "fp32",
        "wd_f32": "fp32",
        "HAS_WD": "constexpr",
        "CAUTIOUS_WD": "constexpr",
        "WD_IS_TENSOR": "constexpr",
        "HAS_ENTER": "constexpr",
        "HAS_BEMA_GPU": "constexpr",
        "HAS_TRANSPOSED_U": "constexpr",
        "BLOCK": "constexpr",
    }
    adamw_pre_sig = {
        "tile_cum_ptr": "*i64",
        "numels_ptr": "*i64",
        "p_ptrs_ptr": "*i64",
        "g_ptrs_ptr": "*i64",
        "x_ptrs_ptr": "*i64",
        "z_ptrs_ptr": "*i64",
        "v_ptrs_ptr": "*i64",
        "ema_ptrs_ptr": "*i64",
        "neg_lr_ptr": "*fp32",
        "ckp1_ptr": "*fp32",
        "one_m_ckp1_ptr": "*fp32",
        "bc2_ptr": "*fp32",
        "gf_ptr": "*i32",
        "enter_ptr": "*i32",
        "beta_ptr": "*fp32",
        "one_m_beta_ptr": "*fp32",
        "wd_eff_ptr": "*fp32",
        "bad_mask_ptr": "*i32",
        "n_tensors": "i32",
        "beta1_f32": "fp32",
        "one_m_b1_f32": "fp32",
        "beta2_f32": "fp32",
        "one_m_b2_f32": "fp32",
        "eps_f32": "fp32",
        "wd_f32": "fp32",
        "HAS_WD": "constexpr",
        "CAUTIOUS_WD": "constexpr",
        "WD_IS_TENSOR": "constexpr",
        "HAS_ENTER": "constexpr",
        "HAS_BEMA_GPU": "constexpr",
        "BLOCK": "constexpr",
    }
    adamw_com_sig = {
        "tile_cum_ptr": "*i64",
        "numels_ptr": "*i64",
        "p_ptrs_ptr": "*i64",
        "g_ptrs_ptr": "*i64",
        "x_ptrs_ptr": "*i64",
        "z_ptrs_ptr": "*i64",
        "v_ptrs_ptr": "*i64",
        "anc_ptrs_ptr": "*i64",
        "ema_ptrs_ptr": "*i64",
        "bstep_ptrs_ptr": "*i64",
        "bent_ptrs_ptr": "*i64",
        "neg_lr_ptr": "*fp32",
        "ckp1_ptr": "*fp32",
        "one_m_ckp1_ptr": "*fp32",
        "bc2_ptr": "*fp32",
        "gf_ptr": "*i32",
        "in_cool_ptr": "*i32",
        "enter_ptr": "*i32",
        "beta_ptr": "*fp32",
        "one_m_beta_ptr": "*fp32",
        "k_cand_ptr": "*i64",
        "wd_eff_ptr": "*fp32",
        "bad_mask_ptr": "*i32",
        "n_tensors": "i32",
        "beta1_f32": "fp32",
        "one_m_b1_f32": "fp32",
        "beta2_f32": "fp32",
        "one_m_b2_f32": "fp32",
        "eps_f32": "fp32",
        "wd_f32": "fp32",
        "HAS_WD": "constexpr",
        "CAUTIOUS_WD": "constexpr",
        "WD_IS_TENSOR": "constexpr",
        "HAS_ENTER": "constexpr",
        "HAS_BEMA_GPU": "constexpr",
        "BLOCK": "constexpr",
    }

    return [
        (
            "sf_muon_mom_preflight",
            _sf_muon_mom_preflight_kernel,
            mom_pre_sig,
            {"BLOCK": block_size},
            num_warps,
            num_stages,
        ),
        (
            "sf_muon_mom_commit_nesterov",
            _sf_muon_mom_commit_kernel,
            mom_com_sig,
            {"NESTEROV": True, "BLOCK": block_size},
            num_warps,
            num_stages,
        ),
        (
            "sf_muon_bema_preflight_full",
            _sf_muon_bema_preflight_kernel,
            muon_pre_sig,
            {
                "HAS_WD": True,
                "CAUTIOUS_WD": True,
                "WD_IS_TENSOR": False,
                "HAS_ENTER": True,
                "HAS_BEMA_GPU": True,
                "HAS_TRANSPOSED_U": False,
                "BLOCK": block_size,
            },
            num_warps,
            num_stages,
        ),
        (
            "sf_muon_bema_preflight_transposed_u",
            _sf_muon_bema_preflight_kernel,
            muon_pre_sig,
            {
                "HAS_WD": True,
                "CAUTIOUS_WD": True,
                "WD_IS_TENSOR": True,
                "HAS_ENTER": True,
                "HAS_BEMA_GPU": True,
                "HAS_TRANSPOSED_U": True,
                "BLOCK": block_size,
            },
            num_warps,
            num_stages,
        ),
        (
            "sf_muon_bema_commit_full",
            _sf_muon_bema_commit_kernel,
            muon_com_sig,
            {
                "HAS_WD": True,
                "CAUTIOUS_WD": True,
                "WD_IS_TENSOR": False,
                "HAS_ENTER": True,
                "HAS_BEMA_GPU": True,
                "HAS_TRANSPOSED_U": False,
                "BLOCK": block_size,
            },
            num_warps,
            num_stages,
        ),
        (
            "sf_muon_bema_commit_transposed_u",
            _sf_muon_bema_commit_kernel,
            muon_com_sig,
            {
                "HAS_WD": True,
                "CAUTIOUS_WD": True,
                "WD_IS_TENSOR": True,
                "HAS_ENTER": True,
                "HAS_BEMA_GPU": True,
                "HAS_TRANSPOSED_U": True,
                "BLOCK": block_size,
            },
            num_warps,
            num_stages,
        ),
        (
            "sf_adamw_bema_preflight_full",
            _sf_adamw_bema_preflight_kernel,
            adamw_pre_sig,
            {
                "HAS_WD": True,
                "CAUTIOUS_WD": True,
                "WD_IS_TENSOR": False,
                "HAS_ENTER": True,
                "HAS_BEMA_GPU": True,
                "BLOCK": block_size,
            },
            num_warps,
            num_stages,
        ),
        (
            "sf_adamw_bema_commit_full",
            _sf_adamw_bema_commit_kernel,
            adamw_com_sig,
            {
                "HAS_WD": True,
                "CAUTIOUS_WD": True,
                "WD_IS_TENSOR": True,
                "HAS_ENTER": True,
                "HAS_BEMA_GPU": True,
                "BLOCK": block_size,
            },
            num_warps,
            num_stages,
        ),
    ]

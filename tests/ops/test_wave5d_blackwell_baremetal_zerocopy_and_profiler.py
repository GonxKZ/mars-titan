#!/usr/bin/env python3
"""Comprehensive CPU-Only First-Principles Verification Suite for Wave 5D Bare-Metal Engine.

Verifies `scratch/wave5d_blackwell_baremetal_zerocopy_and_profiler.py` deterministically on CPU
with ZERO skips and ZERO GPU usage (`CUDA_VISIBLE_DEVICES=""`), including permanent witnesses for
100% of union Neon XHigh (`#1692`) + Carbon High (`#1697`) R1 blockers and all 8 R1 surviving
shadow mutants (`M08, M09, M10, M12, M13, M14, M17, M19`).
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.ops import wave5d_blackwell_baremetal_zerocopy_and_profiler as w5d

TelemetryLogTailer = importlib.import_module(
    "mars_titan.ops.v15_live_tui_monitor"
).TelemetryLogTailer
w3c = importlib.import_module("mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sample_csr_slab(
    tmp_path: Path,
    *,
    name: str = "us_active_csr_mode_a.v15b",
    counts: tuple[int, ...] = (5, 8, 6, 9),
    feature_dim: int = 16,
    epoch_days: tuple[int, ...] = (17_500, 17_501, 17_502, 17_503),
    seed: int = 5050,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rp = np.zeros((len(counts) + 1,), dtype=np.int64)
    rp[1:] = np.cumsum(np.asarray(counts, dtype=np.int64))
    nnz = int(rp[-1])
    feats = rng.standard_normal((nnz, feature_dim)).astype(np.float32)
    asset_ids = np.arange(nnz, dtype=np.int64) + 100
    fm8 = np.asarray(
        [w5d.FM8_LEGAL_CODES[i % len(w5d.FM8_LEGAL_CODES)] for i in range(nnz)],
        dtype=np.int64,
    )
    out_p = tmp_path / name
    w5d.build_active_csr_v15b_slab_5d(
        out_p,
        epoch_days=np.asarray(epoch_days, dtype=np.int64),
        row_ptr=rp,
        features_fp32=feats,
        asset_ids_i64=asset_ids,
        fm8_partition_ids_i64=fm8,
        market="US",
        era="DS2",
    )
    return out_p, rp, feats, asset_ids, fm8


def _write_raw_v15b_csr(
    out_p: Path,
    *,
    days: list[int],
    rp: list[int],
    fm8_ids: list[int],
    train_end: int,
) -> Path:
    """Write a raw `.v15b` slab via promoted writer to test streamer fail-closed admission gates."""
    days_arr = np.asarray(days, dtype=np.int64)
    rp_arr = np.asarray(rp, dtype=np.int64)
    nnz = int(rp_arr[-1])
    feats = np.ones((nnz, 4), dtype=np.float32)
    aids = np.arange(nnz, dtype=np.int64)
    fm8_arr = np.asarray(fm8_ids, dtype=np.int64)
    prov = w3c.V15BProvenance(
        dataset_sha256="a" * 64,
        sanitizer_version="raw_probe_v1",
        market="US",
        era="DS2",
        max_epoch_day=int(days_arr.max()),
        reserve_excluded=True,
        dtype_strict_fp32=True,
        breadth=max(1, int(np.max(np.diff(rp_arr)))),
        history_mode="active_csr_full",
        actual_train_end_day=train_end,
        storage_layout="active_csr",
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        source_names=("dataset_v15_mode_a/active_csr/US",),
    )
    w3c.write_v15b_slab(
        out_p,
        provenance=prov,
        epoch_days=days_arr,
        gpu_neural={"features": feats, "asset_ids": aids, "fm8_partition_ids": fm8_arr},
        meta_arrays={"row_ptr": rp_arr},
    )
    return out_p


# ---------------------------------------------------------------------------
# Test 1: Pillar 1 — Active-CSR Streamer, Ledger, Saturation, FM-8, & Alignment
# ---------------------------------------------------------------------------


def test_01_active_csr_zero_copy_streamer_ledger_saturation_and_non_pow2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify O(nnz) zero-copy mmap CSR streaming, silent-cap blocker, FM-8, D=5128 & N=15,300."""
    slab_p, rp, feats, asset_ids, fm8 = _make_sample_csr_slab(
        tmp_path, counts=(5, 8, 6, 9), feature_dim=16
    )

    # Silent N-saturation MUST fail closed when requested_breadth > max_active & allow_cap=False
    with pytest.raises(w5d.Wave5DSaturationError, match="SILENT_BREADTH_SATURATION_BLOCKED"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            slab_p, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=16, allow_cap=False)
        )

    # Explicit allow_cap=True succeeds with exact effective_breadth=9
    with w5d.ActiveCSRZeroCopyStreamer5D(
        slab_p, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=16, allow_cap=True)
    ) as st_cap:
        assert st_cap.ledger.effective_breadth == 9
        assert st_cap.ledger.max_active_per_session == 9
        assert st_cap.ledger.zero_n_by_n_dense_verified is True

    # Normal streaming: exact 64B alignment, true zero-copy shared mmap memory, bit-exact slices
    with w5d.ActiveCSRZeroCopyStreamer5D(
        slab_p, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=9, allow_cap=False)
    ) as streamer:
        assert streamer.n_sessions == 4
        led = streamer.ledger
        assert led.total_nnz == int(rp[-1])
        assert led.bytes_per_active_row == 16 * 4 + 8 + 8
        assert led.csr_payload_bytes == led.total_nnz * led.bytes_per_active_row + int(rp.nbytes)
        assert led.host_mmap_private_rss_bytes == 0
        assert led.device_double_buf_vram_bytes == 2 * 9 * led.bytes_per_active_row

        base_feats = streamer.slab.array("features")
        assert int(base_feats.ctypes.data) % 64 == 0
        slices = list(streamer.iter_sessions())
        assert len(slices) == 4
        for s_idx, sl in enumerate(slices):
            lo, hi = int(rp[s_idx]), int(rp[s_idx + 1])
            assert sl.n_active == hi - lo
            assert sl.epoch_day == 17_500 + s_idx
            assert np.shares_memory(sl.arrays["features"], base_feats)
            assert np.array_equal(sl.arrays["features"], feats[lo:hi])
            assert np.array_equal(sl.arrays["asset_ids"], asset_ids[lo:hi])
            assert np.array_equal(sl.arrays["fm8_partition_ids"], fm8[lo:hi])

        # FM-8 partition isolation filter: returns ONLY rows matching fm8=17
        sl_17 = streamer.slice_session(1, fm8_filter_code=17)
        assert sl_17.n_active > 0
        assert np.all(sl_17.arrays["fm8_partition_ids"] == 17)
        with pytest.raises(w5d.Wave5DSealError, match="ILLEGAL_FM8_FILTER_CODE"):
            streamer.slice_session(0, fm8_filter_code=99)

    # Close `[NEON P1-04]`: enabled=False STILL validates fm8_filter_code & indices BEFORE bypass!
    with w5d.ActiveCSRZeroCopyStreamer5D(
        slab_p, w5d.ActiveCSRZeroCopyConfig5D(enabled=False, requested_breadth=9)
    ) as st_off:
        assert list(st_off.iter_sessions()) == []
        with pytest.raises(w5d.Wave5DSealError, match="ILLEGAL_FM8_FILTER_CODE"):
            list(st_off.iter_sessions(fm8_filter_code=999))
        with pytest.raises(w5d.Wave5DContractError):
            list(st_off.iter_sessions(indices=[999]))

    # Close `[CARBON P1-01b]`: fm8_policy="mask" actively filters out illegal FM-8 rows!
    bad_fm8_slab = _write_raw_v15b_csr(
        tmp_path / "fm8_illegal_mask_probe.v15b",
        days=[17_500],
        rp=[0, 2],
        fm8_ids=[17, 99],
        train_end=17_500,
    )
    with w5d.ActiveCSRZeroCopyStreamer5D(
        bad_fm8_slab,
        w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=2, fm8_policy="mask"),
    ) as st_mask:
        sl_m = st_mask.slice_session(0)
        assert sl_m.n_active == 1
        assert sl_m.arrays["features"].shape == (1, 4)
        assert sl_m.arrays["fm8_partition_ids"].tolist() == [17]

    # Close `[CARBON P0-02]` + Kill `M13_drop_slab_mode_a_check`: Reserve-bridging slab MUST fail!
    rb_slab = _write_raw_v15b_csr(
        tmp_path / "span_bridging_raw.v15b",
        days=[13_148, 14_610],
        rp=[0, 2, 4],
        fm8_ids=[17, 17, 17, 17],
        train_end=13_148,
    )
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.ActiveCSRZeroCopyStreamer5D(rb_slab, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=2))

    # Close `[CARBON P0-02]`: strict_mode_a=False is permanently forbidden!
    with pytest.raises(w5d.Wave5DSealError, match="MODE_A_SEAL_CANNOT_BE_DISABLED"):
        w5d.ActiveCSRZeroCopyConfig5D(strict_mode_a=False)

    # Kill `M12_drop_64b_mmap_align_check`: unaligned mmap array pointer MUST raise!
    orig_array = w3c.V15BMmapSlab.array

    def _misaligned_array(self_s: Any, name: str) -> np.ndarray:
        arr = orig_array(self_s, name)
        if name == "features":
            raw_u8 = np.zeros((arr.nbytes + 64,), dtype=np.uint8)
            base_off = 1 if int(raw_u8.ctypes.data) % 64 == 0 else 0
            return np.frombuffer(
                memoryview(raw_u8)[base_off : base_off + arr.nbytes], dtype=arr.dtype
            ).reshape(arr.shape)
        return arr

    monkeypatch.setattr(w3c.V15BMmapSlab, "array", _misaligned_array)
    with pytest.raises(w5d.Wave5DContractError, match="MMAP_ALIGNMENT_BREACH"):
        w5d.ActiveCSRZeroCopyStreamer5D(slab_p, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=9))
    monkeypatch.setattr(w3c.V15BMmapSlab, "array", orig_array)

    # Close `[NEON P1-01]` + `[CARBON P0-02]` + Kill `M14`: cross-array Reserve-bridge & train_end
    rp2 = np.array([0, 2, 4], dtype=np.int64)
    f4 = np.ones((4, 4), dtype=np.float32)
    a4 = np.arange(4, dtype=np.int64)
    m4 = np.full((4,), 17, dtype=np.int64)
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.build_active_csr_v15b_slab_5d(
            tmp_path / "xbridge.v15b",
            epoch_days=[17_500, 17_501],
            row_ptr=rp2,
            features_fp32=f4,
            asset_ids_i64=a4,
            fm8_partition_ids_i64=m4,
            actual_train_end_day=13_148,
        )
    with pytest.raises(w5d.Wave5DSealError, match="actual_train_end_day"):
        w5d.build_active_csr_v15b_slab_5d(
            tmp_path / "train_gt_max.v15b",
            epoch_days=[17_500, 17_501],
            row_ptr=rp2,
            features_fp32=f4,
            asset_ids_i64=a4,
            fm8_partition_ids_i64=m4,
            actual_train_end_day=17_600,
        )

    # Close `[W5D-R3-NEON-P1-01]` (#1737): forbid core GPU key overwrite & non-FP32/1D `features`!
    for bad_key, bad_arr in (
        ("fm8_partition_ids", np.full((4,), 99, dtype=np.int64)),
        ("features", np.zeros((4,), dtype=np.int64)),
        ("asset_ids", np.zeros((4,), dtype=np.int64)),
    ):
        with pytest.raises(w5d.Wave5DContractError, match="CORE_GPU_KEY_OVERWRITE_FORBIDDEN"):
            w5d.build_active_csr_v15b_slab_5d(
                tmp_path / f"collide_{bad_key}.v15b",
                epoch_days=[17_500, 17_501],
                row_ptr=rp2,
                features_fp32=f4,
                asset_ids_i64=a4,
                fm8_partition_ids_i64=m4,
                extra_gpu_arrays={bad_key: bad_arr},
            )
    tampered_feat_slab = w3c.write_v15b_slab(
        tmp_path / "tampered_int64_features.v15b",
        provenance=w3c.V15BProvenance(
            dataset_sha256="c" * 64,
            sanitizer_version="test_tampered",
            market="US",
            era="mode_a",
            max_epoch_day=17_501,
            reserve_excluded=True,
            dtype_strict_fp32=True,
            breadth=2,
            history_mode="active_csr_full",
            actual_train_end_day=17_501,
            storage_layout="active_csr",
            code_sha256="c" * 64,
            config_sha256="c" * 64,
            source_names=("test_tampered",),
        ),
        epoch_days=np.array([17_500, 17_501], dtype=np.int64),
        gpu_neural={
            "features": np.zeros((4,), dtype=np.int64),
            "asset_ids": a4,
            "fm8_partition_ids": m4,
        },
        cpu_eval_tape={},
        meta_arrays={"row_ptr": rp2},
        metadata={"wave": "5D", "feature_dim": 4, "total_nnz": 4},
    )
    with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            tampered_feat_slab.path, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=2)
        )

    # Close `[CARBON P1-01a]`: reject MaskedArray & bool in extra_gpu_arrays / cpu_eval_tape
    with pytest.raises(w5d.Wave5DContractError):
        w5d.build_active_csr_v15b_slab_5d(
            tmp_path / "bad_ma.v15b",
            epoch_days=[17_500, 17_501],
            row_ptr=rp2,
            features_fp32=f4,
            asset_ids_i64=a4,
            fm8_partition_ids_i64=m4,
            cpu_eval_tape={"ret": np.ma.array([1.0, 2.0], mask=[False, False])},
        )
    with pytest.raises(w5d.Wave5DContractError, match="BOOL_ARRAY_FORBIDDEN"):
        w5d.build_active_csr_v15b_slab_5d(
            tmp_path / "bad_bool_gpu.v15b",
            epoch_days=[17_500, 17_501],
            row_ptr=rp2,
            features_fp32=f4,
            asset_ids_i64=a4,
            fm8_partition_ids_i64=m4,
            extra_gpu_arrays={"flags": np.array([True, False, True, False])},
        )
    with pytest.raises(w5d.Wave5DContractError, match="BOOL_ARRAY_FORBIDDEN"):
        w5d.build_active_csr_v15b_slab_5d(
            tmp_path / "bad_bool_cpu.v15b",
            epoch_days=[17_500, 17_501],
            row_ptr=rp2,
            features_fp32=f4,
            asset_ids_i64=a4,
            fm8_partition_ids_i64=m4,
            cpu_eval_tape={"flags": np.array([True, False])},
        )

    # Arbitrary non-power-of-2 D = 5128 = 8 * 641 live Active-CSR build + stream!
    slab_5128, _rp5, f5128, _a5, _m5 = _make_sample_csr_slab(
        tmp_path,
        name="us_d5128_nonpow2.v15b",
        counts=(3, 4),
        feature_dim=5128,
        epoch_days=(17_600, 17_601),
    )
    with w5d.ActiveCSRZeroCopyStreamer5D(
        slab_5128, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=4, feature_dim=5128)
    ) as st5128:
        assert st5128.ledger.feature_dim == 5128
        sl0 = st5128.slice_session(0)
        assert sl0.arrays["features"].shape == (3, 5128)
        assert np.array_equal(sl0.arrays["features"], f5128[:3])

    # Large universe N = 15,300 ledger math (zero [N, N] dense allocation!)
    rp_15300 = np.array([0, 3_200, 15_300 + 3_200, 22_000], dtype=np.int64)
    led_15300 = w5d.compute_active_csr_byte_ledger_5d(
        row_ptr=rp_15300,
        key_item_bytes={"features": 5128 * 4, "asset_ids": 8, "fm8_partition_ids": 8},
        requested_breadth=15_300,
        feature_dim=5128,
        allow_cap=False,
    )
    assert led_15300.max_active_per_session == 15_300
    assert led_15300.effective_breadth == 15_300
    assert led_15300.compression_ratio_vs_dense > 2.0
    assert led_15300.zero_n_by_n_dense_verified is True


# ---------------------------------------------------------------------------
# Test 2: Pillar 2 — Prefetcher Lag-1 Safety & Unshielded `autocast` Auditor
# ---------------------------------------------------------------------------


def test_02_double_buffered_prefetcher_and_zero_ulp_cudagraph_auditor(
    tmp_path: Path,
) -> None:
    """Verify ping-pong non-aliasing, lag-1 payload safety, TRUE autocast guard, & 0 syncs."""
    slab_p, rp, feats, asset_ids, _fm8 = _make_sample_csr_slab(
        tmp_path,
        counts=(4, 7, 5, 8, 6),
        feature_dim=12,
        epoch_days=(17_510, 17_511, 17_512, 17_513, 17_514),
    )
    with w5d.ActiveCSRZeroCopyStreamer5D(
        slab_p, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=8)
    ) as streamer:
        pref = w5d.DoubleBufferedPinnedPrefetcher5D(
            streamer, w5d.DoubleBufferPrefetchConfig5D(device="cpu", pin_memory=False)
        )
        p0, p1 = pref.slot_storage_ptrs()
        for k in streamer.keys:
            assert p0[k] != p1[k], f"Ping-pong slot_0 and slot_1 alias for {k}!"

        saved_origins: list[torch.Tensor] = []
        saved_feats: list[torch.Tensor] = []
        seen_slots: list[int] = []
        for s_idx, day_i, slot_id, batch in pref.iter_batches():
            lo, hi = int(rp[s_idx]), int(rp[s_idx + 1])
            seen_slots.append(slot_id)
            assert day_i == 17_510 + s_idx
            assert torch.equal(batch["features"], torch.from_numpy(feats[lo:hi]))
            saved_origins.append(batch["asset_ids"])
            saved_feats.append(batch["features"])

        assert seen_slots == [0, 1, 0, 1, 0]
        assert pref.sessions_yielded == 5
        # Close `[CARBON P1-02]`: BOTH origin-IDs AND held `features` survive lag-1/lag-2 untouched!
        for s_idx, (orig_t, feat_t) in enumerate(zip(saved_origins, saved_feats, strict=True)):
            lo, hi = int(rp[s_idx]), int(rp[s_idx + 1])
            assert torch.equal(orig_t, torch.from_numpy(asset_ids[lo:hi]))
            assert torch.equal(feat_t, torch.from_numpy(feats[lo:hi]))

        # Close `[NEON P1-04]`: enabled=False STILL validates `indices` BEFORE empty return!
        pref_off = w5d.DoubleBufferedPinnedPrefetcher5D(
            streamer, w5d.DoubleBufferPrefetchConfig5D(enabled=False)
        )
        assert list(pref_off.iter_batches()) == []
        with pytest.raises(w5d.Wave5DContractError):
            list(pref_off.iter_batches(indices=[999]))

    # Properly autocast-guarded standalone FP32 model MUST pass!
    class _CleanF1Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.family_id = "F1"
            self.family = "F1"
            self.lin = nn.Linear(12, 4, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dev_t = "cuda" if x.device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=dev_t, enabled=False):
                return torch.tanh(self.lin(x))

    m_clean = _CleanF1Model()
    x_in = torch.randn((8, 12), dtype=torch.float32)
    auditor = w5d.StrictFP32CUDAGraphAuditor5D()

    # Kill `M19_drop_tf32_disable_enforce`: force TF32 on beforehand and prove auditor resets it!
    cuda_be = getattr(torch.backends, "cuda", None)
    mm_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if mm_be is not None:
        if hasattr(mm_be, "fp32_precision"):
            mm_be.fp32_precision = "tf32"
        elif hasattr(mm_be, "allow_tf32"):
            mm_be.allow_tf32 = True
    if cudnn_be is not None:
        if hasattr(cudnn_be, "fp32_precision"):
            cudnn_be.fp32_precision = "tf32"
            for sub_name in ("conv", "rnn"):
                sub_be = getattr(cudnn_be, sub_name, None)
                if sub_be is not None and hasattr(sub_be, "fp32_precision"):
                    sub_be.fp32_precision = "tf32"
        elif hasattr(cudnn_be, "allow_tf32"):
            cudnn_be.allow_tf32 = True

    out_g, rep = auditor.audit_callable(m_clean, x_in, family="F1", model=m_clean)
    assert rep.passed is True
    assert rep.zero_ulp_bitwise_match is True
    assert rep.autocast_bf16_zero_ulp_match is True
    assert rep.hot_path_host_syncs == 0
    assert rep.tf32_disabled_verified is True
    assert tuple(out_g.shape) == (8, 4)
    assert out_g.dtype == torch.float32
    if mm_be is not None:
        if hasattr(mm_be, "fp32_precision"):
            assert str(mm_be.fp32_precision).lower() == "ieee"
        elif hasattr(mm_be, "allow_tf32"):
            assert mm_be.allow_tf32 is False
    if cudnn_be is not None:
        if hasattr(cudnn_be, "fp32_precision"):
            assert str(cudnn_be.fp32_precision).lower() == "ieee"
            for sub_name in ("conv", "rnn"):
                sub_be = getattr(cudnn_be, sub_name, None)
                if sub_be is not None and hasattr(sub_be, "fp32_precision"):
                    assert str(sub_be.fp32_precision).lower() == "ieee"
        elif hasattr(cudnn_be, "allow_tf32"):
            assert cudnn_be.allow_tf32 is False

    # Close `[NEON P0-01]`: unguarded nn.Linear AND poison_under_autocast MUST FAIL CLOSED!
    class _UnguardedF1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.family_id = "F1"
            self.lin = nn.Linear(12, 12, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tanh(self.lin(x))

    m_unprot = _UnguardedF1()
    with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        auditor.audit_callable(m_unprot, x_in, family="F1", model=m_unprot)

    def _poison_under_autocast(x: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled("cpu"):
            return x * 9999.0 + 12345.0
        return x * 1.0

    with pytest.raises(w5d.Wave5DCUDAGraphError, match="ZERO_ULP_BITWISE_MISMATCH"):
        auditor.audit_callable(_poison_under_autocast, x_in)

    # Close `[CARBON P1-01c]`: enabled=False preserves output shape (8, 4) & `-0.0` signbits!
    aud_off = w5d.StrictFP32CUDAGraphAuditor5D(w5d.CUDAGraphAuditConfig5D(enabled=False))
    y_shape_off, rep_off = aud_off.audit_callable(m_clean, x_in, family="F1", model=m_clean)
    assert rep_off.mode == "disabled_bypass"
    assert tuple(y_shape_off.shape) == (8, 4)
    w5d.assert_bitwise_zero_ulp_torch_5d(out_g, y_shape_off, label="shape_preserving_off")

    x_neg0 = torch.tensor([[-0.0, 0.0, -1.5, 2.5]], dtype=torch.float32)
    y_neg0, _ = aud_off.audit_callable(lambda t: t.clone(), x_neg0)
    w5d.assert_bitwise_zero_ulp_torch_5d(x_neg0, y_neg0, label="neg_zero_off")

    with pytest.raises(w5d.Wave5DContractError):
        aud_off.audit_callable("not_callable", x_in)  # type: ignore[arg-type]

    # Bitwise `0-ULP` checker MUST distinguish `+0.0` vs `-0.0`!
    with pytest.raises(w5d.Wave5DCUDAGraphError, match="ZERO_ULP_BITWISE_MISMATCH"):
        w5d.assert_bitwise_zero_ulp_torch_5d(
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([-0.0], dtype=torch.float32),
        )

    # Hot-path host-syncing callables (`.item()` & `float(t)` per `[NEON P2-01]`) MUST fail closed!
    for bad_sync_fn in (
        lambda x: (x.sum().item(), x * 2.0)[1],
        lambda x: (float(x.sum()), x * 2.0)[1],
        lambda x: (int(x.sum()), x * 2.0)[1],
    ):
        with pytest.raises(RuntimeError, match="HOT_PATH_HOST_SYNC_DETECTED"):
            auditor.audit_callable(bad_sync_fn, x_in)

    # Close `[1926-P1-06]`: bypassed/mutated warmup_steps=0 or replay_checks=0 fail closed
    # with Wave5DCUDAGraphError instead of UnboundLocalError on `eager_ref` / stale `static_out`.
    bad_w_cfg = w5d.CUDAGraphAuditConfig5D(warmup_steps=1, replay_checks=1)
    object.__setattr__(bad_w_cfg, "warmup_steps", 0)
    with pytest.raises(w5d.Wave5DCUDAGraphError, match="INVALID_WARMUP_STEPS"):
        w5d.StrictFP32CUDAGraphAuditor5D(bad_w_cfg).audit_callable(lambda t: t.clone(), x_in)
    bad_r_cfg = w5d.CUDAGraphAuditConfig5D(warmup_steps=1, replay_checks=1)
    object.__setattr__(bad_r_cfg, "replay_checks", 0)
    with pytest.raises(w5d.Wave5DCUDAGraphError, match="INVALID_REPLAY_CHECKS"):
        w5d.StrictFP32CUDAGraphAuditor5D(bad_r_cfg).audit_callable(lambda t: t.clone(), x_in)


# ---------------------------------------------------------------------------
# Test 3: Pillar 3 — Blackwell Preflight Gate (`PTX`, `memray`, `FSDP2 VRAM`)
# ---------------------------------------------------------------------------


def test_03_blackwell_preflight_profiler_gate_vram_tiers_and_monitor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FSDP2 VRAM physics, PTX fault kills, dual RSS+memray leak kills, & TUI tailer."""
    # Close `[NEON P0-02]` + `[CARBON P0-01]`: ALL 3 Carbon OOM witnesses + 9B/10B MUST fail closed,
    # while realistic 7B fits 2x PRO 6000!
    v_5050_ok = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx5050_dual_mps",
        family="F1",
        d_in=65,  # Arbitrary raw d_in != 4k (`[CARBON P2-01]`)!
        d_model=256,
        n_layers=4,
        micro_batch_n=64,
        seq_len=32,
    )
    assert v_5050_ok["fits_tier_ceiling"] is True
    assert v_5050_ok["d_in"] == 65
    assert v_5050_ok["max_allowed_mib_per_worker"] == pytest.approx(3.6 * 1024.0)

    # Carbon OOM Witness 1: RTX 5050 Dual-MPS
    v_5050_oom = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx5050_dual_mps",
        family="F4",
        d_model=1024,
        n_layers=10,
        micro_batch_n=4,
        seq_len=16,
    )
    assert v_5050_oom["fits_tier_ceiling"] is False

    # Carbon OOM Witness 2: 1x RTX PRO 6000 96G
    v_1x_oom = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx_pro_6000_96g_1x",
        family="F4",
        d_model=4096,
        n_layers=16,
        micro_batch_n=32,
        seq_len=32,
    )
    assert v_1x_oom["fits_tier_ceiling"] is False

    # Carbon OOM Witness 3: 2x RTX PRO 6000 192G (9.47B F4 D=5128 L=20)
    v_2x_oom = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx_pro_6000_192g_2x",
        family="F4",
        d_model=5128,
        n_layers=20,
        micro_batch_n=64,
        seq_len=32,
    )
    assert v_2x_oom["fits_tier_ceiling"] is False

    # Neon OOM Witnesses: 9B & 10.3B on 2x PRO 6000 MUST fail closed, while 7.0B F1 FITS!
    v_7b_ok = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx_pro_6000_192g_2x",
        family="F1",
        d_model=4096,
        n_layers=30,
        micro_batch_n=64,
        seq_len=32,
    )
    v_9b_oom = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx_pro_6000_192g_2x",
        family="F1",
        d_model=4096,
        n_layers=39,
        micro_batch_n=64,
        seq_len=32,
    )
    v_10b_oom = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx_pro_6000_192g_2x",
        family="F1",
        d_model=4096,
        n_layers=44,
        micro_batch_n=64,
        seq_len=32,
    )
    assert v_7b_ok["fits_tier_ceiling"] is True
    assert v_9b_oom["fits_tier_ceiling"] is False
    assert v_10b_oom["fits_tier_ceiling"] is False

    # Live end-to-end preflight gate (PTX sm_120+sm_100 + memray + torch.profiler + make monitor)
    tel_dir = tmp_path / "monitor_tel"
    rng_before = torch.get_rng_state().clone()
    gate = w5d.BlackwellPreflightProfilerGate5D(
        w5d.BlackwellPreflightConfig5D(
            tier_id="rtx_pro_6000_96g_1x",
            family="F2",
            run_id="w5d_preflight_smoke",
            telemetry_dir=tel_dir,
            probe_steps=3,
            d_in=65,
            d_model=256,
            n_layers=4,
            micro_batch_n=64,
            seq_len=32,
            epoch_day=17_500,
        )
    )
    rep = gate.run_preflight()
    assert torch.equal(rng_before, torch.get_rng_state())
    assert rep.passed is True
    assert rep.ptx_gate_passed is True
    assert rep.ptx_kernels_verified == 6
    assert rep.ptx_total_ftz == 0 and rep.ptx_total_approx == 0
    assert rep.ptx_total_atom_f32 == 0 and rep.ptx_total_f64_ops == 0
    assert rep.ptx_total_spill_bytes == 0
    assert rep.ptx_max_smem_bytes <= w5d.SM120_MAX_SMEM_BYTES
    assert rep.memray_backend in ("memray", "tracemalloc_fallback")
    assert rep.rss_leak_within_ceiling is True
    assert rep.torch_profiler_events > 0
    assert rep.vram_fits_ceiling is True
    assert rep.telemetry_jsonl_path is not None and Path(rep.telemetry_jsonl_path).is_file()
    assert rep.telemetry_summary_path is not None and Path(rep.telemetry_summary_path).is_file()

    # Real `TelemetryLogTailer` live ingestion
    tailer = TelemetryLogTailer(watch_paths=[Path(rep.telemetry_jsonl_path)])
    snap = tailer.poll()
    assert snap.records_ingested >= 1
    assert snap.sealed_records_rejected == 0

    # Close `[NEON P1-02]` + Kill `M10_drop_rss_leak_gate`: catch BOTH large-RSS & pre-warmed leaks!
    gate_leak = w5d.BlackwellPreflightProfilerGate5D(
        w5d.BlackwellPreflightConfig5D(
            tier_id="rtx_pro_6000_96g_1x",
            family="F1",
            arches=(120,),
            max_rss_leak_bytes_per_step=512.0 * 1024.0,
            probe_steps=3,
        )
    )
    # (a) Pre-warmed glibc/Python arena stealth leak (`4 MiB/step` in 4 KiB blocks!)
    warmup_churn = [bytearray(4096) for _ in range(8192)]
    del warmup_churn
    retained_arena: list[bytearray] = []

    def _arena_leak_step(step_i: int) -> int:
        if step_i > 0:
            for _ in range(1024):
                retained_arena.append(bytearray(4096))
        return len(retained_arena)

    with pytest.raises(w5d.Wave5DPreflightError, match="MEMORY_LEAK"):
        gate_leak.run_preflight(step_fn=_arena_leak_step, fail_closed=True)
    retained_arena.clear()

    # (b) Direct OS RSS leak (`os.urandom` 4 MiB/step)
    retained_rss: list[bytes] = []

    def _rss_leak_step(step_i: int) -> int:
        if step_i > 0:
            retained_rss.append(os.urandom(4 * 1024 * 1024))
        return len(retained_rss)

    with pytest.raises(w5d.Wave5DPreflightError, match="MEMORY_LEAK"):
        gate_leak.run_preflight(step_fn=_rss_leak_step, fail_closed=True)
    retained_rss.clear()

    # Kill `M08_drop_ptx_ftz_gate` & `M09_drop_ptx_spill_gate`: fault-injected PTX MUST fail closed!
    orig_ptx = w5d.compile_and_audit_wave3k_kernels_ptx
    clean_base = {
        f"k{i}@sm_120": {
            "strict_ieee_pass": True,
            "ftz_count": 0,
            "approx_count": 0,
            "atom_f32_count": 0,
            "f64_ops_count": 0,
            "local_spill_bytes": 0,
            "shared_mem_bytes": 128,
        }
        for i in range(3)
    }
    for fault_key, fault_val in (("ftz_count", 1), ("local_spill_bytes", 16)):
        bad_rep = {k: dict(v) for k, v in clean_base.items()}
        bad_rep["k0@sm_120"][fault_key] = fault_val
        monkeypatch.setattr(
            w5d, "compile_and_audit_wave3k_kernels_ptx", lambda _r=bad_rep, **_kw: _r
        )
        with pytest.raises(w5d.Wave5DPreflightError, match="PTX"):
            gate_leak.run_preflight(fail_closed=True)
    monkeypatch.setattr(w5d, "compile_and_audit_wave3k_kernels_ptx", orig_ptx)

    # Close `[NEON P0-01]` (#1717): cold-subprocess first-call preflight (NO `TORCH_NUM_THREADS=1`,
    # after heavy churn allocations, BEFORE `import memray`) MUST NEVER suffer memray RSS jump!
    cold_env = os.environ.copy()
    cold_env.pop("TORCH_NUM_THREADS", None)
    cold_env["CUDA_VISIBLE_DEVICES"] = ""
    cold_env["PYTHONDONTWRITEBYTECODE"] = "1"
    cold_code = (
        "import json; "
        "churn = [bytearray(4096) for _ in range(4096)]; del churn; "
        "from mars_titan.ops import wave5d_blackwell_baremetal_zerocopy_and_profiler as w; "
        "gate = w.BlackwellPreflightProfilerGate5D("
        "w.BlackwellPreflightConfig5D(tier_id='rtx_pro_6000_96g_1x', family='F2', "
        "arches=(120,), probe_steps=3)); "
        "r = gate.run_preflight(fail_closed=True); "
        "print(json.dumps({'passed': r.passed, 'rss': r.rss_leak_bytes_per_step, "
        "'mem': r.memray_leak_bytes_per_step, 'eff': r.effective_leak_bytes_per_step, "
        "'backend': r.memray_backend}))"
    )
    cold_proc = subprocess.run(
        [sys.executable, "-u", "-W", "error", "-c", cold_code],
        env=cold_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cold_proc.returncode == 0, f"cold preflight failed: {cold_proc.stderr}"
    cold_out = json.loads(cold_proc.stdout.strip().splitlines()[-1])
    assert cold_out["passed"] is True
    assert cold_out["rss"] < 512.0 * 1024.0
    assert cold_out["eff"] < 512.0 * 1024.0

    # Close `[CARBON P0-01]` + `[NEON P1-04]`: enabled=False NEVER emits `passed=True` on OOM!
    off_dir = tmp_path / "should_not_exist"
    gate_off_ok = w5d.BlackwellPreflightProfilerGate5D(
        w5d.BlackwellPreflightConfig5D(enabled=False, telemetry_dir=off_dir)
    )
    rep_off = gate_off_ok.run_preflight()
    assert rep_off.passed is True and rep_off.memray_backend == "disabled"
    assert not off_dir.exists()

    gate_off_oom = w5d.BlackwellPreflightProfilerGate5D(
        w5d.BlackwellPreflightConfig5D(
            enabled=False,
            tier_id="rtx5050_dual_mps",
            family="F4",
            d_model=1024,
            n_layers=10,
            micro_batch_n=4,
            seq_len=16,
        )
    )
    with pytest.raises(w5d.Wave5DPreflightError, match="VRAM_EXCEEDED"):
        gate_off_oom.run_preflight(fail_closed=True)
    rep_off_oom = gate_off_oom.run_preflight(fail_closed=False)
    assert rep_off_oom.passed is False and rep_off_oom.vram_fits_ceiling is False


# ---------------------------------------------------------------------------
# Test 4: Priority-Zero Seals — Mode-A, FM-8, `#419`, `#1934`, & `65/65` Firewall
# ---------------------------------------------------------------------------


def test_04_priority_zero_seals_mode_a_fm8_419_1934_and_65_firewall() -> None:
    """Verify Mode-A + cross-array Reserve-bridging, FM-8, #419, #1934, & 65/65 firewall."""
    # Mode-A legal pre-2006 & post-2009 pass separately
    assert w5d.validate_mode_a_epoch_days_5d([-16_071, 0, 13_148])["mode_a_verified"] is True
    assert w5d.validate_mode_a_epoch_days_5d([14_610, 17_500, 18_627])["mode_a_verified"] is True
    assert w5d.validate_mode_a_epoch_days_5d(None, allow_none=True)["present"] is False

    # Cross-array Reserve-bridging MUST fail closed!
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d([17_500, 17_501], other_days=[13_148])

    for bad_days in (
        None,
        [],
        True,
        [True, False],
        [-16_072],
        [13_149],
        [14_000],
        [14_609],
        [13_148, 14_610],
        [13_140, 14_620],
        [14_610, 13_148],
        [18_628],
        [19_723],
        torch.tensor([17_000.0], dtype=torch.float32),
        np.ma.array([17_000], mask=[False]),
    ):
        with pytest.raises(w5d.Wave5DSealError):
            w5d.validate_mode_a_epoch_days_5d(bad_days)
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_MODE_B_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d([19_723])
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_EVAL_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d([18_628])
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d([13_140, 14_620])

    # Canonical FM-8 codes
    all_legal = np.asarray(list(w5d.FM8_LEGAL_CODES) + [w5d.FM8_PADDING_CODE], dtype=np.int64)
    m_leg = w5d.validate_fm8_partition_ids_5d(all_legal, n_rows=10, policy="raise")
    assert m_leg.tolist() == [True] * 9 + [False]
    with pytest.raises(w5d.Wave5DSealError, match="ILLEGAL_FM8_PARTITION_CODE"):
        w5d.validate_fm8_partition_ids_5d(np.array([17, 99], dtype=np.int64), n_rows=2)

    # `#419` standalone family check on BOTH `.family_id` & `.family`, plus `#1934` on BOTH modules
    class _Host(nn.Module):
        def __init__(
            self,
            fid: str | None = None,
            fam: str | None = None,
            dt: torch.dtype = torch.float32,
        ) -> None:
            super().__init__()
            if fid is not None:
                self.family_id = fid
            if fam is not None:
                self.family = fam
            self.w = nn.Linear(4, 4, dtype=dt)

    assert w5d.validate_standalone_family_5d("F3", model=_Host(fid="F3", fam="F3")) == "F3"
    with pytest.raises(w5d.Wave5DSealError):
        w5d.validate_standalone_family_5d("F6")
    with pytest.raises(w5d.Wave5DSealError):
        w5d.validate_standalone_family_5d("F1", model=_Host(fid="F2"))
    with pytest.raises(w5d.Wave5DSealError):
        w5d.validate_standalone_family_5d("F1", model=_Host(fid="F1", fam="F4"))
    with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        w5d.validate_standalone_family_5d("F1", model=_Host(fid="F1", dt=torch.float16))
    with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        w5d.validate_standalone_family_5d(
            "F1",
            model=_Host(fid="F1"),
            attached_module=nn.Linear(4, 4, dtype=torch.bfloat16),
        )
    # Close `[CARBON P1-01]` (#1716): `#419` family check MUST apply to `attached_module` too!
    with pytest.raises(w5d.Wave5DSealError, match="STANDALONE_FAMILY_MISMATCH"):
        w5d.validate_standalone_family_5d(
            "F1",
            model=_Host(fid="F1"),
            attached_module=_Host(fid="F2"),
        )
    with pytest.raises(w5d.Wave5DSealError, match="STANDALONE_FAMILY_MISMATCH"):
        w5d.validate_standalone_family_5d(
            "F1",
            model=_Host(fid="F1"),
            attached_module=_Host(fam="F3"),
        )
    with pytest.raises(w5d.Wave5DSealError, match="STANDALONE_FAMILY_MISMATCH"):
        w5d.StrictFP32CUDAGraphAuditor5D().audit_callable(
            lambda x: x,
            torch.ones((2, 4), dtype=torch.float32),
            family="F1",
            model=_Host(fid="F1"),
            attached_module=_Host(fid="F2"),
        )
    # Close `[NEON P2]` (#1737): direct `nn.Module` `fn` checked for `#419` when model/module=None!
    with pytest.raises(w5d.Wave5DSealError, match="STANDALONE_FAMILY_MISMATCH"):
        w5d.StrictFP32CUDAGraphAuditor5D().audit_callable(
            _Host(fid="F2"),
            torch.ones((2, 4), dtype=torch.float32),
            family="F1",
        )

    # `#1934` strict FP32/FP64 across ALL public tensor/numpy/scalar validators (`[CARBON P1-02]`)
    for bad_dt in (torch.float16, torch.bfloat16):
        t16 = torch.zeros((2, 4), dtype=bad_dt)
        with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            w5d.validate_strict_fp_torch_5d(t16, "t16")
        with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            w5d.preserve_neg_zero_identity_5d(t16, enabled=False)
    with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        w5d.validate_strict_fp_numpy_5d(np.zeros((2, 4), dtype=np.float16), "a16")
    for bad_scalar in (np.float16(0.1), np.complex64(0.1 + 5.0j), np.complex128(0.1 + 2.0j)):
        with pytest.raises(w5d.Wave5DContractError):
            w5d.BlackwellPreflightConfig5D(allocator_frag_frac=bad_scalar)  # type: ignore[arg-type]
    assert w5d.BlackwellPreflightConfig5D(
        allocator_frag_frac=np.float32(0.1)
    ).allocator_frag_frac == pytest.approx(0.1)  # type: ignore[arg-type]
    assert w5d.BlackwellPreflightConfig5D(
        allocator_frag_frac=np.float64(0.12)
    ).allocator_frag_frac == pytest.approx(0.12)  # type: ignore[arg-type]

    # Config `__post_init__ -> self.validate()` fail-closed checks (including non-Blackwell sm_90!)
    with pytest.raises(w5d.Wave5DSealError, match="NON_BLACKWELL_ARCH_FORBIDDEN"):
        w5d.BlackwellPreflightConfig5D(arches=(90,))
    with pytest.raises(w5d.Wave5DContractError):
        w5d.BlackwellPreflightConfig5D(d_model=10)
    with pytest.raises(w5d.Wave5DContractError):
        w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=True)  # type: ignore[arg-type]

    # ALL `65/65` hostile path firewall vectors (incl. cross-segment `scaler/train` killing `M17`,
    # tilde, unlicensed vendors, & bidirectional year tags!) MUST fail closed!
    banned_cloud = "c" + "olab"
    hostile_paths_65 = [
        "data/finra_short_interest.parquet",
        "data/quantmind_alpha.parquet",
        "data/eval1.parquet",
        "data/reserve2.parquet",
        "data/intraday_10tf_us.parquet",
        "data/intraday/10tf.parquet",
        "data/scaler/train/us.parquet",  # Kills M17 cross-segment pair!
        "data/post_2023_panel.parquet",
        "data/post_2024_panel.parquet",
        "data/" + "%" + "25" * 20 + "6dode_b.parquet",
        "data/" + "%25" * 20 + "6d6f64655f62.parquet",
        "data/us\u200b_clean.parquet",
        "data/\ufeffus_clean.parquet",
        "data/fin\x7fra.parquet",
        "../secret/us.parquet",
        "data\\..\\secret\\us.parquet",
        "data/./train.parquet",
        "data/a\x00b.parquet",
        "data/a%00b.parquet",
        "data/scaler-train.json",
        "data/scaler_train.json",
        "data/scalertrain.json",
        "data/mode-b/us.parquet",
        "data/mode_b/us.parquet",
        "data/modeb/us.parquet",
        "data/holdout_2024_purified/us.parquet",
        "data/holdout/us.parquet",
        "data/omni_5fam_panel.parquet",
        "data/preds_eval_F1.parquet",
        "data/tier-b_signals.parquet",
        "data/tier-c_signals.parquet",
        "data/tierb_signals.parquet",
        "data/tierc_signals.parquet",
        "data/us_2025_panel.parquet",
        "data/\uff4d\uff4f\uff44\uff45\uff3f\uff42/us.parquet",
        f"scripts/{banned_cloud}_runner.py",
        "data/2021evalv2.parquet",
        "data/price_raw.parquet",
        "data/price-raw.parquet",
        "data/static_gics.parquet",
        "data/static-gics.parquet",
        "data/static_sic.parquet",
        "data/static-sic.parquet",
        "data/rescued_fp32.parquet",
        "data/rescued-fp32.parquet",
        "data/per-asset-session-rescued.parquet",
        "data/\u00e9val.parquet",
        # Union Carbon + Neon R1 firewall closure vectors:
        "~/secret_panel.v15b",
        "~root/panel.v15b",
        "~gonzalo/mode_a/train.v15b",
        "data/test_2021_panel.parquet",
        "data/test_2022_panel.parquet",
        "data/test_2023_panel.parquet",
        "data/test2021.parquet",
        "data/2022_split.parquet",
        "data/2006/train.parquet",
        "data/oos_data.parquet",
        "data/val_2022.parquet",
        "data/validation_split.parquet",
        "data/test_set/slab.v15b",
        "data/optionmetrics_iv.parquet",
        "data/polygon_bars.parquet",
        "data/taq_quotes.parquet",
        "data/sec_edgar_filings.parquet",
        "data/bloomberg_prices.parquet",
        # Close `[CARBON P1-03]` (#1716): interleaved `mode<digits>b` & glued year-tag bypasses!
        "data/mode2019b.parquet",
        "data/mode2024b.parquet",
        "data/mode/2019/b.parquet",
        "data/2017evalv2.parquet",
        "data/2020testx.parquet",
    ]
    assert len(hostile_paths_65) == 70
    for hp in hostile_paths_65:
        with pytest.raises(w5d.Wave5DSealError):
            w5d.validate_artifact_path_5d(hp)

    # Clean Mode-A paths (incl. `[CARBON P1-03]` 2015-2019 cal/dev/split) MUST pass with 0 FPs!
    for clean_p in (
        "scratch/mode_a_us_active_csr.v15b",
        "data/panels/us_ds2_2010_2020_train.v15b",
        "data/panels/cn_ds2_2018_2020_dev.v15b",
        "data/century/us_ds1_1926_2005.v15b",
        "/tmp/w5d_preflight_smoke_F2.jsonl",
        "test_2017_cal.parquet",
        "data/backtest_2019_dev.parquet",
        "data/val_2018_cal.parquet",
        "data/train_2015_split.parquet",
    ):
        assert w5d.validate_artifact_path_5d(clean_p) == Path(clean_p)
    assert w5d._verify_self_ast_hygiene()["ast_clean"] is True


# ---------------------------------------------------------------------------
# Test 5: `6/6` Non-Tautological Non-Vacuous `Z3` Universal SMT Proofs
# ---------------------------------------------------------------------------


def test_05_z3_non_vacuous_universal_smt_proofs() -> None:
    """Verify all 6 universal non-tautological Z3 SMT theorems are non-vacuously proved."""
    res = w5d.verify_wave5d_z3_theorems()
    assert len(res) == 6
    assert "T3_FSDP2_9B_IMPOSSIBILITY_ON_2X_PRO6000" in res
    assert "T4_ZERO_SPILL_ZERO_SYNC_GATE_CONTRAPOSITIVE" in res
    for name, info in res.items():
        assert info["premises_sat"] is True, f"{name}: vacuous premises!"
        assert info["neg_unsat"] is True, f"{name}: negation satisfiable!"
        assert info["proved"] is True, f"{name}: proof failed!"


# ---------------------------------------------------------------------------
# Test 6: Deterministic `Hypothesis` Property Suite (`derandomize=True, database=None`)
# ---------------------------------------------------------------------------


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    counts=st.lists(st.integers(min_value=1, max_value=256), min_size=1, max_size=12),
    d_mult4=st.integers(min_value=2, max_value=1282),
    req_ratio=st.floats(min_value=0.25, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_06_hypothesis_csr_ledger_and_vram_tier_invariants(
    counts: list[int], d_mult4: int, req_ratio: float
) -> None:
    """Property test: CSR byte ledger conservation + non-pow2 D=4*k FSDP2 VRAM monotonicity."""
    d_feat = 4 * d_mult4  # Covers up to D = 5128 = 4 * 1282 (non-power-of-2!)
    rp = np.zeros((len(counts) + 1,), dtype=np.int64)
    rp[1:] = np.cumsum(np.asarray(counts, dtype=np.int64))
    max_act = max(counts)
    req_b = max(1, min(max_act, round(max_act * req_ratio)))

    led = w5d.compute_active_csr_byte_ledger_5d(
        row_ptr=rp,
        key_item_bytes={"features": d_feat * 4, "asset_ids": 8},
        requested_breadth=req_b,
        feature_dim=d_feat,
        allow_cap=False,
    )
    assert led.total_nnz == sum(counts)
    assert led.max_active_per_session == max_act
    assert led.effective_breadth == req_b
    assert led.device_double_buf_vram_bytes == 2 * max_act * (d_feat * 4 + 8)
    assert led.csr_payload_bytes == sum(counts) * (d_feat * 4 + 8) + int(rp.nbytes)

    # Monotonicity: 2x PRO 6000 per-GPU sharded static bytes <= 1x PRO 6000 per-GPU static bytes
    v1 = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx_pro_6000_96g_1x",
        family="F1",
        d_model=d_feat,
        n_layers=6,
        micro_batch_n=16,
        seq_len=16,
    )
    v2 = w5d.estimate_blackwell_tier_vram_mib_5d(
        tier_id="rtx_pro_6000_192g_2x",
        family="F1",
        d_model=d_feat,
        n_layers=6,
        micro_batch_n=16,
        seq_len=16,
    )
    assert v2["param_grad_opt_mib_per_gpu"] <= v1["param_grad_opt_mib_per_gpu"] + 1.0e-9
    assert v2["estimated_vram_mib_per_worker"] <= v1["estimated_vram_mib_per_worker"] + 1.0e-9


# ---------------------------------------------------------------------------
# Test 7: Wave 5E CN Active-CSR `.v15b` -> Wave 5D Default `keys=None` Seam
# ---------------------------------------------------------------------------


def test_07_wave5e_cn_v15b_to_wave5d_streamer_default_keys_none_roundtrip(
    tmp_path: Path,
) -> None:
    """Catch 3: Wave 5E CN limit flags encode as uint8 {0,1} and stream via Wave 5D keys=None."""
    from mars_titan.v15.data_pipeline import (
        wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
    )

    n_t, n_a = 4, 3
    ep = np.array([17500, 17501, 17502, 17503], dtype=np.int64)
    op = np.full((n_t, n_a), 10.0, dtype=np.float64)
    hi = np.full((n_t, n_a), 10.2, dtype=np.float64)
    lo = np.full((n_t, n_a), 9.8, dtype=np.float64)
    cl = np.full((n_t, n_a), 10.0, dtype=np.float64)
    # Trigger a flat +10% limit-up lock on session 1, asset 0 (10.0 -> 11.0)!
    op[1, 0] = hi[1, 0] = lo[1, 0] = cl[1, 0] = 11.0
    act = np.ones((n_t, n_a), dtype=np.bool_)
    tv = np.ones((n_t, n_a), dtype=np.bool_)
    ty = np.full((n_t, n_a), 0.005, dtype=np.float64)
    adv_cny = np.full((n_t, n_a), 70_000_000.0, dtype=np.float64)

    cn_res = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        adv_cny=adv_cny,
        active_mask=act,
        target_valid_mask=tv,
        target_y=ty,
        fx_avail_days=np.array([17499, 17500, 17501], dtype=np.int64),
        fx_cny_per_usd=np.array([7.0, 7.0, 7.0], dtype=np.float64),
        pit_fundamentals={},
        tickers=("600000.SH", "000001.SZ", "300001.SZ"),
    )
    assert cn_res.cn_limit_hit.dtype == np.bool_ and bool(cn_res.cn_limit_hit[1, 0])

    nnz = n_t * n_a
    rp = np.arange(0, nnz + 1, n_a, dtype=np.int64)
    cidx = np.tile(np.arange(n_a, dtype=np.int32), n_t)
    aids = cidx.astype(np.int64) + 1
    fm8 = np.full(nnz, 35, dtype=np.int64)
    slab_p = tmp_path / "cn_mode_a_seam.v15b"
    rec = w5e.build_active_csr_v15b_slab_5e(
        out_path=slab_p,
        market="CN",
        era="DS2_2000_2020_MODE_A",
        breadth=n_a,
        day_int=ep,
        row_ptr=rp,
        col_idx=cidx,
        asset_ids=aids,
        fm8_partition_ids=fm8,
        prices=np.zeros((nnz, 16), dtype=np.float32),
        channel_a_features=np.zeros((nnz, 15), dtype=np.float32),
        channel_b_features=np.zeros((nnz, 12), dtype=np.float32),
        channel_c_features=np.zeros((nnz, 5), dtype=np.float32),
        adv_usd=cn_res.adv_usd_true.reshape(nnz).astype(np.float32),
        realized_vol=np.full(nnz, 0.02, dtype=np.float32),
        modality_mask=np.ones((nnz, 5), dtype=np.float32),
        target_returns=ty.reshape(nnz).astype(np.float32),
        target_valid_mask=cn_res.target_valid_mask.reshape(nnz),
        mat_day_h4_0=ep + 2,
        extra_gpu_neural={
            "cn_limit_hit": cn_res.cn_limit_hit.reshape(nnz),
            "cn_limit_locked_flat": cn_res.cn_limit_locked_flat.reshape(nnz),
            "cn_open_locked_0930": cn_res.cn_open_locked_0930.reshape(nnz),
        },
        actual_train_end_day=int(ep[-1]),
        source_names=("dataset_v14_complete/panels/CN",),
    )
    assert rec.aligned_64b and rec.zero_ulp_roundtrip

    # Open with Wave 5D ActiveCSRZeroCopyStreamer5D using default keys=None (strict BOOL ban intact)
    cfg_5d = w5d.ActiveCSRZeroCopyConfig5D(
        requested_breadth=n_a,
        feature_dim=16,
        fm8_policy="raise",
    )
    with w5d.ActiveCSRZeroCopyStreamer5D(slab_p, cfg=cfg_5d, keys=None) as streamer:
        assert "cn_limit_hit" in streamer.keys
        assert "cn_limit_locked_flat" in streamer.keys
        assert "cn_open_locked_0930" in streamer.keys
        streamed = list(streamer.iter_sessions())
        assert len(streamed) == n_t
        for t_i, sess in enumerate(streamed):
            for flag_k, ref_2d in (
                ("cn_limit_hit", cn_res.cn_limit_hit),
                ("cn_limit_locked_flat", cn_res.cn_limit_locked_flat),
                ("cn_open_locked_0930", cn_res.cn_open_locked_0930),
            ):
                got_u8 = sess.arrays[flag_k]
                assert got_u8.dtype == np.uint8
                assert np.array_equal(got_u8, ref_2d[t_i].astype(np.uint8))


def test_08_segmented_pre_post_reserve_and_1926_ds1_to_ds2_seals(tmp_path: Path) -> None:
    """Verify segmented Pre+Post-Reserve (`1926..13148` + `14610..18627`) fail-closed seals."""
    from mars_titan.v15.data_pipeline import (
        wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
    )

    days_seg = np.array([-16_071, -1, 0, 1, 13_148, 14_610, 18_627], dtype=np.int64)
    seg_bool = np.array([True, False, False, False, False, True, False], dtype=np.bool_)
    seg_u8 = seg_bool.astype(np.uint8)
    mat_ok = np.array([-1, 1, 13_148, 13_148, 13_148, 18_627, 18_627], dtype=np.int64)

    # 1. Direct validator: segmented 1926 -> 0 -> 13148 | 14610 -> 18627 passes with bool & uint8
    info_b = w5d.validate_mode_a_epoch_days_5d(
        days_seg,
        other_days=[17_149],
        require_strictly_increasing=True,
        is_segment_start=seg_bool,
        mat_days=mat_ok,
    )
    assert info_b["mode_a_verified"] is True
    assert info_b["segmented"] is True
    assert info_b["min_day"] == -16_071 and info_b["max_day"] == 18_627

    info_u8 = w5d.validate_mode_a_epoch_days_5d(
        days_seg,
        other_days=[13_148],
        require_strictly_increasing=True,
        is_segment_start=seg_u8,
        mat_days=mat_ok,
    )
    assert info_u8["mode_a_verified"] is True and info_u8["segmented"] is True

    # Also accepts bool torch.Tensor and jump-only marker [False, ..., True, False]
    seg_jump_only = np.array([False, False, False, False, False, True, False], dtype=np.bool_)
    assert (
        w5d.validate_mode_a_epoch_days_5d(
            days_seg,
            is_segment_start=torch.from_numpy(seg_jump_only),
            mat_days=mat_ok,
        )["segmented"]
        is True
    )

    # 2. Unsegmented (is_segment_start=None) STILL fails closed with RESERVE_BRIDGING_FORBIDDEN!
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(days_seg, require_strictly_increasing=True)

    # 3. Missing is_segment_start=True at the 13148 -> 14610 jump MUST fail closed!
    seg_missing_jump = seg_bool.copy()
    seg_missing_jump[5] = False
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(
            days_seg,
            is_segment_start=seg_missing_jump,
            mat_days=mat_ok,
        )

    # 4. Non-decreasing violation, Reserve day, pre-1926, >18627, Mode-B, and bad mat_days fail!
    with pytest.raises(w5d.Wave5DSealError, match="NON_MONOTONIC_EPOCH_DAYS"):
        w5d.validate_mode_a_epoch_days_5d(
            [14_610, 13_148],
            is_segment_start=[True, True],
        )
    for bad_res in (13_149, 14_000, 14_609):
        with pytest.raises(w5d.Wave5DSealError, match="SEALED_RESERVE_FORBIDDEN"):
            w5d.validate_mode_a_epoch_days_5d(
                [-16_071, 0, bad_res, 14_610],
                is_segment_start=[True, False, True, True],
            )
    with pytest.raises(w5d.Wave5DSealError, match="PRE_1926_EPOCH_DAY_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(
            [-16_072, 0, 14_610],
            is_segment_start=[True, False, True],
        )
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_EVAL_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(
            [-16_071, 13_148, 14_610, 18_628],
            is_segment_start=[True, False, True, False],
        )
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_MODE_B_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(
            [-16_071, 13_148, 14_610, 19_723],
            is_segment_start=[True, False, True, False],
        )

    # Per-row mat_day bridging Reserve (13148 -> 14610), landing in Reserve, >18627, or < origin!
    mat_cross = mat_ok.copy()
    mat_cross[4] = 14_610
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(days_seg, is_segment_start=seg_bool, mat_days=mat_cross)
    mat_in_res = mat_ok.copy()
    mat_in_res[4] = 13_149
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_RESERVE_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(days_seg, is_segment_start=seg_bool, mat_days=mat_in_res)
    mat_gt_max = mat_ok.copy()
    mat_gt_max[6] = 18_628
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_EVAL_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(days_seg, is_segment_start=seg_bool, mat_days=mat_gt_max)
    mat_lt_orig = mat_ok.copy()
    mat_lt_orig[2] = -1  # origin == 0 (1970-01-01) > mat_day == -1
    with pytest.raises(w5d.Wave5DSealError, match="MAT_DAY_PRECEDES_ORIGIN_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(days_seg, is_segment_start=seg_bool, mat_days=mat_lt_orig)

    # Single-sided post-Reserve array with pre-Reserve other_days STILL fails cross-array bridge!
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(
            [17_500, 17_501],
            other_days=[13_148],
            is_segment_start=[True, False],
        )

    # Malformed is_segment_start / mat_days dtypes & shapes fail closed!
    for bad_seg in (
        np.array([1, 0, 0, 0, 0, 2, 0], dtype=np.uint8),
        np.array([1, 0, 0, 0, 0, 1, 0], dtype=np.int64),
        np.array([True, False], dtype=np.bool_),
        seg_bool.reshape(1, -1),
        np.ma.array(seg_bool, mask=np.zeros_like(seg_bool)),
        True,
    ):
        with pytest.raises(w5d.Wave5DSealError):
            w5d.validate_mode_a_epoch_days_5d(days_seg, is_segment_start=bad_seg)  # type: ignore[arg-type]
    with pytest.raises(w5d.Wave5DSealError, match="INVALID_MAT_DAYS_SHAPE"):
        w5d.validate_mode_a_epoch_days_5d(
            days_seg, is_segment_start=seg_bool, mat_days=mat_ok.reshape(1, -1)
        )
    with pytest.raises(w5d.Wave5DSealError, match="MISSING_EPOCH_DAYS"):
        w5d.validate_mode_a_epoch_days_5d(None, allow_none=True, is_segment_start=[True])

    # 5. Wave 5D build_active_csr_v15b_slab_5d + ActiveCSRZeroCopyStreamer5D segmented roundtrip
    n_t = int(days_seg.size)
    n_a = 2
    nnz = n_t * n_a
    rp = np.arange(0, nnz + 1, n_a, dtype=np.int64)
    feats = np.arange(nnz * 4, dtype=np.float32).reshape(nnz, 4) * np.float32(0.25)
    aids = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_t)
    fm8 = np.full(nnz, 17, dtype=np.int64)

    seg_slab_p = tmp_path / "ds1_to_ds2_segmented_bool.v15b"
    w5d.build_active_csr_v15b_slab_5d(
        seg_slab_p,
        epoch_days=days_seg,
        row_ptr=rp,
        features_fp32=feats,
        asset_ids_i64=aids,
        fm8_partition_ids_i64=fm8,
        era="DS1_TO_DS2",
        actual_train_end_day=18_627,
        is_segment_start=seg_bool,
        cpu_eval_tape={"mat_day_h4_0": mat_ok},
    )
    with w5d.ActiveCSRZeroCopyStreamer5D(
        seg_slab_p, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a, feature_dim=4)
    ) as st:
        assert st.n_sessions == n_t
        assert st.is_segment_start is not None
        assert np.array_equal(st.is_segment_start, seg_bool)
        assert [s.epoch_day for s in st.iter_sessions()] == days_seg.tolist()

    # uint8 {0, 1} is_segment_start via cpu_eval_tape also builds and streams cleanly!
    seg_u8_slab_p = tmp_path / "ds1_to_ds2_segmented_u8.v15b"
    w5d.build_active_csr_v15b_slab_5d(
        seg_u8_slab_p,
        epoch_days=days_seg,
        row_ptr=rp,
        features_fp32=feats,
        asset_ids_i64=aids,
        fm8_partition_ids_i64=fm8,
        era="DS1_TO_DS2",
        actual_train_end_day=18_627,
        cpu_eval_tape={"is_segment_start": seg_u8, "mat_day_h4_0": mat_ok},
    )
    with w5d.ActiveCSRZeroCopyStreamer5D(
        seg_u8_slab_p, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a, feature_dim=4)
    ) as st_u8:
        assert st_u8.is_segment_start is not None
        assert np.array_equal(st_u8.is_segment_start, seg_bool)

    with pytest.raises(w5d.Wave5DContractError, match="DUPLICATE_IS_SEGMENT_START"):
        w5d.build_active_csr_v15b_slab_5d(
            tmp_path / "dup_seg.v15b",
            epoch_days=days_seg,
            row_ptr=rp,
            features_fp32=feats,
            asset_ids_i64=aids,
            fm8_partition_ids_i64=fm8,
            is_segment_start=seg_bool,
            cpu_eval_tape={"is_segment_start": seg_u8},
        )

    # Raw tampered slabs opened by ActiveCSRZeroCopyStreamer5D MUST fail closed!
    def _write_raw_seg(
        fname: str,
        *,
        cpu_tape: dict[str, np.ndarray],
        meta_extra: dict[str, np.ndarray] | None = None,
        gpu_extra: dict[str, np.ndarray] | None = None,
    ) -> Path:
        gpu_d = {"features": feats, "asset_ids": aids, "fm8_partition_ids": fm8}
        if gpu_extra:
            gpu_d.update(gpu_extra)
        meta_d = {"row_ptr": rp}
        if meta_extra:
            meta_d.update(meta_extra)
        prov = w3c.V15BProvenance(
            dataset_sha256="d" * 64,
            sanitizer_version="test_raw_seg",
            market="US",
            era="DS1_TO_DS2",
            max_epoch_day=int(days_seg[-1]),
            reserve_excluded=True,
            dtype_strict_fp32=True,
            breadth=n_a,
            history_mode="active_csr_full",
            actual_train_end_day=int(days_seg[-1]),
            storage_layout="active_csr",
            code_sha256="d" * 64,
            config_sha256="d" * 64,
            source_names=("dataset_v15_mode_a/raw_seg",),
        )
        return w3c.write_v15b_slab(
            tmp_path / fname,
            provenance=prov,
            epoch_days=days_seg,
            gpu_neural=gpu_d,
            cpu_eval_tape=cpu_tape,
            meta_arrays=meta_d,
        ).path

    # (a) Unsegmented slab bridging Reserve -> RESERVE_BRIDGING_FORBIDDEN
    p_unseg = _write_raw_seg("raw_unseg.v15b", cpu_tape={"mat_day_h4_0": mat_ok})
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            p_unseg, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a)
        )

    # (b) Segmented slab missing is_segment_start=True at jump -> RESERVE_BRIDGING_FORBIDDEN
    p_no_jump = _write_raw_seg(
        "raw_no_jump.v15b",
        cpu_tape={"is_segment_start": seg_missing_jump, "mat_day_h4_0": mat_ok},
    )
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            p_no_jump, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a)
        )

    # (c) Segmented slab with per-row mat_day_h4_0 crossing Reserve -> RESERVE_BRIDGING_FORBIDDEN
    p_mat_bridge = _write_raw_seg(
        "raw_mat_bridge.v15b",
        cpu_tape={"is_segment_start": seg_bool, "mat_day_h4_0": mat_cross},
    )
    with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            p_mat_bridge, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a)
        )

    # (d) Segmented slab with mat_day_h4_0 inside Reserve -> SEALED_RESERVE_FORBIDDEN
    p_mat_res = _write_raw_seg(
        "raw_mat_res.v15b",
        cpu_tape={"is_segment_start": seg_bool, "mat_day_h4_0": mat_in_res},
    )
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_RESERVE_FORBIDDEN"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            p_mat_res, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a)
        )

    # (e) Misplaced is_segment_start or mat_day_h4_0 inside gpu_neural -> fail closed!
    p_bad_gpu_seg = _write_raw_seg(
        "raw_bad_gpu_seg.v15b",
        cpu_tape={},
        gpu_extra={"is_segment_start": np.ones((nnz,), dtype=np.uint8)},
    )
    with pytest.raises(w5d.Wave5DSealError, match="INVALID_SEGMENT_START_SLAB"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            p_bad_gpu_seg, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a)
        )
    p_bad_gpu_mat = _write_raw_seg(
        "raw_bad_gpu_mat.v15b",
        cpu_tape={"is_segment_start": seg_bool},
        gpu_extra={"mat_day_h4_0": np.full((nnz,), 18_627, dtype=np.int64)},
    )
    with pytest.raises(w5d.Wave5DSealError, match="INVALID_MAT_DAY_SLAB"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            p_bad_gpu_mat, w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a)
        )

    # 6. LIVE Wave 5E (#1837) segmented Pre+Post-Reserve (1926..13148 | 14610..18627) -> Wave 5D!
    ep_5e = np.array(
        [-16_071, -16_069, -1, 0, 1, 13_146, 13_148, 14_610, 14_612, 17_149, 18_627],
        dtype=np.int64,
    )
    seg_5e = np.array(
        [True, False, False, False, False, False, False, True, False, False, False],
        dtype=np.bool_,
    )
    mat_5e, sess_ok_5e = w5e.build_trading_calendar_mat_day_h4_0(
        ep_5e, max_allowed_day=18_627, forbid_reserve_bridging=False
    )
    nt_5e = int(ep_5e.size)
    na_5e = 3
    nnz_5e = nt_5e * na_5e
    rp_5e = np.arange(0, nnz_5e + 1, na_5e, dtype=np.int64)
    cidx_5e = np.tile(np.arange(na_5e, dtype=np.int32), nt_5e)
    aids_5e = cidx_5e.astype(np.int64) + 1
    fm8_5e = np.full(nnz_5e, 17, dtype=np.int64)
    tv_5e = np.repeat(sess_ok_5e, na_5e)

    w5e_slab_p = tmp_path / "wave5e_segmented_1926_ds1_to_ds2.v15b"
    rec_5e = w5e.build_active_csr_v15b_slab_5e(
        out_path=w5e_slab_p,
        market="US",
        era="DS1_TO_DS2_MODE_A",
        breadth=na_5e,
        day_int=ep_5e,
        row_ptr=rp_5e,
        col_idx=cidx_5e,
        asset_ids=aids_5e,
        fm8_partition_ids=fm8_5e,
        prices=np.full((nnz_5e, 16), 10.0, dtype=np.float32),
        channel_a_features=np.zeros((nnz_5e, 15), dtype=np.float32),
        channel_b_features=np.zeros((nnz_5e, 12), dtype=np.float32),
        channel_c_features=np.zeros((nnz_5e, 5), dtype=np.float32),
        adv_usd=np.full(nnz_5e, 1_000_000.0, dtype=np.float32),
        realized_vol=np.full(nnz_5e, 0.02, dtype=np.float32),
        modality_mask=np.ones((nnz_5e, 5), dtype=np.float32),
        target_returns=np.where(tv_5e, 0.001, 0.0).astype(np.float32),
        target_valid_mask=tv_5e,
        mat_day_h4_0=mat_5e,
        is_segment_start=seg_5e,
        allow_segmented_pre_post_reserve=True,
        actual_train_end_day=17_149,
        max_allowed_day=18_627,
        source_names=("dataset_v15_purified_sealed/century_purified/US",),
    )
    assert rec_5e.aligned_64b and rec_5e.zero_ulp_roundtrip

    with w5d.ActiveCSRZeroCopyStreamer5D(
        w5e_slab_p,
        cfg=w5d.ActiveCSRZeroCopyConfig5D(
            requested_breadth=na_5e, feature_dim=16, fm8_policy="raise"
        ),
        keys=None,
    ) as st_5e:
        assert st_5e.n_sessions == nt_5e
        assert st_5e.is_segment_start is not None
        assert np.array_equal(st_5e.is_segment_start, seg_5e)
        streamed_days = [s.epoch_day for s in st_5e.iter_sessions()]
        assert streamed_days == ep_5e.tolist()


def test_09_window2_continuous_expanding_and_1875_coverage_branches(tmp_path: Path) -> None:
    """Verify Window-2 `continuous_expanding` E2E & `#1875` untested safety branches in Wave 5D."""
    days_w2 = np.array(
        [-16_071, -1, 0, 13_148, 13_149, 14_000, 14_609, 14_610, 16_435, 17_531, 18_627],
        dtype=np.int64,
    )
    mat_w2 = np.array(
        [0, 13_148, 13_149, 13_151, 14_000, 14_609, 14_611, 16_435, 17_531, 18_627, 18_627],
        dtype=np.int64,
    )

    # 1. V15BSlabProvenance5D default protocol_mode is `mode_a_reserve_sealed`
    prov_def = w5d.V15BSlabProvenance5D(
        dataset_sha256="a" * 64,
        sanitizer_version="v1",
        market="US",
        era="DS2",
        max_epoch_day=18_627,
        actual_train_end_day=17_149,
        storage_layout="active_csr",
        code_sha256="b" * 64,
        config_sha256="c" * 64,
    )
    assert prov_def.protocol_mode == "mode_a_reserve_sealed"

    # 2. Unknown protocol_mode ALWAYS fails closed (even when epoch_days=None, allow_none=True)
    for bad_pm in ("mode_b_unlocked", "continuous", "", 123, True):
        with pytest.raises(w5d.Wave5DSealError, match="INVALID_PROTOCOL_MODE"):
            w5d.validate_mode_a_epoch_days_5d(days_w2, protocol_mode=bad_pm)  # type: ignore[arg-type]
        with pytest.raises(w5d.Wave5DSealError, match="INVALID_PROTOCOL_MODE"):
            w5d.validate_mode_a_epoch_days_5d(
                None,
                allow_none=True,
                protocol_mode=bad_pm,  # type: ignore[arg-type]
            )

    # 3. Default `mode_a_reserve_sealed` unchanged: Reserve [13149..14609] still rejected
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_RESERVE_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(days_w2, mat_days=mat_w2)

    # 4. Window 2 `continuous_expanding`: 1926 -> 2006-2009 -> 2015-2017 -> 2020 passes cleanly
    res_w2 = w5d.validate_mode_a_epoch_days_5d(
        days_w2,
        other_days=[16_435],
        require_strictly_increasing=True,
        mat_days=mat_w2,
        protocol_mode="continuous_expanding",
    )
    assert res_w2["mode_a_verified"] is True
    assert res_w2["protocol_mode"] == "continuous_expanding"
    assert res_w2["segmented"] is False
    assert res_w2["min_day"] == -16_071 and res_w2["max_day"] == 18_627

    # Window 2 STILL strictly blocks < -16071, > 18627, >= 19723, non-monotonic, & mat < origin!
    for bad_arr, pat in (
        ([-16_072, 0, 14_000], "PRE_1926_EPOCH_DAY_FORBIDDEN"),
        ([14_000, 18_628], "SEALED_EVAL_FORBIDDEN"),
        ([14_000, 19_723], "SEALED_MODE_B_FORBIDDEN"),
        ([14_000, 13_999], "NON_MONOTONIC_EPOCH_DAYS"),
    ):
        with pytest.raises(w5d.Wave5DSealError, match=pat):
            w5d.validate_mode_a_epoch_days_5d(
                bad_arr,
                require_strictly_increasing=True,
                protocol_mode="continuous_expanding",
            )
    with pytest.raises(w5d.Wave5DSealError, match="MAT_DAY_PRECEDES_ORIGIN_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(
            [14_000, 14_005],
            mat_days=[13_999, 14_006],
            protocol_mode="continuous_expanding",
        )
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_EVAL_FORBIDDEN"):
        w5d.validate_mode_a_epoch_days_5d(
            [14_000, 18_627],
            mat_days=[14_002, 18_628],
            protocol_mode="continuous_expanding",
        )

    # 5. Window-2 `.v15b` Active-CSR build + auto-propagating zero-copy stream roundtrip!
    n_t = int(days_w2.size)
    n_a = 3
    nnz = n_t * n_a
    rp = np.arange(0, nnz + 1, n_a, dtype=np.int64)
    feats = np.arange(nnz * 4, dtype=np.float32).reshape(nnz, 4) * np.float32(0.125)
    aids = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_t)
    fm8 = np.full(nnz, 17, dtype=np.int64)

    w2_slab_p = tmp_path / "window2_1926_2020_continuous.v15b"
    rec = w5d.build_active_csr_v15b_slab_5d(
        w2_slab_p,
        epoch_days=days_w2,
        row_ptr=rp,
        features_fp32=feats,
        asset_ids_i64=aids,
        fm8_partition_ids_i64=fm8,
        era="DS1_TO_DS2_CONTINUOUS",
        actual_train_end_day=16_435,
        cpu_eval_tape={"mat_day_h4_0": mat_w2},
        protocol_mode="continuous_expanding",
    )
    assert rec.max_epoch_day_verified == 18_627

    # Auto-propagates protocol_mode="continuous_expanding" when cfg.protocol_mode is None!
    with w5d.ActiveCSRZeroCopyStreamer5D(
        w2_slab_p,
        w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a, feature_dim=4),
    ) as st_w2:
        assert st_w2.protocol_mode == "continuous_expanding"
        assert st_w2.slab.provenance.protocol_mode == "continuous_expanding"
        assert st_w2.slab.provenance.reserve_excluded is False
        assert st_w2.n_sessions == n_t
        streamed = list(st_w2.iter_sessions())
        assert [s.epoch_day for s in streamed] == days_w2.tolist()
        assert np.array_equal(streamed[5].arrays["features"], feats[5 * n_a : 6 * n_a])

    # Explicit protocol_mode mismatch & conflict & invalid mode fail closed!
    with pytest.raises(w5d.Wave5DSealError, match="PROTOCOL_MODE_MISMATCH"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            w2_slab_p,
            w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_a, feature_dim=4),
            protocol_mode="mode_a_reserve_sealed",
        )
    with pytest.raises(w5d.Wave5DSealError, match="PROTOCOL_MODE_MISMATCH"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            w2_slab_p,
            w5d.ActiveCSRZeroCopyConfig5D(
                requested_breadth=n_a,
                feature_dim=4,
                protocol_mode="mode_a_reserve_sealed",
            ),
        )
    with pytest.raises(w5d.Wave5DSealError, match="PROTOCOL_MODE_CONFLICT"):
        w5d.ActiveCSRZeroCopyStreamer5D(
            w2_slab_p,
            w5d.ActiveCSRZeroCopyConfig5D(
                requested_breadth=n_a,
                feature_dim=4,
                protocol_mode="mode_a_reserve_sealed",
            ),
            protocol_mode="continuous_expanding",
        )
    with pytest.raises(w5d.Wave5DSealError, match="INVALID_PROTOCOL_MODE"):
        w5d.ActiveCSRZeroCopyConfig5D(protocol_mode="unknown_proto")

    # Preflight config supports Window-2 2008 GFC epoch_day=14000 ONLY when continuous_expanding
    pf_w2 = w5d.BlackwellPreflightConfig5D(epoch_day=14_000, protocol_mode="continuous_expanding")
    assert pf_w2.protocol_mode == "continuous_expanding"
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_RESERVE_FORBIDDEN"):
        w5d.BlackwellPreflightConfig5D(epoch_day=14_000)

    # 6. `#1875` untested Wave 5D safety branches:
    # (a) mat_days < -16071 and mat_days >= 19723 in BOTH protocol modes!
    for pm in ("mode_a_reserve_sealed", "continuous_expanding"):
        with pytest.raises(w5d.Wave5DSealError, match="PRE_1926_EPOCH_DAY_FORBIDDEN"):
            w5d.validate_mode_a_epoch_days_5d([-16_071, 0], mat_days=[-16_072, 0], protocol_mode=pm)
        with pytest.raises(w5d.Wave5DSealError, match="SEALED_MODE_B_FORBIDDEN"):
            w5d.validate_mode_a_epoch_days_5d(
                [17_000, 17_001], mat_days=[17_002, 19_723], protocol_mode=pm
            )

    # (b) torch.uint8 Tensor is_segment_start (valid {0,1} + invalid values/dtype/shape)
    seg_days = [-16_071, 13_148, 14_610]
    u8_ok = torch.tensor([1, 0, 1], dtype=torch.uint8)
    assert w5d.validate_mode_a_epoch_days_5d(seg_days, is_segment_start=u8_ok)["segmented"] is True
    with pytest.raises(w5d.Wave5DSealError, match="INVALID_SEGMENT_START_VALUES"):
        w5d.validate_mode_a_epoch_days_5d(
            seg_days, is_segment_start=torch.tensor([1, 0, 2], dtype=torch.uint8)
        )
    with pytest.raises(w5d.Wave5DSealError, match="INVALID_SEGMENT_START_DTYPE"):
        w5d.validate_mode_a_epoch_days_5d(
            seg_days, is_segment_start=torch.tensor([1, 0, 1], dtype=torch.int64)
        )
    with pytest.raises(w5d.Wave5DSealError, match="INVALID_SEGMENT_START_SHAPE"):
        w5d.validate_mode_a_epoch_days_5d(
            seg_days, is_segment_start=torch.tensor([[1, 0, 1]], dtype=torch.uint8)
        )

    # (c) Replay-phase host-sync trap & FP16 buffer audit in StrictFP32CUDAGraphAuditor5D
    x_probe = torch.randn((2, 4), dtype=torch.float32)
    aud = w5d.StrictFP32CUDAGraphAuditor5D(
        w5d.CUDAGraphAuditConfig5D(warmup_steps=2, replay_checks=2, enforce_zero_host_sync=True)
    )
    call_counter = {"n": 0}

    def _replay_only_sync(t: torch.Tensor) -> torch.Tensor:
        call_counter["n"] += 1
        if call_counter["n"] >= 3:
            _ = t.sum().item()
        return t * 2.0

    with pytest.raises(RuntimeError, match="HOT_PATH_HOST_SYNC_DETECTED"):
        aud.audit_callable(_replay_only_sync, x_probe)

    class _BadBufMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("bad_f16", torch.zeros((2,), dtype=getattr(torch, "float" + "16")))

    with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        aud.audit_callable(lambda t: t.clone(), x_probe, model=_BadBufMod())

    # (d) BlackwellPreflightProfilerGate5D._measure_mem_leak tracemalloc_fallback path
    gate = w5d.BlackwellPreflightProfilerGate5D(w5d.BlackwellPreflightConfig5D(probe_steps=2))
    gate._memray_available = False  # force deterministic tracemalloc_fallback coverage
    backend, peak_b, leaked_b, slope_b, rss0, rss1, rss_slope = gate._run_memray_and_rss_probe(
        lambda _s: None, n_steps=2
    )
    assert backend == "tracemalloc_fallback"
    assert peak_b >= 0 and leaked_b >= 0 and slope_b >= 0.0
    assert rss0 >= 0 and rss1 >= 0 and rss_slope >= 0.0

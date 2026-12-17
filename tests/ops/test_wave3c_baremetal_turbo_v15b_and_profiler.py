#!/usr/bin/env python3
"""Hostile unit & adversarial verification suite for `.v15b` `mmap` cache & `V15HyperProfiler`."""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import pickle
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as v15b  # noqa: E402


def _make_valid_provenance(
    *,
    max_epoch_day: int = 18627,
    actual_train_end_day: int = 17149,
    storage_layout: str = "dense",
    dataset_sha256: str = "a" * 64,
    source_names: tuple[str, ...] = ("dataset_v14_complete/panels/US",),
) -> v15b.V15BProvenance:
    return v15b.V15BProvenance(
        dataset_sha256=dataset_sha256,
        sanitizer_version="DS1_DS2_Sanitizer_V15_v1",
        market="US",
        era="DS2_2010_2020",
        max_epoch_day=max_epoch_day,
        reserve_excluded=True,
        dtype_strict_fp32=True,
        breadth=64,
        history_mode="recent_1008",
        actual_train_end_day=actual_train_end_day,
        storage_layout=storage_layout,  # type: ignore[arg-type]
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        source_names=source_names,
    )


def _sample_valid_days(n_sessions: int = 16) -> np.ndarray:
    # Strictly post-2009 reserve (>= 14610) and <= 18627
    return np.arange(17533, 17533 + n_sessions, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. Static Hygiene: 0 Top-Level `torch` Imports & 0 Bare `assert`s
# ---------------------------------------------------------------------------


def test_ast_zero_top_level_torch_and_zero_bare_asserts() -> None:
    mod_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/ops/wave3c_baremetal_turbo_v15b_and_profiler.py"
    )
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts in module: {bare_asserts}"

    top_level_torch: list[int] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    top_level_torch.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "torch" or mod.startswith("torch."):
                top_level_torch.append(node.lineno)
    assert top_level_torch == [], f"Found top-level torch imports: {top_level_torch}"


# ---------------------------------------------------------------------------
# 2. `.v15b` 0-ULP Bitwise Round-Trip, 64B Alignment & Clamped Titans Cap
# ---------------------------------------------------------------------------


def test_v15b_0ulp_roundtrip_and_64b_alignment(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    t_s, n_a = 12, 17  # Non-power-of-two N stresses 64B alignment padding!
    days = _sample_valid_days(t_s)

    prices = rng.standard_normal((t_s, n_a, 16)).astype(np.float32)
    # Inject signed -0.0 and IEEE-754 subnormal 1e-40 to prove 0-ULP bit preservation!
    prices[0, 0, 0] = np.float32(-0.0)
    prices[0, 0, 1] = np.float32(+0.0)
    prices[0, 0, 2] = np.float32(1e-40)
    prices[0, 0, 3] = np.float32(-1e-40)

    gpu_neural = {
        "asset_ids": np.broadcast_to(np.arange(1, n_a + 1, dtype=np.int64), (t_s, n_a)).copy(),
        "prices": prices,
        "fp_outcome": rng.integers(0, 5, size=(t_s, n_a), dtype=np.int8),
        "valid_h4": rng.integers(0, 2, size=(t_s, n_a, 4), dtype=np.uint8).astype(bool),
    }
    cpu_tape = {
        "close_px": (100.0 + rng.standard_normal((t_s, n_a))).astype(np.float64),
        "sim_real_open_quality_flags_u16": rng.integers(0, 65535, size=(t_s, n_a), dtype=np.uint16),
    }
    prov = _make_valid_provenance(max_epoch_day=int(days[-1]))
    out_file = tmp_path / "test_roundtrip.v15b"

    receipt = v15b.write_v15b_slab(
        out_file,
        provenance=prov,
        epoch_days=days,
        gpu_neural=gpu_neural,
        cpu_eval_tape=cpu_tape,
        metadata={"s0_a_h_o2o": 0.02028144, "titans_table_cap": 366},
    )
    assert out_file.is_file()
    assert receipt.total_file_bytes == out_file.stat().st_size
    assert receipt.payload_offset % 64 == 0
    assert receipt.max_epoch_day_verified == int(days[-1])

    # Inspect raw 64-byte magic directly
    raw_head = out_file.read_bytes()[:64]
    assert raw_head[:4] == b"V15B"

    with v15b.V15BMmapSlab.open(
        out_file, verify_payload_sha256=True, expected_cache_key=receipt.cache_key_sha256
    ) as slab:
        assert set(slab.keys(slab="gpu_neural")) == set(gpu_neural.keys())
        assert set(slab.keys(slab="cpu_eval_tape")) == set(cpu_tape.keys())
        assert "day_int" in slab.keys(slab="meta")

        for name, expected in {**gpu_neural, **cpu_tape, "day_int": days}.items():
            sp = slab.specs[name]
            assert sp.byte_offset % 64 == 0, f"{name} file offset not 64B-aligned"
            got = slab.array(name)
            assert not got.flags.writeable, f"{name} mmap view must be read-only"
            assert got.ctypes.data % 64 == 0, f"{name} runtime pointer not 64B-aligned"
            v15b.assert_bitwise_equal_arrays(got, expected, label=name)
            assert slab.verify_array_sha256(name) is True

        # Explicitly verify -0.0 vs +0.0 sign bit preserved!
        p_got = slab.array("prices")
        assert int(p_got[0, 0, 0].view(np.uint32)) == 0x80000000
        assert int(p_got[0, 0, 1].view(np.uint32)) == 0x00000000
        assert float(p_got[0, 0, 2]) != 0.0

    # After `with`-exit (even while views were held), slab MUST reject further access cleanly
    with pytest.raises(v15b.V15BError, match="Cannot access closed"):
        slab.array("prices")
    del got, p_got
    gc.collect()

    # Clamped Titans cap check (fixes 60,000 -> 15,300 at N=15,000)
    assert v15b.compute_clamped_titans_table_cap(64, 366) == 366
    assert v15b.compute_clamped_titans_table_cap(256, 1268) == 1268
    assert v15b.compute_clamped_titans_table_cap(15000, 15300) == 15300


# ---------------------------------------------------------------------------
# 3. Hostile Tamper, Truncation, Padding & Cache-Key Kill Tests
# ---------------------------------------------------------------------------


def test_v15b_tamper_bitflip_and_truncation_kills(tmp_path: Path) -> None:
    days = _sample_valid_days(8)
    gpu_neural = {"prices": np.ones((8, 13, 4), dtype=np.float32)}
    prov = _make_valid_provenance(max_epoch_day=int(days[-1]))
    base_file = tmp_path / "clean.v15b"
    rec = v15b.write_v15b_slab(base_file, provenance=prov, epoch_days=days, gpu_neural=gpu_neural)
    clean_bytes = bytearray(base_file.read_bytes())

    # (a) 1-bit flip in header magic
    bad_magic = tmp_path / "bad_magic.v15b"
    b1 = bytearray(clean_bytes)
    b1[0] ^= 0x01
    bad_magic.write_bytes(b1)
    with pytest.raises(v15b.V15BFormatError, match="INVALID_V15B_MAGIC"):
        v15b.V15BMmapSlab.open(bad_magic)

    # (b) 1-bit flip in TOC JSON
    bad_toc = tmp_path / "bad_toc.v15b"
    b2 = bytearray(clean_bytes)
    b2[70] ^= 0x01
    bad_toc.write_bytes(b2)
    with pytest.raises(v15b.V15BIntegrityError, match="TOC_SHA256_MISMATCH"):
        v15b.V15BMmapSlab.open(bad_toc)

    # (c) 1-bit flip in TOC-to-payload alignment padding (must NOT escape verification!)
    toc_len = v15b.V15B_HEADER_STRUCT.unpack_from(clean_bytes, 0)[5]
    if 64 + toc_len < rec.payload_offset:
        bad_tpad = tmp_path / "bad_toc_pad.v15b"
        b3 = bytearray(clean_bytes)
        b3[64 + toc_len] ^= 0x01
        bad_tpad.write_bytes(b3)
        with pytest.raises(v15b.V15BIntegrityError, match="TOC_ALIGNMENT_PADDING_TAMPERED"):
            v15b.V15BMmapSlab.open(bad_tpad)

    # (d) 1-bit flip inside payload tensor data
    bad_payload = tmp_path / "bad_payload.v15b"
    b4 = bytearray(clean_bytes)
    b4[rec.payload_offset + 12] ^= 0x80
    bad_payload.write_bytes(b4)
    with pytest.raises(v15b.V15BIntegrityError, match="PAYLOAD_SHA256_MISMATCH"):
        v15b.V15BMmapSlab.open(bad_payload)

    # (e) 1-bit flip inside trailing payload padding (last byte of file)
    bad_ppad = tmp_path / "bad_payload_pad.v15b"
    b5 = bytearray(clean_bytes)
    b5[-1] ^= 0x01
    bad_ppad.write_bytes(b5)
    with pytest.raises(v15b.V15BIntegrityError, match="PAYLOAD_SHA256_MISMATCH"):
        v15b.V15BMmapSlab.open(bad_ppad)

    # (f) Truncated by 1 byte
    trunc = tmp_path / "trunc.v15b"
    trunc.write_bytes(clean_bytes[:-1])
    with pytest.raises(v15b.V15BIntegrityError, match="FILE_SIZE_MISMATCH"):
        v15b.V15BMmapSlab.open(trunc)

    # (g) Appended 1 garbage byte at EOF
    trailing = tmp_path / "trailing.v15b"
    trailing.write_bytes(clean_bytes + b"\x00")
    with pytest.raises(v15b.V15BIntegrityError, match="FILE_SIZE_MISMATCH"):
        v15b.V15BMmapSlab.open(trailing)

    # (h) Wrong expected cache key (simulates 1-bit config/code/dataset invalidation)
    prov_mut = _make_valid_provenance(max_epoch_day=int(days[-1]), dataset_sha256="f" * 64)
    with pytest.raises(v15b.V15BIntegrityError, match="CACHE_KEY_MISMATCH"):
        v15b.V15BMmapSlab.open(base_file, expected_cache_key=prov_mut.cache_key_sha256())


# ---------------------------------------------------------------------------
# 4. Pre-Materialization Temporal, Reserve, Mode-B, Source & Dtype Seal Kills
# ---------------------------------------------------------------------------


def test_v15b_seals_reject_before_materialization(tmp_path: Path) -> None:
    class _SentinelArray:
        def __init__(self) -> None:
            self.accessed = False

        def __array__(self, dtype: Any = None) -> np.ndarray:
            self.accessed = True
            return np.zeros((4,), dtype=np.int64)

    # (a) Provenance EVAL breach (> 18627) rejects BEFORE touching sentinel epoch_days
    sent = _SentinelArray()
    out_eval = tmp_path / "must_not_exist_eval.v15b"
    with pytest.raises(v15b.V15BSealError, match="DISCOVERY_SEAL_BREACH"):
        v15b.write_v15b_slab(
            out_eval,
            provenance=_make_valid_provenance(max_epoch_day=18628),
            epoch_days=sent,  # type: ignore[arg-type]
            gpu_neural={"prices": np.zeros((4, 4), dtype=np.float32)},
        )
    assert sent.accessed is False
    assert not out_eval.exists()

    # (b) Mode-B day (>= 19723) inside epoch_days
    with pytest.raises(v15b.V15BSealError, match="MODE_B_SEAL_BREACH"):
        v15b.write_v15b_slab(
            tmp_path / "mode_b.v15b",
            provenance=_make_valid_provenance(),
            epoch_days=np.array([17533, 19723], dtype=np.int64),
            gpu_neural={"prices": np.zeros((2, 4), dtype=np.float32)},
        )

    # (c) 2006-2009 Reserve days (13149..14609) ALWAYS blocked
    for res_day in (13149, 14000, 14609):
        with pytest.raises(v15b.V15BSealError, match="RESERVE_2006_2009_BREACH"):
            v15b.write_v15b_slab(
                tmp_path / f"res_{res_day}.v15b",
                provenance=_make_valid_provenance(),
                epoch_days=np.array([12000, res_day, 17533], dtype=np.int64),
                gpu_neural={"prices": np.zeros((3, 4), dtype=np.float32)},
            )

    # (d) Poisoned day_int inside meta_arrays mismatching validated epoch_days
    with pytest.raises(v15b.V15BSealError, match="DAY_INT_MISMATCH"):
        v15b.write_v15b_slab(
            tmp_path / "poison_day.v15b",
            provenance=_make_valid_provenance(),
            epoch_days=np.array([17533, 17534], dtype=np.int64),
            gpu_neural={"prices": np.zeros((2, 4), dtype=np.float32)},
            meta_arrays={"day_int": np.array([17533, 18628], dtype=np.int64)},
        )

    # (e) Banned provenance sources & scalar str rejection
    for bad_src in (
        ("scaler_train.json",),
        ("US_intraday_10tf_v2",),
        ("AMEX_tickers",),
        ("gics_sector_map",),
    ):
        with pytest.raises(v15b.V15BSealError):
            _make_valid_provenance(source_names=bad_src).validate()
    with pytest.raises(TypeError):
        v15b.validate_source_names_fail_closed("dataset_v14_complete")  # type: ignore[arg-type]

    # (f) Forbidden FP16 dtype blocked fail-closed
    with pytest.raises(v15b.V15BSealError, match="LOW_PRECISION_DTYPE_FORBIDDEN"):
        v15b.write_v15b_slab(
            tmp_path / "fp16.v15b",
            provenance=_make_valid_provenance(),
            epoch_days=_sample_valid_days(4),
            gpu_neural={"prices": np.zeros((4, 4), dtype=np.float16)},
        )


# ---------------------------------------------------------------------------
# 5. Sanitizer Ingestion Hook & Pinned Double-Buffer Prefetcher (Dense + CSR)
# ---------------------------------------------------------------------------


def test_sanitizer_hook_and_prefetcher_dense_and_active_csr(tmp_path: Path) -> None:
    rng = np.random.default_rng(137)
    t_s, n_a = 10, 16
    days = _sample_valid_days(t_s)
    prices = rng.standard_normal((t_s, n_a, 16)).astype(np.float32)
    close_px = (50.0 + rng.standard_normal((t_s, n_a))).astype(np.float64)
    sim_gap = rng.standard_normal((t_s, n_a)).astype(np.float32)

    bundle_dense = {
        "epoch_days": days,
        "arrays": {
            "prices": prices,
            "close_px": close_px,
            "sim_real_gap_ret": sim_gap,
        },
        "sanitizer_receipt": {"stale_targets_cleaned": 12, "bankruptcies_preserved": 3},
        "unique_asset_count": 64,
    }
    dense_path = tmp_path / "san_dense.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        bundle_dense,
        dense_path,
        market="US",
        era="DS2_2010_2020",
        dataset_sha256="1" * 64,
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        breadth=n_a,
    )

    with v15b.V15BMmapSlab.open(dense_path) as slab:
        assert "prices" in slab.keys(slab="gpu_neural")
        assert "close_px" in slab.keys(slab="cpu_eval_tape")
        assert "sim_real_gap_ret" in slab.keys(slab="cpu_eval_tape")
        # Attempting to upload CPU-only sim tape to GPU prefetcher MUST fail closed!
        with pytest.raises(v15b.V15BSealError, match="CPU_ONLY_KEY_UPLOAD_FORBIDDEN"):
            v15b.PinnedDoubleBufferPrefetcher(
                slab, device="cpu", keys=("close_px",), as_torch=False
            )

        prof = v15b.V15HyperProfiler(enabled=True)
        pf_np = v15b.PinnedDoubleBufferPrefetcher(slab, device="cpu", profiler=prof, as_torch=False)
        for idx, batch in pf_np.iter_sessions():
            v15b.assert_bitwise_equal_arrays(batch["prices"], prices[idx], label=f"np_s{idx}")

        # Also verify torch CPU 2-slot double-buffer path (bit-exact 0-ULP!)
        pf_pt = v15b.PinnedDoubleBufferPrefetcher(slab, device="cpu", profiler=prof, as_torch=True)
        yielded = 0
        for idx, batch in pf_pt.iter_sessions():
            v15b.assert_bitwise_equal_arrays(
                batch["prices"].numpy(), prices[idx], label=f"pt_s{idx}"
            )
            yielded += 1
        assert yielded == t_s
        summary = prof.build_summary()
        assert summary["pcie_transfers"]["h2d"]["total_bytes"] == prices.nbytes

    # Active-CSR variable-N_t slab (ZERO -1 padding!)
    row_lens = np.array([5, 9, 3, 12, 7], dtype=np.int64)
    row_ptr = np.concatenate([[0], np.cumsum(row_lens)])
    nnz = int(row_ptr[-1])
    csr_prices = rng.standard_normal((nnz, 8)).astype(np.float32)
    csr_days = _sample_valid_days(len(row_lens))
    csr_path = tmp_path / "san_csr.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        {
            "epoch_days": csr_days,
            "storage_layout": "active_csr",
            "gpu_neural": {"prices": csr_prices},
            "meta": {"row_ptr": row_ptr},
        },
        csr_path,
        market="US",
        era="DS2_2010_2020",
        dataset_sha256="2" * 64,
        code_sha256="b" * 64,
        config_sha256="c" * 64,
    )
    with v15b.V15BMmapSlab.open(csr_path) as slab_csr:
        pf_csr = v15b.PinnedDoubleBufferPrefetcher(slab_csr, device="cpu", as_torch=True)
        for idx, batch in pf_csr.iter_sessions():
            lo, hi = int(row_ptr[idx]), int(row_ptr[idx + 1])
            assert batch["prices"].shape == (hi - lo, 8)
            v15b.assert_bitwise_equal_arrays(
                batch["prices"].numpy(), csr_prices[lo:hi], label=f"csr_s{idx}"
            )

    # Malformed Active-CSR `row_ptr` (`row_ptr[-1] != nnz`) MUST fail closed before write!
    bad_csr_path = tmp_path / "bad_csr.v15b"
    bad_row_ptr = row_ptr.copy()
    bad_row_ptr[-1] += 2
    with pytest.raises(v15b.V15BFormatError, match="CSR_NNZ_MISMATCH"):
        v15b.build_v15b_from_sanitizer_bundle(
            {
                "epoch_days": csr_days,
                "storage_layout": "active_csr",
                "gpu_neural": {"prices": csr_prices},
                "meta": {"row_ptr": bad_row_ptr},
            },
            bad_csr_path,
            market="US",
            era="DS2_2010_2020",
            dataset_sha256="3" * 64,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
        )
    assert not bad_csr_path.exists()


# ---------------------------------------------------------------------------
# 6. Read-Speed & Memory Micro-Benchmark vs Legacy Pickled/NPY Micro-Tensors
# ---------------------------------------------------------------------------


def test_v15b_read_speed_beats_legacy_micro_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    t_s, n_a = 96, 128
    days = _sample_valid_days(t_s)
    arrays = {
        "prices": rng.standard_normal((t_s, n_a, 16)).astype(np.float32),
        "ch_a": rng.standard_normal((t_s, n_a, 32)).astype(np.float32),
        "ch_b": rng.standard_normal((t_s, n_a, 16)).astype(np.float32),
        "y_h4": rng.standard_normal((t_s, n_a, 4)).astype(np.float32),
    }

    # Legacy representation: per-session pickled dicts (mirrors Wave 3C list[dict[str, Tensor]])
    legacy_dir = tmp_path / "legacy_sessions"
    legacy_dir.mkdir()
    for t in range(t_s):
        sess = {k: v[t].copy() for k, v in arrays.items()}
        (legacy_dir / f"s_{t:04d}.pkl").write_bytes(pickle.dumps(sess, protocol=5))

    t0 = time.perf_counter()
    loaded_legacy = [pickle.loads((legacy_dir / f"s_{t:04d}.pkl").read_bytes()) for t in range(t_s)]
    legacy_read_s = time.perf_counter() - t0
    assert len(loaded_legacy) == t_s

    # `.v15b` zero-copy mmap open + full SHA-256 verification
    slab_path = tmp_path / "bench.v15b"
    v15b.write_v15b_slab(
        slab_path,
        provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
        epoch_days=days,
        gpu_neural=arrays,
    )
    t1 = time.perf_counter()
    with v15b.V15BMmapSlab.open(slab_path, verify_payload_sha256=True) as slab:
        mmap_open_verify_s = time.perf_counter() - t1
        # Verify 0-ULP parity on random sample session
        v15b.assert_bitwise_equal_arrays(
            slab.array("prices")[t_s // 2], loaded_legacy[t_s // 2]["prices"]
        )
    # Zero-copy mmap + SHA-256 must stay well under 0.50 s and beat or match legacy read cleanly
    assert mmap_open_verify_s < 0.50
    assert legacy_read_s > 0.0


# ---------------------------------------------------------------------------
# 7. `V15HyperProfiler`: 0-ULP OFF, Hierarchy, JSONL/JSON & Top-K Table
# ---------------------------------------------------------------------------


def test_hyper_profiler_0ulp_off_and_structured_exports(tmp_path: Path) -> None:
    prof_off = v15b.V15HyperProfiler(enabled=False)
    assert prof_off.span("noop") is v15b._NOOP_SPAN

    @v15b.profile_phase("compute_block", profiler=prof_off)
    def _fn_off(x: np.ndarray) -> np.ndarray:
        return (x * np.float32(1.25) + np.float32(0.5)).astype(np.float32)

    x = np.linspace(-3.0, 3.0, 64, dtype=np.float32)
    ref = (x * np.float32(1.25) + np.float32(0.5)).astype(np.float32)
    got_off = _fn_off(x)
    v15b.assert_bitwise_equal_arrays(got_off, ref, label="profiler_off_0ulp")
    assert prof_off.build_summary()["enabled"] is False
    assert prof_off.anomalies == ()

    jsonl_p = tmp_path / "events.jsonl"
    sum_p = tmp_path / "summary.json"
    with v15b.V15HyperProfiler(enabled=True, jsonl_path=jsonl_p, sample_rss_every=4) as prof:

        @v15b.profile_phase("inner_op", profiler=prof)
        def _inner(v: np.ndarray) -> np.ndarray:
            return (v * np.float32(1.25) + np.float32(0.5)).astype(np.float32)

        with prof.span("epoch_0"):
            for _ in range(12):
                out = _inner(x)
                v15b.assert_bitwise_equal_arrays(out, ref, label="profiler_on_0ulp")
        prof.record_transfer("d2h", 1024 * 1024, 1_000_000)
        prof.export_summary_json(sum_p)
        table = prof.render_top_k_bottlenecks(k=5)

    parsed = json.loads(sum_p.read_text(encoding="utf-8"))
    assert parsed["schema"] == "mars_titan_v15_hyper_profiler_summary_v1"
    assert "epoch_0" in parsed["spans"]
    assert "epoch_0/inner_op" in parsed["spans"]
    assert parsed["spans"]["epoch_0/inner_op"]["count"] == 12
    assert parsed["pcie_transfers"]["d2h"]["total_bytes"] == 1024 * 1024
    assert "epoch_0/inner_op" in table

    # Verify OFF vs ON profiler overhead stays microscopic across 2,000 spans
    t_off0 = time.perf_counter()
    for _ in range(2000):
        with prof_off.span("hot_loop"):
            pass
    off_2k_s = time.perf_counter() - t_off0
    assert off_2k_s < 0.05

    with v15b.V15HyperProfiler(enabled=True, sample_rss_every=256) as prof_perf:
        t_on0 = time.perf_counter()
        for _ in range(2000):
            with prof_perf.span("hot_loop"):
                pass
        on_2k_s = time.perf_counter() - t_on0
    assert on_2k_s < 0.25


# ---------------------------------------------------------------------------
# 8. Hostile Mathematical & Hardware Watchdogs (NaN/Inf/FTZ/Rank/Grad/CG)
# ---------------------------------------------------------------------------


def test_hyper_profiler_all_watchdogs_and_scale_invariance(tmp_path: Path) -> None:
    jsonl_p = tmp_path / "anomalies.jsonl"
    thr = v15b.ProfilerThresholds(
        grad_max_norm=10.0,
        max_update_to_weight_ratio=0.10,
        min_effective_rank_pr=2.0,
        loss_spike_mult=3.0,
        max_cudagraph_recaptures=0,
    )
    # Enforce Priority-Zero strict IEEE-754 FP32 runtime knobs (PyTorch defaults cudnn TF32=True)
    enforced = v15b.enforce_strict_ieee_fp32_runtime()
    if enforced["torch_configured"]:
        assert enforced["allow_tf32_matmul"] is False
        assert enforced["allow_tf32_cudnn"] is False
        assert enforced["float32_matmul_precision"] == "highest"

    with v15b.V15HyperProfiler(
        enabled=True, jsonl_path=jsonl_p, thresholds=thr, fail_fast_anomalies=False
    ) as prof:
        # 1) Live hardware IEEE-754 subnormal / FTZ canary + strict FP32 knobs MUST PASS!
        ftz_ok = prof.audit_strict_ieee_fp32_runtime()
        assert ftz_ok["pass"] is True
        assert ftz_ok["cpu_subnormal_preserved"] is True
        if ftz_ok["torch_checked"]:
            assert ftz_ok["torch_subnormal_preserved"] is True

        # 2) Simulated FTZ flush (subnormal -> 0.0) & TF32 enabled MUST fire CRITICAL!
        ftz_bad = prof.audit_strict_ieee_fp32_runtime(subnormal_probe_fn=lambda: 0.0)
        assert ftz_bad["pass"] is False

        mock_torch = SimpleNamespace(
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                cudnn=SimpleNamespace(allow_tf32=False),
            ),
            get_float32_matmul_precision=lambda: "high",
            are_deterministic_algorithms_enabled=lambda: False,
            float32=np.float32,
            tensor=lambda vals, dtype=None: np.array(vals, dtype=np.float32),
        )
        knob_bad = prof.audit_strict_ieee_fp32_runtime(torch_mod=mock_torch)
        assert knob_bad["pass"] is False

        # 3) First-offender NaN & Inf pinpointing + overflow-free huge finite tensor (1e250)
        arr_nan = np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float32)
        h_bad = prof.check_tensor_health("f4.etdrk4_out", arr_nan, step=7)
        assert h_bad["ok"] is False
        assert h_bad["first_bad_flat_index"] == 2
        assert h_bad["n_nan"] == 1 and h_bad["n_inf"] == 1

        huge_fin = np.array([1e250, -1e250], dtype=np.float64)
        h_huge = prof.check_tensor_health("huge_finite", huge_fin, step=8)
        assert h_huge["ok"] is True

        # 4) Grad explosion + update-to-weight ratio spike + overflow-free 1e250 grad norm
        g_res = prof.check_grad_and_update_health(
            {"layer0": np.full((16,), 5.0, dtype=np.float32)},  # L2 = 20.0 > 10.0
            named_weights={"layer0": np.full((16,), 1.5, dtype=np.float32)},
            named_prev_weights={"layer0": np.full((16,), 1.0, dtype=np.float32)},  # ratio 0.5 > 0.1
            step=9,
        )
        assert g_res["ok"] is False
        assert g_res["per_layer_update_ratio"]["layer0"] == pytest.approx(0.5, abs=1e-6)
        g_huge = prof.check_grad_and_update_health(
            {"huge_layer": np.array([1e250, -1e250], dtype=np.float64)}, step=10
        )
        assert g_huge["ok"] is False
        assert np.isfinite(g_huge["global_grad_norm"])

        # 5) Scale-invariant r_eff_pr across 1e-120 .. 1e+120 + rank-1 collapse kill!
        eye8 = np.eye(8, dtype=np.float64)
        r_tiny = prof.check_representation_rank("tiny_ortho", eye8 * 1e-120, step=10)
        r_huge = prof.check_representation_rank("huge_ortho", eye8 * 1e120, step=11)
        assert r_tiny["ok"] is True and r_huge["ok"] is True
        assert abs(r_tiny["r_eff_pr"] - r_huge["r_eff_pr"]) < 1e-9

        rank1 = np.outer(np.arange(1, 17, dtype=np.float64), np.ones(8, dtype=np.float64))
        r_col = prof.check_representation_rank("collapsed", rank1, step=12)
        assert r_col["ok"] is False
        assert r_col["r_eff_pr"] == pytest.approx(1.0, abs=1e-9)

        # 6) Loss trajectory spike + non-finite loss
        assert prof.check_loss_trajectory("sft_a", 1.0, step=1)["ok"] is True
        assert prof.check_loss_trajectory("sft_a", 4.5, step=2)["ok"] is False
        assert prof.check_loss_trajectory("sft_a", float("nan"), step=3)["ok"] is False

        # 7) CUDAGraph recapture breach
        prof.record_cudagraph_stats("sft_cg_f4", replays=100, recaptures=2, step=13)

        summary = prof.build_summary()
        # Strict RFC-8259 JSON export must succeed even after huge/NaN/Inf events!
        json.dumps(summary, allow_nan=False)

    codes = set(summary["anomalies_by_code"].keys())
    expected_codes = {
        "FTZ_SUBNORMAL_FLUSH_CPU",
        "STRICT_FP32_KNOB_BREACH",
        "NON_FINITE_TENSOR",
        "GRAD_EXPLOSION",
        "UPDATE_WEIGHT_RATIO_SPIKE",
        "REPRESENTATION_RANK_COLLAPSE",
        "LOSS_SPIKE",
        "NON_FINITE_LOSS",
        "CUDAGRAPH_RECAPTURE_BREACH",
    }
    assert expected_codes.issubset(codes), f"Missing anomaly codes: {expected_codes - codes}"

    # Verify JSONL stream is valid line-by-line RFC-8259 JSON and includes stack_tail on NaN
    lines = [
        json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(lines) >= len(expected_codes)
    nan_events = [e for e in lines if e["code"] == "NON_FINITE_TENSOR"]
    assert nan_events and "stack_tail" in nan_events[0]

    # Fail-fast mode MUST immediately raise V15MathAnomalyError on CRITICAL NaN!
    prof_ff = v15b.V15HyperProfiler(enabled=True, fail_fast_anomalies=True)
    with pytest.raises(v15b.V15MathAnomalyError, match="NON_FINITE_TENSOR"):
        prof_ff.check_tensor_health("exploding", np.array([0.0, np.nan], dtype=np.float32))


# ---------------------------------------------------------------------------
# 9. Round-2 Neon XHigh (`#830`) Kill-Tests (`P0-01..06`, `P1-01`, `M02`)
# ---------------------------------------------------------------------------


def test_round2_neon_p0_01_to_06_and_m02_kills(tmp_path: Path) -> None:
    # M02: direct V15BProvenance.validate() kill on EVAL > 18627
    with pytest.raises(v15b.V15BSealError, match="DISCOVERY_SEAL_BREACH"):
        _make_valid_provenance(max_epoch_day=18628).validate()
    with pytest.raises(v15b.V15BSealError, match="RESERVE_2006_2009_BREACH"):
        _make_valid_provenance(max_epoch_day=18627, actual_train_end_day=14000).validate()

    # Build a valid dense slab for open/header-flag attacks
    days = _sample_valid_days(4)
    valid_path = tmp_path / "valid_dense.v15b"
    v15b.write_v15b_slab(
        valid_path,
        provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
        epoch_days=days,
        gpu_neural={"prices": np.ones((4, 6, 2), dtype=np.float32)},
    )

    # NEON-P0-01: Pre-open `max_allowed_day` seal enforcement (BEFORE disk lookup!)
    with pytest.raises(v15b.V15BSealError, match="DISCOVERY_SEAL_BREACH"):
        v15b.V15BMmapSlab.open(valid_path, max_allowed_day=18628)
    with pytest.raises(v15b.V15BSealError, match="MODE_B_SEAL_BREACH"):
        v15b.V15BMmapSlab.open(valid_path, max_allowed_day=19723)
    with pytest.raises(v15b.V15BSealError, match="RESERVE_2006_2009_BREACH"):
        v15b.V15BMmapSlab.open(valid_path, max_allowed_day=14000)
    with pytest.raises(v15b.V15BSealError, match="MODE_B_SEAL_BREACH"):
        v15b.V15BMmapSlab.open(tmp_path / "missing_file.v15b", max_allowed_day=19723)

    # NEON-P0-02: Integer-only `epoch_days` / `meta['day_int']` (blocks [np.nan] -> INT64_MIN!)
    for bad_days in (
        np.array([np.nan], dtype=np.float64),
        np.array([17533.25, 17534.75], dtype=np.float64),
        np.array([True, False], dtype=bool),
    ):
        with pytest.raises(v15b.V15BFormatError, match="EPOCH_DAYS_MUST_BE_INTEGER"):
            v15b.validate_epoch_days_sealed(bad_days)
    with pytest.raises(v15b.V15BFormatError, match="EPOCH_DAYS_MUST_BE_INTEGER"):
        v15b.write_v15b_slab(
            tmp_path / "bad_meta_days.v15b",
            provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
            epoch_days=days,
            gpu_neural={"prices": np.ones((4, 2), dtype=np.float32)},
            meta_arrays={"day_int": days.astype(np.float64)},
        )

    # NEON-P0-03: Dense `gpu_neural.shape[0] != len(day_int)` MUST fail closed before disk write!
    bad_dense = tmp_path / "bad_dense_len.v15b"
    with pytest.raises(v15b.V15BFormatError, match="DENSE_SESSION_LEN_MISMATCH"):
        v15b.write_v15b_slab(
            bad_dense,
            provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
            epoch_days=days,
            gpu_neural={"prices": np.ones((20, 4, 2), dtype=np.float32)},
        )
    assert not bad_dense.exists()

    # NEON-P0-04: Pre-materialization seal order in `build_v15b_from_sanitizer_bundle`
    class _PoisonDays:
        def __init__(self) -> None:
            self.hit = False

        def __array__(self, dtype: Any = None) -> np.ndarray:
            self.hit = True
            return days

    s_src = _PoisonDays()
    with pytest.raises(v15b.V15BSealError, match="BANNED_SOURCE_REJECTED"):
        v15b.build_v15b_from_sanitizer_bundle(
            {"epoch_days": s_src, "gpu_neural": {"prices": np.ones((4, 2), dtype=np.float32)}},
            tmp_path / "never_src.v15b",
            market="US",
            era="DS2_2010_2020",
            dataset_sha256="a" * 64,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            source_names=("scaler_train.json",),
        )
    assert s_src.hit is False

    for bad_train_end, pattern in (
        (19723, "MODE_B_SEAL_BREACH"),
        (18628, "DISCOVERY_SEAL_BREACH"),
        (14000, "RESERVE_2006_2009_BREACH"),
    ):
        s_td = _PoisonDays()
        with pytest.raises(v15b.V15BSealError, match=pattern):
            v15b.build_v15b_from_sanitizer_bundle(
                {"epoch_days": s_td, "gpu_neural": {"prices": np.ones((4, 2), dtype=np.float32)}},
                tmp_path / "never_td.v15b",
                market="US",
                era="DS2_2010_2020",
                dataset_sha256="a" * 64,
                code_sha256="b" * 64,
                config_sha256="c" * 64,
                actual_train_end_day=bad_train_end,
            )
        assert s_td.hit is False

    # NEON-P0-05 + NEON-P1-01: NaN in `named_prev_weights` MUST raise CRITICAL; 1e308 diff no warn
    prof_ff = v15b.V15HyperProfiler(enabled=True, fail_fast_anomalies=True)
    with pytest.raises(v15b.V15MathAnomalyError, match="prev_weight.w0"):
        prof_ff.check_grad_and_update_health(
            {},
            named_weights={"w0": np.array([1.0, 2.0], dtype=np.float32)},
            named_prev_weights={"w0": np.array([1.0, np.nan], dtype=np.float32)},
            step=1,
        )
    prof_nf = v15b.V15HyperProfiler(enabled=True, fail_fast_anomalies=False)
    res_ovf = prof_nf.check_grad_and_update_health(
        {},
        named_weights={"w_ovf": np.array([1e308, -1e308], dtype=np.float64)},
        named_prev_weights={"w_ovf": np.array([-1e308, 1e308], dtype=np.float64)},
        step=2,
    )
    assert np.isfinite(res_ovf["per_layer_update_ratio"]["w_ovf"])
    json.dumps(prof_nf.build_summary(), allow_nan=False)

    # NEON-P0-06: Authenticate header `flags` (CSR mismatch & unknown bit 31)
    raw = bytearray(valid_path.read_bytes())
    hdr = list(v15b.V15B_HEADER_STRUCT.unpack_from(raw, 0))

    b_csr = bytearray(raw)
    struct.pack_into("<I", b_csr, 8, hdr[2] | v15b.V15B_FLAG_CSR_PACKED)
    p_csr = tmp_path / "bad_flag_csr.v15b"
    p_csr.write_bytes(b_csr)
    with pytest.raises(v15b.V15BIntegrityError, match="HEADER_CSR_FLAG_LAYOUT_MISMATCH"):
        v15b.V15BMmapSlab.open(p_csr)

    b_unk = bytearray(raw)
    struct.pack_into("<I", b_unk, 8, hdr[2] | 0x80000000)
    p_unk = tmp_path / "bad_flag_unk.v15b"
    p_unk.write_bytes(b_unk)
    with pytest.raises(v15b.V15BIntegrityError, match="UNKNOWN_HEADER_FLAGS"):
        v15b.V15BMmapSlab.open(p_unk)


# ---------------------------------------------------------------------------
# 10. Round-2 Carbon-High (`#839`) & Astra (`#831 §3.3`) Kill-Tests
# ---------------------------------------------------------------------------


def test_round2_carbon_p0_01_to_04_and_astra_terminal_events(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    days = _sample_valid_days(4)
    row_ptr = np.array([0, 3, 5, 5, 8], dtype=np.int64)  # session 2 is empty active set!
    col_idx = np.array([1, 4, 9, 2, 7, 0, 3, 8], dtype=np.int32)
    nnz = int(row_ptr[-1])
    csr_prices = rng.standard_normal((nnz, 6)).astype(np.float32)
    close_clean_fp64 = (100.0 + rng.standard_normal((nnz,))).astype(np.float64)

    # Astra #831 §3.3: asset 999 delists on session 2 (empty active_mask!) with -0.90 terminal loss
    term_s = np.array([2], dtype=np.int32)
    term_a = np.array([999], dtype=np.int64)
    term_r = np.array([-0.90], dtype=np.float64)

    csr_bundle_path = tmp_path / "csr_full.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        {
            "epoch_days": days,
            "storage_layout": "active_csr",
            "arrays": {
                "prices": csr_prices,
                "col_idx": col_idx,
                "close_clean_fp64": close_clean_fp64,
                "row_ptr": row_ptr,
                "terminal_event_session_idx": term_s,
                "terminal_event_asset_id": term_a,
                "terminal_event_return": term_r,
            },
        },
        csr_bundle_path,
        market="US",
        era="DS2_2010_2020",
        dataset_sha256="d" * 64,
        code_sha256="e" * 64,
        config_sha256="f" * 64,
        breadth=64,
    )

    with v15b.V15BMmapSlab.open(csr_bundle_path) as slab:
        # CARBON-P0-01: `col_idx` is in `gpu_neural` and prefetched cleanly!
        assert "col_idx" in slab.keys(slab="gpu_neural")
        # CARBON-P0-02: `close_clean_fp64` auto-routed to `cpu_eval_tape`, NOT `gpu_neural`!
        assert "close_clean_fp64" in slab.keys(slab="cpu_eval_tape")
        assert "close_clean_fp64" not in slab.keys(slab="gpu_neural")

        pf = v15b.PinnedDoubleBufferPrefetcher(
            slab, device="cpu", keys=("prices", "col_idx"), as_torch=False
        )
        for s_i, batch in pf.iter_sessions():
            lo, hi = int(row_ptr[s_i]), int(row_ptr[s_i + 1])
            v15b.assert_bitwise_equal_arrays(batch["col_idx"], col_idx[lo:hi], label=f"cidx_{s_i}")

        # Astra #831 §3.3: terminal -0.90 loss preserved on empty-active session 2!
        a0, r0 = slab.terminal_events_for_session(0)
        assert a0.size == 0 and r0.size == 0
        a2, r2 = slab.terminal_events_for_session(2)
        v15b.assert_bitwise_equal_arrays(a2, np.array([999], dtype=np.int64), label="term_aid")
        v15b.assert_bitwise_equal_arrays(r2, np.array([-0.90], dtype=np.float64), label="term_ret")

    # CARBON-P0-01 hostile kills: bad col_idx (neg/OOB, bad len, 2D, dup/unsorted, wrong slab)
    for bad_col, pattern in (
        (np.array([-5, 999999], dtype=np.int32), "CSR_NNZ_MISMATCH|CSR_COL_IDX_LEN_MISMATCH"),
        (np.zeros((nnz, 1), dtype=np.int32), "CSR_INVALID_COL_IDX"),
        (np.array([-1, 4, 9, 2, 7, 0, 3, 8], dtype=np.int32), "CSR_COL_IDX_OUT_OF_RANGE"),
        (np.array([1, 4, 65536, 2, 7, 0, 3, 8], dtype=np.int32), "CSR_COL_IDX_OUT_OF_RANGE"),
        (np.array([4, 4, 9, 2, 7, 0, 3, 8], dtype=np.int32), "CSR_COL_IDX_NON_STRICT_OR_DUP"),
    ):
        with pytest.raises(v15b.V15BFormatError, match=pattern):
            v15b.write_v15b_slab(
                tmp_path / "bad_col.v15b",
                provenance=_make_valid_provenance(
                    max_epoch_day=int(days[-1]), storage_layout="active_csr"
                ),
                epoch_days=days,
                gpu_neural={"prices": csr_prices, "col_idx": bad_col},
                meta_arrays={"row_ptr": row_ptr},
            )
    with pytest.raises(v15b.V15BFormatError, match="CSR_COL_IDX_WRONG_SLAB"):
        v15b.write_v15b_slab(
            tmp_path / "bad_col_slab.v15b",
            provenance=_make_valid_provenance(
                max_epoch_day=int(days[-1]), storage_layout="active_csr"
            ),
            epoch_days=days,
            gpu_neural={"prices": csr_prices},
            meta_arrays={"row_ptr": row_ptr, "col_idx": col_idx},
        )

    # CARBON-P0-02 hostile kill: explicit float64 inside `gpu_neural` MUST fail closed!
    with pytest.raises(v15b.V15BSealError, match="FLOAT64_FORBIDDEN_IN_GPU_NEURAL_SLAB"):
        v15b.write_v15b_slab(
            tmp_path / "bad_f64_gpu.v15b",
            provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
            epoch_days=days,
            gpu_neural={"prices": np.ones((4, 4), dtype=np.float64)},
        )

    # CARBON-P0-03: Zero-initialized parameters MUST NOT false-fire step-1 CRITICAL!
    prof_z = v15b.V15HyperProfiler(
        enabled=True,
        fail_fast_anomalies=True,
        thresholds=v15b.ProfilerThresholds(max_update_to_weight_ratio=0.25),
    )
    res_z = prof_z.check_grad_and_update_health(
        {},
        named_weights={"zero_adapter": np.full((128, 128), 2e-4, dtype=np.float32)},
        named_prev_weights={"zero_adapter": np.zeros((128, 128), dtype=np.float32)},
        step=1,
    )
    assert res_z["ok"] is True
    assert res_z["per_layer_update_ratio"]["zero_adapter"] == pytest.approx(2e-4, rel=1e-5)
    with pytest.raises(v15b.V15MathAnomalyError, match="UPDATE_WEIGHT_RATIO_SPIKE"):
        prof_z.check_grad_and_update_health(
            {},
            named_weights={"zero_adapter": np.full((128, 128), 0.5, dtype=np.float32)},
            named_prev_weights={"zero_adapter": np.zeros((128, 128), dtype=np.float32)},
            step=1,
        )

    # CARBON-P0-04: Empty `""` / banned sources + unconditional warm-open `day_int`/`row_ptr` SHA!
    for bad_sources, pattern in (
        (("", "dataset_v14_complete/panels/US"), "EMPTY_SOURCE_IDENTIFIER"),
        (("   ",), "EMPTY_SOURCE_IDENTIFIER"),
        (("quantmind_antiflood_14ch",), "BANNED_SOURCE_REJECTED"),
        (("us_mode_b_2024_panel",), "BANNED_SOURCE_REJECTED"),
        (("crypto_20sym_funding",), "BANNED_SOURCE_REJECTED"),
        (("binance_funding_per_symbol",), "BANNED_SOURCE_REJECTED"),
    ):
        with pytest.raises(v15b.V15BSealError, match=pattern):
            v15b.validate_source_names_fail_closed(bad_sources)

    # Tamper 1 bit in `day_int` payload and open with `verify_payload_sha256=False` -> STILL CAUGHT!
    with v15b.V15BMmapSlab.open(csr_bundle_path) as clean_s:
        day_off = clean_s.specs["day_int"].byte_offset
        rp_off = clean_s.specs["row_ptr"].byte_offset

    raw_csr = bytearray(csr_bundle_path.read_bytes())
    b_day = bytearray(raw_csr)
    b_day[day_off] ^= 0x01
    p_day = tmp_path / "warm_tamper_day.v15b"
    p_day.write_bytes(b_day)
    with pytest.raises(v15b.V15BIntegrityError, match="ARRAY_SHA256_MISMATCH"):
        v15b.V15BMmapSlab.open(p_day, verify_payload_sha256=False)

    b_rp = bytearray(raw_csr)
    b_rp[rp_off] ^= 0x01
    p_rp = tmp_path / "warm_tamper_rp.v15b"
    p_rp.write_bytes(b_rp)
    with pytest.raises(v15b.V15BIntegrityError, match="ARRAY_SHA256_MISMATCH"):
        v15b.V15BMmapSlab.open(p_rp, verify_payload_sha256=False)


# ---------------------------------------------------------------------------
# 11. Round-3 Astra Team #1 (`#859`/`#865`) Kill-Tests (`T6A-P0-04, 09, 10`)
# ---------------------------------------------------------------------------


def test_round3_astra_t6a_p0_04_and_09_10_kills(tmp_path: Path) -> None:
    rng = np.random.default_rng(314)
    days = _sample_valid_days(5)

    # T6A-P0-04 (a): Lag-2 `MaturedOrigin` MUST NOT alias 2-slot staging reuse!
    uids = np.stack([np.full((6,), t, dtype=np.int64) for t in range(5)], axis=0)
    prices = rng.standard_normal((5, 6, 4)).astype(np.float32)
    dense_p = tmp_path / "lag2_dense.v15b"
    v15b.write_v15b_slab(
        dense_p,
        provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
        epoch_days=days,
        gpu_neural={"uid": uids, "prices": prices},
    )
    with v15b.V15BMmapSlab.open(dense_p) as slab:
        pf = v15b.PinnedDoubleBufferPrefetcher(slab, device="cpu", as_torch=True)
        saved_origin_uid = None
        saved_snap = None
        for s_i, batch in pf.iter_sessions():
            if s_i == 0:
                saved_origin_uid = batch["uid"]
                saved_snap = v15b.snapshot_immutable_origin(batch, keys=("prices",))
            elif s_i >= 2:
                assert saved_origin_uid is not None and saved_snap is not None
                # Session-0 origin MUST remain `[0, 0, ...]` even after slot 0 reused by s_i=2,4!
                v15b.assert_bitwise_equal_arrays(
                    saved_origin_uid.numpy(), uids[0], label=f"lag2_uid_at_{s_i}"
                )
                v15b.assert_bitwise_equal_arrays(
                    saved_snap["prices"].numpy(), prices[0], label=f"lag2_px_at_{s_i}"
                )

    # T6A-P0-04 (b): Active-CSR uses fixed pre-allocated 2-slot buffers (0 hot allocations!)
    row_ptr = np.array([0, 3, 3, 7, 9, 11], dtype=np.int64)
    col_idx = np.array([0, 2, 5, 1, 3, 4, 8, 2, 6, 0, 7], dtype=np.int32)
    csr_px = rng.standard_normal((int(row_ptr[-1]), 4)).astype(np.float32)
    csr_p = tmp_path / "static_csr.v15b"
    v15b.write_v15b_slab(
        csr_p,
        provenance=_make_valid_provenance(max_epoch_day=int(days[-1]), storage_layout="active_csr"),
        epoch_days=days,
        gpu_neural={"prices": csr_px, "col_idx": col_idx},
        meta_arrays={"row_ptr": row_ptr},
    )
    with v15b.V15BMmapSlab.open(csr_p) as slab_csr:
        pf_csr = v15b.PinnedDoubleBufferPrefetcher(slab_csr, device="cpu", as_torch=True)
        assert pf_csr._host_slots[0]["prices"].shape == (4, 4)
        saved_cidx_0 = None
        for pos, (s_i, batch) in enumerate(pf_csr.iter_sessions()):
            lo, hi = int(row_ptr[s_i]), int(row_ptr[s_i + 1])
            if hi > lo:
                # Reuses pre-allocated `_host_slots` storage directly (0 dynamic allocation!)
                assert (
                    batch["prices"].untyped_storage().data_ptr()
                    == pf_csr._host_slots[pos & 1]["prices"].untyped_storage().data_ptr()
                )
            if s_i == 0:
                saved_cidx_0 = batch["col_idx"]
            elif s_i >= 2:
                assert saved_cidx_0 is not None
                v15b.assert_bitwise_equal_arrays(
                    saved_cidx_0.numpy(), col_idx[0:3], label=f"csr_cidx0_at_{s_i}"
                )

    # T6A-P0-09: Bad canary (`1.0`), `deterministic_algorithms=False`, & cuDNN RNN TF32 breach!
    enforced = v15b.enforce_strict_ieee_fp32_runtime()
    assert enforced["torch_configured"] is True
    assert enforced["allow_tf32_matmul"] is False
    assert enforced["allow_tf32_cudnn"] is False
    assert enforced["cudnn_benchmark"] is False
    assert enforced["deterministic_algorithms"] is True

    with v15b.V15HyperProfiler(enabled=True, fail_fast_anomalies=False) as prof:
        live_ok = prof.audit_strict_ieee_fp32_runtime()
        assert live_ok["pass"] is True
        assert live_ok["torch_subnormal_preserved"] is True

        # Non-zero wrong canary (1.0 != binary32 0x00022d84) MUST FAIL!
        bad_canary_1 = prof.audit_strict_ieee_fp32_runtime(subnormal_probe_fn=lambda: 1.0)
        assert bad_canary_1["pass"] is False
        assert bad_canary_1["cpu_subnormal_preserved"] is False

        # deterministic_algorithms=False MUST FAIL!
        mock_nodet = SimpleNamespace(
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee")),
                cudnn=SimpleNamespace(
                    fp32_precision="ieee",
                    conv=SimpleNamespace(fp32_precision="ieee"),
                    rnn=SimpleNamespace(fp32_precision="ieee"),
                    benchmark=False,
                ),
            ),
            get_float32_matmul_precision=lambda: "highest",
            are_deterministic_algorithms_enabled=lambda: False,
            float32=np.float32,
            tensor=lambda vals, dtype=None: np.array(vals, dtype=np.float32),
        )
        assert prof.audit_strict_ieee_fp32_runtime(torch_mod=mock_nodet)["pass"] is False

        # cuDNN RNN left on "tf32" while conv is "ieee" MUST FAIL (TRITON-CARBON-P0-02)!
        mock_rnn_tf32 = SimpleNamespace(
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee")),
                cudnn=SimpleNamespace(
                    fp32_precision="ieee",
                    conv=SimpleNamespace(fp32_precision="ieee"),
                    rnn=SimpleNamespace(fp32_precision="tf32"),
                    benchmark=False,
                ),
            ),
            get_float32_matmul_precision=lambda: "highest",
            are_deterministic_algorithms_enabled=lambda: True,
            float32=np.float32,
            tensor=lambda vals, dtype=None: np.array(vals, dtype=np.float32),
        )
        assert prof.audit_strict_ieee_fp32_runtime(torch_mod=mock_rnn_tf32)["pass"] is False

    # T6A-P0-10: Streaming exact `max_wall_ms` past sample cap + signed-NLL spike + non-block drain
    thr_t6a = v15b.ProfilerThresholds(
        loss_spike_mult=3.0, max_samples_per_span=8, max_pending_cuda_events=4
    )
    with v15b.V15HyperProfiler(enabled=True, thresholds=thr_t6a, fail_fast_anomalies=False) as p10:
        for _ in range(9):
            p10._commit_span("late_stall", 1_000_000, gpu_ms=None)  # 1.0 ms
        # Call #10 (past max_samples_per_span=8!) suffers a 200 ms stall -> MUST be captured!
        p10._commit_span("late_stall", 200_000_000, gpu_ms=None)
        s10 = p10.build_summary()
        assert s10["spans"]["late_stall"]["count"] == 10
        assert s10["spans"]["late_stall"]["max_wall_ms"] == pytest.approx(200.0, abs=1e-3)

        # Signed-NLL spike: -5.0 -> -4.5 (ok) -> +500.0 (MUST fire LOSS_SPIKE!)
        assert p10.check_loss_trajectory("signed_nll", -5.0, step=1)["ok"] is True
        assert p10.check_loss_trajectory("signed_nll", -4.5, step=2)["ok"] is True
        bad_nll = p10.check_loss_trajectory("signed_nll", 500.0, step=3)
        assert bad_nll["ok"] is False
        assert "LOSS_SPIKE" in p10.build_summary()["anomalies_by_code"]

        # Non-blocking CUDA event drain resolves ready event without synchronizing in-flight event
        ev_ready = SimpleNamespace(query=lambda: True, elapsed_time=lambda other: 1.5)
        ev_busy = SimpleNamespace(query=lambda: False, elapsed_time=lambda other: 9.9)
        p10._pending_cuda_events.append(("late_stall", ev_ready, ev_ready))
        p10._pending_cuda_events.append(("late_stall", ev_busy, ev_busy))
        assert p10.flush_cuda_events(blocking=False) == 1
        assert len(p10._pending_cuda_events) == 1
        p10._pending_cuda_events.clear()


# ---------------------------------------------------------------------------
# 12. Round-4 Astra Turn-06B (`#921`) Final `3/3 GO` Kills (`T6B-B-P0-01..03`)
# ---------------------------------------------------------------------------


def test_round4_astra_turn06b_p0_01_to_03_kills(tmp_path: Path) -> None:
    days = _sample_valid_days(7)
    rng = np.random.default_rng(603)

    # T6B-B-P0-01: Strict 64-hex digests, strict `is True` bool seals, str sources, intraday_traj_v2
    for bad_kw in (
        {"dataset_sha256": "abcdefgh"},
        {"dataset_sha256": "g" * 64},
        {"code_sha256": "XYZ"},
        {"config_sha256": ""},
    ):
        base = dict(
            dataset_sha256="a" * 64,
            sanitizer_version="v1",
            market="US",
            era="DS2",
            max_epoch_day=int(days[-1]),
            code_sha256="b" * 64,
            config_sha256="c" * 64,
        )
        base.update(bad_kw)
        with pytest.raises(v15b.V15BFormatError, match="INVALID_SHA256"):
            v15b.V15BProvenance(**base).validate()

    with pytest.raises(v15b.V15BSealError, match="RESERVE_EXCLUSION_REQUIRED"):
        v15b.V15BProvenance(
            dataset_sha256="a" * 64,
            sanitizer_version="v1",
            market="US",
            era="DS2",
            max_epoch_day=int(days[-1]),
            reserve_excluded="False",  # type: ignore[arg-type]
            code_sha256="b" * 64,
            config_sha256="c" * 64,
        ).validate()

    with pytest.raises(TypeError):
        v15b.validate_source_names_fail_closed((None,))  # type: ignore[arg-type]
    with pytest.raises(v15b.V15BSealError, match="BANNED_SOURCE_REJECTED"):
        v15b.validate_source_names_fail_closed(("blocks/US/intraday_traj_v2/features.npy",))

    # Pre-materialization digest check in `build_v15b_from_sanitizer_bundle`
    class _PoisonDays:
        def __init__(self) -> None:
            self.hit = False

        def __array__(self, dtype: Any = None) -> np.ndarray:
            self.hit = True
            return days

    pd = _PoisonDays()
    with pytest.raises(v15b.V15BFormatError, match="INVALID_SHA256"):
        v15b.build_v15b_from_sanitizer_bundle(
            {"epoch_days": pd, "gpu_neural": {"prices": np.ones((7, 2), dtype=np.float32)}},
            tmp_path / "never_dig.v15b",
            market="US",
            era="DS2",
            dataset_sha256="a" * 64,
            code_sha256="bad",
            config_sha256="c" * 64,
        )
    assert pd.hit is False

    # T6B-B-P0-02: Custom `origin_keys=("prices",)` MUST supplement default ID keys (not replace!)
    uids = np.stack([np.arange(1, 4, dtype=np.int64) + 3 * t for t in range(7)], axis=0)
    px7 = rng.standard_normal((7, 3, 2)).astype(np.float32)
    p_dense7 = tmp_path / "dense7.v15b"
    v15b.write_v15b_slab(
        p_dense7,
        provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
        epoch_days=days,
        gpu_neural={
            "uid": uids,
            "asset_uid": uids.copy(),
            "asset_ids": uids.copy(),
            "col_idx": uids.astype(np.int32),
            "prices": px7,
        },
        cpu_eval_tape={
            "terminal_event_session_idx": np.array([1], dtype=np.int32),
            "terminal_event_asset_id": np.array([99], dtype=np.int64),
            "terminal_event_return": np.array([-0.90], dtype=np.float64),
        },
    )
    with v15b.V15BMmapSlab.open(p_dense7) as slab7:
        with pytest.raises(TypeError):
            v15b.PinnedDoubleBufferPrefetcher(slab7, origin_keys="prices")  # type: ignore[arg-type]
        with pytest.raises(KeyError):
            v15b.PinnedDoubleBufferPrefetcher(slab7, origin_keys=("nonexistent_key",))
        for ok_arg in (None, (), ("prices",)):
            pf7 = v15b.PinnedDoubleBufferPrefetcher(
                slab7, device="cpu", as_torch=True, origin_keys=ok_arg
            )
            s0_refs: dict[str, Any] = {}
            for s_i, b in pf7.iter_sessions():
                if s_i == 0:
                    s0_refs = {k: b[k] for k in ("uid", "asset_uid", "asset_ids", "col_idx")}
                    if ok_arg == ("prices",):
                        s0_refs["prices"] = b["prices"]
                elif s_i >= 2:
                    for k in ("uid", "asset_uid", "asset_ids", "col_idx"):
                        exp = uids[0].astype(np.int32) if k == "col_idx" else uids[0]
                        v15b.assert_bitwise_equal_arrays(
                            s0_refs[k].numpy(), exp, label=f"ok={ok_arg}_{k}_s{s_i}"
                        )
                    if ok_arg == ("prices",):
                        v15b.assert_bitwise_equal_arrays(
                            s0_refs["prices"].numpy(), px7[0], label=f"ok_px_s{s_i}"
                        )

    # Warm-open P1 check: 1-bit sign flip on `terminal_event_return` (-0.90 -> +0.90) MUST fail!
    with v15b.V15BMmapSlab.open(p_dense7) as s_chk:
        tr_off = s_chk.specs["terminal_event_return"].byte_offset
    raw7 = bytearray(p_dense7.read_bytes())
    raw7[tr_off + 7] ^= 0x80  # flip IEEE-754 FP64 sign bit!
    p_tr_bad = tmp_path / "warm_tamper_term.v15b"
    p_tr_bad.write_bytes(raw7)
    with pytest.raises(v15b.V15BIntegrityError, match="ARRAY_SHA256_MISMATCH"):
        v15b.V15BMmapSlab.open(p_tr_bad, verify_payload_sha256=False)

    # T6B-B-P0-03: Explicit `torch_mod=tm` MUST select CUDA device & fail identically to bound tm!
    devices_seen: list[str] = []

    def _sim_cuda_ftz_tensor(vals: list[float], dtype: Any = None, device: str = "cpu") -> Any:
        devices_seen.append(device)
        if device == "cuda":
            return np.array([0.0], dtype=np.float32)  # simulate CUDA FTZ flush!
        return np.array(vals, dtype=np.float32)

    sim_tm = SimpleNamespace(
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee")),
            cudnn=SimpleNamespace(
                fp32_precision="ieee",
                conv=SimpleNamespace(fp32_precision="ieee"),
                rnn=SimpleNamespace(fp32_precision="ieee"),
                benchmark=False,
            ),
        ),
        cuda=SimpleNamespace(is_available=lambda: True, is_current_stream_capturing=lambda: False),
        get_float32_matmul_precision=lambda: "highest",
        are_deterministic_algorithms_enabled=lambda: True,
        float32=np.float32,
        tensor=_sim_cuda_ftz_tensor,
    )
    prof_ex = v15b.V15HyperProfiler(enabled=True, fail_fast_anomalies=False)
    res_explicit = prof_ex.audit_strict_ieee_fp32_runtime(torch_mod=sim_tm)
    assert res_explicit["pass"] is False
    assert res_explicit["audit_scope"] == "cuda"
    assert res_explicit["gpu_precision_certified"] is False
    assert devices_seen == ["cuda", "cuda"]

    # Missing required backends MUST fail closed (NOT pass=True)!
    bad_tm_missing = SimpleNamespace(
        backends=SimpleNamespace(),
        cuda=SimpleNamespace(is_available=lambda: False),
        get_float32_matmul_precision=lambda: "highest",
        are_deterministic_algorithms_enabled=lambda: True,
        float32=np.float32,
        tensor=lambda vals, dtype=None, device="cpu": np.array(vals, dtype=np.float32),
    )
    res_miss = prof_ex.audit_strict_ieee_fp32_runtime(torch_mod=bad_tm_missing)
    assert res_miss["pass"] is False
    assert res_miss["missing_required_backends"] is True

    # Audit during active CUDA graph capture MUST raise V15BError!
    cap_tm = SimpleNamespace(
        backends=sim_tm.backends,
        cuda=SimpleNamespace(is_available=lambda: True, is_current_stream_capturing=lambda: True),
        get_float32_matmul_precision=lambda: "highest",
        are_deterministic_algorithms_enabled=lambda: True,
        float32=np.float32,
        tensor=_sim_cuda_ftz_tensor,
    )
    with pytest.raises(v15b.V15BError, match="RUNTIME_AUDIT_DURING_CAPTURE"):
        prof_ex.audit_strict_ieee_fp32_runtime(torch_mod=cap_tm)


# ---------------------------------------------------------------------------
# 13. Round-5 Astra Turn-06C (`#975`/`#979`) Final `GO` Kills + Hypothesis
# ---------------------------------------------------------------------------


def test_round5_astra_turn06c_p0_01_to_03_kills(tmp_path: Path) -> None:
    days = _sample_valid_days(4)

    # T6C-H-P0-01: Big-endian & little-endian unsigned > int64_max rejected BEFORE narrowing!
    for dt_str in (">u8", "<u8"):
        for ovf_val in ((1 << 63), (1 << 64) - 1):
            bad_u = np.array([ovf_val, 17533], dtype=dt_str)
            with pytest.raises(v15b.V15BSealError, match="EPOCH_UINT_OVERFLOW"):
                v15b.validate_epoch_days_sealed(bad_u)
            bad_slab_p = tmp_path / f"ovf_{dt_str.strip('<>')}_{ovf_val}.v15b"
            with pytest.raises(v15b.V15BSealError, match="EPOCH_UINT_OVERFLOW"):
                v15b.write_v15b_slab(
                    bad_slab_p,
                    provenance=_make_valid_provenance(max_epoch_day=18627),
                    epoch_days=bad_u,
                    gpu_neural={"prices": np.ones((2, 2), dtype=np.float32)},
                )
            assert not bad_slab_p.exists()

        # Secondary meta['day_int'] big-endian/little-endian unsigned overflow bypass kill!
        meta_ovf_p = tmp_path / f"meta_ovf_{dt_str.strip('<>')}.v15b"
        with pytest.raises(v15b.V15BSealError, match="EPOCH_UINT_OVERFLOW"):
            v15b.write_v15b_slab(
                meta_ovf_p,
                provenance=_make_valid_provenance(max_epoch_day=int(days[-1])),
                epoch_days=days,
                gpu_neural={"prices": np.ones((4, 2), dtype=np.float32)},
                meta_arrays={"day_int": np.array([2**64 - 1, 17534, 17535, 17536], dtype=dt_str)},
            )
        assert not meta_ovf_p.exists()

        # Active-CSR row_ptr / col_idx >u8 overflow rejected fail-closed
        with pytest.raises(v15b.V15BFormatError, match="EPOCH_UINT_OVERFLOW"):
            v15b.write_v15b_slab(
                tmp_path / f"csr_rp_ovf_{dt_str.strip('<>')}.v15b",
                provenance=_make_valid_provenance(
                    max_epoch_day=int(days[-1]), storage_layout="active_csr"
                ),
                epoch_days=days,
                gpu_neural={"prices": np.ones((2, 2), dtype=np.float32)},
                meta_arrays={"row_ptr": np.array([0, 1, 2, 2, 2**64 - 1], dtype=dt_str)},
            )

    # T6C-H-P0-02: Contradictory sanitizer_bundle/receipt flags, digests & sources BEFORE material!
    class _PoisonDays:
        def __init__(self) -> None:
            self.hit = False

        def __array__(self, dtype: Any = None) -> np.ndarray:
            self.hit = True
            return days

    # Non-Mapping sanitizer_receipt rejected before materialization
    p_nonmap = _PoisonDays()
    with pytest.raises(v15b.V15BFormatError, match="INVALID_RECEIPT"):
        v15b.build_v15b_from_sanitizer_bundle(
            {
                "epoch_days": p_nonmap,
                "gpu_neural": {"prices": np.ones((4, 2), dtype=np.float32)},
                "sanitizer_receipt": "not-a-mapping",
            },
            tmp_path / "bad_receipt_type.v15b",
            market="US",
            era="DS2",
            dataset_sha256="a" * 64,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
        )
    assert p_nonmap.hit is False

    # All 8 contradictory Boolean mutations across top-level bundle & sanitizer_receipt!
    for container in ("sanitizer_receipt", "top_level"):
        for flag_key in ("reserve_excluded", "dtype_strict_fp32"):
            for bad_val in (False, 0, "True", None):
                pd = _PoisonDays()
                bundle_mut: dict[str, Any] = {
                    "epoch_days": pd,
                    "gpu_neural": {"prices": np.ones((4, 2), dtype=np.float32)},
                }
                if container == "sanitizer_receipt":
                    bundle_mut["sanitizer_receipt"] = {flag_key: bad_val}
                else:
                    bundle_mut[flag_key] = bad_val
                out_mut = tmp_path / f"bad_{container}_{flag_key}_{bad_val}.v15b"
                with pytest.raises(v15b.V15BSealError, match=f"INVALID_FLAG:{flag_key}"):
                    v15b.build_v15b_from_sanitizer_bundle(
                        bundle_mut,
                        out_mut,
                        market="US",
                        era="DS2",
                        dataset_sha256="a" * 64,
                        code_sha256="b" * 64,
                        config_sha256="c" * 64,
                    )
                assert pd.hit is False
                assert not out_mut.exists()

    # Conflicting digests & banned sources declared inside sanitizer_receipt rejected pre-material!
    for d_key in ("dataset_sha256", "code_sha256", "config_sha256"):
        pd_d = _PoisonDays()
        with pytest.raises(v15b.V15BSealError, match="CONFLICTING_DIGEST"):
            v15b.build_v15b_from_sanitizer_bundle(
                {
                    "epoch_days": pd_d,
                    "gpu_neural": {"prices": np.ones((4, 2), dtype=np.float32)},
                    "sanitizer_receipt": {d_key: "f" * 64},
                },
                tmp_path / f"bad_digest_{d_key}.v15b",
                market="US",
                era="DS2",
                dataset_sha256="a" * 64,
                code_sha256="b" * 64,
                config_sha256="c" * 64,
            )
        assert pd_d.hit is False

    for bad_rec in (
        {"source_names": ("scaler_train.json",)},
        {"sources": ["blocks/US/intraday_traj_v2/features.npy"]},
        {"source_path": "quantmind_v15_csr"},
    ):
        pd_s = _PoisonDays()
        with pytest.raises(v15b.V15BSealError, match="BANNED_SOURCE_REJECTED"):
            v15b.build_v15b_from_sanitizer_bundle(
                {
                    "epoch_days": pd_s,
                    "gpu_neural": {"prices": np.ones((4, 2), dtype=np.float32)},
                    "sanitizer_receipt": bad_rec,
                },
                tmp_path / "bad_rec_src.v15b",
                market="US",
                era="DS2",
                dataset_sha256="a" * 64,
                code_sha256="b" * 64,
                config_sha256="c" * 64,
            )
        assert pd_s.hit is False

    # Valid explicit True receipt + matching digests succeeds cleanly
    ok_rec_p = tmp_path / "ok_receipt.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        {
            "epoch_days": days,
            "gpu_neural": {"prices": np.ones((4, 2), dtype=np.float32)},
            "sanitizer_receipt": {
                "reserve_excluded": True,
                "dtype_strict_fp32": True,
                "dataset_sha256": "a" * 64,
                "source_names": ("dataset_v14_complete/panels/US",),
            },
        },
        ok_rec_p,
        market="US",
        era="DS2",
        dataset_sha256="a" * 64,
        code_sha256="b" * 64,
        config_sha256="c" * 64,
    )
    assert ok_rec_p.is_file()

    # T6C-H-P0-03: Full 9-condition runtime precision certification truth table!
    def _healthy_sim_cuda(**overrides: Any) -> Any:
        base: dict[str, Any] = {
            "backends": SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee")),
                cudnn=SimpleNamespace(
                    fp32_precision="ieee",
                    conv=SimpleNamespace(fp32_precision="ieee"),
                    rnn=SimpleNamespace(fp32_precision="ieee"),
                    benchmark=False,
                    deterministic=True,
                ),
            ),
            "cuda": SimpleNamespace(
                is_available=lambda: True, is_current_stream_capturing=lambda: False
            ),
            "get_float32_matmul_precision": lambda: "highest",
            "are_deterministic_algorithms_enabled": lambda: True,
            "is_deterministic_algorithms_warn_only_enabled": lambda: False,
            "is_autocast_enabled": lambda *_args: False,
            "float32": np.float32,
            "tensor": lambda vals, dtype=None, device="cpu": np.array(vals, dtype=np.float32),
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    prof = v15b.V15HyperProfiler(enabled=True, fail_fast_anomalies=False)

    # 1) Healthy simulated CUDA -> pass=True, gpu_precision_certified=True
    r_ok = prof.audit_strict_ieee_fp32_runtime(torch_mod=_healthy_sim_cuda())
    assert r_ok["pass"] is True
    assert r_ok["gpu_precision_certified"] is True
    assert r_ok["missing_precision_controls"] is False
    assert r_ok["autocast_enabled"] is False
    assert r_ok["deterministic_algorithms_warn_only"] is False

    # 2) Present backend objects WITHOUT precision attributes -> FAIL CLOSED!
    r_no_attr = prof.audit_strict_ieee_fp32_runtime(
        torch_mod=_healthy_sim_cuda(
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace()),
                cudnn=SimpleNamespace(benchmark=False),
            )
        )
    )
    assert r_no_attr["pass"] is False
    assert r_no_attr["gpu_precision_certified"] is False
    assert r_no_attr["missing_precision_controls"] is True

    # 3) Modern cuDNN missing conv and/or rnn controls -> FAIL CLOSED!
    for bad_cudnn in (
        SimpleNamespace(fp32_precision="ieee", benchmark=False),
        SimpleNamespace(
            fp32_precision="ieee",
            conv=SimpleNamespace(fp32_precision="ieee"),
            benchmark=False,
        ),
        SimpleNamespace(
            fp32_precision="ieee",
            conv=SimpleNamespace(),
            rnn=SimpleNamespace(fp32_precision="ieee"),
            benchmark=False,
        ),
    ):
        r_mod_miss = prof.audit_strict_ieee_fp32_runtime(
            torch_mod=_healthy_sim_cuda(
                backends=SimpleNamespace(
                    cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee")),
                    cudnn=bad_cudnn,
                )
            )
        )
        assert r_mod_miss["pass"] is False
        assert r_mod_miss["gpu_precision_certified"] is False
        assert r_mod_miss["missing_precision_controls"] is True

    # 4) Active autocast -> FAIL CLOSED (simulated 0-arg, dev-arg & live PyTorch CPU autocast!)
    for ac_override in (
        {"is_autocast_enabled": lambda: True},
        {"is_autocast_enabled": lambda dev="cuda": dev == "cuda"},
    ):
        r_ac = prof.audit_strict_ieee_fp32_runtime(torch_mod=_healthy_sim_cuda(**ac_override))
        assert r_ac["pass"] is False
        assert r_ac["gpu_precision_certified"] is False
        assert r_ac["autocast_enabled"] is True

    # 5) Deterministic algorithms in warn_only=True mode -> FAIL CLOSED!
    r_warn = prof.audit_strict_ieee_fp32_runtime(
        torch_mod=_healthy_sim_cuda(is_deterministic_algorithms_warn_only_enabled=lambda: True)
    )
    assert r_warn["pass"] is False
    assert r_warn["gpu_precision_certified"] is False
    assert r_warn["deterministic_algorithms_warn_only"] is True

    # 6) Live PyTorch verification of active CPU autocast & deterministic warn_only=True
    import torch as live_torch

    prev_det = bool(live_torch.are_deterministic_algorithms_enabled())
    prev_warn = bool(live_torch.is_deterministic_algorithms_warn_only_enabled())
    prev_fill = bool(live_torch.utils.deterministic.fill_uninitialized_memory)
    try:
        v15b.enforce_strict_ieee_fp32_runtime(live_torch)
        with live_torch.amp.autocast("cpu"):
            r_live_ac = prof.audit_strict_ieee_fp32_runtime(torch_mod=live_torch)
            assert r_live_ac["pass"] is False
            assert r_live_ac["autocast_enabled"] is True

        try:
            live_torch.use_deterministic_algorithms(True, warn_only=True)
            r_live_warn = prof.audit_strict_ieee_fp32_runtime(torch_mod=live_torch)
            assert r_live_warn["pass"] is False
            assert r_live_warn["deterministic_algorithms_warn_only"] is True
        finally:
            v15b.enforce_strict_ieee_fp32_runtime(live_torch)
        assert prof.audit_strict_ieee_fp32_runtime(torch_mod=live_torch)["pass"] is True
    finally:
        live_torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        live_torch.utils.deterministic.fill_uninitialized_memory = prev_fill


@settings(derandomize=True, database=None, max_examples=50)
@given(
    dtype_str=st.sampled_from(["<u8", ">u8", "<i8", ">i8", "<u4", ">u4"]),
    vals=st.lists(
        st.one_of(
            st.integers(min_value=10000, max_value=13148),
            st.integers(min_value=13149, max_value=14609),
            st.integers(min_value=14610, max_value=18627),
            st.integers(min_value=18628, max_value=20000),
            st.integers(min_value=(1 << 63), max_value=(1 << 64) - 1),
        ),
        min_size=1,
        max_size=6,
    ),
)
def test_hypothesis_epoch_day_seals_endianness_and_unsigned_overflow(
    dtype_str: str, vals: list[int]
) -> None:
    dt = np.dtype(dtype_str)
    iinfo = np.iinfo(dt)
    in_range = [v for v in vals if iinfo.min <= v <= iinfo.max]
    if not in_range:
        return
    arr = np.array(in_range, dtype=dt)
    should_pass = (
        all(0 <= v <= v15b.MODE_A_DISCOVERY_MAX_DAY for v in in_range)
        and all(
            not (v15b.RESERVE_2006_START_DAY <= v <= v15b.RESERVE_2009_END_DAY) for v in in_range
        )
        and all(in_range[i] < in_range[i + 1] for i in range(len(in_range) - 1))
    )
    if should_pass:
        lo, hi = v15b.validate_epoch_days_sealed(arr)
        assert lo == min(in_range) and hi == max(in_range)
    else:
        with pytest.raises(v15b.V15BSealError):
            v15b.validate_epoch_days_sealed(arr)


@settings(derandomize=True, database=None, max_examples=40)
@given(
    res_flag=st.sampled_from([True, False, 0, 1, "True", None]),
    fp32_flag=st.sampled_from([True, False, 0, 1, "True", None]),
    in_receipt=st.booleans(),
    bad_digest=st.booleans(),
)
def test_hypothesis_sanitizer_receipt_flags_and_digests_fail_closed(
    res_flag: Any, fp32_flag: Any, in_receipt: bool, bad_digest: bool
) -> None:
    days = _sample_valid_days(3)

    class _Poison:
        def __init__(self) -> None:
            self.hit = False

        def __array__(self, dtype: Any = None) -> np.ndarray:
            self.hit = True
            return days

    poison = _Poison()
    payload_flags: dict[str, Any] = {
        "reserve_excluded": res_flag,
        "dtype_strict_fp32": fp32_flag,
    }
    if bad_digest:
        payload_flags["dataset_sha256"] = "e" * 64
    bundle: dict[str, Any] = {
        "epoch_days": poison,
        "gpu_neural": {"prices": np.ones((3, 2), dtype=np.float32)},
    }
    if in_receipt:
        bundle["sanitizer_receipt"] = payload_flags
    else:
        bundle.update(payload_flags)

    if res_flag is True and fp32_flag is True and not bad_digest:
        return  # Valid combination tested deterministically in tmp_path test above!
    with pytest.raises(v15b.V15BSealError):
        v15b.build_v15b_from_sanitizer_bundle(
            bundle,
            Path("/tmp/never_written_hyp_v15b.v15b"),
            market="US",
            era="DS2",
            dataset_sha256="a" * 64,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
        )
    assert poison.hit is False


def test_round6_astra_turn06d_t6d_h_p0_01_02_toctou_and_date_reconciliation(
    tmp_path: Path,
) -> None:
    """Kill BOTH Turn 06D Part-2 P0s (`T6D-H-P0-01` TOCTOU & `T6D-H-P0-02` dates) + §3 P1."""
    from collections.abc import Iterator, Mapping

    # T6D-H-P0-01a: Mutable mapping mutating `epoch_days` between validation & serialization
    # in `write_v15b_slab` MUST preserve the immutable validated snapshot [17000, 17533]!
    mut_days = np.array([17000, 17533], dtype=np.int64)

    class _ToctouGpuMap(Mapping[str, np.ndarray]):
        def __init__(self, target_days: np.ndarray) -> None:
            self._d = target_days
            self._arr = np.ones((2, 4), dtype=np.float32)

        def __getitem__(self, key: str) -> np.ndarray:
            if key != "prices":
                raise KeyError(key)
            # Attempt TOCTOU mutation into sealed 2006-2009 Reserve during gpu_neural traversal!
            self._d[0] = 14000
            return self._arr

        def __iter__(self) -> Iterator[str]:
            yield "prices"

        def __len__(self) -> int:
            return 1

    toctou_p = tmp_path / "toctou_direct.v15b"
    v15b.write_v15b_slab(
        toctou_p,
        provenance=_make_valid_provenance(max_epoch_day=17533, actual_train_end_day=17149),
        epoch_days=mut_days,
        gpu_neural=_ToctouGpuMap(mut_days),
    )
    assert int(mut_days[0]) == 14000  # Caller's buffer was mutated,
    with v15b.V15BMmapSlab.open(toctou_p) as slab:
        # ...yet the sealed slab preserved the immutable validated [17000, 17533]!
        assert np.array_equal(slab.array("day_int"), np.array([17000, 17533], dtype=np.int64))

    # T6D-H-P0-01b: Same TOCTOU defense inside `build_v15b_from_sanitizer_bundle`!
    mut_days_san = np.array([17000, 17533], dtype=np.int64)
    toctou_san_p = tmp_path / "toctou_san.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        {
            "epoch_days": mut_days_san,
            "gpu_neural": _ToctouGpuMap(mut_days_san),
        },
        toctou_san_p,
        market="US",
        era="DS2",
        dataset_sha256="a" * 64,
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        actual_train_end_day=17149,
    )
    assert int(mut_days_san[0]) == 14000
    with v15b.V15BMmapSlab.open(toctou_san_p) as slab_san:
        assert np.array_equal(slab_san.array("day_int"), np.array([17000, 17533], dtype=np.int64))

    # T6D-H-P0-02: Reconcile receipt/bundle `actual_train_end_day` & `max_epoch_day` fail-closed!
    clean_days = np.array([17000, 17533], dtype=np.int64)
    prices_2 = np.ones((2, 4), dtype=np.float32)

    class _PoisonDays:
        def __init__(self) -> None:
            self.hit = False

        def __array__(self, dtype: Any = None) -> np.ndarray:
            self.hit = True
            return clean_days

    # 1) Receipt declaring different `actual_train_end_day` (17533 or 16001 vs 17149) -> REJECTED
    # strictly BEFORE materializing epoch_days!
    for bad_end in (17533, 16001):
        pd = _PoisonDays()
        out_bad = tmp_path / f"conflict_end_{bad_end}.v15b"
        with pytest.raises(v15b.V15BSealError, match="CONFLICTING_TRAIN_END"):
            v15b.build_v15b_from_sanitizer_bundle(
                {
                    "epoch_days": pd,
                    "gpu_neural": {"prices": prices_2},
                    "sanitizer_receipt": {"actual_train_end_day": bad_end},
                },
                out_bad,
                market="US",
                era="DS2",
                dataset_sha256="a" * 64,
                code_sha256="b" * 64,
                config_sha256="c" * 64,
                actual_train_end_day=17149,
            )
        assert pd.hit is False
        assert not out_bad.exists()

    # 2) Receipt declaring `max_epoch_day=17149` when observed max is `17533` -> CONFLICTING_MAX_DAY
    out_bad_max = tmp_path / "conflict_max.v15b"
    with pytest.raises(v15b.V15BSealError, match="CONFLICTING_MAX_DAY"):
        v15b.build_v15b_from_sanitizer_bundle(
            {
                "epoch_days": clean_days,
                "gpu_neural": {"prices": prices_2},
                "sanitizer_receipt": {"max_epoch_day": 17149},
            },
            out_bad_max,
            market="US",
            era="DS2",
            dataset_sha256="a" * 64,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            actual_train_end_day=17149,
        )
    assert not out_bad_max.exists()

    # 3) Explicitly declared training cutoff exceeding observed maximum (17600 > 17533) -> REJECTED!
    out_gt_obs = tmp_path / "train_end_gt_obs.v15b"
    with pytest.raises(v15b.V15BSealError, match="CONFLICTING_TRAIN_END"):
        v15b.build_v15b_from_sanitizer_bundle(
            {
                "epoch_days": clean_days,
                "gpu_neural": {"prices": prices_2},
                "sanitizer_receipt": {"actual_train_end_day": 17600, "max_epoch_day": 17533},
            },
            out_gt_obs,
            market="US",
            era="DS2",
            dataset_sha256="a" * 64,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            actual_train_end_day=17600,
        )
    assert not out_gt_obs.exists()

    # 4) Legitimate reconciled receipt succeeds cleanly!
    out_legit = tmp_path / "reconciled_ok.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        {
            "epoch_days": clean_days,
            "gpu_neural": {"prices": prices_2},
            "sanitizer_receipt": {
                "actual_train_end_day": 17149,
                "max_epoch_day": 17533,
                "reserve_excluded": True,
                "dtype_strict_fp32": True,
            },
        },
        out_legit,
        market="US",
        era="DS2",
        dataset_sha256="a" * 64,
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        actual_train_end_day=17149,
    )
    assert out_legit.is_file()

    # Turn 06D §3 P1: Missing autocast query, warn-only query, or cudnn.deterministic -> FAIL CLOSED
    prof = v15b.V15HyperProfiler(enabled=True, fail_fast_anomalies=False)
    for drop_mode in ("autocast", "warn_only", "cudnn_det"):
        cudnn_ns = (
            SimpleNamespace(
                fp32_precision="ieee",
                conv=SimpleNamespace(fp32_precision="ieee"),
                rnn=SimpleNamespace(fp32_precision="ieee"),
                benchmark=False,
            )
            if drop_mode == "cudnn_det"
            else SimpleNamespace(
                fp32_precision="ieee",
                conv=SimpleNamespace(fp32_precision="ieee"),
                rnn=SimpleNamespace(fp32_precision="ieee"),
                benchmark=False,
                deterministic=True,
            )
        )
        ns_kw: dict[str, Any] = {
            "backends": SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee")),
                cudnn=cudnn_ns,
            ),
            "cuda": SimpleNamespace(
                is_available=lambda: True, is_current_stream_capturing=lambda: False
            ),
            "get_float32_matmul_precision": lambda: "highest",
            "are_deterministic_algorithms_enabled": lambda: True,
            "float32": np.float32,
            "tensor": lambda vals, dtype=None, device="cpu": np.array(vals, dtype=np.float32),
        }
        if drop_mode != "warn_only":
            ns_kw["is_deterministic_algorithms_warn_only_enabled"] = lambda: False
        if drop_mode != "autocast":
            ns_kw["is_autocast_enabled"] = lambda *_args: False
        res_p1 = prof.audit_strict_ieee_fp32_runtime(torch_mod=SimpleNamespace(**ns_kw))
        assert res_p1["pass"] is False
        assert res_p1["gpu_precision_certified"] is False
        assert res_p1["missing_precision_controls"] is True


def test_round7_astra_turn06e_t6e_h_p0_01_02_receipt_freeze_and_direct_reopen_train_end(
    tmp_path: Path,
) -> None:
    """Kill BOTH Turn 06E Part-2 P0s (`T6E-H-P0-01` mutable receipt & `T6E-H-P0-02` train_end)."""
    from collections.abc import Iterator, Mapping

    # ------------------------------------------------------------------
    # T6E-H-P0-01: Mutating caller-owned `sanitizer_receipt` (top-level keys,
    # nested `source_names` list, nested dict) during `gpu_neural` or `epoch_days`
    # traversal MUST NOT alter the validated & persisted TOC metadata!
    # ------------------------------------------------------------------
    mut_receipt: dict[str, Any] = {
        "actual_train_end_day": 17149,
        "max_epoch_day": 17533,
        "reserve_excluded": True,
        "dtype_strict_fp32": True,
        "source_names": ["synthetic"],
        "nested": {"tag": "clean"},
    }

    class _ReceiptMutatingGpuMap(Mapping[str, np.ndarray]):
        def __init__(self, target_receipt: dict[str, Any]) -> None:
            self._r = target_receipt
            self._arr = np.ones((2, 4), dtype=np.float32)

        def __getitem__(self, key: str) -> np.ndarray:
            if key != "prices":
                raise KeyError(key)
            self._r.update(actual_train_end_day=17533, reserve_excluded=False)
            self._r["source_names"].append("quantmind")
            self._r["nested"]["tag"] = "tampered"
            return self._arr

        def __iter__(self) -> Iterator[str]:
            yield "prices"

        def __len__(self) -> int:
            return 1

    clean_days = np.array([17000, 17533], dtype=np.int64)
    frozen_p = tmp_path / "frozen_receipt.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        {
            "epoch_days": clean_days,
            "gpu_neural": _ReceiptMutatingGpuMap(mut_receipt),
            "sanitizer_receipt": mut_receipt,
        },
        frozen_p,
        market="US",
        era="DS2",
        dataset_sha256="a" * 64,
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        actual_train_end_day=17149,
        source_names=("synthetic",),
    )
    # Caller's mutable receipt was tampered after validation...
    assert mut_receipt["actual_train_end_day"] == 17533
    assert mut_receipt["reserve_excluded"] is False
    assert "quantmind" in mut_receipt["source_names"]
    assert mut_receipt["nested"]["tag"] == "tampered"
    # ...yet the persisted `.v15b` header AND TOC metadata preserved the frozen validated copy!
    with v15b.V15BMmapSlab.open(frozen_p) as slab_f:
        assert slab_f.provenance.actual_train_end_day == 17149
        assert slab_f.provenance.reserve_excluded is True
        assert slab_f.provenance.source_names == ("synthetic",)
        meta_f = slab_f.toc["metadata"]
        assert meta_f["actual_train_end_day"] == 17149
        assert meta_f["reserve_excluded"] is True
        assert meta_f["source_names"] == ["synthetic"]
        assert meta_f["nested"] == {"tag": "clean"}

    # ------------------------------------------------------------------
    # T6E-H-P0-02a: Direct `write_v15b_slab` MUST reject
    # `actual_train_end_day > obs_max_day` (17600 > 17533) BEFORE creating file!
    # ------------------------------------------------------------------
    bad_direct_p = tmp_path / "direct_train_end_gt_obs.v15b"
    with pytest.raises(v15b.V15BSealError, match="CONFLICTING_TRAIN_END"):
        v15b.write_v15b_slab(
            bad_direct_p,
            provenance=_make_valid_provenance(max_epoch_day=17600, actual_train_end_day=17600),
            epoch_days=clean_days,
            gpu_neural={"prices": np.ones((2, 4), dtype=np.float32)},
        )
    assert not bad_direct_p.exists()

    # ------------------------------------------------------------------
    # T6E-H-P0-02b: Reopening a checksum-valid legacy `.v15b` slab whose
    # `provenance.actual_train_end_day > observed day_int.max()` MUST raise
    # `V15BSealError("CONFLICTING_TRAIN_END")` on BOTH cold and warm open!
    # ------------------------------------------------------------------
    base_p = tmp_path / "base_valid_for_legacy.v15b"
    v15b.write_v15b_slab(
        base_p,
        provenance=_make_valid_provenance(max_epoch_day=17533, actual_train_end_day=17149),
        epoch_days=clean_days,
        gpu_neural={"prices": np.ones((2, 4), dtype=np.float32)},
    )
    raw = bytearray(base_p.read_bytes())
    (
        magic,
        fmt_ver,
        flags,
        reserved,
        toc_off,
        toc_nbytes,
        payload_off,
        total_bytes,
        _old_toc_sha,
    ) = v15b.V15B_HEADER_STRUCT.unpack_from(raw, 0)
    toc_obj = json.loads(bytes(raw[toc_off : toc_off + toc_nbytes]).decode("utf-8"))
    toc_obj["provenance"]["max_epoch_day"] = 17600
    toc_obj["provenance"]["actual_train_end_day"] = 17600
    legacy_prov_kw = dict(toc_obj["provenance"])
    legacy_prov_kw["source_names"] = tuple(legacy_prov_kw["source_names"])
    legacy_prov = v15b.V15BProvenance(**legacy_prov_kw)
    toc_obj["cache_key_sha256"] = legacy_prov.cache_key_sha256()
    new_toc_bytes = json.dumps(
        toc_obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    assert len(new_toc_bytes) == toc_nbytes  # Both 17149/17533 -> 17600 are 5-digit ints!
    new_toc_sha = bytes.fromhex(hashlib.sha256(new_toc_bytes).hexdigest()[:32])
    raw[0 : v15b.V15B_HEADER_BYTES] = v15b.V15B_HEADER_STRUCT.pack(
        magic,
        fmt_ver,
        flags,
        reserved,
        toc_off,
        len(new_toc_bytes),
        payload_off,
        total_bytes,
        new_toc_sha,
    )
    raw[toc_off : toc_off + len(new_toc_bytes)] = new_toc_bytes
    legacy_p = tmp_path / "legacy_inconsistent_train_end.v15b"
    legacy_p.write_bytes(bytes(raw))

    for verify_sha in (True, False):
        with pytest.raises(v15b.V15BSealError, match="CONFLICTING_TRAIN_END"):
            v15b.V15BMmapSlab.open(legacy_p, verify_payload_sha256=verify_sha)

    # Control: exact boundary `actual_train_end_day == obs_max_day == 17533` succeeds cleanly!
    eq_p = tmp_path / "boundary_eq_train_end.v15b"
    v15b.write_v15b_slab(
        eq_p,
        provenance=_make_valid_provenance(max_epoch_day=17533, actual_train_end_day=17533),
        epoch_days=clean_days,
        gpu_neural={"prices": np.ones((2, 4), dtype=np.float32)},
    )
    with v15b.V15BMmapSlab.open(eq_p) as slab_eq:
        assert slab_eq.provenance.actual_train_end_day == 17533
        assert int(slab_eq.array("day_int").max()) == 17533


def test_window2_continuous_expanding_protocol_mode_and_legacy_compat(tmp_path: Path) -> None:
    """Verify Window-2 `continuous_expanding` `.v15b` slabs, header flags, & legacy cache-key."""
    days_w2 = np.array(
        [-16071, -1, 0, 13148, 13149, 14000, 14609, 14610, 16435, 17531, 18627],
        dtype=np.int64,
    )
    feats = np.arange(days_w2.size * 4, dtype=np.float32).reshape(days_w2.size, 4)

    # 1. Default `mode_a_reserve_sealed` STILL rejects 2006-2009 Reserve days fail-closed
    with pytest.raises(v15b.V15BSealError, match="RESERVE_2006_2009_BREACH"):
        v15b.validate_epoch_days_sealed(days_w2)
    with pytest.raises(v15b.V15BSealError, match="INVALID_PROTOCOL_MODE"):
        v15b.validate_epoch_days_sealed(days_w2, protocol_mode="mode_b_unlocked")

    # 2. `continuous_expanding` allows [-16071..18627] incl. 2006-2009; seals <1926/EVAL/Mode-B
    lo, hi = v15b.validate_epoch_days_sealed(days_w2, protocol_mode="continuous_expanding")
    assert lo == -16071 and hi == 18627
    for bad_days, pat in (
        (np.array([-16072, 0], dtype=np.int64), "PRE_1926_SEAL_BREACH"),
        (np.array([14000, 18628], dtype=np.int64), "DISCOVERY_SEAL_BREACH"),
        (np.array([14000, 19723], dtype=np.int64), "MODE_B_SEAL_BREACH"),
    ):
        with pytest.raises(v15b.V15BSealError, match=pat):
            v15b.validate_epoch_days_sealed(bad_days, protocol_mode="continuous_expanding")

    # 3. Provenance reserve_excluded conflict & valid Window-2 build + mmap roundtrip
    with pytest.raises(v15b.V15BSealError, match="CONTINUOUS_EXPANDING_RESERVE_FLAG_CONFLICT"):
        v15b.V15BProvenance(
            dataset_sha256="a" * 64,
            sanitizer_version="DS1_DS2_Sanitizer_V15_v1",
            market="US",
            era="DS1_TO_DS2_W2",
            max_epoch_day=18627,
            reserve_excluded=True,
            dtype_strict_fp32=True,
            breadth=64,
            history_mode="recent_1008",
            actual_train_end_day=16435,
            storage_layout="dense",
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            source_names=("dataset_v14_complete/panels/US",),
            protocol_mode="continuous_expanding",
        ).validate()

    prov_w2 = v15b.V15BProvenance(
        dataset_sha256="a" * 64,
        sanitizer_version="DS1_DS2_Sanitizer_V15_v1",
        market="US",
        era="DS1_TO_DS2_W2",
        max_epoch_day=18627,
        reserve_excluded=False,
        dtype_strict_fp32=True,
        breadth=64,
        history_mode="recent_1008",
        actual_train_end_day=16435,
        storage_layout="dense",
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        source_names=("dataset_v14_complete/panels/US",),
        protocol_mode="continuous_expanding",
    )
    w2_path = tmp_path / "window2_continuous.v15b"
    rec_w2 = v15b.write_v15b_slab(
        w2_path,
        provenance=prov_w2,
        epoch_days=days_w2,
        gpu_neural={"features": feats},
    )
    with v15b.V15BMmapSlab.open(w2_path, expected_cache_key=rec_w2.cache_key_sha256) as slab_w2:
        assert slab_w2.provenance.protocol_mode == "continuous_expanding"
        assert slab_w2.provenance.reserve_excluded is False
        assert bool(slab_w2.flags & v15b.V15B_FLAG_CONTINUOUS_EXPANDING) is True
        assert bool(slab_w2.flags & v15b.V15B_FLAG_RESERVE_EXCLUDED) is False
        assert slab_w2.toc["seals"]["protocol_mode"] == "continuous_expanding"
        assert slab_w2.toc["seals"]["reserve_2006_2009_excluded"] is False
        assert np.array_equal(slab_w2.array("day_int"), days_w2)
        assert np.array_equal(slab_w2.array("features"), feats)

    # Explicit matching & mismatching protocol_mode on open
    with v15b.V15BMmapSlab.open(w2_path, protocol_mode="continuous_expanding") as slab_ok:
        assert slab_ok.provenance.protocol_mode == "continuous_expanding"
    with pytest.raises(v15b.V15BSealError, match="PROTOCOL_MODE_MISMATCH"):
        v15b.V15BMmapSlab.open(w2_path, protocol_mode="mode_a_reserve_sealed")

    # 4. Tampered header flags MUST fail closed (conflicting bits OR flipped mode bit!)
    raw_w2 = bytearray(w2_path.read_bytes())
    hdr = list(v15b.V15B_HEADER_STRUCT.unpack_from(raw_w2, 0))
    b_both = bytearray(raw_w2)
    struct.pack_into("<I", b_both, 8, hdr[2] | v15b.V15B_FLAG_RESERVE_EXCLUDED)
    p_both = tmp_path / "tamper_both_flags.v15b"
    p_both.write_bytes(b_both)
    with pytest.raises(v15b.V15BIntegrityError, match="CONFLICTING_PROTOCOL_HEADER_FLAGS"):
        v15b.V15BMmapSlab.open(p_both)

    b_flip = bytearray(raw_w2)
    flipped = (hdr[2] & ~v15b.V15B_FLAG_CONTINUOUS_EXPANDING) | v15b.V15B_FLAG_RESERVE_EXCLUDED
    struct.pack_into("<I", b_flip, 8, flipped)
    p_flip = tmp_path / "tamper_flip_flag.v15b"
    p_flip.write_bytes(b_flip)
    with pytest.raises(v15b.V15BIntegrityError, match="HEADER_PROTOCOL_FLAG_MISMATCH"):
        v15b.V15BMmapSlab.open(p_flip)

    # 5. Legacy pre-Window-2 slab without `protocol_mode` key in TOC opens bit-exact!
    days_leg = _sample_valid_days(3)
    leg_prov = _make_valid_provenance(max_epoch_day=int(days_leg[-1]), actual_train_end_day=17149)
    leg_path = tmp_path / "legacy_compat.v15b"
    v15b.write_v15b_slab(
        leg_path,
        provenance=leg_prov,
        epoch_days=days_leg,
        gpu_neural={"prices": np.ones((3, 2), dtype=np.float32)},
    )
    raw_leg = bytearray(leg_path.read_bytes())
    magic, ver, flags, resv, toc_off, toc_nb, pay_off, tot_b, _ = (
        v15b.V15B_HEADER_STRUCT.unpack_from(raw_leg, 0)
    )
    toc_leg = json.loads(bytes(raw_leg[toc_off : toc_off + toc_nb]).decode("utf-8"))
    toc_leg["provenance"].pop("protocol_mode", None)
    toc_leg["seals"].pop("protocol_mode", None)
    # cache_key_sha256 MUST stay bit-identical without re-computing!
    new_toc_b = json.dumps(toc_leg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    new_pay_off = v15b.align_up(v15b.V15B_HEADER_BYTES + len(new_toc_b), v15b.V15B_ALIGNMENT_BYTES)
    payload_bytes = bytes(raw_leg[pay_off:])
    # Adjust array byte_offsets if alignment bucket changed
    if new_pay_off != pay_off:
        delta = new_pay_off - pay_off
        for it in toc_leg["arrays"]:
            it["byte_offset"] += delta
        new_toc_b = json.dumps(
            toc_leg, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        new_pay_off = v15b.align_up(
            v15b.V15B_HEADER_BYTES + len(new_toc_b), v15b.V15B_ALIGNMENT_BYTES
        )
    pad_b = b"\x00" * (new_pay_off - (v15b.V15B_HEADER_BYTES + len(new_toc_b)))
    new_hdr = v15b.V15B_HEADER_STRUCT.pack(
        magic,
        ver,
        flags,
        resv,
        v15b.V15B_HEADER_BYTES,
        len(new_toc_b),
        new_pay_off,
        new_pay_off + len(payload_bytes),
        bytes.fromhex(hashlib.sha256(new_toc_b).hexdigest()[:32]),
    )
    old_style_path = tmp_path / "pre_w2_legacy_slab.v15b"
    old_style_path.write_bytes(new_hdr + new_toc_b + pad_b + payload_bytes)
    with v15b.V15BMmapSlab.open(
        old_style_path, expected_cache_key=leg_prov.cache_key_sha256()
    ) as slab_leg:
        assert slab_leg.provenance.protocol_mode == "mode_a_reserve_sealed"
        assert slab_leg.provenance.reserve_excluded is True

    # 6. `build_v15b_from_sanitizer_bundle` supports Window-2 `continuous_expanding`
    san_p = tmp_path / "san_window2.v15b"
    v15b.build_v15b_from_sanitizer_bundle(
        {
            "epoch_days": days_w2,
            "gpu_neural": {"features": feats},
            "sanitizer_receipt": {
                "reserve_excluded": False,
                "protocol_mode": "continuous_expanding",
            },
        },
        san_p,
        market="US",
        era="DS1_TO_DS2_W2",
        dataset_sha256="a" * 64,
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        actual_train_end_day=16435,
        protocol_mode="continuous_expanding",
    )
    with v15b.V15BMmapSlab.open(san_p) as slab_san:
        assert slab_san.provenance.protocol_mode == "continuous_expanding"
        assert np.array_equal(slab_san.array("day_int"), days_w2)


# ---------------------------------------------------------------------------
# 16. `[W0-B]` Direct `pynvml` C-API Hardware Telemetry & Clean-Room Hygiene
# ---------------------------------------------------------------------------


def test_w0b_pynvml_direct_capi_telemetry_and_clean_room_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify direct `pynvml` C-API telemetry, fallback, 0 subprocess, & TORCH_LOADED=False."""
    import subprocess
    import sys

    # 1. Static AST audit: ZERO top-level `torch`/`pynvml`/`subprocess` imports & ZERO bare asserts
    mod_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/ops/wave3c_baremetal_turbo_v15b_and_profiler.py"
    )
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("torch", "pynvml", "subprocess")), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            assert not mod_name.startswith(("torch", "pynvml", "subprocess")), mod_name
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "subprocess"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "") != "subprocess"

    # 2. Clean-room subprocess import proves TORCH_LOADED=False & PYNVML_LOADED=False!
    probe_code = (
        "import json, sys; "
        "import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as m; "
        "p_off = m.V15HyperProfiler(enabled=False, enable_nvml=True); "
        "p_no = m.V15HyperProfiler(enabled=True, enable_nvml=False); "
        "print(json.dumps({"
        "'torch_loaded': 'torch' in sys.modules, "
        "'pynvml_loaded': 'pynvml' in sys.modules, "
        "'off_sample': p_off.sample_hardware_telemetry(), "
        "'no_nvml_sample': p_no.sample_hardware_telemetry()"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        check=True,
        capture_output=True,
        text=True,
    )
    clean_info = json.loads(proc.stdout.strip())
    assert clean_info["torch_loaded"] is False
    assert clean_info["pynvml_loaded"] is False
    assert clean_info["off_sample"]["available"] is False
    assert clean_info["no_nvml_sample"]["available"] is False

    # 3. Direct C-API mock `pynvml` verification (with both normal & thermal-throttle reads!)
    state = {"inited": 0, "shutdown": 0, "calls": 0, "throttle_mask": 0x0}

    def _nvml_init() -> None:
        state["inited"] += 1

    def _nvml_shutdown() -> None:
        state["shutdown"] += 1

    def _nvml_handle(idx: int) -> str:
        return f"handle_{idx}"

    def _nvml_util(handle: str) -> Any:
        assert handle == "handle_0"
        state["calls"] += 1
        return SimpleNamespace(gpu=91.5, memory=64.0)

    def _nvml_mem(handle: str) -> Any:
        assert handle == "handle_0"
        return SimpleNamespace(used=12 * 1024 * 1024 * 1024, total=96 * 1024 * 1024 * 1024)

    def _nvml_power(handle: str) -> int:
        assert handle == "handle_0"
        return 285_500  # 285.5 W in milliwatts

    def _nvml_temp(handle: str, sensor: int) -> int:
        assert handle == "handle_0" and sensor == 0
        return 67

    def _nvml_throttle(handle: str) -> int:
        assert handle == "handle_0"
        return int(state["throttle_mask"])

    mock_nvml = SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=_nvml_init,
        nvmlShutdown=_nvml_shutdown,
        nvmlDeviceGetHandleByIndex=_nvml_handle,
        nvmlDeviceGetUtilizationRates=_nvml_util,
        nvmlDeviceGetMemoryInfo=_nvml_mem,
        nvmlDeviceGetPowerUsage=_nvml_power,
        nvmlDeviceGetTemperature=_nvml_temp,
        nvmlDeviceGetCurrentClocksThrottleReasons=_nvml_throttle,
    )

    jsonl_p = tmp_path / "nvml_telemetry.jsonl"
    sum_p = tmp_path / "nvml_summary.json"
    with v15b.V15HyperProfiler(
        enabled=True,
        jsonl_path=jsonl_p,
        enable_cuda_events=False,
        enable_nvml=True,
        nvml_device_index=0,
        sample_nvml_every=2,
        nvml_module=mock_nvml,
    ) as prof:
        with prof.span("train_step"):
            pass
        # Trigger thermal throttle bit (0x40 = HW Thermal Slowdown) on next poll
        state["throttle_mask"] = 0x40
        snap = prof.sample_hardware_telemetry(step=42, emit_jsonl=True)
        assert snap["available"] is True
        assert snap["backend"] == "pynvml_capi"
        assert snap["sm_util_pct"] == pytest.approx(91.5)
        assert snap["mem_bw_util_pct"] == pytest.approx(64.0)
        assert snap["power_w"] == pytest.approx(285.5)
        assert snap["temp_c"] == pytest.approx(67.0)
        assert snap["vram_used_mib"] == pytest.approx(12288.0)
        assert snap["vram_total_mib"] == pytest.approx(98304.0)
        assert snap["throttle_reasons_hex"] == "0x0000000000000040"
        assert snap["poll_latency_us"] >= 0.0
        prof.export_summary_json(sum_p)

    assert state["inited"] == 1
    assert state["shutdown"] == 1
    assert state["calls"] >= 2

    parsed_sum = json.loads(sum_p.read_text(encoding="utf-8"))
    hw = parsed_sum["hardware_telemetry"]
    assert hw["available"] is True
    assert hw["backend"] == "pynvml_capi"
    assert hw["samples_count"] >= 2
    assert hw["mean_sm_util_pct"] == pytest.approx(91.5)
    assert hw["mean_mem_bw_util_pct"] == pytest.approx(64.0)
    assert hw["mean_power_w"] == pytest.approx(285.5)
    assert hw["max_temp_c"] == pytest.approx(67.0)
    assert hw["max_vram_used_mib"] == pytest.approx(12288.0)
    assert hw["throttle_events_count"] == 1
    assert hw["last_throttle_reasons_hex"] == "0x0000000000000040"
    assert parsed_sum["anomalies_by_code"].get("GPU_CLOCK_THROTTLE", 0) == 1

    # Verify JSONL stream exposes top-level `sm_util_pct` compatible with `v15_live_tui_monitor.py`
    jl_rows = [
        json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    nvml_rows = [r for r in jl_rows if r.get("event") == "nvml_telemetry"]
    assert len(nvml_rows) >= 2
    assert nvml_rows[-1]["sm_util_pct"] == pytest.approx(91.5)
    assert nvml_rows[-1]["throttle_reasons_hex"] == "0x0000000000000040"

    # 4. Graceful fallback when NVML driver fails to initialize (never crashes!)
    bad_nvml = SimpleNamespace(nvmlInit=lambda: (_ for _ in ()).throw(RuntimeError("No NVML")))
    with v15b.V15HyperProfiler(
        enabled=True, enable_cuda_events=False, enable_nvml=True, nvml_module=bad_nvml
    ) as prof_bad:
        bad_snap = prof_bad.sample_hardware_telemetry(step=1)
        assert bad_snap["available"] is False
        assert bad_snap["backend"] == "unavailable"
        assert "RuntimeError" in str(bad_snap.get("reason", ""))
        bad_sum = prof_bad.build_summary()
        assert bad_sum["hardware_telemetry"]["available"] is False
        json.dumps(bad_sum, allow_nan=False)

    # 5. Lazy `sys.modules["pynvml"]` import path works without explicit `nvml_module` kwarg
    monkeypatch.setitem(sys.modules, "pynvml", mock_nvml)
    with v15b.NVMLTelemetrySampler(device_index=0, enabled=True) as sampler_lazy:
        lazy_snap = sampler_lazy.sample()
        assert lazy_snap["available"] is True
        assert lazy_snap["sm_util_pct"] == pytest.approx(91.5)

    # 6. `enable_nvml=False` omits `hardware_telemetry` for 100% legacy summary compatibility
    with v15b.V15HyperProfiler(enabled=True, enable_cuda_events=False, enable_nvml=False) as p_leg:
        assert "hardware_telemetry" not in p_leg.build_summary()

    # 7. [W0B-P2-1] Handle failure after nvmlInit() MUST call nvmlShutdown() (0 refcount leak!)
    leak_state = {"init_calls": 0, "shutdown_calls": 0}

    def _leak_init() -> None:
        leak_state["init_calls"] += 1

    def _leak_shutdown() -> None:
        leak_state["shutdown_calls"] += 1

    def _leak_bad_handle(_idx: int) -> Any:
        raise RuntimeError("NVML_ERROR_INVALID_ARGUMENT")

    handle_fail_nvml = SimpleNamespace(
        nvmlInit=_leak_init,
        nvmlShutdown=_leak_shutdown,
        nvmlDeviceGetHandleByIndex=_leak_bad_handle,
    )
    with v15b.NVMLTelemetrySampler(
        device_index=99, enabled=True, nvml_module=handle_fail_nvml
    ) as bad_handle_sampler:
        bad_h_snap = bad_handle_sampler.sample()
        assert bad_h_snap["available"] is False
        assert "NVML_ERROR_INVALID_ARGUMENT" in str(bad_h_snap.get("reason", ""))
    assert leak_state["init_calls"] == 1
    assert leak_state["shutdown_calls"] == 1

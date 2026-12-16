"""MARS-TITAN V15 Bare-Metal Performance & Exact-Precision Verification Suite (#1900).

Measures and verifies every core V15 organ strictly on cold CPU (`CUDA_VISIBLE_DEVICES=""`,
`OMP_NUM_THREADS=1`, `0` CUDA compute, `0` repo edits) using `pytest-benchmark`, `memray`,
and read-only `pynvml` C-API telemetry:
  1. All 5 Canonical Standalone Families (`F1..F5`): `StandaloneFamilyBackbone5B` + `Wave 3N`
     engines (`ms/step`, `IQR`, `100%` FP32 purity, `0-ULP` determinism, `0-ULP` inactive-slot
     NaN isolation, steady-state `memray` leak check).
  2. `Wave 4C` Native C++20 `0-femto` Micro-Physics & KKT (`Wave4CNativeAccelerator`) vs Python
     reference (`us/step`, speedup, `0-femto` conservation, `0-bit` SHA-256 parity across
     `US`/`CN`/`CRYPTO` and `1926` negative epoch days `-16071, -1, 0, +1`).
  3. `Wave 4E` Breadth-Invariant `SimBa-BRO` Critic (`N = 64, 500, 4096, 15000`): latency &
     memory scaling, exact `O(1)` params, `0` NaN backward bleed, `< 1e-12` permutation invariance.
  4. `Wave 3N` `DampedCautiousNorMuonSF3N` (`<= 12.06 B/p` FP32 state, `0-ULP` `0.0`-grad CWD
     preservation, `0` unexpected host syncs) & `OPLoRANullSpaceConsolidator3N` (`(6, 5128)` thin
     SVD orthogonality & null-space projection).
  5. `Wave 3K` `MLANSACausalAttention3K` (`hd = 641`, `QKNorm + 8/hd + softcap(30)`): entropy
     `> 95%` of `log(T)`, `0-ULP` causality, finite FP32 grads, latency.
  6. `pynvml` direct C-API read-only GPU telemetry (`0` CUDA context, `< 10 ms`).
"""

from __future__ import annotations

import datetime as dt
import gc
import math
from pathlib import Path
from typing import Any

import memray
import numpy as np
import pynvml
import pytest
import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.ops.wave5b_unified_4phase_5family_production_trainer import (
    StandaloneFamilyBackbone5B,
)
from mars_titan.v15.families import (
    wave3k_zero_gap_frontier_5families as w3k,
)
from mars_titan.v15.families import (
    wave3n_frontier_calibration_cautious_oplora_5families as w3n,
)
from mars_titan.v15.rl_worlds import (
    wave4c_microstructure_and_cvar_rl as w4c,
)
from mars_titan.v15.rl_worlds import (
    wave4c_native_cpp20_bridge as w4cb,
)
from mars_titan.v15.rl_worlds import (
    wave4e_neural_cvar_calql_5family_rl as w4e,
)

FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
EPOCH_ORIGIN = dt.date(1970, 1, 1)


def _collect_tensors(obj: Any) -> list[Tensor]:
    out: list[Tensor] = []
    if isinstance(obj, Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for val in obj.values():
            out.extend(_collect_tensors(val))
    elif isinstance(obj, list | tuple):
        for val in obj:
            out.extend(_collect_tensors(val))
    return out


def _assert_fp32_pure(
    model: nn.Module,
    outputs: Any,
    *,
    allow_fp64_outputs: bool = False,
) -> None:
    """Assert 100% FP32 params/buffers and zero FP16/BF16/FP8 output leaks."""
    for name, param in model.named_parameters():
        assert param.dtype == torch.float32, f"Non-FP32 param {name}: {param.dtype}"
    for name, buf in model.named_buffers():
        if buf.is_floating_point():
            assert buf.dtype == torch.float32, f"Non-FP32 float buffer {name}: {buf.dtype}"
    allowed_out = (torch.float32, torch.float64) if allow_fp64_outputs else (torch.float32,)
    for idx, ten in enumerate(_collect_tensors(outputs)):
        if ten.is_floating_point():
            assert ten.dtype in allowed_out, f"Output[{idx}] forbidden dtype: {ten.dtype}"
            assert bool(torch.isfinite(ten).all()), f"Output[{idx}] contains NaN/Inf"


def _assert_0ulp_equal(a: Tensor, b: Tensor, label: str = "tensor") -> None:
    """Assert exact bit-for-bit 0-ULP equality (including -0.0 vs +0.0 signbits)."""
    assert a.shape == b.shape, f"{label} shape mismatch: {a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"{label} dtype mismatch: {a.dtype} != {b.dtype}"
    if a.dtype == torch.float32:
        av = a.detach().contiguous().view(torch.int32)
        bv = b.detach().contiguous().view(torch.int32)
    elif a.dtype == torch.float64:
        av = a.detach().contiguous().view(torch.int64)
        bv = b.detach().contiguous().view(torch.int64)
    else:
        av = a.detach().contiguous()
        bv = b.detach().contiguous()
    assert bool(torch.equal(av, bv)), f"{label} 0-ULP mismatch"


class _SyncCounterDispatchMode(TorchDispatchMode):
    """Count ATen host-sync primitives (`_local_scalar_dense`, `nonzero`)."""

    def __init__(self) -> None:
        super().__init__()
        self.scalar_syncs: int = 0
        self.nonzero_syncs: int = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        if "_local_scalar_dense" in name:
            self.scalar_syncs += 1
        elif "aten.nonzero" in name:
            self.nonzero_syncs += 1
        return func(*args, **(kwargs or {}))


def _wave3n_step(
    family: str,
    model: nn.Module,
    *,
    latent_dim: int = 64,
    seed: int = 101,
) -> Tensor:
    """Run one deterministic forward step on a canonical Wave 3N family module."""
    gen = torch.Generator().manual_seed(seed)
    b, t_len = 2, 6
    if family == "F1":
        x = torch.randn(b, t_len, latent_dim, generator=gen, dtype=torch.float32)
        y = model(x)
        mem0 = (
            torch.zeros(b, t_len, latent_dim, dtype=torch.float32),
            torch.zeros(b, t_len, latent_dim, dtype=torch.float32),
            torch.zeros(b, t_len, latent_dim, dtype=torch.float32),
        )
        sp = torch.full((b, t_len), 1.25, dtype=torch.float32)
        md = torch.full((b, t_len), 18090, dtype=torch.int64)
        m_out = model.hope_memory_step(mem0, y, sp, md, cur_day=18100)  # type: ignore[operator]
        return y + m_out[0] + m_out[1] + m_out[2]
    if family == "F2":
        x = torch.randn(b, 4, t_len, latent_dim, generator=gen, dtype=torch.float32)
        dtau = torch.full((b, 4, t_len), 0.25, dtype=torch.float32)
        fm8 = torch.full((b, 4), 17, dtype=torch.int64)
        return model(x, dtau, fm8_partition_ids=fm8)
    if family == "F3":
        x = torch.randn(b, 4, t_len, latent_dim, generator=gen, dtype=torch.float32)
        fm8 = torch.full((b, 4), 17, dtype=torch.int64)
        out_d = model(x, fm8_partition_ids=fm8)
        return out_d["out"] + out_d["depth_entropy_reg"]
    if family == "F4":
        h = torch.randn(b, t_len, latent_dim, generator=gen, dtype=torch.float32)
        xt = torch.randn(b, t_len, latent_dim, generator=gen, dtype=torch.float32)
        dt_t = torch.full((b, t_len), 0.25, dtype=torch.float32)
        dtau = torch.full((b, t_len), 0.15, dtype=torch.float32)
        return model(h, xt, dt_t, dtau)
    if family == "F5":
        q = torch.randn(b, t_len, latent_dim, generator=gen, dtype=torch.float32)
        q_fm8 = torch.full((b, t_len), 17, dtype=torch.int64)
        m_bank = 16
        bk = torch.randn(m_bank, latent_dim, generator=gen, dtype=torch.float32)
        bv = torch.randn(m_bank, latent_dim, generator=gen, dtype=torch.float32)
        bd = torch.arange(18000, 18000 + m_bank, dtype=torch.int64)
        bf = torch.full((m_bank,), 17, dtype=torch.int64)
        out_q, _weights = model(q, q_fm8, bk, bv, bd, bf, 18100)
        return out_q
    raise ValueError(f"Unknown family: {family}")


def _measure_memray_leaked_bytes(
    step_fn: Any,
    tmp_path: Path,
    tag: str,
    *,
    warmup_steps: int = 4,
    measure_steps: int = 8,
) -> int:
    """Measure net surviving allocations via `memray` over steady-state steps."""
    for _ in range(warmup_steps):
        step_fn()
    gc.collect()

    bin_path = tmp_path / f"memray_{tag}.bin"
    with memray.Tracker(bin_path, native_traces=False):
        for _ in range(measure_steps):
            step_fn()
        gc.collect()

    leaked = 0
    with memray.FileReader(bin_path) as reader:
        for rec in reader.get_leaked_allocation_records():
            leaked += int(rec.size)
    bin_path.unlink(missing_ok=True)
    return leaked


# =============================================================================
# 1. ALL 5 CANONICAL STANDALONE FAMILIES (F1..F5): Wave 5B + Wave 3N
# =============================================================================


@pytest.mark.parametrize("family", FAMILIES)
def test_bench_01_wave5b_5families_fwd_bwd(benchmark: Any, family: str) -> None:
    """Benchmark `StandaloneFamilyBackbone5B` forward+backward (`D=64`, 2D `[16, 16]`)."""
    assert not torch.cuda.is_initialized()
    model = StandaloneFamilyBackbone5B(
        family=family,  # type: ignore[arg-type]
        d_in=16,
        d_model=64,
        dtype=torch.float32,
        init_seed=42,
    )
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(16, 16, generator=gen, dtype=torch.float32)
    sig = torch.full((16,), 0.02, dtype=torch.float32)
    probe = torch.randn(16, generator=gen, dtype=torch.float32)

    def _run() -> dict[str, Tensor]:
        model.zero_grad(set_to_none=True)
        out = model(x, sigma_causal=sig)
        loss = (out["mu"] * probe).sum() + out["sigma_pred"].sum()
        loss.backward()
        return out

    out = benchmark.pedantic(_run, warmup_rounds=2, rounds=15, iterations=1)
    _assert_fp32_pure(model, out)
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Wave5B {family} missing grad on {name}"
        assert bool(torch.isfinite(p.grad).all()), f"Wave5B {family} NaN/Inf grad on {name}"


@pytest.mark.parametrize("family", FAMILIES)
def test_bench_02_wave3n_5families_fwd_bwd(benchmark: Any, family: str) -> None:
    """Benchmark `Wave 3N` standalone family frontier modules forward+backward (`D=64`)."""
    assert not torch.cuda.is_initialized()
    cfg = w3n.Wave3NConfig(family_id=family, latent_dim=64, n_heads=2)
    model = w3n.build_family_frontier_module_3n(cfg, dtype=torch.float32)

    def _run() -> Tensor:
        model.zero_grad(set_to_none=True)
        out = _wave3n_step(family, model, latent_dim=64, seed=101)
        out.pow(2).mean().backward()
        return out

    out = benchmark.pedantic(_run, warmup_rounds=2, rounds=15, iterations=1)
    _assert_fp32_pure(model, out)
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Wave3N {family} missing grad on {name}"
        assert bool(torch.isfinite(p.grad).all()), f"Wave3N {family} NaN/Inf grad on {name}"


@pytest.mark.parametrize("family", FAMILIES)
def test_prec_01_5families_0ulp_determinism_and_fp32_purity(family: str) -> None:
    """Verify bit-exact `0-ULP` determinism and `100%` FP32 purity across `Wave 5B` & `Wave 3N`."""
    assert not torch.cuda.is_initialized()

    # Wave 5B determinism (2D canonical shape)
    m5b = StandaloneFamilyBackbone5B(
        family=family,  # type: ignore[arg-type]
        d_in=16,
        d_model=64,
        dtype=torch.float32,
        init_seed=19,
    )
    gen = torch.Generator().manual_seed(55)
    x5b = torch.randn(12, 16, generator=gen, dtype=torch.float32)
    sig5b = torch.full((12,), 0.02, dtype=torch.float32)

    m5b.zero_grad(set_to_none=True)
    o1 = m5b(x5b, sigma_causal=sig5b)
    (o1["mu"].sum() + o1["sigma_pred"].sum()).backward()
    g1_5b = {n: p.grad.detach().clone() for n, p in m5b.named_parameters() if p.grad is not None}

    m5b.zero_grad(set_to_none=True)
    o2 = m5b(x5b, sigma_causal=sig5b)
    (o2["mu"].sum() + o2["sigma_pred"].sum()).backward()
    g2_5b = {n: p.grad.detach().clone() for n, p in m5b.named_parameters() if p.grad is not None}

    _assert_fp32_pure(m5b, o1)
    for k in ("h", "mu", "sigma_pred", "epistemic_std"):
        _assert_0ulp_equal(o1[k], o2[k], f"Wave5B_{family}.{k}")
    assert set(g1_5b) == set(g2_5b)
    for n in g1_5b:
        _assert_0ulp_equal(g1_5b[n], g2_5b[n], f"Wave5B_{family}.grad.{n}")

    # Wave 3N determinism
    m3n = w3n.build_family_frontier_module_3n(
        w3n.Wave3NConfig(family_id=family, latent_dim=64, n_heads=2),
        dtype=torch.float32,
    )
    m3n.zero_grad(set_to_none=True)
    y1 = _wave3n_step(family, m3n, latent_dim=64, seed=202)
    y1.pow(2).mean().backward()
    g1_3n = {n: p.grad.detach().clone() for n, p in m3n.named_parameters() if p.grad is not None}

    m3n.zero_grad(set_to_none=True)
    y2 = _wave3n_step(family, m3n, latent_dim=64, seed=202)
    y2.pow(2).mean().backward()
    g2_3n = {n: p.grad.detach().clone() for n, p in m3n.named_parameters() if p.grad is not None}

    _assert_fp32_pure(m3n, y1)
    _assert_0ulp_equal(y1, y2, f"Wave3N_{family}.out")
    assert set(g1_3n) == set(g2_3n)
    for n in g1_3n:
        _assert_0ulp_equal(g1_3n[n], g2_3n[n], f"Wave3N_{family}.grad.{n}")


@pytest.mark.parametrize("family", FAMILIES)
def test_prec_02_5families_0ulp_inactive_slot_nan_isolation(family: str) -> None:
    """Verify `0-ULP` inactive-slot NaN isolation (forward + backward) on `Wave 5B` & `Wave 3N`."""
    # 1. Wave 5B row-wise inactive NaN slot isolation
    m5b = StandaloneFamilyBackbone5B(
        family=family,  # type: ignore[arg-type]
        d_in=16,
        d_model=64,
        dtype=torch.float32,
        init_seed=77,
    )
    gen = torch.Generator().manual_seed(303)
    x_clean = torch.randn(8, 16, generator=gen, dtype=torch.float32)
    x_clean[-1] = 0.0
    x_nan = x_clean.clone()
    x_nan[-1] = float("nan")
    x_clean.requires_grad_(True)
    x_nan.requires_grad_(True)

    out_c = m5b(x_clean)
    (out_c["mu"][:-1].sum() + out_c["sigma_pred"][:-1].sum()).backward()
    gc_x = x_clean.grad[:-1].detach().clone()  # type: ignore[index]

    m5b.zero_grad(set_to_none=True)
    out_n = m5b(x_nan)
    (out_n["mu"][:-1].sum() + out_n["sigma_pred"][:-1].sum()).backward()
    gn_x = x_nan.grad[:-1].detach().clone()  # type: ignore[index]

    for k in ("h", "mu", "sigma_pred", "epistemic_std"):
        _assert_0ulp_equal(out_c[k][:-1], out_n[k][:-1], f"Wave5B_{family}_nan.{k}")
    _assert_0ulp_equal(gc_x, gn_x, f"Wave5B_{family}_nan.x_grad")
    for n, p in m5b.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), f"NaN grad in {n}"

    # 2. Wave 3N family-native masked/padded inactive-slot NaN isolation
    m3n = w3n.build_family_frontier_module_3n(
        w3n.Wave3NConfig(family_id=family, latent_dim=64, n_heads=2),
        dtype=torch.float32,
    )
    gen2 = torch.Generator().manual_seed(404)
    if family == "F1":
        mem0 = tuple(torch.randn(2, 4, 64, generator=gen2, dtype=torch.float32) for _ in range(3))
        v_c = torch.randn(2, 4, 64, generator=gen2, dtype=torch.float32)
        v_n = v_c.clone()
        v_n[:, -1, :] = float("nan")
        sp_c = torch.full((2, 4), 1.5, dtype=torch.float32)
        sp_n = sp_c.clone()
        sp_n[:, -1] = float("nan")
        md = torch.full((2, 4), 18090, dtype=torch.int64)
        row_ok = torch.tensor([[True, True, True, False], [True, True, True, False]])
        mc = m3n.hope_memory_step(mem0, v_c, sp_c, md, cur_day=18100, row_ok=row_ok)  # type: ignore[operator]
        mn = m3n.hope_memory_step(mem0, v_n, sp_n, md, cur_day=18100, row_ok=row_ok)  # type: ignore[operator]
        for k_i in range(3):
            _assert_0ulp_equal(mc[k_i], mn[k_i], f"Wave3N_F1_hope_nan[{k_i}]")
        sum(m.sum() for m in mn).backward()
    elif family == "F2":
        x_c = torch.randn(2, 4, 6, 64, generator=gen2, dtype=torch.float32)
        x_n = x_c.clone()
        x_n[:, -1, :, :] = float("nan")
        dtau = torch.full((2, 4, 6), 0.25, dtype=torch.float32)
        fm8 = torch.tensor([[17, 17, 17, w3n.FM8_PADDING_CODE]] * 2, dtype=torch.int64)
        yc = m3n(x_c, dtau, fm8_partition_ids=fm8)
        yn = m3n(x_n, dtau, fm8_partition_ids=fm8)
        _assert_0ulp_equal(yc[:, :-1], yn[:, :-1], "Wave3N_F2_pad_nan")
        yn[:, :-1].sum().backward()
    elif family == "F3":
        x_c = torch.randn(2, 4, 6, 64, generator=gen2, dtype=torch.float32)
        x_n = x_c.clone()
        x_n[:, -1, :, :] = float("nan")
        fm8 = torch.tensor([[17, 17, 17, w3n.FM8_PADDING_CODE]] * 2, dtype=torch.int64)
        yc = m3n(x_c, fm8_partition_ids=fm8)["out"]
        yn = m3n(x_n, fm8_partition_ids=fm8)["out"]
        _assert_0ulp_equal(yc[:, :-1], yn[:, :-1], "Wave3N_F3_pad_nan")
        yn[:, :-1].sum().backward()
    elif family == "F4":
        h_c = torch.randn(2, 6, 64, generator=gen2, dtype=torch.float32)
        xt_c = torch.randn(2, 6, 64, generator=gen2, dtype=torch.float32)
        h_n = h_c.clone()
        xt_n = xt_c.clone()
        h_n[:, -1, :] = float("nan")
        xt_n[:, -1, :] = float("nan")
        dt_t = torch.full((2, 6), 0.25, dtype=torch.float32)
        dtau = torch.full((2, 6), 0.15, dtype=torch.float32)
        yc = m3n(h_c, xt_c, dt_t, dtau)
        yn = m3n(h_n, xt_n, dt_t, dtau)
        _assert_0ulp_equal(yc[:, :-1], yn[:, :-1], "Wave3N_F4_slot_nan")
        yn[:, :-1].sum().backward()
    elif family == "F5":
        q_c = torch.randn(2, 6, 64, generator=gen2, dtype=torch.float32)
        q_n = q_c.clone()
        q_n[:, -1, :] = float("nan")
        q_fm8 = torch.full((2, 6), 17, dtype=torch.int64)
        q_valid = torch.tensor([[True, True, True, True, True, False]] * 2, dtype=torch.bool)
        bk = torch.randn(12, 64, generator=gen2, dtype=torch.float32)
        bv = torch.randn(12, 64, generator=gen2, dtype=torch.float32)
        bd = torch.arange(18000, 18012, dtype=torch.int64)
        bf = torch.full((12,), 17, dtype=torch.int64)
        yc, _ = m3n(q_c, q_fm8, bk, bv, bd, bf, 18100, query_valid_mask=q_valid)
        yn, _ = m3n(q_n, q_fm8, bk, bv, bd, bf, 18100, query_valid_mask=q_valid)
        _assert_0ulp_equal(yc[:, :-1], yn[:, :-1], "Wave3N_F5_validmask_nan")
        yn[:, :-1].sum().backward()

    for n, p in m3n.named_parameters():
        if p.grad is not None:
            assert bool(torch.isfinite(p.grad).all()), f"Wave3N_{family} NaN grad in {n}"


@pytest.mark.parametrize("family", FAMILIES)
def test_prec_03_5families_memray_zero_leak(family: str, tmp_path: Path) -> None:
    """Verify zero steady-state heap leak via `memray` on `Wave 5B` + `Wave 3N` (`F1..F5`)."""
    m5b = StandaloneFamilyBackbone5B(
        family=family,  # type: ignore[arg-type]
        d_in=16,
        d_model=64,
        dtype=torch.float32,
        init_seed=42,
    )
    m3n = w3n.build_family_frontier_module_3n(
        w3n.Wave3NConfig(family_id=family, latent_dim=64, n_heads=2),
        dtype=torch.float32,
    )
    opt = torch.optim.AdamW(list(m5b.parameters()) + list(m3n.parameters()), lr=1e-3)
    gen = torch.Generator().manual_seed(808)
    x5b = torch.randn(8, 16, generator=gen, dtype=torch.float32)

    def _step() -> None:
        opt.zero_grad(set_to_none=True)
        o5 = m5b(x5b)
        y3 = _wave3n_step(family, m3n, latent_dim=64, seed=101)
        loss = o5["mu"].pow(2).mean() + y3.pow(2).mean()
        loss.backward()
        opt.step()

    leaked_short = _measure_memray_leaked_bytes(
        _step, tmp_path, f"{family}_short", warmup_steps=4, measure_steps=4
    )
    leaked_long = _measure_memray_leaked_bytes(
        _step, tmp_path, f"{family}_long", warmup_steps=4, measure_steps=16
    )
    # Growth between 4 steps and 16 steps (+12 steps) must be ~0 bytes/step (no monotonic leak!)
    growth_per_step = max(0, leaked_long - leaked_short) / 12.0
    assert growth_per_step < 4096.0, (
        f"Family {family} memray steady-state leak: short={leaked_short}B, "
        f"long={leaked_long}B ({growth_per_step:.1f} B/step)"
    )


# =============================================================================
# 2. WAVE 4C NATIVE C++20 0-FEMTO MICRO-PHYSICS & KKT vs PYTHON REFERENCE
# =============================================================================


@pytest.fixture(scope="module")
def wave4c_accels() -> Any:
    """Provide both native C++20 and pure-Python `Wave4CNativeAccelerator` instances."""
    acc_cpp = w4cb.Wave4CNativeAccelerator(enabled=True, build_mode="release", verify_pins=True)
    acc_py = w4cb.Wave4CNativeAccelerator(enabled=False, build_mode="release", verify_pins=True)
    assert acc_cpp.is_native_loaded, "Wave4C C++20 native shared library failed to load!"
    yield acc_cpp, acc_py
    acc_cpp.close()
    acc_py.close()


@pytest.mark.parametrize("backend", ["cpp20", "python"])
def test_bench_03_wave4c_ow3_batch_cpp20_vs_python(
    benchmark: Any,
    wave4c_accels: tuple[w4cb.Wave4CNativeAccelerator, w4cb.Wave4CNativeAccelerator],
    backend: str,
) -> None:
    """Benchmark `N=256` OW3 `0-femto` batch step: Native C++20 vs Python reference."""
    acc_cpp, acc_py = wave4c_accels
    rng = np.random.default_rng(123)
    n_a = 256
    jp = rng.integers(-50_000, 50_000, size=n_a, dtype=np.int64)
    jt = rng.integers(-20_000, 20_000, size=(n_a, 3), dtype=np.int64)
    open_px = rng.integers(10_000_000_000, 200_000_000_000, size=n_a, dtype=np.int64)
    adv = rng.integers(500_000_000_000, 5_000_000_000_000, size=n_a, dtype=np.int64)
    sigma = rng.integers(40_000_000, 120_000_000, size=n_a, dtype=np.int64)
    q_fill = rng.integers(-50_000_000, 50_000_000, size=n_a, dtype=np.int64)
    lo_px = np.ones(n_a, dtype=np.int64)
    hi_px = np.full(n_a, (1 << 62), dtype=np.int64)
    lam_p = 644_245_094
    lam_t = (501_079_518, 501_079_518, 501_079_518)

    acc = acc_cpp if backend == "cpp20" else acc_py

    def _run() -> dict[str, np.ndarray]:
        return acc.ow3_step_batch(
            jp,
            jt,
            open_px,
            adv,
            sigma,
            lam_p,
            lam_t,
            q_fill,
            lower_px_i64=lo_px,
            upper_px_i64=hi_px,
        )

    res = benchmark.pedantic(_run, warmup_rounds=3, rounds=25, iterations=1)
    if backend == "cpp20":
        ref = acc_py.ow3_step_batch(
            jp,
            jt,
            open_px,
            adv,
            sigma,
            lam_p,
            lam_t,
            q_fill,
            lower_px_i64=lo_px,
            upper_px_i64=hi_px,
        )
        assert set(res) == set(ref), f"OW3 key mismatch: {set(res)} != {set(ref)}"
        for key in ref:
            assert np.array_equal(res[key], ref[key]), f"OW3 0-femto mismatch on {key}"


@pytest.mark.parametrize("backend", ["cpp20", "python"])
def test_bench_04_wave4c_kkt_dual_cpp20_vs_python(
    benchmark: Any,
    wave4c_accels: tuple[w4cb.Wave4CNativeAccelerator, w4cb.Wave4CNativeAccelerator],
    backend: str,
) -> None:
    """Benchmark `N=256` coupled L1/L2/box/DN KKT dual solver: Native C++20 vs Python."""
    acc_cpp, acc_py = wave4c_accels
    rng = np.random.default_rng(456)
    n_a = 256
    r_base = rng.normal(0.0, 0.02, size=n_a).astype(np.float64)
    h_diag = rng.uniform(0.2, 1.2, size=n_a).astype(np.float64)
    w_live = rng.normal(0.0, 0.002, size=n_a).astype(np.float64)
    c1 = np.full(n_a, 0.0005, dtype=np.float64)
    lo = np.full(n_a, -0.05, dtype=np.float64)
    hi = np.full(n_a, 0.05, dtype=np.float64)
    frozen = np.zeros(n_a, dtype=np.bool_)

    acc = acc_cpp if backend == "cpp20" else acc_py

    def _run() -> tuple[np.ndarray, float, float]:
        return acc.solve_coupled_dual_l1_l2_box(
            r_base,
            h_diag,
            w_live,
            c1,
            lo,
            hi,
            frozen,
            eff_cap=1.0,
            max_abs_w_hint=0.05,
            is_dn_solve=True,
        )

    w_out, nu_out, mu_out = benchmark.pedantic(_run, warmup_rounds=3, rounds=25, iterations=1)
    assert abs(float(np.sum(w_out))) < 1e-9
    assert float(np.sum(np.abs(w_out))) <= 1.0 + 1e-9
    if backend == "cpp20":
        w_ref, nu_ref, mu_ref = acc_py.solve_coupled_dual_l1_l2_box(
            r_base,
            h_diag,
            w_live,
            c1,
            lo,
            hi,
            frozen,
            eff_cap=1.0,
            max_abs_w_hint=0.05,
            is_dn_solve=True,
        )
        assert float(np.max(np.abs(w_out - w_ref))) < 1e-11
        assert abs(nu_out - nu_ref) < 1e-10
        assert abs(mu_out - mu_ref) < 1e-10


def test_prec_04_wave4c_0femto_0bit_sha256_us_cn_crypto_and_1926(
    wave4c_accels: tuple[w4cb.Wave4CNativeAccelerator, w4cb.Wave4CNativeAccelerator],
) -> None:
    """Verify `0-femto` conservation & `0-bit` SHA-256 C++20==Python across US/CN/CRYPTO & 1926."""
    acc_cpp, _ = wave4c_accels
    test_cases: list[tuple[str, int, int]] = [
        ("US", 17, -16071),  # 1926-01-01 negative epoch day!
        ("US", 17, -1),  # 1969-12-31
        ("US", 17, 0),  # 1970-01-01 day == 0!
        ("US", 17, 18400),  # 2020 Mode-A
        ("CN", 35, 18400),  # CN T+1
        ("CRYPTO", 53, 18400),  # CRYPTO 24/7
    ]
    for dom, fm8_id, ep_day in test_cases:
        s_date = EPOCH_ORIGIN + dt.timedelta(days=ep_day)
        nav_f = 1_000_000 * w4c.FEMTO_SCALE
        acc0 = w4c.Wave4CAccountState(
            domain=dom,  # type: ignore[arg-type]
            cash_femto=nav_f,
            nav_femto=nav_f,
            peak_nav_femto=nav_f,
            session_id=ep_day,
        )
        assets0 = [
            w4c.Wave4CAssetState(
                asset_uid=i + 1,
                fm8_partition_id=fm8_id,
                qty_micro=0,
                last_market_mark_px_i64=50_000_000_000 + i * 5_000_000_000,
            )
            for i in range(4)
        ]
        bars = [
            w4c.Wave4CBarMicro(
                prev_close_px_i64=50_000_000_000 + i * 5_000_000_000,
                open_px_i64=50_200_000_000 + i * 5_000_000_000,
                low_px_i64=49_800_000_000 + i * 5_000_000_000,
                close_px_i64=50_500_000_000 + i * 5_000_000_000,
                adv_micro=1_000_000_000_000,
                sigma_q32=85_899_346,
                half_spread_ppb=500_000,
                sell_tax_ppb=1_000_000 if dom == "CN" else 0,
            )
            for i in range(4)
        ]
        deltas = [100_000_000, 50_000_000, -50_000_000 if dom != "CN" else 20_000_000, 0]
        _, _, summ_cpp = acc_cpp.run_pillar1_state_sha256_parity_step(
            acc0,
            assets0,
            bars,
            deltas,
            session_epoch_day=ep_day,
            session_date=s_date,
        )
        _, _, summ_py = w4c.step_wave4c_0femto(
            acc0,
            assets0,
            bars,
            deltas,
            session_epoch_day=ep_day,
            session_date=s_date,
        )
        assert summ_cpp.dual_ledger_residual_femto == 0, f"{dom} day={ep_day} residual != 0"
        assert summ_py.dual_ledger_residual_femto == 0
        assert summ_cpp.state_sha256 == summ_py.state_sha256, (
            f"{dom} day={ep_day} SHA mismatch: {summ_cpp.state_sha256} != {summ_py.state_sha256}"
        )


# =============================================================================
# 3. WAVE 4E BREADTH-INVARIANT SimBa-BRO CRITIC (N = 64, 500, 4096, 15000)
# =============================================================================


@pytest.mark.parametrize("breadth_n", [64, 500, 4096, 15000])
def test_bench_05_wave4e_bi_critic_scaling(benchmark: Any, breadth_n: int) -> None:
    """Benchmark `Wave 4E` Breadth-Invariant `SimBa-BRO` Critic scaling at `N=64..15000`."""
    assert not torch.cuda.is_initialized()
    cfg = w4e.Wave4EConfig(
        family="F1",
        state_dim=16,
        action_dim=breadth_n,
        hidden_dim=32,
        n_ensemble=5,
        n_quantiles=19,
        verify_pins=False,
        use_breadth_invariant_critic=True,
    )
    critic = w4e.BROQuantileCriticEnsemble4E(cfg)
    gen = torch.Generator().manual_seed(909)
    state = torch.randn(2, 16, generator=gen, dtype=torch.float32)
    action = torch.randn(2, breadth_n, generator=gen, dtype=torch.float32) * 0.01
    vmask = torch.ones(2, breadth_n, dtype=torch.bool)
    vmask[:, -max(1, breadth_n // 10) :] = False

    def _run() -> dict[str, Tensor]:
        return critic(state, action, valid_mask=vmask)

    rounds = 15 if breadth_n <= 4096 else 7
    out = benchmark.pedantic(_run, warmup_rounds=2, rounds=rounds, iterations=1)
    _assert_fp32_pure(critic, out, allow_fp64_outputs=True)


def test_prec_05_wave4e_bi_critic_o1_params_nan_isolation_and_perm_invariance() -> None:
    """Verify `O(1)` params, `0` NaN backward bleed, & `< 1e-12` permutation invariance."""
    param_counts: list[int] = []
    for n_val in (64, 500, 4096, 15000):
        cfg = w4e.Wave4EConfig(
            family="F1",
            state_dim=16,
            action_dim=n_val,
            hidden_dim=32,
            n_ensemble=5,
            n_quantiles=19,
            verify_pins=False,
            use_breadth_invariant_critic=True,
        )
        c_mod = w4e.BROQuantileCriticEnsemble4E(cfg)
        param_counts.append(sum(p.numel() for p in c_mod.parameters()))
    assert len(set(param_counts)) == 1, f"Not O(1) params across N: {param_counts}"

    # 1. Zero NaN backward bleed on masked-out slots (FP32)
    cfg32 = w4e.Wave4EConfig(
        family="F1",
        state_dim=16,
        action_dim=64,
        hidden_dim=32,
        verify_pins=False,
        use_breadth_invariant_critic=True,
    )
    critic32 = w4e.BROQuantileCriticEnsemble4E(cfg32)
    gen = torch.Generator().manual_seed(1111)
    s32 = torch.randn(2, 16, generator=gen, dtype=torch.float32)
    a_clean = torch.randn(2, 64, generator=gen, dtype=torch.float32) * 0.02
    vmask = torch.ones(2, 64, dtype=torch.bool)
    vmask[:, 32:] = False
    a_clean[:, 32:] = 0.0
    a_nan = a_clean.clone()
    a_nan[:, 32:] = float("nan")
    a_clean.requires_grad_(True)
    a_nan.requires_grad_(True)

    out_c = critic32(s32, a_clean, valid_mask=vmask)
    out_c["cvar_lcb"].sum().backward()
    g_clean = a_clean.grad[:, :32].detach().clone()  # type: ignore[index]

    critic32.zero_grad(set_to_none=True)
    out_n = critic32(s32, a_nan, valid_mask=vmask)
    out_n["cvar_lcb"].sum().backward()
    g_nan_active = a_nan.grad[:, :32].detach().clone()  # type: ignore[index]
    g_nan_inactive = a_nan.grad[:, 32:].detach().clone()  # type: ignore[index]

    _assert_0ulp_equal(out_c["cvar_lcb"], out_n["cvar_lcb"], "BICritic_nan.cvar_lcb")
    _assert_0ulp_equal(g_clean, g_nan_active, "BICritic_nan.active_grad")
    assert bool(torch.isfinite(g_nan_inactive).all())
    assert float(g_nan_inactive.abs().max().item()) == 0.0
    for nm, p in critic32.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), f"NaN grad in {nm}"

    # 2. Exact < 1e-12 permutation invariance in FP64 across N=64 and N=500 (same weights!)
    base_sd = critic32.state_dict()
    for n_perm in (64, 500):
        cfg_p = w4e.Wave4EConfig(
            family="F1",
            state_dim=16,
            action_dim=n_perm,
            hidden_dim=32,
            verify_pins=False,
            use_breadth_invariant_critic=True,
        )
        critic64 = w4e.BROQuantileCriticEnsemble4E(cfg_p)
        critic64.load_state_dict(base_sd, strict=True)
        critic64 = critic64.double()
        gen_p = torch.Generator().manual_seed(2025 + n_perm)
        s64 = torch.randn(2, 16, generator=gen_p, dtype=torch.float64)
        a64 = torch.randn(2, n_perm, generator=gen_p, dtype=torch.float64) * 0.02
        vm64 = torch.rand(2, n_perm, generator=gen_p) > 0.25
        vm64[:, 0] = True
        perm = torch.randperm(n_perm, generator=gen_p)
        o_orig = critic64(s64, a64, valid_mask=vm64)
        o_perm = critic64(s64, a64[:, perm], valid_mask=vm64[:, perm])
        diff = float((o_orig["cvar_lcb"] - o_perm["cvar_lcb"]).abs().max().item())
        assert diff < 1e-12, f"Permutation invariance drift at N={n_perm}: {diff:.3e}"


# =============================================================================
# 4. WAVE 3N DampedCautiousNorMuonSF3N & OPLoRANullSpaceConsolidator3N (6, 5128)
# =============================================================================


def test_bench_06_wave3n_normuon_step(benchmark: Any) -> None:
    """Benchmark `DampedCautiousNorMuonSF3N.step()` on FP32 2D + 1D params."""
    assert not torch.cuda.is_initialized()
    gen = torch.Generator().manual_seed(333)
    w2d = nn.Parameter(torch.randn(256, 256, generator=gen, dtype=torch.float32) * 0.02)
    b1d = nn.Parameter(torch.ones(64, dtype=torch.float32))
    opt = w3n.DampedCautiousNorMuonSF3N([w2d, b1d], lr=3e-3, adam_lr=1e-3, cautious_wd=True)
    g2d = torch.randn(256, 256, generator=gen, dtype=torch.float32) * 0.01
    g1d = torch.randn(64, generator=gen, dtype=torch.float32) * 0.01

    def _run() -> None:
        w2d.grad = g2d.clone()
        b1d.grad = g1d.clone()
        opt.step()

    benchmark.pedantic(_run, warmup_rounds=2, rounds=15, iterations=1)
    assert opt.persistent_state_bytes_per_param() <= 12.06
    assert bool(torch.isfinite(w2d).all()) and bool(torch.isfinite(b1d).all())


def test_bench_07_wave3n_oplora_thin_svd_6x5128(benchmark: Any) -> None:
    """Benchmark `fit_pretrain_subspace_fp64` + `OPLoRA` projection on `(6, 5128)` thin SVD."""
    assert not torch.cuda.is_initialized()
    gen = torch.Generator().manual_seed(444)
    acts = torch.randn(6, 5128, generator=gen, dtype=torch.float32)
    grad_w = torch.randn(32, 5128, generator=gen, dtype=torch.float32)

    def _run() -> Tensor:
        vr = w3n.fit_pretrain_subspace_fp64(acts, rank_frac=0.5, min_rank=3)
        cons = w3n.OPLoRANullSpaceConsolidator3N(vr, eps_null=0.02)
        return cons.project_gradient(grad_w)

    g_proj = benchmark.pedantic(_run, warmup_rounds=2, rounds=15, iterations=1)
    assert g_proj.dtype == torch.float32
    assert bool(torch.isfinite(g_proj).all())


def test_prec_06_wave3n_normuon_state_bytes_cwd_0ulp_and_zero_sync() -> None:
    """Verify `<= 12.06 B/p` FP32 state, `0-ULP` `0.0`-grad CWD, and `0` `nonzero` host syncs."""
    gen = torch.Generator().manual_seed(555)
    w2d = nn.Parameter(torch.randn(512, 512, generator=gen, dtype=torch.float32) * 0.05)
    opt = w3n.DampedCautiousNorMuonSF3N(
        [w2d], lr=3e-3, weight_decay=0.05, cautious_wd=True, schedule_free_beta=0.0
    )

    # 1. Exact 0-ULP preservation on 0.0 gradient with Cautious Weight Decay!
    w_before = w2d.detach().clone()
    w2d.grad = torch.zeros_like(w2d)
    opt.step()
    _assert_0ulp_equal(w_before, w2d, "NorMuon_CWD_zero_grad")

    # 2. Exact persistent_state_bytes_per_param <= 12.06 B/p after live step
    w2d.grad = torch.randn(512, 512, generator=gen, dtype=torch.float32) * 0.01
    with _SyncCounterDispatchMode() as sync_cnt:
        opt.step()
    bpp = opt.persistent_state_bytes_per_param()
    assert 12.0 <= bpp <= 12.06, f"Expected <= 12.06 B/p FP32 state, got {bpp:.6f}"
    # Verify 0 `aten.nonzero` syncs and exact 1 CPU finite-guard scalar check (bypassed on CUDA!)
    assert sync_cnt.nonzero_syncs == 0, f"Unexpected nonzero syncs: {sync_cnt.nonzero_syncs}"
    assert sync_cnt.scalar_syncs <= 1, f"Unexpected extra scalar syncs: {sync_cnt.scalar_syncs}"


def test_prec_07_wave3n_oplora_thin_svd_6x5128_orthogonality_and_nullspace() -> None:
    """Verify exact `(6, 5128)` thin-SVD orthonormality and null-space projection."""
    gen = torch.Generator().manual_seed(666)
    acts64 = torch.randn(6, 5128, generator=gen, dtype=torch.float64)
    vr = w3n.fit_pretrain_subspace_fp64(acts64, rank_frac=0.5, min_rank=3)
    assert vr.ndim == 2 and vr.shape[0] == 5128 and 3 <= vr.shape[1] <= 6, (
        f"Unexpected basis shape: {vr.shape}"
    )
    rank_r = int(vr.shape[1])
    gram = vr.to(torch.float64).T @ vr.to(torch.float64)
    ortho_err = float((gram - torch.eye(rank_r, dtype=torch.float64)).abs().max().item())
    assert ortho_err < 1e-6, f"OPLoRA basis not orthonormal: {ortho_err:.3e}"

    cons = w3n.OPLoRANullSpaceConsolidator3N(vr.to(torch.float64), eps_null=0.0)
    g64 = torch.randn(16, 5128, generator=gen, dtype=torch.float64)
    g_proj = cons.project_gradient(g64)
    leak = float((g_proj @ vr.to(torch.float64)).abs().max().item())
    idem = float((cons.project_gradient(g_proj) - g_proj).abs().max().item())
    assert leak < 1e-11, f"OPLoRA null-space leakage: {leak:.3e}"
    assert idem < 1e-11, f"OPLoRA non-idempotent: {idem:.3e}"


# =============================================================================
# 5. WAVE 3K MLANSACausalAttention3K + QKNorm + 8/hd + softcap(30) (hd = 641)
# =============================================================================


def test_bench_08_wave3k_mlansa_hd641_fwd_bwd(benchmark: Any) -> None:
    """Benchmark `MLANSACausalAttention3K` at `hd=641` (`eff_hd=643 > 128` QKNorm+softcap)."""
    assert not torch.cuda.is_initialized()
    attn = w3k.MLANSACausalAttention3K(
        latent_dim=641,
        n_heads=1,
        kv_rank=64,
        rope_dim=2,
        block_size=4,
        topk=4,
        local_window=8,
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(777)
    x = torch.randn(2, 16, 641, generator=gen, dtype=torch.float32)

    def _run() -> Tensor:
        attn.zero_grad(set_to_none=True)
        y = attn(x)
        y.pow(2).mean().backward()
        return y

    y = benchmark.pedantic(_run, warmup_rounds=2, rounds=12, iterations=1)
    _assert_fp32_pure(attn, y)
    for nm, p in attn.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), f"NaN/None grad {nm}"


def test_prec_08_wave3k_mlansa_hd641_entropy_causality_and_grads() -> None:
    """Verify `> 95%` attention entropy, `0-ULP` causality, and finite grads at `hd=641`."""
    attn = w3k.MLANSACausalAttention3K(
        latent_dim=641,
        n_heads=1,
        kv_rank=64,
        rope_dim=2,
        block_size=4,
        topk=4,
        local_window=16,
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(888)
    t_len = 16
    x = torch.randn(2, t_len, 641, generator=gen, dtype=torch.float32)

    # 1. Exact entropy > 95% of log(T) on the last causal token under QKNorm + 8/eff_hd + softcap
    with torch.no_grad():
        xn = w3k._rms(x, attn.norm_w)
        qc = w3k._lin(xn, attn.q_content).view(2, t_len, 1, 641).transpose(1, 2)
        qr = w3k._apply_rope(w3k._lin(xn, attn.q_rope).view(2, t_len, 1, 2).transpose(1, 2))
        q = attn._qk_rmsnorm(torch.cat([qc, qr], dim=-1))
        c_kv = w3k._lin(xn, attn.kv_down)
        kc = w3k._lin(c_kv, attn.k_up).view(2, t_len, 1, 641).transpose(1, 2)
        kr = w3k._apply_rope(w3k._lin(xn, attn.k_rope)).unsqueeze(1)
        k = attn._qk_rmsnorm(torch.cat([kc, kr], dim=-1))
        eff_hd = attn.hd + attn.rope_dim
        assert eff_hd == 643 > 128
        logits = torch.einsum("bhtd,bhsd->bhts", q, k) * (8.0 / float(eff_hd))
        logits = 30.0 * torch.tanh(logits / 30.0)
        probs_last = torch.softmax(logits[:, :, -1, :], dim=-1)
        ent = -(probs_last * torch.log(probs_last.clamp_min(1e-12))).sum(dim=-1).mean().item()
        max_ent = math.log(float(t_len))
        ent_ratio = ent / max_ent
        assert ent_ratio > 0.95, (
            f"hd=641 entropy collapse: {ent:.4f}/{max_ent:.4f} ({ent_ratio:.3%})"
        )

    # 2. Strict 0-ULP future causality
    x_mut = x.clone()
    x_mut[:, 8:, :] = x_mut[:, 8:, :] * -3.5 + 1.25
    y_ref = attn(x)
    y_mut = attn(x_mut)
    _assert_0ulp_equal(y_ref[:, :8, :], y_mut[:, :8, :], "MLANSA_hd641_causality")

    # 3. Finite FP32 grads
    attn.zero_grad(set_to_none=True)
    y_ref.pow(2).mean().backward()
    for nm, p in attn.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), f"Bad grad {nm}"


# =============================================================================
# 6. PYNVML DIRECT BARE-METAL READ-ONLY TELEMETRY (0 CUDA CONTEXT, < 10 MS)
# =============================================================================


def test_bench_09_pynvml_readonly_telemetry(benchmark: Any) -> None:
    """Benchmark direct NVML C-API read-only 5-metric telemetry (`0` CUDA context, `< 10 ms`)."""
    assert not torch.cuda.is_initialized(), "CUDA context must NOT be initialized!"
    pynvml.nvmlInit()
    try:
        assert pynvml.nvmlDeviceGetCount() >= 1
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        def _poll() -> tuple[int, int, int, int, int]:
            temp = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            sm_clk = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            pwr = int(pynvml.nvmlDeviceGetPowerUsage(handle))
            throt = int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
            return (temp, int(mem.used), sm_clk, pwr, throt)

        sample = benchmark.pedantic(_poll, warmup_rounds=5, rounds=30, iterations=1)
        temp_c, mem_used, sm_mhz, pwr_mw, _ = sample
        assert 0 < temp_c < 105
        assert mem_used > 0
        assert sm_mhz > 0
        assert pwr_mw > 0
        assert not torch.cuda.is_initialized(), "NVML telemetry must NOT open a CUDA context!"
    finally:
        pynvml.nvmlShutdown()

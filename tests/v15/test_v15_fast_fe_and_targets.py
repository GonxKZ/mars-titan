"""Comprehensive CPU + Live NVIDIA GB10 GPU Test Suite for V15 Commit 3C.

Tests every kernel, accelerator, and independent FP64 reference oracle in
``mars_titan.v15.kernels.triton_v15_fe_and_targets``:
1. ``fm8_isolated_rank_gauss_fp32`` (Weapon #1A — FM-8 × decision_ts_ns Rank-Gauss)
2. ``scale_only_causal_revin_fp32`` & ``scale_only_revin_denorm_fp32`` (Weapon #1B)
3. ``devolatilized_ledoit_wolf_qis_fp64`` (CE-DENOISE-6 — Closed-Form Devolatilized QIS)
4. ``causal_factor_residualized_targets_fp64`` (Weapon #6 — Causal B8 Residual Targets)
5. ``reconstruct_total_19q_from_idio_fp64`` (Weapon #6 — Calibrated Total-Return 19Q)

Verification guarantees (V15 #1934, #1694, #2242, ml4t-data-leakage, ml4t-lookahead-bias):
- Strict IEEE FP32 / upward FP64 fail-closed rejection (bfloat16, float16, float8, autocast, TF32)
- Literal ``0.000e+00`` FM-8 isolation (reproducing #2242 Crypto-shock attack -> ``0.000e+00``)
- Literal ``0.000e+00`` future prefix causality across all temporal/rolling/target operators
- Literal ``0.000e+00`` permutation equivariance under ties & full signed int64 timestamps
- Honest ``ERA_ABSENT (-1)`` exclusion (literal ``0.0`` & zero participation even with NaN payload)
- QIS strict SPD on ``p <= n`` & singular ``p > n``, symmetry/trace ``<= 1e-12``, scale
  equivariance across ``1e-30 .. 1e30``, and real Frobenius error reduction on Student-t(3.5) GARCH
- ``>= 2.84x`` gradient SNR boost on factor-residualized targets + calibrated ``picp_90 ≈ 0.90``
  monotonic 19Q reconstruction without variance double-counting
- Deterministic Hypothesis (``derandomize=True``) property-based invariants + live CPU & GPU parity
"""

from __future__ import annotations

import math
import time
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor

from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.v15.contracts.types import EARLIEST_VALID_TS_NS, ERA_ABSENT, INT64_MAX, INT64_MIN
from mars_titan.v15.data_pipeline.zero_noise_purifier import rmt_mp_denoise_causal_fp64
from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_QUANTILE_LEVELS,
    NUM_CANONICAL_QUANTILES,
    compute_canonical_quadrature_weights,
)
from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
    FactorResidualTargetsResult,
    assert_strict_ieee_fp32_runtime,
    causal_factor_residualized_targets_fp64,
    causal_factor_residualized_targets_fp64_reference,
    devolatilized_ledoit_wolf_qis_fp64,
    devolatilized_ledoit_wolf_qis_fp64_reference,
    enforce_strict_ieee_fp32,
    fm8_isolated_rank_gauss_fp32,
    fm8_isolated_rank_gauss_fp64_reference,
    reconstruct_total_19q_from_idio_fp64,
    reconstruct_total_19q_from_idio_fp64_reference,
    scale_only_causal_revin_fp32,
    scale_only_causal_revin_fp64_reference,
    scale_only_revin_denorm_fp32,
)

HAS_CUDA: bool = bool(torch.cuda.is_available())
BACKEND_TARGETS: list[tuple[str, str]] = [("cpu", "cpu")]
if HAS_CUDA:
    BACKEND_TARGETS.append(("cuda", "cuda"))


@pytest.fixture(autouse=True)
def _enforce_strict_fp32_guard() -> Any:
    enforce_strict_ieee_fp32()
    yield
    enforce_strict_ieee_fp32()


def _assert_close_oracle(
    actual: Tensor,
    expected_fp64: Tensor,
    *,
    expected_dtype: torch.dtype,
    rtol: float = 1e-6,
    atol: float = 1e-6,
    label: str = "tensor",
) -> None:
    assert actual.dtype == expected_dtype, f"{label}: expected {expected_dtype}, got {actual.dtype}"
    assert tuple(actual.shape) == tuple(expected_fp64.shape), (
        f"{label}: shape {tuple(actual.shape)} != {tuple(expected_fp64.shape)}"
    )
    a64 = actual.detach().to(device="cpu", dtype=torch.float64)
    e64 = expected_fp64.detach().to(device="cpu", dtype=torch.float64)
    assert bool(torch.isfinite(a64).all().item()), f"{label}: non-finite values detected"
    diff = (a64 - e64).abs()
    bound = atol + rtol * e64.abs()
    max_excess = float((diff - bound).max().item()) if diff.numel() > 0 else 0.0
    assert max_excess <= 0.0, (
        f"{label}: max_abs={float(diff.max().item()):.3e}, "
        f"max_rel={float((diff / e64.abs().clamp(min=1e-12)).max().item()):.3e} "
        f"exceeded rtol={rtol}, atol={atol}"
    )


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _build_monotonic_19q(
    lead_shape: tuple[int, ...],
    *,
    scale: float = 0.015,
    mean_shift: float = 0.0,
    seed: int = 11,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    taus = torch.tensor(CANONICAL_QUANTILE_LEVELS, dtype=torch.float64)
    z = torch.special.ndtri(taus)
    n_lead = 1
    for s in lead_shape:
        n_lead *= int(s)
    sig = scale * (0.6 + 0.8 * torch.rand(n_lead, 1, generator=g, dtype=torch.float64))
    mu = mean_shift + 0.002 * torch.randn(n_lead, 1, generator=g, dtype=torch.float64)
    q = mu + sig * z.unsqueeze(0)
    return q.reshape(*lead_shape, NUM_CANONICAL_QUANTILES).to(dtype=dtype)


# ---------------------------------------------------------------------------
# 1. V15 #1934 Precision Policy Fail-Closed Tests (All Public Functions)
# ---------------------------------------------------------------------------


def test_1934_fail_closed_sub_fp32_dtypes_all_functions() -> None:
    """Every public function must reject bf16, fp16, fp8 (if present), and non-float dtypes."""
    bad_dtypes: list[torch.dtype] = [torch.bfloat16, torch.float16, torch.int32]
    if hasattr(torch, "float8_e4m3fn"):
        bad_dtypes.append(torch.float8_e4m3fn)

    fm8 = torch.tensor([17, 17, 34, 34], dtype=torch.int32)
    b_ok = torch.randn(4, 2, dtype=torch.float32)
    cov_ok = torch.eye(2, dtype=torch.float64) * 1e-4
    q_ok = _build_monotonic_19q((4,), dtype=torch.float32)

    for bad_dt in bad_dtypes:
        x_bad = torch.ones((4, 3), dtype=torch.float32).to(dtype=bad_dt)
        with pytest.raises(TypeError, match="1934"):
            fm8_isolated_rank_gauss_fp32(x_bad, fm8)
        with pytest.raises(TypeError, match="1934"):
            scale_only_causal_revin_fp32(x_bad, window=2)
        with pytest.raises(TypeError, match="1934"):
            scale_only_revin_denorm_fp32(x_bad, torch.ones((4, 3), dtype=torch.float32))
        with pytest.raises(TypeError, match="1934"):
            devolatilized_ledoit_wolf_qis_fp64(x_bad)
        with pytest.raises(TypeError, match="1934"):
            causal_factor_residualized_targets_fp64(x_bad, b_ok)
        q_bad = q_ok.to(dtype=bad_dt)
        with pytest.raises(TypeError, match="1934"):
            reconstruct_total_19q_from_idio_fp64(q_bad, b_ok, cov_ok)

    # *_fp32 functions also reject float64 I/O strictly per #1934
    x64 = torch.ones((4, 3), dtype=torch.float64)
    with pytest.raises(TypeError, match="1934"):
        fm8_isolated_rank_gauss_fp32(x64, fm8)
    with pytest.raises(TypeError, match="1934"):
        scale_only_causal_revin_fp32(x64, window=2)
    with pytest.raises(TypeError, match="1934"):
        scale_only_revin_denorm_fp32(x64, torch.ones((4, 3), dtype=torch.float32))


def test_1934_fail_closed_autocast_and_tf32_all_functions() -> None:
    """Active torch.amp.autocast, allow_tf32=True, or non-'highest' matmul precision fail closed."""
    x = torch.randn(6, 4, dtype=torch.float32)
    fm8 = torch.tensor([17, 17, 17, 34, 34, 34], dtype=torch.int32)
    b_load = torch.randn(6, 2, dtype=torch.float32)
    cov = torch.eye(2, dtype=torch.float64) * 1e-4
    q19 = _build_monotonic_19q((6,), dtype=torch.float32)
    scale = torch.ones_like(x)

    def _call_all() -> list[Any]:
        return [
            lambda: fm8_isolated_rank_gauss_fp32(x, fm8),
            lambda: scale_only_causal_revin_fp32(x, window=3),
            lambda: scale_only_revin_denorm_fp32(x, scale),
            lambda: devolatilized_ledoit_wolf_qis_fp64(x),
            lambda: causal_factor_residualized_targets_fp64(x, b_load),
            lambda: reconstruct_total_19q_from_idio_fp64(q19, b_load, cov),
        ]

    # 1. CPU autocast rejection
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        for fn in _call_all():
            with pytest.raises(RuntimeError, match="1934"):
                fn()

    # 2. CUDA autocast rejection (when CUDA available)
    if HAS_CUDA:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for fn in _call_all():
                with pytest.raises(RuntimeError, match="1934"):
                    fn()

    # 3. matmul precision != "highest"
    torch.set_float32_matmul_precision("high")
    try:
        for fn in _call_all():
            with pytest.raises(RuntimeError, match="1934"):
                fn()
    finally:
        enforce_strict_ieee_fp32()

    # 4. allow_tf32=True rejection (cuda.matmul & cudnn)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            for fn in _call_all():
                with pytest.raises(RuntimeError, match="1934"):
                    fn()
        finally:
            enforce_strict_ieee_fp32()

    if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = True
        try:
            for fn in _call_all():
                with pytest.raises(RuntimeError, match="1934"):
                    fn()
        finally:
            enforce_strict_ieee_fp32()

    # 5. Invalid backend & backend='cuda' on CPU tensors
    with pytest.raises(ValueError, match="backend"):
        fm8_isolated_rank_gauss_fp32(x, fm8, backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="CUDA"):
        fm8_isolated_rank_gauss_fp32(x, fm8, backend="cuda")


# ---------------------------------------------------------------------------
# 2. Weapon #1A: fm8_isolated_rank_gauss_fp32
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_rank_gauss_eliminates_2242_crypto_shock_bleed_zero_drift(
    device: str, backend: str
) -> None:
    """Reproduces #2242 (500 US, 300 CN, 100 Crypto) attack: literal 0.000e+00 US drift."""
    g = torch.Generator().manual_seed(2242)
    n_us, n_cn, n_cr, n_f = 500, 300, 100, 16
    x_us = torch.randn(n_us, n_f, generator=g, dtype=torch.float32) * 1.0
    x_cn = torch.randn(n_cn, n_f, generator=g, dtype=torch.float32) * 2.5 + 3.0
    x_cr = torch.randn(n_cr, n_f, generator=g, dtype=torch.float32) * 8.0 - 5.0
    x_mix = torch.cat([x_us, x_cn, x_cr], dim=0)

    # Confirm the legacy unpartitioned defect exists (#2242 live proof)
    legacy_iso = gaussian_rank_features(x_us)
    legacy_mix = gaussian_rank_features(x_mix)[:n_us]
    assert float((legacy_iso - legacy_mix).abs().max().item()) > 0.50

    fm8_us = torch.full((n_us,), 17, dtype=torch.int32)
    fm8_mix = torch.cat(
        [
            fm8_us,
            torch.full((n_cn,), 34, dtype=torch.int32),
            torch.full((n_cr,), 51, dtype=torch.int32),
        ]
    )
    ts_us = torch.full((n_us,), 1_650_000_000_000_000_000, dtype=torch.int64)
    ts_mix = torch.full((n_us + n_cn + n_cr,), 1_650_000_000_000_000_000, dtype=torch.int64)

    out_iso = fm8_isolated_rank_gauss_fp32(
        x_us.to(device), fm8_us.to(device), ts_us.to(device), backend=backend
    ).cpu()
    out_mix = fm8_isolated_rank_gauss_fp32(
        x_mix.to(device), fm8_mix.to(device), ts_mix.to(device), backend=backend
    ).cpu()
    assert float((out_iso - out_mix[:n_us]).abs().max().item()) == 0.0

    # Inject +50.0 and +1e20 Crypto + CN shocks -> literal 0.000e+00 change in US outputs!
    x_shock = x_mix.clone()
    x_shock[n_us : n_us + n_cn] *= -100.0
    x_shock[n_us + n_cn :] += 50.0
    x_shock[n_us + n_cn, 0] = 1e20
    out_shock = fm8_isolated_rank_gauss_fp32(
        x_shock.to(device), fm8_mix.to(device), ts_mix.to(device), backend=backend
    ).cpu()
    assert float((out_shock[:n_us] - out_iso).abs().max().item()) == 0.0

    # Exact parity vs legacy gaussian_rank_features evaluated in upward FP64 (Hazen alpha=0.5)
    legacy_iso_fp64 = gaussian_rank_features(x_us.to(torch.float64)).to(torch.float32)
    assert float((out_iso - legacy_iso_fp64).abs().max().item()) <= 1e-6


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_rank_gauss_ties_permutation_equivariance_era_absent_and_int64_boundaries(
    device: str, backend: str
) -> None:
    """Exact 0.000e+00 permutation equivariance under ties, ERA_ABSENT, and pre-1970 int64 ts."""
    g = torch.Generator().manual_seed(99)
    n, f = 128, 8
    x = torch.randn(n, f, generator=g, dtype=torch.float32)
    # Heavy ties, -0.0 vs +0.0, all-tied feature, FLT_MAX
    x[0:12, 0] = 0.0
    x[12:18, 0] = -0.0
    x[20:30, 1] = 3.1415927
    x[:, 2] = 7.0  # all tied -> must be literal 0.0
    x[5, 3] = float(torch.finfo(torch.float32).max)

    # Full int64 boundary timestamps: INT64_MIN, INT64_MIN+1, 1926 pre-1970, 0, INT64_MAX
    ts_vals = [INT64_MIN, INT64_MIN + 1, EARLIEST_VALID_TS_NS, 0, INT64_MAX]
    ts = torch.tensor([ts_vals[i % len(ts_vals)] for i in range(n)], dtype=torch.int64)
    fm8 = torch.tensor(
        [
            17 if i % 3 == 0 else (34 if i % 3 == 1 else (ERA_ABSENT if i % 9 == 2 else 51))
            for i in range(n)
        ],
        dtype=torch.int32,
    )
    era = torch.ones(n, f, dtype=torch.int8)
    era[3, :] = ERA_ABSENT
    era[7, 4] = ERA_ABSENT
    # Place NaN/Inf payload strictly inside ERA_ABSENT cells -> must stay 0.0 without failing!
    x[fm8 == ERA_ABSENT] = float("nan")
    x[3, :] = float("inf")
    x[7, 4] = float("-inf")

    ref = fm8_isolated_rank_gauss_fp64_reference(x, fm8, ts, era_tag=era)
    out = fm8_isolated_rank_gauss_fp32(
        x.to(device), fm8.to(device), ts.to(device), era_tag=era.to(device), backend=backend
    ).cpu()
    _assert_close_oracle(out, ref, expected_dtype=torch.float32, rtol=1e-6, atol=1e-6)

    # All-tied feature column == literal 0.0
    assert float(out[:, 2].abs().max().item()) == 0.0
    # ERA_ABSENT rows & cells == literal 0.0
    assert float(out[fm8 == ERA_ABSENT].abs().max().item()) == 0.0
    assert float(out[3, :].abs().max().item()) == 0.0
    assert float(out[7, 4].item()) == 0.0

    # Permutation equivariance to LITERAL 0.000e+00 even under ties!
    perm = torch.randperm(n, generator=g)
    out_perm = fm8_isolated_rank_gauss_fp32(
        x[perm].to(device),
        fm8[perm].to(device),
        ts[perm].to(device),
        era_tag=era[perm].to(device),
        backend=backend,
    ).cpu()
    assert float((out_perm - out[perm]).abs().max().item()) == 0.0

    # Non-finite active input -> fail closed under default 'raise', clean 0.0 under 'quarantine'
    x_bad = x.clone()
    active_idx = int(torch.nonzero((fm8 > ERA_ABSENT) & (era[:, 0] > ERA_ABSENT))[0].item())
    x_bad[active_idx, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        fm8_isolated_rank_gauss_fp32(
            x_bad.to(device),
            fm8.to(device),
            ts.to(device),
            era_tag=era.to(device),
            backend=backend,
        )
    out_q = fm8_isolated_rank_gauss_fp32(
        x_bad.to(device),
        fm8.to(device),
        ts.to(device),
        era_tag=era.to(device),
        nonfinite_policy="quarantine",
        backend=backend,
    ).cpu()
    assert float(out_q[active_idx, 0].item()) == 0.0
    assert bool(torch.isfinite(out_q).all().item())


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_rank_gauss_3d_future_causality_and_alpha_modes(device: str, backend: str) -> None:
    """3D [T, N, F] Rank-Gauss has literal 0.000e+00 future drift & exact odd symmetry."""
    g = torch.Generator().manual_seed(31)
    t_len, n, f = 10, 24, 6
    x = torch.randn(t_len, n, f, generator=g, dtype=torch.float32)
    fm8 = torch.tensor([17] * 12 + [34] * 10 + [ERA_ABSENT, ERA_ABSENT], dtype=torch.int32)
    ts = torch.arange(t_len, dtype=torch.int64) * 86_400_000_000_000 + EARLIEST_VALID_TS_NS

    for alpha in (0.0, 0.375, 0.5):
        out = fm8_isolated_rank_gauss_fp32(
            x.to(device), fm8.to(device), ts.to(device), plotting_alpha=alpha, backend=backend
        ).cpu()
        ref = fm8_isolated_rank_gauss_fp64_reference(x, fm8, ts, plotting_alpha=alpha)
        _assert_close_oracle(out, ref, expected_dtype=torch.float32, rtol=1e-6, atol=1e-6)

        # Odd anti-symmetry: rank_gauss(-x) == -rank_gauss(x)
        out_neg = fm8_isolated_rank_gauss_fp32(
            (-x).to(device), fm8.to(device), ts.to(device), plotting_alpha=alpha, backend=backend
        ).cpu()
        assert float((out_neg + out).abs().max().item()) <= 1e-6

    # Mutate future t >= 5 -> literal 0.000e+00 drift on t < 5!
    x_fut = x.clone()
    x_fut[5:] = x_fut[5:] * -50.0 + 1234.0
    out_base = fm8_isolated_rank_gauss_fp32(
        x.to(device), fm8.to(device), ts.to(device), backend=backend
    ).cpu()
    out_fut = fm8_isolated_rank_gauss_fp32(
        x_fut.to(device), fm8.to(device), ts.to(device), backend=backend
    ).cpu()
    assert float((out_fut[:5] - out_base[:5]).abs().max().item()) == 0.0

    # Empty tensor & singleton n_valid == 1 -> literal 0.0
    x_empty = torch.zeros((0, 4), dtype=torch.float32, device=device)
    fm8_empty = torch.zeros((0,), dtype=torch.int32, device=device)
    out_empty = fm8_isolated_rank_gauss_fp32(x_empty, fm8_empty, backend=backend)
    assert out_empty.shape == (0, 4) and out_empty.dtype == torch.float32

    x_one = torch.tensor([[42.0, -7.0]], dtype=torch.float32, device=device)
    fm8_one = torch.tensor([17], dtype=torch.int32, device=device)
    out_one = fm8_isolated_rank_gauss_fp32(x_one, fm8_one, backend=backend).cpu()
    assert float(out_one.abs().max().item()) == 0.0


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    n=st.integers(min_value=1, max_value=32),
    f=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=10_000),
    alpha=st.sampled_from([0.0, 0.375, 0.5]),
)
def test_rank_gauss_hypothesis_invariants(n: int, f: int, seed: int, alpha: float) -> None:
    """Property test (#1694): permutation equivariance, FM-8/ts isolation, ERA_ABSENT, parity."""
    rng = np.random.default_rng(seed)
    # Quantized values guarantee frequent ties!
    raw = np.round(rng.normal(0.0, 2.0, size=(n, f)), 1).astype(np.float32)
    fm8_np = rng.choice([ERA_ABSENT, 17, 34, 51], size=n).astype(np.int32)
    ts_pool = np.array([INT64_MIN, EARLIEST_VALID_TS_NS, 0, INT64_MAX], dtype=np.int64)
    ts_np = rng.choice(ts_pool, size=n).astype(np.int64)
    vm_np = rng.random((n, f)) > 0.15

    x = torch.from_numpy(raw)
    fm8 = torch.from_numpy(fm8_np)
    ts = torch.from_numpy(ts_np)
    vm = torch.from_numpy(vm_np)

    out = fm8_isolated_rank_gauss_fp32(x, fm8, ts, valid_mask=vm, plotting_alpha=alpha)
    ref = fm8_isolated_rank_gauss_fp64_reference(x, fm8, ts, valid_mask=vm, plotting_alpha=alpha)
    _assert_close_oracle(out, ref, expected_dtype=torch.float32, rtol=1e-6, atol=1e-6)

    # Exact ERA_ABSENT / invalid zeroing
    invalid = (~vm) | (fm8 == ERA_ABSENT).unsqueeze(1)
    if bool(invalid.any().item()):
        assert float(out[invalid].abs().max().item()) == 0.0

    # Exact 0.000e+00 permutation equivariance
    perm = torch.from_numpy(rng.permutation(n).astype(np.int64))
    out_p = fm8_isolated_rank_gauss_fp32(
        x[perm], fm8[perm], ts[perm], valid_mask=vm[perm], plotting_alpha=alpha
    )
    assert float((out_p - out[perm]).abs().max().item()) == 0.0

    # Mutating partition 51 causes literal 0.000e+00 drift on partition 17
    if bool((fm8 == 17).any().item()) and bool((fm8 == 51).any().item()):
        x_mut = x.clone()
        x_mut[fm8 == 51] = x_mut[fm8 == 51] * -10.0 + 77.0
        out_mut = fm8_isolated_rank_gauss_fp32(x_mut, fm8, ts, valid_mask=vm, plotting_alpha=alpha)
        assert float((out_mut[fm8 == 17] - out[fm8 == 17]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Weapon #1B: scale_only_causal_revin_fp32 & scale_only_revin_denorm_fp32
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
@pytest.mark.parametrize("scale_mode", ["welford", "mad", "rms"])
@pytest.mark.parametrize("exclude_current", [False, True])
def test_scale_only_causal_revin_oracle_causality_and_era_absent(
    device: str,
    backend: str,
    scale_mode: str,
    exclude_current: bool,
) -> None:
    """Strict 0.000e+00 causality, ERA_ABSENT NaN immunity, and exact FP64 oracle parity."""
    g = torch.Generator().manual_seed(123)
    bsz, t_len, n_f = 6, 32, 5
    x = torch.randn(bsz, t_len, n_f, generator=g, dtype=torch.float32) * 0.02
    # Inject transient 1e4 spike at t=4 exiting window W=8 by t=13 (no cancellation drift!)
    x[:, 4, 0] = 1e4
    # Constant flat track (tests zero 1/eps_floor explosion!)
    x[0, :, 1] = 100.0
    # Large offset + small noise (tests Welford vs naive E[x^2]-E[x]^2 catastrophic cancellation!)
    x[1, :, 2] = 1e4 + torch.randn(t_len, generator=g, dtype=torch.float32) * 0.1

    era = torch.ones((bsz, t_len, n_f), dtype=torch.int8)
    era[:, 0:3, 3] = ERA_ABSENT
    era[2, 10:15, :] = ERA_ABSENT
    fm8 = torch.tensor([17, 17, 34, 34, 51, ERA_ABSENT], dtype=torch.int32)
    # NaN inside ERA_ABSENT cells -> must never fail or contaminate future windows!
    x[era == ERA_ABSENT] = float("nan")
    x[5] = float("inf")

    ref_n, ref_s = scale_only_causal_revin_fp64_reference(
        x,
        window=8,
        scale_mode=scale_mode,  # type: ignore[arg-type]
        era_tag=era,
        fm8_partition_id=fm8,
        exclude_current=exclude_current,
        return_scale=True,
    )
    out_n, out_s = scale_only_causal_revin_fp32(
        x.to(device),
        window=8,
        scale_mode=scale_mode,  # type: ignore[arg-type]
        era_tag=era.to(device),
        fm8_partition_id=fm8.to(device),
        exclude_current=exclude_current,
        return_scale=True,
        backend=backend,
    )
    _assert_close_oracle(
        out_n, ref_n, expected_dtype=torch.float32, rtol=1e-6, atol=1e-6, label=f"norm-{scale_mode}"
    )
    _assert_close_oracle(
        out_s,
        ref_s,
        expected_dtype=torch.float32,
        rtol=1e-6,
        atol=1e-6,
        label=f"scale-{scale_mode}",
    )

    # Exact ERA_ABSENT == 0.0
    out_n_c = out_n.cpu()
    assert float(out_n_c[era == ERA_ABSENT].abs().max().item()) == 0.0
    assert float(out_n_c[5].abs().max().item()) == 0.0
    # Flat window [100, 100, ...] bounded (no 1e8 blowup!)
    assert float(out_n_c[0, 1:, 1].abs().max().item()) <= 1.0001

    # Exact scale-only round-trip denorm (ZERO +mu_w mean shift!)
    rec = scale_only_revin_denorm_fp32(out_n, out_s, era_tag=era.to(device), backend=backend).cpu()
    act = (era > ERA_ABSENT) & (fm8 > ERA_ABSENT).view(bsz, 1, 1)
    max_rt = float(((rec[act] - x[act]).abs() / x[act].abs().clamp(min=1.0)).max().item())
    assert max_rt <= 1e-6

    # Strict 0.000e+00 future causality: mutate t >= 16 -> literal 0.000e+00 change on t < 16!
    x_fut = x.clone()
    x_fut[:, 16:, :] = torch.where(
        era[:, 16:, :] > ERA_ABSENT,
        torch.full_like(x_fut[:, 16:, :], -9999.0),
        x_fut[:, 16:, :],
    )
    out_fut = scale_only_causal_revin_fp32(
        x_fut.to(device),
        window=8,
        scale_mode=scale_mode,  # type: ignore[arg-type]
        era_tag=era.to(device),
        fm8_partition_id=fm8.to(device),
        exclude_current=exclude_current,
        backend=backend,
    ).cpu()
    assert float((out_fut[:, :16, :] - out_n_c[:, :16, :]).abs().max().item()) == 0.0

    # Strict 0.000e+00 cross-FM-8 isolation: mutate Crypto entity 4 -> literal 0.000e+00 on US 0,1
    x_cr = x.clone()
    x_cr[4] = torch.where(era[4] > ERA_ABSENT, torch.full_like(x_cr[4], 54321.0), x_cr[4])
    out_cr = scale_only_causal_revin_fp32(
        x_cr.to(device),
        window=8,
        scale_mode=scale_mode,  # type: ignore[arg-type]
        era_tag=era.to(device),
        fm8_partition_id=fm8.to(device),
        exclude_current=exclude_current,
        backend=backend,
    ).cpu()
    assert float((out_cr[0:2] - out_n_c[0:2]).abs().max().item()) == 0.0


def test_scale_only_revin_avoids_2242_mean_readdition_ic_crash() -> None:
    """Proves #2242: scale-only RevIN preserves positive OOS IC where naive +mu_w crashes < 0."""
    rng = np.random.default_rng(2242)
    t_len, n_assets = 400, 120
    # Short-term reversal process (rho_1 = -0.10) with heteroskedastic asset volatility
    sig_i = rng.uniform(0.005, 0.04, size=(1, n_assets))
    eps = rng.normal(0.0, 1.0, size=(t_len + 1, n_assets)) * sig_i
    r = np.zeros_like(eps)
    for t in range(1, t_len + 1):
        r[t] = -0.10 * r[t - 1] + eps[t]

    x_t = torch.from_numpy(r[:-1].astype(np.float32))  # [T, N]
    y_next = r[1:]  # [T, N]
    x_norm, scale = scale_only_causal_revin_fp32(
        x_t, window=10, scale_mode="welford", time_dim=0, return_scale=True
    )
    # True Bayes-optimal reversal direction on normalized space: y_hat_norm = -0.10 * x_norm
    y_hat_scale_only = scale_only_revin_denorm_fp32(-0.10 * x_norm, scale).numpy()
    # Naive RevIN adds trailing 10-day mean +mu_w back (forcing momentum extrapolation of noise!)
    mu_w = np.zeros_like(r[:-1])
    for t in range(t_len):
        mu_w[t] = r[max(0, t - 9) : t + 1].mean(axis=0)
    y_hat_naive_revin = y_hat_scale_only + mu_w

    ics_scale_only: list[float] = []
    ics_naive: list[float] = []
    for t in range(30, t_len):
        c1 = float(np.corrcoef(y_hat_scale_only[t], y_next[t])[0, 1])
        c2 = float(np.corrcoef(y_hat_naive_revin[t], y_next[t])[0, 1])
        ics_scale_only.append(c1)
        ics_naive.append(c2)

    mean_ic_scale_only = float(np.mean(ics_scale_only))
    mean_ic_naive = float(np.mean(ics_naive))
    assert mean_ic_scale_only > 0.06, f"Expected strong positive IC, got {mean_ic_scale_only:.4f}"
    assert mean_ic_naive < 0.01, f"Expected naive +mu_w IC collapse, got {mean_ic_naive:.4f}"
    assert mean_ic_scale_only - mean_ic_naive > 0.06


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    t_len=st.integers(min_value=2, max_value=24),
    n_f=st.integers(min_value=1, max_value=4),
    window=st.integers(min_value=1, max_value=12),
    mode=st.sampled_from(["welford", "mad", "rms"]),
    c_scale=st.sampled_from([0.05, 0.5, 7.5, 125.0]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_scale_only_revin_hypothesis_causality_and_scale_invariance(
    t_len: int, n_f: int, window: int, mode: str, c_scale: float, seed: int
) -> None:
    """Property test (#1694): 0.000e+00 causality, positive control & c>0 scale invariance."""
    rng = np.random.default_rng(seed)
    x = torch.from_numpy((rng.normal(0.0, 1.0, size=(t_len, n_f))).astype(np.float32))
    cut = t_len // 2
    eps = 1e-4
    out, sc = scale_only_causal_revin_fp32(
        x,
        window=window,
        scale_mode=mode,  # type: ignore[arg-type]
        time_dim=0,
        eps_floor=eps,
        return_scale=True,
    )
    ref = scale_only_causal_revin_fp64_reference(
        x,
        window=window,
        scale_mode=mode,  # type: ignore[arg-type]
        time_dim=0,
        eps_floor=eps,
    )
    _assert_close_oracle(out, ref, expected_dtype=torch.float32, rtol=1e-5, atol=1e-5)

    # Exact scale invariance under positive scaling (c * x, c * eps)
    out_c, sc_c = scale_only_causal_revin_fp32(
        (x * c_scale).to(torch.float32),
        window=window,
        scale_mode=mode,  # type: ignore[arg-type]
        time_dim=0,
        eps_floor=eps * c_scale,
        return_scale=True,
    )
    assert torch.allclose(out_c, out, rtol=1e-5, atol=1e-5)
    assert torch.allclose(sc_c, sc * c_scale, rtol=1e-5, atol=1e-5 * c_scale)

    # Future prefix causality: mutating [cut:] causes literal 0.000e+00 drift in [:cut]
    x_mut = x.clone()
    x_mut[cut:] = x_mut[cut:] * -17.0 + 33.0
    out_mut = scale_only_causal_revin_fp32(
        x_mut,
        window=window,
        scale_mode=mode,  # type: ignore[arg-type]
        time_dim=0,
        eps_floor=eps,
    )
    assert float((out_mut[:cut] - out[:cut]).abs().max().item()) == 0.0

    # Present-bar positive control (exclude_current=False): perturbing cut-1 changes out[cut-1]
    x_pres = x.clone()
    x_pres[cut - 1] = x_pres[cut - 1] + 25.0
    out_pres = scale_only_causal_revin_fp32(
        x_pres,
        window=window,
        scale_mode=mode,  # type: ignore[arg-type]
        time_dim=0,
        eps_floor=eps,
    )
    assert float((out_pres[cut - 1] - out[cut - 1]).abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 4. CE-DENOISE-6: devolatilized_ledoit_wolf_qis_fp64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
@pytest.mark.parametrize(("t_n", "p_n"), [(140, 48), (49, 48), (48, 96), (20, 60)])
def test_qis_spd_symmetry_trace_and_oracle_parity_both_regimes(
    device: str, backend: str, t_n: int, p_n: int
) -> None:
    """QIS guarantees strict SPD, symmetry/trace <= 1e-12, and oracle parity for p<=n & p>n."""
    g = torch.Generator().manual_seed(1000 + t_n + p_n)
    b_fac = torch.randn(p_n, 4, generator=g, dtype=torch.float64) * 0.5
    vols = torch.linspace(0.008, 0.04, p_n, dtype=torch.float64)
    f_shocks = torch.randn(t_n, 4, generator=g, dtype=torch.float64) * 0.015
    idio = torch.randn(t_n, p_n, generator=g, dtype=torch.float64) * vols.unsqueeze(0)
    ret = (f_shocks @ b_fac.T + idio).to(dtype=torch.float32)

    ref = devolatilized_ledoit_wolf_qis_fp64_reference(ret)
    cov = devolatilized_ledoit_wolf_qis_fp64(ret.to(device), backend=backend).cpu()
    _assert_close_oracle(
        cov, ref, expected_dtype=torch.float64, rtol=1e-10, atol=1e-12, label=f"qis-{t_n}-{p_n}"
    )

    # Strictly SPD even for singular p > n panels!
    eigs = torch.linalg.eigvalsh(cov)
    assert float(eigs.min().item()) > 0.0
    # Exact symmetry <= 1e-12
    assert float((cov - cov.T).abs().max().item()) <= 1e-12
    # Exact trace preservation against sample variance sum <= 1e-12 relative
    r64 = ret.to(torch.float64)
    sample_vars = ((r64 - r64.mean(dim=0, keepdim=True)) ** 2).sum(dim=0) / float(t_n - 1)
    tr_expected = float(sample_vars.sum().item())
    tr_actual = float(torch.trace(cov).item())
    assert abs(tr_actual - tr_expected) / max(tr_expected, 1e-30) <= 1e-12


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_qis_extreme_scale_equivariance_1e_30_to_1e30(device: str, backend: str) -> None:
    """Exact covariance scale equivariance cov(c * X) / c^2 == cov(X) across 1e-30 .. 1e30."""
    g = torch.Generator().manual_seed(777)
    ret_base = torch.randn(60, 32, generator=g, dtype=torch.float64)
    cov_base = devolatilized_ledoit_wolf_qis_fp64(ret_base.to(device), backend=backend).cpu()
    base_norm = float(torch.linalg.norm(cov_base, ord="fro").item())

    for scale in (1e-30, 1e-15, 1e15, 1e30):
        cov_s = devolatilized_ledoit_wolf_qis_fp64(
            (ret_base * scale).to(device), backend=backend
        ).cpu()
        assert bool(torch.isfinite(cov_s).all().item())
        assert float(torch.linalg.eigvalsh(cov_s).min().item()) > 0.0
        cov_unscaled = cov_s / (scale * scale)
        rel_err = float(torch.linalg.norm(cov_unscaled - cov_base, ord="fro").item()) / base_norm
        assert rel_err <= 1e-12, f"scale={scale}: rel_err={rel_err:.3e}"


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_qis_fm8_isolation_causality_and_era_absent(device: str, backend: str) -> None:
    """Literal 0.000e+00 FM-8 bleed, 0.000e+00 future drift, and honest ERA_ABSENT 0.0 rows/cols."""
    g = torch.Generator().manual_seed(404)
    t_len, n_us, n_cn, n_abs = 90, 20, 18, 4
    n_tot = n_us + n_cn + n_abs
    ret = torch.randn(t_len, n_tot, generator=g, dtype=torch.float32) * 0.02
    fm8 = torch.tensor([17] * n_us + [34] * n_cn + [ERA_ABSENT] * n_abs, dtype=torch.int32)
    # NaN in ERA_ABSENT columns & future rows > end_idx=59
    ret[:, n_us + n_cn :] = float("nan")
    ret[60:, :] = float("inf")

    cov = devolatilized_ledoit_wolf_qis_fp64(
        ret.to(device),
        fm8_partition_id=fm8.to(device),
        end_idx=59,
        window=50,
        backend=backend,
    ).cpu()

    # Strictly block-diagonal: cross-FM-8 blocks are literal 0.0
    assert float(cov[:n_us, n_us:].abs().max().item()) == 0.0
    assert float(cov[n_us:, :n_us].abs().max().item()) == 0.0
    # ERA_ABSENT rows & cols are literal 0.0
    assert float(cov[n_us + n_cn :, :].abs().max().item()) == 0.0
    assert float(cov[:, n_us + n_cn :].abs().max().item()) == 0.0
    # Active submatrices strictly SPD
    assert float(torch.linalg.eigvalsh(cov[:n_us, :n_us]).min().item()) > 0.0
    assert (
        float(torch.linalg.eigvalsh(cov[n_us : n_us + n_cn, n_us : n_us + n_cn]).min().item()) > 0.0
    )

    # Mutating CN columns AND future rows >= 60 causes literal 0.000e+00 US change!
    ret_mut = ret.clone()
    ret_mut[:60, n_us : n_us + n_cn] = ret_mut[:60, n_us : n_us + n_cn] * -200.0 + 99.0
    ret_mut[60:, :n_us] = -1e10
    cov_mut = devolatilized_ledoit_wolf_qis_fp64(
        ret_mut.to(device),
        fm8_partition_id=fm8.to(device),
        end_idx=59,
        window=50,
        backend=backend,
    ).cpu()
    assert float((cov_mut[:n_us, :n_us] - cov[:n_us, :n_us]).abs().max().item()) == 0.0

    # Present-bar positive causality control: mutating row end_idx=59 changes exclude_current=False
    # output, while leaving exclude_current=True literally 0.000e+00 unchanged!
    cov_excl = devolatilized_ledoit_wolf_qis_fp64(
        ret.to(device),
        fm8_partition_id=fm8.to(device),
        end_idx=59,
        window=50,
        exclude_current=True,
        backend=backend,
    ).cpu()
    ret_pres = ret.clone()
    ret_pres[59, :n_us] = ret_pres[59, :n_us] + 5.0
    cov_pres_incl = devolatilized_ledoit_wolf_qis_fp64(
        ret_pres.to(device),
        fm8_partition_id=fm8.to(device),
        end_idx=59,
        window=50,
        exclude_current=False,
        backend=backend,
    ).cpu()
    cov_pres_excl = devolatilized_ledoit_wolf_qis_fp64(
        ret_pres.to(device),
        fm8_partition_id=fm8.to(device),
        end_idx=59,
        window=50,
        exclude_current=True,
        backend=backend,
    ).cpu()
    assert float((cov_pres_incl[:n_us, :n_us] - cov[:n_us, :n_us]).abs().max().item()) > 0.0
    assert float((cov_pres_excl[:n_us, :n_us] - cov_excl[:n_us, :n_us]).abs().max().item()) == 0.0


def test_qis_heavy_tailed_student_t_3_5_frobenius_reduction_and_speedup() -> None:
    """CE-DENOISE-6 live proof: lower Frobenius error on Student-t(3.5) GARCH & massive speedup."""
    rng = np.random.default_rng(42)
    p, n = 64, 180
    b_true = rng.normal(0.0, 0.5, size=(p, 5))
    d_true = rng.uniform(0.5, 2.5, size=p)
    true_cov = b_true @ b_true.T + np.diag(d_true**2)
    chol = np.linalg.cholesky(true_cov)

    nu = 3.5
    g_draw = rng.normal(size=(n, p)) @ chol.T
    chi2 = rng.chisquare(nu, size=(n, 1))
    h_t = np.ones((n, 1))
    for t in range(1, n):
        h_t[t] = 0.08 + 0.15 * (g_draw[t - 1, 0] ** 2 / true_cov[0, 0]) + 0.77 * h_t[t - 1]
    x_np = g_draw * np.sqrt(((nu - 2.0) / chi2) * h_t)
    true_cov_scaled = true_cov * float(np.mean(h_t))

    xc = x_np - x_np.mean(axis=0, keepdims=True)
    s_samp = (xc.T @ xc) / float(n - 1)
    fro_samp = float(np.linalg.norm(s_samp - true_cov_scaled, "fro"))

    x_t = torch.from_numpy(x_np)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Warm up QIS & RMT-KDE (1 thread avoids OpenMP futex spin on 64x64 LAPACK eigh)
        _ = devolatilized_ledoit_wolf_qis_fp64(x_t, backend="cpu")
        _ = rmt_mp_denoise_causal_fp64(x_np, end_idx=n - 1, method="constant_residual")

        qis_samples: list[float] = []
        for _ in range(10):
            t0 = time.process_time()
            cov_qis = devolatilized_ledoit_wolf_qis_fp64(x_t, backend="cpu").numpy()
            qis_samples.append((time.process_time() - t0) * 1e3)
        t_qis_ms = min(qis_samples)

        rmt_samples: list[float] = []
        for _ in range(3):
            t0 = time.process_time()
            rmt_res = rmt_mp_denoise_causal_fp64(x_np, end_idx=n - 1, method="constant_residual")
            rmt_samples.append((time.process_time() - t0) * 1e3)
        t_rmt_ms = min(rmt_samples)
    finally:
        torch.set_num_threads(prev_threads)

    sig_s = np.sqrt(np.diag(s_samp))
    cov_rmt = (sig_s[:, None] * rmt_res.corr_denoised) * sig_s[None, :]
    fro_rmt = float(np.linalg.norm(cov_rmt - true_cov_scaled, "fro"))
    fro_qis = float(np.linalg.norm(cov_qis - true_cov_scaled, "fro"))

    # >= 30% FroErr drop vs sample, >= 20% vs RMT-KDE, and real speedup (contention-safe bound)
    assert fro_qis < 0.70 * fro_samp, f"FroErr vs sample: {fro_qis:.3f} vs {fro_samp:.3f}"
    assert fro_qis < 0.80 * fro_rmt, f"FroErr vs RMT-KDE: {fro_qis:.3f} vs {fro_rmt:.3f}"
    assert t_rmt_ms / max(t_qis_ms, 1e-6) > 1.5, (
        f"Expected >1.5x QIS speedup over KDE RMT: qis={t_qis_ms:.2f}ms vs rmt={t_rmt_ms:.2f}ms"
    )


@settings(max_examples=15, deadline=None, derandomize=True, database=None)
@given(
    t_n=st.integers(min_value=8, max_value=30),
    p_n=st.integers(min_value=4, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_qis_hypothesis_spd_symmetry_trace_and_isolation(t_n: int, p_n: int, seed: int) -> None:
    """Property test (#1694): SPD, symmetry, trace, FM-8 isolation across both p<=n & p>n."""
    rng = np.random.default_rng(seed)
    x = torch.from_numpy((rng.normal(0.0, 0.05, size=(t_n, p_n))).astype(np.float32))
    fm8 = torch.from_numpy(rng.choice([17, 34], size=p_n).astype(np.int32))
    cov = devolatilized_ledoit_wolf_qis_fp64(x, fm8_partition_id=fm8)
    ref = devolatilized_ledoit_wolf_qis_fp64_reference(x, fm8_partition_id=fm8)
    _assert_close_oracle(cov, ref, expected_dtype=torch.float64, rtol=1e-10, atol=1e-12)
    assert float((cov - cov.T).abs().max().item()) <= 1e-12
    assert float(torch.linalg.eigvalsh(cov).min().item()) > 0.0
    # Exact trace preservation against sample variances (<= 1e-12 relative)
    x64 = x.to(torch.float64)
    sample_vars = ((x64 - x64.mean(dim=0, keepdim=True)) ** 2).sum(dim=0) / float(t_n - 1)
    tr_expected = float(sample_vars.sum().item())
    tr_actual = float(torch.trace(cov).item())
    assert abs(tr_actual - tr_expected) / max(tr_expected, 1e-30) <= 1e-12
    cross = fm8.unsqueeze(1) != fm8.unsqueeze(0)
    if bool(cross.any().item()):
        assert float(cov[cross].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Weapon #6: causal_factor_residualized_targets_fp64 & reconstruct_total_19q
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_factor_residualized_targets_fm8_causality_orthogonality_and_guards(
    device: str, backend: str
) -> None:
    """Tests inference/maturity guards, FM-8 isolation, causality, WLS orthogonality, and parity."""
    g = torch.Generator().manual_seed(606)
    t_len, n_us, n_cn, n_abs, n_h, k_fac = 6, 32, 24, 4, 4, 5
    n_tot = n_us + n_cn + n_abs
    r_raw = torch.randn(t_len, n_tot, n_h, generator=g, dtype=torch.float32) * 0.02
    b_load = torch.randn(t_len, n_tot, k_fac, generator=g, dtype=torch.float32)
    fm8 = torch.tensor([17] * n_us + [34] * n_cn + [ERA_ABSENT] * n_abs, dtype=torch.int32)
    sw = torch.rand(t_len, n_tot, generator=g, dtype=torch.float32) + 0.25

    # NaN in ERA_ABSENT -> ignored cleanly
    r_raw[:, n_us + n_cn :, :] = float("nan")
    b_load[:, n_us + n_cn :, :] = float("nan")

    # 1. Fail-closed on is_inference=True!
    with pytest.raises(RuntimeError, match="inference"):
        causal_factor_residualized_targets_fp64(
            r_raw.to(device), b_load.to(device), is_inference=True, backend=backend
        )

    # 2. Fail-closed on immature labels (matured_at_ts_ns > decision_cutoff_ts_ns)!
    mat_ts = torch.full((t_len, n_tot, n_h), 1000, dtype=torch.int64)
    mat_ts[2, 0, 1] = 2000
    with pytest.raises(ValueError, match="immature"):
        causal_factor_residualized_targets_fp64(
            r_raw.to(device),
            b_load.to(device),
            fm8_partition_id=fm8.to(device),
            matured_at_ts_ns=mat_ts.to(device),
            decision_cutoff_ts_ns=1500,
            backend=backend,
        )

    # 3. Ridge/WLS extraction mode: exact parity with independent FP64 NumPy oracle!
    ref = causal_factor_residualized_targets_fp64_reference(
        r_raw, b_load, fm8_partition_id=fm8, sample_weights=sw, ridge_lambda=1e-6
    )
    res = causal_factor_residualized_targets_fp64(
        r_raw.to(device),
        b_load.to(device),
        fm8_partition_id=fm8.to(device),
        sample_weights=sw.to(device),
        ridge_lambda=1e-6,
        return_details=True,
        backend=backend,
    )
    assert isinstance(res, FactorResidualTargetsResult)
    _assert_close_oracle(
        res.residual_targets, ref, expected_dtype=torch.float64, rtol=1e-11, atol=1e-12
    )
    assert float(res.residual_targets[:, n_us + n_cn :, :].abs().max().item()) == 0.0

    # 4. Exact Stage-3 KKT orthogonality when ridge_lambda=0.0: B_us^T W_us e_us == 0!
    e_ols = causal_factor_residualized_targets_fp64(
        r_raw.to(device),
        b_load.to(device),
        fm8_partition_id=fm8.to(device),
        sample_weights=sw.to(device),
        ridge_lambda=0.0,
        backend=backend,
    ).cpu()
    ortho = torch.einsum(
        "tnk,tn,tnh->tkh",
        b_load[:, :n_us, :].double(),
        sw[:, :n_us].double(),
        e_ols[:, :n_us, :],
    )
    assert float(ortho.abs().max().item()) <= 1e-12

    # 5. Literal 0.000e+00 FM-8 isolation & 0.000e+00 future causality!
    r_mut = r_raw.clone()
    r_mut[:, n_us : n_us + n_cn, :] = r_mut[:, n_us : n_us + n_cn, :] * -100.0 + 7.0
    r_mut[3:, :n_us, :] = 10.0
    e_mut = causal_factor_residualized_targets_fp64(
        r_mut.to(device),
        b_load.to(device),
        fm8_partition_id=fm8.to(device),
        sample_weights=sw.to(device),
        ridge_lambda=1e-6,
        backend=backend,
    ).cpu()
    e_base = res.residual_targets.cpu()
    assert float((e_mut[:3, :n_us, :] - e_base[:3, :n_us, :]).abs().max().item()) == 0.0

    # 6. Explicit realized factor_returns subtraction mode
    f_real = torch.randn(t_len, k_fac, n_h, generator=g, dtype=torch.float32) * 0.015
    ref_exp = causal_factor_residualized_targets_fp64_reference(
        r_raw, b_load, factor_returns=f_real, fm8_partition_id=fm8
    )
    out_exp = causal_factor_residualized_targets_fp64(
        r_raw.to(device),
        b_load.to(device),
        factor_returns=f_real.to(device),
        fm8_partition_id=fm8.to(device),
        backend=backend,
    ).cpu()
    _assert_close_oracle(out_exp, ref_exp, expected_dtype=torch.float64, rtol=1e-12, atol=1e-13)


def test_factor_residualized_targets_proves_2_84x_gradient_snr_boost() -> None:
    """Reproduces Carbon Blueprint §2.1 live [W6-Grad-SNR]: >= 2.84x gradient SNR boost."""
    rng = np.random.default_rng(2026)
    t_len, n_assets, n_sec = 400, 300, 5
    k_fac = 1 + n_sec  # Market + 5 sectors
    # Causal loadings known at t: market beta ~ 1 + N(0, 0.25), sector one-hot
    betas = np.zeros((t_len, n_assets, k_fac), dtype=np.float64)
    betas[:, :, 0] = rng.normal(1.0, 0.25, size=(1, n_assets))
    sec_assign = np.arange(n_assets) % n_sec
    for s in range(n_sec):
        betas[:, sec_assign == s, 1 + s] = 1.0

    # Blueprint §2.1 params: sigma_mkt=1.6%, sigma_sec=1.0%, sigma_idio=1.4%, alpha=0.12%
    f_ret = np.zeros((t_len, k_fac, 1), dtype=np.float64)
    f_ret[:, 0, 0] = rng.normal(0.0, 0.016, size=t_len)
    f_ret[:, 1:, 0] = rng.normal(0.0, 0.010, size=(t_len, n_sec))
    alpha_sig = rng.normal(0.0, 0.0012, size=(t_len, n_assets, 1))
    idio_noise = rng.normal(0.0, 0.014, size=(t_len, n_assets, 1))
    r_total = np.einsum("tnk,tkh->tnh", betas, f_ret) + alpha_sig + idio_noise

    res = causal_factor_residualized_targets_fp64(
        torch.from_numpy(r_total),
        torch.from_numpy(betas),
        ridge_lambda=1e-8,
        return_details=True,
    )
    assert isinstance(res, FactorResidualTargetsResult)
    # Gradient SNR = Var(alpha) / Var(target) -> gain = Var(r_total) / Var(e_residual)
    var_alpha = float(np.var(alpha_sig))
    snr_raw = var_alpha / float(np.var(r_total))
    snr_resid = var_alpha / float(np.var(res.residual_targets.numpy()))
    measured_gain = snr_resid / snr_raw
    assert measured_gain >= 2.84, f"Expected >=2.84x gradient SNR gain, got {measured_gain:.3f}x"
    assert float(res.snr_gain_ratio.mean().item()) >= 2.84


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
@pytest.mark.parametrize("method", ["exact_convolution", "variance_scale"])
def test_reconstruct_total_19q_oracle_parity_monotonicity_and_calibration(
    device: str, backend: str, method: str
) -> None:
    """Verifies exact oracle parity, strict 19Q monotonicity, picp_90 ≈ 0.90, and guards."""
    g = torch.Generator().manual_seed(919)
    n, n_h, k_fac = 40, 4, 5
    q_idio = _build_monotonic_19q((n, n_h), scale=0.014, seed=19, dtype=torch.float32)
    b_load = torch.randn(n, k_fac, generator=g, dtype=torch.float32)
    # Zero-beta asset 0 -> exact identity; degenerate zero-idio asset 1 -> pure factor Gaussian
    b_load[0] = 0.0
    q_idio[1] = 0.002
    a_mat = torch.randn(n_h, k_fac, k_fac, generator=g, dtype=torch.float64) * 0.01
    fcov = torch.bmm(a_mat, a_mat.transpose(-1, -2)) + 1e-4 * torch.eye(k_fac, dtype=torch.float64)
    fmean = torch.randn(n_h, k_fac, generator=g, dtype=torch.float64) * 0.001
    fm8 = torch.tensor([17] * (n - 2) + [ERA_ABSENT, ERA_ABSENT], dtype=torch.int32)
    # NaN in ERA_ABSENT rows -> must stay literal 0.0 without crashing!
    q_idio[-2:] = float("nan")
    b_load[-2:] = float("nan")

    ref = reconstruct_total_19q_from_idio_fp64_reference(
        q_idio,
        b_load,
        fcov,
        factor_mean=fmean,
        fm8_partition_id=fm8,
        method=method,  # type: ignore[arg-type]
    )
    out = reconstruct_total_19q_from_idio_fp64(
        q_idio.to(device),
        b_load.to(device),
        fcov.to(device),
        factor_mean=fmean.to(device),
        fm8_partition_id=fm8.to(device),
        method=method,  # type: ignore[arg-type]
        backend=backend,
    ).cpu()
    _assert_close_oracle(
        out, ref, expected_dtype=torch.float64, rtol=1e-11, atol=1e-12, label=f"19q-{method}"
    )

    # Exact monotonicity on all active rows & literal 0.0 on ERA_ABSENT
    act_q = out[:-2]
    assert bool((act_q[..., 1:] >= act_q[..., :-1]).all().item())
    # Strictly increasing whenever sigma_f > 0 (rows 1..n-3)
    assert bool((act_q[1:, :, 1:] > act_q[1:, :, :-1]).all().item())
    assert float(out[-2:].abs().max().item()) == 0.0
    # Zero-beta asset 0 exact identity (q_total == q_idio)
    assert float((out[0] - q_idio[0].double()).abs().max().item()) <= 1e-15

    # Fail-closed on crossing input quantiles, asymmetric factor_cov, and non-PSD factor_cov
    q_cross = q_idio[:4].clone()
    q_cross[0, 0, 5] = q_cross[0, 0, 4] - 0.05
    with pytest.raises(ValueError, match="crossing"):
        reconstruct_total_19q_from_idio_fp64(
            q_cross.to(device), b_load[:4].to(device), fcov.to(device), backend=backend
        )
    fcov_asym = fcov.clone()
    fcov_asym[0, 0, 1] += 0.5
    with pytest.raises(ValueError, match="symmetric"):
        reconstruct_total_19q_from_idio_fp64(
            q_idio[:4].to(device), b_load[:4].to(device), fcov_asym.to(device), backend=backend
        )
    fcov_neg = -torch.eye(k_fac, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive semidefinite"):
        reconstruct_total_19q_from_idio_fp64(
            q_idio[:4].to(device), b_load[:4].to(device), fcov_neg.to(device), backend=backend
        )


def test_reconstruct_total_19q_picp90_calibration_no_double_counting() -> None:
    """Monte Carlo proof: total-return picp_90 stays calibrated at 0.90 without double-counting."""
    rng = np.random.default_rng(707)
    n_mc = 150_000
    sig_f = 0.016
    sig_e = 0.014
    taus = torch.tensor(CANONICAL_QUANTILE_LEVELS, dtype=torch.float64)
    omega = torch.tensor(compute_canonical_quadrature_weights(), dtype=torch.float64)
    z = torch.special.ndtri(taus)

    b_one = torch.tensor([[1.0]], dtype=torch.float64)
    fcov = torch.tensor([[sig_f * sig_f]], dtype=torch.float64)
    fmean = torch.tensor([0.0005], dtype=torch.float64)

    # 1. Gaussian idiosyncratic + Gaussian factor
    q_idio_g = (sig_e * z).unsqueeze(0)
    r_g = 0.0005 + rng.normal(0.0, sig_f, n_mc) + rng.normal(0.0, sig_e, n_mc)
    picp_raw_g = float(np.mean((r_g >= float(q_idio_g[0, 2])) & (r_g <= float(q_idio_g[0, 16]))))
    assert picp_raw_g < 0.75  # un-convolved idio severely under-covers!

    for method in ("exact_convolution", "variance_scale"):
        q_tot = reconstruct_total_19q_from_idio_fp64(
            q_idio_g,
            b_one,
            fcov,
            factor_mean=fmean,
            method=method,  # type: ignore[arg-type]
        )[0]
        picp_90 = float(np.mean((r_g >= float(q_tot[2])) & (r_g <= float(q_tot[16]))))
        assert 0.885 <= picp_90 <= 0.915, f"{method}: picp_90={picp_90:.4f}"
        # Verify NO variance double-counting: Var(total) ≈ sig_e^2 + sig_f^2
        mu_tot = float((omega * q_tot).sum().item())
        var_tot = float((omega * (q_tot - mu_tot) ** 2).sum().item())
        expected_var = (sig_e**2 + sig_f**2) * 0.988060
        assert abs(var_tot - expected_var) / expected_var < 0.03

    # 2. Heavy-tailed Student-t(4) idiosyncratic + Gaussian factor
    t_draws = rng.standard_t(4.0, 300_000) * (sig_e / math.sqrt(2.0))
    q_idio_t = torch.tensor(
        np.quantile(t_draws, CANONICAL_QUANTILE_LEVELS), dtype=torch.float64
    ).unsqueeze(0)
    r_t = (
        0.0005 + rng.normal(0.0, sig_f, n_mc) + rng.standard_t(4.0, n_mc) * (sig_e / math.sqrt(2.0))
    )
    q_tot_t = reconstruct_total_19q_from_idio_fp64(
        q_idio_t, b_one, fcov, factor_mean=fmean, method="exact_convolution"
    )[0]
    picp_t = float(np.mean((r_t >= float(q_tot_t[2])) & (r_t <= float(q_tot_t[16]))))
    assert 0.885 <= picp_t <= 0.915, f"Student-t exact_convolution picp_90={picp_t:.4f}"


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    n=st.integers(min_value=1, max_value=12),
    k=st.integers(min_value=1, max_value=4),
    method=st.sampled_from(["exact_convolution", "variance_scale"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_reconstruct_19q_hypothesis_monotonicity_shift_and_oracle(
    n: int, k: int, method: str, seed: int
) -> None:
    """Property test (#1694): monotonicity, shift equivariance, and exact FP64 oracle parity."""
    rng = np.random.default_rng(seed)
    q_idio = _build_monotonic_19q((n,), scale=0.02, seed=seed, dtype=torch.float64)
    b = torch.from_numpy(rng.normal(0.0, 1.0, size=(n, k)))
    a = torch.from_numpy(rng.normal(0.0, 0.02, size=(k, k)))
    fcov = a @ a.T + 1e-5 * torch.eye(k, dtype=torch.float64)
    fmean = torch.from_numpy(rng.normal(0.0, 0.01, size=(k,)))

    out = reconstruct_total_19q_from_idio_fp64(
        q_idio,
        b,
        fcov,
        factor_mean=fmean,
        method=method,  # type: ignore[arg-type]
    )
    ref = reconstruct_total_19q_from_idio_fp64_reference(
        q_idio,
        b,
        fcov,
        factor_mean=fmean,
        method=method,  # type: ignore[arg-type]
    )
    _assert_close_oracle(out, ref, expected_dtype=torch.float64, rtol=1e-11, atol=1e-12)
    assert bool((out[:, 1:] >= out[:, :-1]).all().item())

    # Exact shift equivariance: adding constant c to q_idio shifts q_total by +c
    shift = 0.12345
    # Explicit bug-to-property regression: converged Newton root must never be overwritten by mid!
    out_s = reconstruct_total_19q_from_idio_fp64(
        q_idio + shift,
        b,
        fcov,
        factor_mean=fmean,
        method=method,  # type: ignore[arg-type]
    )
    assert float(((out_s - out) - shift).abs().max().item()) <= 1e-12


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_reconstruct_19q_scale_equivariance_and_newton_freeze_regression(
    device: str, backend: str
) -> None:
    """Regresses Newton root-overwrite (seeds 5 & 77) & checks scale equivariance 1e-20..1e20."""
    for n, k, seed in [(1, 1, 5), (2, 3, 77)]:
        rng = np.random.default_rng(seed)
        q_idio = _build_monotonic_19q((n,), scale=0.02, seed=seed, dtype=torch.float64)
        b = torch.from_numpy(rng.normal(0.0, 1.0, size=(n, k)))
        a = torch.from_numpy(rng.normal(0.0, 0.02, size=(k, k)))
        fcov = a @ a.T + 1e-5 * torch.eye(k, dtype=torch.float64)
        fmean = torch.from_numpy(rng.normal(0.0, 0.01, size=(k,)))
        ref = reconstruct_total_19q_from_idio_fp64_reference(
            q_idio, b, fcov, factor_mean=fmean, method="exact_convolution"
        )
        out = reconstruct_total_19q_from_idio_fp64(
            q_idio.to(device),
            b.to(device),
            fcov.to(device),
            factor_mean=fmean.to(device),
            method="exact_convolution",
            backend=backend,
        ).cpu()
        _assert_close_oracle(out, ref, expected_dtype=torch.float64, rtol=1e-11, atol=1e-12)
        shift = 0.12345
        out_s = reconstruct_total_19q_from_idio_fp64(
            (q_idio + shift).to(device),
            b.to(device),
            fcov.to(device),
            factor_mean=fmean.to(device),
            method="exact_convolution",
            backend=backend,
        ).cpu()
        assert float(((out_s - out) - shift).abs().max().item()) <= 1e-12

    # Extreme scale equivariance: scaling (q_idio, sqrt(fcov), fmean) by c scales q_total by c
    q_base = _build_monotonic_19q((4,), scale=1.0, seed=17, dtype=torch.float64)
    b_base = torch.ones((4, 2), dtype=torch.float64) * 0.5
    cov_base = torch.tensor([[1.0, 0.2], [0.2, 0.8]], dtype=torch.float64)
    for method in ("exact_convolution", "variance_scale"):
        out_base = reconstruct_total_19q_from_idio_fp64(
            q_base.to(device),
            b_base.to(device),
            cov_base.to(device),
            method=method,  # type: ignore[arg-type]
            backend=backend,
        ).cpu()
        for scale in (1e-20, 1e20):
            out_sc = reconstruct_total_19q_from_idio_fp64(
                (q_base * scale).to(device),
                b_base.to(device),
                (cov_base * (scale * scale)).to(device),
                method=method,  # type: ignore[arg-type]
                backend=backend,
            ).cpu()
            rel = float(
                ((out_sc / scale - out_base).abs() / out_base.abs().clamp(min=1e-12)).max().item()
            )
            assert rel <= 1e-11, f"method={method} scale={scale}: rel={rel:.3e}"


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    t_len=st.integers(min_value=2, max_value=6),
    n=st.integers(min_value=6, max_value=20),
    n_h=st.integers(min_value=1, max_value=3),
    k=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_factor_residualized_targets_hypothesis_invariants(
    t_len: int, n: int, n_h: int, k: int, seed: int
) -> None:
    """Property test (#1694): FM-8 isolation, future causality, ERA_ABSENT & oracle parity."""
    rng = np.random.default_rng(seed)
    r = torch.from_numpy((rng.normal(0.0, 0.03, size=(t_len, n, n_h))).astype(np.float32))
    b = torch.from_numpy((rng.normal(0.0, 1.0, size=(t_len, n, k))).astype(np.float32))
    fm8 = torch.from_numpy(rng.choice([ERA_ABSENT, 17, 34], size=n).astype(np.int32))

    out = causal_factor_residualized_targets_fp64(r, b, fm8_partition_id=fm8, ridge_lambda=1e-4)
    ref = causal_factor_residualized_targets_fp64_reference(
        r, b, fm8_partition_id=fm8, ridge_lambda=1e-4
    )
    _assert_close_oracle(out, ref, expected_dtype=torch.float64, rtol=1e-11, atol=1e-12)

    if bool((fm8 == ERA_ABSENT).any().item()):
        assert float(out[:, fm8 == ERA_ABSENT, :].abs().max().item()) == 0.0
    cut = t_len // 2
    r_mut = r.clone()
    r_mut[cut:] = r_mut[cut:] * -25.0 + 3.0
    if bool((fm8 == 34).any().item()):
        r_mut[:, fm8 == 34, :] = 99.0
    out_mut = causal_factor_residualized_targets_fp64(
        r_mut, b, fm8_partition_id=fm8, ridge_lambda=1e-4
    )
    if bool((fm8 == 17).any().item()):
        assert (
            float((out_mut[:cut, fm8 == 17, :] - out[:cut, fm8 == 17, :]).abs().max().item()) == 0.0
        )


# ---------------------------------------------------------------------------
# 6. Live Throughput & Speedup Benchmarks (CPU & NVIDIA GB10 GPU)
# ---------------------------------------------------------------------------


def test_live_measured_speedups_cpu_and_gpu() -> None:
    """Verifies real wall-clock speedups of vectorized/Triton kernels vs scalar oracles."""
    g = torch.Generator().manual_seed(2026)

    # 1. Rank-Gauss: N=2048, F=32 across 3 FM-8 markets × 4 timestamps
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x_rg = torch.randn(2048, 32, generator=g, dtype=torch.float32)
        fm8_rg = torch.tensor([17, 34, 51] * 682 + [17, 34], dtype=torch.int32)
        ts_rg = torch.arange(2048, dtype=torch.int64) % 4

        # Use single-thread process_time() + min across repeats to resist host CPU preemption
        t0 = time.process_time()
        ref_rg = fm8_isolated_rank_gauss_fp64_reference(x_rg, fm8_rg, ts_rg)
        t_ref_rg = time.process_time() - t0

        _ = fm8_isolated_rank_gauss_fp32(x_rg, fm8_rg, ts_rg, backend="cpu")
        rg_cpu_times: list[float] = []
        for _ in range(5):
            t0 = time.process_time()
            out_rg_cpu = fm8_isolated_rank_gauss_fp32(x_rg, fm8_rg, ts_rg, backend="cpu")
            rg_cpu_times.append(time.process_time() - t0)
        t_cpu_rg = min(rg_cpu_times)
        _assert_close_oracle(out_rg_cpu, ref_rg, expected_dtype=torch.float32, rtol=1e-6, atol=1e-6)
        assert t_ref_rg / max(t_cpu_rg, 1e-9) > 2.0

        # 2. Scale-Only Causal RevIN (Welford): B=32, T=64, F=16
        x_rv = torch.randn(32, 64, 16, generator=g, dtype=torch.float32) * 0.02
        t0 = time.process_time()
        ref_rv = scale_only_causal_revin_fp64_reference(x_rv, window=20, scale_mode="welford")
        t_ref_rv = time.process_time() - t0

        _ = scale_only_causal_revin_fp32(x_rv, window=20, scale_mode="welford", backend="cpu")
        rv_cpu_times: list[float] = []
        for _ in range(5):
            t0 = time.process_time()
            out_rv_cpu = scale_only_causal_revin_fp32(
                x_rv, window=20, scale_mode="welford", backend="cpu"
            )
            rv_cpu_times.append(time.process_time() - t0)
        t_cpu_rv = min(rv_cpu_times)
        _assert_close_oracle(out_rv_cpu, ref_rv, expected_dtype=torch.float32, rtol=1e-5, atol=1e-5)
        assert t_ref_rv / max(t_cpu_rv, 1e-9) > 5.0

        # 3. 19Q Reconstruction: R=512
        q_19 = _build_monotonic_19q((512,), scale=0.015, seed=512, dtype=torch.float32)
        b_19 = torch.randn(512, 5, generator=g, dtype=torch.float32)
        cov_19 = torch.eye(5, dtype=torch.float64) * 2e-4
        t0 = time.process_time()
        ref_19 = reconstruct_total_19q_from_idio_fp64_reference(q_19, b_19, cov_19)
        t_ref_19 = time.process_time() - t0

        _ = reconstruct_total_19q_from_idio_fp64(q_19, b_19, cov_19, backend="cpu")
        q19_cpu_times: list[float] = []
        for _ in range(5):
            t0 = time.process_time()
            out_19_cpu = reconstruct_total_19q_from_idio_fp64(q_19, b_19, cov_19, backend="cpu")
            q19_cpu_times.append(time.process_time() - t0)
        t_cpu_19 = min(q19_cpu_times)
        _assert_close_oracle(
            out_19_cpu, ref_19, expected_dtype=torch.float64, rtol=1e-11, atol=1e-12
        )
        assert t_ref_19 / max(t_cpu_19, 1e-9) > 5.0
    finally:
        torch.set_num_threads(prev_threads)

    if HAS_CUDA:
        # Verify exact GPU parity + fast GPU execution on live GB10 (min resists MPS jitter)
        x_rg_g, fm8_rg_g, ts_rg_g = x_rg.cuda(), fm8_rg.cuda(), ts_rg.cuda()
        _ = fm8_isolated_rank_gauss_fp32(x_rg_g, fm8_rg_g, ts_rg_g, backend="cuda")
        rg_gpu_times: list[float] = []
        for _ in range(5):
            _sync_device("cuda")
            t0 = time.perf_counter()
            out_rg_gpu = fm8_isolated_rank_gauss_fp32(x_rg_g, fm8_rg_g, ts_rg_g, backend="cuda")
            _sync_device("cuda")
            rg_gpu_times.append(time.perf_counter() - t0)
        t_gpu_rg = min(rg_gpu_times)
        _assert_close_oracle(out_rg_gpu, ref_rg, expected_dtype=torch.float32, rtol=1e-6, atol=1e-6)
        assert t_gpu_rg < t_ref_rg

        x_rv_g = x_rv.cuda()
        _ = scale_only_causal_revin_fp32(x_rv_g, window=20, scale_mode="welford", backend="cuda")
        rv_gpu_times: list[float] = []
        for _ in range(5):
            _sync_device("cuda")
            t0 = time.perf_counter()
            out_rv_gpu = scale_only_causal_revin_fp32(
                x_rv_g, window=20, scale_mode="welford", backend="cuda"
            )
            _sync_device("cuda")
            rv_gpu_times.append(time.perf_counter() - t0)
        t_gpu_rv = min(rv_gpu_times)
        _assert_close_oracle(out_rv_gpu, ref_rv, expected_dtype=torch.float32, rtol=1e-5, atol=1e-5)
        assert t_gpu_rv < t_ref_rv

        q_19_g, b_19_g, cov_19_g = q_19.cuda(), b_19.cuda(), cov_19.cuda()
        _ = reconstruct_total_19q_from_idio_fp64(q_19_g, b_19_g, cov_19_g, backend="cuda")
        q19_gpu_times: list[float] = []
        for _ in range(5):
            _sync_device("cuda")
            t0 = time.perf_counter()
            out_19_gpu = reconstruct_total_19q_from_idio_fp64(
                q_19_g, b_19_g, cov_19_g, backend="cuda"
            )
            _sync_device("cuda")
            q19_gpu_times.append(time.perf_counter() - t0)
        t_gpu_19 = min(q19_gpu_times)
        _assert_close_oracle(
            out_19_gpu, ref_19, expected_dtype=torch.float64, rtol=1e-11, atol=1e-12
        )
        assert t_gpu_19 < t_ref_19


# ---------------------------------------------------------------------------
# 7. Pass 2 Adversarial Audit Regressions (P0-1, P0-2, P1-1..P1-6, P2-1..P2-4)
# ---------------------------------------------------------------------------


def _decimal_solve_2x2_ridge(
    b_np: np.ndarray, r_np: np.ndarray, lam: float, prec: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """100-digit exact Decimal normal-equation solver for 2-column mixed-scale ground truth."""
    with localcontext() as ctx:
        ctx.prec = prec
        b0 = [Decimal.from_float(float(v)) for v in b_np[:, 0]]
        b1 = [Decimal.from_float(float(v)) for v in b_np[:, 1]]
        rv = [Decimal.from_float(float(v)) for v in r_np]
        ld = Decimal.from_float(float(lam))
        g00 = sum((x * x for x in b0), Decimal(0)) + ld
        g01 = sum((x * y for x, y in zip(b0, b1, strict=True)), Decimal(0))
        g11 = sum((y * y for y in b1), Decimal(0)) + ld
        rhs0 = sum((x * y for x, y in zip(b0, rv, strict=True)), Decimal(0))
        rhs1 = sum((x * y for x, y in zip(b1, rv, strict=True)), Decimal(0))
        det = g00 * g11 - g01 * g01
        f0 = (g11 * rhs0 - g01 * rhs1) / det
        f1 = (g00 * rhs1 - g01 * rhs0) / det
        e = np.array(
            [float(y - (x0 * f0 + x1 * f1)) for x0, x1, y in zip(b0, b1, rv, strict=True)],
            dtype=np.float64,
        )
        return np.array([float(f0), float(f1)], dtype=np.float64), e


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p0_1_rank_deficient_and_barra_factor_residualization(device: str, backend: str) -> None:
    """P0-1: exact SVD min-norm residuals on collinear, Barra, identical, and K>N_valid panels."""
    # 1. Collinear 3-factor (b2 = b0 + b1) on BOTH shared-horizon and non-shared-horizon paths
    g = torch.Generator().manual_seed(11)
    r = torch.randn(2, 16, 4, generator=g, dtype=torch.float64) * 0.02
    b = torch.randn(2, 16, 3, generator=g, dtype=torch.float64)
    b[:, :, 2] = b[:, :, 0] + b[:, :, 1]
    ref_shared = causal_factor_residualized_targets_fp64_reference(r, b, ridge_lambda=0.0)
    out_shared = causal_factor_residualized_targets_fp64(
        r.to(device), b.to(device), ridge_lambda=0.0, backend=backend
    ).cpu()
    assert bool(torch.isfinite(out_shared).all().item())
    assert float((out_shared - ref_shared).abs().max().item()) <= 1e-13
    assert float(torch.bmm(b.transpose(1, 2), out_shared).abs().max().item()) <= 1e-13

    # Non-shared-horizon mask forces per-horizon path
    vm = torch.ones(2, 16, 4, dtype=torch.bool)
    vm[0, 0, 1] = False
    ref_ns = causal_factor_residualized_targets_fp64_reference(
        r, b, valid_mask=vm, ridge_lambda=0.0
    )
    out_ns = causal_factor_residualized_targets_fp64(
        r.to(device), b.to(device), valid_mask=vm.to(device), ridge_lambda=0.0, backend=backend
    ).cpu()
    assert bool(torch.isfinite(out_ns).all().item())
    assert float((out_ns - ref_ns).abs().max().item()) <= 1e-13

    # 2. Standard Barra model: Market=1 + 5 one-hot sector dummies summing to 1
    n_b = 30
    r_b = torch.randn(1, n_b, 2, generator=g, dtype=torch.float64) * 0.02
    sectors = torch.arange(n_b) % 5
    dummies = torch.nn.functional.one_hot(sectors, num_classes=5).to(torch.float64)
    b_barra = torch.cat([torch.ones(n_b, 1, dtype=torch.float64), dummies], dim=1).unsqueeze(0)
    ref_b = causal_factor_residualized_targets_fp64_reference(r_b, b_barra, ridge_lambda=0.0)
    out_b = causal_factor_residualized_targets_fp64(
        r_b.to(device), b_barra.to(device), ridge_lambda=0.0, backend=backend
    ).cpu()
    assert float((out_b - ref_b).abs().max().item()) <= 1e-13
    assert float(torch.bmm(b_barra.transpose(1, 2), out_b).abs().max().item()) <= 1e-13

    # 3. Two identical columns: equal min-norm factor coefficients & zero KKT residual
    r_dup = torch.randn(1, 16, 2, generator=g, dtype=torch.float64) * 0.02
    b_dup = torch.randn(1, 16, 2, generator=g, dtype=torch.float64)
    b_dup[:, :, 1] = b_dup[:, :, 0]
    res_dup = causal_factor_residualized_targets_fp64(
        r_dup.to(device), b_dup.to(device), ridge_lambda=0.0, return_details=True, backend=backend
    )
    assert isinstance(res_dup, FactorResidualTargetsResult)
    e_dup = res_dup.residual_targets.cpu()
    assert res_dup.factor_returns_hat is not None
    f_dup = res_dup.factor_returns_hat.cpu()
    assert float(torch.bmm(b_dup.transpose(1, 2), e_dup).abs().max().item()) <= 1e-13
    assert float((f_dup[:, 0, :] - f_dup[:, 1, :]).abs().max().item()) <= 1e-13

    # 4. Masked underdetermined rank-deficient: N=6, N_valid=2, K=8
    r_ud = torch.randn(1, 6, 2, generator=g, dtype=torch.float64) * 0.02
    b_ud = torch.randn(1, 6, 8, generator=g, dtype=torch.float64)
    vm_ud = torch.tensor([True, True, False, False, False, False]).view(1, 6, 1).expand(1, 6, 2)
    ref_ud = causal_factor_residualized_targets_fp64_reference(
        r_ud, b_ud, valid_mask=vm_ud, ridge_lambda=0.0
    )
    out_ud = causal_factor_residualized_targets_fp64(
        r_ud.to(device),
        b_ud.to(device),
        valid_mask=vm_ud.to(device),
        ridge_lambda=0.0,
        backend=backend,
    ).cpu()
    assert bool(torch.isfinite(out_ud).all().item())
    assert float((out_ud - ref_ud).abs().max().item()) <= 1e-13

    # 5. Huge-scale Barra * 1e15, ridge_lambda=1e-6 (Cholesky singular fallback + reference oracle)
    b_big = b_barra * 1e15
    ref_big = causal_factor_residualized_targets_fp64_reference(r_b, b_big, ridge_lambda=1e-6)
    res_big = causal_factor_residualized_targets_fp64(
        r_b.to(device), b_big.to(device), ridge_lambda=1e-6, return_details=True, backend=backend
    )
    assert isinstance(res_big, FactorResidualTargetsResult)
    assert res_big.factor_returns_hat is not None
    assert bool(torch.isfinite(res_big.residual_targets).all().item())
    assert float((res_big.residual_targets.cpu() - ref_big).abs().max().item()) <= 1e-13
    # Minimum Euclidean norm limit: exact match to CPU Tikhonov/SVD pinv
    f_pinv = torch.linalg.pinv(b_big[0]) @ r_b[0]
    f_norm_got = float(torch.linalg.norm(res_big.factor_returns_hat.cpu()[0]).item())
    f_norm_exp = float(torch.linalg.norm(f_pinv).item())
    assert abs(f_norm_got - f_norm_exp) / max(f_norm_exp, 1e-30) <= 1e-12


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p1_4_mixed_scale_and_correlated_ridge_vs_100digit_decimal(
    device: str, backend: str
) -> None:
    """P1-4: 100-digit Decimal exact ground truth on [1e15*u0, 1e-5*u1] and [1e8*u0, u0+1e-5*u1]."""
    rng = np.random.default_rng(1234)
    n_obs = 20
    q_mat, _ = np.linalg.qr(rng.normal(size=(n_obs, 2)))
    u0, u1 = q_mat[:, 0], q_mat[:, 1]
    noise = rng.normal(0.0, 1e-4, size=n_obs)

    # Case A: orthogonal columns spanning 20 orders of magnitude [1e15*u0, 1e-5*u1]
    b_orth = np.column_stack([1e15 * u0, 1e-5 * u1])
    f_true_a = np.array([1e-17, 1e3], dtype=np.float64)
    r_a = b_orth @ f_true_a + noise
    for lam in (0.0, 1e-6, 1e-12):
        f_ex, e_ex = _decimal_solve_2x2_ridge(b_orth, r_a, lam)
        res = causal_factor_residualized_targets_fp64(
            torch.from_numpy(r_a).view(1, n_obs, 1).to(device),
            torch.from_numpy(b_orth).view(1, n_obs, 2).to(device),
            ridge_lambda=lam,
            return_details=True,
            backend=backend,
        )
        assert isinstance(res, FactorResidualTargetsResult)
        assert res.factor_returns_hat is not None
        e_got = res.residual_targets.cpu().numpy().reshape(n_obs)
        f_got = res.factor_returns_hat.cpu().numpy().reshape(2)
        assert float(np.max(np.abs(e_got - e_ex))) <= 1e-14
        assert abs(f_got[1] - f_ex[1]) / max(abs(f_ex[1]), 1.0) <= 1e-12
        ref_a = (
            causal_factor_residualized_targets_fp64_reference(
                torch.from_numpy(r_a).view(1, n_obs, 1),
                torch.from_numpy(b_orth).view(1, n_obs, 2),
                ridge_lambda=lam,
            )
            .numpy()
            .reshape(n_obs)
        )
        assert float(np.max(np.abs(e_got - ref_a))) <= 1e-14

    # Case B: correlated mixed-scale [1e8*u0, u0 + 1e-5*u1] (normal eqs square kappa -> 1e26)
    b_corr = np.column_stack([1e8 * u0, u0 + 1e-5 * u1])
    f_true_b = np.array([1e-10, 1.0], dtype=np.float64)
    r_b = b_corr @ f_true_b + noise
    for lam in (0.0, 1e-12, 1e-14, 1e-18):
        f_ex, e_ex = _decimal_solve_2x2_ridge(b_corr, r_b, lam)
        res = causal_factor_residualized_targets_fp64(
            torch.from_numpy(r_b).view(1, n_obs, 1).to(device),
            torch.from_numpy(b_corr).view(1, n_obs, 2).to(device),
            ridge_lambda=lam,
            return_details=True,
            backend=backend,
        )
        assert isinstance(res, FactorResidualTargetsResult)
        assert res.factor_returns_hat is not None
        e_got = res.residual_targets.cpu().numpy().reshape(n_obs)
        f_got = res.factor_returns_hat.cpu().numpy().reshape(2)
        assert float(np.max(np.abs(f_got - f_ex))) <= 1e-8, f"lam={lam}: f_got={f_got}, f_ex={f_ex}"
        assert float(np.max(np.abs(e_got - e_ex))) <= 1e-12


@settings(max_examples=15, deadline=None, derandomize=True, database=None)
@given(
    n_obs=st.integers(min_value=3, max_value=18),
    k_fac=st.integers(min_value=2, max_value=8),
    rank=st.integers(min_value=1, max_value=4),
    ridge=st.sampled_from([0.0, 1e-12, 1e-6]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_p0_1_hypothesis_rank_deficient_factor_targets(
    n_obs: int, k_fac: int, rank: int, ridge: float, seed: int
) -> None:
    """Property test (#1694): rank-deficient/underdetermined factor targets on CPU & CUDA."""
    rng = np.random.default_rng(seed)
    eff_rank = min(rank, n_obs, k_fac)
    u = rng.normal(size=(n_obs, eff_rank))
    v = rng.normal(size=(eff_rank, k_fac))
    b_np = u @ v
    r_np = rng.normal(0.0, 0.02, size=(n_obs, 2))
    r_t = torch.from_numpy(r_np).unsqueeze(0)
    b_t = torch.from_numpy(b_np).unsqueeze(0)
    ref = causal_factor_residualized_targets_fp64_reference(r_t, b_t, ridge_lambda=ridge)
    for dev, be in BACKEND_TARGETS:
        out = causal_factor_residualized_targets_fp64(
            r_t.to(dev), b_t.to(dev), ridge_lambda=ridge, backend=be
        ).cpu()
        assert bool(torch.isfinite(out).all().item())
        assert float((out - ref).abs().max().item()) <= 1e-12
        if ridge == 0.0:
            kkt = float(torch.bmm(b_t.transpose(1, 2), out).abs().max().item())
            assert kkt <= 1e-11 * max(float(b_t.abs().max().item()), 1.0)


def test_p0_2_reference_oracles_secondary_kwargs_default_dtype_and_ordering() -> None:
    """P0-2 & P2-2: all 5 reference oracles, secondary kwargs, factor_mean order, default_dtype."""
    bad_dtypes: list[torch.dtype] = [torch.bfloat16, torch.float16, torch.int32]
    for fp8_name in ("float8_e4m3fn", "float8_e5m2"):
        if hasattr(torch, fp8_name):
            bad_dtypes.append(getattr(torch, fp8_name))

    x32 = torch.randn(6, 4, dtype=torch.float32)
    fm8 = torch.tensor([17, 17, 17, 34, 34, 34], dtype=torch.int32)
    b_ok = torch.randn(6, 2, dtype=torch.float32)
    cov_ok = torch.eye(2, dtype=torch.float64) * 1e-4
    q_ok = _build_monotonic_19q((6,), dtype=torch.float32)
    av_ok = torch.ones(4, dtype=torch.float32) * 0.02
    sw_ok = torch.ones(6, 4, dtype=torch.float32)
    fr_ok = torch.randn(2, 4, dtype=torch.float32) * 0.01
    fm_ok = torch.zeros(2, dtype=torch.float32)

    for bad_dt in bad_dtypes:
        x_bad = torch.ones((6, 4), dtype=torch.float32).to(dtype=bad_dt)
        av_bad = av_ok.to(dtype=bad_dt)
        sw_bad = sw_ok.to(dtype=bad_dt)
        fr_bad = fr_ok.to(dtype=bad_dt)
        fm_bad = fm_ok.to(dtype=bad_dt)
        b_bad = b_ok.to(dtype=bad_dt)
        cov_bad = cov_ok.to(dtype=torch.float32).to(dtype=bad_dt)
        q_bad = q_ok.to(dtype=bad_dt)

        # All 5 exported reference oracles reject forbidden primary dtypes
        with pytest.raises(TypeError, match="1934"):
            fm8_isolated_rank_gauss_fp64_reference(x_bad, fm8)
        with pytest.raises(TypeError, match="1934"):
            scale_only_causal_revin_fp64_reference(x_bad, window=2)
        with pytest.raises(TypeError, match="1934"):
            devolatilized_ledoit_wolf_qis_fp64_reference(x_bad)
        with pytest.raises(TypeError, match="1934"):
            causal_factor_residualized_targets_fp64_reference(x_bad, b_ok)
        with pytest.raises(TypeError, match="1934"):
            reconstruct_total_19q_from_idio_fp64_reference(q_bad, b_ok, cov_ok)

        # Secondary float kwargs on BOTH primary and reference oracles
        with pytest.raises(TypeError, match="1934"):
            scale_only_revin_denorm_fp32(x32, x_bad)
        with pytest.raises(TypeError, match="1934"):
            devolatilized_ledoit_wolf_qis_fp64(x32, asset_vol=av_bad)
        with pytest.raises(TypeError, match="1934"):
            devolatilized_ledoit_wolf_qis_fp64_reference(x32, asset_vol=av_bad)
        with pytest.raises(TypeError, match="1934"):
            causal_factor_residualized_targets_fp64(x32, b_bad)
        with pytest.raises(TypeError, match="1934"):
            causal_factor_residualized_targets_fp64(x32, b_ok, sample_weights=sw_bad)
        with pytest.raises(TypeError, match="1934"):
            causal_factor_residualized_targets_fp64_reference(x32, b_ok, sample_weights=sw_bad)
        with pytest.raises(TypeError, match="1934"):
            causal_factor_residualized_targets_fp64(x32, b_ok, factor_returns=fr_bad)
        with pytest.raises(TypeError, match="1934"):
            causal_factor_residualized_targets_fp64_reference(x32, b_ok, factor_returns=fr_bad)
        with pytest.raises(TypeError, match="1934"):
            reconstruct_total_19q_from_idio_fp64(q_ok, b_bad, cov_ok)
        with pytest.raises(TypeError, match="1934"):
            reconstruct_total_19q_from_idio_fp64(q_ok, b_ok, cov_bad)
        with pytest.raises(TypeError, match="1934"):
            reconstruct_total_19q_from_idio_fp64(q_ok, b_ok, cov_ok, factor_mean=fm_bad)
        with pytest.raises(TypeError, match="1934"):
            reconstruct_total_19q_from_idio_fp64_reference(q_ok, b_ok, cov_ok, factor_mean=fm_bad)

    # Verify float16 NaN factor_mean raises TypeError("1934") BEFORE finiteness ValueError
    fm_nan_f16 = torch.tensor([float("nan"), 0.0], dtype=torch.float16)
    with pytest.raises(TypeError, match="1934"):
        reconstruct_total_19q_from_idio_fp64(q_ok, b_ok, cov_ok, factor_mean=fm_nan_f16)
    with pytest.raises(TypeError, match="1934"):
        reconstruct_total_19q_from_idio_fp64_reference(q_ok, b_ok, cov_ok, factor_mean=fm_nan_f16)

    # default_dtype guard + enforce_strict_ieee_fp32() reset (P2-2)
    torch.set_default_dtype(torch.float16)
    try:
        with pytest.raises(RuntimeError, match="1934"):
            assert_strict_ieee_fp32_runtime()
        with pytest.raises(RuntimeError, match="1934"):
            fm8_isolated_rank_gauss_fp64_reference(x32, fm8)
        enforce_strict_ieee_fp32()
        assert torch.get_default_dtype() == torch.float32
        assert_strict_ieee_fp32_runtime()
    finally:
        enforce_strict_ieee_fp32()


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p0_2_and_p1_1_autograd_symmetry_fd_gradients_and_backward_guards(
    device: str, backend: str
) -> None:
    """P0-2 & P1-1: device-invariant autograd, exact FD grads, and #1934 backward guards."""
    g = torch.Generator().manual_seed(99)
    # 1. Non-differentiable operators execute under torch.no_grad() on BOTH CPU & CUDA
    x_nd = torch.randn(10, 6, generator=g, dtype=torch.float32, device="cpu").to(device)
    x_nd.requires_grad_(True)
    fm8 = torch.tensor([17] * 5 + [34] * 5, dtype=torch.int32, device=device)
    b_nd = torch.randn(10, 2, generator=g, dtype=torch.float64).to(device).requires_grad_(True)
    assert not fm8_isolated_rank_gauss_fp32(x_nd, fm8, backend=backend).requires_grad
    assert not devolatilized_ledoit_wolf_qis_fp64(x_nd, backend=backend).requires_grad
    assert not causal_factor_residualized_targets_fp64(
        x_nd.to(torch.float64).detach().requires_grad_(True), b_nd, backend=backend
    ).requires_grad

    # 2. scale_only_causal_revin_fp32: differentiable on BOTH CPU & CUDA + finite grad at 0
    x_zero = torch.zeros(2, 6, 3, dtype=torch.float32, device=device, requires_grad=True)
    for mode in ("welford", "mad", "rms"):
        yz = scale_only_causal_revin_fp32(x_zero, window=3, scale_mode=mode, backend=backend)  # type: ignore[arg-type]
        assert yz.requires_grad
        gz = torch.autograd.grad(yz.sum(), x_zero)[0]
        assert bool(torch.isfinite(gz).all().item())

    x_rv = (torch.randn(2, 8, 2, generator=g, dtype=torch.float32) * 0.5 + 0.2).to(device)
    for mode in ("welford", "rms"):
        x_leaf = x_rv.clone().detach().requires_grad_(True)
        w_loss = torch.randn(2, 8, 2, generator=g, dtype=torch.float32).to(device)
        out_n, out_s = scale_only_causal_revin_fp32(
            x_leaf,
            window=4,
            scale_mode=mode,
            return_scale=True,
            backend=backend,  # type: ignore[arg-type]
        )
        assert out_n.requires_grad and out_s.requires_grad
        loss = (out_n * w_loss).sum()
        loss.backward()
        assert x_leaf.grad is not None and bool(torch.isfinite(x_leaf.grad).all().item())

        # Centered FD check on (0, 3, 0) in float64 precision step
        h_eps = 1e-3
        xp, xm = x_rv.clone(), x_rv.clone()
        xp[0, 3, 0] += h_eps
        xm[0, 3, 0] -= h_eps
        fp = (
            scale_only_causal_revin_fp32(xp, window=4, scale_mode=mode, backend=backend) * w_loss  # type: ignore[arg-type]
        ).sum()
        fm_v = (
            scale_only_causal_revin_fp32(xm, window=4, scale_mode=mode, backend=backend) * w_loss  # type: ignore[arg-type]
        ).sum()
        fd = float(((fp - fm_v) / (2.0 * h_eps)).item())
        ag = float(x_leaf.grad[0, 3, 0].item())
        assert abs(ag - fd) <= 5e-3 * max(abs(fd), 1.0), f"{mode}/{device}: ag={ag} vs fd={fd}"

    # 3. reconstruct_total_19q_from_idio_fp64: exact IFT backward vs centered FD on CPU & CUDA
    q_base = _build_monotonic_19q((3,), scale=0.02, seed=71, dtype=torch.float64).to(device)
    b_base = torch.randn(3, 2, generator=g, dtype=torch.float64).to(device)
    cov_base = torch.tensor([[4e-4, 1e-4], [1e-4, 9e-4]], dtype=torch.float64, device=device)
    mu_base = torch.tensor([0.002, -0.001], dtype=torch.float64, device=device)
    w_q = torch.randn(3, NUM_CANONICAL_QUANTILES, generator=g, dtype=torch.float64).to(device)

    for method in ("exact_convolution", "variance_scale"):
        ql = q_base.clone().requires_grad_(True)
        bl = b_base.clone().requires_grad_(True)
        cl = cov_base.clone().requires_grad_(True)
        ml = mu_base.clone().requires_grad_(True)
        yq = reconstruct_total_19q_from_idio_fp64(
            ql,
            bl,
            cl,
            factor_mean=ml,
            method=method,
            backend=backend,  # type: ignore[arg-type]
        )
        assert yq.requires_grad
        (yq * w_q).sum().backward()
        assert ql.grad is not None and bl.grad is not None
        assert cl.grad is not None and ml.grad is not None
        h64 = 1e-7
        for label, base_t, got_g, idx in [
            ("q", q_base, ql.grad, (1, 12)),
            ("b", b_base, bl.grad, (1, 0)),
            ("mu", mu_base, ml.grad, (0,)),
        ]:
            tp, tm = base_t.clone(), base_t.clone()
            tp[idx] += h64
            tm[idx] -= h64
            kw_p = {"q": q_base, "b": b_base, "mu": mu_base}
            kw_m = {"q": q_base, "b": b_base, "mu": mu_base}
            kw_p[label], kw_m[label] = tp, tm
            fp = (
                reconstruct_total_19q_from_idio_fp64(
                    kw_p["q"],
                    kw_p["b"],
                    cov_base,
                    factor_mean=kw_p["mu"],
                    method=method,
                    backend=backend,  # type: ignore[arg-type]
                )
                * w_q
            ).sum()
            fm_v = (
                reconstruct_total_19q_from_idio_fp64(
                    kw_m["q"],
                    kw_m["b"],
                    cov_base,
                    factor_mean=kw_m["mu"],
                    method=method,
                    backend=backend,  # type: ignore[arg-type]
                )
                * w_q
            ).sum()
            fd = float(((fp - fm_v) / (2.0 * h64)).item())
            ag = float(got_g[idx].item())
            assert abs(ag - fd) <= 1e-6 * max(abs(fd), 1.0), (
                f"{method}/{label}/{device}: ag={ag} vs fd={fd}"
            )

    # Zero factor exposure (B_t = 0) yields finite gradient (no sqrt(0) NaN!)
    ql0 = q_base.clone().requires_grad_(True)
    bl0 = torch.zeros_like(b_base, requires_grad=True)
    yq0 = reconstruct_total_19q_from_idio_fp64(ql0, bl0, cov_base, backend=backend)
    (yq0 * w_q).sum().backward()
    assert ql0.grad is not None and torch.allclose(ql0.grad, w_q)
    assert bl0.grad is not None and bool(torch.isfinite(bl0.grad).all().item())

    # 4. #1934 backward runtime guards: autocast & allow_tf32=True fail closed in .backward()
    def _build_differentiable_outputs() -> list[tuple[str, Tensor]]:
        xr1 = x_rv.clone().requires_grad_(True)
        xr2 = x_rv.clone().requires_grad_(True)
        xr3 = x_rv.clone().requires_grad_(True)
        yd = x_rv.clone().requires_grad_(True)
        sd = torch.ones_like(x_rv, requires_grad=True)
        q1 = q_base.clone().requires_grad_(True)
        q2 = q_base.clone().requires_grad_(True)
        return [
            (
                "revin-welford",
                scale_only_causal_revin_fp32(xr1, window=3, scale_mode="welford", backend=backend),
            ),  # type: ignore[arg-type]
            (
                "revin-mad",
                scale_only_causal_revin_fp32(xr2, window=3, scale_mode="mad", backend=backend),
            ),  # type: ignore[arg-type]
            (
                "revin-rms",
                scale_only_causal_revin_fp32(xr3, window=3, scale_mode="rms", backend=backend),
            ),  # type: ignore[arg-type]
            ("revin-denorm", scale_only_revin_denorm_fp32(yd, sd, backend=backend)),
            (
                "19q-conv",
                reconstruct_total_19q_from_idio_fp64(
                    q1, b_base, cov_base, method="exact_convolution", backend=backend
                ),
            ),
            (
                "19q-vscale",
                reconstruct_total_19q_from_idio_fp64(
                    q2, b_base, cov_base, method="variance_scale", backend=backend
                ),
            ),
        ]

    for _name, out_t in _build_differentiable_outputs():
        with torch.amp.autocast(device, dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="1934"):
                out_t.sum().backward()

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        for _name, out_t in _build_differentiable_outputs():
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                with pytest.raises(RuntimeError, match="1934"):
                    out_t.sum().backward()
            finally:
                enforce_strict_ieee_fp32()

    for _name, out_t in _build_differentiable_outputs():
        torch.set_float32_matmul_precision("high")
        try:
            with pytest.raises(RuntimeError, match="1934"):
                out_t.sum().backward()
        finally:
            enforce_strict_ieee_fp32()


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p1_2_19q_scale_relative_symmetry_and_psd_guards(device: str, backend: str) -> None:
    """P1-2: reject asymmetric & negative-definite factor_cov at tiny return-variance scales."""
    q = _build_monotonic_19q((2,), scale=0.01, seed=12, dtype=torch.float64).to(device)
    b = torch.tensor([[0.05, 0.05], [1.0, 1.0]], dtype=torch.float64, device=device)

    bad_covs = [
        5e-7 * torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64),
        -5e-9 * torch.eye(2, dtype=torch.float64),
        -5e-11 * torch.eye(2, dtype=torch.float64),
        -9e-9 * torch.eye(2, dtype=torch.float64),
        torch.tensor([[1e-8, 0.0], [0.0, -1e-12]], dtype=torch.float64),
    ]
    for c_bad in bad_covs:
        with pytest.raises(ValueError, match="symmetric|positive semidefinite"):
            reconstruct_total_19q_from_idio_fp64(q, b, c_bad.to(device), backend=backend)
        with pytest.raises(ValueError, match="symmetric|positive semidefinite"):
            reconstruct_total_19q_from_idio_fp64_reference(q.cpu(), b.cpu(), c_bad)

    # Batched mixed-scale cov where slice 0 is O(1) and slice 1 is tiny asymmetric/neg-def
    c_batch_asym = torch.stack(
        [
            torch.eye(2, dtype=torch.float64),
            5e-7 * torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64),
        ]
    )
    with pytest.raises(ValueError, match="symmetric"):
        reconstruct_total_19q_from_idio_fp64(q, b, c_batch_asym.to(device), backend=backend)

    # Valid exact zero and rank-1 tiny PSD covariances must still succeed
    for c_ok in (
        torch.zeros(2, 2, dtype=torch.float64),
        1e-8 * torch.ones(2, 2, dtype=torch.float64),
    ):
        out = reconstruct_total_19q_from_idio_fp64(q, b, c_ok.to(device), backend=backend).cpu()
        assert bool(torch.isfinite(out).all().item())


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p1_3_19q_point_mass_and_large_offset_recentering(device: str, backend: str) -> None:
    """P1-3: no spread collapse on point-mass variance_scale & exact spread at large offsets."""
    z = torch.special.ndtri(torch.tensor(CANONICAL_QUANTILE_LEVELS, dtype=torch.float64))
    z_spread = float((z[-1] - z[0]).item())
    b1 = torch.ones(1, 1, dtype=torch.float64, device=device)

    # 1. variance_scale point-mass [0.3]*19 with sigma_f = 1e-12
    q_pm = torch.full((1, NUM_CANONICAL_QUANTILES), 0.3, dtype=torch.float64, device=device)
    sf_pm = 1e-12
    cov_pm = torch.tensor([[sf_pm * sf_pm]], dtype=torch.float64, device=device)
    out_pm = reconstruct_total_19q_from_idio_fp64(
        q_pm, b1, cov_pm, method="variance_scale", backend=backend
    ).cpu()
    ref_pm = reconstruct_total_19q_from_idio_fp64_reference(
        q_pm.cpu(), b1.cpu(), cov_pm.cpu(), method="variance_scale"
    )
    exp_spread_pm = z_spread * sf_pm
    got_spread_pm = float((out_pm[0, -1] - out_pm[0, 0]).item())
    ref_spread_pm = float((ref_pm[0, -1] - ref_pm[0, 0]).item())
    assert abs(got_spread_pm - exp_spread_pm) / exp_spread_pm <= 1e-3
    assert abs(ref_spread_pm - exp_spread_pm) / exp_spread_pm <= 1e-3

    # 2. exact_convolution large offsets: 100+1e-12*z, [100]*19 (sf=1e-10), [1e6]*19 (sf=1e-6)
    for offset, idio_s, sf in [(100.0, 1e-12, 1e-12), (100.0, 0.0, 1e-10), (1e6, 0.0, 1e-6)]:
        q_unshifted = (idio_s * z).unsqueeze(0).to(device)
        q_shifted = (offset + idio_s * z).unsqueeze(0).to(device)
        cov_s = torch.tensor([[sf * sf]], dtype=torch.float64, device=device)
        out_u = reconstruct_total_19q_from_idio_fp64(
            q_unshifted, b1, cov_s, method="exact_convolution", backend=backend
        ).cpu()
        out_s = reconstruct_total_19q_from_idio_fp64(
            q_shifted, b1, cov_s, method="exact_convolution", backend=backend
        ).cpu()
        ref_s = reconstruct_total_19q_from_idio_fp64_reference(
            q_shifted.cpu(), b1.cpu(), cov_s.cpu(), method="exact_convolution"
        )
        sp_u = float((out_u[0, -1] - out_u[0, 0]).item())
        sp_s = float((out_s[0, -1] - out_s[0, 0]).item())
        sp_r = float((ref_s[0, -1] - ref_s[0, 0]).item())
        ulp_tol = max(4.0 * math.ulp(offset) / sp_u, 1e-6)
        assert abs(sp_s - sp_u) / sp_u <= ulp_tol, f"offset={offset}: sp_s={sp_s} vs sp_u={sp_u}"
        assert abs(sp_r - sp_u) / sp_u <= ulp_tol


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p1_5_revin_eps_floor_bounds_and_fp32_overflow_guard(device: str, backend: str) -> None:
    """P1-5: reject out-of-FP32 eps_floor & fail closed on FP32 division/denorm overflow."""
    x = torch.ones(4, 2, dtype=torch.float32, device=device)
    for bad_eps in (1e-50, 1e-40, 1e39, 1e300):
        with pytest.raises(ValueError, match="eps_floor"):
            scale_only_causal_revin_fp32(x, window=2, eps_floor=bad_eps, backend=backend)
        with pytest.raises(ValueError, match="eps_floor"):
            scale_only_causal_revin_fp64_reference(x.cpu(), window=2, eps_floor=bad_eps)

    x_huge = torch.full((4, 2), 1e35, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="overflowed|exceeded"):
        scale_only_causal_revin_fp32(
            x_huge, window=2, eps_floor=1e-6, exclude_current=True, backend=backend
        )
    with pytest.raises(ValueError, match="overflowed|exceeded"):
        scale_only_causal_revin_fp64_reference(
            x_huge.cpu(), window=2, eps_floor=1e-6, exclude_current=True
        )

    with pytest.raises(ValueError, match="overflowed"):
        scale_only_revin_denorm_fp32(
            torch.full((2, 2), 1e25, dtype=torch.float32, device=device),
            torch.full((2, 2), 1e25, dtype=torch.float32, device=device),
            backend=backend,
        )


def test_p1_6_p2_1_p2_2_p2_3_reference_guards_diagnostics_and_types() -> None:
    """P1-6, P2-1..P2-3: reference parity guards, QIS 1e-200 warning-free, SNR scale, TypeError."""
    # P1-6: factor_targets reference oracle maturity XOR, NaN factor_returns, negative weights
    r = torch.randn(4, 3, dtype=torch.float64) * 0.01
    b = torch.randn(4, 2, dtype=torch.float64)
    mat = torch.full((4, 3), 1000, dtype=torch.int64)
    with pytest.raises(ValueError, match="together"):
        causal_factor_residualized_targets_fp64_reference(r, b, matured_at_ts_ns=mat)
    with pytest.raises(ValueError, match="together"):
        causal_factor_residualized_targets_fp64_reference(r, b, decision_cutoff_ts_ns=1000)
    with pytest.raises(ValueError, match="Non-finite"):
        causal_factor_residualized_targets_fp64_reference(
            r, b, factor_returns=torch.full((2, 3), float("nan"), dtype=torch.float64)
        )
    with pytest.raises(ValueError, match="sample_weights"):
        causal_factor_residualized_targets_fp64_reference(
            r, b, sample_weights=torch.full((4, 3), -10.0, dtype=torch.float64)
        )

    # P1-6: QIS reference oracle bounds + warning-free eig_floor=1e-200 on collinear matrix
    ret = torch.randn(20, 6, dtype=torch.float64) * 0.02
    with pytest.raises(ValueError, match="asset_vol"):
        devolatilized_ledoit_wolf_qis_fp64_reference(
            ret, asset_vol=-torch.ones(6, dtype=torch.float64)
        )
    with pytest.raises(ValueError, match="asset_vol"):
        devolatilized_ledoit_wolf_qis_fp64_reference(
            ret, asset_vol=torch.full((6,), float("nan"), dtype=torch.float64)
        )
    with pytest.raises(ValueError, match="end_idx"):
        devolatilized_ledoit_wolf_qis_fp64_reference(ret, end_idx=-1)
    with pytest.raises(ValueError, match="eig_floor"):
        devolatilized_ledoit_wolf_qis_fp64_reference(ret, eig_floor=-5.0)

    col_ret = ret.clone()
    col_ret[:, 1] = col_ret[:, 0]
    col_ret[:, 2] = col_ret[:, 0] * 2.0
    qis_ref_tiny = devolatilized_ledoit_wolf_qis_fp64_reference(col_ret, eig_floor=1e-200)
    assert bool(torch.isfinite(qis_ref_tiny).all().item())
    for dev, be in BACKEND_TARGETS:
        qis_tiny = devolatilized_ledoit_wolf_qis_fp64(
            col_ret.to(dev), eig_floor=1e-200, backend=be
        ).cpu()
        assert bool(torch.isfinite(qis_tiny).all().item())
        assert float((qis_tiny - qis_ref_tiny).abs().max().item()) <= 1e-12

    # P1-6: 19Q reference oracle NaN checks, bogus method, and sigma_f==0 cummax
    q19 = _build_monotonic_19q((2,), dtype=torch.float64)
    b2 = torch.ones(2, 2, dtype=torch.float64)
    cov2 = torch.eye(2, dtype=torch.float64) * 1e-4
    with pytest.raises(ValueError, match="factor_mean"):
        reconstruct_total_19q_from_idio_fp64_reference(
            q19, b2, cov2, factor_mean=torch.tensor([float("nan"), 0.0], dtype=torch.float64)
        )
    with pytest.raises(ValueError, match="factor_cov"):
        reconstruct_total_19q_from_idio_fp64_reference(
            q19, b2, torch.full((2, 2), float("nan"), dtype=torch.float64)
        )
    with pytest.raises(ValueError, match="method"):
        reconstruct_total_19q_from_idio_fp64_reference(
            q19,
            b2,
            cov2,
            method="bogus_method",  # type: ignore[arg-type]
        )
    q_cross = q19.clone()
    q_cross[0, 5] = q_cross[0, 6] + 0.05
    z_cov = torch.zeros(2, 2, dtype=torch.float64)
    ref_z = reconstruct_total_19q_from_idio_fp64_reference(
        q_cross, b2, z_cov, validate_monotonic_input=False
    )
    out_z = reconstruct_total_19q_from_idio_fp64(q_cross, b2, z_cov, validate_monotonic_input=False)
    assert bool((ref_z[:, 1:] >= ref_z[:, :-1]).all().item())
    assert float((out_z - ref_z).abs().max().item()) == 0.0

    # P2-1: scale-equivariant SNR/var-share diagnostics at 1e-20 and 1e-200
    for sc in (1e-20, 1e-200):
        r_tiny = torch.randn(2, 12, 3, dtype=torch.float64) * sc
        b_zero = torch.zeros(2, 12, 2, dtype=torch.float64)
        for dev, be in BACKEND_TARGETS:
            det = causal_factor_residualized_targets_fp64(
                r_tiny.to(dev), b_zero.to(dev), return_details=True, backend=be
            )
            assert isinstance(det, FactorResidualTargetsResult)
            assert torch.allclose(det.snr_gain_ratio.cpu(), torch.ones(2, 3, dtype=torch.float64))
            assert torch.allclose(
                det.factor_var_share.cpu(), torch.zeros(2, 3, dtype=torch.float64)
            )

    # P2-2: Python list passed to optional tensor args raises TypeError (NOT AttributeError!)
    x_f32 = torch.randn(4, 2, dtype=torch.float32)
    fm8_i = torch.tensor([17, 17, 34, 34], dtype=torch.int32)
    with pytest.raises(TypeError, match="torch.Tensor"):
        fm8_isolated_rank_gauss_fp32(x_f32, fm8_i, decision_ts_ns=[1, 1, 2, 2])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        fm8_isolated_rank_gauss_fp32(x_f32, fm8_i, valid_mask=[True, True, True, True])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        scale_only_causal_revin_fp32(x_f32, valid_mask=[True] * 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        devolatilized_ledoit_wolf_qis_fp64(x_f32, asset_vol=[0.1, 0.2])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        causal_factor_residualized_targets_fp64(r, b, factor_returns=[[0.0] * 3] * 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        reconstruct_total_19q_from_idio_fp64(q19, b2, cov2, factor_mean=[0.0, 0.0])  # type: ignore[arg-type]

    # P2-3: zero-variance active asset row/col stays 0.0 while positive-variance submatrix is SPD
    ret_zv = ret.clone()
    ret_zv[:, 0] = 0.05  # constant -> 0 variance after demean
    cov_zv = devolatilized_ledoit_wolf_qis_fp64(ret_zv)
    assert float(cov_zv[0, :].abs().max().item()) == 0.0
    assert float(cov_zv[:, 0].abs().max().item()) == 0.0
    assert float(torch.linalg.eigvalsh(cov_zv[1:, 1:]).min().item()) > 0.0


# ---------------------------------------------------------------------------
# 8. Pass 3 Adversarial Audit Regressions (P1-1, P1-2, P1-3, P2-1, P2-2)
# ---------------------------------------------------------------------------


def test_p3_1_fp32_precision_knobs_forward_backward_and_enforce_recovery() -> None:
    """Pass 3 P1-1: reject non-IEEE fp32_precision knobs in fwd & bwd, recover cleanly."""
    be = torch.backends
    mk = getattr(be, "mkldnn", None)
    cd = getattr(be, "cudnn", None)
    cu = getattr(be, "cuda", None)
    cm = getattr(cu, "matmul", None) if cu is not None else None

    knob_cases: list[tuple[str, Any, str]] = [
        ("backends", be, "bf16"),
        ("mkldnn", mk, "bf16"),
        ("mkldnn", mk, "tf32"),
        ("mkldnn.conv", getattr(mk, "conv", None) if mk is not None else None, "bf16"),
        ("mkldnn.rnn", getattr(mk, "rnn", None) if mk is not None else None, "bf16"),
        ("mkldnn.matmul", getattr(mk, "matmul", None) if mk is not None else None, "bf16"),
        ("cudnn", cd, "tf32"),
        ("cudnn.conv", getattr(cd, "conv", None) if cd is not None else None, "tf32"),
        ("cudnn.rnn", getattr(cd, "rnn", None) if cd is not None else None, "tf32"),
        ("cuda.matmul", cm, "tf32"),
    ]

    x_cpu = torch.randn(4, 6, 2, dtype=torch.float32)
    q_cpu = _build_monotonic_19q((2,), scale=0.01, seed=31, dtype=torch.float64)
    b_cpu = torch.ones(2, 2, dtype=torch.float64)
    cov_cpu = torch.eye(2, dtype=torch.float64) * 1e-4

    tested = 0
    for _label, obj, bad_val in knob_cases:
        if obj is None or not hasattr(obj, "fp32_precision"):
            continue
        tested += 1
        # Build differentiable outputs under valid strict IEEE runtime
        enforce_strict_ieee_fp32()
        bwd_targets: list[Tensor] = []
        for dev, be_mode in BACKEND_TARGETS:
            xl = x_cpu.to(dev).requires_grad_(True)
            yd = x_cpu.to(dev).requires_grad_(True)
            sd = torch.ones_like(yd, requires_grad=True)
            ql = q_cpu.to(dev).requires_grad_(True)
            bwd_targets.append(
                scale_only_causal_revin_fp32(xl, window=3, scale_mode="welford", backend=be_mode)
            )
            bwd_targets.append(scale_only_revin_denorm_fp32(yd, sd, backend=be_mode))
            bwd_targets.append(
                reconstruct_total_19q_from_idio_fp64(
                    ql, b_cpu.to(dev), cov_cpu.to(dev), backend=be_mode
                )
            )
        try:
            obj.fp32_precision = bad_val
            with pytest.raises(RuntimeError, match="1934"):
                assert_strict_ieee_fp32_runtime()
            with pytest.raises(RuntimeError, match="1934"):
                scale_only_causal_revin_fp32(x_cpu, window=3)
            for out_t in bwd_targets:
                with pytest.raises(RuntimeError, match="1934"):
                    out_t.sum().backward()
        finally:
            enforce_strict_ieee_fp32()
        assert_strict_ieee_fp32_runtime()
        assert str(obj.fp32_precision).lower() in ("ieee", "none")

    assert tested > 0

    # Mixed-API state: setting ONLY cudnn.fp32_precision='ieee' recovers cleanly via enforce
    if cd is not None and hasattr(cd, "fp32_precision"):
        try:
            cd.fp32_precision = "tf32"
            cd.fp32_precision = "ieee"
            enforce_strict_ieee_fp32()
            assert_strict_ieee_fp32_runtime()
        finally:
            enforce_strict_ieee_fp32()


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p3_2_explicit_factor_returns_hat_detached_all_ranks(device: str, backend: str) -> None:
    """Pass 3 P1-2: explicit fp64/fp32 factor_returns stays detached in return_details."""
    t_len, n_a, n_h, k_f = 2, 6, 3, 2
    for dt in (torch.float64, torch.float32):
        # 2D raw_returns [N, H] with [K, H] factor_returns
        r2 = torch.randn(n_a, n_h, dtype=dt, device=device, requires_grad=True)
        b2 = torch.randn(n_a, k_f, dtype=dt, device=device, requires_grad=True)
        fr2 = torch.randn(k_f, n_h, dtype=dt, device=device, requires_grad=True)
        det2 = causal_factor_residualized_targets_fp64(
            r2, b2, factor_returns=fr2, return_details=True, backend=backend
        )
        assert isinstance(det2, FactorResidualTargetsResult)
        assert not det2.residual_targets.requires_grad
        assert not det2.factor_component.requires_grad
        assert det2.factor_returns_hat is not None and not det2.factor_returns_hat.requires_grad
        assert not det2.factor_var_share.requires_grad
        assert not det2.snr_gain_ratio.requires_grad

        # 3D [T, K, H] and 4D [T, N, K, H] factor_returns
        r3 = torch.randn(t_len, n_a, n_h, dtype=dt, device=device, requires_grad=True)
        b3 = torch.randn(t_len, n_a, k_f, dtype=dt, device=device, requires_grad=True)
        for fr_shape in ((t_len, k_f, n_h), (t_len, n_a, k_f, n_h)):
            fr3 = torch.randn(*fr_shape, dtype=dt, device=device, requires_grad=True)
            det3 = causal_factor_residualized_targets_fp64(
                r3, b3, factor_returns=fr3, return_details=True, backend=backend
            )
            assert isinstance(det3, FactorResidualTargetsResult)
            assert det3.factor_returns_hat is not None
            assert not det3.factor_returns_hat.requires_grad
            assert not det3.residual_targets.requires_grad

    # Inactive NaN inside explicit factor_returns stays strictly isolated (0.0 residual)
    r_m = torch.ones(2, 2, dtype=torch.float64, device=device)
    b_m = torch.ones(2, 2, dtype=torch.float64, device=device)
    fr_m = torch.ones(2, 2, 2, dtype=torch.float64, device=device)
    fr_m[1, :, :] = float("nan")
    vm = torch.tensor([[True, True], [False, False]], device=device)
    e_m = causal_factor_residualized_targets_fp64(
        r_m, b_m, factor_returns=fr_m, valid_mask=vm, backend=backend
    )
    assert bool(torch.isfinite(e_m).all().item())
    assert float(e_m[1].abs().max().item()) == 0.0


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p3_3_revin_denorm_masked_nan_backward_no_poison(device: str, backend: str) -> None:
    """Pass 3 P1-3: masked / ERA_ABSENT NaN/Inf in scale_only_revin_denorm gives exact 0.0 grad."""
    vm = torch.tensor([[True, False]], dtype=torch.bool, device=device)
    era = torch.tensor([[1, ERA_ABSENT]], dtype=torch.int32, device=device)
    backends_to_test = [backend]
    if device == "cuda":
        backends_to_test.append("cpu")

    for be_mode in backends_to_test:
        for s_bad in (float("nan"), 3.0, float("inf")):
            yn = torch.tensor(
                [[1.0, float("nan")]], dtype=torch.float32, device=device, requires_grad=True
            )
            sc = torch.tensor(
                [[2.0, s_bad]], dtype=torch.float32, device=device, requires_grad=True
            )
            out = scale_only_revin_denorm_fp32(
                yn,
                sc,
                valid_mask=vm,
                backend=be_mode,  # type: ignore[arg-type]
            )
            assert float(out[0, 0].item()) == 2.0 and float(out[0, 1].item()) == 0.0
            out.sum().backward()
            assert yn.grad is not None and sc.grad is not None
            assert bool(torch.isfinite(yn.grad).all().item())
            assert bool(torch.isfinite(sc.grad).all().item())
            assert float(yn.grad[0, 0].item()) == 2.0 and float(yn.grad[0, 1].item()) == 0.0
            assert float(sc.grad[0, 0].item()) == 1.0 and float(sc.grad[0, 1].item()) == 0.0

        yn_e = torch.tensor(
            [[1.0, float("-inf")]], dtype=torch.float32, device=device, requires_grad=True
        )
        sc_e = torch.tensor(
            [[4.0, float("nan")]], dtype=torch.float32, device=device, requires_grad=True
        )
        out_e = scale_only_revin_denorm_fp32(
            yn_e,
            sc_e,
            era_tag=era,
            backend=be_mode,  # type: ignore[arg-type]
        )
        out_e.sum().backward()
        assert yn_e.grad is not None and sc_e.grad is not None
        assert float(yn_e.grad[0, 1].item()) == 0.0 and float(sc_e.grad[0, 1].item()) == 0.0


@pytest.mark.parametrize(("device", "backend"), BACKEND_TARGETS)
def test_p3_4_extreme_fp64_overflow_guards_and_empty_19q_autograd(
    device: str, backend: str
) -> None:
    """Pass 3 P2-1 & P2-2: extreme FP64 overflow raises ValueError (0 warnings) & empty 19Q grad."""
    # P2-1A: weighted design a_sys = B * sqrt(w) overflow (B ~ 1e200, w = 1e250)
    r_ok = torch.ones(1, 6, 2, dtype=torch.float64)
    b_huge = torch.full((1, 6, 2), 1e200, dtype=torch.float64)
    w_huge = torch.full((1, 6, 2), 1e250, dtype=torch.float64)
    for lam in (0.0, 1e-6):
        with pytest.raises(ValueError, match="overflowed"):
            causal_factor_residualized_targets_fp64(
                r_ok.to(device),
                b_huge.to(device),
                sample_weights=w_huge.to(device),
                ridge_lambda=lam,
                backend=backend,
            )
        with pytest.raises(ValueError, match="overflowed"):
            causal_factor_residualized_targets_fp64_reference(
                r_ok, b_huge, sample_weights=w_huge, ridge_lambda=lam
            )

    # P2-1B: explicit factor product B * factor_returns overflow
    fr_huge = torch.full((1, 2, 2), 1e200, dtype=torch.float64)
    with pytest.raises(ValueError, match="overflowed"):
        causal_factor_residualized_targets_fp64(
            r_ok.to(device), b_huge.to(device), factor_returns=fr_huge.to(device), backend=backend
        )
    with pytest.raises(ValueError, match="overflowed"):
        causal_factor_residualized_targets_fp64_reference(r_ok, b_huge, factor_returns=fr_huge)

    # P2-1C: 19Q quadratic form B Sigma_f B^T and mean shift B mu_f overflow
    q1 = _build_monotonic_19q((1,), scale=0.01, seed=9, dtype=torch.float64)
    b_100 = torch.tensor([[1e100, 0.0]], dtype=torch.float64)
    cov_200 = torch.eye(2, dtype=torch.float64) * 1e200
    with pytest.raises(ValueError, match="overflowed"):
        reconstruct_total_19q_from_idio_fp64(
            q1.to(device), b_100.to(device), cov_200.to(device), backend=backend
        )
    with pytest.raises(ValueError, match="overflowed"):
        reconstruct_total_19q_from_idio_fp64_reference(q1, b_100, cov_200)

    b_200 = torch.tensor([[1e200, 0.0]], dtype=torch.float64)
    cov_id = torch.eye(2, dtype=torch.float64)
    fm_200 = torch.tensor([1e200, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="overflowed"):
        reconstruct_total_19q_from_idio_fp64(
            q1.to(device),
            b_200.to(device),
            cov_id.to(device),
            factor_mean=fm_200.to(device),
            backend=backend,
        )
    with pytest.raises(ValueError, match="overflowed"):
        reconstruct_total_19q_from_idio_fp64_reference(q1, b_200, cov_id, factor_mean=fm_200)

    # P2-2: empty batch r_total == 0 preserves autograd when factor_loadings/cov/mean require grad
    q0 = torch.zeros(0, NUM_CANONICAL_QUANTILES, dtype=torch.float64, device=device)
    for grad_target in ("b", "cov", "mu"):
        b0 = torch.zeros(
            0, 2, dtype=torch.float64, device=device, requires_grad=(grad_target == "b")
        )
        c0 = (torch.eye(2, dtype=torch.float64, device=device) * 1e-4).requires_grad_(
            grad_target == "cov"
        )
        m0 = torch.zeros(2, dtype=torch.float64, device=device, requires_grad=(grad_target == "mu"))
        out0 = reconstruct_total_19q_from_idio_fp64(q0, b0, c0, factor_mean=m0, backend=backend)
        assert out0.shape == (0, NUM_CANONICAL_QUANTILES)
        assert out0.requires_grad
        with torch.amp.autocast(device, dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match="1934"):
                out0.sum().backward()
        out0.sum().backward()


# ---------------------------------------------------------------------------
# Commit 4 Unit A — FE-2 int64 Compile Bug, Two-Stack O(T) RevIN, FE-3 & FE-4
# ---------------------------------------------------------------------------


def test_c4_fe2_int64_offline_compile_sm120_sm121() -> None:
    """Kill #2475 L539-540 AssertionError (int64[] vs int32[]) offline on sm_120 & sm_121."""
    import re

    from mars_titan.v15.kernels import triton_v15_fe_and_targets as tfe

    if not getattr(tfe, "_HAS_TRITON", False):
        pytest.skip("Triton not available")
    import triton as _tr
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    forb_re = re.compile(r"\b(?:mma\.sync|wgmma|tcgen05)\b|\.(?:tf32|bf16|f16|e4m3|e5m2|e2m1)\b")
    specs = [
        (
            "FE2_legacy_i64",
            tfe._causal_revin_welford_rms_fp64_kernel,
            {
                "x_ptr": "*fp32",
                "v_ptr": "*i8",
                "out_norm_ptr": "*fp32",
                "out_scale_ptr": "*fp32",
                "M": "i64",
                "T": "i64",
                "WINDOW": "i64",
                "DDOF_BITS": "i64",
                "EPS_BITS": "i64",
                "MODE_IS_RMS": "constexpr",
                "EXCLUDE_CURRENT": "constexpr",
                "FALLBACK_RMS": "constexpr",
                "BLOCK_M": "constexpr",
            },
            {"MODE_IS_RMS": False, "EXCLUDE_CURRENT": False, "FALLBACK_RMS": True, "BLOCK_M": 64},
        ),
        (
            "FE2_twostack_presuf_i64",
            tfe._causal_revin_twostack_presuf_fp64_kernel,
            {
                "x_tm_ptr": "*fp32",
                "v_tm_ptr": "*i8",
                "pre_cnt_ptr": "*fp64",
                "pre_mean_ptr": "*fp64",
                "pre_m2_ptr": "*fp64",
                "suf_cnt_ptr": "*fp64",
                "suf_mean_ptr": "*fp64",
                "suf_m2_ptr": "*fp64",
                "M": "i64",
                "T": "i64",
                "WINDOW": "i64",
                "GRID_M": "i64",
                "TOTAL_BLKS": "i64",
                "NEED_SUFFIX": "constexpr",
                "BLOCK_M": "constexpr",
            },
            {"NEED_SUFFIX": True, "BLOCK_M": 64},
        ),
        (
            "FE2_twostack_merge_i64",
            tfe._causal_revin_twostack_merge_fp64_kernel,
            {
                "x_tm_ptr": "*fp32",
                "v_tm_ptr": "*i8",
                "pre_cnt_ptr": "*fp64",
                "pre_mean_ptr": "*fp64",
                "pre_m2_ptr": "*fp64",
                "suf_cnt_ptr": "*fp64",
                "suf_mean_ptr": "*fp64",
                "suf_m2_ptr": "*fp64",
                "out_norm_tm_ptr": "*fp32",
                "out_scale_tm_ptr": "*fp32",
                "bwd_scale64_ptr": "*fp64",
                "bwd_mean64_ptr": "*fp64",
                "bwd_cnt64_ptr": "*fp64",
                "bwd_branch_ptr": "*i8",
                "M": "i64",
                "T": "i64",
                "WINDOW": "i64",
                "GRID_M": "i64",
                "TOTAL_BLKS": "i64",
                "DDOF_BITS": "i64",
                "EPS_BITS": "i64",
                "MODE_IS_RMS": "constexpr",
                "EXCLUDE_CURRENT": "constexpr",
                "FALLBACK_RMS": "constexpr",
                "SAVE_BWD_STATS": "constexpr",
                "BLOCK_M": "constexpr",
            },
            {
                "MODE_IS_RMS": False,
                "EXCLUDE_CURRENT": False,
                "FALLBACK_RMS": True,
                "SAVE_BWD_STATS": False,
                "BLOCK_M": 64,
            },
        ),
        (
            "FE2_twostack_merge_bwdstats_i64",
            tfe._causal_revin_twostack_merge_fp64_kernel,
            {
                "x_tm_ptr": "*fp32",
                "v_tm_ptr": "*i8",
                "pre_cnt_ptr": "*fp64",
                "pre_mean_ptr": "*fp64",
                "pre_m2_ptr": "*fp64",
                "suf_cnt_ptr": "*fp64",
                "suf_mean_ptr": "*fp64",
                "suf_m2_ptr": "*fp64",
                "out_norm_tm_ptr": "*fp32",
                "out_scale_tm_ptr": "*fp32",
                "bwd_scale64_ptr": "*fp64",
                "bwd_mean64_ptr": "*fp64",
                "bwd_cnt64_ptr": "*fp64",
                "bwd_branch_ptr": "*i8",
                "M": "i64",
                "T": "i64",
                "WINDOW": "i64",
                "GRID_M": "i64",
                "TOTAL_BLKS": "i64",
                "DDOF_BITS": "i64",
                "EPS_BITS": "i64",
                "MODE_IS_RMS": "constexpr",
                "EXCLUDE_CURRENT": "constexpr",
                "FALLBACK_RMS": "constexpr",
                "SAVE_BWD_STATS": "constexpr",
                "BLOCK_M": "constexpr",
            },
            {
                "MODE_IS_RMS": False,
                "EXCLUDE_CURRENT": False,
                "FALLBACK_RMS": True,
                "SAVE_BWD_STATS": True,
                "BLOCK_M": 64,
            },
        ),
    ]
    for cc in (120, 121):
        tgt = GPUTarget("cuda", cc, 32)
        for name, fn, sig, const in specs:
            comp = _tr.compile(
                ASTSource(fn, sig, const),
                target=tgt,
                options={"num_warps": 4, "num_stages": 2},
            )
            ptx_c = "\n".join(line.split("//", 1)[0] for line in comp.asm["ptx"].splitlines())
            assert not forb_re.findall(ptx_c), f"Forbidden #1934 token in sm_{cc} {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires live CUDA GPU for Two-Stack")
@pytest.mark.parametrize("window", [1, 7, 16, 32, 64])
@pytest.mark.parametrize("exclude_current", [False, True])
@pytest.mark.parametrize("scale_mode", ["welford", "rms"])
def test_c4_fe2_twostack_parity_causality_and_large_offset(
    window: int, exclude_current: bool, scale_mode: str
) -> None:
    """Two-Stack O(T) Chan-Welford RevIN: parity, 0.000e+00 future-NaN causality, 1e7 shift."""
    torch.manual_seed(2026 + window + int(exclude_current))
    t_len, m_len = 32, 70
    x = torch.randn(t_len, m_len, device="cuda", dtype=torch.float32) + 1e7
    out_n, out_s = scale_only_causal_revin_fp32(
        x,
        window=window,
        time_dim=0,
        scale_mode=scale_mode,
        exclude_current=exclude_current,
        return_scale=True,
        backend="cuda",
    )
    ref_n, ref_s = scale_only_causal_revin_fp64_reference(
        x.cpu(),
        window=window,
        time_dim=0,
        scale_mode=scale_mode,
        exclude_current=exclude_current,
        return_scale=True,
    )
    torch.testing.assert_close(
        out_n.cpu(),
        ref_n.float(),
        rtol=1e-6,
        atol=1e-5,
        msg=f"FE-2 norm mismatch W={window} exc={exclude_current} mode={scale_mode}",
    )
    torch.testing.assert_close(
        out_s.cpu(),
        ref_s.float(),
        rtol=1e-6,
        atol=1e-5,
        msg=f"FE-2 scale mismatch W={window} exc={exclude_current} mode={scale_mode}",
    )

    # Suffix future-NaN mutation causality proof (literal 0.000e+00 future peek!)
    cut = 17
    x_fut = x.clone()
    x_fut[cut:, :] = float("nan")
    out_nf, out_sf = scale_only_causal_revin_fp32(
        x_fut,
        window=window,
        time_dim=0,
        scale_mode=scale_mode,
        exclude_current=exclude_current,
        return_scale=True,
        backend="cuda",
        check_finite=False,
    )
    assert float((out_nf[:cut] - out_n[:cut]).abs().max().item()) == 0.0, (
        f"FE-2 future-NaN norm leak at cut={cut}, W={window}"
    )
    assert float((out_sf[:cut] - out_s[:cut]).abs().max().item()) == 0.0, (
        f"FE-2 future-NaN scale leak at cut={cut}, W={window}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires live CUDA GPU for Two-Stack")
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    t_len=st.integers(min_value=2, max_value=48),
    m_len=st.integers(min_value=1, max_value=96),
    window=st.integers(min_value=1, max_value=64),
    exclude_current=st.booleans(),
    scale_mode=st.sampled_from(["welford", "rms"]),
)
def test_c4_fe2_twostack_hypothesis(
    seed: int,
    t_len: int,
    m_len: int,
    window: int,
    exclude_current: bool,
    scale_mode: str,
) -> None:
    """Property: Two-Stack O(T) CUDA RevIN matches FP64 reference with 0.000e+00 future peek."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((t_len, m_len), generator=gen, dtype=torch.float32) * 3.0 + 10.0
    vm = torch.rand((t_len, m_len), generator=gen) > 0.15
    on_g, os_g = scale_only_causal_revin_fp32(
        x.cuda(),
        valid_mask=vm.cuda(),
        window=window,
        time_dim=0,
        scale_mode=scale_mode,
        exclude_current=exclude_current,
        return_scale=True,
        backend="cuda",
    )
    on_r, os_r = scale_only_causal_revin_fp64_reference(
        x,
        valid_mask=vm,
        window=window,
        time_dim=0,
        scale_mode=scale_mode,
        exclude_current=exclude_current,
        return_scale=True,
    )
    torch.testing.assert_close(
        on_g.cpu(), on_r.float(), rtol=1e-6, atol=1e-5, msg="FE-2 Hypothesis norm drift"
    )
    torch.testing.assert_close(
        os_g.cpu(), os_r.float(), rtol=1e-6, atol=1e-5, msg="FE-2 Hypothesis scale drift"
    )


def test_c4_fe3_qis_subnormal_and_div_f64_reduction() -> None:
    """FE-3: verify subnormal eigenvalue guard parity (<= 1e-12) and reduced div.f64 count."""
    import re

    from mars_titan.v15.kernels import triton_v15_fe_and_targets as tfe

    if getattr(tfe, "_HAS_TRITON", False):
        import triton as _tr
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        comp = _tr.compile(
            ASTSource(
                tfe._qis_hilbert_shrink_fp64_kernel,
                {
                    "lam_pos_ptr": "*fp64",
                    "out_delta_ptr": "*fp64",
                    "N_POS": "i32",
                    "C_RATIO_BITS": "i64",
                    "H_BW_BITS": "i64",
                    "P_LE_N": "constexpr",
                    "BLOCK_I": "constexpr",
                    "BLOCK_J": "constexpr",
                },
                {"P_LE_N": True, "BLOCK_I": 16, "BLOCK_J": 64},
            ),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        ptx_c = "\n".join(line.split("//", 1)[0] for line in comp.asm["ptx"].splitlines())
        n_div64 = len(re.findall(r"\bdiv(?:\.rn)?\.f64\b", ptx_c))
        assert n_div64 <= 40, f"Expected hoisted FE-3 div.f64 <= 40 (was 67), got {n_div64}"

    if torch.cuda.is_available():
        lam = torch.cat(
            [
                torch.tensor([1e-305, 1e-295, 1e-285], dtype=torch.float64),
                torch.linspace(0.05, 8.0, 93, dtype=torch.float64),
            ]
        )
        d_tri = tfe._qis_shrink_eigenvalues_tensor_fp64(
            lam.cuda(), 64, eig_floor=1e-12, use_triton=True
        ).cpu()
        d_ref = tfe._qis_shrink_eigenvalues_tensor_fp64(lam, 64, eig_floor=1e-12, use_triton=False)
        err = float((d_tri - d_ref).abs().max().item())
        assert err <= 1e-12, f"FE-3 subnormal shrink err {err:.3e} > 1e-12"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires live CUDA GPU for FE-4")
def test_c4_fe4_19q_warmstart_early_exit_exact_parity() -> None:
    """FE-4: cached z_grid + monotonic warm-start + early-exit while matches FP64 <= 1e-12."""
    from mars_titan.v15.kernels import triton_v15_fe_and_targets as tfe

    c1 = tfe._get_19q_constants(torch.device("cuda"))
    c2 = tfe._get_19q_constants(torch.device("cuda"))
    assert c1[2].data_ptr() == c2[2].data_ptr(), "FE-4 z_grid cache did not reuse device tensor"

    torch.manual_seed(4019)
    n_r = 64
    q = _build_monotonic_19q((n_r,), scale=0.05, seed=4019, dtype=torch.float64)
    # Include flat/tied rows and zero factor std rows
    q[0, :] = 0.02
    q[1, 3:8] = q[1, 3]
    b = torch.randn(n_r, 3, dtype=torch.float64) * 0.05
    b[2, :] = 0.0
    cov = torch.eye(3, dtype=torch.float64) * 0.04
    out_g = reconstruct_total_19q_from_idio_fp64(
        q.cuda(), b.cuda(), cov.cuda(), method="exact_convolution", backend="cuda"
    ).cpu()
    out_r = reconstruct_total_19q_from_idio_fp64_reference(q, b, cov, method="exact_convolution")
    err = float((out_g - out_r).abs().max().item())
    assert err <= 1e-12, f"FE-4 exact_convolution err {err:.3e} > 1e-12"


# ---------------------------------------------------------------------------
# Commit 4 Pass-2 Remediation Regression Tests (#2547 / #2548 / #2549)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires live CUDA GPU for FE-2 gridDim")
def test_c4_p2_fe2_large_t_65536_linearized_grid() -> None:
    """Close C4A-P0-1: FE-2 linearized 1D gridDim.x handles T=65,536 (W in {1, 16}) cleanly."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    torch.manual_seed(65536)
    x = torch.randn(65536, 4, device=dev, dtype=torch.float32)
    for win in (1, 16):
        out_n, out_s = scale_only_causal_revin_fp32(
            x, window=win, time_dim=0, return_scale=True, backend="cuda"
        )
        assert out_n.shape == (65536, 4) and out_s.shape == (65536, 4), (
            f"Unexpected shape for W={win}: {out_n.shape}"
        )
        assert bool(torch.isfinite(out_n).all().item()) and bool(
            torch.isfinite(out_s).all().item()
        ), f"Non-finite output at T=65536 W={win}"
        # Spot-check boundary tail window against exact FP64 reference
        tail_ref_n, tail_ref_s = scale_only_causal_revin_fp64_reference(
            x[-64:].cpu(), window=win, time_dim=0, return_scale=True
        )
        err_n = float((out_n[-16:].cpu().double() - tail_ref_n[-16:]).abs().max().item())
        err_s = float((out_s[-16:].cpu().double() - tail_ref_s[-16:]).abs().max().item())
        assert err_n <= 1e-5 and err_s <= 1e-5, (
            f"Tail mismatch at T=65536 W={win}: norm={err_n:.3e}, scale={err_s:.3e}"
        )


def test_c4_p2_fe2_active_nan_inf_propagation_and_eviction() -> None:
    """Close C4A-P2-3 & CARBON-C4A-P1-1: active NaN/Inf propagates NaN, then evicts cleanly."""
    enforce_strict_ieee_fp32()
    targets: list[tuple[str, str]] = [("cpu", "cpu")]
    if torch.cuda.is_available():
        targets.append(("cuda", "cuda"))
    for dev_str, be in targets:
        dev = torch.device(dev_str)
        x_clean = torch.linspace(1.0, 5.0, 20, device=dev, dtype=torch.float32).unsqueeze(1)
        vm = torch.ones((20, 1), device=dev, dtype=torch.bool)
        vm[7, 0] = False  # invalid bar inside poisoned window must stay 0.0 / eps_floor!
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            x_bad = x_clean.clone()
            x_bad[5, 0] = bad_val
            for mode in ("welford", "rms", "mad"):
                for fb in (True, False):
                    on_c, os_c = scale_only_causal_revin_fp32(
                        x_clean,
                        window=4,
                        scale_mode=mode,  # type: ignore[arg-type]
                        valid_mask=vm,
                        time_dim=0,
                        fallback_rms_on_degenerate=fb,
                        return_scale=True,
                        backend=be,  # type: ignore[arg-type]
                        check_finite=False,
                    )
                    on_b, os_b = scale_only_causal_revin_fp32(
                        x_bad,
                        window=4,
                        scale_mode=mode,  # type: ignore[arg-type]
                        valid_mask=vm,
                        time_dim=0,
                        fallback_rms_on_degenerate=fb,
                        return_scale=True,
                        backend=be,  # type: ignore[arg-type]
                        check_finite=False,
                    )
                    for t_idx in (5, 6, 8):
                        assert bool(torch.isnan(on_b[t_idx, 0]).item()), (
                            f"[{be}] {mode} fb={fb} bad={bad_val} t={t_idx} got {on_b[t_idx, 0]}"
                        )
                        assert bool(torch.isnan(os_b[t_idx, 0]).item()), (
                            f"[{be}] {mode} fb={fb} bad={bad_val} t={t_idx} scale={os_b[t_idx, 0]}"
                        )
                    assert float(on_b[7, 0].item()) == 0.0, "Invalid cell leaked NaN"
                    assert bool(torch.equal(on_b[:5, 0], on_c[:5, 0])), "Pre-NaN bar altered"
                    assert bool(torch.equal(on_b[9:, 0], on_c[9:, 0])), (
                        f"[{be}] {mode} failed to evict {bad_val} at t >= t_nan + W"
                    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires live CUDA GPU for O(M*T) grad")
def test_c4_p2_fe2_differentiable_twostack_omt_parity_and_memory() -> None:
    """Close CARBON-C4A-P2-3: CUDA requires_grad=True runs exact O(M*T) Two-Stack fwd+bwd."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(2548)
    for mode in ("welford", "rms"):
        for exc in (False, True):
            for fb in (True, False):
                for win in (1, 5, 25):
                    xb = torch.randn(17, 3, generator=gen, dtype=torch.float32)
                    vm = torch.rand(17, 3, generator=gen) > 0.15
                    gn = torch.randn(17, 3, generator=gen, dtype=torch.float32)
                    gs = torch.randn(17, 3, generator=gen, dtype=torch.float32)
                    xg = xb.to(dev).requires_grad_(True)
                    xc = xb.clone().requires_grad_(True)
                    ong, osg = scale_only_causal_revin_fp32(
                        xg,
                        window=win,
                        scale_mode=mode,  # type: ignore[arg-type]
                        valid_mask=vm.to(dev),
                        time_dim=0,
                        exclude_current=exc,
                        fallback_rms_on_degenerate=fb,
                        return_scale=True,
                        backend="cuda",
                    )
                    onc, osc = scale_only_causal_revin_fp32(
                        xc,
                        window=win,
                        scale_mode=mode,  # type: ignore[arg-type]
                        valid_mask=vm,
                        time_dim=0,
                        exclude_current=exc,
                        fallback_rms_on_degenerate=fb,
                        return_scale=True,
                        backend="cpu",
                    )
                    (ong * gn.to(dev) + osg * gs.to(dev)).sum().backward()
                    (onc * gn + osc * gs).sum().backward()
                    assert xg.grad is not None and xc.grad is not None, (
                        f"Missing FE-2 backward grad for {mode} exc={exc} fb={fb} W={win}"
                    )
                    err = float((xg.grad.cpu() - xc.grad).abs().max().item())
                    assert err <= 2e-5, (
                        f"FE-2 O(M*T) grad drift {mode} exc={exc} fb={fb} W={win}: {err:.3e}"
                    )

    # Large (T=2048, M=64, W=1024): naive FP64 unfold alone would need 1.07 GiB; O(M*T) < 256 MiB!
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    xl = torch.randn(2048, 64, device=dev, dtype=torch.float32, requires_grad=True)
    yn, ys = scale_only_causal_revin_fp32(
        xl, window=1024, time_dim=0, return_scale=True, backend="cuda"
    )
    (yn.sum() + ys.sum()).backward()
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
    assert xl.grad is not None and bool(torch.isfinite(xl.grad).all().item()), (
        "FE-2 large O(M*T) backward produced missing or non-finite gradient"
    )
    assert peak_mib < 256.0, f"Expected O(M*T) peak VRAM < 256 MiB, got {peak_mib:.1f} MiB"


def test_c4_p2_fe_runtime_device_str_and_cache_normalization() -> None:
    """Close CARBON-C4A-P2-1 & C4A-P2-4 in triton_v15_fe_and_targets."""
    from mars_titan.v15.kernels import triton_v15_fe_and_targets as tfe

    enforce_strict_ieee_fp32()
    tfe.assert_strict_ieee_fp32_runtime("cpu")
    tfe.assert_strict_ieee_fp32_runtime("cuda")

    class _StrSub(str):
        pass

    for bad_dev in (_StrSub("cpu"), 42, None.__class__()):
        if bad_dev is None:
            continue
        with pytest.raises(TypeError, match="device must be"):
            tfe.assert_strict_ieee_fp32_runtime(bad_dev)  # type: ignore[arg-type]

    if torch.cuda.is_available():
        c_un = tfe._get_19q_constants(torch.device("cuda"))
        c_ix = tfe._get_19q_constants(torch.device(f"cuda:{torch.cuda.current_device()}"))
        assert c_un[0].data_ptr() == c_ix[0].data_ptr(), (
            "cuda vs cuda:0 created duplicate _19Q_CONST_CACHE entry"
        )


def test_c4_p3_fe2_zero_cotangent_nan_causality_and_post_eviction() -> None:
    """Close CARBON-C4A-R2-P1-1: zero-cotangent (0.0 * NaN) backward bleed on CPU & CUDA."""
    enforce_strict_ieee_fp32()
    nan = float("nan")
    backends: list[tuple[torch.device, str, tuple[str, ...]]] = [
        (torch.device("cpu"), "cpu", ("welford", "rms", "mad")),
    ]
    if torch.cuda.is_available():
        backends.append((torch.device("cuda"), "cuda", ("welford", "rms")))

    for dev, backend, modes in backends:
        for mode in modes:
            for exc in (False, True):
                # Repro 1: Future NaN at t=3, loss ONLY on y[:, :3] (zero cotangent at t=3)
                x_nan = torch.tensor(
                    [[1.0, 2.0, 3.0, nan]], device=dev, dtype=torch.float32, requires_grad=True
                )
                x_alt = torch.tensor(
                    [[1.0, 2.0, 3.0, 999.0]], device=dev, dtype=torch.float32, requires_grad=True
                )
                y_nan, s_nan = scale_only_causal_revin_fp32(
                    x_nan,
                    window=4,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    return_scale=True,
                    backend=backend,  # type: ignore[arg-type]
                )
                y_alt, s_alt = scale_only_causal_revin_fp32(
                    x_alt,
                    window=4,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    return_scale=True,
                    backend=backend,  # type: ignore[arg-type]
                )
                (y_nan[:, :3].sum() + 0.25 * s_nan[:, :3].sum()).backward()
                (y_alt[:, :3].sum() + 0.25 * s_alt[:, :3].sum()).backward()
                assert x_nan.grad is not None and x_alt.grad is not None, "Missing grads repro 1"
                assert bool(torch.isfinite(x_nan.grad).all().item()), (
                    f"Future NaN leaked into zero-cotangent grad ({backend}/{mode}/exc={exc}): "
                    f"{x_nan.grad}"
                )
                assert torch.equal(x_nan.grad, x_alt.grad), (
                    f"Causal grad mismatch vs sentinel ({backend}/{mode}/exc={exc}): "
                    f"{x_nan.grad} vs {x_alt.grad}"
                )

                # Repro 2: Past evicted NaN at t=1 (W=3), loss ONLY on y[:, 5:]
                x2_nan = torch.tensor(
                    [[1.0, nan, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                x2_alt = torch.tensor(
                    [[1.0, 999.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                y2_nan, s2_nan = scale_only_causal_revin_fp32(
                    x2_nan,
                    window=3,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    return_scale=True,
                    backend=backend,  # type: ignore[arg-type]
                )
                y2_alt, s2_alt = scale_only_causal_revin_fp32(
                    x2_alt,
                    window=3,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    return_scale=True,
                    backend=backend,  # type: ignore[arg-type]
                )
                (y2_nan[:, 5:].sum() + 0.25 * s2_nan[:, 5:].sum()).backward()
                (y2_alt[:, 5:].sum() + 0.25 * s2_alt[:, 5:].sum()).backward()
                assert x2_nan.grad is not None and x2_alt.grad is not None, "Missing grads repro 2"
                assert bool(torch.isfinite(x2_nan.grad).all().item()), (
                    f"Evicted NaN leaked into post-eviction grad ({backend}/{mode}/exc={exc}): "
                    f"{x2_nan.grad}"
                )
                assert torch.equal(x2_nan.grad, x2_alt.grad), (
                    f"Post-eviction grad mismatch ({backend}/{mode}/exc={exc}): "
                    f"{x2_nan.grad} vs {x2_alt.grad}"
                )

                # Repro 3: Active nonzero cotangent on tainted step MUST still propagate NaN!
                x3 = torch.tensor(
                    [[1.0, nan, 2.0, 3.0, 4.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                y3 = scale_only_causal_revin_fp32(
                    x3,
                    window=2,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    backend=backend,  # type: ignore[arg-type]
                )
                y3[:, 2].sum().backward()
                assert x3.grad is not None, "Missing grad repro 3"
                assert bool(torch.isnan(x3.grad[0, 1]).item()), (
                    f"Active NaN failed to poison window ({backend}/{mode}/exc={exc}): {x3.grad}"
                )
                assert bool(torch.isnan(x3.grad[0, 2]).item()), (
                    f"Active NaN failed to poison t=2 ({backend}/{mode}/exc={exc}): {x3.grad}"
                )
                assert float(x3.grad[0, 3].item()) == 0.0 and float(x3.grad[0, 4].item()) == 0.0, (
                    f"Active NaN leaked to future bars ({backend}/{mode}/exc={exc}): {x3.grad}"
                )

    # Exact parity on Carbon's two numerical vectors + CUDA == CPU bit parity + scale_out NaN prop
    if torch.cuda.is_available():
        for mode in ("welford", "rms"):
            for exc in (False, True):
                for raw, win, sl in (
                    ([1.0, 2.0, 3.0, nan], 4, slice(0, 3)),
                    ([1.0, nan, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 3, slice(5, None)),
                ):
                    xc = torch.tensor([raw], dtype=torch.float32, requires_grad=True)
                    xg = torch.tensor([raw], device="cuda", dtype=torch.float32, requires_grad=True)
                    yc = scale_only_causal_revin_fp32(
                        xc,
                        window=win,
                        scale_mode=mode,  # type: ignore[arg-type]
                        time_dim=1,
                        exclude_current=exc,
                        check_finite=False,
                        backend="cpu",
                    )
                    yg = scale_only_causal_revin_fp32(
                        xg,
                        window=win,
                        scale_mode=mode,  # type: ignore[arg-type]
                        time_dim=1,
                        exclude_current=exc,
                        check_finite=False,
                        backend="cuda",
                    )
                    yc[:, sl].sum().backward()
                    yg[:, sl].sum().backward()
                    assert xc.grad is not None and xg.grad is not None, "Missing parity grads"
                    assert torch.allclose(xg.grad.cpu(), xc.grad, rtol=1e-6, atol=1e-6), (
                        f"CUDA vs CPU zero-cotangent mismatch ({mode}/exc={exc}): "
                        f"{xg.grad.cpu()} vs {xc.grad}"
                    )
                # Active nonzero cotangent on x[3]=NaN with exclude_current=exc: CPU==CUDA isnan
                xc_a = torch.tensor([[1.0, 2.0, 3.0, nan]], dtype=torch.float32, requires_grad=True)
                xg_a = torch.tensor(
                    [[1.0, 2.0, 3.0, nan]], device="cuda", dtype=torch.float32, requires_grad=True
                )
                yc_a = scale_only_causal_revin_fp32(
                    xc_a,
                    window=4,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    backend="cpu",
                )
                yg_a = scale_only_causal_revin_fp32(
                    xg_a,
                    window=4,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    backend="cuda",
                )
                yc_a[:, 3].sum().backward()
                yg_a[:, 3].sum().backward()
                assert xc_a.grad is not None and xg_a.grad is not None, "Missing active grads"
                assert torch.equal(torch.isnan(xg_a.grad.cpu()), torch.isnan(xc_a.grad)), (
                    f"CUDA vs CPU active NaN mask mismatch ({mode}/exc={exc}): "
                    f"{xg_a.grad.cpu()} vs {xc_a.grad}"
                )
                # Active nonzero grad on scale_out at tainted step propagates NaN on both
                xc_s = torch.tensor([[1.0, nan, 2.0, 3.0]], dtype=torch.float32, requires_grad=True)
                xg_s = torch.tensor(
                    [[1.0, nan, 2.0, 3.0]], device="cuda", dtype=torch.float32, requires_grad=True
                )
                _, sc_s = scale_only_causal_revin_fp32(
                    xc_s,
                    window=2,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    return_scale=True,
                    backend="cpu",
                )
                _, sg_s = scale_only_causal_revin_fp32(
                    xg_s,
                    window=2,
                    scale_mode=mode,  # type: ignore[arg-type]
                    time_dim=1,
                    exclude_current=exc,
                    check_finite=False,
                    return_scale=True,
                    backend="cuda",
                )
                sc_s[:, 2].sum().backward()
                sg_s[:, 2].sum().backward()
                assert xc_s.grad is not None and xg_s.grad is not None, "Missing scale grads"
                assert torch.equal(torch.isnan(xg_s.grad.cpu()), torch.isnan(xc_s.grad)), (
                    f"CUDA vs CPU scale NaN mask mismatch ({mode}/exc={exc}): "
                    f"{xg_s.grad.cpu()} vs {xc_s.grad}"
                )

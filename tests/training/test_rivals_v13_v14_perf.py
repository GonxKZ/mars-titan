"""Parity, memory-bound, and CLI tests for V14 bare-metal rivals_v13 optimizations."""

from __future__ import annotations

import tracemalloc
from typing import Any

import numpy as np
import pytest
import torch

from mars_titan.models.baselines.master_cross_stock_sota import extract_session_feature_tensors
from mars_titan.models.rivals_v13.data import (
    CausalWindowBuilder,
    RobustScaler,
    SessionFeatureSource,
    Timeline,
    extract_features,
)


def _make_synthetic_session(
    *,
    day_int: int,
    n_assets: int,
    phys_dim: int = 32,
    seed: int = 0,
    with_nan_inf: bool = False,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    prices = torch.from_numpy(rng.standard_normal((n_assets, 6)).astype(np.float32))
    funds = torch.from_numpy(rng.standard_normal((n_assets, 5)).astype(np.float32))
    news = torch.from_numpy(rng.standard_normal((n_assets, 4)).astype(np.float32))
    charts = torch.from_numpy(rng.standard_normal((n_assets, 3)).astype(np.float32))
    phys = torch.from_numpy(rng.standard_normal((n_assets, phys_dim)).astype(np.float32))
    mm = torch.from_numpy((rng.random((n_assets, 5)) > 0.25).astype(np.float32))
    macro = torch.from_numpy(rng.standard_normal((n_assets, 6)).astype(np.float32))
    ctx = torch.from_numpy(rng.standard_normal((n_assets, 4)).astype(np.float32))
    if with_nan_inf and n_assets >= 4:
        prices[0, 0] = float("nan")
        funds[1, 2] = float("inf")
        phys[2, 5] = float("-inf")
        mm[3, 1] = float("nan")
        macro[0, 1] = float("nan")
        ctx[1, 0] = float("inf")
    return {
        "day_int": torch.tensor(day_int, dtype=torch.int64),
        "asset_ids": torch.arange(100, 100 + n_assets, dtype=torch.int64),
        "prices": prices,
        "fundamentals": funds,
        "news": news,
        "charts": charts,
        "physics_v4": phys,
        "modality_mask": mm,
        "macro": macro,
        "high_snr_context": ctx,
        "target_returns": torch.from_numpy(rng.standard_normal((n_assets, 1)).astype(np.float32)),
        "horizon_mask": torch.ones((n_assets, 1), dtype=torch.float32),
        "target_valid_mask": torch.ones((n_assets,), dtype=torch.bool),
        "realized_vol": torch.full((n_assets,), 0.02, dtype=torch.float32),
        "adv_usd": torch.full((n_assets,), 1e7, dtype=torch.float32),
        "exposures": torch.zeros((n_assets, 4), dtype=torch.float32),
        "is_investable_liq": torch.ones((n_assets,), dtype=torch.bool),
        "is_crypto": torch.zeros((n_assets,), dtype=torch.bool),
    }


def _make_timeline(n_train: int = 24, n_assets: int = 32, phys_dim: int = 48) -> Timeline:
    base_day = 18000
    sessions = [
        _make_synthetic_session(
            day_int=base_day + i, n_assets=n_assets, phys_dim=phys_dim, seed=100 + i
        )
        for i in range(n_train + 6)
    ]
    splits: dict[str, Any] = {
        "train": sessions[:n_train],
        "val": sessions[n_train : n_train + 2],
        "cal": sessions[n_train + 2 : n_train + 4],
        "eval": sessions[n_train + 4 :],
        "market": "US",
        "dataset_arm": "v13_moderno_2000",
        "dims": {"physics_dim": phys_dim},
    }
    return Timeline(splits)


def test_extract_features_fast_numpy_bit_exact_to_reference_extractor() -> None:
    sess = _make_synthetic_session(
        day_int=19000, n_assets=64, phys_dim=128, seed=42, with_nan_inf=True
    )
    ref_x, ref_ctx = extract_session_feature_tensors(sess, device="cpu")
    feats = extract_features(sess, 0)

    # Asset feature matrix x must be bit-exact (0.0 ULP), including NaN/Inf and NaN modality_mask
    np.testing.assert_array_equal(feats.x, ref_x.numpy())
    # Context pooled mean matches within strict FP32 tolerance (< 1e-6)
    np.testing.assert_allclose(feats.ctx, ref_ctx.numpy(), rtol=0.0, atol=1e-6)


def test_robust_scaler_chunked_center_scale_and_inplace_transform_bit_exact() -> None:
    rng = np.random.default_rng(123)
    arr = rng.standard_normal((1024, 150)).astype(np.float32)
    # Exercise degenerate columns: zero MAD with non-zero std, constant column, all-zero column
    arr[:, 10] = 0.0
    arr[:5, 10] = 7.5  # MAD == 0, std > 0
    arr[:, 25] = 3.14  # constant -> MAD == 0, std == 0 -> scale == 1.0
    arr[:, 99] = 0.0  # all zero

    # Reference full-array float64 implementation
    s64_ref = np.asarray(arr, dtype=np.float64)
    c_ref = np.median(s64_ref, axis=0)
    mad_ref = np.median(np.abs(s64_ref - c_ref), axis=0) * 1.4826
    std_ref = s64_ref.std(axis=0)
    sc_ref = np.where(mad_ref > 1e-6, mad_ref, np.where(std_ref > 1e-6, std_ref, 1.0))
    c_ref32, sc_ref32 = c_ref.astype(np.float32), sc_ref.astype(np.float32)

    c_got, sc_got = RobustScaler._center_scale(arr, chunk_cols=17)
    np.testing.assert_array_equal(c_got, c_ref32)
    np.testing.assert_array_equal(sc_got, sc_ref32)

    scaler = RobustScaler(
        x_center=c_got,
        x_scale=sc_got,
        ctx_center=c_got[:8],
        ctx_scale=sc_got[:8],
        clip=3.0,
    )
    x_ref = np.clip((arr - c_ref32) / sc_ref32, -3.0, 3.0).astype(np.float32)
    x_new = scaler.transform_x(arr)
    np.testing.assert_array_equal(x_new, x_ref)

    x_buf = arr.copy()
    x_inplace = scaler.transform_x(x_buf, out=x_buf)
    assert x_inplace is x_buf
    np.testing.assert_array_equal(x_inplace, x_ref)

    # Verify chunked _center_scale peak allocation stays strictly below naive 2x float64 matrix size
    big = rng.standard_normal((2000, 512)).astype(np.float32)
    naive_f64_2x_bytes = 2 * big.shape[0] * big.shape[1] * 8  # 16.38 MB
    tracemalloc.start()
    try:
        RobustScaler._center_scale(big, chunk_cols=32)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < naive_f64_2x_bytes * 0.35


def test_session_feature_source_byte_cap_prevents_host_ram_explosion() -> None:
    tl = _make_timeline(n_train=24, n_assets=200, phys_dim=256)
    scaler = RobustScaler.fit(tl, seed=42, max_sessions=8, max_rows_per_session=100)
    # Each session is ~220 KB -> 1.0 MB byte cap should hold ~4-5 sessions, never all 24
    src = SessionFeatureSource(tl, cache_sessions=96, scaler=scaler, max_cache_mb=1.0)
    for idx in range(24):
        f = src.get(idx)
        assert f.x.dtype == np.float32
        assert np.isfinite(f.x).all()
    assert src.cached_bytes <= int(1.15 * 1024 * 1024)
    assert 2 <= len(src._cache) < 24


def test_causal_window_builder_prefetched_and_window_batch_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tl = _make_timeline(n_train=16, n_assets=40, phys_dim=64)
    scaler = RobustScaler.fit(tl, seed=7, max_sessions=8, max_rows_per_session=40)
    src = SessionFeatureSource(tl, cache_sessions=16, scaler=scaler, max_cache_mb=8.0)
    builder = CausalWindowBuilder(src, lookback=4, device="cpu")

    target_idx = 10
    ref = builder.window(target_idx)

    # Pre-stage raw unscaled features (mirroring background prefetch thread)
    builder_pref = CausalWindowBuilder(src, lookback=4, device="cpu")
    uncached = builder_pref.uncached_window_indices(target_idx)
    assert uncached == [7, 8, 9, 10]
    raw_items = {j: (src.extract_raw_no_cache(j), False) for j in uncached}
    builder_pref.stage_prefetched(raw_items)

    syncs: list[str] = []
    real_nonzero = torch.Tensor.nonzero
    monkeypatch.setattr(
        torch.Tensor,
        "nonzero",
        lambda self, *a, **kw: (syncs.append("nonzero"), real_nonzero(self, *a, **kw))[1],
    )
    batch = builder_pref.window_batch(target_idx)
    assert syncs == []
    assert builder_pref.session_valid_count(target_idx) == int(ref.features.valid.sum())
    assert torch.equal(batch["x"], torch.from_numpy(ref.x).transpose(0, 1))
    assert torch.equal(batch["ctx"], torch.from_numpy(ref.ctx))
    assert torch.equal(batch["y"], torch.from_numpy(ref.features.y))
    assert torch.equal(batch["valid"], torch.from_numpy(ref.features.valid))


def test_run_rivals_v13_cli_accepts_crypto_and_v14_crypto_24x7() -> None:
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_rivals_v13_fp32 as cli

    args = cli.parse_args(
        [
            "--rival",
            "dlinear",
            "--market",
            "CRYPTO",
            "--dataset-arm",
            "v14_crypto_24x7",
            "--data-root",
            "/tmp/fake_v14",
            "--out-root",
            "/tmp/fake_out",
        ]
    )
    assert args.market == "CRYPTO"
    assert args.dataset_arm == "v14_crypto_24x7"
    assert args.rival == "dlinear"


def test_window_torch_rival_close_cleans_up_after_failed_prefetch() -> None:
    """`close()` must clear prefetched state and shut down the executor even on worker errors."""
    from concurrent.futures import ThreadPoolExecutor

    from mars_titan.models.rivals_v13.torch_rivals import WindowTorchRival

    tl = _make_timeline(n_train=10, n_assets=16, phys_dim=16)
    src = SessionFeatureSource(tl, cache_sessions=8, scaler=None, max_cache_mb=4.0)
    builder = CausalWindowBuilder(src, lookback=2, device="cpu")

    # Minimal instance exercising _drain_prefetch & close() lifecycle without needing full RunConfig
    rival = WindowTorchRival.__new__(WindowTorchRival)
    rival.builder = builder
    exec_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test_rivals_prefetch")
    rival._prefetch_exec = exec_pool

    def _boom() -> dict[int, tuple[Any, bool]]:
        raise OSError("simulated corrupt shard")

    # 1. During active training (`apply=True`), worker errors must propagate loudly
    rival._prefetch_fut = exec_pool.submit(_boom)
    with pytest.raises(OSError, match="simulated corrupt shard"):
        rival._drain_prefetch(apply=True)
    assert rival._prefetch_fut is None

    # 2. During `close()`, a failed prefetch future must NOT block cleanup or leak the executor
    builder.stage_prefetched({0: (src.extract_raw_no_cache(0), False)})
    assert len(builder._prefetched) == 1
    rival._prefetch_fut = exec_pool.submit(_boom)
    rival.close()

    assert rival._prefetch_fut is None
    assert rival._prefetch_exec is None
    assert builder._prefetched == {}
    assert getattr(exec_pool, "_shutdown", False) is True

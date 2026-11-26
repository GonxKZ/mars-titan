"""Adversarial TDD & SOTA test suite for `mars_titan.data.noise_purity_features_sota` (Wave-7B).

Verifies every institutional, numerical, streaming, causality, FM-8, and hardware contract:
  1. Schema contract & 0 name collisions against all 82 existing D2 + D3 features.
  2. Economic & physical recovery across all 4 families:
     - Multi-horizon causal SNR / Yang-Zhang & Parkinson range-noise separation (`5d/21d/63d`).
     - Microstructure proxies: Roll effective spread, FX-invariant Amihud shock z-score,
       LOT zero-return / stale-quote frequency, and FM-8 CN limit-lock indicator (`0.0` in US).
     - Anti-random-walk metrics: Lo-MacKinlay `VR(5)`/`VR(21)`, Kaufman efficiency ratio (`10d`),
       sign-flip rate, and `rfft` spectral noise entropy separating clean signal from noise.
     - Cross-sectional noise-regime indicators: Marchenko-Pastur noise-bulk fraction (zero-sync
       power iteration), dispersion z-score, and lag-1 rank-reversal whipsaw z-score.
  3. Bit-exact `0.0` future-mutation causality + exact backward gradient isolation + exact `0.0`
     online-prefix == full-batch equivalence (including day-0 `t=0`).
  4. True `O(1)`-memory streaming state (`NoisePurityStreamingState.step()` / `step_batch()`)
     and bounded-RAM `< 4 GB` `StreamingNoisePurityMaterializer` multi-slab parity (`0.0`),
     strict `< 2024-01-01` seal rejection, and FM-8 market isolation.
  5. Zero host-device syncs (`audit_zero_host_syncs == 0`) & zero forbidden AST calls
     (`.nonzero()`, `.solve()`, `.eigh()`, `.eigvalsh()`, `.svd()`, `torch.tensor()`).
  6. Strict FP32 / BF16 autocast parity (`0.0` diff), FX currency-scale invariance, `N=0`/`N=1`/
     `T=0`/`T=1`/1D/halted/NaN/Inf immunity, O(N) scaling up to `N=6000`, and `|r| < 0.85`
     orthogonality against all 33 D3 features and internally.
"""

from __future__ import annotations

import ast
import datetime
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.data.dataset_enrichment_sota import ENRICHED_SOTA_NAMES
from mars_titan.data.dataset_enrichment_v2_full import (
    ENRICHED_V2_FULL_NAMES,
    enrich_v2_full_torch,
)
from mars_titan.data.market_indices_macro_sota import (
    KEEP_ASSET_INDEX_MACRO_NAMES,
    MARKET_REGIME_INDEX_NAMES,
)
from mars_titan.data.noise_purity_features_sota import (
    NOISE_PURITY_DIM,
    NOISE_PURITY_GROUPS,
    NOISE_PURITY_LIMIT,
    NOISE_PURITY_NAMES,
    NOISE_PURITY_SCHEMA_VERSION,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    NoisePurityStreamingState,
    StreamingNoisePurityMaterializer,
    audit_noise_purity_orthogonality,
    compute_noise_purity_features_torch,
    materialize_noise_purity_memmap,
)
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs


def _make_ohlcv_panel(
    t_len: int = 240,
    n_assets: int = 28,
    seed: int = 101,
    *,
    price_scale: float = 1.0,
    halt_asset_idx: int | None = None,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_fac = 3
    fac = rng.normal(0.0, 0.008, size=(t_len, n_fac))
    loadings = rng.normal(0.0, 0.7, size=(n_fac, n_assets))
    loadings[0, :] = 1.0 + 0.2 * rng.standard_normal(n_assets)

    r_on = np.clip(
        0.4 * (fac @ loadings) + rng.normal(0.0, 0.006, size=(t_len, n_assets)), -0.15, 0.15
    )
    r_id = np.clip(
        0.6 * (fac @ loadings) + rng.normal(0.0, 0.011, size=(t_len, n_assets)), -0.15, 0.15
    )

    log_o = np.zeros((t_len, n_assets), dtype=np.float64)
    log_c = np.zeros((t_len, n_assets), dtype=np.float64)
    base = np.log(45.0 * price_scale) + rng.normal(0.0, 0.4, size=(n_assets,))
    log_o[0] = base
    log_c[0] = base + r_id[0]
    for t in range(1, t_len):
        log_o[t] = log_c[t - 1] + r_on[t]
        log_c[t] = log_o[t] + r_id[t]

    sp_h = np.abs(rng.normal(0.007, 0.003, size=(t_len, n_assets))) + 0.001
    sp_l = np.abs(rng.normal(0.007, 0.003, size=(t_len, n_assets))) + 0.001
    open_p = np.exp(log_o).astype(np.float32)
    close_p = np.exp(log_c).astype(np.float32)
    high_p = np.exp(np.maximum(log_o, log_c) + sp_h).astype(np.float32)
    low_p = np.exp(np.minimum(log_o, log_c) - sp_l).astype(np.float32)
    vol_p = np.exp(rng.normal(13.0, 0.7, size=(t_len, n_assets))).astype(np.float32)
    if halt_asset_idx is not None and 0 <= halt_asset_idx < n_assets:
        vol_p[:, halt_asset_idx] = 0.0
    return dict(open=open_p, high=high_p, low=low_p, close=close_p, volume=vol_p)


# ---------------------------------------------------------------------------
# 1. Schema Contract & Disjointness Against All 82 Existing D2 + D3 Features
# ---------------------------------------------------------------------------


def test_schema_contract_and_disjointness_from_d2_and_d3() -> None:
    assert NOISE_PURITY_SCHEMA_VERSION == "noise_purity_sota_v1"
    assert NOISE_PURITY_DIM == len(NOISE_PURITY_NAMES) == 16
    assert len(set(NOISE_PURITY_NAMES)) == NOISE_PURITY_DIM
    assert PRE_2024_EPOCH_DAY_LIMIT == 19723
    assert PRE_2024_DATE_LIMIT == "2024-01-01"

    grouped = tuple(n for grp in NOISE_PURITY_GROUPS.values() for n in grp)
    assert grouped == NOISE_PURITY_NAMES
    assert set(NOISE_PURITY_GROUPS.keys()) == {
        "snr_range_noise",
        "microstructure_churn",
        "anti_random_walk",
        "cross_sectional_regime",
    }

    existing_82 = (
        set(ENRICHED_SOTA_NAMES)
        | set(KEEP_ASSET_INDEX_MACRO_NAMES)
        | set(MARKET_REGIME_INDEX_NAMES)
        | set(ENRICHED_V2_FULL_NAMES)
    )
    assert set(NOISE_PURITY_NAMES).isdisjoint(existing_82)


# ---------------------------------------------------------------------------
# 2. Economic & Physical Recovery Across All 4 Noise-Purity Families
# ---------------------------------------------------------------------------


def test_signal_vs_brownian_noise_and_microstructure_separation() -> None:
    """Clean trending asset vs pure Brownian noise vs bid-ask bounce vs stale vs CN limit-lock."""
    t_len, n_a = 180, 16
    p = _make_ohlcv_panel(t_len=t_len, n_assets=n_a, seed=77)
    o = p["open"].copy()
    h = p["high"].copy()
    lo = p["low"].copy()
    c = p["close"].copy()
    v = p["volume"].copy()

    # Asset 0: Clean persistent drift with tiny intraday range noise
    rng = np.random.default_rng(9)
    r_clean = np.full(t_len, 0.008, dtype=np.float64) + rng.normal(0.0, 0.001, size=t_len)
    lc0 = np.log(50.0) + np.cumsum(r_clean)
    o[:, 0] = np.exp(lc0 - 0.003).astype(np.float32)
    c[:, 0] = np.exp(lc0).astype(np.float32)
    h[:, 0] = (np.maximum(o[:, 0], c[:, 0]) * 1.001).astype(np.float32)
    lo[:, 0] = (np.minimum(o[:, 0], c[:, 0]) * 0.999).astype(np.float32)

    # Asset 1: Pure high-frequency alternating bid-ask bounce / extreme whipsaw noise
    alt = np.where(np.arange(t_len) % 2 == 0, 0.022, -0.022)
    lc1 = np.log(50.0) + np.cumsum(alt)
    o[:, 1] = np.exp(lc1 - 0.5 * alt).astype(np.float32)
    c[:, 1] = np.exp(lc1).astype(np.float32)
    h[:, 1] = (np.maximum(o[:, 1], c[:, 1]) * 1.03).astype(np.float32)
    lo[:, 1] = (np.minimum(o[:, 1], c[:, 1]) * 0.97).astype(np.float32)

    # Asset 2: Stale / flat zero-return quote noise
    c[60:, 2] = c[59, 2]
    o[60:, 2] = c[59, 2]
    h[60:, 2] = c[59, 2]
    lo[60:, 2] = c[59, 2]

    # Asset 3: CN ±10% sealed one-word limit-lock episodes
    for t in range(120, 155):
        step = 0.099 if (t % 3 != 0) else 0.004
        c[t, 3] = c[t - 1, 3] * float(np.exp(step))
        o[t, 3] = c[t, 3]
        h[t, 3] = c[t, 3] * 1.0005
        lo[t, 3] = c[t, 3] * 0.9995

    # Asset 4: Sharp Amihud illiquidity shock at t=150 (huge intraday range on tiny volume)
    h[150, 4] = c[150, 4] * 1.12
    lo[150, 4] = c[150, 4] * 0.88
    v[150, 4] = v[149, 4] * 0.02

    idx = {nm: i for i, nm in enumerate(NOISE_PURITY_NAMES)}
    out_cn = compute_noise_purity_features_torch(o, h, lo, c, v, market="CN")
    out_us = compute_noise_purity_features_torch(o, h, lo, c, v, market="US")

    # Clean drift (asset 0) MUST have much higher SNR, Kaufman ER, VR(5)/VR(21), and lower
    # sign-flip rate & spectral noise entropy than alternating bounce noise (asset 1)!
    sl = slice(120, 175)
    for col in (
        "np_snr_yz_5d",
        "np_snr_yz_21d",
        "np_snr_yz_63d",
        "np_kaufman_eff_10d",
        "np_vr_log_5d",
        "np_vr_log_21d",
    ):
        assert (
            float(out_us[sl, 0, idx[col]].mean()) > float(out_us[sl, 1, idx[col]].mean()) + 0.15
        ), f"Expected clean drift > whipsaw noise on {col}"
    assert (
        float(out_us[sl, 1, idx["np_roll_spread_21d"]].mean())
        > float(out_us[sl, 0, idx["np_roll_spread_21d"]].mean()) + 0.5
    )
    assert (
        float(out_us[sl, 1, idx["np_sign_flip_rate_21d"]].mean())
        > float(out_us[sl, 0, idx["np_sign_flip_rate_21d"]].mean()) + 0.5
    )
    assert (
        float(out_us[sl, 0, idx["np_spectral_noise_entropy_32d"]].mean())
        < float(out_us[sl, 5, idx["np_spectral_noise_entropy_32d"]].mean()) - 0.05
    )

    # Stale quote asset 2 dominates np_stale_zero_ret_freq_21d
    assert (
        float(out_us[120:175, 2, idx["np_stale_zero_ret_freq_21d"]].mean())
        > float(out_us[120:175, 5, idx["np_stale_zero_ret_freq_21d"]].mean()) + 0.5
    )

    # Amihud illiquidity shock at t=150 on asset 4 produces strong positive z-score spike
    assert float(out_us[150, 4, idx["np_amihud_shock_z_63d"]]) > 2.5

    # FM-8: CN limit-lock indicator fires strongly in CN and is EXACTLY 0.0 in US!
    assert float(out_us[:, :, idx["np_cn_limit_lock_noise_21d"]].abs().max()) == 0.0
    assert float(out_cn[135:155, 3, idx["np_cn_limit_lock_noise_21d"]].mean()) > 0.5

    with pytest.raises(ValueError, match="FM-8"):
        compute_noise_purity_features_torch(o, h, lo, c, v, market="ALL")  # type: ignore[arg-type]


def test_cross_sectional_regime_indicators_mp_dispersion_and_whipsaw() -> None:
    """Verify MP bulk z-score, dispersion spike, and cross-sectional whipsaw reversal."""
    t_len, n_a = 200, 32
    rng = np.random.default_rng(314)
    # Build pure i.i.d. baseline first, then inject (a) strong dispersion burst at t=160,
    # (b) violent cross-sectional rank-reversal whipsaw at t=170..176.
    r_cc = rng.normal(0.0, 0.010, size=(t_len, n_a))
    r_cc[160, :] = rng.normal(0.0, 0.065, size=n_a)  # dispersion shock
    # Alternating perfect cross-sectional inversions for whipsaw regime
    base_rank = np.linspace(-0.03, 0.03, n_a)
    for k, t in enumerate(range(170, 178)):
        r_cc[t, :] = base_rank if (k % 2 == 0) else -base_rank

    log_c = np.log(50.0) + np.cumsum(r_cc, axis=0)
    close_p = np.exp(log_c).astype(np.float32)
    open_p = (close_p * np.exp(-0.5 * r_cc)).astype(np.float32)
    high_p = (np.maximum(open_p, close_p) * 1.008).astype(np.float32)
    low_p = (np.minimum(open_p, close_p) * 0.992).astype(np.float32)
    vol_p = np.full((t_len, n_a), 1e6, dtype=np.float32)

    idx = {nm: i for i, nm in enumerate(NOISE_PURITY_NAMES)}
    out = compute_noise_purity_features_torch(open_p, high_p, low_p, close_p, vol_p, market="US")

    assert float(out[160, 0, idx["np_cs_dispersion_z_63d"]]) > 2.0
    assert float(out[176, 0, idx["np_cs_whipsaw_z_63d"]]) > 1.5
    assert torch.isfinite(out[:, :, idx["np_mp_noise_bulk_z_63d"]]).all()


# ---------------------------------------------------------------------------
# 3. P0 Bit-Exact Causality (0.0), Backward Grad Isolation & Online == Batch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_bit_exact_causality_and_online_prefix_equivalence(market: str) -> None:
    t_len, n_a = 180, 20
    p = _make_ohlcv_panel(t_len=t_len, n_assets=n_a, seed=202 if market == "US" else 303)
    t_cut = 110

    o_mut = p["open"].copy()
    h_mut = p["high"].copy()
    l_mut = p["low"].copy()
    c_mut = p["close"].copy()
    v_mut = p["volume"].copy()
    o_mut[t_cut + 1 :] *= 4.3
    h_mut[t_cut + 1 :] *= 5.1
    l_mut[t_cut + 1 :] *= 0.21
    c_mut[t_cut + 1 :] *= 4.7
    v_mut[t_cut + 1 :] *= 11.5

    out_full = compute_noise_purity_features_torch(
        p["open"], p["high"], p["low"], p["close"], p["volume"], market=market
    )
    out_mut = compute_noise_purity_features_torch(o_mut, h_mut, l_mut, c_mut, v_mut, market=market)
    max_past_diff = float((out_full[: t_cut + 1] - out_mut[: t_cut + 1]).abs().max())
    max_future_diff = float((out_full[t_cut + 1 :] - out_mut[t_cut + 1 :]).abs().max())
    assert max_past_diff == 0.0, f"CAUSALITY LEAKAGE: max_past_diff={max_past_diff}"
    assert max_future_diff > 0.1, "Future mutation had no effect — invalid causality check"

    # Exact 0.0 online prefix equivalence including day-0 (t=0) and arbitrary mid-history cut!
    for end_t in (1, 10, 65, 130):
        out_pref = compute_noise_purity_features_torch(
            p["open"][:end_t],
            p["high"][:end_t],
            p["low"][:end_t],
            p["close"][:end_t],
            p["volume"][:end_t],
            market=market,
        )
        pref_diff = float((out_full[:end_t] - out_pref).abs().max())
        assert pref_diff == 0.0, f"Online prefix[:{end_t}] != batch: max_diff={pref_diff}"


def test_backward_gradient_causal_isolation_and_n1_autograd() -> None:
    p = _make_ohlcv_panel(t_len=110, n_assets=6, seed=404)
    o = torch.from_numpy(p["open"]).requires_grad_(True)
    h = torch.from_numpy(p["high"]).requires_grad_(True)
    lo = torch.from_numpy(p["low"]).requires_grad_(True)
    c = torch.from_numpy(p["close"]).requires_grad_(True)
    v = torch.from_numpy(p["volume"]).requires_grad_(True)

    t_cut = 75
    out = compute_noise_purity_features_torch(o, h, lo, c, v, market="US")
    out[: t_cut + 1].sum().backward()
    for name, grad in (
        ("open", o.grad),
        ("high", h.grad),
        ("low", lo.grad),
        ("close", c.grad),
        ("volume", v.grad),
    ):
        assert grad is not None
        assert torch.isfinite(grad).all(), f"Non-finite gradient in {name}"
        assert float(grad[t_cut + 1 :].abs().max()) == 0.0, f"Future gradient leak in {name}"

    # N=1 autograd safety
    c1 = torch.from_numpy(p["close"][:, :1].copy()).requires_grad_(True)
    out1 = compute_noise_purity_features_torch(
        p["open"][:, :1], p["high"][:, :1], p["low"][:, :1], c1, p["volume"][:, :1], market="US"
    )
    out1.sum().backward()
    assert c1.grad is not None and torch.isfinite(c1.grad).all()


# ---------------------------------------------------------------------------
# 4. True O(1)-Memory Streaming State & Multi-Slab Materializer Parity
# ---------------------------------------------------------------------------


def test_o1_streaming_state_exact_parity_and_constant_memory() -> None:
    t_len, n_a = 260, 18
    p = _make_ohlcv_panel(t_len=t_len, n_assets=n_a, seed=505)
    ref = compute_noise_purity_features_torch(
        p["open"], p["high"], p["low"], p["close"], p["volume"], market="CN"
    )

    # 1. Slabbed step_batch streaming with O(1) state memory
    st_slab = NoisePurityStreamingState(market="CN", n_assets=n_a, max_history=140)
    chunks: list[torch.Tensor] = []
    mem_trace: list[int] = []
    for t0 in range(0, t_len, 45):
        t1 = min(t0 + 45, t_len)
        chunks.append(
            st_slab.step_batch(
                p["open"][t0:t1],
                p["high"][t0:t1],
                p["low"][t0:t1],
                p["close"][t0:t1],
                p["volume"][t0:t1],
            )
        )
        mem_trace.append(st_slab.state_memory_bytes())
    streamed = torch.cat(chunks, dim=0)
    assert float((streamed - ref).abs().max()) == 0.0
    # Once saturated at max_history=140, state memory MUST remain strictly constant O(1) in T!
    expected_cap = 5 * 140 * n_a * 4
    assert mem_trace[-1] == expected_cap
    assert mem_trace[-2] == expected_cap

    # 2. Online single-session step() equivalence (day-0 through day-200)
    st_online = NoisePurityStreamingState(market="CN", n_assets=n_a, max_history=140)
    online_rows = [
        st_online.step(p["open"][t], p["high"][t], p["low"][t], p["close"][t], p["volume"][t])
        for t in range(180)
    ]
    online_mat = torch.stack(online_rows, dim=0)
    assert float((online_mat - ref[:180]).abs().max()) == 0.0


def test_streaming_memmap_materializer_parity_and_2024_seal(tmp_path: Path) -> None:
    t_len, n_a = 300, 20
    p = _make_ohlcv_panel(t_len=t_len, n_assets=n_a, seed=606)
    start_date = datetime.date(2022, 1, 3)
    session_dates = [(start_date + datetime.timedelta(days=i)).isoformat() for i in range(t_len)]
    tickers = [f"US_{j:03d}" for j in range(n_a)]

    ref = compute_noise_purity_features_torch(
        p["open"], p["high"], p["low"], p["close"], p["volume"], market="US"
    )
    out_dir = tmp_path / "np_slab_out"
    manifest = materialize_noise_purity_memmap(
        output_dir=out_dir,
        market="US",
        session_dates=session_dates,
        tickers=tickers,
        open_=p["open"],
        high=p["high"],
        low=p["low"],
        close=p["close"],
        volume=p["volume"],
        slab_sessions=70,
        overlap_sessions=160,
        max_ram_gb=4.0,
        output_dtype=np.float32,
        export_npz=True,
    )
    assert manifest["schema_version"] == NOISE_PURITY_SCHEMA_VERSION
    assert manifest["strictly_pre_2024"] is True
    assert manifest["max_epoch_day"] < PRE_2024_EPOCH_DAY_LIMIT
    assert manifest["n_slabs"] >= 4
    assert manifest["estimated_peak_ram_gb"] < 4.0
    assert (out_dir / "noise_purity_features.npy").is_file()
    assert (out_dir / "noise_purity_manifest.json").is_file()
    assert (out_dir / "noise_purity_features_US_fp32.npz").is_file()

    mm = np.load(out_dir / "noise_purity_features.npy", mmap_mode="r")
    assert mm.shape == (t_len, n_a, NOISE_PURITY_DIM)
    assert mm.dtype == np.float32
    assert np.isfinite(mm).all()
    assert float(np.max(np.abs(np.asarray(mm) - ref.numpy()))) == 0.0

    # Strict <2024 seal rejection on session_dates and target_available_at
    with pytest.raises(ValueError, match="2024"):
        materialize_noise_purity_memmap(
            output_dir=tmp_path / "bad_s",
            market="US",
            session_dates=list(session_dates[:-1]) + ["2024-01-01"],
            tickers=tickers,
            open_=p["open"],
            high=p["high"],
            low=p["low"],
            close=p["close"],
            volume=p["volume"],
        )
    with pytest.raises(ValueError, match="2024"):
        materialize_noise_purity_memmap(
            output_dir=tmp_path / "bad_t",
            market="US",
            session_dates=session_dates,
            tickers=tickers,
            open_=p["open"],
            high=p["high"],
            low=p["low"],
            close=p["close"],
            volume=p["volume"],
            target_available_at=list(session_dates[:-1]) + ["2024-01-02T16:00:00Z"],
        )


# ---------------------------------------------------------------------------
# 5. Zero Host-Sync AST Audit, Strict FP32/BF16 Parity, Edge Shapes & O(N)
# ---------------------------------------------------------------------------


def test_zero_host_syncs_and_no_forbidden_gpu_patterns() -> None:
    import mars_titan.data.noise_purity_features_sota as mod

    mod_path = Path(inspect.getsourcefile(mod) or "")
    assert mod_path.is_file()
    audit = audit_zero_host_syncs(mod_path)
    assert audit["total_findings"] == 0, f"Host-sync findings: {audit['findings']}"
    assert audit["clean"] is True

    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    forbidden_linalg = {"solve", "eigh", "eigvalsh", "eig", "svd", "svdvals", "pinv"}
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "nonzero":
                bad.append(f"L{node.lineno}: .nonzero()")
            elif node.func.attr in forbidden_linalg:
                bad.append(f"L{node.lineno}: .{node.func.attr}()")
            elif (
                node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                bad.append(f"L{node.lineno}: torch.tensor()")
    assert not bad, f"Forbidden static GPU patterns: {bad}"


def test_edge_shapes_halts_nan_immunity_fx_invariance_and_autocast_parity() -> None:
    # Empty T=0, N=0, T=1, 1D [T], N=1
    z_t0 = compute_noise_purity_features_torch(
        np.empty((0, 4), np.float32),
        np.empty((0, 4), np.float32),
        np.empty((0, 4), np.float32),
        np.empty((0, 4), np.float32),
        np.empty((0, 4), np.float32),
        market="US",
    )
    assert z_t0.shape == (0, 4, NOISE_PURITY_DIM)

    z_n0 = compute_noise_purity_features_torch(
        np.empty((10, 0), np.float32),
        np.empty((10, 0), np.float32),
        np.empty((10, 0), np.float32),
        np.empty((10, 0), np.float32),
        np.empty((10, 0), np.float32),
        market="CN",
    )
    assert z_n0.shape == (10, 0, NOISE_PURITY_DIM)

    p = _make_ohlcv_panel(t_len=160, n_assets=18, seed=707, halt_asset_idx=2)
    out_1d = compute_noise_purity_features_torch(
        p["open"][:, 0],
        p["high"][:, 0],
        p["low"][:, 0],
        p["close"][:, 0],
        p["volume"][:, 0],
        market="US",
    )
    assert out_1d.shape == (160, NOISE_PURITY_DIM)
    assert torch.isfinite(out_1d).all()

    # Halted asset (col 2) must be exact 0.0; hostile NaN/Inf cells must remain 0-NaN
    c_bad = p["close"].copy()
    c_bad[40:45, 5] = np.nan
    h_bad = p["high"].copy()
    h_bad[50:55, 6] = np.inf
    out_bad = compute_noise_purity_features_torch(
        p["open"], h_bad, p["low"], c_bad, p["volume"], market="CN"
    )
    assert torch.isfinite(out_bad).all()
    assert float(out_bad.abs().max()) <= NOISE_PURITY_LIMIT
    assert float(out_bad[:, 2, :].abs().max()) == 0.0

    # FX currency-scale invariance (CNY/USD = 7.25)
    out_usd = compute_noise_purity_features_torch(
        p["open"], p["high"], p["low"], p["close"], p["volume"], market="US"
    )
    out_cny = compute_noise_purity_features_torch(
        p["open"] * 7.25,
        p["high"] * 7.25,
        p["low"] * 7.25,
        p["close"] * 7.25,
        p["volume"],
        market="US",
    )
    assert float((out_usd - out_cny).abs().max()) < 1e-3

    # BF16 autocast parity with FP32 inputs MUST be bit-exact 0.0 inside _autocast_disabled
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac = compute_noise_purity_features_torch(
            p["open"], p["high"], p["low"], p["close"], p["volume"], market="US"
        )
    assert out_ac.dtype == torch.float32
    assert float((out_usd - out_ac).abs().max()) == 0.0


def test_orthogonality_against_d3_and_n6000_o_n_scaling() -> None:
    p = _make_ohlcv_panel(t_len=240, n_assets=32, seed=808)
    d3 = enrich_v2_full_torch(p["open"], p["high"], p["low"], p["close"], p["volume"])
    np_f = compute_noise_purity_features_torch(
        p["open"], p["high"], p["low"], p["close"], p["volume"], market="US"
    )
    orth = audit_noise_purity_orthogonality(
        np_f,
        d3,
        noise_purity_names=NOISE_PURITY_NAMES,
        reference_names=ENRICHED_V2_FULL_NAMES,
        warmup_sessions=70,
        collinearity_threshold=0.85,
    )
    assert orth["orthogonality_passed"] is True, f"Orthogonality failed: {orth}"
    assert orth["max_abs_self_corr"] < 0.85
    assert orth["max_abs_cross_corr"] is not None and orth["max_abs_cross_corr"] < 0.85

    # O(N) scaling smoke up to N=6000 (short T=80 window, bounded RAM & fast CPU execution)
    p_big = _make_ohlcv_panel(t_len=80, n_assets=6000, seed=909)
    mat_est = StreamingNoisePurityMaterializer(market="US", slab_sessions=128, overlap_sessions=160)
    assert mat_est.estimate_slab_ram_gb(6000, mat_est._auto_slab_sessions(6000)) < 4.0
    out_big = compute_noise_purity_features_torch(
        p_big["open"], p_big["high"], p_big["low"], p_big["close"], p_big["volume"], market="US"
    )
    assert out_big.shape == (80, 6000, NOISE_PURITY_DIM)
    assert out_big.dtype == torch.float32
    assert torch.isfinite(out_big).all()

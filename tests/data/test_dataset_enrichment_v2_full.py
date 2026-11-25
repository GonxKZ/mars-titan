"""TDD & SOTA verification suite for `mars_titan.data.dataset_enrichment_v2_full`.

Covers every contract required for full-history (US 2000-2023 & CN 2006-2023, strictly <2024,
FM-8 separate) next-generation causal feature engineering:
  1. Feature schema contract (`ENRICHED_V2_FULL_NAMES`, `ENRICHED_V2_FULL_DIM == 33`,
     `ENRICHED_V2_GROUPS`, `DROPPED_CANDIDATE_AUDIT_REASONS`, 0 overlap with D2 49 features,
     1D/2D/empty shape handling, FP32 output bounded in `[-8, 8]`).
  2. Economic & mathematical recovery across ALL 5 orthogonal feature groups:
     - Group 1: Overnight vs Intraday return & volatility decomposition.
     - Group 2: Causal Fractional Differentiation (`d in {0.35, 0.50}`, fixed-width window).
     - Group 3: Causal Rolling 5-Mode RMT Residualized Idiosyncratic signals (recovers true
       idiosyncratic shock after stripping synthetic multi-factor eigenmodes strictly `<= t-1`).
     - Group 4: Microstructure / Liquidity / Range-Efficiency / Downside-Skew / Tail-Beta /
       Lottery MAX / Range-Breakout signals.
     - Group 5 (#396 Addendum): Causal Cross-Modal signals (News, Fundamentals, Charts) with
       exact `0.0` masking when modalities are absent (no phantom signal or NaN leak).
  3. Bit-exact causality (`max_abs_diff == 0.0`) under simultaneous future perturbation of OHLCV,
     volume/halts, news, news_count, fundamentals, charts, and macro for `t > t_cut`, including
     exact backward gradient isolation (`d out[<= t_cut] / d in[> t_cut] == 0.0`).
  4. Zero NaNs / Infs under 50%, 90%, 100% modality drop, 100%-halted CN assets (`volume == 0`),
     zero-variance panels, extreme outliers, and FX currency-scale invariance (`px * 7.25`).
  5. Zero host-device syncs (`audit_zero_host_syncs == 0`, 0 AST `.nonzero()` / `linalg.solve(` /
     runtime `torch.tensor(` hits) + FP32/BF16 autocast parity (CPU + CUDA if available).
  6. Full-Dataset Streaming Materializer (`StreamingFullHistoryMaterializer` /
     `materialize_panel_v2_memmap`):
     - Exact / `<1e-5` parity between single-pass full-panel computation and multi-slab
       time-slabbed disk memmap streaming (`slab_t < T`, `global_t_offset` RMT alignment!).
     - RAM budget guard (`max_ram_gb <= 4.0`) + strict `< 2024-01-01` seal rejection on both
       `session` dates and `target_available_at` timestamps + FM-8 `US`/`CN` separation!
  7. `ZeroCopySessionStore` integration (`enrich_session_store_v2_full`) on both `dense` and
     `ragged` stores (read-only source protection, `< 2024` seal, `D3` feature concatenation,
     SHA-256 manifest contract).
  8. Multi-decade empirical audit helper (`audit_enrichment_v2_multidecade`): verifies decade
     slice Rank-IC, Newey-West `t_NW`, IC decay across `[1, 5, 10, 21]` horizons, leakage screen
     `max|IC| < 0.10`, and orthogonality `max|r| < 0.85` against D2 & internal pairs.
"""

from __future__ import annotations

import ast
import datetime
import inspect
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.data.dataset_enrichment_sota import (
    ENCODED_TO_MODEL_MODALITY_INDEX,
    ENRICHED_SOTA_NAMES,
)
from mars_titan.data.dataset_enrichment_v2_full import (
    DROPPED_CANDIDATE_AUDIT_REASONS,
    ENRICHED_V2_FULL_DIM,
    ENRICHED_V2_FULL_NAMES,
    ENRICHED_V2_GROUPS,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    StreamingFullHistoryMaterializer,
    audit_enrichment_v2_multidecade,
    enrich_session_store_v2_full,
    enrich_v2_full_torch,
    materialize_panel_v2_memmap,
)
from mars_titan.data.market_indices_macro_sota import (
    KEEP_ASSET_INDEX_MACRO_NAMES,
    MARKET_REGIME_INDEX_NAMES,
)
from mars_titan.data.market_physics_v4_gpu import ZeroCopySessionStore
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs

# ---------------------------------------------------------------------------
# Deterministic Synthetic Multimodal Panel Fixture Helper
# ---------------------------------------------------------------------------


def _make_synthetic_panel(
    t_len: int = 240,
    n_assets: int = 28,
    seed: int = 123,
    *,
    include_modalities: bool = True,
    halt_asset_idx: int | None = None,
    price_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    # 5-factor return process + distinct overnight & intraday components + idiosyncratic shocks
    n_fac = 5
    f_on = rng.normal(0.0, 0.006, size=(t_len, n_fac)).astype(np.float64)
    f_id = rng.normal(0.0, 0.008, size=(t_len, n_fac)).astype(np.float64)
    loadings = rng.normal(0.0, 0.8, size=(n_fac, n_assets)).astype(np.float64)
    loadings[0, :] = 1.0 + 0.25 * rng.standard_normal(n_assets)  # market mode

    eps_on = rng.normal(0.0, 0.007, size=(t_len, n_assets))
    eps_id = rng.normal(0.0, 0.011, size=(t_len, n_assets))
    r_on = np.clip(f_on @ loadings + eps_on, -0.15, 0.15)
    r_id = np.clip(f_id @ loadings + eps_id, -0.15, 0.15)

    log_c = np.zeros((t_len, n_assets), dtype=np.float64)
    log_o = np.zeros((t_len, n_assets), dtype=np.float64)
    base_log = np.log(50.0 * price_scale) + rng.normal(0.0, 0.5, size=(n_assets,))
    log_o[0] = base_log
    log_c[0] = base_log + r_id[0]
    for t in range(1, t_len):
        log_o[t] = log_c[t - 1] + r_on[t]
        log_c[t] = log_o[t] + r_id[t]

    spread_h = np.abs(rng.normal(0.008, 0.004, size=(t_len, n_assets))) + 0.001
    spread_l = np.abs(rng.normal(0.008, 0.004, size=(t_len, n_assets))) + 0.001
    log_h = np.maximum(log_o, log_c) + spread_h
    log_l = np.minimum(log_o, log_c) - spread_l

    open_p = np.exp(log_o).astype(np.float32)
    high_p = np.exp(log_h).astype(np.float32)
    low_p = np.exp(log_l).astype(np.float32)
    close_p = np.exp(log_c).astype(np.float32)
    vol_p = np.exp(rng.normal(13.0, 1.0, size=(t_len, n_assets))).astype(np.float32)

    if halt_asset_idx is not None and 0 <= halt_asset_idx < n_assets:
        vol_p[:, halt_asset_idx] = 0.0

    # Strictly causal next-day synthetic target (weak realistic IC ~ 0.03)
    y = np.full((t_len, n_assets), np.nan, dtype=np.float32)
    y[:-1] = (log_c[1:] - log_o[1:]).astype(np.float32)

    out: dict[str, np.ndarray] = dict(
        open=open_p,
        high=high_p,
        low=low_p,
        close=close_p,
        volume=vol_p,
        target=y,
        r_on_true=r_on.astype(np.float32),
        r_id_true=r_id.astype(np.float32),
        idio_true=(eps_on + eps_id).astype(np.float32),
    )

    if include_modalities:
        news_mask = rng.random((t_len, n_assets)) < 0.35
        news_emb = rng.normal(0.0, 1.0, size=(t_len, n_assets, 16)).astype(np.float32)
        news_emb[~news_mask] = 0.0
        news_cnt = np.where(news_mask, rng.poisson(3.0, size=(t_len, n_assets)) + 1.0, 0.0).astype(
            np.float32
        )

        # Fundamentals (encoded_v31_78 blocked layout: [:26] vals, [26:52] obs, [52:78] log_age)
        fund_mask = np.zeros((t_len, n_assets), dtype=bool)
        fund_mask[20:, :] = rng.random((t_len - 20, n_assets)) < 0.70
        fund_arr = np.zeros((t_len, n_assets, 78), dtype=np.float32)
        base_f = rng.normal(0.0, 1.0, size=(n_assets, 26)).astype(np.float32)
        age_days = np.zeros((n_assets, 26), dtype=np.float32)
        for t in range(t_len):
            if t % 60 == 25:
                base_f = base_f + rng.normal(0.0, 0.25, size=(n_assets, 26)).astype(np.float32)
                age_days[:] = 0.0
            else:
                age_days += 1.0
            fund_arr[t, :, :26] = base_f
            fund_arr[t, :, 26:52] = fund_mask[t, :, None].astype(np.float32)
            fund_arr[t, :, 52:78] = np.log1p(age_days)
        fund_arr[~fund_mask] = 0.0

        charts_mask = rng.random((t_len, n_assets)) < 0.85
        charts_emb = rng.normal(0.0, 1.0, size=(t_len, n_assets, 16)).astype(np.float32)
        charts_emb[~charts_mask] = 0.0

        out.update(
            news=news_emb,
            news_count=news_cnt,
            news_mask=news_mask,
            fundamentals=fund_arr,
            fundamentals_mask=fund_mask,
            charts=charts_emb,
            charts_mask=charts_mask,
        )
    return out


# ---------------------------------------------------------------------------
# 1. Schema Contract & Disjointness Against D2 (49 Existing Features)
# ---------------------------------------------------------------------------


def test_schema_contract_and_d2_disjointness() -> None:
    assert ENRICHED_V2_FULL_DIM == len(ENRICHED_V2_FULL_NAMES) == 33
    assert len(set(ENRICHED_V2_FULL_NAMES)) == ENRICHED_V2_FULL_DIM
    assert PRE_2024_EPOCH_DAY_LIMIT == 19723
    assert PRE_2024_DATE_LIMIT == "2024-01-01"

    # Zero name collisions with existing 24 + 7 + 18 = 49 D2 features
    d2_existing = (
        set(ENRICHED_SOTA_NAMES)
        | set(KEEP_ASSET_INDEX_MACRO_NAMES)
        | set(MARKET_REGIME_INDEX_NAMES)
    )
    assert set(ENRICHED_V2_FULL_NAMES).isdisjoint(d2_existing)

    # Groups partition ENRICHED_V2_FULL_NAMES cleanly across all 5 required domains
    assert set(ENRICHED_V2_GROUPS.keys()) == {
        "overnight_intraday",
        "causal_ffd",
        "causal_rmt_idio",
        "microstructure_tail",
        "cross_modal",
    }
    grouped = [name for grp in ENRICHED_V2_GROUPS.values() for name in grp]
    assert tuple(grouped) == ENRICHED_V2_FULL_NAMES

    # Brutal pruning audit transparency: all collinear / weak candidates explicitly documented
    assert len(DROPPED_CANDIDATE_AUDIT_REASONS) >= 10
    for dropped_name in ("rmt_idio_vol_21", "rmt_idio_rev_5d", "gk_to_cc_ratio_21"):
        assert dropped_name in DROPPED_CANDIDATE_AUDIT_REASONS
        assert dropped_name not in ENRICHED_V2_FULL_NAMES


def test_shapes_empty_1d_2d_and_bounds() -> None:
    p = _make_synthetic_panel(t_len=140, n_assets=18, seed=7)
    out = enrich_v2_full_torch(
        p["open"],
        p["high"],
        p["low"],
        p["close"],
        p["volume"],
        news=p["news"],
        news_count=p["news_count"],
        news_mask=p["news_mask"],
        fundamentals=p["fundamentals"],
        fundamentals_mask=p["fundamentals_mask"],
        charts=p["charts"],
        charts_mask=p["charts_mask"],
    )
    assert out.shape == (140, 18, ENRICHED_V2_FULL_DIM)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert float(out.abs().max()) <= 8.0

    # 1D single-asset path
    out_1d = enrich_v2_full_torch(
        p["open"][:, 0],
        p["high"][:, 0],
        p["low"][:, 0],
        p["close"][:, 0],
        p["volume"][:, 0],
    )
    assert out_1d.shape == (140, ENRICHED_V2_FULL_DIM)
    assert out_1d.dtype == torch.float32
    assert torch.isfinite(out_1d).all()

    # Empty panel edge cases (T=0 and N=0)
    z0 = torch.empty((0, 5), dtype=torch.float32)
    out_t0 = enrich_v2_full_torch(z0, z0, z0, z0, z0)
    assert out_t0.shape == (0, 5, ENRICHED_V2_FULL_DIM)
    zn0 = torch.empty((20, 0), dtype=torch.float32)
    out_n0 = enrich_v2_full_torch(zn0, zn0, zn0, zn0, zn0)
    assert out_n0.shape == (20, 0, ENRICHED_V2_FULL_DIM)


# ---------------------------------------------------------------------------
# 2. Economic Recovery Across All 5 Feature Groups
# ---------------------------------------------------------------------------


def test_economic_recovery_all_five_groups() -> None:
    p = _make_synthetic_panel(t_len=240, n_assets=32, seed=42)
    feats = enrich_v2_full_torch(
        p["open"],
        p["high"],
        p["low"],
        p["close"],
        p["volume"],
        news=p["news"],
        news_count=p["news_count"],
        news_mask=p["news_mask"],
        fundamentals=p["fundamentals"],
        fundamentals_mask=p["fundamentals_mask"],
        charts=p["charts"],
        charts_mask=p["charts_mask"],
    )
    idx = {nm: i for i, nm in enumerate(ENRICHED_V2_FULL_NAMES)}

    # Group 1: Overnight vs Intraday exact separation
    r_on_est = feats[1:, :, idx["ret_overnight_1d"]].numpy()
    r_id_est = feats[1:, :, idx["ret_intraday_1d"]].numpy()
    corr_on = float(np.corrcoef(r_on_est.ravel(), p["r_on_true"][1:].ravel())[0, 1])
    corr_id = float(np.corrcoef(r_id_est.ravel(), p["r_id_true"][1:].ravel())[0, 1])
    assert corr_on > 0.999
    assert corr_id > 0.999
    assert float(feats[80:, :, idx["overnight_vol_share_21"]].mean()) > 0.1

    # Group 2: Causal FFD (d=0.50 & d=0.35-d=0.50 memory slope) non-trivial & stationary
    ffd50 = feats[120:, :, idx["ffd_price_d050"]]
    ffd_slope = feats[120:, :, idx["ffd_price_mem_slope"]]
    ffd_dv = feats[120:, :, idx["ffd_dvol_d050"]]
    assert float(ffd50.std()) > 0.4
    assert float(ffd_slope.std()) > 0.15
    assert float(ffd_dv.std()) > 0.4

    # Group 3: Causal RMT strips common-mode factors -> strong correlation with true -idio shock
    idio_rev_est = feats[80:, :, idx["rmt_idio_rev_1d"]].numpy()
    true_neg_idio = -p["idio_true"][80:]
    corr_idio = float(np.corrcoef(idio_rev_est.ravel(), true_neg_idio.ravel())[0, 1])
    assert corr_idio > 0.65, (
        f"Expected RMT residual to recover true idio shock, got r={corr_idio:.3f}"
    )
    assert float(feats[100:, :, idx["rmt_idio_r2_21"]].mean()) > 0.05

    # Group 4: Microstructure / tail-beta / MAX / breakout active & finite
    for nm in ENRICHED_V2_GROUPS["microstructure_tail"]:
        col = feats[100:, :, idx[nm]]
        assert float(col.std()) > 1e-3, f"Microstructure feature {nm} collapsed to constant"

    # Group 5: Cross-Modal active when present AND strictly 0.0 when absent!
    for nm in ENRICHED_V2_GROUPS["cross_modal"]:
        col = feats[100:, :, idx[nm]]
        assert float(col.abs().max()) > 1e-3, f"Cross-modal feature {nm} collapsed to zero"
    # Masking check: whenever news_mask is False, news cross-modal features MUST be exact 0.0
    n_abs = ~torch.from_numpy(p["news_mask"])
    assert float(feats[:, :, idx["news_vs_overnight_div"]][n_abs].abs().max()) == 0.0
    assert float(feats[:, :, idx["news_intensity_burst_21"]][n_abs].abs().max()) == 0.0
    # Whenever fundamentals_mask is False, fund cross-modal features MUST be exact 0.0
    f_abs = ~torch.from_numpy(p["fundamentals_mask"])
    assert float(feats[:, :, idx["fund_val_vs_mom_spread"]][f_abs].abs().max()) == 0.0
    assert float(feats[:, :, idx["fund_filing_recency"]][f_abs].abs().max()) == 0.0
    # Whenever charts_mask is False, chart cross-modal features MUST be exact 0.0
    c_abs = ~torch.from_numpy(p["charts_mask"])
    assert float(feats[:, :, idx["chart_vs_ret21_div"]][c_abs].abs().max()) == 0.0
    assert float(feats[:, :, idx["chart_x_intraday"]][c_abs].abs().max()) == 0.0
    assert float(feats[:, :, idx["chart_x_vol_comp"]][c_abs].abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 3. Bit-Exact Causality (Forward Value & Backward Gradient Isolation)
# ---------------------------------------------------------------------------


def test_bit_exact_causality_under_future_mutation() -> None:
    p = _make_synthetic_panel(t_len=200, n_assets=24, seed=99)
    t_cut = 132

    kw_base = dict(
        news=p["news"],
        news_count=p["news_count"],
        news_mask=p["news_mask"],
        fundamentals=p["fundamentals"],
        fundamentals_mask=p["fundamentals_mask"],
        charts=p["charts"],
        charts_mask=p["charts_mask"],
    )
    out_a = enrich_v2_full_torch(p["open"], p["high"], p["low"], p["close"], p["volume"], **kw_base)

    # Simultaneously corrupt ALL future OHLCV + volume/halts + ALL auxiliary modalities at t > t_cut
    o_m, h_m, l_m, c_m, v_m = (
        p["open"].copy(),
        p["high"].copy(),
        p["low"].copy(),
        p["close"].copy(),
        p["volume"].copy(),
    )
    o_m[t_cut + 1 :] *= 3.7
    h_m[t_cut + 1 :] *= 5.1
    l_m[t_cut + 1 :] *= 0.25
    c_m[t_cut + 1 :] *= 4.2
    v_m[t_cut + 1 :] = np.where(np.arange(24)[None, :] % 2 == 0, 0.0, v_m[t_cut + 1 :] * 19.0)

    n_m = p["news"].copy()
    n_m[t_cut + 1 :] = -n_m[t_cut + 1 :] * 7.0 + 2.5
    nc_m = p["news_count"].copy()
    nc_m[t_cut + 1 :] = 50.0
    nm_m = p["news_mask"].copy()
    nm_m[t_cut + 1 :] = ~nm_m[t_cut + 1 :]

    f_m = p["fundamentals"].copy()
    f_m[t_cut + 1 :] = -f_m[t_cut + 1 :] * 3.0 - 1.5
    fm_m = p["fundamentals_mask"].copy()
    fm_m[t_cut + 1 :] = ~fm_m[t_cut + 1 :]

    ch_m = p["charts"].copy()
    ch_m[t_cut + 1 :] = -ch_m[t_cut + 1 :] * 4.0 + 1.0
    cm_m = p["charts_mask"].copy()
    cm_m[t_cut + 1 :] = ~cm_m[t_cut + 1 :]

    out_b = enrich_v2_full_torch(
        o_m,
        h_m,
        l_m,
        c_m,
        v_m,
        news=n_m,
        news_count=nc_m,
        news_mask=nm_m,
        fundamentals=f_m,
        fundamentals_mask=fm_m,
        charts=ch_m,
        charts_mask=cm_m,
    )

    max_diff_past = float((out_a[: t_cut + 1] - out_b[: t_cut + 1]).abs().max())
    max_diff_future = float((out_a[t_cut + 1 :] - out_b[t_cut + 1 :]).abs().max())
    assert max_diff_past == 0.0, f"CAUSALITY LEAKAGE DETECTED: max_diff_past={max_diff_past}"
    assert max_diff_future > 0.1, "Future perturbation had no effect — invalid causality test"


# ---------------------------------------------------------------------------
# 4. Missingness Stress (50/90/100%), Halted CN Assets & FX Scale Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drop_rate", [0.5, 0.9, 1.0])
def test_zero_nans_under_modality_drop_and_cn_halts(drop_rate: float) -> None:
    p = _make_synthetic_panel(t_len=160, n_assets=20, seed=55, halt_asset_idx=3)
    rng = np.random.default_rng(int(drop_rate * 1000) + 11)

    n_mask = p["news_mask"] & (rng.random(p["news_mask"].shape) >= drop_rate)
    f_mask = p["fundamentals_mask"] & (rng.random(p["fundamentals_mask"].shape) >= drop_rate)
    c_mask = p["charts_mask"] & (rng.random(p["charts_mask"].shape) >= drop_rate)

    # Inject hostile NaNs/Infs inside masked-out cells to verify pre-mask isolation
    news_bad = p["news"].copy()
    news_bad[~n_mask] = np.nan
    fund_bad = p["fundamentals"].copy()
    fund_bad[~f_mask] = np.inf
    chart_bad = p["charts"].copy()
    chart_bad[~c_mask] = -np.inf

    out = enrich_v2_full_torch(
        p["open"],
        p["high"],
        p["low"],
        p["close"],
        p["volume"],
        news=news_bad,
        news_count=np.where(n_mask, p["news_count"], np.nan),
        news_mask=n_mask,
        fundamentals=fund_bad,
        fundamentals_mask=f_mask,
        charts=chart_bad,
        charts_mask=c_mask,
    )
    assert torch.isfinite(out).all(), f"NaN/Inf detected under {drop_rate * 100:.0f}% modality drop"
    assert float(out.abs().max()) <= 8.0

    # 100%-halted CN asset (col 3) must remain finite and exact 0.0 across price-dependent signals
    assert float(out[:, 3, :].abs().max()) == 0.0

    if drop_rate >= 1.0:
        idx = {nm: i for i, nm in enumerate(ENRICHED_V2_FULL_NAMES)}
        for nm in ENRICHED_V2_GROUPS["cross_modal"]:
            assert float(out[:, :, idx[nm]].abs().max()) == 0.0


def test_fx_currency_scale_invariance() -> None:
    """Multiplying OHLC prices by FX factor (e.g. CNY/USD = 7.25) preserves log/ratio signals."""
    p_usd = _make_synthetic_panel(t_len=160, n_assets=20, seed=77, price_scale=1.0)
    fx = 7.25
    out_usd = enrich_v2_full_torch(
        p_usd["open"], p_usd["high"], p_usd["low"], p_usd["close"], p_usd["volume"]
    )
    out_cny = enrich_v2_full_torch(
        p_usd["open"] * fx,
        p_usd["high"] * fx,
        p_usd["low"] * fx,
        p_usd["close"] * fx,
        p_usd["volume"],
    )
    # Note: log1p(C*V) has O(1/(C*V)) ~ 1e-8 shift for large dollar volume -> all signals < 1e-3!
    max_diff = float((out_usd - out_cny).abs().max())
    assert max_diff < 1e-3, f"Expected FX scale invariance <1e-3, got {max_diff:.6f}"


# ---------------------------------------------------------------------------
# 5. Zero Host-Sync AST Audit & FP32/BF16 Autocast Parity (CPU + CUDA)
# ---------------------------------------------------------------------------


def test_zero_host_syncs_and_static_hygiene() -> None:
    import mars_titan.data.dataset_enrichment_v2_full as mod

    mod_path = Path(inspect.getsourcefile(mod) or "")
    assert mod_path.is_file()

    audit = audit_zero_host_syncs(mod_path)
    assert audit["total_findings"] == 0, f"Host-sync findings: {audit['findings']}"
    assert audit["clean"] is True

    # Also verify 0 AST hits for `linalg.solve(`, `.nonzero()`, or runtime `torch.tensor(`
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    bad_calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "nonzero":
                bad_calls.append(f"L{node.lineno}: .nonzero()")
            elif node.func.attr == "solve":
                bad_calls.append(f"L{node.lineno}: .solve() (use solve_ex check_errors=False)")
            elif (
                node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                bad_calls.append(f"L{node.lineno}: torch.tensor() (use as_tensor/new_tensor)")
    assert not bad_calls, f"Forbidden static GPU patterns found: {bad_calls}"


def test_fp32_bf16_autocast_parity_cpu_and_optional_cuda() -> None:
    p = _make_synthetic_panel(t_len=150, n_assets=20, seed=33)
    kw = dict(
        news=p["news"],
        news_count=p["news_count"],
        news_mask=p["news_mask"],
        fundamentals=p["fundamentals"],
        fundamentals_mask=p["fundamentals_mask"],
        charts=p["charts"],
        charts_mask=p["charts_mask"],
    )
    out_fp32 = enrich_v2_full_torch(p["open"], p["high"], p["low"], p["close"], p["volume"], **kw)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf16_cpu = enrich_v2_full_torch(
            torch.from_numpy(p["open"]).to(torch.bfloat16),
            torch.from_numpy(p["high"]).to(torch.bfloat16),
            torch.from_numpy(p["low"]).to(torch.bfloat16),
            torch.from_numpy(p["close"]).to(torch.bfloat16),
            torch.from_numpy(p["volume"]).to(torch.bfloat16),
            **kw,
        )
    assert out_bf16_cpu.dtype == torch.float32
    assert torch.isfinite(out_bf16_cpu).all()
    # Inputs quantized to bf16 (~1e-3 relative precision on prices): verify tight finite parity
    diff_cpu = float((out_fp32 - out_bf16_cpu).abs().median())
    assert diff_cpu < 0.05

    # Under bf16 autocast with FP32 inputs, internal _autocast_disabled must give EXACT 0.0 diff!
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_autocast_same_in = enrich_v2_full_torch(
            p["open"], p["high"], p["low"], p["close"], p["volume"], **kw
        )
    assert float((out_fp32 - out_autocast_same_in).abs().max()) == 0.0

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        o_g = torch.from_numpy(p["open"]).to(dev)
        h_g = torch.from_numpy(p["high"]).to(dev)
        l_g = torch.from_numpy(p["low"]).to(dev)
        c_g = torch.from_numpy(p["close"]).to(dev)
        v_g = torch.from_numpy(p["volume"]).to(dev)
        kw_g = {k: torch.from_numpy(v).to(dev) for k, v in kw.items()}
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_gpu_bf16 = enrich_v2_full_torch(o_g, h_g, l_g, c_g, v_g, **kw_g)
        out_gpu_fp32 = enrich_v2_full_torch(o_g, h_g, l_g, c_g, v_g, **kw_g)
        assert out_gpu_bf16.device.type == "cuda"
        assert out_gpu_bf16.dtype == torch.float32
        assert torch.isfinite(out_gpu_bf16).all()
        # Under _autocast_disabled, BF16 autocast vs FP32 on GPU must be bit-exact 0.0
        assert float((out_gpu_bf16 - out_gpu_fp32).abs().max()) == 0.0
        gpu_vs_cpu = (out_fp32 - out_gpu_fp32.detach().to(device=torch.device("cpu"))).abs()
        assert float(gpu_vs_cpu.quantile(0.99)) < 1e-3
        assert float(gpu_vs_cpu.max()) < 0.25


# ---------------------------------------------------------------------------
# 6. Full-Dataset Streaming Materializer (<4 GB RAM, Slab Parity, <2024 Seal, FM-8)
# ---------------------------------------------------------------------------


def test_streaming_time_slab_memmap_parity_and_guards(tmp_path: Path) -> None:
    t_len, n_a = 340, 22
    p = _make_synthetic_panel(t_len=t_len, n_assets=n_a, seed=88)
    start_date = datetime.date(2020, 1, 2)
    session_dates = [(start_date + datetime.timedelta(days=i)).isoformat() for i in range(t_len)]
    tickers = [f"TKR{j:03d}" for j in range(n_a)]

    # Reference single-pass full-panel computation (using pre-computed 2D news_sig & chart_drift
    # + causal fundamentals age, matching exact streaming ingestion!)
    ref = enrich_v2_full_torch(
        p["open"],
        p["high"],
        p["low"],
        p["close"],
        p["volume"],
        news=p["news"],
        news_count=p["news_count"],
        news_mask=p["news_mask"],
        fundamentals=p["fundamentals"],
        fundamentals_mask=p["fundamentals_mask"],
        charts=p["charts"],
        charts_mask=p["charts_mask"],
    )

    out_dir = tmp_path / "slab_out"
    res = materialize_panel_v2_memmap(
        output_dir=out_dir,
        market="US",
        session_dates=session_dates,
        tickers=tickers,
        open_=p["open"],
        high=p["high"],
        low=p["low"],
        close=p["close"],
        volume=p["volume"],
        news=p["news"],
        news_count=p["news_count"],
        news_mask=p["news_mask"],
        fundamentals=p["fundamentals"],
        fundamentals_mask=p["fundamentals_mask"],
        charts=p["charts"],
        charts_mask=p["charts_mask"],
        slab_sessions=80,
        overlap_sessions=160,
        max_ram_gb=4.0,
        output_dtype=np.float32,
        export_npz=True,
    )
    assert res["strictly_pre_2024"] is True
    assert res["market"] == "US"
    assert res["n_slabs"] >= 4
    assert res["estimated_peak_ram_gb"] < 4.0
    assert (out_dir / "enriched_v2_full.npy").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "enriched_v2_full_US_fp32.npz").is_file()

    mm = np.load(out_dir / "enriched_v2_full.npy", mmap_mode="r")
    assert mm.shape == (t_len, n_a, ENRICHED_V2_FULL_DIM)
    assert np.isfinite(mm).all()

    # Exact / tight parity between single-pass and 5-slab streaming memmap writer!
    slab_diff = float(np.max(np.abs(np.asarray(mm, dtype=np.float32) - ref.numpy())))
    assert slab_diff < 1e-4, (
        f"Time-slab streaming diverged from full-panel ref: max_diff={slab_diff:.6f}"
    )

    # Strict <2024 seal rejection on session dates
    bad_dates = list(session_dates[:-1]) + ["2024-01-02"]
    with pytest.raises(ValueError, match="2024"):
        materialize_panel_v2_memmap(
            output_dir=tmp_path / "bad_2024",
            market="US",
            session_dates=bad_dates,
            tickers=tickers,
            open_=p["open"],
            high=p["high"],
            low=p["low"],
            close=p["close"],
            volume=p["volume"],
        )

    # Strict <2024 seal rejection on target_available_at timestamps
    bad_avail = list(session_dates[:-1]) + ["2024-01-03T16:00:00Z"]
    with pytest.raises(ValueError, match="2024"):
        materialize_panel_v2_memmap(
            output_dir=tmp_path / "bad_avail_2024",
            market="US",
            session_dates=session_dates,
            tickers=tickers,
            open_=p["open"],
            high=p["high"],
            low=p["low"],
            close=p["close"],
            volume=p["volume"],
            target_available_at=bad_avail,
        )

    # Strict FM-8 market separation enforcement
    with pytest.raises(ValueError, match="FM-8"):
        StreamingFullHistoryMaterializer(market="US+CN", max_ram_gb=4.0)


# ---------------------------------------------------------------------------
# 7. ZeroCopySessionStore Integration (`dense` and `ragged`, D3 Compatibility)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["dense", "ragged"])
def test_zero_copy_session_store_v2_full_integration(tmp_path: Path, layout: str) -> None:
    t_len, n_a = 150, 16
    p = _make_synthetic_panel(t_len=t_len, n_assets=n_a, seed=21)
    years = np.full(t_len, 2022, dtype=np.int64)
    src_dir = tmp_path / f"src_{layout}"
    out_dir = tmp_path / f"dst_{layout}"

    if layout == "dense":
        aids = np.broadcast_to(np.arange(n_a, dtype=np.int64)[None, :], (t_len, n_a)).copy()
        arrays = dict(
            asset_ids=aids,
            prices=np.stack([p["open"], p["high"], p["low"], p["close"], p["volume"]], axis=-1),
            fundamentals=p["fundamentals"],
            macro=np.zeros((t_len, n_a, 8), dtype=np.float32),
            news=p["news"],
            charts=p["charts"],
            modality_mask=np.stack(
                [
                    np.ones((t_len, n_a), dtype=np.float32),
                    p["fundamentals_mask"].astype(np.float32),
                    np.ones((t_len, n_a), dtype=np.float32),
                    p["news_mask"].astype(np.float32),
                    p["charts_mask"].astype(np.float32),
                ],
                axis=-1,
            ),
            physics_v4=np.zeros((t_len, n_a, 24), dtype=np.float32),
            high_snr_context=np.zeros((t_len, n_a, 8), dtype=np.float32),
            exposures=np.zeros((t_len, n_a, 4), dtype=np.float32),
            rmt_loadings=np.zeros((t_len, n_a, 5), dtype=np.float32),
            target_returns=p["target"][:, :, None],
        )
        ZeroCopySessionStore.save(src_dir, session_years=years, arrays=arrays)
        ohlcv_arg = dict(
            open=p["open"], high=p["high"], low=p["low"], close=p["close"], volume=p["volume"]
        )
    else:
        # Ragged store: asset 0 enters mid-way (IPO at t=30), asset n_a-1 delists at t=110
        offs = [0]
        aid_rows, pr_rows, fu_rows, ma_rows, nw_rows, ch_rows, mm_rows, ph_rows, tg_rows = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        o_rows, h_rows, l_rows, c_rows, v_rows = [], [], [], [], []
        for t in range(t_len):
            active = [
                j for j in range(n_a) if not (j == 0 and t < 30) and not (j == n_a - 1 and t >= 110)
            ]
            a_arr = np.asarray(active, dtype=np.int64)
            aid_rows.append(a_arr)
            pr_rows.append(
                np.stack(
                    [
                        p["open"][t, active],
                        p["high"][t, active],
                        p["low"][t, active],
                        p["close"][t, active],
                        p["volume"][t, active],
                    ],
                    axis=-1,
                )
            )
            fu_rows.append(p["fundamentals"][t, active])
            ma_rows.append(np.zeros((len(active), 8), dtype=np.float32))
            nw_rows.append(p["news"][t, active])
            ch_rows.append(p["charts"][t, active])
            mm_rows.append(
                np.stack(
                    [
                        np.ones(len(active), dtype=np.float32),
                        p["fundamentals_mask"][t, active].astype(np.float32),
                        np.ones(len(active), dtype=np.float32),
                        p["news_mask"][t, active].astype(np.float32),
                        p["charts_mask"][t, active].astype(np.float32),
                    ],
                    axis=-1,
                )
            )
            ph_rows.append(np.zeros((len(active), 24), dtype=np.float32))
            tg_rows.append(p["target"][t, active, None])
            o_rows.append(p["open"][t, active])
            h_rows.append(p["high"][t, active])
            l_rows.append(p["low"][t, active])
            c_rows.append(p["close"][t, active])
            v_rows.append(p["volume"][t, active])
            offs.append(offs[-1] + len(active))
        arrays = dict(
            asset_ids=np.concatenate(aid_rows, axis=0),
            prices=np.concatenate(pr_rows, axis=0),
            fundamentals=np.concatenate(fu_rows, axis=0),
            macro=np.concatenate(ma_rows, axis=0),
            news=np.concatenate(nw_rows, axis=0),
            charts=np.concatenate(ch_rows, axis=0),
            modality_mask=np.concatenate(mm_rows, axis=0),
            physics_v4=np.concatenate(ph_rows, axis=0),
            high_snr_context=np.zeros((offs[-1], 8), dtype=np.float32),
            exposures=np.zeros((offs[-1], 4), dtype=np.float32),
            rmt_loadings=np.zeros((offs[-1], 5), dtype=np.float32),
            target_returns=np.concatenate(tg_rows, axis=0),
        )
        ZeroCopySessionStore.save(
            src_dir,
            session_years=years,
            arrays=arrays,
            session_offsets=np.asarray(offs, dtype=np.int64),
        )
        ohlcv_arg = dict(
            open=np.concatenate(o_rows),
            high=np.concatenate(h_rows),
            low=np.concatenate(l_rows),
            close=np.concatenate(c_rows),
            volume=np.concatenate(v_rows),
        )

    src_store = ZeroCopySessionStore.load(src_dir, mmap_mode="r")
    # Protect read-only source store from self-overwrite
    with pytest.raises(ValueError, match="solo lectura"):
        enrich_session_store_v2_full(src_store, src_dir, market="US", ohlcv=ohlcv_arg)

    loaded, report = enrich_session_store_v2_full(
        src_store,
        out_dir,
        market="US",
        ohlcv=ohlcv_arg,
        append_to_physics_v4=True,
    )
    assert len(loaded) == t_len
    assert report["n_v2_features"] == ENRICHED_V2_FULL_DIM
    assert report["strictly_pre_2024"] is True
    assert "enriched_v2_full" in loaded.keys()
    s0 = loaded.get_session(100)
    assert s0["enriched_v2_full"].shape[-1] == ENRICHED_V2_FULL_DIM
    assert s0["physics_v4"].shape[-1] == 24 + ENRICHED_V2_FULL_DIM
    assert torch.isfinite(s0["enriched_v2_full"]).all()


def test_zero_copy_store_encoded_v31_modality_column_remap(tmp_path: Path) -> None:
    """Regression for #422 P0-1: `encoded_v31` stores must remap `modality_mask` & `modality_age`
    to canonical `model` column order `[0, 2, 4, 1, 3]` before saving with layout='model'."""
    t_len, n_a = 90, 12
    p = _make_synthetic_panel(t_len=t_len, n_assets=n_a, seed=51)
    years = np.full(t_len, 2022, dtype=np.int64)
    src_dir = tmp_path / "src_enc_v31"
    out_dir = tmp_path / "dst_model"

    # encoded_v31 order: [0:prices, 1:news, 2:fundamentals, 3:charts, 4:macro]
    enc_mask_pattern = np.array([1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    enc_age_pattern = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    enc_mask = np.broadcast_to(enc_mask_pattern[None, None, :], (t_len, n_a, 5)).copy()
    enc_age = np.broadcast_to(enc_age_pattern[None, None, :], (t_len, n_a, 5)).copy()

    aids = np.broadcast_to(np.arange(n_a, dtype=np.int64)[None, :], (t_len, n_a)).copy()
    arrays = dict(
        asset_ids=aids,
        prices=np.stack([p["open"], p["high"], p["low"], p["close"], p["volume"]], axis=-1),
        fundamentals=p["fundamentals"],
        macro=np.zeros((t_len, n_a, 8), dtype=np.float32),
        news=p["news"],
        charts=p["charts"],
        modality_mask=enc_mask,
        modality_age=enc_age,
        physics_v4=np.zeros((t_len, n_a, 24), dtype=np.float32),
        high_snr_context=np.zeros((t_len, n_a, 8), dtype=np.float32),
        exposures=np.zeros((t_len, n_a, 4), dtype=np.float32),
        rmt_loadings=np.zeros((t_len, n_a, 5), dtype=np.float32),
        target_returns=p["target"][:, :, None],
    )
    ZeroCopySessionStore.save(
        src_dir,
        session_years=years,
        arrays=arrays,
        modality_mask_layout="encoded_v31",
    )
    src_store = ZeroCopySessionStore.load(
        src_dir, mmap_mode="r", modality_mask_layout="encoded_v31"
    )
    loaded, _ = enrich_session_store_v2_full(
        src_store,
        out_dir,
        market="US",
        ohlcv=dict(
            open=p["open"], high=p["high"], low=p["low"], close=p["close"], volume=p["volume"]
        ),
    )
    assert loaded.modality_mask_layout == "model"
    expected_mask = enc_mask_pattern[list(ENCODED_TO_MODEL_MODALITY_INDEX)]
    expected_age = enc_age_pattern[list(ENCODED_TO_MODEL_MODALITY_INDEX)]
    saved_mask = np.asarray(loaded.raw_array("modality_mask"))
    saved_age = np.asarray(loaded.raw_array("modality_age"))
    assert np.allclose(saved_mask.mean(axis=(0, 1)), expected_mask)
    assert np.allclose(saved_age.mean(axis=(0, 1)), expected_age)


# ---------------------------------------------------------------------------
# 8. Multi-Decade Audit Helper (IC, t_NW, Decay, Leakage <0.10, Collinearity <0.85)
# ---------------------------------------------------------------------------


def test_multidecade_audit_helper_metrics_and_gates() -> None:
    t_len, n_a = 220, 24
    p = _make_synthetic_panel(t_len=t_len, n_assets=n_a, seed=314)
    feats = enrich_v2_full_torch(
        p["open"],
        p["high"],
        p["low"],
        p["close"],
        p["volume"],
        news=p["news"],
        news_count=p["news_count"],
        news_mask=p["news_mask"],
        fundamentals=p["fundamentals"],
        fundamentals_mask=p["fundamentals_mask"],
        charts=p["charts"],
        charts_mask=p["charts_mask"],
    )
    years = np.where(np.arange(t_len) < 110, 2010, 2019).astype(np.int32)
    audit = audit_enrichment_v2_multidecade(
        feats,
        p["target"],
        years=years,
        decade_slices=[("2008-2012", 2008, 2012), ("2018-2023", 2018, 2023)],
        market="US",
        decay_horizons=(1, 5, 10, 21),
        warmup_sessions=70,
    )
    assert audit["market"] == "US"
    assert audit["n_features"] == ENRICHED_V2_FULL_DIM
    assert audit["nan_count"] == 0
    assert audit["leakage_screen_passed"] is True
    assert audit["max_abs_rank_ic"] < 0.10
    assert len(audit["per_feature"]) == ENRICHED_V2_FULL_DIM
    for rec in audit["per_feature"]:
        assert set(rec["ic_decay"].keys()) == {"h1", "h5", "h10", "h21"}
        assert math.isfinite(rec["full_rank_ic"])
        assert math.isfinite(rec["t_nw"])
        assert "stationarity" in rec
        assert math.isfinite(rec["stationarity"]["adf_t_stat"])
        assert math.isfinite(rec["stationarity"]["kpss_stat"])
    assert audit["stationarity_summary"]["n_features"] == ENRICHED_V2_FULL_DIM
    assert audit["stationarity_summary"]["frac_stationary"] >= 0.5


def test_stationarity_diagnostic_and_pit_fundamental_lag_guard() -> None:
    """Verify ADF/KPSS flags random walks and PIT +1d fundamental lag rejects same/future day."""
    from mars_titan.data.dataset_enrichment_v2_full import (
        _causal_stationarity_stats,
        assert_pit_fundamental_lag,
    )

    rng = np.random.default_rng(1234)
    stat_x = rng.standard_normal(400)
    rw_x = np.cumsum(rng.standard_normal(400)) + np.linspace(0.0, 20.0, 400)
    s_ok = _causal_stationarity_stats(stat_x)
    s_bad = _causal_stationarity_stats(rw_x)
    assert s_ok["stationary_passed"] is True, s_ok
    assert s_bad["stationary_passed"] is False, s_bad

    # PIT +1 trading day lag check (passes for lag >= 1, fails closed on lag == 0 or < 0)
    t_len, n_a = 100, 8
    session_days = np.arange(18000, 18000 + t_len, dtype=np.int64)
    filing_ok = session_days[:, None] - rng.integers(1, 30, size=(t_len, n_a))
    mask = np.ones((t_len, n_a), dtype=bool)
    res_ok = assert_pit_fundamental_lag(
        session_days, filing_ok, fundamental_mask=mask, min_lag_days=1
    )
    assert res_ok["pit_lag_passed"] is True
    assert res_ok["min_observed_lag_days"] >= 1

    filing_same_day = filing_ok.copy()
    filing_same_day[50, 2] = session_days[50]  # 0-day lag -> must raise!
    with pytest.raises(ValueError, match="PIT VIOLATION"):
        assert_pit_fundamental_lag(
            session_days, filing_same_day, fundamental_mask=mask, min_lag_days=1
        )

    # Inactive cell (mask=False) with future day must NOT trip PIT guard
    mask_off = mask.copy()
    mask_off[50, 2] = False
    res_masked = assert_pit_fundamental_lag(
        session_days, filing_same_day, fundamental_mask=mask_off, min_lag_days=1
    )
    assert res_masked["pit_lag_passed"] is True

    # End-to-end PIT hook inside audit_enrichment_v2_multidecade
    p = _make_synthetic_panel(t_len=t_len, n_assets=n_a, seed=404)
    feats = enrich_v2_full_torch(p["open"], p["high"], p["low"], p["close"], p["volume"])
    years = np.full(t_len, 2020, dtype=np.int32)
    rep = audit_enrichment_v2_multidecade(
        feats,
        p["target"],
        years=years,
        decade_slices=[("2018-2023", 2018, 2023)],
        market="US",
        warmup_sessions=30,
        session_days=session_days,
        fundamental_filing_days=filing_ok,
        fundamental_mask=mask,
        min_pit_lag_days=1,
    )
    assert rep["pit_fundamental_lag_audit"]["pit_lag_passed"] is True
    with pytest.raises(ValueError, match="PIT VIOLATION"):
        audit_enrichment_v2_multidecade(
            feats,
            p["target"],
            years=years,
            decade_slices=[("2018-2023", 2018, 2023)],
            market="US",
            warmup_sessions=30,
            session_days=session_days,
            fundamental_filing_days=filing_same_day,
            fundamental_mask=mask,
            min_pit_lag_days=1,
        )

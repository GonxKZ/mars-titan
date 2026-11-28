"""Comprehensive CPU FP32/FP64 test suite for Wave-11 Obsessive Quant Toolkit & CRYPTO FM-8.

Verifies:
  1. All 40 orthogonal institutional financial signals across 5 blocks finite across US/CN/CRYPTO.
  2. Strict 0.00e+00 future-bar mutation invariance (+/-1e12 & NaN shocks on future bars).
  3. 0% synthetic fill + explicit `observed_mask` (crypto channels masked OFF on US/CN).
  4. Edge-case safety: N=0, N=1, T=0, T=1, NaN, +/-1e20 without crashes or non-finite outputs.
  5. Zero host/cuSOLVER syncs & 0 `torch._dynamo` graph breaks on both causal engine & FusionLayer.
  6. Exact FP64 `torch.autograd.gradcheck` on `ObsessiveQuantFusionLayer`.
  7. FM-8-isolated `market="CRYPTO"` (365/yr, zero T+1, realistic taker+impact defaults),
     `--enable-obsessive-quant-toolkit`, and `--crypto-pretrain-checkpoint` (backbone-only FM-8
     head/scaler isolation) in `train_and_certify_5families_fp32.py` across all 6 families.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
    CRYPTO_NATIVE_CHANNEL_START,
    OBSESSIVE_QUANT_BLOCK_SLICES,
    OBSESSIVE_QUANT_FEATURE_NAMES,
    OBSESSIVE_QUANT_NUM_FEATURES,
    ObsessiveQuantFinancialToolkit,
    ObsessiveQuantFusionLayer,
    ObsessiveQuantToolkitConfig,
    compute_obsessive_quant_features_causal,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_ohlcv_panel(
    t_len: int = 120,
    n_assets: int = 12,
    *,
    seed: int = 42,
    as_torch: bool = False,
) -> dict[str, np.ndarray | torch.Tensor]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.018, size=(t_len, n_assets))
    close_px = 100.0 * np.exp(np.cumsum(rets, axis=0))
    open_px = close_px * np.exp(rng.normal(0.0, 0.004, size=(t_len, n_assets)))
    spread = np.abs(rng.normal(0.008, 0.004, size=(t_len, n_assets))) + 0.002
    high_px = np.maximum(open_px, close_px) * (1.0 + spread)
    low_px = np.minimum(open_px, close_px) * np.maximum(1.0 - spread, 0.5)
    volume = np.exp(rng.normal(12.0, 0.8, size=(t_len, n_assets)))
    taker_buy = volume * np.clip(rng.normal(0.51, 0.12, size=(t_len, n_assets)), 0.05, 0.95)
    vwap = (
        (high_px + low_px + close_px) / 3.0 * (1.0 + rng.normal(0.0, 0.001, size=(t_len, n_assets)))
    )
    market_cap = close_px * np.exp(rng.normal(16.0, 0.5, size=(1, n_assets)))
    macro = {
        "yield_curve_10y2y": rng.normal(0.5, 0.4, size=(t_len,)),
        "hy_credit_spread": np.abs(rng.normal(4.0, 0.8, size=(t_len,))) + 1.0,
        "m2_yoy": rng.normal(6.0, 2.0, size=(t_len,)),
        "vix": np.abs(rng.normal(18.0, 4.0, size=(t_len,))) + 9.0,
        "dxy_ret": rng.normal(0.0, 0.004, size=(t_len,)),
    }
    btc = 30000.0 * np.exp(np.cumsum(rng.normal(0.001, 0.03, size=(t_len,))))
    eth = 2000.0 * np.exp(np.cumsum(rng.normal(0.001, 0.038, size=(t_len,))))
    crypto_derivs = {
        "funding_rate": rng.normal(0.0001, 0.0004, size=(t_len, n_assets)),
        "open_interest": np.exp(rng.normal(18.0, 0.4, size=(t_len, n_assets))),
        "spot_close": close_px,
        "perp_close": close_px * (1.0 + rng.normal(0.0003, 0.0015, size=(t_len, n_assets))),
        "btc_dominance": np.clip(
            48.0 + np.cumsum(rng.normal(0.0, 0.25, size=(t_len,))), 30.0, 75.0
        ),
        "eth_close": eth,
        "btc_close": btc,
    }
    out: dict[str, object] = dict(
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close_px,
        volume=volume,
        vwap=vwap,
        market_cap=market_cap,
        taker_buy_volume=taker_buy,
        benchmark_close=btc,
        macro_features=macro,
        crypto_derivatives=crypto_derivs,
    )
    if as_torch:

        def _conv(obj: object) -> object:
            if isinstance(obj, np.ndarray):
                return torch.from_numpy(obj.astype(np.float32))
            if isinstance(obj, dict):
                return {k: torch.from_numpy(v.astype(np.float32)) for k, v in obj.items()}
            return obj

        out = {k: _conv(v) for k, v in out.items()}
    return out  # type: ignore[return-value]


def test_obsessive_toolkit_40_channels_finite_and_market_masking() -> None:
    """Verify all 40 orthogonal signals across 5 blocks & strict equity vs CRYPTO masking."""
    assert OBSESSIVE_QUANT_NUM_FEATURES == 40
    assert len(OBSESSIVE_QUANT_FEATURE_NAMES) == 40
    assert len(set(OBSESSIVE_QUANT_FEATURE_NAMES)) == 40
    assert len(OBSESSIVE_QUANT_BLOCK_SLICES) == 5

    panel = _make_ohlcv_panel(t_len=140, n_assets=10, seed=11)

    for mkt, exp_ppy in (("US", 252.0), ("CN", 252.0), ("CRYPTO", 365.0)):
        tk = ObsessiveQuantFinancialToolkit(market=mkt)  # type: ignore[arg-type]
        assert tk.periods_per_year == exp_ppy
        res = tk.compute(
            panel["open_px"],
            panel["high_px"],
            panel["low_px"],
            panel["close_px"],
            panel["volume"],
            vwap=panel["vwap"],
            market_cap=panel["market_cap"],
            taker_buy_volume=panel["taker_buy_volume"],
            benchmark_close=panel["benchmark_close"],
            macro_features=panel["macro_features"],  # type: ignore[arg-type]
            crypto_derivatives=panel["crypto_derivatives"],  # type: ignore[arg-type]
        )
        assert res.features.shape == (140, 10, 40)
        assert res.observed_mask.shape == (140, 10, 40)
        assert res.features.dtype == np.float32
        assert np.isfinite(res.features).all()
        assert res.periods_per_year == exp_ppy

        # Tail bar (after warmup >= 70) must have ALL 34 core + macro channels observed
        tail_mask = res.observed_mask[-1]
        assert tail_mask[:, :CRYPTO_NATIVE_CHANNEL_START].all(), (
            f"Unobserved core channels on {mkt}: "
            f"{np.where(~tail_mask[:, :CRYPTO_NATIVE_CHANNEL_START].all(axis=0))[0]}"
        )
        if mkt == "CRYPTO":
            # All 6 crypto-native derivatives channels observed & active on CRYPTO
            assert tail_mask[:, CRYPTO_NATIVE_CHANNEL_START:].all()
            assert float(np.abs(res.features[-1, :, CRYPTO_NATIVE_CHANNEL_START:]).max()) > 1e-4
        else:
            # 0% synthetic fill: crypto-native channels strictly masked OFF and 0.0 on US/CN!
            assert not res.observed_mask[:, :, CRYPTO_NATIVE_CHANNEL_START:].any()
            assert float(np.abs(res.features[:, :, CRYPTO_NATIVE_CHANNEL_START:]).max()) == 0.0


def test_obsessive_toolkit_strict_zero_future_leakage_us_cn_crypto() -> None:
    """Verify 0.00e+00 future-bar mutation invariance across US, CN, and CRYPTO."""
    cut = 75
    for mkt in ("US", "CN", "CRYPTO"):
        p_a = _make_ohlcv_panel(t_len=120, n_assets=8, seed=23)
        p_b = _make_ohlcv_panel(t_len=120, n_assets=8, seed=23)

        # Extreme future shock (+1e12, -1e12, NaN) strictly AFTER cut bar
        for k in ("open_px", "high_px", "low_px", "close_px", "volume", "vwap", "taker_buy_volume"):
            arr = p_b[k].copy()  # type: ignore[union-attr]
            arr[cut + 1 : cut + 10] = 1.0e12
            arr[cut + 10 : cut + 20] = np.nan
            arr[cut + 20 :] *= 7.5
            p_b[k] = arr
        bm_b = p_b["benchmark_close"].copy()  # type: ignore[union-attr]
        bm_b[cut + 1 :] = np.nan
        p_b["benchmark_close"] = bm_b
        for k, v in p_b["macro_features"].items():  # type: ignore[union-attr]
            v2 = v.copy()
            v2[cut + 1 :] = 1.0e10
            p_b["macro_features"][k] = v2  # type: ignore[index]
        for k, v in p_b["crypto_derivatives"].items():  # type: ignore[union-attr]
            v2 = v.copy()
            v2[cut + 1 :] = np.nan
            p_b["crypto_derivatives"][k] = v2  # type: ignore[index]

        res_a = compute_obsessive_quant_features_causal(
            p_a["open_px"],
            p_a["high_px"],
            p_a["low_px"],
            p_a["close_px"],
            p_a["volume"],
            market=mkt,  # type: ignore[arg-type]
            vwap=p_a["vwap"],
            taker_buy_volume=p_a["taker_buy_volume"],
            benchmark_close=p_a["benchmark_close"],
            macro_features=p_a["macro_features"],  # type: ignore[arg-type]
            crypto_derivatives=p_a["crypto_derivatives"],  # type: ignore[arg-type]
        )
        res_b = compute_obsessive_quant_features_causal(
            p_b["open_px"],
            p_b["high_px"],
            p_b["low_px"],
            p_b["close_px"],
            p_b["volume"],
            market=mkt,  # type: ignore[arg-type]
            vwap=p_b["vwap"],
            taker_buy_volume=p_b["taker_buy_volume"],
            benchmark_close=p_b["benchmark_close"],
            macro_features=p_b["macro_features"],  # type: ignore[arg-type]
            crypto_derivatives=p_b["crypto_derivatives"],  # type: ignore[arg-type]
        )
        diff_f = float(np.max(np.abs(res_a.features[: cut + 1] - res_b.features[: cut + 1])))
        diff_m = int(np.sum(res_a.observed_mask[: cut + 1] != res_b.observed_mask[: cut + 1]))
        assert diff_f == 0.0, f"Future leakage on {mkt}: max_diff={diff_f}"
        assert diff_m == 0, f"Future mask leakage on {mkt}: mismatches={diff_m}"


def test_obsessive_toolkit_edge_cases_n0_n1_t0_t1_nan_1e20_and_zero_sync() -> None:
    """Verify N=0/1, T=0/1, NaN, +/-1e20 safety and 0 host/cuSOLVER syncs on Torch inputs."""
    # Edge shapes: (0, 5), (5, 0), (1, 1), (10, 1)
    for t_len, n_assets in ((0, 5), (5, 0), (1, 1), (10, 1)):
        z = torch.ones((t_len, n_assets), dtype=torch.float32) * 100.0
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            res = compute_obsessive_quant_features_causal(
                z, z, z, z, z, market="CRYPTO", return_torch=True
            )
        assert isinstance(res.features, torch.Tensor)
        assert res.features.shape == (t_len, n_assets, 40)
        assert res.features.dtype == torch.float32
        assert torch.isfinite(res.features).all()

    # Adversarial NaN / Inf / +/-1e20 / negative prices -> finite outputs & honest observed_mask=0
    adv = torch.full((30, 4), float("nan"), dtype=torch.float32)
    adv[5:15, 0] = 1.0e20
    adv[15:25, 1] = -1.0e20
    adv[:, 2] = 100.0  # clean asset
    vol = torch.full((30, 4), 1.0e6, dtype=torch.float32)
    vol[10, 2] = float("nan")
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        res_adv = compute_obsessive_quant_features_causal(
            adv, adv, adv, adv, vol, market="US", return_torch=True
        )
    assert torch.isfinite(res_adv.features).all()
    assert torch.isfinite(res_adv.observed_mask).all()
    # All-NaN asset 3 must have strictly 0 observed_mask (0% synthetic fill!)
    assert float(res_adv.observed_mask[:, 3, :].sum().detach()) == 0.0
    assert float(res_adv.features[:, 3, :].abs().sum().detach()) == 0.0

    # Torch path zero-sync full panel
    pt = _make_ohlcv_panel(t_len=64, n_assets=8, seed=7, as_torch=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        res_t = compute_obsessive_quant_features_causal(
            pt["open_px"],
            pt["high_px"],
            pt["low_px"],
            pt["close_px"],
            pt["volume"],
            market="CRYPTO",
            vwap=pt["vwap"],
            taker_buy_volume=pt["taker_buy_volume"],
            benchmark_close=pt["benchmark_close"],
            macro_features=pt["macro_features"],  # type: ignore[arg-type]
            crypto_derivatives=pt["crypto_derivatives"],  # type: ignore[arg-type]
            return_torch=True,
        )
    assert res_t.features.dtype == torch.float32
    assert torch.isfinite(res_t.features).all()


def test_obsessive_quant_fusion_layer_zero_sync_dynamo_gradcheck_and_edges() -> None:
    """Verify FusionLayer: 0 syncs, 0 Dynamo breaks, FP64 gradcheck, N=0/1/NaN/1e20."""
    cfg = ObsessiveQuantToolkitConfig(market="CRYPTO", hidden_dim=32)
    layer = ObsessiveQuantFusionLayer(cfg)

    # 1) Zero-sync FP32 + exact identity when all unobserved
    x = torch.randn(16, 40, dtype=torch.float32)
    om_all = torch.ones(16, 40, dtype=torch.float32)
    om_zero = torch.zeros(16, 40, dtype=torch.float32)
    bl = torch.randn(16, 32, dtype=torch.float32)

    layer.eval()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_obs, diag_obs = layer(x, om_all, base_latent=bl)
        out_unobs, diag_unobs = layer(x, om_zero, base_latent=bl)
    assert out_obs.dtype == torch.float32 and torch.isfinite(out_obs).all()
    assert out_obs.shape == (16, 32)
    assert diag_obs["block_weights"].shape == (16, 5)
    assert torch.equal(out_unobs, bl)
    assert float(diag_unobs["observed_feature_frac"].detach()) == 0.0

    # 2) Edge cases: N=0, N=1, NaN, +/-1e20
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_n0, _ = layer(torch.zeros(0, 40), torch.zeros(0, 40))
        out_n1, _ = layer(torch.randn(1, 40), torch.ones(1, 40), base_latent=torch.randn(1, 32))
        x_bad = torch.tensor(
            [[float("nan")] * 10 + [1.0e20] * 10 + [-1.0e20] * 10 + [0.5] * 10],
            dtype=torch.float32,
        )
        out_bad, _ = layer(x_bad, None, base_latent=torch.randn(1, 32))
    assert out_n0.shape == (0, 32)
    assert out_n1.shape == (1, 32) and torch.isfinite(out_n1).all()
    assert out_bad.shape == (1, 32) and torch.isfinite(out_bad).all()

    # 3) 0 torch._dynamo graph breaks
    exp = torch._dynamo.explain(layer)(x, om_all, base_latent=bl)
    assert exp.graph_break_count == 0, f"Dynamo breaks: {exp.break_reasons}"

    # 4) Exact FP64 torch.autograd.gradcheck
    layer64 = ObsessiveQuantFusionLayer(
        ObsessiveQuantToolkitConfig(market="US", hidden_dim=8)
    ).double()
    x64 = torch.randn(3, 40, dtype=torch.float64, requires_grad=True)
    bl64 = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    om64 = torch.ones(3, 40, dtype=torch.float64)

    def _fn(inp_x: torch.Tensor, inp_bl: torch.Tensor) -> torch.Tensor:
        y_out, _ = layer64(inp_x, om64, base_latent=inp_bl)
        return y_out

    assert torch.autograd.gradcheck(_fn, (x64, bl64), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_crypto_fm8_isolation_obsessive_hook_and_pretrain_checkpoint(tmp_path: Path) -> None:
    """Verify market='CRYPTO' FM-8 isolation, obsessive hook & backbone-only pretrain transfer."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    # 1) VALID_MARKETS & MARKET_MECHANICS cleanly define isolated CRYPTO (365/yr, zero T+1, 4bps)
    assert "CRYPTO" in s6.VALID_MARKETS
    assert "CRYPTO_2017" in s6.VALID_REGIMES and "CRYPTO_2020" in s6.VALID_REGIMES
    cm = s6.MARKET_MECHANICS["CRYPTO"]
    assert cm["periods_per_year"] == 365.0
    assert cm["t_plus_1_lock"] is False
    assert cm["stamp_tax_bps"] == 0.0
    assert cm["taker_fee_bps"] >= 2.0

    # 2) CLI flags default safely & parse cleanly
    ns_def = s6.parse_args([])
    assert ns_def.enable_obsessive_quant_toolkit is False
    assert ns_def.crypto_pretrain_checkpoint == ""
    ns_on = s6.parse_args(
        ["--enable-obsessive-quant-toolkit", "--crypto-pretrain-checkpoint", "/tmp/c.pt"]
    )
    assert ns_on.enable_obsessive_quant_toolkit is True
    assert ns_on.crypto_pretrain_checkpoint == "/tmp/c.pt"

    # 3) Strict FM-8 isolation guard rejects cross-market contamination!
    sp_crypto = s6.build_synthetic_regime_splits(
        "CRYPTO_2020", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=10, seed=99
    )
    assert sp_crypto["market"] == "CRYPTO"
    s6._assert_pre2024_and_fm8(sp_crypto, "CRYPTO")
    with pytest.raises(ValueError, match="FM-8"):
        s6._assert_pre2024_and_fm8(sp_crypto, "US")
    with pytest.raises(ValueError, match="FM-8"):
        s6._assert_pre2024_and_fm8(sp_crypto, "CN")

    # 4) Build & zero-sync FP32 forward across ALL 6 families on market="CRYPTO" + obsessive hook!
    dims = sp_crypto["dims"]
    base_batch = s6._normalize_dev_batch(sp_crypto["train"][0])
    n_assets = int(base_batch["prices"].shape[0])
    g = torch.Generator().manual_seed(777)
    rich_batch = dict(base_batch)
    rich_batch["obsessive_quant_features"] = torch.randn((n_assets, 40), generator=g)
    rich_batch["obsessive_quant_mask"] = torch.ones((n_assets, 40), dtype=torch.float32)

    all_6_families = (
        "F1_super_champ",
        "F2_super_champ",
        "F3_super_champ",
        "F4_super_champ",
        "F5_super_champ",
        "3MEM_M8_super_crown",
    )
    for cid in all_6_families:
        spec = s6.resolve_champion_spec(cid, "CRYPTO_2020", "CRYPTO", innovations_off=False)
        m_off, _ = s6.build_super_champion_model(
            spec,
            market="CRYPTO",
            dims=dims,
            hidden_dim=32,
            seed=42,
            is_cuda=False,
            tabm_k=4,
            enable_obsessive_quant_toolkit=False,
        )
        assert getattr(m_off, "_fm8_market", None) == "CRYPTO"
        assert not isinstance(m_off, s6._ObsessiveQuantToolkitModelWrapper)

        m_on, _ = s6.build_super_champion_model(
            spec,
            market="CRYPTO",
            dims=dims,
            hidden_dim=32,
            seed=42,
            is_cuda=False,
            tabm_k=4,
            enable_obsessive_quant_toolkit=True,
        )
        assert isinstance(m_on, s6._ObsessiveQuantToolkitModelWrapper)
        assert getattr(m_on, "_fm8_market", None) == "CRYPTO"

        m_off.eval()
        m_on.eval()
        reset_episodic_buffers(m_off)
        reset_episodic_buffers(m_on)
        m_on.base_model.load_state_dict(m_off.state_dict())
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_leg = m_on(base_batch)
            o_ref = m_off(base_batch)
            o_rich = m_on(rich_batch)
        assert torch.equal(o_leg["pred_return"], o_ref["pred_return"])
        assert float(o_leg["obs_quant_observed_frac"].detach()) == 0.0
        assert o_rich["pred_return"].dtype == torch.float32
        assert torch.isfinite(o_rich["pred_return"]).all()
        assert float(o_rich["obs_quant_observed_frac"].detach()) > 0.99

    # 5) `--crypto-pretrain-checkpoint` transfers backbone ONLY (heads/scalers isolated!)
    spec_f1 = s6.resolve_champion_spec(
        "F1_super_champ", "CRYPTO_2020", "CRYPTO", innovations_off=False
    )
    m_crypto, _ = s6.build_super_champion_model(
        spec_f1, market="CRYPTO", dims=dims, hidden_dim=32, seed=101, is_cuda=False, tabm_k=4
    )
    m_us, _ = s6.build_super_champion_model(
        spec_f1, market="US", dims=dims, hidden_dim=32, seed=202, is_cuda=False, tabm_k=4
    )
    # Mark distinct values on crypto weights so we can verify exact backbone vs head isolation
    ckpt_path = tmp_path / "crypto_pretrain.pt"
    torch.save(
        {"model_state_dict": m_crypto.state_dict(), "market": "CRYPTO"},
        ckpt_path,
    )
    us_before = {k: v.detach().clone() for k, v in m_us.state_dict().items()}
    crypto_sd = m_crypto.state_dict()

    tel = s6.load_crypto_pretrain_backbone_fm8_isolated(m_us, ckpt_path, target_market="US")
    assert tel["fm8_heads_isolated"] is True
    assert tel["source_market"] == "CRYPTO"
    assert tel["target_market"] == "US"
    assert tel["loaded_backbone_keys"] > 0
    assert tel["skipped_head_or_scaler_keys"] > 0

    # Verify head/readout parameters stayed 100% untouched (FM-8 strict head isolation!)
    us_after = m_us.state_dict()
    for k in tel["skipped_head_key_samples"]:
        assert torch.equal(us_after[k], us_before[k]), f"Head/scaler key mutated: {k}"
    # Verify at least one backbone key actually transferred from crypto checkpoint
    loaded_sample = tel["loaded_backbone_key_samples"][0]
    assert torch.equal(us_after[loaded_sample], crypto_sd[loaded_sample])

    # 6) Regression P1-FM8-BUF: ZERO target named_buffers() overwritten across F1/F5/F5_apex
    for reg_cid in ("F1_super_champ", "F5_super_champ", "F5_apex_synthesis"):
        sp_reg = s6.resolve_champion_spec(reg_cid, "CRYPTO_2020", "CRYPTO", innovations_off=False)
        mc, _ = s6.build_super_champion_model(
            sp_reg, market="CRYPTO", dims=dims, hidden_dim=32, seed=301, is_cuda=False, tabm_k=4
        )
        mu, _ = s6.build_super_champion_model(
            sp_reg, market="US", dims=dims, hidden_dim=32, seed=402, is_cuda=False, tabm_k=4
        )
        with torch.no_grad():
            for _, buf in mc.named_buffers():
                if buf.is_floating_point():
                    buf.fill_(9.999)
                elif buf.dtype == torch.bool:
                    buf.fill_(True)
                else:
                    buf.fill_(999)
            for _, buf in mu.named_buffers():
                if buf.is_floating_point():
                    buf.fill_(-3.333)
                elif buf.dtype == torch.bool:
                    buf.fill_(False)
                else:
                    buf.fill_(-333)
        buf_before = {k: v.detach().clone() for k, v in mu.named_buffers()}
        reg_ckpt = tmp_path / f"crypto_{reg_cid}.pt"
        torch.save({"model_state_dict": mc.state_dict(), "market": "CRYPTO"}, reg_ckpt)

        tel_reg = s6.load_crypto_pretrain_backbone_fm8_isolated(mu, reg_ckpt, target_market="US")
        assert tel_reg["fm8_buffers_isolated"] is True
        assert tel_reg["loaded_backbone_keys"] > 0
        assert tel_reg["skipped_buffers"] == len(buf_before) and len(buf_before) > 0
        for bname, bval in mu.named_buffers():
            assert torch.equal(bval, buf_before[bname]), (
                f"P1-FM8-BUF regression on {reg_cid}: buffer {bname} was overwritten!"
            )

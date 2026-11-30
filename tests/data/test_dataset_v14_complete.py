"""Core unit, causality, parity & backward-compatibility tests for Dataset V14 Complete."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.data.csr_block_v14 import (
    CSR_BLOCK_SCHEMA_VERSION,
    pack_mask_bits,
    unpack_mask_bits,
    write_csr_feature_block,
)
from mars_titan.data.dataset_v13 import (
    BLOCK_ORDER,
    VERIFIED_MARKER,
    BlockAugmenter,
    FeatureBlock,
    available_blocks,
    build_block_transforms,
    iter_continuous_century_sessions,
)
from mars_titan.data.noise_purity_features_sota import (
    NOISE_PURITY_NAMES_V14_US,
    NoisePurityStreamingState,
    compute_noise_purity_features_torch,
)
from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
from scripts.fit_block_scalers_v13 import fit_block_scaler


def _make_dense_grid(root: Path, market: str, epochs: np.ndarray, tickers: list[str]) -> None:
    gdir = root / "grid" / market
    gdir.mkdir(parents=True, exist_ok=True)
    np.save(gdir / "session_epochs.npy", epochs.astype(np.int64))
    (gdir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")


def test_session_store_broadcast_dedup_bit_exact_and_smaller(tmp_path: Path) -> None:
    """Broadcast-dedup stores reconstruct every bit (-0.0, NaN, bool, float32) identically."""
    rng = np.random.default_rng(7)
    sessions = []
    for t in range(12):
        n_a = 40 + (t % 5)
        phys = np.zeros((n_a, 32), dtype=np.float32)
        phys[:, 0:4] = rng.standard_normal((n_a, 4)).astype(np.float32)
        # Session-constant broadcast columns (including special float bit patterns)
        phys[:, 10:26] = np.float32(t * 0.25 + 1.5)
        phys[:, 26] = np.float32(-0.0)
        phys[:, 27] = np.float32("nan")
        sess = {
            "day_int": torch.tensor(18_000 + t, dtype=torch.int64),
            "asset_ids": torch.arange(n_a, dtype=torch.int64),
            "physics_v4": torch.from_numpy(phys),
            "target_valid_mask": torch.tensor([(k % 3) != 0 for k in range(n_a)], dtype=torch.bool),
            "is_investable_liq": torch.ones((n_a,), dtype=torch.bool),
            "tag": f"s-{t}",
        }
        sessions.append(sess)

    d_v13 = tmp_path / "v13"
    d_v14 = tmp_path / "v14"
    w13 = SessionStoreWriter(d_v13, chunk_rows=200, dedup_broadcast=False)
    w14 = SessionStoreWriter(d_v14, chunk_rows=200, dedup_broadcast=True)
    for s in sessions:
        w13.append(s)
        w14.append(s)
    m13 = w13.close()
    m14 = w14.close()

    st13 = SessionStore(d_v13)
    st14 = SessionStore(d_v14)
    assert st13.verify_files() > 0
    assert st14.verify_files() > 0
    assert len(st14) == len(sessions)

    # Confirm broadcast_cols metadata + physical disk reduction on chunk_00000/physics_v4.npy
    km = m14["chunks"][0]["keys"]["physics_v4"]
    assert "broadcast_cols" in km and len(km["broadcast_cols"]) == 18
    assert "asset_cols" in km and km["asset_cols"] == [0, 1, 2, 3]
    sz13 = (d_v13 / "chunk_00000" / "physics_v4.npy").stat().st_size
    sz14 = (d_v14 / "chunk_00000" / "physics_v4.npy").stat().st_size + (
        d_v14 / "chunk_00000" / "physics_v4__bcast.npy"
    ).stat().st_size
    assert sz14 < sz13 * 0.5
    assert "broadcast_cols" not in m13["chunks"][0]["keys"]["physics_v4"]

    # Bit-for-bit equality (including -0.0 and NaN)
    for i in range(len(sessions)):
        s13 = st13.get(i)
        s14 = st14.get(i)
        assert set(s13) == set(s14)
        for k in s13:
            if isinstance(s13[k], torch.Tensor):
                b13 = np.ascontiguousarray(s13[k].numpy()).reshape(-1).view(np.uint8)
                b14 = np.ascontiguousarray(s14[k].numpy()).reshape(-1).view(np.uint8)
                assert np.array_equal(b13, b14), f"bit mismatch on session {i} key {k}"
            else:
                assert s13[k] == s14[k]


def test_csr_block_roundtrip_bitpack_subset_scaler_and_pickle(tmp_path: Path) -> None:
    """v14_csr_block_1 supports bit-packed masks, tickers_subset, train-only scaler, and pickle."""
    rng = np.random.default_rng(123)
    epochs = np.arange(18_500, 18_530, dtype=np.int64)
    tickers = [f"T{i:03d}" for i in range(25)]
    sub_tickers = [tickers[i] for i in (2, 5, 7, 11, 14, 19, 23)]  # 7-asset subset
    _make_dense_grid(tmp_path, "US", epochs, tickers)

    # Build a sparse CSR block over sub_tickers with 10 features (bit-packed into 2 bytes/row)
    feat_names = [f"ta_ch_{j}" for j in range(10)]
    indptr = [0]
    aids_l: list[np.ndarray] = []
    feats_l: list[np.ndarray] = []
    masks_l: list[np.ndarray] = []
    dense_ref = np.zeros((len(epochs), len(tickers), 10), dtype=np.float32)
    mask_ref = np.zeros((len(epochs), len(tickers), 10), dtype=np.uint8)
    sub_to_panel = [tickers.index(tk) for tk in sub_tickers]

    for t in range(len(epochs)):
        active_sub = np.array(
            [k for k in range(len(sub_tickers)) if (t + k) % 2 == 0], dtype=np.int32
        )
        aids_l.append(active_sub)
        f_t = rng.standard_normal((len(active_sub), 10)).astype(np.float32)
        m_t = (rng.random((len(active_sub), 10)) > 0.25).astype(np.uint8)
        m_t[:, 0] = 1
        f_t = np.where(m_t > 0, f_t, np.float32(0.0)).astype(np.float32)
        feats_l.append(f_t)
        masks_l.append(m_t)
        indptr.append(indptr[-1] + len(active_sub))
        for r_i, sub_i in enumerate(active_sub.tolist()):
            pid = sub_to_panel[sub_i]
            dense_ref[t, pid] = f_t[r_i]
            mask_ref[t, pid] = m_t[r_i]

    bdir = tmp_path / "blocks" / "US" / "ta_stat_factor_v14"
    man = write_csr_feature_block(
        bdir,
        indptr=np.asarray(indptr, dtype=np.int64),
        asset_ids=np.concatenate(aids_l),
        features=np.concatenate(feats_l, axis=0),
        mask=np.concatenate(masks_l, axis=0),
        feature_names=feat_names,
        session_epochs=epochs,
        n_assets=len(sub_tickers),
        bitpack_mask=True,
        tickers_subset=sub_tickers,
    )
    assert man["schema_version"] == CSR_BLOCK_SCHEMA_VERSION
    assert man["bitpack_mask"] is True
    assert man["dead_columns"] == []
    assert man["constant_columns"] == []
    assert (bdir / "mask.npy").stat().st_size < (len(np.concatenate(aids_l)) * 10)
    (bdir / VERIFIED_MARKER).write_text("{}", encoding="utf-8")

    # Verify bit-pack roundtrip utility directly
    raw_m = np.concatenate(masks_l, axis=0)
    assert np.array_equal(unpack_mask_bits(pack_mask_bits(raw_m), 10), raw_m)

    # Verify FeatureBlock read, unsorted/historical asset_ids, and pickle round-trip
    blk = FeatureBlock(bdir, grid_epochs=epochs, n_assets=len(tickers), grid_tickers=tickers)
    assert blk.is_csr and blk.bitpack_mask and blk.verify_files() == 6
    blk_unp = pickle.loads(pickle.dumps(blk))
    query_ids = np.array([23, 0, 7, 10_005, 2, 14, 19], dtype=np.int64)
    for t in (0, 5, 17, 29):
        f_got, m_got = blk_unp.rows(int(epochs[t]), query_ids)
        for q_i, pid in enumerate(query_ids.tolist()):
            if pid < len(tickers):
                assert np.array_equal(f_got[q_i], dense_ref[t, pid])
                assert np.array_equal(m_got[q_i], mask_ref[t, pid].astype(np.float32))
            else:
                assert float(np.abs(f_got[q_i]).max()) == 0.0
                assert float(np.abs(m_got[q_i]).max()) == 0.0

    # Fit train-only scaler cleanly on CSR block & join via BlockAugmenter
    sc = fit_block_scaler(blk, epochs, fit_before_day=int(epochs[20]), min_observed=10)
    (bdir / "scaler_train.json").write_text(json.dumps(sc), encoding="utf-8")
    assert "ta_stat_factor_v14" in available_blocks(tmp_path, "US")
    assert "ta_stat_factor_v14" in BLOCK_ORDER

    aug_list = build_block_transforms("US", tmp_path, blocks=["ta_stat_factor_v14"])
    assert len(aug_list) == 1 and isinstance(aug_list[0], BlockAugmenter)
    sess = {
        "day_int": torch.tensor(int(epochs[12]), dtype=torch.int64),
        "asset_ids": torch.from_numpy(query_ids),
        "physics_v4": torch.zeros((len(query_ids), 4), dtype=torch.float32),
    }
    out = aug_list[0](sess)
    assert out["physics_v4"].shape == (len(query_ids), 4 + 20)
    assert torch.isfinite(out["physics_v4"]).all()


def test_csr_block_refuses_dead_column_and_post2024_seal(tmp_path: Path) -> None:
    """CSR writer fails closed on dead/constant columns, masked nonzeros, and >= 2024 epochs."""
    epochs = np.array([19_700, 19_701], dtype=np.int64)
    indptr = np.array([0, 2, 4], dtype=np.int64)
    aids = np.array([0, 1, 0, 1], dtype=np.int32)
    feats = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]], dtype=np.float32)
    mask = np.array([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="zero-dead-column"):
        write_csr_feature_block(
            tmp_path / "dead",
            indptr=indptr,
            asset_ids=aids,
            features=feats,
            mask=mask,
            feature_names=["live", "dead"],
            session_epochs=epochs,
            n_assets=2,
        )
    with pytest.raises((ValueError, RuntimeError), match="seal|2024|PRE_2024|19723"):
        write_csr_feature_block(
            tmp_path / "post2024",
            indptr=indptr,
            asset_ids=aids,
            features=np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]], dtype=np.float32),
            mask=np.ones((4, 2), dtype=np.uint8),
            feature_names=["a", "b"],
            session_epochs=np.array([19_722, 19_723], dtype=np.int64),
            n_assets=2,
        )


def test_iter_continuous_century_keep_unlabeled_traded() -> None:
    """keep_unlabeled_traded=True preserves traded rows with NaN y while masking target_valid."""
    n_a = 24
    x = np.ones((n_a, 12), dtype=np.float32) * 0.2
    y = np.full((n_a,), 0.01, dtype=np.float32)
    y[0:5] = np.nan  # 5 traded stocks halted/delisted next day
    payload = {
        "market": "US",
        "sessions": [
            {
                "date": "1999-12-30",
                "day_int": 10_955,
                "x": x,
                "y": y,
                "assets": [f"S{i}" for i in range(n_a)],
            }
        ],
    }
    dims = {
        "prices_dim": 7,
        "fundamentals_dim": 4,
        "macro_dim": 4,
        "news_dim": 2,
        "charts_dim": 2,
        "physics_dim": 12,
        "context_dim": 8,
        "exposures_dim": 7,
        "rmt_dim": 2,
    }
    first_modern = {
        "day_int": torch.tensor(10_959, dtype=torch.int64),
        "modality_mask": torch.zeros((4, 5), dtype=torch.bool),
        "target_valid_mask": torch.ones((4,), dtype=torch.bool),
        "is_investable_liq": torch.ones((4,), dtype=torch.bool),
    }

    # Default v13 mode drops the 5 unlabeled rows
    s_v13 = list(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=dims,
            modern_tickers=["S0", "S1"],
            first_modern_session=first_modern,
            daily_v9_dims=None,
            daily_v9_regime_names=None,
            keep_unlabeled_traded=False,
        )
    )
    assert len(s_v13) == 1 and s_v13[0]["asset_ids"].shape[0] == 19

    # V14 causal mode retains ALL 24 traded rows and sets target_valid_mask & horizon_mask[:,0]
    s_v14 = list(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=dims,
            modern_tickers=["S0", "S1"],
            first_modern_session=first_modern,
            daily_v9_dims=None,
            daily_v9_regime_names=None,
            keep_unlabeled_traded=True,
        )
    )
    assert len(s_v14) == 1 and s_v14[0]["asset_ids"].shape[0] == 24
    tv = s_v14[0]["target_valid_mask"].numpy()
    hm = s_v14[0]["horizon_mask"][:, 0].numpy()
    assert int(tv.sum()) == 19 and not bool(tv[:5].any()) and bool(tv[5:].all())
    assert np.array_equal(hm, tv.astype(np.float32))
    assert float(s_v14[0]["target_returns"][:5, 0].abs().max()) == 0.0
    assert "is_investable_liq" in s_v14[0]


def test_us_luld_gap_shock_noise_causal_nonzero_and_streaming_exact() -> None:
    """US v14 col 7 is strictly causal (0.0 future-mutation diff), live, and streaming-exact."""
    rng = np.random.default_rng(42)
    t_len, n_a = 160, 12
    rets = rng.normal(0.0, 0.03, size=(t_len, n_a))
    # Inject realistic US LULD / earnings-gap shocks across multiple stocks
    rets[40, 0] = 0.18
    rets[70, 3] = -0.16
    rets[110, 7] = 0.22
    close = 50.0 * np.exp(np.cumsum(rets, axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.015, size=(t_len, n_a)))
    open_[55, 2] = close[54, 2] * 1.12  # overnight gap shock
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.01, size=(t_len, n_a))))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.01, size=(t_len, n_a))))
    vol = rng.uniform(1e5, 5e6, size=(t_len, n_a))

    assert NOISE_PURITY_NAMES_V14_US[7] == "np_us_luld_gap_shock_noise_21d"

    # Legacy v13 default keeps US col 7 == 0.0
    f_v13 = compute_noise_purity_features_torch(open_, high, low, close, vol, market="US")
    assert float(f_v13[:, :, 7].abs().max()) == 0.0

    # V14 mode activates US col 7 with zero NaN/Inf
    f_v14 = compute_noise_purity_features_torch(
        open_, high, low, close, vol, market="US", us_luld_gap_noise=True
    )
    assert torch.isfinite(f_v14).all()
    assert float(f_v14[:, :, 7].std()) > 1e-4

    # Strict causality: mutate everything after t_cut=100 arbitrarily -> exact 0.0 diff <= t_cut
    t_cut = 100
    c_mut, o_mut, h_mut, l_mut, v_mut = (x.copy() for x in (close, open_, high, low, vol))
    c_mut[t_cut + 1 :] *= 3.5
    o_mut[t_cut + 1 :] *= 0.4
    h_mut[t_cut + 1 :] *= 4.0
    l_mut[t_cut + 1 :] *= 0.2
    v_mut[t_cut + 1 :] *= 10.0
    f_mut = compute_noise_purity_features_torch(
        o_mut, h_mut, l_mut, c_mut, v_mut, market="US", us_luld_gap_noise=True
    )
    assert float((f_v14[: t_cut + 1] - f_mut[: t_cut + 1]).abs().max()) == 0.0

    # Streaming exact parity
    st = NoisePurityStreamingState(market="US", n_assets=n_a, us_luld_gap_noise=True)
    part1 = st.step_batch(open_[:80], high[:80], low[:80], close[:80], vol[:80])
    part2 = st.step_batch(open_[80:], high[80:], low[80:], close[80:], vol[80:])
    f_stream = torch.cat([part1, part2], dim=0)
    assert float((f_v14 - f_stream).abs().max()) == 0.0


def test_us_delisted_parity_all_three_trap3_guards_and_causality() -> None:
    """TRAP #3 guards: test-ticker strip, causal ±4d split snap, quarantine & parity gate."""
    from mars_titan.data.us_delisted_parity_v14 import (
        adjust_dolt_ohlcv_causal,
        is_valid_us_common_symbol,
        verify_return_parity_gate,
    )

    # Guard 1: strip exchange test tickers & non-common derivatives
    for bad in ("ZVZZT", "ZXZZT", "NTEST", "TEST1", "AAPL.WS", "FOO-WT", "SPACU"):
        assert not is_valid_us_common_symbol(bad)
    for good in ("AAPL", "MSFT", "BRK.B", "SPY", "A"):
        assert is_valid_us_common_symbol(good)

    # Guard 2 (P0-5): strictly backward-causal split snapping (NEVER peeks s_idx > t!).
    # Split ex_date is recorded at idx=40; actual raw-price halving lands on idx=42 (+2d later).
    rng = np.random.default_rng(99)
    t_len = 120
    epochs = np.arange(18_000, 18_000 + t_len, dtype=np.int64)
    true_rets = rng.normal(0.0005, 0.015, size=t_len)
    true_close = 100.0 * np.exp(np.cumsum(true_rets))
    raw_close = true_close.copy()
    raw_close[42:] /= 2.0  # actual 2:1 split hits raw price on idx=42
    # Inject a cash dividend on day 70 (raw close drops by $1.50 relative to total return)
    div_amt = 1.50
    raw_close[70:] *= 1.0 - div_amt / (raw_close[69] + div_amt)
    # Guard 3: inject an unrecorded 1:10 reverse split jump on day 95!
    raw_close[95:] *= 10.0

    raw_open = raw_close * (1.0 + rng.normal(0.0, 0.002, size=t_len))
    raw_high = np.maximum(raw_open, raw_close) * 1.01
    raw_low = np.minimum(raw_open, raw_close) * 0.99
    raw_vol = np.full(t_len, 500_000.0, dtype=np.float64)
    raw_vol[42:] *= 2.0

    res = adjust_dolt_ohlcv_causal(
        epochs,
        raw_open,
        raw_high,
        raw_low,
        raw_close,
        raw_vol,
        splits=[(int(epochs[40]), 2.0)],  # recorded 2d earlier; causally snaps forward at t=42!
        dividends=[(int(epochs[70]), div_amt)],
    )
    assert int(res["snapped_splits"]) == 1
    assert bool(res["quarantine_mask"][94])  # unrecorded 10x reverse split quarantined!
    assert not bool(res["quarantine_mask"][41])  # causally snapped 2:1 split cleanly healed!

    # Return parity gate on clean segment [1..93] vs true_close
    c_adj = res["close_adj"].astype(np.float64)
    src_r = c_adj[1:94] / c_adj[:93] - 1.0
    ref_r = true_close[1:94] / true_close[:93] - 1.0
    gate = verify_return_parity_gate(src_r, ref_r, min_corr=0.995, min_overlap=50)
    assert gate["corr"] > 0.999

    with pytest.raises(ValueError, match="parity gate FAILED"):
        verify_return_parity_gate(src_r, -ref_r, min_corr=0.995, min_overlap=50)

    # P0-5 adversarial forward-peek immunity:
    # Real -36% natural crash at t=4 (100 -> 64) followed by a 2.0x split at t=5 (64 -> 32).
    # At t=4, close_adj[4] MUST stay 64.0 with EXACT 0.0 diff whether the t=5 split exists or not!
    ep_adv = np.arange(19_000, 19_008, dtype=np.int64)
    c_adv = np.array([100.0, 100.0, 100.0, 100.0, 64.0, 32.0, 32.0, 32.0], dtype=np.float64)
    v_adv = np.full(8, 100_000.0, dtype=np.float64)
    res_no_sp = adjust_dolt_ohlcv_causal(
        ep_adv, c_adv, c_adv, c_adv, c_adv, v_adv, splits=[], dividends=[]
    )
    res_fut_sp = adjust_dolt_ohlcv_causal(
        ep_adv,
        c_adv,
        c_adv,
        c_adv,
        c_adv,
        v_adv,
        splits=[(int(ep_adv[5]), 2.0)],
        dividends=[],
    )
    assert float(np.max(np.abs(res_no_sp["close_adj"][:5] - res_fut_sp["close_adj"][:5]))) == 0.0
    assert abs(float(res_fut_sp["close_adj"][4]) - 64.0) < 1e-6
    assert abs(float(res_fut_sp["close_adj"][5]) - 64.0) < 1e-6  # 2x split applied causally at t=5

    # Strict causality: mutate ALL raw prices/vols & future splits/dividends after t_cut=60
    t_cut = 60
    rc_m, ro_m, rh_m, rl_m, rv_m = (
        x.copy() for x in (raw_close, raw_open, raw_high, raw_low, raw_vol)
    )
    rc_m[t_cut + 1 :] *= 7.0
    ro_m[t_cut + 1 :] *= 7.0
    rh_m[t_cut + 1 :] *= 7.0
    rl_m[t_cut + 1 :] *= 7.0
    rv_m[t_cut + 1 :] *= 0.1
    res_m = adjust_dolt_ohlcv_causal(
        epochs,
        ro_m,
        rh_m,
        rl_m,
        rc_m,
        rv_m,
        splits=[(int(epochs[40]), 2.0), (int(epochs[61]), 3.0)],
        dividends=[(int(epochs[70]), div_amt * 5.0)],
    )
    assert (
        float(np.nanmax(np.abs(res["close_adj"][: t_cut + 1] - res_m["close_adj"][: t_cut + 1])))
        == 0.0
    )
    assert (
        float(np.nanmax(np.abs(res["vol_adj"][: t_cut + 1] - res_m["vol_adj"][: t_cut + 1]))) == 0.0
    )


def test_causal_residual_targets_matches_reference_and_microcap_flags() -> None:
    """Vectorized OLS targets match reference; microcap flags are unfloored & strictly causal."""
    import pandas as pd

    from mars_titan.data.residual_arrays import residual_targets_array
    from mars_titan.data.temporal import MarketClock
    from mars_titan.data.us_delisted_parity_v14 import (
        compute_causal_microcap_flags,
        compute_causal_residual_targets_v14,
    )

    rng = np.random.default_rng(17)
    clock = MarketClock("US", "2022-01-03", "2022-09-01")
    date_strs = [d.isoformat() for d in clock.days]
    t_len = len(date_strs)
    mkt_o = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=t_len)))
    mkt_c = mkt_o * (1.0 + rng.normal(0.0002, 0.01, size=t_len))
    stk_o = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=t_len)))
    stk_c = stk_o * (1.0 + 1.2 * (mkt_c / mkt_o - 1.0) + rng.normal(0.0, 0.012, size=t_len))

    def _df(o: np.ndarray, c: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "session": date_strs,
                "open": o,
                "close": c,
                "available_at": [pd.Timestamp(f"{d} 20:00:00+00:00") for d in date_strs],
            }
        )

    ref_df = residual_targets_array(
        _df(stk_o, stk_c),
        _df(mkt_o, mkt_c),
        clock,
        cutoff=date_strs[-1],
        history=120,
        minimum=60,
    )
    vec = compute_causal_residual_targets_v14(
        stk_o[:, None],
        stk_c[:, None],
        market_open_close_ret=(mkt_c / mkt_o - 1.0),
        history=120,
        minimum=60,
    )
    ref_t = ref_df["target"].to_numpy(dtype=np.float64)
    got_t = vec["target_y"][:, 0].astype(np.float64)
    fin = np.isfinite(ref_t)
    assert np.array_equal(fin, np.isfinite(got_t))
    assert int(fin.sum()) > 80
    assert float(np.max(np.abs(ref_t[fin] - got_t[fin]))) < 1e-5
    assert not np.isfinite(got_t[-1])  # final session has no next-day target

    # Microcap quality flags: $0.001 x vol=9 must NOT be floored to $50k and is strictly causal
    p_raw = np.full((40, 3), 25.0, dtype=np.float32)
    v_raw = np.full((40, 3), 100_000.0, dtype=np.float32)
    p_raw[:, 2] = 0.001
    v_raw[:, 2] = 9.0
    flags = compute_causal_microcap_flags(p_raw, v_raw, p_raw, market="US")
    assert float(flags["adv_usd_true"][25, 2]) < 1.0  # unfloored real $0.009!
    assert bool(flags["is_investable_liq"][25, 0]) and not bool(flags["is_investable_liq"][25, 2])
    assert bool(flags["is_microcap_spike_flag"][25, 2])

    p_mut = p_raw.copy()
    p_mut[26:] = 0.05
    flags_m = compute_causal_microcap_flags(p_mut, v_raw, p_mut, market="US")
    for k in flags:
        assert np.array_equal(flags[k][:26], flags_m[k][:26]), f"causality leak in {k}"


def test_v14_panel_and_store_causal_mask_zero_dead_and_npz_roundtrip(tmp_path: Path) -> None:
    """End-to-end V14 CN+US panel -> broadcast-dedup SessionStore -> causal mask & canonical NPZ."""
    import pandas as pd

    from scripts.build_modern_panel_v14 import build_modern_panel_v14_from_arrays
    from scripts.build_session_store_v14 import build_market_stores_v14
    from scripts.train_and_certify_5families_fp32 import save_canonical_20key_npz

    rng = np.random.default_rng(2024)
    t_len, n_a = 150, 22
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-05-01", periods=t_len)]
    tickers = [f"A{i:03d}" for i in range(n_a)]

    rets = rng.normal(0.0, 0.025, size=(t_len, n_a))
    rets[40, 0] = 0.19  # US LULD shock
    c_adj = (40.0 * np.exp(np.cumsum(rets, axis=0))).astype(np.float32)
    o_adj = (c_adj * np.exp(rng.normal(0.0, 0.008, size=(t_len, n_a)))).astype(np.float32)
    h_adj = (np.maximum(o_adj, c_adj) * 1.015).astype(np.float32)
    l_adj = (np.minimum(o_adj, c_adj) * 0.985).astype(np.float32)
    v_adj = rng.uniform(5e4, 2e6, size=(t_len, n_a)).astype(np.float32)
    # Halt asset 0 on day 120 so day 119 is traded with NaN next-day target!
    c_adj[120, 0] = np.nan
    v_adj[120, 0] = 0.0
    # Make asset 1 a $0.05 microcap
    p_raw = c_adj.copy()
    v_raw = v_adj.copy()
    p_raw[:, 1] = 0.05
    v_raw[:, 1] = 200.0
    # CN BaoStock PIT6 + US div_cash
    pit6 = np.stack(
        [
            rng.uniform(8.0, 40.0, size=(t_len, n_a)),  # peTTM
            rng.uniform(0.8, 5.0, size=(t_len, n_a)),  # pbMRQ
            rng.uniform(1.0, 8.0, size=(t_len, n_a)),  # psTTM
            rng.uniform(5.0, 30.0, size=(t_len, n_a)),  # pcfNcfTTM
            rng.uniform(0.2, 6.0, size=(t_len, n_a)),  # turn
            (rng.random((t_len, n_a)) < 0.05).astype(np.float64),  # isST
        ],
        axis=-1,
    ).astype(np.float32)
    div_cash = np.zeros((t_len, n_a), dtype=np.float32)
    div_cash[20::30, :] = 0.25

    for mkt in ("US", "CN"):
        pdir = tmp_path / "panels" / mkt
        meta = build_modern_panel_v14_from_arrays(
            market=mkt,
            out_dir=pdir,
            session_dates=dates,
            tickers=tickers,
            open_adj=o_adj,
            high_adj=h_adj,
            low_adj=l_adj,
            close_adj=c_adj,
            vol_adj=v_adj,
            price_raw=p_raw,
            vol_raw=v_raw,
            baostock_pit6=pit6 if mkt == "CN" else None,
            div_cash=div_cash if mkt == "US" else None,
        )
        assert meta["n_sessions"] == t_len
        tr_m = np.load(pdir / "traded_mask.npy")
        act_m = np.load(pdir / "active_mask.npy")
        tv_m = np.load(pdir / "target_valid_mask.npy")
        assert np.array_equal(act_m, tr_m)  # Defect #1 CLOSED!
        assert bool(act_m[119, 0]) and not bool(tv_m[119, 0])  # Halted next day kept & masked!
        assert bool(act_m[-1].all()) and not bool(tv_m[-1].any())  # Final day kept & masked!
        fc = np.load(pdir / "fund_compact.npy").astype(np.float32)
        if mkt == "CN":
            assert all(float(np.abs(fc[:, :, j]).max()) > 0.0 for j in range(19))
        else:
            assert float(np.abs(fc[:, :, 5]).max()) > 0.0
            np16 = np.load(pdir / "noise_purity_16.npy")
            assert float(np.abs(np16[:, :, 7]).max()) > 0.0

        store_root = tmp_path / f"v14_{mkt}"
        rep = build_market_stores_v14(
            mkt, panel_dir=pdir, out_root=store_root, window=64, parts=("modern",)
        )
        assert rep["modern"]["sessions"] == t_len
        st = SessionStore(store_root / "store" / mkt / "modern")
        assert len(st) == t_len and st.verify_files() > 0
        s_last = st.get(-1)
        assert int(s_last["asset_ids"].shape[0]) == n_a
        assert not bool(s_last["target_valid_mask"].any())
        assert not bool(s_last["is_investable_liq"][1])  # $0.05 microcap flagged non-investable

    # Verify save_canonical_20key_npz persists target_valid & investable bool masks cleanly
    n_rows = 30
    arr_stub = {
        "pred": rng.standard_normal(n_rows).astype(np.float32) * 0.01,
        "y": rng.standard_normal(n_rows).astype(np.float32) * 0.01,
        "q": rng.standard_normal((n_rows, 9)).astype(np.float32) * 0.01,
        "vol": np.full(n_rows, 0.02, dtype=np.float32),
        "adv": np.full(n_rows, 1e6, dtype=np.float32),
        "exp": np.zeros((n_rows, 4), dtype=np.float32),
        "aid": np.arange(n_rows, dtype=np.int64),
        "day": np.full(n_rows, 19_600, dtype=np.int64),
        "bounds": np.array([[0, 15], [15, 30]], dtype=np.int64),
        "conf": np.ones(n_rows, dtype=np.float32),
        "target_valid": np.array([i % 5 != 0 for i in range(n_rows)], dtype=bool),
        "investable": np.array([i % 3 != 0 for i in range(n_rows)], dtype=bool),
    }
    npz_p = save_canonical_20key_npz(
        tmp_path / "canon_v14.npz",
        cal_arr=arr_stub,
        ev_arr=arr_stub,
        market="US",
        regime="US_V14",
        champion_id="test_v14",
        record_id="r1",
        precision="fp32_strict",
    )
    with np.load(npz_p, allow_pickle=False) as z:
        for k in ("cal_target_valid", "ev_target_valid", "cal_investable", "ev_investable"):
            assert k in z and z[k].dtype == np.bool_ and z[k].shape == (n_rows,)


def test_eval_collectors_and_rivals_mask_unlabeled_and_propagate_investable() -> None:
    """Eval collectors & rivals run forward on all traded rows while masking metrics strictly."""
    from mars_titan.models.rivals_v13.data import extract_features
    from mars_titan.models.rivals_v13.engine import SplitPredictions, canonical_arrays
    from scripts.run_dgx_500m_1b_all_sessions_fp32 import _eval_split as eval_500m
    from scripts.run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 import _eval_moe_split
    from scripts.run_v12_pareto_arena_and_gpu_train_fp32 import _eval_v12_split

    def _make_sess(day: int, all_invalid: bool) -> dict[str, torch.Tensor]:
        n = 12
        y = torch.linspace(-0.05, 0.05, n, dtype=torch.float32)
        tv = (
            torch.zeros(n, dtype=torch.bool)
            if all_invalid
            else torch.tensor([i >= 3 for i in range(n)], dtype=torch.bool)
        )
        y[~tv] = float("nan")
        y6 = torch.zeros((n, 6), dtype=torch.float32)
        y6[:, 0] = y
        hm = torch.zeros((n, 6), dtype=torch.float32)
        hm[:, 0] = tv.float()
        return {
            "day_int": torch.tensor(day, dtype=torch.int64),
            "asset_ids": torch.arange(n, dtype=torch.int64),
            "prices": torch.randn((n, 4), dtype=torch.float32),
            "fundamentals": torch.randn((n, 4), dtype=torch.float32),
            "macro": torch.randn((n, 4), dtype=torch.float32),
            "news": torch.zeros((n, 2), dtype=torch.float32),
            "charts": torch.zeros((n, 2), dtype=torch.float32),
            "physics_v4": torch.randn((n, 6), dtype=torch.float32),
            "high_snr_context": torch.randn((n, 4), dtype=torch.float32),
            "exposures": torch.randn((n, 4), dtype=torch.float32),
            "modality_mask": torch.ones((n, 5), dtype=torch.bool),
            "realized_vol": torch.full((n,), 0.02, dtype=torch.float32),
            "adv_usd": torch.full((n,), 5e5, dtype=torch.float32),
            "target_returns": y6,
            "horizon_mask": hm,
            "target_valid_mask": tv,
            "is_investable_liq": torch.tensor([i % 2 == 0 for i in range(n)], dtype=torch.bool),
        }

    sessions = [_make_sess(19_721, all_invalid=False), _make_sess(19_722, all_invalid=True)]

    class _DummyV12Model(torch.nn.Module):
        def forward(
            self, x: torch.Tensor, macro: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            n = x.shape[0]
            yh = torch.linspace(-0.02, 0.02, n, device=x.device)
            return {
                "y_hat": yh,
                "pred": yh,
                "quantiles": yh[:, None].repeat(1, 9),
                "dir_logit": yh * 10.0,
                "p_noise": torch.full((n,), 0.1, device=x.device),
            }

    dev = torch.device("cpu")
    dummy = _DummyV12Model()
    for fn in (_eval_moe_split, _eval_v12_split, eval_500m):
        res = fn(dummy, sessions, device=dev)
        arr = res["arr"]
        assert arr["pred"].shape == (24,)
        assert np.isfinite(arr["y"]).all()
        assert int(arr["target_valid"].sum()) == 9  # 9 valid on day 1, 0 valid on 2023-12-29!
        assert int(arr["investable"].sum()) == 12
        assert np.isfinite(res["rank_ic"]) and res["rank_ic"] > 0.99

    # Rivals data + canonical_arrays propagation
    f0 = extract_features(sessions[0], 0)
    assert int(f0.valid.sum()) == 9 and f0.investable is not None and int(f0.investable.sum()) == 6
    sp = SplitPredictions(
        name="eval",
        preds={"pred": np.linspace(-0.02, 0.02, 12, dtype=np.float32)},
        q=None,
        conf=None,
        covered=np.ones(12, dtype=bool),
        y=f0.y,
        valid=f0.valid,
        vol=f0.vol,
        adv=f0.adv,
        exp=f0.exp,
        aid=f0.ids,
        day=np.full(12, f0.day, dtype=np.int64),
        bounds=np.array([[0, 12]], dtype=np.int64),
        nonfinite_pred=0,
        nonfinite_y=f0.nonfinite_y,
        investable=f0.investable,
    )
    carr = canonical_arrays(sp, candidate="pred", scale=1.0, native_q=False)
    assert carr["target_valid"].dtype == np.bool_ and int(carr["target_valid"].sum()) == 9
    assert carr["investable"].dtype == np.bool_ and int(carr["investable"].sum()) == 6


def test_validate_dataset_v14_passes_clean_and_blocks_leakage(tmp_path: Path) -> None:
    """validate_dataset_v14 certifies clean V14 stores/blocks and fails closed on target leakage."""
    import pandas as pd

    from scripts.build_modern_panel_v14 import build_modern_panel_v14_from_arrays
    from scripts.build_session_store_v14 import build_market_stores_v14
    from scripts.validate_dataset_v14 import validate_dataset_v14

    rng = np.random.default_rng(314)
    t_len, n_a = 150, 20
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-05-01", periods=t_len)]
    tickers = [f"C{i:03d}" for i in range(n_a)]
    rets = rng.normal(0.0, 0.02, size=(t_len, n_a))
    c_adj = (30.0 * np.exp(np.cumsum(rets, axis=0))).astype(np.float32)
    o_adj = (c_adj * np.exp(rng.normal(0.0, 0.006, size=(t_len, n_a)))).astype(np.float32)
    h_adj = (np.maximum(o_adj, c_adj) * 1.01).astype(np.float32)
    l_adj = (np.minimum(o_adj, c_adj) * 0.99).astype(np.float32)
    v_adj = rng.uniform(5e4, 1e6, size=(t_len, n_a)).astype(np.float32)
    pit6 = np.stack(
        [
            rng.uniform(8.0, 40.0, size=(t_len, n_a)),
            rng.uniform(0.8, 5.0, size=(t_len, n_a)),
            rng.uniform(1.0, 8.0, size=(t_len, n_a)),
            rng.uniform(5.0, 30.0, size=(t_len, n_a)),
            rng.uniform(0.2, 6.0, size=(t_len, n_a)),
            (rng.random((t_len, n_a)) < 0.08).astype(np.float64),
        ],
        axis=-1,
    ).astype(np.float32)

    pdir = tmp_path / "panel_cn"
    build_modern_panel_v14_from_arrays(
        market="CN",
        out_dir=pdir,
        session_dates=dates,
        tickers=tickers,
        open_adj=o_adj,
        high_adj=h_adj,
        low_adj=l_adj,
        close_adj=c_adj,
        vol_adj=v_adj,
        price_raw=c_adj,
        vol_raw=v_adj,
        baostock_pit6=pit6,
    )
    v14_root = tmp_path / "v14_root"
    build_market_stores_v14("CN", panel_dir=pdir, out_root=v14_root, window=64, parts=("modern",))
    epochs = np.load(v14_root / "grid" / "CN" / "session_epochs.npy")

    # Add a clean CSR block (independent random features -> low |corr| with target_y)
    indptr = np.arange(0, (t_len + 1) * n_a, n_a, dtype=np.int64)
    aids = np.tile(np.arange(n_a, dtype=np.int32), t_len)
    clean_f = rng.standard_normal((t_len * n_a, 4)).astype(np.float32)
    clean_m = np.ones((t_len * n_a, 4), dtype=np.uint8)
    write_csr_feature_block(
        v14_root / "blocks" / "CN" / "ta_stat_factor_v14",
        indptr=indptr,
        asset_ids=aids,
        features=clean_f,
        mask=clean_m,
        feature_names=["c0", "c1", "c2", "c3"],
        session_epochs=epochs,
        n_assets=n_a,
        tickers=tickers,
    )
    rep = validate_dataset_v14(
        v14_root,
        "CN",
        write_verified=True,
        max_abs_corr=0.20,
        check_zero_dead_base=False,
        fit_before_day=int(epochs[-1]),
    )
    assert rep["passed"] is True
    assert rep["blocks"]["ta_stat_factor_v14"]["leakage_screen_passed"] is True
    assert (v14_root / "blocks" / "CN" / "ta_stat_factor_v14" / VERIFIED_MARKER).is_file()

    # Now inject a leaky CSR block equal to target_y -> must fail closed!
    tgt = np.nan_to_num(np.load(pdir / "target_y.npy"), nan=0.0).reshape(-1, 1).astype(np.float32)
    write_csr_feature_block(
        v14_root / "blocks" / "CN" / "quant34_v2",
        indptr=indptr,
        asset_ids=aids,
        features=tgt,
        mask=np.ones((t_len * n_a, 1), dtype=np.uint8),
        feature_names=["leaky_col"],
        session_epochs=epochs,
        n_assets=n_a,
        tickers=tickers,
    )
    with pytest.raises(ValueError, match="FAILED train-only leakage screen"):
        validate_dataset_v14(
            v14_root,
            "CN",
            blocks=["quant34_v2"],
            max_abs_corr=0.10,
            check_zero_dead_base=False,
            fit_before_day=int(epochs[-1]),
        )


def test_p0_1_eval_split_and_master_38metrics_mask_target_valid(tmp_path: Path) -> None:
    """P0-1 regression: 1-D horizon_mask, 0 forward leakage, and exact target_valid filtering."""
    from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import (
        audit_model_full_38metrics_and_robustness,
        load_canonical_eval_arrays,
    )
    from mars_titan.ops.blackwell_fp32_profile import BlackwellProfile
    from scripts.run_master_38metrics_9robustness_v13_fp32 import load_and_verify_sealed_npz
    from scripts.train_and_certify_5families_fp32 import (
        _eval_split_and_collect_arrays,
        save_canonical_20key_npz,
    )

    rng = np.random.default_rng(701)
    n_valid = 16
    n_fake = 8

    def _build_sessions(include_invalid: bool) -> list[dict[str, torch.Tensor]]:
        out: list[dict[str, torch.Tensor]] = []
        for s_idx in range(6):
            day = 19_600 + s_idx
            y_v = rng.normal(0.0, 0.02, size=n_valid).astype(np.float32)
            # Strong signal correlated with y_v stored in prices[:, 0]
            sig_v = (0.7 * y_v + rng.normal(0.0, 0.005, size=n_valid)).astype(np.float32)
            if include_invalid:
                n = n_valid + n_fake
                y_full = np.concatenate([y_v, np.zeros(n_fake, dtype=np.float32)])
                sig_full = np.concatenate([sig_v, np.full(n_fake, 0.50, dtype=np.float32)])
                tv = np.concatenate([np.ones(n_valid, dtype=bool), np.zeros(n_fake, dtype=bool)])
            else:
                n = n_valid
                y_full = y_v
                sig_full = sig_v
                tv = np.ones(n_valid, dtype=bool)
            px = np.zeros((n, 4), dtype=np.float32)
            px[:, 0] = sig_full
            y6 = np.zeros((n, 6), dtype=np.float32)
            y6[:, 0] = y_full
            hm_1d = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            out.append(
                {
                    "day_int": torch.tensor(day, dtype=torch.int64),
                    "asset_ids": torch.arange(n, dtype=torch.int64),
                    "prices": torch.from_numpy(px),
                    "fundamentals": torch.zeros((n, 4), dtype=torch.float32),
                    "macro": torch.zeros((n, 4), dtype=torch.float32),
                    "news": torch.zeros((n, 2), dtype=torch.float32),
                    "charts": torch.zeros((n, 2), dtype=torch.float32),
                    "physics_v4": torch.zeros((n, 6), dtype=torch.float32),
                    "high_snr_context": torch.zeros((n, 4), dtype=torch.float32),
                    "exposures": torch.zeros((n, 4), dtype=torch.float32),
                    "modality_mask": torch.ones((n, 5), dtype=torch.bool),
                    "realized_vol": torch.full((n,), 0.02, dtype=torch.float32),
                    "adv_usd": torch.full((n,), 2e6, dtype=torch.float32),
                    "target_returns": torch.from_numpy(y6),
                    "horizon_mask": hm_1d,
                    "target_valid_mask": torch.from_numpy(tv),
                    "is_investable_liq": torch.ones(n, dtype=torch.bool),
                }
            )
        if include_invalid:
            # Append an all-unlabeled final session (like 2023-12-29)!
            n = n_valid
            y6_end = torch.full((n, 6), float("nan"), dtype=torch.float32)
            out.append(
                {
                    "day_int": torch.tensor(19_722, dtype=torch.int64),
                    "asset_ids": torch.arange(n, dtype=torch.int64),
                    "prices": torch.full((n, 4), 0.25, dtype=torch.float32),
                    "fundamentals": torch.zeros((n, 4), dtype=torch.float32),
                    "macro": torch.zeros((n, 4), dtype=torch.float32),
                    "news": torch.zeros((n, 2), dtype=torch.float32),
                    "charts": torch.zeros((n, 2), dtype=torch.float32),
                    "physics_v4": torch.zeros((n, 6), dtype=torch.float32),
                    "high_snr_context": torch.zeros((n, 4), dtype=torch.float32),
                    "exposures": torch.zeros((n, 4), dtype=torch.float32),
                    "modality_mask": torch.ones((n, 5), dtype=torch.bool),
                    "realized_vol": torch.full((n,), 0.02, dtype=torch.float32),
                    "adv_usd": torch.full((n,), 2e6, dtype=torch.float32),
                    "target_returns": y6_end,
                    "horizon_mask": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                    "target_valid_mask": torch.zeros(n, dtype=torch.bool),
                    "is_investable_liq": torch.ones(n, dtype=torch.bool),
                }
            )
        return out

    # Use same RNG sequence for both clean & contaminated runs!
    rng = np.random.default_rng(701)
    sess_clean = _build_sessions(include_invalid=False)
    rng = np.random.default_rng(701)
    sess_mixed = _build_sessions(include_invalid=True)

    seen_keys: list[set[str]] = []
    seen_hm_shapes: list[tuple[int, ...]] = []

    class _SpyModel(torch.nn.Module):
        def forward(
            self, batch: dict[str, torch.Tensor], state: object = None
        ) -> dict[str, torch.Tensor]:
            seen_keys.append(set(batch.keys()))
            seen_hm_shapes.append(tuple(batch["horizon_mask"].shape))
            p = batch["prices"][:, 0]
            q = p[:, None] + torch.linspace(-0.02, 0.02, 9, device=p.device)[None, :]
            return {"alpha": p[:, None].repeat(1, 6), "quantiles": q[:, None, :]}

    bw = BlackwellProfile(target="cpu", precision="fp32_strict")
    dev = torch.device("cpu")
    r_clean = _eval_split_and_collect_arrays(
        _SpyModel(),
        sess_clean,
        dev,
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=True,
        collect_arrays=True,
    )
    r_mixed = _eval_split_and_collect_arrays(
        _SpyModel(),
        sess_mixed,
        dev,
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=True,
        collect_arrays=True,
    )
    # 1. Forward NEVER sees target_valid_mask or target_returns; horizon_mask is strictly 1-D (6,)
    assert all("target_valid_mask" not in ks for ks in seen_keys)
    assert all("target_returns" not in ks for ks in seen_keys)
    assert all(sh == (6,) for sh in seen_hm_shapes)

    # 2. Full six-dim evaluator metrics are BIT-IDENTICAL despite 8 fake rows/day + 2023-12-29!
    for k in ("rank_ic", "icir", "net_sharpe_1x", "mae_bps", "crps"):
        assert abs(float(r_clean[k]) - float(r_mixed[k])) < 1e-6, (
            f"P0-1 leak on {k}: clean={r_clean[k]} vs mixed={r_mixed[k]}"
        )

    # 3. Canonical NPZ + master_38metrics_robustness_audit_v12 + run_master_38metrics_v13 filter!
    npz_clean = save_canonical_20key_npz(
        tmp_path / "clean.npz",
        cal_arr=r_clean["split_arrays"],
        ev_arr=r_clean["split_arrays"],
        market="US",
        regime="US_V14",
        champion_id="c",
        record_id="r1",
        precision="fp32_strict",
    )
    npz_mixed = save_canonical_20key_npz(
        tmp_path / "mixed.npz",
        cal_arr=r_mixed["split_arrays"],
        ev_arr=r_mixed["split_arrays"],
        market="US",
        regime="US_V14",
        champion_id="c",
        record_id="r2",
        precision="fp32_strict",
    )
    ev_c = load_canonical_eval_arrays(npz_clean)
    ev_m = load_canonical_eval_arrays(npz_mixed)
    assert np.array_equal(ev_c["pred"], ev_m["pred"])
    assert np.array_equal(ev_c["y"], ev_m["y"])
    assert ev_c["bounds"] == ev_m["bounds"]

    aud_c = audit_model_full_38metrics_and_robustness(
        r_clean["split_arrays"], market="US", model_id="c", run_robustness=False
    )
    aud_m = audit_model_full_38metrics_and_robustness(
        r_mixed["split_arrays"], market="US", model_id="m", run_robustness=False
    )
    for mk, mv in aud_c["metrics_42"].items():
        if isinstance(mv, (int, float)) and np.isfinite(mv):
            assert abs(float(mv) - float(aud_m["metrics_42"][mk])) < 1e-9, (
                f"metrics_42[{mk}] mismatch: clean={mv} vs mixed={aud_m['metrics_42'][mk]}"
            )

    cal_s_c, ev_s_c, _ = load_and_verify_sealed_npz(npz_clean)
    cal_s_m, ev_s_m, _ = load_and_verify_sealed_npz(npz_mixed)
    assert np.array_equal(cal_s_c["y"], cal_s_m["y"])
    assert np.array_equal(ev_s_c["pred"], ev_s_m["pred"])
    assert np.array_equal(ev_s_c["bounds"], ev_s_m["bounds"])

    # 4. Legacy V13 NPZ without cal_target_valid/ev_target_valid stays 100% unchanged!
    legacy_npz = tmp_path / "legacy_v13.npz"
    with np.load(npz_clean, allow_pickle=False) as z:
        legacy_d = {k: z[k] for k in z.files if not k.endswith(("target_valid", "investable"))}
    np.savez(legacy_npz, **legacy_d)
    _, ev_leg, _ = load_and_verify_sealed_npz(legacy_npz)
    assert np.array_equal(ev_leg["y"], ev_s_c["y"])


def test_p0_4_baostock_causal_gap_splice_no_6x_jump() -> None:
    """P0-4 regression: BaoStock gap splice aligns 6.44x HFQ/QFQ scale causally with 0.0 leak."""
    from scripts.build_modern_panel_v14 import splice_baostock_gaps_causal

    rng = np.random.default_rng(404)
    t_len = 25
    rets = rng.normal(0.001, 0.012, size=t_len)
    true_c = (12.0 * np.exp(np.cumsum(rets))).astype(np.float32)
    true_o = (true_c * 0.998).astype(np.float32)
    true_h = (true_c * 1.015).astype(np.float32)
    true_l = (true_c * 0.985).astype(np.float32)
    true_v = np.full(t_len, 1_000_000.0, dtype=np.float32)

    # BaoStock HFQ is 6.44x higher in price and 1/6.44x in share volume (same dollar volume!)
    hfq_factor = np.float32(6.44)
    o_bs, h_bs, l_bs, c_bs = (
        true_o * hfq_factor,
        true_h * hfq_factor,
        true_l * hfq_factor,
        true_c * hfq_factor,
    )
    v_bs = true_v / hfq_factor

    # Baseline missing prefix [0..2], interior gap [10..12] (2019-04-26..30), & tail [22..24]
    o_b, h_b, l_b, c_b, v_b = (x.copy() for x in (true_o, true_h, true_l, true_c, true_v))
    for sl in (slice(0, 3), slice(10, 13), slice(22, 25)):
        o_b[sl] = h_b[sl] = l_b[sl] = c_b[sl] = np.nan
        v_b[sl] = 0.0

    o_s, h_s, l_s, c_s, v_s = splice_baostock_gaps_causal(
        o_b, h_b, l_b, c_b, v_b, o_bs, h_bs, l_bs, c_bs, v_bs
    )
    # 1. Pre-overlap prefix [0..2] is NOT spliced uncalibrated (no -84% seam at t=3!)
    assert np.isnan(c_s[:3]).all()
    # 2. Interior gap [10..12] & tail [22..24] are filled smoothly at QFQ scale (zero 6.44x jump!)
    assert np.isfinite(c_s[3:]).all()
    lr = np.abs(np.diff(np.log(c_s[3:].astype(np.float64))))
    assert float(lr.max()) < 0.05, f"Unexpected price seam jump: max |lr|={float(lr.max())}"
    assert float(np.max(np.abs(c_s[3:] - true_c[3:]))) < 1e-4
    # Dollar volume c * v is preserved across spliced gap days!
    assert float(np.max(np.abs(c_s[10:13] * v_s[10:13] - true_c[10:13] * true_v[10:13]))) < 50.0

    # 3. Strict causality: mutating both base & BaoStock after t=12 gives EXACT 0.0 diff <= 12
    c_b_m, c_bs_m, v_bs_m = c_b.copy(), c_bs.copy(), v_bs.copy()
    c_b_m[13:] *= 9.0
    c_bs_m[13:] *= 3.0
    v_bs_m[13:] *= 0.2
    _, _, _, c_s_m, v_s_m = splice_baostock_gaps_causal(
        o_b, h_b, l_b, c_b_m, v_b, o_bs, h_bs, l_bs, c_bs_m, v_bs_m
    )
    assert np.array_equal(c_s[3:13], c_s_m[3:13])
    assert np.array_equal(v_s[3:13], v_s_m[3:13])


def test_dolt_causal_bad_tick_pingpong_and_unrecorded_split_guards() -> None:
    """Causal DoltHub hygiene: low-vol bad tick, ping-pong, unrec split, dup bar & OHLC bounds."""
    from mars_titan.data.us_delisted_parity_v14 import adjust_dolt_ohlcv_causal

    t_len = 50
    ep = np.arange(18_500, 18_500 + t_len, dtype=np.int64)
    c = 100.0 + 0.05 * np.arange(t_len, dtype=np.float64)
    o = c - 0.1
    h = c + 1.0
    lo = c - 1.0
    v = 500_000.0 + 1000.0 * np.arange(t_len, dtype=np.float64)

    # Guard A: single-day low-volume bad tick at t=15 (like AAP 2016-02-25: vol=300 vs 500k)
    o[15] = h[15] = lo[15] = c[15] = 56.0
    v[15] = 300.0

    # Guard D: verbatim stale-duplicate OHLCV row at t=18 (like AGQ 2011-05-05 / AEHR 2014-10-24)
    o[18], h[18], lo[18], c[18], v[18] = o[17], h[17], lo[17], c[17], v[17]

    # Guard E: broken OHLC close < low at t=22 (like DoltHub 2018-11-01 AFMD/ACAD stale close!)
    o[22], h[22], lo[22], c[22] = 105.0, 108.0, 104.0, 101.0

    # Guard B: dual-venue ping-pong oscillation at t=25..26 (full volume, +70% then -41%)
    o[25] = h[25] = lo[25] = c[25] = 170.0
    o[26] = h[26] = lo[26] = c[26] = 100.0

    # Guard C: unrecorded clean overnight 2:1 split at t=35 (open/prev_close = 0.50, quiet day)
    c_prev34 = c[34]
    o[35:] = 0.5 * c_prev34
    h[35:] = 0.5 * c_prev34 + 0.5
    lo[35:] = 0.5 * c_prev34 - 0.5
    c[35:] = 0.5 * c_prev34 + 0.2

    res = adjust_dolt_ohlcv_causal(ep, o, h, lo, c, v, splits=[], dividends=[])
    assert bool(res["bad_tick_mask"][15]) and np.isnan(res["close_adj"][15])
    assert bool(res["bad_tick_mask"][18]) and np.isnan(res["close_adj"][18])
    assert bool(res["bad_tick_mask"][22]) and np.isnan(res["close_adj"][22])
    assert bool(res["quarantine_mask"][14]) and bool(res["quarantine_mask"][15])
    assert abs(float(res["close_adj"][16]) - c[16]) < 1e-4  # smoothly bridges t=14 -> t=16!
    assert int(res["ping_pong_count"]) >= 1
    assert bool(res["quarantine_mask"][25]) and bool(res["quarantine_mask"][26])
    assert bool(res["quarantine_mask"][34]) and bool(res["quarantine_mask"][35])

    # Strict causality: mutating > t_cut=20 produces EXACT 0.0 diff on [:21]
    c_m, o_m, h_m, lo_m, v_m = (x.copy() for x in (c, o, h, lo, v))
    c_m[21:] *= 4.0
    o_m[21:] *= 4.0
    h_m[21:] *= 4.0
    lo_m[21:] *= 4.0
    v_m[21:] *= 0.01
    res_m = adjust_dolt_ohlcv_causal(ep, o_m, h_m, lo_m, c_m, v_m, splits=[], dividends=[])
    ok = np.isfinite(res["close_adj"][:21])
    assert np.array_equal(ok, np.isfinite(res_m["close_adj"][:21]))
    assert float(np.max(np.abs(res["close_adj"][:21][ok] - res_m["close_adj"][:21][ok]))) == 0.0
    assert np.array_equal(res["bad_tick_mask"][:21], res_m["bad_tick_mask"][:21])
    # quarantine_mask[t] masks target r_{t -> t+1}, so [:20] is identical and [20] flips True
    assert np.array_equal(res["quarantine_mask"][:20], res_m["quarantine_mask"][:20])
    assert bool(res_m["quarantine_mask"][20])


def test_baostock_parallel_single_pass_parity_and_malformed_fallback(tmp_path: Path) -> None:
    """Parallel single-pass PyArrow BaoStock loader matches 1-worker & handles malformed rows."""
    import gzip

    from mars_titan.data.us_delisted_parity_v14 import load_baostock_cn_panel

    raw = tmp_path / "baostock" / "raw"
    (raw / "daily_k" / "2023").mkdir(parents=True)
    (raw / "adjust_factor" / "2023").mkdir(parents=True)
    (raw / "stock_basic_sealed.csv").write_text(
        "code,code_name,type,status\nsh.600000,PF,1,1\nsz.000001,PA,1,1\nsh.000001,IDX,2,1\n",
        encoding="utf-8",
    )
    (raw / "adjust_factor" / "2023" / "2023-06-05.csv").write_text(
        "code,dividOperateDate,backAdjustFactor\nsh.600000,2023-06-05,2.5\n",
        encoding="utf-8",
    )
    dates = [f"2023-06-{d:02d}" for d in range(1, 13)]
    for i, d in enumerate(dates):
        lines = [
            "date,code,open,high,low,close,volume,amount,tradestatus,peTTM,pbMRQ,psTTM,pcfNcfTTM,turn,isST"
        ]
        # Valid equity 1 (.SS), valid equity 2 (.SZ), non-equity index (type=2, filtered)
        pe_val = "BAD_NUM" if i == 5 else f"{10.0 + i:.2f}"
        lines.append(
            f"{d},sh.600000,{10 + i * 0.1:.2f},{10.5 + i * 0.1:.2f},{9.8 + i * 0.1:.2f},"
            f"{10.2 + i * 0.1:.2f},100000,1020000,1,{pe_val},1.1,2.2,3.3,0.5,0"
        )
        ts2 = "0" if i == 3 else "1"
        lines.append(f"{d},sz.000001,15.0,15.5,14.5,15.2,200000,,{ts2},12.0,1.4,,4.4,0.8,0")
        lines.append(f"{d},sh.000001,3200,3250,3180,3210,500000,1600000000,1,11,1,1,1,1,0")
        body = "\n".join(lines) + "\n"
        if i % 2 == 0:
            with gzip.open(raw / "daily_k" / "2023" / f"{d}.csv.gz", "wt", encoding="utf-8") as fh:
                fh.write(body)
        else:
            (raw / "daily_k" / "2023" / f"{d}.csv").write_text(body, encoding="utf-8")

    r1 = load_baostock_cn_panel(
        tmp_path / "baostock", session_dates=dates, min_obs_days=5, max_workers=1
    )
    r4 = load_baostock_cn_panel(
        tmp_path / "baostock", session_dates=dates, min_obs_days=5, max_workers=4
    )
    assert r1["tickers"] == ["000001.SZ", "600000.SS"]
    assert r4["tickers"] == r1["tickers"]
    for k in (
        "open_raw",
        "high_raw",
        "low_raw",
        "close_raw",
        "vol_raw",
        "amount_raw",
        "open_adj",
        "high_adj",
        "low_adj",
        "close_adj",
        "vol_adj",
        "baostock_pit6",
    ):
        assert np.array_equal(r1[k], r4[k], equal_nan=True), f"mismatch on {k}"
    # Verify fallback parsed malformed peTTM on day index 5 as NaN while preserving OHLCV
    j_sh = r4["tickers"].index("600000.SS")
    j_sz = r4["tickers"].index("000001.SZ")
    assert np.isnan(r4["baostock_pit6"][5, j_sh, 0])
    assert abs(float(r4["close_raw"][5, j_sh]) - 10.7) < 1e-4
    # Causal backAdjustFactor=2.5 activates on 2023-06-05 (idx 4), NOT idx 3
    assert abs(float(r4["close_adj"][3, j_sh]) - float(r4["close_raw"][3, j_sh])) < 1e-4
    assert abs(float(r4["close_adj"][4, j_sh]) - 2.5 * float(r4["close_raw"][4, j_sh])) < 1e-4
    # Suspended day (idx 3) for 000001.SZ is NaN; empty amount falls back to close * volume
    assert np.isnan(r4["close_raw"][3, j_sz])
    assert abs(float(r4["amount_raw"][0, j_sz]) - (15.2 * 200000.0)) < 1.0

    # Fixed-ticker mode parity
    rf = load_baostock_cn_panel(
        tmp_path / "baostock",
        session_dates=dates,
        tickers=["600000.SS"],
        max_workers=4,
    )
    assert np.array_equal(rf["close_adj"][:, 0], r4["close_adj"][:, j_sh], equal_nan=True)


def test_compute_causal_residual_targets_v14_device_and_panel_gpu_parity(tmp_path: Path) -> None:
    """Verify causal residual targets and panel builder match CPU on GPU when CUDA is present."""
    import pandas as pd
    import torch

    from mars_titan.data.us_delisted_parity_v14 import compute_causal_residual_targets_v14
    from scripts.build_modern_panel_v14 import build_modern_panel_v14_from_arrays

    rng = np.random.default_rng(77)
    t_len, n_a = 180, 16
    o = rng.uniform(10.0, 80.0, size=(t_len, n_a)).astype(np.float32)
    c = (o * rng.uniform(0.96, 1.04, size=(t_len, n_a))).astype(np.float32)
    q_m = np.zeros((t_len, n_a), dtype=bool)
    q_m[140, 2] = True

    cpu_r = compute_causal_residual_targets_v14(
        o, c, history=120, minimum=60, quarantine_mask=q_m, device="cpu"
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dev_r = compute_causal_residual_targets_v14(
        o, c, history=120, minimum=60, quarantine_mask=q_m, device=dev
    )
    for k in ("target_y", "alpha", "beta", "r_oc", "market_oc_ret"):
        m_c = np.isfinite(cpu_r[k])
        assert np.array_equal(m_c, np.isfinite(dev_r[k]))
        if m_c.any():
            assert float(np.max(np.abs(cpu_r[k][m_c] - dev_r[k][m_c]))) <= 1e-6

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-03-01", periods=80)]
    h = np.maximum(o[:80], c[:80]) * np.float32(1.01)
    lo = np.minimum(o[:80], c[:80]) * np.float32(0.99)
    v = rng.uniform(2e4, 2e5, size=(80, n_a)).astype(np.float32)
    meta = build_modern_panel_v14_from_arrays(
        market="US",
        out_dir=tmp_path / "panel_dev",
        session_dates=dates,
        tickers=[f"T{i:02d}" for i in range(n_a)],
        open_adj=o[:80],
        high_adj=h,
        low_adj=lo,
        close_adj=c[:80],
        vol_adj=v,
        price_raw=c[:80],
        vol_raw=v,
        device=dev,
    )
    assert meta["n_sessions"] == 80
    assert bool(np.isfinite(np.load(tmp_path / "panel_dev" / "d2_asset_31.npy")).all())
    assert bool(np.isfinite(np.load(tmp_path / "panel_dev" / "v2_full_33.npy")).all())
    assert bool(np.isfinite(np.load(tmp_path / "panel_dev" / "noise_purity_16.npy")).all())
